//! Commands that search, edit streams, run other programs or look at the system:
//! find, sed, xargs, date, ps, free, uptime, hostname.

use crate::grep::Regex;
use crate::{code, inputs, Applet, Io, Opts};
use std::path::Path;

pub(crate) const TABLE: [(&str, Applet); 8] = [
    ("find", find),
    ("sed", sed),
    ("xargs", xargs),
    ("date", date),
    ("ps", ps),
    ("free", free),
    ("uptime", uptime),
    ("hostname", hostname),
];

/// Shell-style name matching: `*`, `?` and `[a-z]` / `[!a-z]`.
pub(crate) fn glob(pat: &[char], name: &[char]) -> bool {
    match pat.split_first() {
        None => name.is_empty(),
        Some(('*', rest)) => (0..=name.len()).any(|i| glob(rest, &name[i..])),
        Some(('?', rest)) => !name.is_empty() && glob(rest, &name[1..]),
        Some(('[', rest)) => {
            let Some(end) = rest.iter().skip(1).position(|&c| c == ']').map(|e| e + 1) else {
                return name.first() == Some(&'[') && glob(rest, &name[1..]);
            };
            let (set, after) = (&rest[..end], &rest[end + 1..]);
            let Some(&c) = name.first() else {
                return false;
            };
            let (neg, set) = match set.first() {
                Some('!' | '^') => (true, &set[1..]),
                _ => (false, set),
            };
            let mut hit = false;
            let mut i = 0;
            while i < set.len() {
                if i + 2 < set.len() && set[i + 1] == '-' {
                    hit |= c >= set[i] && c <= set[i + 2];
                    i += 3;
                } else {
                    hit |= c == set[i];
                    i += 1;
                }
            }
            hit != neg && glob(after, &name[1..])
        }
        Some((&p, rest)) => name.first() == Some(&p) && glob(rest, &name[1..]),
    }
}

fn walk(p: &Path, depth: usize, max: usize, visit: &mut dyn FnMut(&Path)) {
    visit(p);
    if depth >= max || !p.symlink_metadata().is_ok_and(|m| m.is_dir()) {
        return;
    }
    let Ok(rd) = std::fs::read_dir(p) else {
        return;
    };
    let mut kids: Vec<_> = rd.filter_map(Result::ok).map(|e| e.path()).collect();
    kids.sort();
    for k in kids {
        walk(&k, depth + 1, max, visit);
    }
}

fn find(args: &[String], io: &mut Io) -> i32 {
    let split = args
        .iter()
        .position(|a| a.starts_with('-'))
        .unwrap_or(args.len());
    let roots: Vec<&String> = args[..split].iter().collect();
    let (mut name, mut kind, mut max) = (None, None, usize::MAX);
    let mut i = split;
    while i < args.len() {
        let v = args.get(i + 1);
        match (args[i].as_str(), v) {
            ("-name", Some(v)) => name = Some(v.chars().collect::<Vec<_>>()),
            ("-type", Some(v)) if matches!(v.as_str(), "f" | "d" | "l") => kind = v.chars().next(),
            ("-maxdepth", Some(v)) => match v.parse() {
                Ok(n) => max = n,
                Err(_) => return fail(io, "find: bad -maxdepth"),
            },
            ("-print", _) => {
                i += 1;
                continue;
            }
            (a, _) => return fail(io, &format!("find: cannot use {a}")),
        }
        i += 2;
    }
    let mut ok = true;
    let default = ".".to_string();
    for r in if roots.is_empty() {
        vec![&default]
    } else {
        roots
    } {
        if Path::new(r).symlink_metadata().is_err() {
            let _ = writeln!(io.err, "find: {r}: no such file or folder");
            ok = false;
            continue;
        }
        walk(Path::new(r), 0, max, &mut |p| {
            let md = p.symlink_metadata();
            let k = match &md {
                Ok(m) if m.is_dir() => 'd',
                Ok(m) if m.file_type().is_symlink() => 'l',
                _ => 'f',
            };
            let n: Vec<char> = p
                .file_name()
                .map_or_else(
                    || p.to_string_lossy().into_owned(),
                    |f| f.to_string_lossy().into_owned(),
                )
                .chars()
                .collect();
            if kind.is_none_or(|t| t == k) && name.as_ref().is_none_or(|g| glob(g, &n)) {
                let _ = writeln!(io.out, "{}", p.display());
            }
        });
    }
    code(ok)
}

fn fail(io: &mut Io, msg: &str) -> i32 {
    let _ = writeln!(io.err, "{msg}");
    2
}

enum Addr {
    All,
    Line(usize),
    Last,
    Pattern(Regex),
}

enum Cmd {
    Subst {
        re: Regex,
        rep: Vec<char>,
        global: bool,
    },
    Delete,
    Print,
}

/// Cuts `s/a/b/g` at unescaped delimiters.
fn split_unescaped(s: &[char], delim: char) -> Option<(Vec<char>, Vec<char>, Vec<char>)> {
    let mut parts: Vec<Vec<char>> = vec![vec![]];
    let mut i = 0;
    while i < s.len() {
        if s[i] == '\\' && i + 1 < s.len() {
            if s[i + 1] == delim {
                parts.last_mut()?.push(delim);
            } else {
                parts.last_mut()?.extend([s[i], s[i + 1]]);
            }
            i += 2;
        } else if s[i] == delim && parts.len() < 3 {
            parts.push(vec![]);
            i += 1;
        } else {
            parts.last_mut()?.push(s[i]);
            i += 1;
        }
    }
    if parts.len() != 3 {
        return None;
    }
    let c = parts.pop()?;
    let b = parts.pop()?;
    let a = parts.pop()?;
    Some((a, b, c))
}

fn parse_script(script: &str) -> Result<(Addr, Cmd), String> {
    let cs: Vec<char> = script.trim().chars().collect();
    let (addr, rest) = match cs.first() {
        Some('$') => (Addr::Last, &cs[1..]),
        Some(c) if c.is_ascii_digit() => {
            let n = cs.iter().take_while(|c| c.is_ascii_digit()).count();
            (
                Addr::Line(
                    cs[..n]
                        .iter()
                        .collect::<String>()
                        .parse()
                        .map_err(|_| "bad line number")?,
                ),
                &cs[n..],
            )
        }
        Some('/') => {
            let end = (1..cs.len())
                .find(|&i| cs[i] == '/' && cs[i - 1] != '\\')
                .ok_or("missing closing /")?;
            (
                Addr::Pattern(Regex::new(&cs[1..end].iter().collect::<String>())?),
                &cs[end + 1..],
            )
        }
        _ => (Addr::All, &cs[..]),
    };
    match rest.first() {
        Some('d') if rest.len() == 1 => Ok((addr, Cmd::Delete)),
        Some('p') if rest.len() == 1 => Ok((addr, Cmd::Print)),
        Some('s') if rest.len() > 1 => {
            let (a, b, flags) = split_unescaped(&rest[2..], rest[1]).ok_or("bad s command")?;
            let global = flags.contains(&'g');
            Ok((
                addr,
                Cmd::Subst {
                    re: Regex::new(&a.iter().collect::<String>())?,
                    rep: b,
                    global,
                },
            ))
        }
        _ => Err(format!(
            "unsupported command {script:?} (s, d and p are understood)"
        )),
    }
}

fn sed(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "e") {
        Ok(o) => o,
        Err(e) => return fail(io, &format!("sed: {e}")),
    };
    let mut ops = o.operands.clone();
    let script = match o.value('e') {
        Some(s) => s.to_string(),
        None if ops.is_empty() => return fail(io, "sed: usage: sed [-n] [-e] SCRIPT [FILE...]"),
        None => ops.remove(0),
    };
    let (addr, cmd) = match parse_script(&script) {
        Ok(x) => x,
        Err(e) => return fail(io, &format!("sed: {e}")),
    };
    let quiet = o.has('n');
    let ok = inputs("sed", &ops, io, |_, b, io| {
        let text = String::from_utf8_lossy(&b);
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            let chars: Vec<char> = line.chars().collect();
            let hit = match &addr {
                Addr::All => true,
                Addr::Line(n) => *n == i + 1,
                Addr::Last => i + 1 == lines.len(),
                Addr::Pattern(r) => r.is_match(&chars),
            };
            let mut out = Some((*line).to_string());
            let mut printed_extra = false;
            if hit {
                match &cmd {
                    Cmd::Delete => out = None,
                    Cmd::Print => printed_extra = true,
                    Cmd::Subst { re, rep, global } => {
                        out = Some(substitute(re, rep, *global, &chars))
                    }
                }
            }
            if printed_extra {
                let _ = writeln!(io.out, "{line}");
            }
            if let (false, Some(l)) = (quiet, &out) {
                let _ = writeln!(io.out, "{l}");
            }
        }
    });
    code(ok)
}

/// Replaces the first (or every) match; `&` in the replacement stands for the matched text.
fn substitute(re: &Regex, rep: &[char], global: bool, t: &[char]) -> String {
    let mut out = String::new();
    let mut p = 0;
    let mut done = false;
    while p <= t.len() {
        let m = if done && !global {
            None
        } else {
            re.find_at(t, p)
        };
        match m {
            Some((s, e)) => {
                out.extend(&t[p..s]);
                let mut r = rep.iter();
                while let Some(&c) = r.next() {
                    match c {
                        '&' => out.extend(&t[s..e]),
                        '\\' => out.extend(r.next()),
                        c => out.push(c),
                    }
                }
                done = true;
                if e == s {
                    if s < t.len() {
                        out.push(t[s]);
                    }
                    p = s + 1;
                } else {
                    p = e;
                }
            }
            None => {
                if p < t.len() {
                    out.extend(&t[p..]);
                }
                break;
            }
        }
    }
    out
}

fn xargs(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "n") {
        Ok(o) => o,
        Err(e) => return fail(io, &format!("xargs: {e}")),
    };
    let per: usize = o
        .value('n')
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    let (cmd, fixed) = match o.operands.split_first() {
        Some((c, f)) => (c.clone(), f.to_vec()),
        None => ("echo".to_string(), vec![]),
    };
    let mut input = String::new();
    let _ = std::io::Read::read_to_string(io.inp, &mut input);
    let words: Vec<&str> = input.split_whitespace().collect();
    let mut ok = true;
    for chunk in words.chunks(per.max(1)) {
        match std::process::Command::new(&cmd)
            .args(&fixed)
            .args(chunk)
            .output()
        {
            Ok(out) => {
                let _ = io.out.write_all(&out.stdout);
                let _ = io.err.write_all(&out.stderr);
                ok &= out.status.success();
            }
            Err(e) => {
                let _ = writeln!(io.err, "xargs: {cmd}: {e}");
                return 127;
            }
        }
    }
    code(ok)
}

/// Days since 1970-01-01 to (year, month, day), in the proleptic Gregorian calendar.
fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

pub(crate) fn format_time(secs: i64, fmt: &str) -> String {
    const DAYS: [&str; 7] = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let (y, m, d) = civil(days);
    let (hh, mm, ss) = (rem / 3600, rem % 3600 / 60, rem % 60);
    let mut out = String::new();
    let mut it = fmt.chars();
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('Y') => out += &format!("{y:04}"),
            Some('m') => out += &format!("{m:02}"),
            Some('d') => out += &format!("{d:02}"),
            Some('e') => out += &format!("{d:>2}"),
            Some('H') => out += &format!("{hh:02}"),
            Some('M') => out += &format!("{mm:02}"),
            Some('S') => out += &format!("{ss:02}"),
            Some('s') => out += &secs.to_string(),
            Some('F') => out += &format!("{y:04}-{m:02}-{d:02}"),
            Some('T') => out += &format!("{hh:02}:{mm:02}:{ss:02}"),
            Some('a') => out += DAYS[days.rem_euclid(7) as usize],
            Some('b') => out += MONTHS[m as usize - 1],
            Some('Z') => out += "UTC",
            Some('%') => out.push('%'),
            Some(o) => {
                out.push('%');
                out.push(o);
            }
            None => out.push('%'),
        }
    }
    out
}

fn date(args: &[String], io: &mut Io) -> i32 {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let fmt = args
        .iter()
        .find_map(|a| a.strip_prefix('+'))
        .unwrap_or("%a %b %e %H:%M:%S %Z %Y");
    let _ = writeln!(io.out, "{}", format_time(now, fmt));
    0
}

fn ps(_: &[String], io: &mut Io) -> i32 {
    let _ = writeln!(io.out, "{:>7} COMMAND", "PID");
    let Ok(rd) = std::fs::read_dir("/proc") else {
        return fail(io, "ps: /proc is not available");
    };
    let mut pids: Vec<u32> = rd
        .filter_map(Result::ok)
        .filter_map(|e| e.file_name().to_string_lossy().parse().ok())
        .collect();
    pids.sort_unstable();
    for p in pids {
        let cmdline = std::fs::read(format!("/proc/{p}/cmdline")).unwrap_or_default();
        let name = if cmdline.is_empty() {
            std::fs::read_to_string(format!("/proc/{p}/comm"))
                .map(|s| format!("[{}]", s.trim()))
                .unwrap_or_default()
        } else {
            String::from_utf8_lossy(&cmdline)
                .replace('\0', " ")
                .trim()
                .to_string()
        };
        let _ = writeln!(io.out, "{p:>7} {name}");
    }
    0
}

fn meminfo(key: &str, text: &str) -> u64 {
    text.lines()
        .find_map(|l| {
            l.strip_prefix(key)?
                .strip_prefix(':')?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
        .unwrap_or(0)
}

fn free(_: &[String], io: &mut Io) -> i32 {
    let Ok(t) = std::fs::read_to_string("/proc/meminfo") else {
        return fail(io, "free: /proc/meminfo is not available");
    };
    let (total, avail) = (meminfo("MemTotal", &t), meminfo("MemAvailable", &t));
    let _ = writeln!(
        io.out,
        "{:>10}{:>10}{:>10}",
        "total MiB", "used MiB", "avail MiB"
    );
    let _ = writeln!(
        io.out,
        "{:>10}{:>10}{:>10}",
        total / 1024,
        total.saturating_sub(avail) / 1024,
        avail / 1024
    );
    0
}

fn uptime(_: &[String], io: &mut Io) -> i32 {
    let Some(s) = std::fs::read_to_string("/proc/uptime").ok().and_then(|t| {
        t.split_whitespace()
            .next()
            .and_then(|x| x.parse::<f64>().ok())
    }) else {
        return fail(io, "uptime: /proc/uptime is not available");
    };
    let s = s as u64;
    let _ = writeln!(
        io.out,
        "up {} days, {:02}:{:02}:{:02}",
        s / 86_400,
        s % 86_400 / 3600,
        s % 3600 / 60,
        s % 60
    );
    0
}

fn hostname(_: &[String], io: &mut Io) -> i32 {
    match std::fs::read_to_string("/proc/sys/kernel/hostname") {
        Ok(h) => {
            let _ = writeln!(io.out, "{}", h.trim());
            0
        }
        Err(_) => fail(io, "hostname: not available"),
    }
}

#[cfg(test)]
mod tests {
    use super::{civil, format_time, glob};
    use crate::testkit::{sh, tmp};

    fn g(p: &str, n: &str) -> bool {
        glob(
            &p.chars().collect::<Vec<_>>(),
            &n.chars().collect::<Vec<_>>(),
        )
    }

    #[test]
    fn globs() {
        assert!(
            g("*.rs", "main.rs") && !g("*.rs", "main.rc") && g("a?c", "abc") && !g("a?c", "ac")
        );
        assert!(g("[a-c]x", "bx") && !g("[!a-c]x", "bx") && g("*", "") && g("a*b*c", "aXXbYYc"));
    }

    #[test]
    fn dates() {
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(19_723), (2024, 1, 1));
        assert_eq!(civil(11_016), (2000, 2, 29));
        assert_eq!(format_time(0, "%F %T"), "1970-01-01 00:00:00");
        assert_eq!(
            format_time(1_700_000_000, "%a %b %e %H:%M:%S %Z %Y"),
            "Tue Nov 14 22:13:20 UTC 2023"
        );
        assert_eq!(format_time(-1, "%F %T"), "1969-12-31 23:59:59");
        assert!(sh("date +%Y", "").1.trim().parse::<u32>().unwrap() >= 2024);
    }

    #[test]
    fn sed_scripts() {
        assert_eq!(sh("sed s/a/b/", "aaa\n").1, "baa\n");
        assert_eq!(sh("sed s/a/b/g", "aaa\n").1, "bbb\n");
        assert_eq!(sh("sed s/o+/<&>/", "foo\n").1, "f<oo>\n");
        assert_eq!(sh("sed 2d", "1\n2\n3\n").1, "1\n3\n");
        assert_eq!(sh("sed -n 2p", "1\n2\n3\n").1, "2\n");
        assert_eq!(sh("sed /b/d", "a\nb\nc\n").1, "a\nc\n");
        assert_eq!(sh("sed $d", "a\nb\n").1, "a\n");
        assert_eq!(sh("sed s|/usr|/opt|", "/usr/bin\n").1, "/opt/bin\n");
        assert_eq!(sh("sed y/a/b/", "a\n").0, 2);
    }

    #[test]
    fn find_xargs_and_system_views() {
        let d = tmp("find");
        std::fs::create_dir_all(d.join("a/b")).unwrap();
        std::fs::write(d.join("a/x.rs"), "").unwrap();
        std::fs::write(d.join("a/b/y.rs"), "").unwrap();
        std::fs::write(d.join("a/z.txt"), "").unwrap();
        let r = d.to_string_lossy().into_owned();
        let out = sh(&format!("find {r} -name *.rs -type f"), "").1;
        assert_eq!(out.lines().count(), 2, "{out}");
        assert_eq!(sh(&format!("find {r} -type d"), "").1.lines().count(), 3);
        assert_eq!(
            sh(&format!("find {r} -maxdepth 1"), "").1.lines().count(),
            2
        );
        assert_eq!(sh("find /no/such", "").0, 1);
        assert_eq!(sh("xargs echo", "a b\nc\n").1, "a b c\n");
        assert_eq!(sh("xargs -n 2 echo", "a b c\n").1, "a b\nc\n");
        assert_eq!(sh("ps", "").1.lines().next().unwrap().trim(), "PID COMMAND");
        assert!(sh("free", "").1.contains("total"));
        assert!(sh("uptime", "").1.starts_with("up "));
        std::fs::remove_dir_all(d).unwrap();
    }
}
