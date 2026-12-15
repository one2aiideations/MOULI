//! Still more tools: readlink, stat, mktemp, fold, paste, comm, base64, cksum, strings, pidof,
//! pgrep, timeout.

use crate::{code, inputs, Applet, Io, Opts};

pub(crate) const TABLE: [(&str, Applet); 12] = [
    ("readlink", readlink),
    ("stat", stat),
    ("mktemp", mktemp),
    ("fold", fold),
    ("paste", paste),
    ("comm", comm),
    ("base64", base64),
    ("cksum", cksum),
    ("strings", strings),
    ("pidof", pidof),
    ("pgrep", pgrep),
    ("timeout", timeout),
];

fn usage(io: &mut Io, cmd: &str, e: &str) -> i32 {
    let _ = writeln!(io.err, "{cmd}: {e}");
    2
}

/// Prints where a link points (`-f`: the full real path of anything that exists).
fn readlink(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "") {
        Ok(o) => o,
        Err(e) => return usage(io, "readlink", &e),
    };
    if o.operands.is_empty() {
        return usage(io, "readlink", "missing operand");
    }
    let mut ok = true;
    for n in &o.operands {
        let r = if o.has('f') {
            std::fs::canonicalize(n)
        } else {
            std::fs::read_link(n)
        };
        match r {
            Ok(p) => {
                let _ = writeln!(io.out, "{}", p.display());
            }
            Err(_) => ok = false,
        }
    }
    code(ok)
}

/// The size, kind, permissions, owner and times of each file.
fn stat(args: &[String], io: &mut Io) -> i32 {
    use std::os::unix::fs::MetadataExt;
    if args.is_empty() {
        return usage(io, "stat", "missing operand");
    }
    let mut ok = true;
    for n in args {
        match std::fs::symlink_metadata(n) {
            Ok(m) => {
                let t = m.file_type();
                let kind = if t.is_dir() {
                    "directory"
                } else if t.is_symlink() {
                    "symbolic link"
                } else if t.is_file() {
                    "regular file"
                } else {
                    "special file"
                };
                let _ = writeln!(
                    io.out,
                    "  File: {n}\n  Size: {}\tBlocks: {}\t{kind}\nMode: {:04o}\tUid: {}\tGid: {}\nLinks: {}\tInode: {}\nModify: {} (seconds since 1970)",
                    m.len(),
                    m.blocks(),
                    m.mode() & 0o7777,
                    m.uid(),
                    m.gid(),
                    m.nlink(),
                    m.ino(),
                    m.mtime()
                );
            }
            Err(e) => {
                let _ = writeln!(io.err, "stat: {n}: {e}");
                ok = false;
            }
        }
    }
    code(ok)
}

/// Makes a new file (or, with `-d`, folder) with an unused name and prints it. The template's
/// trailing `X`s are replaced; the default is `/tmp/tmp.XXXXXXXXXX`.
fn mktemp(args: &[String], io: &mut Io) -> i32 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let o = match Opts::parse(args, "") {
        Ok(o) => o,
        Err(e) => return usage(io, "mktemp", &e),
    };
    let tpl = o
        .operands
        .first()
        .cloned()
        .unwrap_or_else(|| format!("{}/tmp.XXXXXXXXXX", std::env::temp_dir().display()));
    let xs = tpl.len() - tpl.trim_end_matches('X').len();
    if xs < 3 {
        return usage(io, "mktemp", "the template needs at least three trailing X");
    }
    let stem = &tpl[..tpl.len() - xs];
    let alphabet = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    for _ in 0..100 {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let mut seed = nanos
            ^ (u64::from(std::process::id()) << 32)
            ^ N.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
        let mut name = String::from(stem);
        for _ in 0..xs {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            name.push(alphabet[(seed % alphabet.len() as u64) as usize] as char);
        }
        let made = if o.has('d') {
            std::fs::create_dir(&name)
        } else {
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&name)
                .map(|_| ())
        };
        match made {
            Ok(()) => {
                let _ = writeln!(io.out, "{name}");
                return 0;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => {
                let _ = writeln!(io.err, "mktemp: {name}: {e}");
                return 1;
            }
        }
    }
    1
}

/// Breaks long lines at `-w` columns (default 80); with `-s` at the last space before it.
fn fold(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "w") {
        Ok(o) => o,
        Err(e) => return usage(io, "fold", &e),
    };
    let width: usize = match o.value('w').map_or(Ok(80), str::parse) {
        Ok(w) if w > 0 => w,
        _ => return usage(io, "fold", "bad width"),
    };
    let spaces = o.has('s');
    let ok = inputs("fold", &o.operands, io, |_, b, io| {
        let text = String::from_utf8_lossy(&b);
        for line in text.split_inclusive('\n') {
            let (body, nl) = match line.strip_suffix('\n') {
                Some(s) => (s, true),
                None => (line, false),
            };
            let mut chars: Vec<char> = body.chars().collect();
            while chars.len() > width {
                let mut cut = width;
                if spaces {
                    if let Some(p) = chars[..width].iter().rposition(|c| *c == ' ') {
                        cut = p + 1;
                    }
                }
                let head: String = chars.drain(..cut).collect();
                let _ = writeln!(io.out, "{head}");
            }
            let rest: String = chars.into_iter().collect();
            let _ = io.out.write_all(rest.as_bytes());
            if nl {
                let _ = io.out.write_all(b"\n");
            }
        }
    });
    code(ok)
}

/// Joins the lines of the files side by side (`-d` sets the separator, `-s` joins each file's
/// lines into one row instead).
fn paste(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "d") {
        Ok(o) => o,
        Err(e) => return usage(io, "paste", &e),
    };
    let delim = o.value('d').unwrap_or("\t").to_string();
    let mut files: Vec<Vec<String>> = Vec::new();
    let ok = inputs("paste", &o.operands, io, |_, b, _| {
        files.push(
            String::from_utf8_lossy(&b)
                .lines()
                .map(String::from)
                .collect(),
        );
    });
    if o.has('s') {
        for f in &files {
            let _ = writeln!(io.out, "{}", f.join(&delim));
        }
    } else {
        let rows = files.iter().map(Vec::len).max().unwrap_or(0);
        for r in 0..rows {
            let cols: Vec<&str> = files
                .iter()
                .map(|f| f.get(r).map_or("", String::as_str))
                .collect();
            let _ = writeln!(io.out, "{}", cols.join(&delim));
        }
    }
    code(ok)
}

/// Compares two sorted files line by line: columns of lines only in the first, only in the
/// second, and in both. `-1`, `-2`, `-3` hide a column.
fn comm(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "") {
        Ok(o) => o,
        Err(e) => return usage(io, "comm", &e),
    };
    let [a, b] = o.operands.as_slice() else {
        return usage(io, "comm", "needs two files");
    };
    let mut texts = Vec::new();
    let ok = inputs("comm", &[a.clone(), b.clone()], io, |_, bytes, _| {
        texts.push(String::from_utf8_lossy(&bytes).into_owned());
    });
    if !ok || texts.len() != 2 {
        return 1;
    }
    let (x, y): (Vec<&str>, Vec<&str>) = (texts[0].lines().collect(), texts[1].lines().collect());
    let show = [!o.has('1'), !o.has('2'), !o.has('3')];
    let line = |col: usize, s: &str, io: &mut Io| {
        if show[col] {
            let tabs = "\t".repeat(show[..col].iter().filter(|v| **v).count());
            let _ = writeln!(io.out, "{tabs}{s}");
        }
    };
    let (mut i, mut j) = (0, 0);
    while i < x.len() || j < y.len() {
        if j >= y.len() || (i < x.len() && x[i] < y[j]) {
            line(0, x[i], io);
            i += 1;
        } else if i >= x.len() || y[j] < x[i] {
            line(1, y[j], io);
            j += 1;
        } else {
            line(2, x[i], io);
            i += 1;
            j += 1;
        }
    }
    0
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_encode(d: &[u8]) -> String {
    let mut s = String::with_capacity(d.len().div_ceil(3) * 4);
    for c in d.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for k in 0..4 {
            if k <= c.len() {
                s.push(B64[(n >> (18 - 6 * k) & 63) as usize] as char);
            } else {
                s.push('=');
            }
        }
    }
    s
}

fn b64_decode(t: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let (mut acc, mut bits) = (0u32, 0);
    let mut pad = false;
    for &c in t {
        if c.is_ascii_whitespace() {
            continue;
        }
        if c == b'=' {
            pad = true;
            continue;
        }
        if pad {
            return None;
        }
        let v = B64.iter().position(|&x| x == c)? as u32;
        acc = acc << 6 | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

/// Encodes to base64 in lines of 76 characters (`-w N` changes it, `0` for one line); `-d` decodes.
fn base64(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "w") {
        Ok(o) => o,
        Err(e) => return usage(io, "base64", &e),
    };
    let wrap: usize = match o.value('w').map_or(Ok(76), str::parse) {
        Ok(w) => w,
        Err(_) => return usage(io, "base64", "bad wrap width"),
    };
    let decode = o.has('d');
    let mut bad = false;
    let ok = inputs("base64", &o.operands, io, |_, b, io| {
        if decode {
            match b64_decode(&b) {
                Some(d) => {
                    let _ = io.out.write_all(&d);
                }
                None => {
                    let _ = writeln!(io.err, "base64: invalid input");
                    bad = true;
                }
            }
        } else {
            let e = b64_encode(&b);
            if wrap == 0 {
                let _ = writeln!(io.out, "{e}");
            } else {
                for part in e.as_bytes().chunks(wrap) {
                    let _ = io.out.write_all(part);
                    let _ = io.out.write_all(b"\n");
                }
            }
        }
    });
    code(ok && !bad)
}

/// The POSIX CRC and size of each input: `crc size name`.
fn cksum(args: &[String], io: &mut Io) -> i32 {
    let ok = inputs("cksum", args, io, |name, b, io| {
        let mut table = [0u32; 256];
        for (i, t) in table.iter_mut().enumerate() {
            let mut c = (i as u32) << 24;
            for _ in 0..8 {
                c = if c & 0x8000_0000 != 0 {
                    c << 1 ^ 0x04C1_1DB7
                } else {
                    c << 1
                };
            }
            *t = c;
        }
        let mut crc = 0u32;
        let mut feed = |byte: u8| crc = crc << 8 ^ table[((crc >> 24) as u8 ^ byte) as usize];
        b.iter().for_each(|&x| feed(x));
        let mut n = b.len();
        while n > 0 {
            feed((n & 0xff) as u8);
            n >>= 8;
        }
        if name == "-" {
            let _ = writeln!(io.out, "{} {}", !crc, b.len());
        } else {
            let _ = writeln!(io.out, "{} {} {name}", !crc, b.len());
        }
    });
    code(ok)
}

/// Prints the runs of printable characters (`-n N` long, default 4) found in binary data.
fn strings(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "n") {
        Ok(o) => o,
        Err(e) => return usage(io, "strings", &e),
    };
    let min: usize = match o.value('n').map_or(Ok(4), str::parse) {
        Ok(n) if n > 0 => n,
        _ => return usage(io, "strings", "bad length"),
    };
    let ok = inputs("strings", &o.operands, io, |_, b, io| {
        let mut run: Vec<u8> = Vec::new();
        for &c in b.iter().chain(std::iter::once(&0u8)) {
            if (0x20..0x7f).contains(&c) || c == b'\t' {
                run.push(c);
            } else {
                if run.len() >= min {
                    let _ = io.out.write_all(&run);
                    let _ = io.out.write_all(b"\n");
                }
                run.clear();
            }
        }
    });
    code(ok)
}

/// Process ids whose `/proc` entry matches: the program name (`exact`), or, for `pgrep`, any
/// part of the command line.
fn find_pids(pattern: &str, exact: bool) -> Vec<u32> {
    let Ok(rd) = std::fs::read_dir("/proc") else {
        return Vec::new();
    };
    let mut pids: Vec<u32> = rd
        .filter_map(Result::ok)
        .filter_map(|e| e.file_name().to_string_lossy().parse().ok())
        .filter(|p| {
            let comm = std::fs::read_to_string(format!("/proc/{p}/comm")).unwrap_or_default();
            if exact {
                return comm.trim() == pattern;
            }
            let cmd = std::fs::read(format!("/proc/{p}/cmdline")).unwrap_or_default();
            comm.trim().contains(pattern)
                || String::from_utf8_lossy(&cmd)
                    .replace('\0', " ")
                    .contains(pattern)
        })
        .collect();
    pids.sort_unstable();
    pids
}

fn print_pids(pids: &[u32], io: &mut Io) -> i32 {
    let line: Vec<String> = pids.iter().map(u32::to_string).collect();
    if !line.is_empty() {
        let _ = writeln!(io.out, "{}", line.join(" "));
    }
    i32::from(pids.is_empty())
}

/// The ids of the processes running a program of this exact name.
fn pidof(args: &[String], io: &mut Io) -> i32 {
    let mut all = Vec::new();
    for a in args {
        all.extend(find_pids(crate::base(a), true));
    }
    all.sort_unstable();
    all.dedup();
    print_pids(&all, io)
}

/// The ids of the processes whose name or command line contains the pattern (never itself).
fn pgrep(args: &[String], io: &mut Io) -> i32 {
    let Some(p) = args.iter().find(|a| !a.starts_with('-')) else {
        return usage(io, "pgrep", "missing pattern");
    };
    let me = std::process::id();
    let pids: Vec<u32> = find_pids(p, false)
        .into_iter()
        .filter(|x| *x != me)
        .collect();
    print_pids(&pids, io)
}

fn seconds(s: &str) -> Option<f64> {
    let (num, unit) = match s.chars().last()? {
        'm' => (&s[..s.len() - 1], 60.0),
        'h' => (&s[..s.len() - 1], 3600.0),
        'd' => (&s[..s.len() - 1], 86400.0),
        's' => (&s[..s.len() - 1], 1.0),
        _ => (s, 1.0),
    };
    let v: f64 = num.parse().ok()?;
    (v.is_finite() && v >= 0.0).then_some(v * unit)
}

/// Runs a command and stops it if it takes longer than the given time (exit 124). Otherwise the
/// command's own exit status is returned.
fn timeout(args: &[String], io: &mut Io) -> i32 {
    let (Some(dur), Some(cmd)) = (args.first(), args.get(1)) else {
        return usage(io, "timeout", "usage: timeout DURATION COMMAND [ARGS]");
    };
    let Some(limit) = seconds(dur) else {
        return usage(io, "timeout", &format!("bad duration {dur}"));
    };
    let mut child = match std::process::Command::new(cmd).args(&args[2..]).spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = writeln!(io.err, "timeout: {cmd}: {e}");
            return if e.kind() == std::io::ErrorKind::NotFound {
                127
            } else {
                126
            };
        }
    };
    let start = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(st)) => return st.code().unwrap_or(128 + 9),
            Ok(None) => {}
            Err(_) => return 125,
        }
        if limit > 0.0 && start.elapsed().as_secs_f64() >= limit {
            let _ = child.kill();
            let _ = child.wait();
            return 124;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

#[cfg(test)]
mod tests {
    use crate::testkit::{sh, tmp};

    #[test]
    fn base64_round_trips_and_matches_the_rfc() {
        assert_eq!(sh("base64", "Man").1, "TWFu\n");
        assert_eq!(sh("base64", "Ma").1, "TWE=\n");
        assert_eq!(sh("base64", "M").1, "TQ==\n");
        assert_eq!(sh("base64", "").1, "");
        assert_eq!(sh("base64 -d", "TWFu\nTWE=\n").1, "ManMa");
        assert_eq!(sh("base64 -d", "T!WFu").0, 1);
        let long = "x".repeat(100);
        let enc = sh("base64", &long).1;
        assert_eq!(enc.lines().next().unwrap().len(), 76);
        assert_eq!(sh("base64 -d", &enc).1, long);
        assert_eq!(sh("base64 -w 0", &long).1.lines().count(), 1);
    }

    #[test]
    fn cksum_known_answer() {
        assert_eq!(sh("cksum", "123456789").1, "930766865 9\n");
        assert_eq!(sh("cksum", "").1, "4294967295 0\n");
    }

    #[test]
    fn text_filters() {
        assert_eq!(
            sh("fold -w 4", "abcdefghij\nxy\n").1,
            "abcd\nefgh\nij\nxy\n"
        );
        assert_eq!(
            sh("fold -s -w 8", "aaa bbb ccc ddd\n").1,
            "aaa bbb \nccc ddd\n"
        );
        assert_eq!(sh("strings -n 3", "ab\0hello\x01xyz\0q").1, "hello\nxyz\n");
    }

    #[test]
    fn files_and_comparisons() {
        let d = tmp("extra");
        let (a, b) = (d.join("a"), d.join("b"));
        std::fs::write(&a, "1\n2\n3\n").unwrap();
        std::fs::write(&b, "2\n3\n4\n").unwrap();
        let (a, b) = (a.display().to_string(), b.display().to_string());
        assert_eq!(sh(&format!("paste {a} {b}"), "").1, "1\t2\n2\t3\n3\t4\n");
        assert_eq!(sh(&format!("paste -s -d , {a}"), "").1, "1,2,3\n");
        assert_eq!(sh(&format!("comm {a} {b}"), "").1, "1\n\t\t2\n\t\t3\n\t4\n");
        assert_eq!(sh(&format!("comm -1 -2 {a} {b}"), "").1, "2\n3\n");
        assert_eq!(sh(&format!("stat {a}"), "").0, 0);
        assert!(sh(&format!("stat {a}"), "").1.contains("Size: 6"));
        let link = d.join("l");
        std::os::unix::fs::symlink(&a, &link).unwrap();
        assert_eq!(
            sh(&format!("readlink {}", link.display()), "").1,
            format!("{a}\n")
        );
        assert_eq!(sh(&format!("readlink {a}"), "").0, 1);
        let made = sh(&format!("mktemp {}/t.XXXXXX", d.display()), "").1;
        assert!(std::path::Path::new(made.trim()).is_file());
        let dir = sh(&format!("mktemp -d {}/d.XXXXXX", d.display()), "").1;
        assert!(std::path::Path::new(dir.trim()).is_dir());
        assert_eq!(sh("mktemp abc", "").0, 2);
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn processes_and_timeouts() {
        assert_eq!(sh("pidof no-such-program-here", "").0, 1);
        assert_eq!(sh("pgrep", "").0, 2);
        assert_eq!(sh("timeout 5 true", "").0, 0);
        assert_eq!(sh("timeout 5 false", "").0, 1);
        assert_eq!(sh("timeout 0.2 sleep 5", "").0, 124);
        assert_eq!(sh("timeout x true", "").0, 2);
        assert_eq!(sh("timeout 1 no-such-program-here", "").0, 127);
    }
}
