//! Commands that read and reshape text: cat, echo, head, tail, wc, sort, uniq, tr, cut, tee, seq, tac.

use crate::{code, inputs, Applet, Io, Opts};
use std::io::Write;

pub(crate) const TABLE: [(&str, Applet); 11] = [
    ("cat", cat),
    ("echo", echo),
    ("head", head),
    ("tail", tail),
    ("wc", wc),
    ("sort", sort),
    ("uniq", uniq),
    ("tr", tr),
    ("cut", cut),
    ("tee", tee),
    ("seq", seq),
];

fn bad(io: &mut Io, cmd: &str, msg: &str) -> i32 {
    let _ = writeln!(io.err, "{cmd}: {msg}");
    2
}

fn lines_of(b: &[u8]) -> Vec<&[u8]> {
    let mut v: Vec<&[u8]> = b.split(|&c| c == b'\n').collect();
    if v.last().is_some_and(|l| l.is_empty()) {
        v.pop();
    }
    v
}

fn cat(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "") {
        Ok(o) => o,
        Err(e) => return bad(io, "cat", &e),
    };
    let number = o.has('n');
    let mut n = 0usize;
    code(inputs("cat", &o.operands, io, |_, b, io| {
        if number {
            for l in lines_of(&b) {
                n += 1;
                let _ = write!(io.out, "{n:>6}\t");
                let _ = io.out.write_all(l);
                let _ = io.out.write_all(b"\n");
            }
        } else {
            let _ = io.out.write_all(&b);
        }
    }))
}

fn echo(args: &[String], io: &mut Io) -> i32 {
    let (nl, rest) = match args.first().map(String::as_str) {
        Some("-n") => (false, &args[1..]),
        _ => (true, args),
    };
    let _ = io.out.write_all(rest.join(" ").as_bytes());
    if nl {
        let _ = io.out.write_all(b"\n");
    }
    0
}

/// `-n N` / `-N` as a count, or the default 10.
fn count(o: &Opts, args: &[String]) -> Result<usize, String> {
    if let Some(v) = o.value('n') {
        return v
            .trim_start_matches('+')
            .parse()
            .map_err(|_| format!("bad count {v}"));
    }
    for a in args {
        if a.len() > 1 && a.starts_with('-') && a[1..].chars().all(|c| c.is_ascii_digit()) {
            return a[1..].parse().map_err(|_| format!("bad count {a}"));
        }
    }
    Ok(10)
}

fn numeric_flags_removed(args: &[String]) -> Vec<String> {
    args.iter()
        .filter(|a| {
            !(a.len() > 1 && a.starts_with('-') && a[1..].chars().all(|c| c.is_ascii_digit()))
        })
        .cloned()
        .collect()
}

fn head(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(&numeric_flags_removed(args), "n") {
        Ok(o) => o,
        Err(e) => return bad(io, "head", &e),
    };
    let n = match count(&o, args) {
        Ok(n) => n,
        Err(e) => return bad(io, "head", &e),
    };
    let many = o.operands.len() > 1;
    code(inputs("head", &o.operands, io, |name, b, io| {
        if many {
            let _ = writeln!(io.out, "==> {name} <==");
        }
        for l in lines_of(&b).into_iter().take(n) {
            let _ = io.out.write_all(l);
            let _ = io.out.write_all(b"\n");
        }
    }))
}

fn tail(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(&numeric_flags_removed(args), "n") {
        Ok(o) => o,
        Err(e) => return bad(io, "tail", &e),
    };
    let n = match count(&o, args) {
        Ok(n) => n,
        Err(e) => return bad(io, "tail", &e),
    };
    let from_start = o.value('n').is_some_and(|v| v.starts_with('+'));
    let many = o.operands.len() > 1;
    code(inputs("tail", &o.operands, io, |name, b, io| {
        if many {
            let _ = writeln!(io.out, "==> {name} <==");
        }
        let ls = lines_of(&b);
        let skip = if from_start {
            n.saturating_sub(1)
        } else {
            ls.len().saturating_sub(n)
        };
        for l in ls.into_iter().skip(skip) {
            let _ = io.out.write_all(l);
            let _ = io.out.write_all(b"\n");
        }
    }))
}

fn wc(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "") {
        Ok(o) => o,
        Err(e) => return bad(io, "wc", &e),
    };
    let all = !(o.has('l') || o.has('w') || o.has('c'));
    let mut total = (0usize, 0usize, 0usize);
    let many = o.operands.len() > 1;
    let show = |io: &mut Io, c: (usize, usize, usize), name: &str| {
        let mut s = String::new();
        if all || o.has('l') {
            s += &format!("{:>7}", c.0);
        }
        if all || o.has('w') {
            s += &format!("{:>7}", c.1);
        }
        if all || o.has('c') {
            s += &format!("{:>7}", c.2);
        }
        if name.is_empty() || name == "-" {
            let _ = writeln!(io.out, "{s}");
        } else {
            let _ = writeln!(io.out, "{s} {name}");
        }
    };
    let ok = inputs("wc", &o.operands, io, |name, b, io| {
        let c = (
            b.iter().filter(|&&x| x == b'\n').count(),
            b.split(|x| x.is_ascii_whitespace())
                .filter(|w| !w.is_empty())
                .count(),
            b.len(),
        );
        total = (total.0 + c.0, total.1 + c.1, total.2 + c.2);
        show(io, c, name);
    });
    if many {
        show(io, total, "total");
    }
    code(ok)
}

fn leading_number(l: &[u8]) -> f64 {
    let s = String::from_utf8_lossy(l);
    let t = s.trim_start();
    let end = t
        .char_indices()
        .find(|&(i, c)| !(c.is_ascii_digit() || c == '.' || (i == 0 && (c == '-' || c == '+'))))
        .map_or(t.len(), |(i, _)| i);
    t[..end].parse().unwrap_or(0.0)
}

fn sort(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "") {
        Ok(o) => o,
        Err(e) => return bad(io, "sort", &e),
    };
    let mut data = Vec::new();
    let ok = inputs("sort", &o.operands, io, |_, b, _| data.push(b));
    let mut ls: Vec<&[u8]> = data.iter().flat_map(|b| lines_of(b)).collect();
    if o.has('n') {
        ls.sort_by(|a, b| {
            leading_number(a)
                .total_cmp(&leading_number(b))
                .then_with(|| a.cmp(b))
        });
    } else {
        ls.sort();
    }
    if o.has('r') {
        ls.reverse();
    }
    if o.has('u') {
        ls.dedup();
    }
    for l in ls {
        let _ = io.out.write_all(l);
        let _ = io.out.write_all(b"\n");
    }
    code(ok)
}

fn uniq(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "") {
        Ok(o) => o,
        Err(e) => return bad(io, "uniq", &e),
    };
    let mut runs: Vec<(Vec<u8>, usize)> = Vec::new();
    let ok = inputs("uniq", &o.operands, io, |_, b, _| {
        for l in lines_of(&b) {
            match runs.last_mut() {
                Some((p, n)) if p.as_slice() == l => *n += 1,
                _ => runs.push((l.to_vec(), 1)),
            }
        }
    });
    for (l, n) in runs {
        if o.has('d') && n < 2 {
            continue;
        }
        if o.has('c') {
            let _ = write!(io.out, "{n:>7} ");
        }
        let _ = io.out.write_all(&l);
        let _ = io.out.write_all(b"\n");
    }
    code(ok)
}

/// Expands `a-z` ranges and `\n`, `\t`, `\\` in a `tr` set.
fn expand(set: &str) -> Vec<char> {
    let cs: Vec<char> = set.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let mut c = cs[i];
        if c == '\\' && i + 1 < cs.len() {
            i += 1;
            c = match cs[i] {
                'n' => '\n',
                't' => '\t',
                o => o,
            };
        }
        if i + 2 < cs.len() && cs[i + 1] == '-' {
            let end = cs[i + 2];
            if end >= c {
                out.extend((c as u32..=end as u32).filter_map(char::from_u32));
                i += 3;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

fn tr(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "") {
        Ok(o) => o,
        Err(e) => return bad(io, "tr", &e),
    };
    let delete = o.has('d');
    let from = match o.operands.first() {
        Some(s) => expand(s),
        None => return bad(io, "tr", "missing operand"),
    };
    let to = o.operands.get(1).map(|s| expand(s)).unwrap_or_default();
    if !delete && to.is_empty() {
        return bad(io, "tr", "missing second set");
    }
    let mut s = String::new();
    let _ = std::io::Read::read_to_string(io.inp, &mut s);
    let mapped: String = s
        .chars()
        .filter_map(|c| match from.iter().position(|&f| f == c) {
            Some(_) if delete => None,
            Some(i) => Some(*to.get(i).or(to.last()).unwrap_or(&c)),
            None => Some(c),
        })
        .collect();
    let _ = io.out.write_all(mapped.as_bytes());
    0
}

/// `1,3-5,7-` as inclusive 1-based ranges.
fn ranges(spec: &str) -> Option<Vec<(usize, usize)>> {
    spec.split(',')
        .map(|p| match p.split_once('-') {
            None => p.parse().ok().map(|n| (n, n)),
            Some((a, b)) => {
                let lo = if a.is_empty() { 1 } else { a.parse().ok()? };
                let hi = if b.is_empty() {
                    usize::MAX
                } else {
                    b.parse().ok()?
                };
                Some((lo, hi))
            }
        })
        .collect()
}

fn cut(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "dfc") {
        Ok(o) => o,
        Err(e) => return bad(io, "cut", &e),
    };
    let chars_mode = o.value('c').is_some();
    let Some(rs) = o.value('f').or(o.value('c')).and_then(ranges) else {
        return bad(io, "cut", "need -f LIST or -c LIST");
    };
    let delim = o.value('d').and_then(|d| d.chars().next()).unwrap_or('\t');
    let want = |i: usize| rs.iter().any(|&(a, b)| i >= a && i <= b);
    code(inputs("cut", &o.operands, io, |_, b, io| {
        for l in lines_of(&b) {
            let s = String::from_utf8_lossy(l);
            let line = if chars_mode {
                s.chars()
                    .enumerate()
                    .filter(|&(i, _)| want(i + 1))
                    .map(|(_, c)| c)
                    .collect::<String>()
            } else if !s.contains(delim) {
                s.to_string()
            } else {
                s.split(delim)
                    .enumerate()
                    .filter(|&(i, _)| want(i + 1))
                    .map(|(_, f)| f)
                    .collect::<Vec<_>>()
                    .join(&delim.to_string())
            };
            let _ = writeln!(io.out, "{line}");
        }
    }))
}

fn tee(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "") {
        Ok(o) => o,
        Err(e) => return bad(io, "tee", &e),
    };
    let mut b = Vec::new();
    let _ = std::io::Read::read_to_end(io.inp, &mut b);
    let _ = io.out.write_all(&b);
    let mut ok = true;
    for f in &o.operands {
        let r = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .append(o.has('a'))
            .truncate(!o.has('a'))
            .open(f)
            .and_then(|mut h| h.write_all(&b));
        if let Err(e) = r {
            let _ = writeln!(io.err, "tee: {f}: {e}");
            ok = false;
        }
    }
    code(ok)
}

fn seq(args: &[String], io: &mut Io) -> i32 {
    let n: Vec<i64> = args.iter().filter_map(|a| a.parse().ok()).collect();
    if n.is_empty() || n.len() != args.len() || n.len() > 3 {
        return bad(io, "seq", "usage: seq [FIRST [STEP]] LAST");
    }
    let (first, step, last) = match n.as_slice() {
        [l] => (1, 1, *l),
        [f, l] => (*f, 1, *l),
        [f, s, l] => (*f, *s, *l),
        _ => return 2,
    };
    if step == 0 {
        return bad(io, "seq", "step must not be zero");
    }
    let mut i = first;
    while (step > 0 && i <= last) || (step < 0 && i >= last) {
        let _ = writeln!(io.out, "{i}");
        i += step;
    }
    0
}

#[cfg(test)]
mod tests {
    use crate::testkit::sh;

    #[test]
    fn cat_echo_head_tail_wc() {
        assert_eq!(sh("cat", "a\nb\n").1, "a\nb\n");
        assert_eq!(sh("cat -n", "a\nb\n").1, "     1\ta\n     2\tb\n");
        assert_eq!(sh("echo -n hi there", "").1, "hi there");
        assert_eq!(sh("head -n 2", "1\n2\n3\n").1, "1\n2\n");
        assert_eq!(sh("head -1", "1\n2\n3\n").1, "1\n");
        assert_eq!(sh("tail -n 2", "1\n2\n3\n").1, "2\n3\n");
        assert_eq!(sh("tail -n +2", "1\n2\n3\n").1, "2\n3\n");
        assert_eq!(sh("wc", "a b\nc\n").1.trim(), "2      3      6");
        assert_eq!(sh("wc -l", "a\nb\nc\n").1.trim(), "3");
    }

    #[test]
    fn sort_uniq_tr_cut_seq() {
        assert_eq!(sh("sort", "b\na\nc\n").1, "a\nb\nc\n");
        assert_eq!(sh("sort -r", "b\na\nc\n").1, "c\nb\na\n");
        assert_eq!(sh("sort -n", "10\n9\n100\n").1, "9\n10\n100\n");
        assert_eq!(sh("sort -u", "a\nb\na\n").1, "a\nb\n");
        assert_eq!(sh("uniq -c", "a\na\nb\n").1, "      2 a\n      1 b\n");
        assert_eq!(sh("tr a-c A-C", "abcd\n").1, "ABCd\n");
        assert_eq!(sh("tr -d a-b", "abcab\n").1, "c\n");
        assert_eq!(sh("cut -d: -f1,3", "a:b:c\n").1, "a:c\n");
        assert_eq!(sh("cut -c2-3", "abcd\n").1, "bc\n");
        assert_eq!(sh("seq 3", "").1, "1\n2\n3\n");
        assert_eq!(sh("seq 10 -5 0", "").1, "10\n5\n0\n");
    }

    #[test]
    fn missing_files_and_bad_options_fail_plainly() {
        let (c, _, e) = sh("cat /no/such/file", "");
        assert_eq!(c, 1);
        assert!(e.contains("/no/such/file"));
        assert_eq!(sh("seq x", "").0, 2);
        assert_eq!(sh("cut", "").0, 2);
    }
}
