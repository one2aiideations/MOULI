//! More text and file tools: yes, tac, rev, nl, cmp, sha256sum, nproc, printf, od, id, whoami, du, diff.

use crate::{code, inputs, Applet, Io, Opts};

pub(crate) const TABLE: [(&str, Applet); 15] = [
    ("yes", yes),
    ("tac", tac),
    ("rev", rev),
    ("nl", nl),
    ("cmp", cmp),
    ("sha256sum", sha256sum),
    ("nproc", nproc),
    ("printf", printf),
    ("od", od),
    ("id", id),
    ("whoami", whoami),
    ("du", du),
    ("diff", diff),
    ("expr", expr),
    ("cal", cal),
];

fn lines_of(b: &[u8]) -> Vec<&[u8]> {
    let mut v: Vec<&[u8]> = b.split(|&c| c == b'\n').collect();
    if v.last().is_some_and(|l| l.is_empty()) {
        v.pop();
    }
    v
}

/// Repeats its words (or `y`) until the reader closes the pipe.
fn yes(args: &[String], io: &mut Io) -> i32 {
    let line = if args.is_empty() {
        "y\n".to_string()
    } else {
        format!("{}\n", args.join(" "))
    };
    // A block of lines per write keeps it fast; a closed pipe ends it.
    let block = line.repeat((8192 / line.len()).max(1));
    while io.out.write_all(block.as_bytes()).is_ok() {}
    0
}

fn tac(args: &[String], io: &mut Io) -> i32 {
    let ok = inputs("tac", args, io, |_, b, io| {
        for l in lines_of(&b).into_iter().rev() {
            let _ = io.out.write_all(l);
            let _ = io.out.write_all(b"\n");
        }
    });
    code(ok)
}

/// Reverses each line by characters (bytes that are not text stay in their order).
fn rev(args: &[String], io: &mut Io) -> i32 {
    let ok = inputs("rev", args, io, |_, b, io| {
        for l in lines_of(&b) {
            match std::str::from_utf8(l) {
                Ok(s) => {
                    let r: String = s.chars().rev().collect();
                    let _ = writeln!(io.out, "{r}");
                }
                Err(_) => {
                    let r: Vec<u8> = l.iter().rev().copied().collect();
                    let _ = io.out.write_all(&r);
                    let _ = io.out.write_all(b"\n");
                }
            }
        }
    });
    code(ok)
}

/// Numbers the non-empty lines (`-b a` numbers all of them).
fn nl(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "b") {
        Ok(o) => o,
        Err(e) => {
            let _ = writeln!(io.err, "nl: {e}");
            return 2;
        }
    };
    let all = o.value('b') == Some("a");
    let mut n = 0u64;
    let ok = inputs("nl", &o.operands, io, |_, b, io| {
        for l in lines_of(&b) {
            if l.is_empty() && !all {
                let _ = io.out.write_all(b"\n");
                continue;
            }
            n += 1;
            let _ = write!(io.out, "{n:>6}\t");
            let _ = io.out.write_all(l);
            let _ = io.out.write_all(b"\n");
        }
    });
    code(ok)
}

/// Compares two files byte by byte: 0 same, 1 different, 2 trouble.
fn cmp(args: &[String], io: &mut Io) -> i32 {
    let [a, b] = args else {
        let _ = writeln!(io.err, "usage: cmp FILE1 FILE2");
        return 2;
    };
    let (x, y) = match (std::fs::read(a), std::fs::read(b)) {
        (Ok(x), Ok(y)) => (x, y),
        (Err(e), _) => {
            let _ = writeln!(io.err, "cmp: {a}: {e}");
            return 2;
        }
        (_, Err(e)) => {
            let _ = writeln!(io.err, "cmp: {b}: {e}");
            return 2;
        }
    };
    if let Some(i) = x.iter().zip(&y).position(|(p, q)| p != q) {
        let line = x[..i].iter().filter(|&&c| c == b'\n').count() + 1;
        let _ = writeln!(io.out, "{a} {b} differ: byte {}, line {line}", i + 1);
        return 1;
    }
    if x.len() != y.len() {
        let shorter = if x.len() < y.len() { a } else { b };
        let _ = writeln!(io.err, "cmp: EOF on {shorter}");
        return 1;
    }
    0
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// SHA-256 (FIPS 180-4).
pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for block in msg.chunks(64) {
        let mut w = [0u32; 64];
        for (i, c) in block.chunks(4).enumerate() {
            w[i] = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7]
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [
                t1.wrapping_add(t2),
                v[0],
                v[1],
                v[2],
                v[3].wrapping_add(t1),
                v[4],
                v[5],
                v[6],
            ];
        }
        for (a, b) in h.iter_mut().zip(v) {
            *a = a.wrapping_add(b);
        }
    }
    let mut out = [0u8; 32];
    for (i, x) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&x.to_be_bytes());
    }
    out
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// `sha256sum [FILE...]` prints `HASH  NAME`; `-c FILE` checks a list written that way.
fn sha256sum(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "") {
        Ok(o) => o,
        Err(e) => {
            let _ = writeln!(io.err, "sha256sum: {e}");
            return 2;
        }
    };
    if o.has('c') {
        let mut failed = 0;
        let ok = inputs("sha256sum", &o.operands, io, |_, list, io| {
            for l in String::from_utf8_lossy(&list).lines() {
                let Some((want, name)) = l.split_once("  ") else {
                    continue;
                };
                let good = std::fs::read(name)
                    .map(|b| hex(&sha256(&b)) == want.to_lowercase())
                    .unwrap_or(false);
                let _ = writeln!(io.out, "{name}: {}", if good { "OK" } else { "FAILED" });
                failed += i32::from(!good);
            }
        });
        return if !ok || failed > 0 { 1 } else { 0 };
    }
    let ok = inputs("sha256sum", &o.operands, io, |name, b, io| {
        let _ = writeln!(io.out, "{}  {name}", hex(&sha256(&b)));
    });
    code(ok)
}

/// The number of processors this program may use.
fn nproc(_: &[String], io: &mut Io) -> i32 {
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    let _ = writeln!(io.out, "{n}");
    0
}

/// Reads `\n`, `\t`, `\\`, `\0`, `\xHH` and `\NNN` (octal) escapes.
fn unescape(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] != b'\\' || i + 1 >= b.len() {
            out.push(b[i]);
            i += 1;
            continue;
        }
        i += 1;
        match b[i] {
            b'n' => out.push(b'\n'),
            b't' => out.push(b'\t'),
            b'r' => out.push(b'\r'),
            b'\\' => out.push(b'\\'),
            b'x' => {
                let hex: String = b[i + 1..]
                    .iter()
                    .take(2)
                    .take_while(|c| c.is_ascii_hexdigit())
                    .map(|&c| c as char)
                    .collect();
                match u8::from_str_radix(&hex, 16) {
                    Ok(v) if !hex.is_empty() => {
                        out.push(v);
                        i += hex.len();
                    }
                    _ => out.extend_from_slice(b"\\x"),
                }
            }
            b'0'..=b'7' => {
                let oct: String = b[i..]
                    .iter()
                    .take(3)
                    .take_while(|c| (b'0'..=b'7').contains(c))
                    .map(|&c| c as char)
                    .collect();
                out.push(u8::from_str_radix(&oct, 8).unwrap_or(0));
                i += oct.len() - 1;
            }
            c => {
                out.push(b'\\');
                out.push(c);
            }
        }
        i += 1;
    }
    out
}

/// `printf FORMAT [ARG...]`: %s %d %i %u %x %X %o %c %% with `-`, `0`, width and (for %s)
/// precision. The format is reused while arguments remain.
fn printf(args: &[String], io: &mut Io) -> i32 {
    let Some((fmt, rest)) = args.split_first() else {
        let _ = writeln!(io.err, "usage: printf FORMAT [ARGUMENT...]");
        return 2;
    };
    let fmt = unescape(fmt);
    let mut next = 0;
    let mut status = 0;
    loop {
        let used_before = next;
        let mut i = 0;
        while i < fmt.len() {
            if fmt[i] != b'%' {
                let _ = io.out.write_all(&fmt[i..=i]);
                i += 1;
                continue;
            }
            i += 1;
            if fmt.get(i) == Some(&b'%') {
                let _ = io.out.write_all(b"%");
                i += 1;
                continue;
            }
            let (mut left, mut zero) = (false, false);
            while let Some(&f) = fmt.get(i) {
                match f {
                    b'-' => left = true,
                    b'0' => zero = true,
                    _ => break,
                }
                i += 1;
            }
            let num = |i: &mut usize| {
                let st = *i;
                while fmt.get(*i).is_some_and(u8::is_ascii_digit) {
                    *i += 1;
                }
                std::str::from_utf8(&fmt[st..*i])
                    .ok()
                    .and_then(|t| t.parse::<usize>().ok())
            };
            let width = num(&mut i).unwrap_or(0);
            let prec = if fmt.get(i) == Some(&b'.') {
                i += 1;
                Some(num(&mut i).unwrap_or(0))
            } else {
                None
            };
            let Some(&conv) = fmt.get(i) else {
                let _ = writeln!(io.err, "printf: incomplete conversion");
                return 1;
            };
            i += 1;
            let arg = rest.get(next).map(String::as_str);
            next += 1;
            let int = |a: Option<&str>, status: &mut i32| -> i64 {
                let a = a.unwrap_or("0");
                let v = if let Some(h) = a.strip_prefix("0x") {
                    i64::from_str_radix(h, 16).ok()
                } else if let Some(c) = a.strip_prefix('\'') {
                    c.chars().next().map(|c| i64::from(u32::from(c)))
                } else {
                    a.parse::<i64>().ok()
                };
                v.unwrap_or_else(|| {
                    *status = 1;
                    0
                })
            };
            let text = match conv {
                b's' => {
                    let t = arg.unwrap_or("");
                    match prec {
                        Some(p) => t.chars().take(p).collect(),
                        None => t.to_string(),
                    }
                }
                b'c' => arg
                    .unwrap_or("")
                    .chars()
                    .next()
                    .map(String::from)
                    .unwrap_or_default(),
                b'd' | b'i' => int(arg, &mut status).to_string(),
                b'u' => (int(arg, &mut status) as u64).to_string(),
                b'x' => format!("{:x}", int(arg, &mut status)),
                b'X' => format!("{:X}", int(arg, &mut status)),
                b'o' => format!("{:o}", int(arg, &mut status)),
                other => {
                    let _ = writeln!(io.err, "printf: unknown conversion %{}", other as char);
                    return 1;
                }
            };
            let pad = width.saturating_sub(text.chars().count());
            let numeric = !matches!(conv, b's' | b'c');
            let (lead, trail) = if left {
                (String::new(), " ".repeat(pad))
            } else if zero && numeric {
                let (sign, digits) = text
                    .strip_prefix('-')
                    .map_or(("", text.as_str()), |d| ("-", d));
                let _ = io.out.write_all(sign.as_bytes());
                (format!("{}{digits}", "0".repeat(pad)), String::new())
            } else {
                (format!("{}{text}", " ".repeat(pad)), String::new())
            };
            if left {
                let _ = write!(io.out, "{text}{trail}");
            } else {
                let _ = io.out.write_all(lead.as_bytes());
            }
        }
        if next >= rest.len() || next == used_before {
            break;
        }
    }
    status
}

/// `od [-c|-x] [FILE]`: an octal dump of bytes (`-c` shows characters, `-x` 16-bit hex words).
fn od(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "") {
        Ok(o) => o,
        Err(e) => {
            let _ = writeln!(io.err, "od: {e}");
            return 2;
        }
    };
    let ok = inputs("od", &o.operands, io, |_, b, io| {
        for (n, row) in b.chunks(16).enumerate() {
            let _ = write!(io.out, "{:07o}", n * 16);
            if o.has('c') {
                for &c in row {
                    let s = match c {
                        b'\n' => "\\n".to_string(),
                        b'\t' => "\\t".to_string(),
                        0 => "\\0".to_string(),
                        32..=126 => (c as char).to_string(),
                        _ => format!("{c:03o}"),
                    };
                    let _ = write!(io.out, " {s:>3}");
                }
            } else if o.has('x') {
                for w in row.chunks(2) {
                    let v = u16::from(w[0]) | w.get(1).map_or(0, |&h| u16::from(h) << 8);
                    let _ = write!(io.out, " {v:04x}");
                }
            } else {
                for w in row.chunks(2) {
                    let v = u16::from(w[0]) | w.get(1).map_or(0, |&h| u16::from(h) << 8);
                    let _ = write!(io.out, " {v:06o}");
                }
            }
            let _ = writeln!(io.out);
        }
        let _ = writeln!(io.out, "{:07o}", b.len());
    });
    code(ok)
}

/// The user and group ids of this process, from /proc/self/status.
fn ids() -> Option<(u32, u32)> {
    let st = std::fs::read_to_string("/proc/self/status").ok()?;
    let field = |k: &str| -> Option<u32> {
        st.lines()
            .find_map(|l| l.strip_prefix(k))?
            .split_whitespace()
            .next()?
            .parse()
            .ok()
    };
    Some((field("Uid:")?, field("Gid:")?))
}

/// The name for `id` in an /etc/passwd or /etc/group style file.
fn name_of(file: &str, id: u32) -> Option<String> {
    std::fs::read_to_string(file).ok()?.lines().find_map(|l| {
        let f: Vec<&str> = l.split(':').collect();
        (f.len() > 2 && f[2].parse::<u32>().ok() == Some(id)).then(|| f[0].to_string())
    })
}

fn id(_: &[String], io: &mut Io) -> i32 {
    let Some((u, g)) = ids() else {
        let _ = writeln!(io.err, "id: cannot read /proc/self/status");
        return 1;
    };
    let un = name_of("/etc/passwd", u).map_or(String::new(), |n| format!("({n})"));
    let gn = name_of("/etc/group", g).map_or(String::new(), |n| format!("({n})"));
    let _ = writeln!(io.out, "uid={u}{un} gid={g}{gn}");
    0
}

fn whoami(_: &[String], io: &mut Io) -> i32 {
    match ids() {
        Some((u, _)) => {
            let _ = writeln!(
                io.out,
                "{}",
                name_of("/etc/passwd", u).unwrap_or_else(|| u.to_string())
            );
            0
        }
        None => {
            let _ = writeln!(io.err, "whoami: cannot read /proc/self/status");
            1
        }
    }
}

/// Total size of a file or folder, counted by file length (links are not followed).
fn tree_size(p: &std::path::Path, show: &mut dyn FnMut(&std::path::Path, u64)) -> u64 {
    let Ok(m) = std::fs::symlink_metadata(p) else {
        return 0;
    };
    if !m.is_dir() {
        return m.len();
    }
    let mut total = 0;
    if let Ok(rd) = std::fs::read_dir(p) {
        let mut kids: Vec<_> = rd.flatten().map(|e| e.path()).collect();
        kids.sort();
        for k in kids {
            total += tree_size(&k, show);
        }
    }
    show(p, total);
    total
}

fn human(n: u64) -> String {
    let mut v = n as f64;
    for u in ["", "K", "M", "G", "T"] {
        if v < 1024.0 || u == "T" {
            return if u.is_empty() {
                format!("{n}")
            } else {
                format!("{v:.1}{u}")
            };
        }
        v /= 1024.0;
    }
    unreachable!()
}

/// `du [-s] [-h] [PATH...]`: sizes by file length (not disk blocks), in KiB unless `-h`.
fn du(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "") {
        Ok(o) => o,
        Err(e) => {
            let _ = writeln!(io.err, "du: {e}");
            return 2;
        }
    };
    let paths = if o.operands.is_empty() {
        vec![".".to_string()]
    } else {
        o.operands.clone()
    };
    let fmt = |n: u64| {
        if o.has('h') {
            human(n)
        } else {
            n.div_ceil(1024).to_string()
        }
    };
    let mut ok = true;
    for p in &paths {
        let path = std::path::Path::new(p);
        if std::fs::symlink_metadata(path).is_err() {
            let _ = writeln!(io.err, "du: {p}: no such file or directory");
            ok = false;
            continue;
        }
        let mut lines: Vec<(String, u64)> = Vec::new();
        let total = tree_size(path, &mut |d, n| lines.push((d.display().to_string(), n)));
        if !o.has('s') {
            for (d, n) in &lines {
                let _ = writeln!(io.out, "{}\t{d}", fmt(*n));
            }
            if !path.is_dir() {
                let _ = writeln!(io.out, "{}\t{p}", fmt(total));
            }
        } else {
            let _ = writeln!(io.out, "{}\t{p}", fmt(total));
        }
    }
    code(ok)
}

/// `diff FILE1 FILE2` in the traditional format (`1c1`, `2d1`, `3a4`); `-q` only says whether
/// they differ. Exit 0 same, 1 different, 2 trouble. Files of more than 4000 lines are compared
/// only for equality.
fn diff(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "") {
        Ok(o) => o,
        Err(e) => {
            let _ = writeln!(io.err, "diff: {e}");
            return 2;
        }
    };
    let [a, b] = o.operands.as_slice() else {
        let _ = writeln!(io.err, "usage: diff [-q] FILE1 FILE2");
        return 2;
    };
    let (x, y) = match (std::fs::read(a), std::fs::read(b)) {
        (Ok(x), Ok(y)) => (x, y),
        (Err(e), _) => {
            let _ = writeln!(io.err, "diff: {a}: {e}");
            return 2;
        }
        (_, Err(e)) => {
            let _ = writeln!(io.err, "diff: {b}: {e}");
            return 2;
        }
    };
    if x == y {
        return 0;
    }
    if o.has('q') {
        let _ = writeln!(io.out, "Files {a} and {b} differ");
        return 1;
    }
    let (p, q) = (lines_of(&x), lines_of(&y));
    if p.len() > 4000 || q.len() > 4000 {
        let _ = writeln!(io.out, "Files {a} and {b} differ (too long to list)");
        return 1;
    }
    // Longest common subsequence table, then walk it to find the changed stretches.
    let (n, m) = (p.len(), q.len());
    let mut t = vec![vec![0u32; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            t[i][j] = if p[i] == q[j] {
                t[i + 1][j + 1] + 1
            } else {
                t[i + 1][j].max(t[i][j + 1])
            };
        }
    }
    let range = |from: usize, to: usize| match to - from {
        1 => format!("{}", from + 1),
        _ => format!("{},{}", from + 1, to),
    };
    let (mut i, mut j) = (0, 0);
    while i < n || j < m {
        if i < n && j < m && p[i] == q[j] {
            i += 1;
            j += 1;
            continue;
        }
        let (si, sj) = (i, j);
        while (i < n || j < m) && !(i < n && j < m && p[i] == q[j]) {
            if j >= m || (i < n && t[i + 1][j] >= t[i][j + 1]) {
                i += 1;
            } else {
                j += 1;
            }
        }
        let head = match (i > si, j > sj) {
            (true, true) => format!("{}c{}", range(si, i), range(sj, j)),
            (true, false) => format!("{}d{}", range(si, i), sj),
            _ => format!("{}a{}", si, range(sj, j)),
        };
        let _ = writeln!(io.out, "{head}");
        for l in &p[si..i] {
            let _ = io.out.write_all(b"< ");
            let _ = io.out.write_all(l);
            let _ = io.out.write_all(b"\n");
        }
        if i > si && j > sj {
            let _ = writeln!(io.out, "---");
        }
        for l in &q[sj..j] {
            let _ = io.out.write_all(b"> ");
            let _ = io.out.write_all(l);
            let _ = io.out.write_all(b"\n");
        }
    }
    1
}

/// `expr A OP B`: `+ - * / %`, the comparisons `< <= = != >= >`, `length S`, `substr S POS LEN`.
/// Prints the result; exit 0 unless it is 0 or empty (so `expr` works in `if`), 2 for a bad
/// expression.
fn expr(args: &[String], io: &mut Io) -> i32 {
    let n = |s: &str| s.parse::<i64>().ok();
    let out: Result<String, String> = match args {
        [a] => Ok(a.clone()),
        [f, s] if f == "length" => Ok(s.chars().count().to_string()),
        [f, s, p, l] if f == "substr" => match (n(p), n(l)) {
            (Some(p), Some(l)) if p >= 1 && l >= 0 => {
                Ok(s.chars().skip(p as usize - 1).take(l as usize).collect())
            }
            _ => Err("substr needs a position from 1 and a length".into()),
        },
        [a, op, b] => match (op.as_str(), n(a), n(b)) {
            ("+", Some(x), Some(y)) => x
                .checked_add(y)
                .map(|v| v.to_string())
                .ok_or("overflow".into()),
            ("-", Some(x), Some(y)) => x
                .checked_sub(y)
                .map(|v| v.to_string())
                .ok_or("overflow".into()),
            ("*", Some(x), Some(y)) => x
                .checked_mul(y)
                .map(|v| v.to_string())
                .ok_or("overflow".into()),
            ("/" | "%", Some(_), Some(0)) => Err("division by zero".into()),
            ("/", Some(x), Some(y)) => x
                .checked_div(y)
                .map(|v| v.to_string())
                .ok_or("overflow".into()),
            ("%", Some(x), Some(y)) => x
                .checked_rem(y)
                .map(|v| v.to_string())
                .ok_or("overflow".into()),
            ("<" | "<=" | "=" | "!=" | ">=" | ">", _, _) => {
                let ord = match (n(a), n(b)) {
                    (Some(x), Some(y)) => x.cmp(&y),
                    _ => a.cmp(b),
                };
                let yes = match op.as_str() {
                    "<" => ord.is_lt(),
                    "<=" => ord.is_le(),
                    "=" => ord.is_eq(),
                    "!=" => ord.is_ne(),
                    ">=" => ord.is_ge(),
                    _ => ord.is_gt(),
                };
                Ok(u8::from(yes).to_string())
            }
            _ => Err("syntax error".into()),
        },
        _ => Err("syntax error".into()),
    };
    match out {
        Ok(v) => {
            let _ = writeln!(io.out, "{v}");
            i32::from(v.is_empty() || v == "0")
        }
        Err(e) => {
            let _ = writeln!(io.err, "expr: {e}");
            2
        }
    }
}

/// `cal [MONTH YEAR]`: a month calendar, weeks starting on Sunday (this month, in UTC, with no
/// arguments).
fn cal(args: &[String], io: &mut Io) -> i32 {
    let (m, y) = match args {
        [] => {
            let days = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| (d.as_secs() / 86400) as i64);
            let (y, m, _) = civil(days);
            (m, y)
        }
        [m, y] => match (m.parse::<i64>(), y.parse::<i64>()) {
            (Ok(m), Ok(y)) if (1..=12).contains(&m) && (1..=9999).contains(&y) => (m, y),
            _ => {
                let _ = writeln!(io.err, "cal: month 1-12 and year 1-9999");
                return 2;
            }
        },
        _ => {
            let _ = writeln!(io.err, "usage: cal [MONTH YEAR]");
            return 2;
        }
    };
    const NAMES: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let len = match m {
        2 if leap => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    let first = (days_from_civil(y, m, 1) + 4).rem_euclid(7); // 1970-01-01 was a Thursday; 0 = Sunday
    let title = format!("{} {y}", NAMES[(m - 1) as usize]);
    let _ = writeln!(io.out, "{}", format!("{title:^20}").trim_end());
    let _ = writeln!(io.out, "Su Mo Tu We Th Fr Sa");
    let mut line = "   ".repeat(first as usize);
    for d in 1..=len {
        line.push_str(&format!("{d:>2} "));
        if (first + d) % 7 == 0 {
            let _ = writeln!(io.out, "{}", line.trim_end());
            line.clear();
        }
    }
    if !line.is_empty() {
        let _ = writeln!(io.out, "{}", line.trim_end());
    }
    0
}

/// Days since 1970-01-01 for a civil date (proleptic Gregorian).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The civil date of a day count since 1970-01-01.
fn civil(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{sh, tmp};
    use std::io::Write;

    #[test]
    fn sha256_known_answers() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // 56 bytes: the padding spills into a second block.
        assert_eq!(
            hex(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn text_tools() {
        assert_eq!(sh("tac", "a\nb\nc\n").1, "c\nb\na\n");
        assert_eq!(sh("rev", "abc\nhéllo\n").1, "cba\nolléh\n");
        assert_eq!(sh("nl", "a\n\nb\n").1, "     1\ta\n\n     2\tb\n");
        assert_eq!(sh("nl -b a", "a\n\n").1, "     1\ta\n     2\t\n");
        assert_eq!(
            sh("sha256sum", "abc").1.split(' ').next().unwrap().len(),
            64
        );
        assert!(sh("nproc", "").1.trim().parse::<usize>().unwrap() >= 1);
    }

    #[test]
    fn cmp_and_sha256sum_check() {
        let d = tmp("more");
        let (a, b, c) = (d.join("a"), d.join("b"), d.join("c"));
        std::fs::write(&a, "one\ntwo\n").unwrap();
        std::fs::write(&b, "one\ntwo\n").unwrap();
        std::fs::write(&c, "one\ntXo\n").unwrap();
        let p = |f: &std::path::Path| f.display().to_string();
        assert_eq!(sh(&format!("cmp {} {}", p(&a), p(&b)), "").0, 0);
        let (st, out, _) = sh(&format!("cmp {} {}", p(&a), p(&c)), "");
        assert_eq!(st, 1);
        assert!(out.contains("byte 6, line 2"), "{out}");
        let list = sh(&format!("sha256sum {}", p(&a)), "").1;
        let l = d.join("list");
        std::fs::write(&l, &list).unwrap();
        let (st, out, _) = sh(&format!("sha256sum -c {}", p(&l)), "");
        assert_eq!((st, out.contains("OK")), (0, true), "{out}");
        std::fs::write(&a, "changed\n").unwrap();
        assert_eq!(sh(&format!("sha256sum -c {}", p(&l)), "").0, 1);
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn yes_stops_when_the_pipe_closes() {
        struct Shut(usize);
        impl Write for Shut {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                if self.0 == 0 {
                    return Err(std::io::ErrorKind::BrokenPipe.into());
                }
                self.0 -= 1;
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut inp: &[u8] = b"";
        let (mut out, mut err) = (Shut(3), Vec::new());
        let mut io = Io {
            inp: &mut inp,
            out: &mut out,
            err: &mut err,
        };
        assert_eq!(yes(&["no".into()], &mut io), 0);
    }

    #[test]
    fn printf_formats_and_reuses_the_format() {
        assert_eq!(sh("printf %s-%d\\n a 5", "").1, "a-5\n");
        assert_eq!(
            sh("printf %5s|%-5s|%05d\\n ab cd 42", "").1,
            "   ab|cd   |00042\n"
        );
        assert_eq!(sh("printf %x,%o,%c 255 8 xyz", "").1, "ff,10,x");
        assert_eq!(sh("printf [%s]\\n a b c", "").1, "[a]\n[b]\n[c]\n");
        assert_eq!(sh("printf 100%%", "").1, "100%");
        assert_eq!(sh("printf %.2s abcdef", "").1, "ab");
        assert_eq!(sh("printf %d notanumber", "").0, 1);
        assert_eq!(sh("printf a\\x41\\101", "").1, "aAA");
    }

    #[test]
    fn od_dumps_bytes() {
        assert_eq!(sh("od -c", "ab\n").1, "0000000   a   b  \\n\n0000003\n");
        assert_eq!(sh("od -x", "ab").1, "0000000 6261\n0000002\n");
    }

    #[test]
    fn id_whoami_and_du() {
        assert!(sh("id", "").1.starts_with("uid="));
        assert!(!sh("whoami", "").1.trim().is_empty());
        let d = tmp("du");
        std::fs::create_dir_all(d.join("sub")).unwrap();
        std::fs::write(d.join("a"), vec![0u8; 3000]).unwrap();
        std::fs::write(d.join("sub/b"), vec![0u8; 1000]).unwrap();
        let (_, out, _) = sh(&format!("du -s {}", d.display()), "");
        assert!(out.starts_with("4\t"), "{out}");
        let (_, out, _) = sh(&format!("du {}", d.display()), "");
        assert_eq!(out.lines().count(), 2, "{out}");
        assert_eq!(sh("du /no/such/place", "").0, 1);
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn diff_lists_changes_in_the_traditional_format() {
        let d = tmp("diff");
        let (a, b) = (d.join("a"), d.join("b"));
        std::fs::write(&a, "one\ntwo\nthree\nfour\n").unwrap();
        std::fs::write(&b, "one\n2\nthree\nfour\nfive\n").unwrap();
        let (st, out, _) = sh(&format!("diff {} {}", a.display(), b.display()), "");
        assert_eq!(st, 1);
        assert_eq!(out, "2c2\n< two\n---\n> 2\n4a5\n> five\n");
        std::fs::write(&b, "one\nthree\nfour\n").unwrap();
        let (_, out, _) = sh(&format!("diff {} {}", a.display(), b.display()), "");
        assert_eq!(out, "2d1\n< two\n");
        assert_eq!(
            sh(&format!("diff {} {}", a.display(), a.display()), "").0,
            0
        );
        let (st, out, _) = sh(&format!("diff -q {} {}", a.display(), b.display()), "");
        assert_eq!((st, out.starts_with("Files")), (1, true));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn expr_computes_and_compares() {
        assert_eq!(sh("expr 2 + 3", "").1, "5\n");
        assert_eq!(sh("expr 7 % 4", "").1, "3\n");
        assert_eq!(sh("expr 10 / 3", "").1, "3\n");
        assert_eq!(sh("expr 2 < 10", "").1, "1\n");
        assert_eq!(sh("expr abc < abd", "").1, "1\n");
        assert_eq!(sh("expr length hello", "").1, "5\n");
        assert_eq!(sh("expr substr hello 2 3", "").1, "ell\n");
        assert_eq!(sh("expr 1 - 1", "").0, 1, "a zero result is exit 1");
        assert_eq!(sh("expr 1 / 0", "").0, 2);
        assert_eq!(sh("expr 1 +", "").0, 2);
        assert_eq!(sh("expr 9223372036854775807 + 1", "").0, 2);
    }

    #[test]
    fn cal_draws_a_month() {
        let (_, out, _) = sh("cal 2 2024", "");
        assert_eq!(
            out,
            "   February 2024\nSu Mo Tu We Th Fr Sa\n             1  2  3\n 4  5  6  7  8  9 10\n11 12 13 14 15 16 17\n18 19 20 21 22 23 24\n25 26 27 28 29\n"
        );
        assert!(sh("cal 12 2026", "").1.contains("December 2026"));
        assert_eq!(sh("cal 13 2026", "").0, 2);
        assert_eq!(civil(days_from_civil(2026, 12, 15)), (2026, 12, 15));
    }
}
