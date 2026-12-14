//! More text and file tools: yes, tac, rev, nl, cmp, sha256sum, nproc.

use crate::{code, inputs, Applet, Io, Opts};

pub(crate) const TABLE: [(&str, Applet); 7] = [
    ("yes", yes),
    ("tac", tac),
    ("rev", rev),
    ("nl", nl),
    ("cmp", cmp),
    ("sha256sum", sha256sum),
    ("nproc", nproc),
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
}
