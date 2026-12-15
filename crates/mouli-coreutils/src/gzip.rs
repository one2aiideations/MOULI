//! `gzip`, `gunzip`, `zcat`: the DEFLATE format (RFC 1951) in a gzip wrapper (RFC 1952), written
//! from the two RFCs. Packing uses a hash-chain match search and fixed Huffman codes (smaller
//! than "stored", a little larger than gzip -9); unpacking handles every kind of block.

use crate::{Applet, Io, Opts};

pub(crate) const TABLE: [(&str, Applet); 3] = [("gzip", gzip), ("gunzip", gunzip), ("zcat", zcat)];

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, t) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *t = c;
    }
    !data.iter().fold(!0u32, |c, b| {
        table[((c ^ u32::from(*b)) & 0xff) as usize] ^ (c >> 8)
    })
}

// ---- unpacking ----

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    hold: u32,
    n: u32,
}

impl Bits<'_> {
    fn need(&mut self, k: u32) -> Result<(), String> {
        while self.n < k {
            let b = *self.data.get(self.at).ok_or("the data ends early")?;
            self.at += 1;
            self.hold |= u32::from(b) << self.n;
            self.n += 8;
        }
        Ok(())
    }
    fn get(&mut self, k: u32) -> Result<u32, String> {
        if k == 0 {
            return Ok(0);
        }
        self.need(k)?;
        let v = self.hold & ((1u32 << k) - 1);
        self.hold >>= k;
        self.n -= k;
        Ok(v)
    }
}

/// A canonical Huffman code: how many codes of each length, and the symbols in code order.
struct Huffman {
    count: [u16; 16],
    symbol: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Huffman, String> {
        let mut count = [0u16; 16];
        for &l in lengths {
            count[usize::from(l)] += 1;
        }
        count[0] = 0;
        let mut left = 1i32;
        for c in &count[1..] {
            left = (left << 1) - i32::from(*c);
            if left < 0 {
                return Err("the Huffman code is over-subscribed".into());
            }
        }
        let mut offs = [0usize; 16];
        for l in 1..15 {
            offs[l + 1] = offs[l] + usize::from(count[l]);
        }
        let mut symbol = vec![0u16; lengths.len()];
        for (s, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbol[offs[usize::from(l)]] = s as u16;
                offs[usize::from(l)] += 1;
            }
        }
        Ok(Huffman { count, symbol })
    }

    fn decode(&self, b: &mut Bits) -> Result<u16, String> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= b.get(1)? as i32;
            let c = i32::from(self.count[len]);
            if code - c < first {
                return Ok(self.symbol[(index + (code - first)) as usize]);
            }
            index += c;
            first = (first + c) << 1;
            code <<= 1;
        }
        Err("a bad Huffman code".into())
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

fn fixed_tables() -> (Huffman, Huffman) {
    let mut l = [8u8; 288];
    l[144..256].fill(9);
    l[256..280].fill(7);
    (
        Huffman::new(&l).unwrap_or(Huffman {
            count: [0; 16],
            symbol: vec![],
        }),
        Huffman::new(&[5u8; 30]).unwrap_or(Huffman {
            count: [0; 16],
            symbol: vec![],
        }),
    )
}

/// Output limit for unpacking (a "bomb" guard): 1 GiB.
const MAX_OUT: usize = 1 << 30;

fn inflate(data: &[u8]) -> Result<(Vec<u8>, usize), String> {
    let mut b = Bits {
        data,
        at: 0,
        hold: 0,
        n: 0,
    };
    let mut out: Vec<u8> = Vec::new();
    loop {
        let last = b.get(1)? == 1;
        match b.get(2)? {
            0 => {
                b.hold = 0;
                b.n = 0;
                let (len, nlen) = (
                    u16::from_le_bytes([
                        *data.get(b.at).ok_or("early end")?,
                        *data.get(b.at + 1).ok_or("early end")?,
                    ]),
                    u16::from_le_bytes([
                        *data.get(b.at + 2).ok_or("early end")?,
                        *data.get(b.at + 3).ok_or("early end")?,
                    ]),
                );
                if len != !nlen {
                    return Err("a stored block's length check failed".into());
                }
                let from = b.at + 4;
                let chunk = data
                    .get(from..from + usize::from(len))
                    .ok_or("the data ends early")?;
                out.extend_from_slice(chunk);
                b.at = from + usize::from(len);
            }
            kind @ (1 | 2) => {
                let (lit, dist) = if kind == 1 {
                    fixed_tables()
                } else {
                    let (hlit, hdist, hclen) = (
                        b.get(5)? as usize + 257,
                        b.get(5)? as usize + 1,
                        b.get(4)? as usize + 4,
                    );
                    const ORDER: [usize; 19] = [
                        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                    ];
                    let mut cl = [0u8; 19];
                    for &o in ORDER.iter().take(hclen) {
                        cl[o] = b.get(3)? as u8;
                    }
                    let clh = Huffman::new(&cl)?;
                    let mut lengths = vec![0u8; hlit + hdist];
                    let mut i = 0;
                    while i < hlit + hdist {
                        let s = clh.decode(&mut b)?;
                        let (val, rep) = match s {
                            0..=15 => (s as u8, 1),
                            16 => (
                                *lengths
                                    .get(i.wrapping_sub(1))
                                    .ok_or("a repeat with nothing before it")?,
                                3 + b.get(2)? as usize,
                            ),
                            17 => (0, 3 + b.get(3)? as usize),
                            _ => (0, 11 + b.get(7)? as usize),
                        };
                        if i + rep > lengths.len() {
                            return Err("the code lengths overflow".into());
                        }
                        lengths[i..i + rep].fill(val);
                        i += rep;
                    }
                    (
                        Huffman::new(&lengths[..hlit])?,
                        Huffman::new(&lengths[hlit..])?,
                    )
                };
                loop {
                    let s = lit.decode(&mut b)?;
                    match s {
                        0..=255 => out.push(s as u8),
                        256 => break,
                        257..=285 => {
                            let k = usize::from(s - 257);
                            let len =
                                usize::from(LEN_BASE[k]) + b.get(u32::from(LEN_EXTRA[k]))? as usize;
                            let d = usize::from(dist.decode(&mut b)?);
                            if d >= 30 {
                                return Err("a bad distance code".into());
                            }
                            let back = usize::from(DIST_BASE[d])
                                + b.get(u32::from(DIST_EXTRA[d]))? as usize;
                            if back > out.len() {
                                return Err("a match reaches before the start".into());
                            }
                            for _ in 0..len {
                                out.push(out[out.len() - back]);
                            }
                        }
                        _ => return Err("a bad literal code".into()),
                    }
                    if out.len() > MAX_OUT {
                        return Err("the unpacked data is too large".into());
                    }
                }
            }
            _ => return Err("a bad block type".into()),
        }
        if last {
            // Bits left in the byte are padding; whole bytes still held belong to the trailer.
            let unused = (b.n / 8) as usize;
            return Ok((out, b.at - unused));
        }
    }
}

/// Unpacks one or more gzip members laid end to end.
fn gunzip_bytes(mut data: &[u8]) -> Result<Vec<u8>, String> {
    let mut all = Vec::new();
    while !data.is_empty() {
        if data.len() < 18 || data[0] != 0x1f || data[1] != 0x8b || data[2] != 8 {
            return Err("not in gzip format".into());
        }
        let flags = data[3];
        let mut at = 10;
        if flags & 4 != 0 {
            let n = usize::from(u16::from_le_bytes([
                *data.get(at).ok_or("early end")?,
                *data.get(at + 1).ok_or("early end")?,
            ]));
            at += 2 + n;
        }
        for bit in [8u8, 16] {
            if flags & bit != 0 {
                at += data
                    .get(at..)
                    .and_then(|r| r.iter().position(|b| *b == 0))
                    .ok_or("early end")?
                    + 1;
            }
        }
        if flags & 2 != 0 {
            at += 2;
        }
        let body = data.get(at..).ok_or("the data ends early")?;
        let (out, used) = inflate(body)?;
        let trailer = body.get(used..used + 8).ok_or("the data ends early")?;
        let (crc, size) = (
            u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]),
            u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]),
        );
        if crc != crc32(&out) || size != out.len() as u32 {
            return Err("the checksum does not match: the data is damaged".into());
        }
        all.extend_from_slice(&out);
        data = &body[used + 8..];
    }
    Ok(all)
}

// ---- packing ----

struct BitOut {
    out: Vec<u8>,
    hold: u64,
    n: u32,
}

impl BitOut {
    fn put(&mut self, v: u32, k: u32) {
        self.hold |= u64::from(v) << self.n;
        self.n += k;
        while self.n >= 8 {
            self.out.push(self.hold as u8);
            self.hold >>= 8;
            self.n -= 8;
        }
    }
    /// A Huffman code goes out most significant bit first.
    fn code(&mut self, code: u32, len: u32) {
        let mut rev = 0;
        for i in 0..len {
            rev |= ((code >> i) & 1) << (len - 1 - i);
        }
        self.put(rev, len);
    }
    fn literal(&mut self, s: u32) {
        match s {
            0..=143 => self.code(0x30 + s, 8),
            144..=255 => self.code(0x190 + s - 144, 9),
            256..=279 => self.code(s - 256, 7),
            _ => self.code(0xC0 + s - 280, 8),
        }
    }
}

fn deflate(data: &[u8]) -> Vec<u8> {
    const WINDOW: usize = 32768;
    const HASH: usize = 1 << 15;
    let mut o = BitOut {
        out: Vec::new(),
        hold: 0,
        n: 0,
    };
    o.put(1, 1); // the only block, the last
    o.put(1, 2); // fixed Huffman codes
    let mut head = vec![usize::MAX; HASH];
    let mut prev = vec![usize::MAX; data.len()];
    let hash = |i: usize| -> usize {
        ((usize::from(data[i]) << 10) ^ (usize::from(data[i + 1]) << 5) ^ usize::from(data[i + 2]))
            & (HASH - 1)
    };
    let mut i = 0;
    while i < data.len() {
        let (mut best_len, mut best_back) = (0usize, 0usize);
        if i + 3 <= data.len() {
            let h = hash(i);
            let mut cand = head[h];
            let mut tries = 48;
            while cand != usize::MAX && i - cand <= WINDOW && tries > 0 {
                let max = (data.len() - i).min(258);
                let mut l = 0;
                while l < max && data[cand + l] == data[i + l] {
                    l += 1;
                }
                if l > best_len {
                    (best_len, best_back) = (l, i - cand);
                    if l == max {
                        break;
                    }
                }
                cand = prev[cand];
                tries -= 1;
            }
        }
        let step = if best_len >= 3 {
            let k = LEN_BASE
                .iter()
                .rposition(|b| usize::from(*b) <= best_len)
                .unwrap_or(0);
            o.literal(257 + k as u32);
            o.put(
                (best_len - usize::from(LEN_BASE[k])) as u32,
                u32::from(LEN_EXTRA[k]),
            );
            let d = DIST_BASE
                .iter()
                .rposition(|b| usize::from(*b) <= best_back)
                .unwrap_or(0);
            o.code(d as u32, 5);
            o.put(
                (best_back - usize::from(DIST_BASE[d])) as u32,
                u32::from(DIST_EXTRA[d]),
            );
            best_len
        } else {
            o.literal(u32::from(data[i]));
            1
        };
        #[allow(clippy::needless_range_loop)]
        for j in i..i + step {
            if j + 3 <= data.len() {
                let h = hash(j);
                prev[j] = head[h];
                head[h] = j;
            }
        }
        i += step;
    }
    o.literal(256);
    if o.n > 0 {
        o.put(0, 8 - o.n);
    }
    o.out
}

fn gzip_bytes(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3];
    out.extend_from_slice(&deflate(data));
    out.extend_from_slice(&crc32(data).to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

// ---- commands ----

/// Packs (or with `-d` unpacks) each file in place (`.gz` added or removed, the original removed
/// unless `-k`); `-c` and standard input write to standard output instead.
fn run(args: &[String], io: &mut Io, name: &str, decompress: bool, to_stdout: bool) -> i32 {
    let o = match Opts::parse(args, "") {
        Ok(o) => o,
        Err(e) => {
            let _ = writeln!(io.err, "{name}: {e}");
            return 2;
        }
    };
    let decompress = decompress || o.has('d');
    let to_stdout = to_stdout || o.has('c');
    let keep = o.has('k') || to_stdout;
    let convert = |bytes: &[u8]| -> Result<Vec<u8>, String> {
        if decompress {
            gunzip_bytes(bytes)
        } else {
            Ok(gzip_bytes(bytes))
        }
    };
    if o.operands.is_empty() {
        let mut b = Vec::new();
        let _ = std::io::Read::read_to_end(io.inp, &mut b);
        return match convert(&b) {
            Ok(v) => i32::from(io.out.write_all(&v).is_err()),
            Err(e) => {
                let _ = writeln!(io.err, "{name}: stdin: {e}");
                1
            }
        };
    }
    let mut ok = true;
    for f in &o.operands {
        let result = std::fs::read(f)
            .map_err(|e| e.to_string())
            .and_then(|b| convert(&b))
            .and_then(|v| {
                if to_stdout {
                    return io.out.write_all(&v).map_err(|e| e.to_string());
                }
                let target = if decompress {
                    f.strip_suffix(".gz")
                        .map(String::from)
                        .ok_or("unknown suffix: not .gz")?
                } else {
                    format!("{f}.gz")
                };
                if std::path::Path::new(&target).exists() {
                    return Err(format!("{target} already exists"));
                }
                std::fs::write(&target, v).map_err(|e| e.to_string())?;
                if !keep {
                    std::fs::remove_file(f).map_err(|e| e.to_string())?;
                }
                Ok(())
            });
        if let Err(e) = result {
            let _ = writeln!(io.err, "{name}: {f}: {e}");
            ok = false;
        }
    }
    i32::from(!ok)
}

fn gzip(args: &[String], io: &mut Io) -> i32 {
    run(args, io, "gzip", false, false)
}
fn gunzip(args: &[String], io: &mut Io) -> i32 {
    run(args, io, "gunzip", true, false)
}
fn zcat(args: &[String], io: &mut Io) -> i32 {
    run(args, io, "zcat", true, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{sh, tmp};

    #[test]
    fn crc_known_answer() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn round_trips_of_many_shapes() {
        let mut samples: Vec<Vec<u8>> = vec![vec![], b"a".to_vec(), b"abcabcabcabcabcabc".to_vec()];
        samples.push(vec![0u8; 100_000]);
        samples.push(
            (0..70_000u32)
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
                .collect(),
        );
        samples.push(
            "the quick brown fox jumps over the lazy dog. "
                .repeat(500)
                .into_bytes(),
        );
        for s in samples {
            let z = gzip_bytes(&s);
            assert_eq!(gunzip_bytes(&z).unwrap(), s, "{} bytes", s.len());
        }
        let text = "the quick brown fox jumps over the lazy dog. "
            .repeat(500)
            .into_bytes();
        assert!(gzip_bytes(&text).len() < text.len() / 10);
    }

    #[test]
    fn unpacks_a_dynamic_huffman_block_made_by_the_reference_tool() {
        // `gzip -9 -n` of the text below, made once with the system's gzip.
        let z: [u8; 149] = [
            0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0xad, 0x8c, 0xd9, 0x11,
            0x82, 0x40, 0x10, 0x05, 0xff, 0x8d, 0xe2, 0x45, 0x60, 0x79, 0x1f, 0x11, 0x58, 0x56,
            0x49, 0xf9, 0x65, 0x00, 0xc3, 0xee, 0x70, 0x08, 0xcc, 0xe0, 0xce, 0x2e, 0x88, 0xd1,
            0x4b, 0x10, 0xfc, 0x76, 0x75, 0x77, 0xf6, 0x7c, 0x3d, 0xee, 0x08, 0x49, 0x0c, 0x9d,
            0x7a, 0x6e, 0x0d, 0x2a, 0x98, 0x34, 0x05, 0xe8, 0x28, 0xe8, 0xc8, 0x55, 0xb5, 0xf0,
            0x1a, 0xd9, 0xa2, 0xda, 0x4d, 0x07, 0x0e, 0xc2, 0x1e, 0x54, 0xb2, 0x44, 0x03, 0x59,
            0x03, 0x82, 0xb1, 0x53, 0xf1, 0xe8, 0x39, 0xd8, 0x5c, 0xe5, 0x5c, 0x68, 0x60, 0x90,
            0x4c, 0x71, 0x8e, 0x4a, 0x38, 0x12, 0xd1, 0x38, 0x63, 0x24, 0xf1, 0xba, 0xdc, 0x65,
            0xb3, 0xdd, 0xed, 0x0f, 0xc7, 0xd3, 0xf9, 0x72, 0xa5, 0xdc, 0x79, 0x2e, 0xca, 0xaa,
            0x7e, 0x37, 0x6d, 0x27, 0xda, 0x7f, 0x82, 0xc5, 0x34, 0x8c, 0xdf, 0xe9, 0xb7, 0xfa,
            0x03, 0xd7, 0x02, 0xa0, 0x0a, 0x26, 0x01, 0x00, 0x00,
        ];
        let text = "MOULI runs models on your own machine. ".repeat(3)
            + &"Governed agents ask a second person before anything cannot be undone. ".repeat(2)
            + "0123456789abcdefghijklmnopqrstuvwxyz\n";
        assert_eq!((z[10] >> 1) & 3, 2, "a dynamic block");
        assert_eq!(gunzip_bytes(&z).unwrap(), text.as_bytes());
        // A stored block checks the framing.
        let mut stored = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3, 1, 5, 0, 0xfa, 0xff];
        stored.extend_from_slice(b"hello");
        stored.extend_from_slice(&crc32(b"hello").to_le_bytes());
        stored.extend_from_slice(&5u32.to_le_bytes());
        assert_eq!(gunzip_bytes(&stored).unwrap(), b"hello");
    }

    #[test]
    fn damage_and_nonsense_are_refused() {
        let mut z = gzip_bytes(b"some text some text some text");
        assert!(gunzip_bytes(b"not gzip at all, not at all....").is_err());
        let n = z.len();
        z[n - 5] ^= 1;
        assert!(gunzip_bytes(&z).unwrap_err().contains("checksum"));
        let z = gzip_bytes(b"some text some text some text");
        assert!(gunzip_bytes(&z[..z.len() - 3]).is_err());
        // Two members end to end are both unpacked.
        let mut two = gzip_bytes(b"one ");
        two.extend(gzip_bytes(b"two"));
        assert_eq!(gunzip_bytes(&two).unwrap(), b"one two");
    }

    #[test]
    fn commands_work_on_files_and_pipes() {
        let d = tmp("gz");
        let f = d.join("a.txt");
        std::fs::write(&f, "hello hello hello hello\n").unwrap();
        let name = f.display().to_string();
        assert_eq!(sh(&format!("gzip {name}"), "").0, 0);
        assert!(!f.exists() && d.join("a.txt.gz").exists());
        assert_eq!(
            sh(&format!("zcat {name}.gz"), "").1,
            "hello hello hello hello\n"
        );
        assert_eq!(sh(&format!("gunzip -k {name}.gz"), "").0, 0);
        assert!(f.exists() && d.join("a.txt.gz").exists());
        assert_eq!(sh(&format!("gunzip {name}.gz"), "").0, 1, "target exists");
        assert_eq!(sh(&format!("gunzip {name}"), "").0, 1, "no .gz suffix");
        let _ = std::fs::remove_dir_all(d);
    }
}
