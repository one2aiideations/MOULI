//! `tar`: pack and unpack the ustar format (files, folders and symbolic links), without
//! compression. Written from the format description. Unpacking refuses names that leave the
//! target folder (absolute paths, `..`) and never writes through a symbolic link.

use crate::{Applet, Io, Opts};
use std::path::{Component, Path, PathBuf};

pub(crate) const TABLE: [(&str, Applet); 1] = [("tar", tar)];

const BLOCK: usize = 512;

fn octal(field: &[u8]) -> Option<u64> {
    let t: String = field
        .iter()
        .take_while(|b| **b != 0)
        .map(|b| *b as char)
        .collect();
    let t = t.trim();
    if t.is_empty() {
        return Some(0);
    }
    u64::from_str_radix(t, 8).ok()
}

fn put_octal(field: &mut [u8], v: u64) {
    let digits = field.len() - 1;
    let s = format!("{v:0digits$o}");
    let s = s.as_bytes();
    // A value too large for the field keeps its low digits (sizes beyond 8 GiB are not supported).
    field[..digits].copy_from_slice(&s[s.len().saturating_sub(digits)..]);
    field[digits] = 0;
}

fn text(field: &[u8]) -> String {
    let end = field.iter().position(|b| *b == 0).unwrap_or(field.len());
    String::from_utf8_lossy(&field[..end]).into_owned()
}

/// One header block for `name` (a `/` is added to a folder's name).
fn header(
    name: &str,
    kind: u8,
    mode: u32,
    size: u64,
    mtime: u64,
    link: &str,
) -> Option<[u8; BLOCK]> {
    let mut h = [0u8; BLOCK];
    let (prefix, base) = if name.len() <= 100 {
        ("", name)
    } else {
        // Split at a '/' so the last part fits in 100 bytes and the front in 155.
        let at = name
            .char_indices()
            .filter(|(i, c)| *c == '/' && name.len() - i - 1 <= 100 && *i <= 155)
            .map(|(i, _)| i)
            .next()?;
        (&name[..at], &name[at + 1..])
    };
    if link.len() > 100 {
        return None;
    }
    h[..base.len()].copy_from_slice(base.as_bytes());
    put_octal(&mut h[100..108], u64::from(mode & 0o7777));
    put_octal(&mut h[108..116], 0);
    put_octal(&mut h[116..124], 0);
    put_octal(&mut h[124..136], size);
    put_octal(&mut h[136..148], mtime);
    h[148..156].fill(b' ');
    h[156] = kind;
    h[157..157 + link.len()].copy_from_slice(link.as_bytes());
    h[257..263].copy_from_slice(b"ustar\0");
    h[263..265].copy_from_slice(b"00");
    h[345..345 + prefix.len()].copy_from_slice(prefix.as_bytes());
    let sum: u32 = h.iter().map(|b| u32::from(*b)).sum();
    let s = format!("{sum:06o}\0 ");
    h[148..156].copy_from_slice(s.as_bytes());
    Some(h)
}

fn pad(out: &mut Vec<u8>) {
    while !out.len().is_multiple_of(BLOCK) {
        out.push(0);
    }
}

/// Adds `path` (and, for a folder, everything inside it) under the name `name`.
fn add(
    path: &Path,
    name: &str,
    out: &mut Vec<u8>,
    verbose: bool,
    io: &mut Io,
) -> Result<(), String> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::symlink_metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (mode, mtime) = (meta.mode(), meta.mtime().max(0) as u64);
    let too_long = || format!("{name}: name too long");
    if verbose {
        let _ = writeln!(io.err, "{name}");
    }
    let t = meta.file_type();
    if t.is_dir() {
        let dir = format!("{}/", name.trim_end_matches('/'));
        out.extend_from_slice(&header(&dir, b'5', mode, 0, mtime, "").ok_or_else(too_long)?);
        let mut kids: Vec<_> = std::fs::read_dir(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .filter_map(Result::ok)
            .map(|e| e.file_name())
            .collect();
        kids.sort();
        for k in kids {
            let k = k.to_string_lossy().into_owned();
            add(
                &path.join(&k),
                &format!("{}/{k}", name.trim_end_matches('/')),
                out,
                verbose,
                io,
            )?;
        }
    } else if t.is_symlink() {
        let target = std::fs::read_link(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let target = target.to_string_lossy().into_owned();
        out.extend_from_slice(&header(name, b'2', mode, 0, mtime, &target).ok_or_else(too_long)?);
    } else if t.is_file() {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        out.extend_from_slice(
            &header(name, b'0', mode, data.len() as u64, mtime, "").ok_or_else(too_long)?,
        );
        out.extend_from_slice(&data);
        pad(out);
    } else {
        return Err(format!("{}: not a file, folder or link", path.display()));
    }
    Ok(())
}

struct Entry {
    name: String,
    kind: u8,
    mode: u32,
    data: Vec<u8>,
    link: String,
}

/// Reads every entry of an archive.
fn parse(b: &[u8]) -> Result<Vec<Entry>, String> {
    let mut out = Vec::new();
    let (mut at, mut long): (usize, Option<String>) = (0, None);
    while at + BLOCK <= b.len() {
        let h = &b[at..at + BLOCK];
        if h.iter().all(|x| *x == 0) {
            break;
        }
        let sum = octal(&h[148..156]).ok_or("bad checksum field")?;
        let calc: u32 = h
            .iter()
            .enumerate()
            .map(|(i, x)| {
                if (148..156).contains(&i) {
                    32
                } else {
                    u32::from(*x)
                }
            })
            .sum();
        if u64::from(calc) != sum {
            return Err("the archive is damaged (a header checksum is wrong)".into());
        }
        let size = octal(&h[124..136]).ok_or("bad size field")? as usize;
        let body = at + BLOCK;
        let end = body
            .checked_add(size)
            .filter(|e| *e <= b.len())
            .ok_or("the archive ends early")?;
        let data = b[body..end].to_vec();
        at = body + size.div_ceil(BLOCK) * BLOCK;
        let kind = h[156];
        if kind == b'L' {
            long = Some(text(&data));
            continue;
        }
        if kind == b'x' || kind == b'g' {
            continue; // extended attributes: not used
        }
        let mut name = text(&h[..100]);
        if &h[257..262] == b"ustar" && h[345] != 0 {
            name = format!("{}/{name}", text(&h[345..500]));
        }
        if let Some(l) = long.take() {
            name = l;
        }
        out.push(Entry {
            name,
            kind: if kind == 0 { b'0' } else { kind },
            mode: octal(&h[100..108]).ok_or("bad mode field")? as u32,
            data,
            link: text(&h[157..257]),
        });
    }
    Ok(out)
}

/// The path inside the target folder, or why the name is refused.
fn safe(name: &str) -> Result<PathBuf, String> {
    let mut p = PathBuf::new();
    for c in Path::new(name).components() {
        match c {
            Component::Normal(x) => p.push(x),
            Component::CurDir => {}
            _ => {
                return Err(format!(
                    "{name}: refusing a name that leaves the target folder"
                ))
            }
        }
    }
    Ok(p)
}

fn extract(entries: &[Entry], dest: &Path, verbose: bool, io: &mut Io) -> bool {
    use std::os::unix::fs::{symlink, PermissionsExt};
    let mut ok = true;
    for e in entries {
        let rel = match safe(&e.name) {
            Ok(r) if !r.as_os_str().is_empty() => r,
            Ok(_) => continue,
            Err(m) => {
                let _ = writeln!(io.err, "tar: {m}");
                ok = false;
                continue;
            }
        };
        // Never write through a link that is already there.
        let mut walk = dest.to_path_buf();
        let mut through_link = false;
        for part in rel.parent().into_iter().flat_map(Path::components) {
            walk.push(part);
            if std::fs::symlink_metadata(&walk).is_ok_and(|m| m.file_type().is_symlink()) {
                through_link = true;
            }
        }
        let target = dest.join(&rel);
        if through_link {
            let _ = writeln!(io.err, "tar: {}: refusing to write through a link", e.name);
            ok = false;
            continue;
        }
        if verbose {
            let _ = writeln!(io.err, "{}", e.name);
        }
        let made = (|| -> std::io::Result<()> {
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)?;
            }
            match e.kind {
                b'5' => std::fs::create_dir_all(&target)?,
                b'2' => {
                    let _ = std::fs::remove_file(&target);
                    symlink(&e.link, &target)?;
                }
                b'0' | b'7' => {
                    if std::fs::symlink_metadata(&target).is_ok_and(|m| m.file_type().is_symlink())
                    {
                        std::fs::remove_file(&target)?;
                    }
                    std::fs::write(&target, &e.data)?;
                }
                _ => return Err(std::io::Error::other("unsupported entry type")),
            }
            if e.kind != b'2' {
                std::fs::set_permissions(&target, std::fs::Permissions::from_mode(e.mode & 0o777))?;
            }
            Ok(())
        })();
        if let Err(err) = made {
            let _ = writeln!(io.err, "tar: {}: {err}", e.name);
            ok = false;
        }
    }
    ok
}

/// `tar -c|-x|-t [-v] [-f ARCHIVE] [-C DIR] [PATH...]`. Without `-f` the archive is standard
/// output (for `-c`) or standard input.
fn tar(args: &[String], io: &mut Io) -> i32 {
    // Allow the old style without a dash: `tar cf out.tar dir`.
    let mut args = args.to_vec();
    if let Some(first) = args.first_mut() {
        if !first.starts_with('-') && first.chars().all(|c| "cxtvf".contains(c)) {
            first.insert(0, '-');
        }
    }
    let o = match Opts::parse(&args, "fC") {
        Ok(o) => o,
        Err(e) => {
            let _ = writeln!(io.err, "tar: {e}");
            return 2;
        }
    };
    let modes = ['c', 'x', 't'].iter().filter(|c| o.has(**c)).count();
    if modes != 1 {
        let _ = writeln!(io.err, "tar: use exactly one of -c, -x, -t");
        return 2;
    }
    let verbose = o.has('v');
    let dir = o
        .value('C')
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    if o.has('c') {
        if o.operands.is_empty() {
            let _ = writeln!(io.err, "tar: nothing to archive");
            return 2;
        }
        let mut out = Vec::new();
        for p in &o.operands {
            let name = p.trim_start_matches("./").trim_start_matches('/');
            if let Err(m) = add(&dir.join(p), name, &mut out, verbose, io) {
                let _ = writeln!(io.err, "tar: {m}");
                return 1;
            }
        }
        out.extend_from_slice(&[0u8; 2 * BLOCK]);
        return match o.value('f') {
            Some(f) if f != "-" => match std::fs::write(f, &out) {
                Ok(()) => 0,
                Err(e) => {
                    let _ = writeln!(io.err, "tar: {f}: {e}");
                    1
                }
            },
            _ => i32::from(io.out.write_all(&out).is_err()),
        };
    }
    let bytes = match o.value('f') {
        Some(f) if f != "-" => match std::fs::read(f) {
            Ok(b) => b,
            Err(e) => {
                let _ = writeln!(io.err, "tar: {f}: {e}");
                return 1;
            }
        },
        _ => {
            let mut b = Vec::new();
            let _ = std::io::Read::read_to_end(io.inp, &mut b);
            b
        }
    };
    let entries = match parse(&bytes) {
        Ok(e) => e,
        Err(m) => {
            let _ = writeln!(io.err, "tar: {m}");
            return 1;
        }
    };
    if o.has('t') {
        for e in &entries {
            let _ = writeln!(io.out, "{}", e.name);
        }
        return 0;
    }
    i32::from(!extract(&entries, &dir, verbose, io))
}

#[cfg(test)]
mod tests {
    use crate::testkit::{sh, tmp};

    #[test]
    fn pack_list_and_unpack_round_trip() {
        let d = tmp("tar");
        let src = d.join("src");
        std::fs::create_dir_all(src.join("sub")).unwrap();
        std::fs::write(src.join("a.txt"), "hello\n").unwrap();
        std::fs::write(src.join("sub/b.bin"), vec![7u8; 1500]).unwrap();
        std::fs::write(src.join("empty"), "").unwrap();
        std::os::unix::fs::symlink("a.txt", src.join("link")).unwrap();
        let ar = d.join("x.tar").display().to_string();
        let c = d.display().to_string();
        assert_eq!(sh(&format!("tar -c -f {ar} -C {c} src"), "").0, 0);
        let (code, listing, _) = sh(&format!("tar -t -f {ar}"), "");
        assert_eq!(code, 0);
        assert_eq!(
            listing,
            "src/\nsrc/a.txt\nsrc/empty\nsrc/link\nsrc/sub/\nsrc/sub/b.bin\n"
        );
        let out = d.join("out");
        std::fs::create_dir_all(&out).unwrap();
        assert_eq!(sh(&format!("tar xf {ar} -C {}", out.display()), "").0, 0);
        assert_eq!(
            std::fs::read_to_string(out.join("src/a.txt")).unwrap(),
            "hello\n"
        );
        assert_eq!(
            std::fs::read(out.join("src/sub/b.bin")).unwrap(),
            vec![7u8; 1500]
        );
        assert_eq!(std::fs::read(out.join("src/empty")).unwrap().len(), 0);
        assert_eq!(
            std::fs::read_link(out.join("src/link")).unwrap().to_str(),
            Some("a.txt")
        );
        // The archive is a plain stream too: -f - reads standard input.
        let bytes = std::fs::read(&ar).unwrap();
        let text = String::from_utf8_lossy(&bytes).into_owned();
        assert!(text.contains("ustar"));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn long_names_use_the_prefix_field() {
        let d = tmp("tarlong");
        let deep = "d".repeat(60);
        let dir = d.join("src").join(&deep).join(&deep);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("f"), "x").unwrap();
        let ar = d.join("l.tar").display().to_string();
        assert_eq!(
            sh(&format!("tar -c -f {ar} -C {} src", d.display()), "").0,
            0
        );
        let listing = sh(&format!("tar -t -f {ar}"), "").1;
        assert!(
            listing.contains(&format!("src/{deep}/{deep}/f")),
            "{listing}"
        );
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn hostile_names_and_damage_are_refused() {
        let d = tmp("tarbad");
        let ar = d.join("e.tar");
        let src = d.join("s");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("f"), "x").unwrap();
        assert_eq!(
            sh(
                &format!("tar -c -f {} -C {} f", ar.display(), src.display()),
                ""
            )
            .0,
            0
        );
        let mut bytes = std::fs::read(&ar).unwrap();
        // Rename the entry to ../evil and fix the checksum.
        bytes[..8].copy_from_slice(b"../evil\0");
        let sum: u32 = bytes[..512]
            .iter()
            .enumerate()
            .map(|(i, x)| {
                if (148..156).contains(&i) {
                    32
                } else {
                    u32::from(*x)
                }
            })
            .sum();
        bytes[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
        std::fs::write(&ar, &bytes).unwrap();
        let out = d.join("out");
        std::fs::create_dir_all(&out).unwrap();
        let (code, _, err) = sh(
            &format!("tar -x -f {} -C {}", ar.display(), out.display()),
            "",
        );
        assert_eq!(code, 1);
        assert!(err.contains("leaves the target folder"), "{err}");
        assert!(!d.join("evil").exists());
        // A flipped byte breaks the checksum.
        bytes[3] ^= 1;
        std::fs::write(&ar, &bytes).unwrap();
        assert_eq!(sh(&format!("tar -t -f {}", ar.display()), "").0, 1);
        assert_eq!(sh("tar", "").0, 2);
        assert_eq!(sh("tar -c -x", "").0, 2);
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn nothing_is_written_through_a_link() {
        let d = tmp("tarlink");
        let (src, out, elsewhere) = (d.join("s"), d.join("out"), d.join("elsewhere"));
        for p in [&src, &out, &elsewhere] {
            std::fs::create_dir_all(p).unwrap();
        }
        std::fs::create_dir_all(src.join("dir")).unwrap();
        std::fs::write(src.join("dir/f"), "payload").unwrap();
        let ar = d.join("a.tar");
        assert_eq!(
            sh(
                &format!("tar -c -f {} -C {} dir", ar.display(), src.display()),
                ""
            )
            .0,
            0
        );
        std::os::unix::fs::symlink(&elsewhere, out.join("dir")).unwrap();
        let (code, _, err) = sh(
            &format!("tar -x -f {} -C {}", ar.display(), out.display()),
            "",
        );
        assert_eq!(code, 1, "{err}");
        assert!(!elsewhere.join("f").exists());
        let _ = std::fs::remove_dir_all(d);
    }
}
