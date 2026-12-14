//! Commands that work on files and folders: pwd, ls, mkdir, rmdir, rm, cp, mv, touch, ln,
//! basename, dirname, chmod, realpath.

use crate::{code, Applet, Io, Opts};
use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::Path;

pub(crate) const TABLE: [(&str, Applet); 13] = [
    ("pwd", pwd),
    ("ls", ls),
    ("mkdir", mkdir),
    ("rmdir", rmdir),
    ("rm", rm),
    ("cp", cp),
    ("mv", mv),
    ("touch", touch),
    ("ln", ln),
    ("basename", basename),
    ("dirname", dirname),
    ("chmod", chmod),
    ("realpath", realpath),
];

fn opts(cmd: &str, args: &[String], valued: &str, io: &mut Io) -> Result<Opts, i32> {
    Opts::parse(args, valued).map_err(|e| {
        let _ = writeln!(io.err, "{cmd}: {e}");
        2
    })
}

/// Says `cmd: path: error` and gives false.
fn fail(io: &mut Io, cmd: &str, path: &str, e: &dyn std::fmt::Display) -> bool {
    let _ = writeln!(io.err, "{cmd}: {path}: {e}");
    false
}

fn pwd(_: &[String], io: &mut Io) -> i32 {
    match std::env::current_dir() {
        Ok(d) => {
            let _ = writeln!(io.out, "{}", d.display());
            0
        }
        Err(e) => i32::from(!fail(io, "pwd", ".", &e)),
    }
}

fn mode_string(m: u32, kind: char) -> String {
    let mut s = String::from(kind);
    for shift in [6, 3, 0] {
        let b = (m >> shift) & 7;
        s.push(if b & 4 != 0 { 'r' } else { '-' });
        s.push(if b & 2 != 0 { 'w' } else { '-' });
        s.push(if b & 1 != 0 { 'x' } else { '-' });
    }
    s
}

fn ls(args: &[String], io: &mut Io) -> i32 {
    let o = match opts("ls", args, "", io) {
        Ok(o) => o,
        Err(c) => return c,
    };
    let targets = if o.operands.is_empty() {
        vec![".".to_string()]
    } else {
        o.operands.clone()
    };
    let mut ok = true;
    let show_names = targets.len() > 1;
    for t in &targets {
        let p = Path::new(t);
        let md = match fs::symlink_metadata(p) {
            Ok(m) => m,
            Err(e) => {
                ok = fail(io, "ls", t, &e);
                continue;
            }
        };
        let mut names: Vec<String> = Vec::new();
        if md.is_dir() {
            if show_names {
                let _ = writeln!(io.out, "{t}:");
            }
            match fs::read_dir(p) {
                Ok(rd) => {
                    names = rd
                        .filter_map(Result::ok)
                        .map(|e| e.file_name().to_string_lossy().into_owned())
                        .collect()
                }
                Err(e) => {
                    ok = fail(io, "ls", t, &e);
                    continue;
                }
            }
            if o.has('a') {
                names.push(".".into());
                names.push("..".into());
            }
        } else {
            names.push(t.clone());
        }
        names.sort();
        for n in names {
            if n.starts_with('.') && !o.has('a') && md.is_dir() {
                continue;
            }
            if o.has('l') {
                let full = if md.is_dir() {
                    p.join(&n)
                } else {
                    p.to_path_buf()
                };
                if let Ok(m) = fs::symlink_metadata(&full) {
                    let kind = if m.is_dir() {
                        'd'
                    } else if m.file_type().is_symlink() {
                        'l'
                    } else {
                        '-'
                    };
                    let _ = writeln!(
                        io.out,
                        "{} {:>10} {n}",
                        mode_string(m.permissions().mode(), kind),
                        m.len()
                    );
                    continue;
                }
            }
            let _ = writeln!(io.out, "{n}");
        }
    }
    code(ok)
}

fn mkdir(args: &[String], io: &mut Io) -> i32 {
    let o = match opts("mkdir", args, "", io) {
        Ok(o) => o,
        Err(c) => return c,
    };
    let mut ok = !o.operands.is_empty();
    for d in &o.operands {
        let r = if o.has('p') {
            fs::create_dir_all(d)
        } else {
            fs::create_dir(d)
        };
        if let Err(e) = r {
            ok = fail(io, "mkdir", d, &e);
        }
    }
    code(ok)
}

fn rmdir(args: &[String], io: &mut Io) -> i32 {
    let mut ok = !args.is_empty();
    for d in args {
        if let Err(e) = fs::remove_dir(d) {
            ok = fail(io, "rmdir", d, &e);
        }
    }
    code(ok)
}

fn rm(args: &[String], io: &mut Io) -> i32 {
    let o = match opts("rm", args, "", io) {
        Ok(o) => o,
        Err(c) => return c,
    };
    let (rec, force) = (o.has('r') || o.has('R'), o.has('f'));
    let mut ok = true;
    for p in &o.operands {
        if Path::new(p).parent().is_none() && !p.is_empty() {
            ok = fail(io, "rm", p, &"refusing to remove the root");
            continue;
        }
        let r = match fs::symlink_metadata(p) {
            Err(_) if force => continue,
            Err(e) => Err(e),
            Ok(m) if m.is_dir() => {
                if rec {
                    fs::remove_dir_all(p)
                } else {
                    Err(std::io::Error::other("is a directory (use -r)"))
                }
            }
            Ok(_) => fs::remove_file(p),
        };
        if let Err(e) = r {
            if !force {
                ok = fail(io, "rm", p, &e);
            }
        }
    }
    code(ok && (!o.operands.is_empty() || force))
}

fn copy_tree(from: &Path, to: &Path) -> std::io::Result<()> {
    let md = fs::symlink_metadata(from)?;
    if md.is_dir() {
        fs::create_dir_all(to)?;
        for e in fs::read_dir(from)? {
            let e = e?;
            copy_tree(&e.path(), &to.join(e.file_name()))?;
        }
        fs::set_permissions(to, md.permissions())?;
    } else if md.file_type().is_symlink() {
        symlink(fs::read_link(from)?, to)?;
    } else {
        fs::copy(from, to)?;
    }
    Ok(())
}

/// Where `src` ends up when copied or moved to `dest`: inside it if it is a folder.
fn target(src: &str, dest: &str) -> std::path::PathBuf {
    let d = Path::new(dest);
    if d.is_dir() {
        d.join(Path::new(src).file_name().unwrap_or_default())
    } else {
        d.to_path_buf()
    }
}

fn cp(args: &[String], io: &mut Io) -> i32 {
    let o = match opts("cp", args, "", io) {
        Ok(o) => o,
        Err(c) => return c,
    };
    let Some((dest, srcs)) = o.operands.split_last() else {
        return 2;
    };
    if srcs.is_empty() {
        return 2;
    }
    if srcs.len() > 1 && !Path::new(dest).is_dir() {
        return i32::from(!fail(io, "cp", dest, &"not a folder"));
    }
    let mut ok = true;
    for s in srcs {
        let t = target(s, dest);
        let r = match fs::symlink_metadata(s) {
            Ok(m) if m.is_dir() && !(o.has('r') || o.has('R')) => {
                Err(std::io::Error::other("is a folder (use -r)"))
            }
            Ok(_) => copy_tree(Path::new(s), &t),
            Err(e) => Err(e),
        };
        if let Err(e) = r {
            ok = fail(io, "cp", s, &e);
        }
    }
    code(ok)
}

fn mv(args: &[String], io: &mut Io) -> i32 {
    let Some((dest, srcs)) = args.split_last() else {
        return 2;
    };
    if srcs.is_empty() {
        return 2;
    }
    let mut ok = true;
    for s in srcs {
        let t = target(s, dest);
        let mut r = fs::rename(s, &t);
        if r.is_err() && fs::symlink_metadata(s).is_ok() && !t.exists() {
            // Another file system: copy, then remove.
            r = copy_tree(Path::new(s), &t).and_then(|()| {
                if fs::symlink_metadata(s).is_ok_and(|m| m.is_dir()) {
                    fs::remove_dir_all(s)
                } else {
                    fs::remove_file(s)
                }
            });
        }
        if let Err(e) = r {
            ok = fail(io, "mv", s, &e);
        }
    }
    code(ok)
}

fn touch(args: &[String], io: &mut Io) -> i32 {
    let mut ok = !args.is_empty();
    for f in args {
        let r = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(f)
            .and_then(|h| h.set_modified(std::time::SystemTime::now()));
        if let Err(e) = r {
            ok = fail(io, "touch", f, &e);
        }
    }
    code(ok)
}

fn ln(args: &[String], io: &mut Io) -> i32 {
    let o = match opts("ln", args, "", io) {
        Ok(o) => o,
        Err(c) => return c,
    };
    let [src, dest] = o.operands.as_slice() else {
        return 2;
    };
    let t = target(src, dest);
    let r = if o.has('s') {
        symlink(src, &t)
    } else {
        fs::hard_link(src, &t)
    };
    match r {
        Ok(()) => 0,
        Err(e) => i32::from(!fail(io, "ln", dest, &e)),
    }
}

fn basename(args: &[String], io: &mut Io) -> i32 {
    let Some(p) = args.first() else {
        return 2;
    };
    let t = p.trim_end_matches('/');
    let mut b = if t.is_empty() && !p.is_empty() {
        "/"
    } else {
        t.rsplit('/').next().unwrap_or(t)
    };
    if let Some(suf) = args.get(1) {
        if b.len() > suf.len() && b.ends_with(suf.as_str()) {
            b = &b[..b.len() - suf.len()];
        }
    }
    let _ = writeln!(io.out, "{b}");
    0
}

fn dirname(args: &[String], io: &mut Io) -> i32 {
    let Some(p) = args.first() else {
        return 2;
    };
    let t = p.trim_end_matches('/');
    let d = match t.rfind('/') {
        None => {
            if p.starts_with('/') {
                "/"
            } else {
                "."
            }
        }
        Some(0) => "/",
        Some(i) => t[..i].trim_end_matches('/'),
    };
    let _ = writeln!(io.out, "{}", if d.is_empty() { "/" } else { d });
    0
}

fn chmod(args: &[String], io: &mut Io) -> i32 {
    let Some((mode, files)) = args.split_first() else {
        return 2;
    };
    let Ok(m) = u32::from_str_radix(mode, 8) else {
        let _ = writeln!(
            io.err,
            "chmod: only octal modes (like 755) are understood: {mode}"
        );
        return 2;
    };
    let mut ok = !files.is_empty();
    for f in files {
        if let Err(e) = fs::set_permissions(f, fs::Permissions::from_mode(m)) {
            ok = fail(io, "chmod", f, &e);
        }
    }
    code(ok)
}

fn realpath(args: &[String], io: &mut Io) -> i32 {
    let mut ok = !args.is_empty();
    for a in args {
        match fs::canonicalize(a) {
            Ok(p) => {
                let _ = writeln!(io.out, "{}", p.display());
            }
            Err(e) => ok = fail(io, "realpath", a, &e),
        }
    }
    code(ok)
}

#[cfg(test)]
mod tests {
    use crate::testkit::{sh, tmp};
    use std::fs;

    #[test]
    fn make_copy_move_list_remove() {
        let d = tmp("files");
        let p = |s: &str| d.join(s).to_string_lossy().into_owned();
        assert_eq!(sh(&format!("mkdir -p {}", p("a/b")), "").0, 0);
        assert_eq!(sh(&format!("touch {}", p("a/b/f")), "").0, 0);
        fs::write(p("a/b/f"), "hello").unwrap();
        assert_eq!(sh(&format!("cp -r {} {}", p("a"), p("c")), "").0, 0);
        assert_eq!(fs::read_to_string(p("c/b/f")).unwrap(), "hello");
        assert_eq!(sh(&format!("mv {} {}", p("c/b/f"), p("g")), "").0, 0);
        assert!(!d.join("c/b/f").exists() && d.join("g").exists());
        let (_, out, _) = sh(&format!("ls {}", p("a")), "");
        assert_eq!(out, "b\n");
        assert_eq!(sh(&format!("ls -a {}", p("a")), "").1, ".\n..\nb\n");
        assert!(sh(&format!("ls -l {}", p("g")), "").1.starts_with("-rw"));
        // A folder needs -r; -f hides a missing file.
        assert_eq!(sh(&format!("rm {}", p("a")), "").0, 1);
        assert_eq!(sh(&format!("rm -r {}", p("a")), "").0, 0);
        assert_eq!(sh(&format!("rm -f {}", p("nothing")), "").0, 0);
        assert_eq!(sh(&format!("rm {}", p("nothing")), "").0, 1);
        assert_eq!(sh("rm -rf /", "").0, 1);
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn links_modes_and_names() {
        let d = tmp("links");
        let f = d.join("f").to_string_lossy().into_owned();
        let l = d.join("l").to_string_lossy().into_owned();
        fs::write(&f, "x").unwrap();
        assert_eq!(sh(&format!("ln -s {f} {l}"), "").0, 0);
        assert_eq!(fs::read_to_string(&l).unwrap(), "x");
        assert_eq!(sh(&format!("chmod 600 {f}"), "").0, 0);
        assert!(sh(&format!("ls -l {f}"), "").1.starts_with("-rw-------"));
        assert_eq!(sh("chmod u+x f", "").0, 2);
        assert_eq!(sh("basename /a/b/c.txt .txt", "").1, "c\n");
        assert_eq!(sh("basename /a/b/", "").1, "b\n");
        assert_eq!(sh("dirname /a/b/c", "").1, "/a/b\n");
        assert_eq!(sh("dirname c", "").1, ".\n");
        assert_eq!(sh("dirname /c", "").1, "/\n");
        assert!(sh("pwd", "").1.starts_with('/'));
        fs::remove_dir_all(d).unwrap();
    }
}
