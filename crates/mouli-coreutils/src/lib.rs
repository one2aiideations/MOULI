//! MOULI-COREUTILS: the everyday Unix commands in one small multi-call program.
//!
//! Every command is written from the POSIX description of what it does. Each one is a function
//! of its arguments and an [`Io`] (input, output, error), so it can be tested without a terminal.
//! The commands read whole files into memory, which is fine for the sizes a small system sees.
#![forbid(unsafe_code)]

mod archive;
mod extra;
mod files;
mod grep;
mod gzip;
mod misc;
mod more;
mod process;
mod sys;
mod text;

use std::io::{Read, Write};

/// Where a command reads from and writes to.
pub struct Io<'a> {
    /// Standard input.
    pub inp: &'a mut dyn Read,
    /// Standard output.
    pub out: &'a mut dyn Write,
    /// Standard error.
    pub err: &'a mut dyn Write,
}

pub(crate) type Applet = fn(&[String], &mut Io) -> i32;

/// Every command this program provides, by name.
pub fn applets() -> Vec<&'static str> {
    table().iter().map(|(n, _)| *n).collect()
}

fn table() -> Vec<(&'static str, Applet)> {
    let mut t: Vec<(&'static str, Applet)> = Vec::new();
    t.extend(text::TABLE);
    t.extend(files::TABLE);
    t.extend(misc::TABLE);
    t.extend(more::TABLE);
    t.extend(extra::TABLE);
    t.extend(archive::TABLE);
    t.extend(process::TABLE);
    t.extend(gzip::TABLE);
    t.extend(sys::TABLE);
    t.push(("grep", grep::grep));
    t
}

/// Runs a command. `args[0]` is the program name: when it is an applet's name that applet runs,
/// otherwise `args[1]` names it. Returns the exit status (0 ok, 1 failed, 2 misuse, 127 unknown).
pub fn run(args: &[String], io: &mut Io) -> i32 {
    let Some(first) = args.first() else {
        return 2;
    };
    let name = base(first);
    let t = table();
    if let Some((_, f)) = t.iter().find(|(n, _)| *n == name) {
        return f(&args[1..], io);
    }
    let Some(second) = args.get(1) else {
        let _ = writeln!(
            io.err,
            "usage: mouli-core APPLET [ARGS]\napplets: {}",
            applets().join(" ")
        );
        return 2;
    };
    match t.iter().find(|(n, _)| n == second) {
        Some((_, f)) => f(&args[2..], io),
        None => {
            let _ = writeln!(io.err, "mouli-core: unknown applet {second}");
            127
        }
    }
}

pub(crate) fn base(p: &str) -> &str {
    p.rsplit('/').next().unwrap_or(p)
}

/// Splits `-abc` style flag clusters from operands; `--` ends the flags. Flags that take a value
/// (listed in `valued`) read it from the rest of the cluster or the next argument.
pub(crate) struct Opts {
    pub flags: Vec<char>,
    pub values: Vec<(char, String)>,
    pub operands: Vec<String>,
}

impl Opts {
    pub fn parse(args: &[String], valued: &str) -> Result<Opts, String> {
        let mut o = Opts {
            flags: vec![],
            values: vec![],
            operands: vec![],
        };
        let mut i = 0;
        while i < args.len() {
            let a = &args[i];
            i += 1;
            if a == "--" {
                o.operands.extend(args[i..].iter().cloned());
                break;
            }
            if a.len() < 2 || !a.starts_with('-') {
                o.operands.push(a.clone());
                continue;
            }
            let cs: Vec<char> = a[1..].chars().collect();
            let mut k = 0;
            while k < cs.len() {
                let c = cs[k];
                k += 1;
                if valued.contains(c) {
                    let v: String = if k < cs.len() {
                        cs[k..].iter().collect()
                    } else if i < args.len() {
                        i += 1;
                        args[i - 1].clone()
                    } else {
                        return Err(format!("option -{c} needs a value"));
                    };
                    o.values.push((c, v));
                    break;
                }
                o.flags.push(c);
            }
        }
        Ok(o)
    }
    pub fn has(&self, c: char) -> bool {
        self.flags.contains(&c)
    }
    pub fn value(&self, c: char) -> Option<&str> {
        self.values
            .iter()
            .rev()
            .find(|(k, _)| *k == c)
            .map(|(_, v)| v.as_str())
    }
}

/// Reads each named input (`-` or none means standard input) in turn, calling `each` with its
/// name and bytes. Returns false if any could not be read (after saying so on error output).
pub(crate) fn inputs(
    cmd: &str,
    names: &[String],
    io: &mut Io,
    mut each: impl FnMut(&str, Vec<u8>, &mut Io),
) -> bool {
    let mut ok = true;
    if names.is_empty() {
        let mut b = Vec::new();
        let _ = io.inp.read_to_end(&mut b);
        each("-", b, io);
        return true;
    }
    for n in names {
        if n == "-" {
            let mut b = Vec::new();
            let _ = io.inp.read_to_end(&mut b);
            each("-", b, io);
            continue;
        }
        match std::fs::read(n) {
            Ok(b) => each(n, b, io),
            Err(e) => {
                let _ = writeln!(io.err, "{cmd}: {n}: {e}");
                ok = false;
            }
        }
    }
    ok
}

pub(crate) fn code(ok: bool) -> i32 {
    i32::from(!ok)
}

#[cfg(test)]
pub(crate) mod testkit {
    use super::*;

    /// Runs `line` (split on spaces) with `input` on standard input; gives (status, out, err).
    pub fn sh(line: &str, input: &str) -> (i32, String, String) {
        let args: Vec<String> = line
            .split(' ')
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect();
        let mut inp = input.as_bytes();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let c = run(
            &args,
            &mut Io {
                inp: &mut inp,
                out: &mut out,
                err: &mut err,
            },
        );
        (
            c,
            String::from_utf8_lossy(&out).into(),
            String::from_utf8_lossy(&err).into(),
        )
    }

    pub fn tmp(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static N: AtomicU64 = AtomicU64::new(0);
        let d = std::env::temp_dir().join(format!(
            "mouli-core-{}-{}-{tag}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }
}
