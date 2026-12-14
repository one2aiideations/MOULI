//! Small commands: true, false, sleep, env, test, [, uname, which.

use crate::{Applet, Io};

pub(crate) const TABLE: [(&str, Applet); 8] = [
    ("true", |_, _| 0),
    ("false", |_, _| 1),
    ("sleep", sleep),
    ("env", env),
    ("test", test),
    ("[", bracket),
    ("uname", uname),
    ("which", which),
];

fn sleep(args: &[String], io: &mut Io) -> i32 {
    match args
        .first()
        .and_then(|a| a.parse::<f64>().ok())
        .filter(|s| *s >= 0.0 && s.is_finite())
    {
        Some(s) => {
            std::thread::sleep(std::time::Duration::from_secs_f64(s));
            0
        }
        None => {
            let _ = writeln!(io.err, "sleep: usage: sleep SECONDS");
            2
        }
    }
}

fn env(_: &[String], io: &mut Io) -> i32 {
    for (k, v) in std::env::vars() {
        let _ = writeln!(io.out, "{k}={v}");
    }
    0
}

fn uname(args: &[String], io: &mut Io) -> i32 {
    let read = |p: &str| {
        std::fs::read_to_string(p)
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "unknown".into())
    };
    let (sys, node, rel) = (
        "Linux".to_string(),
        read("/proc/sys/kernel/hostname"),
        read("/proc/sys/kernel/osrelease"),
    );
    let line = if args.iter().any(|a| a == "-a") {
        format!("{sys} {node} {rel} {}", std::env::consts::ARCH)
    } else if args.iter().any(|a| a == "-r") {
        rel
    } else if args.iter().any(|a| a == "-n") {
        node
    } else if args.iter().any(|a| a == "-m") {
        std::env::consts::ARCH.to_string()
    } else {
        sys
    };
    let _ = writeln!(io.out, "{line}");
    0
}

fn which(args: &[String], io: &mut Io) -> i32 {
    let path = std::env::var("PATH").unwrap_or_default();
    let mut ok = !args.is_empty();
    for a in args {
        let hit = path
            .split(':')
            .map(|d| std::path::Path::new(d).join(a))
            .find(|p| {
                use std::os::unix::fs::PermissionsExt;
                p.metadata()
                    .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
            });
        match hit {
            Some(p) => {
                let _ = writeln!(io.out, "{}", p.display());
            }
            None => ok = false,
        }
    }
    i32::from(!ok)
}

fn bracket(args: &[String], io: &mut Io) -> i32 {
    match args.split_last() {
        Some((last, rest)) if last == "]" => test(rest, io),
        _ => {
            let _ = writeln!(io.err, "[: missing ]");
            2
        }
    }
}

/// The `test` expressions scripts use: `-e -f -d -r -w -x -s -z -n`, `= != -eq -ne -lt -le -gt -ge`,
/// `!`, `-a`, `-o`. Gives 0 for true, 1 for false, 2 for a malformed expression.
fn test(args: &[String], io: &mut Io) -> i32 {
    match eval_or(args) {
        Some(true) => 0,
        Some(false) => 1,
        None => {
            let _ = writeln!(io.err, "test: bad expression");
            2
        }
    }
}

fn eval_or(a: &[String]) -> Option<bool> {
    if let Some(i) = a.iter().position(|x| x == "-o") {
        return Some(eval_or(&a[..i])? || eval_or(&a[i + 1..])?);
    }
    if let Some(i) = a.iter().position(|x| x == "-a") {
        return Some(eval_or(&a[..i])? && eval_or(&a[i + 1..])?);
    }
    eval_one(a)
}

fn eval_one(a: &[String]) -> Option<bool> {
    use std::os::unix::fs::PermissionsExt;
    let s: Vec<&str> = a.iter().map(String::as_str).collect();
    match s.as_slice() {
        [] => Some(false),
        ["!", rest @ ..] => {
            Some(!eval_one(&a[1..]).or(if rest.is_empty() { Some(true) } else { None })?)
        }
        [x] => Some(!x.is_empty()),
        ["-z", x] => Some(x.is_empty()),
        ["-n", x] => Some(!x.is_empty()),
        ["-e", p] => Some(std::path::Path::new(p).exists()),
        ["-f", p] => Some(std::path::Path::new(p).is_file()),
        ["-d", p] => Some(std::path::Path::new(p).is_dir()),
        ["-s", p] => Some(std::fs::metadata(p).is_ok_and(|m| m.len() > 0)),
        ["-r" | "-w" | "-x", p] => {
            let bit = match s[0] {
                "-r" => 0o444,
                "-w" => 0o222,
                _ => 0o111,
            };
            Some(std::fs::metadata(p).is_ok_and(|m| m.permissions().mode() & bit != 0))
        }
        [l, "=" | "==", r] => Some(l == r),
        [l, "!=", r] => Some(l != r),
        [l, op @ ("-eq" | "-ne" | "-lt" | "-le" | "-gt" | "-ge"), r] => {
            let (l, r): (i64, i64) = (l.parse().ok()?, r.parse().ok()?);
            Some(match *op {
                "-eq" => l == r,
                "-ne" => l != r,
                "-lt" => l < r,
                "-le" => l <= r,
                "-gt" => l > r,
                _ => l >= r,
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use crate::testkit::sh;

    #[test]
    fn test_expressions() {
        assert_eq!(sh("test -d /", "").0, 0);
        assert_eq!(sh("test -f /", "").0, 1);
        assert_eq!(sh("test a = a", "").0, 0);
        assert_eq!(sh("test a != a", "").0, 1);
        assert_eq!(sh("test 3 -lt 10", "").0, 0);
        assert_eq!(sh("test -z", "").0, 0); // one operand: true when not empty
        assert_eq!(sh("test -z x", "").0, 1);
        assert_eq!(sh("test ! -e /nonexistent-x", "").0, 0);
        assert_eq!(sh("test -d / -a 1 -eq 1", "").0, 0);
        assert_eq!(sh("test -f / -o 1 -eq 1", "").0, 0);
        assert_eq!(sh("[ 2 -gt 1 ]", "").0, 0);
        assert_eq!(sh("[ 2 -gt 1", "").0, 2);
        assert_eq!(sh("test a b c d", "").0, 2);
    }

    #[test]
    fn small_commands_and_dispatch() {
        assert_eq!(sh("true", "").0, 0);
        assert_eq!(sh("false", "").0, 1);
        assert_eq!(sh("uname", "").1, "Linux\n");
        assert_eq!(sh("sleep 0", "").0, 0);
        assert_eq!(sh("sleep x", "").0, 2);
        assert_eq!(sh("mouli-core echo hi", "").1, "hi\n");
        assert_eq!(sh("/bin/echo hi", "").1, "hi\n");
        assert_eq!(sh("mouli-core nosuch", "").0, 127);
        assert_eq!(sh("mouli-core", "").0, 2);
        assert!(crate::applets().contains(&"grep"));
    }
}
