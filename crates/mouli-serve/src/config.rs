//! `serve --config FILE`: the server's options in one file.
//!
//! One option per line, `name = value` (the flag's name without the dashes), `#` at the start of a
//! line for a comment. A switch takes `true` or `false`, or no value at all. A flag given on the
//! command line replaces the same one in the file. The file holds paths to key files, never keys.
//!
//! ```text
//! models = /srv/models
//! keys = /etc/mouli/keys
//! bind = 0.0.0.0:8443
//! slots = 4
//! sandbox
//! upstream = big=https://example.org/v1#llama
//! ```

use std::collections::BTreeSet;

/// Options that take a value.
pub const VALUES: &[&str] = &[
    "bind",
    "context",
    "cors-origin",
    "daily-tokens",
    "egress-log",
    "fallback",
    "files",
    "gpu-gb",
    "gpu-gbps",
    "keys",
    "pipeline",
    "pipeline-secret-file",
    "log",
    "max-connections",
    "models",
    "per-minute",
    "queue-per-key",
    "queue-total",
    "queue-wait",
    "ram-gb",
    "role",
    "secrets",
    "slots",
    "state",
    "tenant",
    "upstream",
    "upstream-key-file",
    "user",
    "web-allow",
];

/// Options that are on or off.
pub const SWITCHES: &[&str] = &[
    "agent",
    "allow-open-network",
    "gpu",
    "no-auth",
    "no-ui",
    "sandbox",
    "stream",
];

/// Options that may be given more than once.
const REPEATABLE: &[&str] = &["upstream"];

/// The most the file may hold.
const MAX_BYTES: usize = 64 * 1024;

/// Reads the file's lines as command-line options.
///
/// # Errors
/// A message with the line number for an unknown option, a missing or surplus value, a
/// repeated option that may not repeat, or a file that is too large.
pub fn parse(text: &str) -> Result<Vec<String>, String> {
    if text.len() > MAX_BYTES {
        return Err(format!("the file is larger than {MAX_BYTES} bytes"));
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for (n, raw) in text.lines().enumerate() {
        let at = |m: String| format!("line {}: {m}", n + 1);
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (name, value) = match line.split_once('=') {
            Some((k, v)) => (k.trim(), Some(v.trim())),
            None => (line, None),
        };
        let value = value.map(|v| {
            v.strip_prefix('"')
                .and_then(|v| v.strip_suffix('"'))
                .unwrap_or(v)
        });
        if !seen.insert(name.to_string()) && !REPEATABLE.contains(&name) {
            return Err(at(format!("{name} is given twice")));
        }
        if SWITCHES.contains(&name) {
            match value {
                None | Some("true") => out.push(format!("--{name}")),
                Some("false") => {}
                Some(other) => {
                    return Err(at(format!(
                        "{name} is a switch: use true or false, not {other:?}"
                    )))
                }
            }
        } else if VALUES.contains(&name) {
            match value {
                Some(v) if !v.is_empty() => {
                    out.push(format!("--{name}"));
                    out.push(v.to_string());
                }
                _ => return Err(at(format!("{name} needs a value"))),
            }
        } else {
            return Err(at(format!("unknown option {name:?}")));
        }
    }
    Ok(out)
}

/// The arguments with `--config FILE` replaced by the file's options. Options given on the
/// command line win over the file's.
///
/// # Errors
/// When the file cannot be read or is not valid (see [`parse`]).
pub fn expand(args: &[String]) -> Result<Vec<String>, String> {
    let Some(at) = args.iter().position(|a| a == "--config") else {
        return Ok(args.to_vec());
    };
    let file = args
        .get(at + 1)
        .ok_or("--config needs a file name")?
        .to_string();
    let text = std::fs::read_to_string(&file).map_err(|e| format!("{file}: {e}"))?;
    let from_file = parse(&text).map_err(|e| format!("{file}: {e}"))?;
    let mut out: Vec<String> = args[..at].iter().chain(&args[at + 2..]).cloned().collect();
    // The file's options, except those the command line gives (it replaces all of that option).
    let on_command_line: BTreeSet<String> = out.iter().cloned().collect();
    let mut i = 0;
    while i < from_file.len() {
        let takes_value = VALUES.contains(&from_file[i].trim_start_matches("--"));
        let width = if takes_value { 2 } else { 1 };
        if !on_command_line.contains(&from_file[i]) {
            out.extend(from_file[i..i + width].iter().cloned());
        }
        i += width;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn a_file_becomes_command_line_options() {
        let t = "# the server\nmodels = /srv/models\nkeys=/etc/keys\nslots = 4\nsandbox\nno-ui = false\nstream = true\nupstream = a=https://x/v1#m\nupstream = b=https://y/v1\n\ncors-origin = \"*\"\n";
        assert_eq!(
            parse(t).unwrap(),
            args(&[
                "--models",
                "/srv/models",
                "--keys",
                "/etc/keys",
                "--slots",
                "4",
                "--sandbox",
                "--stream",
                "--upstream",
                "a=https://x/v1#m",
                "--upstream",
                "b=https://y/v1",
                "--cors-origin",
                "*"
            ])
        );
    }

    #[test]
    fn mistakes_name_the_line() {
        for (text, want) in [
            ("bogus = 1", "line 1: unknown option"),
            ("# c\nslots", "line 2: slots needs a value"),
            ("slots =", "needs a value"),
            ("sandbox = maybe", "is a switch"),
            ("slots = 1\nslots = 2", "line 2: slots is given twice"),
        ] {
            let e = parse(text).unwrap_err();
            assert!(e.contains(want), "{text:?} -> {e}");
        }
        assert!(parse(&"# x\n".repeat(20_000))
            .unwrap_err()
            .contains("larger"));
    }

    #[test]
    fn the_command_line_wins_and_the_config_flag_is_removed() {
        let dir = std::env::temp_dir().join(format!("mouli-config-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("serve.conf");
        std::fs::write(&f, "models = /from/file\nslots = 4\nsandbox\n").unwrap();
        let got = expand(&args(&[
            "--config",
            f.to_str().unwrap(),
            "--slots",
            "2",
            "--no-ui",
        ]))
        .unwrap();
        assert!(!got.contains(&"--config".to_string()));
        let at = got.iter().position(|a| a == "--slots").unwrap();
        assert_eq!(got[at + 1], "2", "{got:?}");
        assert_eq!(got.iter().filter(|a| *a == "--slots").count(), 1);
        assert!(got.contains(&"--models".to_string()) && got.contains(&"--sandbox".to_string()));
        assert!(got.contains(&"--no-ui".to_string()));
        // A repeated option in the file keeps every line; one on the command line replaces them.
        std::fs::write(&f, "upstream = a=https://x/v1\nupstream = b=https://y/v1\n").unwrap();
        let both = expand(&args(&["--config", f.to_str().unwrap()])).unwrap();
        assert_eq!(
            both.iter().filter(|a| *a == "--upstream").count(),
            2,
            "{both:?}"
        );
        let over = expand(&args(&[
            "--config",
            f.to_str().unwrap(),
            "--upstream",
            "c=https://z/v1",
        ]))
        .unwrap();
        assert_eq!(
            over.iter().filter(|a| *a == "--upstream").count(),
            1,
            "{over:?}"
        );
        // No --config: nothing changes. A missing file and a missing name are errors.
        assert_eq!(
            expand(&args(&["--slots", "1"])).unwrap(),
            args(&["--slots", "1"])
        );
        assert!(expand(&args(&["--config", "/no/such/file"])).is_err());
        assert!(expand(&args(&["--config"])).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn every_option_the_file_accepts_is_one_the_server_reads() {
        let main = include_str!("main.rs");
        for name in VALUES.iter().chain(SWITCHES) {
            assert!(
                main.contains(&format!("\"--{name}\"")),
                "--{name} is in the config list but main.rs never reads it"
            );
        }
    }
}
