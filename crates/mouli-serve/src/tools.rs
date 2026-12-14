//! Tools the agent can call. The first is [`Files`]: a small file store for each tenant.
//!
//! The store is flat. A file name is 1 to 64 of letters, digits, `_`, `-` and `.`, and may not
//! start with a dot, so a name can never hold a path, `..` or a hidden file. Each tenant has its
//! own folder under the root and cannot see another's; the tenant comes from the caller the
//! workspace passes in (see [`mouli_interface::Caller`]), never from an argument. A file is
//! never followed through a symbolic link. Limits: 256 KiB a file, 200 files and 16 MiB a tenant.
//!
//! Everyone in a tenant shares its files. Reading and listing are open to any role that has
//! `files.*`; writing is a `Write` call and deleting is `Consequential`, so it waits for a
//! different person to approve.

use mouli_interface::capability::{Application, Call, Caller, CapabilitySpec, Output, Risk};
use mouli_interface::{Error, Result};
use std::fs;
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Largest file, in bytes.
pub const MAX_FILE: usize = 256 * 1024;
/// Most files per tenant.
pub const MAX_FILES: usize = 200;
/// Most bytes per tenant.
pub const MAX_TOTAL: u64 = 16 * 1024 * 1024;

static TMP: AtomicU64 = AtomicU64::new(0);

/// A name that can be a tenant's folder: plain characters, no leading dot.
fn safe_tenant(t: &str) -> bool {
    !t.is_empty() && t.len() <= 40 && !t.starts_with('.') && t.bytes().all(plain_byte)
}

/// A file name: plain characters, 1 to 64 long, no leading dot.
#[must_use]
pub fn safe_name(n: &str) -> bool {
    !n.is_empty() && n.len() <= 64 && !n.starts_with('.') && n.bytes().all(plain_byte)
}

fn plain_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b"_.-".contains(&b)
}

fn bad(msg: &str) -> Error {
    Error::Invalid(msg.to_string())
}

fn io(what: &str, e: &std::io::Error) -> Error {
    // The path stays out of the message: it would tell the caller where the store lives.
    eprintln!("mouli-serve: files: {what}: {e}");
    Error::Handler(format!("could not {what}"))
}

/// The per-tenant file store.
pub struct Files {
    root: PathBuf,
}

impl Files {
    /// A store under `root` (created when first used).
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Files { root: root.into() }
    }

    fn dir(&self, who: &Caller<'_>) -> Result<PathBuf> {
        if !safe_tenant(who.tenant) {
            return Err(bad("this tenant cannot use files"));
        }
        let d = self.root.join(who.tenant);
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&d)
            .map_err(|e| io("open the file store", &e))?;
        Ok(d)
    }

    fn file(call: &Call) -> Result<&str> {
        let n = call.args.get("path").map_or("", String::as_str);
        if safe_name(n) {
            Ok(n)
        } else {
            Err(bad(
                "path must be a plain file name: letters, digits, _ - . and no leading dot",
            ))
        }
    }

    /// The tenant's files as `(name, bytes)`, sorted. Temporary files (leading dot) are skipped.
    fn entries(dir: &Path) -> Result<Vec<(String, u64)>> {
        let mut v = Vec::new();
        for e in fs::read_dir(dir).map_err(|e| io("list files", &e))? {
            let e = e.map_err(|e| io("list files", &e))?;
            let name = e.file_name().to_string_lossy().into_owned();
            let Ok(meta) = fs::symlink_metadata(e.path()) else {
                continue;
            };
            if safe_name(&name) && meta.is_file() {
                v.push((name, meta.len()));
            }
        }
        v.sort();
        Ok(v)
    }
}

impl Application for Files {
    fn name(&self) -> &str {
        "files"
    }

    fn capabilities(&self) -> Vec<CapabilitySpec> {
        vec![
            CapabilitySpec::new("files.list", "List the tenant's files", Risk::Read),
            CapabilitySpec::new("files.read", "Read a file", Risk::Read).requires(&["path"]),
            CapabilitySpec::new("files.write", "Create or replace a file", Risk::Write)
                .requires(&["path", "text"]),
            CapabilitySpec::new("files.delete", "Delete a file", Risk::Consequential)
                .requires(&["path"]),
        ]
    }

    fn invoke(&mut self, _call: &Call) -> Result<Output> {
        Err(Error::Handler("files needs to know the caller".into()))
    }

    fn invoke_as(&mut self, who: &Caller<'_>, call: &Call) -> Result<Output> {
        let dir = self.dir(who)?;
        let text = match call.capability.as_str() {
            "files.list" => {
                let all = Self::entries(&dir)?;
                if all.is_empty() {
                    "(no files)".to_string()
                } else {
                    all.iter()
                        .map(|(n, s)| format!("{n} ({s} bytes)"))
                        .collect::<Vec<_>>()
                        .join("\n")
                }
            }
            "files.read" => {
                let name = Self::file(call)?;
                let p = dir.join(name);
                let meta = fs::symlink_metadata(&p)
                    .map_err(|_| Error::NotFound(format!("file {name}")))?;
                if !meta.is_file() {
                    return Err(Error::NotFound(format!("file {name}")));
                }
                if meta.len() > MAX_FILE as u64 {
                    return Err(bad("that file is too large to read"));
                }
                let bytes = fs::read(&p).map_err(|e| io("read the file", &e))?;
                String::from_utf8(bytes).map_err(|_| bad("that file is not text"))?
            }
            "files.write" => {
                let name = Self::file(call)?;
                let body = call.args.get("text").map_or("", String::as_str);
                if body.len() > MAX_FILE {
                    return Err(Error::Limit(format!(
                        "a file may hold at most {MAX_FILE} bytes"
                    )));
                }
                let all = Self::entries(&dir)?;
                let old = all.iter().find(|(n, _)| n == name).map(|(_, s)| *s);
                if old.is_none() && all.len() >= MAX_FILES {
                    return Err(Error::Limit(format!(
                        "a tenant may hold at most {MAX_FILES} files"
                    )));
                }
                let total: u64 =
                    all.iter().map(|(_, s)| s).sum::<u64>() - old.unwrap_or(0) + body.len() as u64;
                if total > MAX_TOTAL {
                    return Err(Error::Limit("the tenant's file space is full".into()));
                }
                let target = dir.join(name);
                if fs::symlink_metadata(&target).is_ok_and(|m| !m.is_file()) {
                    return Err(bad("that name cannot be written"));
                }
                let tmp = dir.join(format!(
                    ".tmp-{}-{}",
                    std::process::id(),
                    TMP.fetch_add(1, Ordering::Relaxed)
                ));
                let done = (|| {
                    let mut f = fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .mode(0o600)
                        .open(&tmp)?;
                    f.write_all(body.as_bytes())?;
                    f.sync_all()?;
                    fs::rename(&tmp, &target)
                })();
                if let Err(e) = done {
                    let _ = fs::remove_file(&tmp);
                    return Err(io("write the file", &e));
                }
                format!("wrote {name} ({} bytes)", body.len())
            }
            "files.delete" => {
                let name = Self::file(call)?;
                let p = dir.join(name);
                match fs::symlink_metadata(&p) {
                    Ok(m) if m.is_file() => {
                        fs::remove_file(&p).map_err(|e| io("delete the file", &e))?
                    }
                    _ => return Err(Error::NotFound(format!("file {name}"))),
                }
                format!("deleted {name}")
            }
            other => return Err(Error::NotFound(format!("capability {other}"))),
        };
        Ok(Output {
            text,
            artifacts: vec![],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    struct Dir(PathBuf);
    impl Dir {
        fn new(tag: &str) -> Dir {
            let d = std::env::temp_dir().join(format!("mouli-files-{tag}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&d);
            fs::create_dir_all(&d).unwrap();
            Dir(d)
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn call(cap: &str, args: &[(&str, &str)]) -> Call {
        Call {
            capability: cap.into(),
            args: args
                .iter()
                .map(|(k, v)| ((*k).into(), (*v).into()))
                .collect::<BTreeMap<_, _>>(),
        }
    }

    fn run(f: &mut Files, tenant: &str, cap: &str, args: &[(&str, &str)]) -> Result<String> {
        f.invoke_as(
            &Caller {
                tenant,
                user: "ann",
            },
            &call(cap, args),
        )
        .map(|o| o.text)
    }

    #[test]
    fn write_read_list_and_delete_round_trip() {
        let d = Dir::new("rt");
        let mut f = Files::new(&d.0);
        assert_eq!(
            run(&mut f, "acme", "files.list", &[]).unwrap(),
            "(no files)"
        );
        assert_eq!(
            run(
                &mut f,
                "acme",
                "files.write",
                &[("path", "a.txt"), ("text", "नमस्ते hello")]
            )
            .unwrap(),
            "wrote a.txt (24 bytes)"
        );
        assert_eq!(
            run(&mut f, "acme", "files.read", &[("path", "a.txt")]).unwrap(),
            "नमस्ते hello"
        );
        run(
            &mut f,
            "acme",
            "files.write",
            &[("path", "b.md"), ("text", "x")],
        )
        .unwrap();
        assert_eq!(
            run(&mut f, "acme", "files.list", &[]).unwrap(),
            "a.txt (24 bytes)\nb.md (1 bytes)"
        );
        run(
            &mut f,
            "acme",
            "files.write",
            &[("path", "a.txt"), ("text", "new")],
        )
        .unwrap();
        assert_eq!(
            run(&mut f, "acme", "files.read", &[("path", "a.txt")]).unwrap(),
            "new",
            "replaced"
        );
        assert_eq!(
            run(&mut f, "acme", "files.delete", &[("path", "a.txt")]).unwrap(),
            "deleted a.txt"
        );
        assert!(matches!(
            run(&mut f, "acme", "files.read", &[("path", "a.txt")]),
            Err(Error::NotFound(_))
        ));
        assert!(matches!(
            run(&mut f, "acme", "files.delete", &[("path", "a.txt")]),
            Err(Error::NotFound(_))
        ));
        let left: Vec<_> = fs::read_dir(d.0.join("acme"))
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(
            left,
            vec![std::ffi::OsString::from("b.md")],
            "no temporary file is left behind"
        );
    }

    #[test]
    fn a_name_can_never_be_a_path() {
        let d = Dir::new("names");
        let mut f = Files::new(&d.0);
        fs::write(d.0.join("secret.txt"), "outside").unwrap();
        for name in [
            "../secret.txt",
            "..",
            ".",
            "a/b",
            "/etc/passwd",
            ".hidden",
            "",
            "a\\\\b",
            "a\\0b",
            "sp ace",
            &"x".repeat(65),
            "..\\\\x",
            "a:b",
        ] {
            for cap in ["files.read", "files.write", "files.delete"] {
                let r = run(&mut f, "acme", cap, &[("path", name), ("text", "t")]);
                assert!(
                    matches!(r, Err(Error::Invalid(_))),
                    "{cap} {name:?} -> {r:?}"
                );
            }
        }
        assert_eq!(
            fs::read_to_string(d.0.join("secret.txt")).unwrap(),
            "outside"
        );
    }

    #[test]
    fn a_tenant_name_cannot_climb_out_of_the_root() {
        let d = Dir::new("tenants");
        let root = d.0.join("store");
        let mut f = Files::new(&root);
        for t in ["..", ".", ".x", "", "a/b", &"t".repeat(41)] {
            assert!(
                matches!(
                    run(&mut f, t, "files.write", &[("path", "x"), ("text", "y")]),
                    Err(Error::Invalid(_))
                ),
                "{t:?}"
            );
        }
        assert!(!d.0.join("x").exists() && !root.join("x").exists());
    }

    #[test]
    fn tenants_cannot_see_each_others_files() {
        let d = Dir::new("iso");
        let mut f = Files::new(&d.0);
        run(
            &mut f,
            "acme",
            "files.write",
            &[("path", "plan.txt"), ("text", "acme only")],
        )
        .unwrap();
        assert!(matches!(
            run(&mut f, "other", "files.read", &[("path", "plan.txt")]),
            Err(Error::NotFound(_))
        ));
        assert_eq!(
            run(&mut f, "other", "files.list", &[]).unwrap(),
            "(no files)"
        );
        assert!(matches!(
            run(&mut f, "other", "files.delete", &[("path", "plan.txt")]),
            Err(Error::NotFound(_))
        ));
        assert_eq!(
            run(&mut f, "acme", "files.read", &[("path", "plan.txt")]).unwrap(),
            "acme only"
        );
    }

    #[test]
    fn a_symbolic_link_is_never_followed() {
        let d = Dir::new("sym");
        let mut f = Files::new(&d.0);
        fs::write(d.0.join("outside.txt"), "top secret").unwrap();
        run(
            &mut f,
            "acme",
            "files.write",
            &[("path", "seed"), ("text", "x")],
        )
        .unwrap();
        std::os::unix::fs::symlink(d.0.join("outside.txt"), d.0.join("acme").join("link.txt"))
            .unwrap();
        assert!(matches!(
            run(&mut f, "acme", "files.read", &[("path", "link.txt")]),
            Err(Error::NotFound(_))
        ));
        assert!(matches!(
            run(
                &mut f,
                "acme",
                "files.write",
                &[("path", "link.txt"), ("text", "pwn")]
            ),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            run(&mut f, "acme", "files.delete", &[("path", "link.txt")]),
            Err(Error::NotFound(_))
        ));
        assert_eq!(
            fs::read_to_string(d.0.join("outside.txt")).unwrap(),
            "top secret"
        );
        assert_eq!(
            run(&mut f, "acme", "files.list", &[]).unwrap(),
            "seed (1 bytes)",
            "the link is not listed"
        );
    }

    #[test]
    fn limits_hold() {
        let d = Dir::new("limits");
        let mut f = Files::new(&d.0);
        let big = "a".repeat(MAX_FILE + 1);
        assert!(matches!(
            run(
                &mut f,
                "acme",
                "files.write",
                &[("path", "big"), ("text", &big)]
            ),
            Err(Error::Limit(_))
        ));
        let ok = "a".repeat(MAX_FILE);
        run(
            &mut f,
            "acme",
            "files.write",
            &[("path", "max"), ("text", &ok)],
        )
        .unwrap();
        for i in 1..MAX_FILES {
            run(
                &mut f,
                "acme",
                "files.write",
                &[("path", &format!("f{i}")), ("text", "")],
            )
            .unwrap();
        }
        assert!(matches!(
            run(
                &mut f,
                "acme",
                "files.write",
                &[("path", "one-too-many"), ("text", "")]
            ),
            Err(Error::Limit(_))
        ));
        run(
            &mut f,
            "acme",
            "files.write",
            &[("path", "max"), ("text", "small")],
        )
        .unwrap();
        // Total space: fill a fresh tenant with 64 files of the largest size, then one more.
        for i in 0..64 {
            run(
                &mut f,
                "full",
                "files.write",
                &[("path", &format!("p{i}")), ("text", &ok)],
            )
            .unwrap();
        }
        assert!(matches!(
            run(
                &mut f,
                "full",
                "files.write",
                &[("path", "p64"), ("text", "x")]
            ),
            Err(Error::Limit(_))
        ));
        run(
            &mut f,
            "full",
            "files.write",
            &[("path", "p0"), ("text", "shrunk")],
        )
        .unwrap();
        run(
            &mut f,
            "full",
            "files.write",
            &[("path", "p64"), ("text", "fits now")],
        )
        .unwrap();
    }

    #[test]
    fn a_file_that_is_not_text_is_refused_not_mangled() {
        let d = Dir::new("bin");
        let mut f = Files::new(&d.0);
        run(
            &mut f,
            "acme",
            "files.write",
            &[("path", "seed"), ("text", "x")],
        )
        .unwrap();
        fs::write(d.0.join("acme").join("raw.bin"), [0xFF, 0xFE, 0x00]).unwrap();
        assert!(matches!(
            run(&mut f, "acme", "files.read", &[("path", "raw.bin")]),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn without_a_caller_nothing_runs() {
        let d = Dir::new("nocaller");
        let mut f = Files::new(&d.0);
        assert!(matches!(
            f.invoke(&call("files.list", &[])),
            Err(Error::Handler(_))
        ));
    }

    #[test]
    fn files_and_folders_are_private_to_the_server_user() {
        use std::os::unix::fs::PermissionsExt;
        let d = Dir::new("perm");
        let mut f = Files::new(d.0.join("store"));
        run(
            &mut f,
            "acme",
            "files.write",
            &[("path", "a"), ("text", "x")],
        )
        .unwrap();
        let mode = |p: PathBuf| fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(d.0.join("store/acme")), 0o700);
        assert_eq!(mode(d.0.join("store/acme/a")), 0o600);
    }

    #[test]
    fn the_capabilities_have_the_right_risk() {
        let f = Files::new("/nonexistent");
        let risks: Vec<_> = f
            .capabilities()
            .iter()
            .map(|c| (c.name.clone(), c.risk))
            .collect();
        assert_eq!(
            risks,
            vec![
                ("files.list".into(), Risk::Read),
                ("files.read".into(), Risk::Read),
                ("files.write".into(), Risk::Write),
                ("files.delete".into(), Risk::Consequential),
            ]
        );
    }
}
