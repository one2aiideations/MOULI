//! A store app started through `moulid app-run` is shut in its sandbox.

use mouli_update::apps::{self, App};
use mouli_update::SemVer;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("moulid-apprun-it-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Installs a shell-script app `id` whose script is `body`.
fn install(root: &Path, id: &str, body: &str, net: &[&str]) {
    let src = root.with_extension("src");
    std::fs::write(&src, format!("#!/bin/sh\n{body}\n")).unwrap();
    let bytes = std::fs::read(&src).unwrap();
    let app = App {
        id: id.into(),
        version: SemVer::parse("1.0.0").unwrap(),
        name: "Test".into(),
        summary: "A test app".into(),
        size: bytes.len() as u64,
        sha256: Sha256::digest(&bytes).into(),
        url: "https://example.org/t".into(),
        net: net.iter().map(|s| (*s).to_string()).collect(),
        caps: Vec::new(),
    };
    apps::install(root, &app, &src, false).unwrap();
    let _ = std::fs::remove_file(src);
}

fn run(root: &Path, id: &str) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_moulid"))
        .args(["app-run", "--root"])
        .arg(root)
        .arg(id)
        .output()
        .unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr),
    )
}

fn landlock_net() -> bool {
    // The sandbox needs Landlock 4 to refuse TCP; older kernels refuse to start such an app.
    std::fs::read_to_string("/sys/kernel/security/lsm").is_ok_and(|l| l.contains("landlock"))
}

#[test]
fn an_app_writes_only_its_data_and_reads_only_what_it_needs() {
    if !landlock_net() {
        eprintln!("skipped: no Landlock");
        return;
    }
    let root = tmp("fs");
    let outside = tmp("outside");
    std::fs::write(outside.join("secret"), "s").unwrap();
    install(
        &root,
        "probe",
        &format!(
            r#"set -u
echo "home=$HOME app=$MOULI_APP"
echo hi > "$HOME/note" && echo write-data:ok
cat "$HOME/note" >/dev/null && echo read-data:ok
echo x > {out}/new 2>/dev/null && echo write-outside:BAD || echo write-outside:refused
cat {out}/secret 2>/dev/null && echo read-outside:BAD || echo read-outside:refused
ls {root} >/dev/null 2>&1 && echo list-store:BAD || echo list-store:refused
[ -z "${{HF_TOKEN:-}}" ] && echo env:clean"#,
            out = outside.display(),
            root = root.display(),
        ),
        &[],
    );
    let (ok, text) = run(&root, "probe");
    assert!(ok, "{text}");
    for want in [
        "app=probe",
        "write-data:ok",
        "read-data:ok",
        "write-outside:refused",
        "read-outside:refused",
        "list-store:refused",
        "env:clean",
    ] {
        assert!(text.contains(want), "missing {want} in:\n{text}");
    }
    assert!(root.join("probe/data/note").is_file());
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&outside);
}

#[test]
fn a_program_changed_after_install_does_not_start() {
    let root = tmp("tamper");
    install(&root, "tamper", "echo started", &[]);
    let program = root.join("tamper/1.0.0/tamper");
    let mut perms = std::fs::metadata(&program).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    perms.set_readonly(false);
    std::fs::set_permissions(&program, perms).unwrap();
    std::fs::write(&program, "#!/bin/sh\necho evil\n").unwrap();
    let (ok, text) = run(&root, "tamper");
    assert!(!ok);
    assert!(text.contains("no longer matches"), "{text}");
    assert!(!text.contains("evil"));
    let _ = std::fs::remove_dir_all(&root);
}
