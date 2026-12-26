//! Starting a store app, each in its own sandbox.
//!
//! moulid runs many threads, and a sandbox must be put on a process before it has any, so an
//! app is started through a fresh copy of moulid: [`command`] builds
//! `moulid app-run --root DIR ID ARGS`,
//! and that process ([`run`]) reads the app's entry, checks the program against it, gives up
//! root for the app's own user, shuts itself in, and only then becomes the program.
//!
//! Inside, an app may:
//! - write only in its own `data` folder (its home and temporary folder);
//! - read only that folder, its own program folder, and the system files a program needs to
//!   start and to use TLS (`/usr`, `/lib`, `/bin`, certificates, name lookup, time zone);
//! - use TCP only when its entry names network hosts (which hosts is not yet enforced; UDP is
//!   not covered by the kernel feature used);
//! - not signal anything outside its sandbox, nor reach abstract Unix sockets made outside it.
//!
//! The capabilities an entry asks for are not granted yet: there is no way for an app to reach
//! one, so none is given.

use mouli_update::apps::{self, LaunchPlan};
use std::path::{Path, PathBuf};
use std::process::Command;

/// System files every app may read (ones missing on this system are passed over).
pub const SYSTEM_READS: &[&str] = &[
    "/usr",
    "/lib",
    "/lib64",
    "/bin",
    "/etc/ssl",
    "/etc/resolv.conf",
    "/etc/hosts",
    "/etc/nsswitch.conf",
    "/etc/localtime",
    "/dev/urandom",
    "/dev/zero",
    "/proc/self",
];

/// First user id given to apps; ids run to `APP_UID_BASE + APP_UID_SPAN - 1`.
pub const APP_UID_BASE: u32 = 61_000;
/// How many ids apps share out.
pub const APP_UID_SPAN: u32 = 4_000;

/// The user (and group) id the app `id` runs as when started by root. Stable for an id; two
/// apps may share one, which gives neither anything, as each is shut in its own folders.
#[must_use]
pub fn uid_for(id: &str) -> u32 {
    // FNV-1a, so the id is the same on every boot and every build.
    let mut h: u32 = 0x811c_9dc5;
    for b in id.bytes() {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    APP_UID_BASE + h % APP_UID_SPAN
}

/// The command that starts app `id` (installed under `root`) with `args` in its sandbox,
/// through this same program.
#[must_use]
pub fn command(root: &Path, id: &str, args: &[String]) -> Command {
    let mut c = Command::new("/proc/self/exe");
    c.arg("app-run").arg("--root").arg(root).arg(id).args(args);
    c
}

/// The folders the app may read, besides the one it writes.
#[must_use]
pub fn reads_for(plan: &LaunchPlan) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = SYSTEM_READS.iter().map(PathBuf::from).collect();
    if let Some(dir) = plan.program.parent() {
        v.push(dir.to_path_buf());
    }
    v
}

/// `moulid app-run ID [ARGS...]`: becomes the app, or returns why it could not.
/// Call it first thing in `main`, before any thread or signal setup.
#[must_use]
pub fn run(root: &Path, args: &[String]) -> String {
    let Some((id, rest)) = args.split_first() else {
        return "usage: moulid app-run ID [ARGS...]".into();
    };
    let plan = match apps::launch_plan(root, id) {
        Ok(p) => p,
        Err(e) => return e.to_string(),
    };
    if let Err(e) = std::fs::create_dir_all(&plan.data) {
        return format!("{}: {e}", plan.data.display());
    }
    if let Err(e) = become_app_user(id, &plan.data) {
        return e;
    }
    let reads = reads_for(&plan);
    let read_refs: Vec<&Path> = reads.iter().map(PathBuf::as_path).collect();
    let write = [plan.data.as_path()];
    let policy = mouli_sandbox::Policy {
        write: &write,
        read: Some(&read_refs),
        tcp: !plan.net.is_empty(),
        scoped: true,
    };
    if let Err(e) = mouli_sandbox::confine(&policy) {
        return format!("{id}: not started without its sandbox: {e}");
    }
    mouli_utility::child::with_stop_signals(|| exec(&plan, rest))
}

#[cfg(unix)]
fn exec(plan: &LaunchPlan, args: &[String]) -> String {
    use std::os::unix::process::CommandExt;
    let e = Command::new(&plan.program)
        .args(args)
        .env_clear()
        .envs(plan.env.iter().map(|(k, v)| (k, v)))
        .current_dir(&plan.data)
        .exec();
    format!("{}: {e}", plan.program.display())
}

#[cfg(not(unix))]
fn exec(_: &LaunchPlan, _: &[String]) -> String {
    "apps run only on Linux".into()
}

/// When this process is root, hands `data` to the app's own user and becomes that user for
/// good (no extra groups, no capabilities). Anyone else stays who they are.
#[cfg(target_os = "linux")]
fn become_app_user(id: &str, data: &Path) -> Result<(), String> {
    use nix::unistd::{geteuid, setgroups, setresgid, setresuid, Gid, Uid};
    if !geteuid().is_root() {
        return Ok(());
    }
    let n = uid_for(id);
    let (uid, gid) = (Uid::from_raw(n), Gid::from_raw(n));
    std::os::unix::fs::chown(data, Some(n), Some(n))
        .map_err(|e| format!("{}: {e}", data.display()))?;
    // Groups, then group, then user: the order that leaves nothing of root behind.
    setgroups(&[])
        .and_then(|()| setresgid(gid, gid, gid))
        .and_then(|()| setresuid(uid, uid, uid))
        .map_err(|e| format!("{id}: could not give up root: {e}"))?;
    if setresuid(Uid::from_raw(0), Uid::from_raw(0), Uid::from_raw(0)).is_ok() {
        return Err(format!("{id}: root could be taken back; not starting"));
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn become_app_user(_: &str, _: &Path) -> Result<(), String> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn app_ids_map_to_stable_ids_in_the_app_range() {
        for id in ["archive", "mail", "studio", "x1"] {
            let u = uid_for(id);
            assert!((APP_UID_BASE..APP_UID_BASE + APP_UID_SPAN).contains(&u));
            assert_eq!(u, uid_for(id));
        }
        assert_ne!(uid_for("archive"), uid_for("mail"));
    }

    #[test]
    fn the_command_goes_through_a_fresh_copy_of_this_program() {
        let c = command(Path::new("/r"), "archive", &["get".into(), "all".into()]);
        assert_eq!(c.get_program(), "/proc/self/exe");
        let a: Vec<_> = c.get_args().collect();
        assert_eq!(a, ["app-run", "--root", "/r", "archive", "get", "all"]);
    }

    #[test]
    fn a_missing_app_is_reported_not_run() {
        let root = std::env::temp_dir().join(format!("moulid-apprun-{}", std::process::id()));
        let msg = run(&root, &["nope".into()]);
        assert!(msg.contains("nope is not installed"), "{msg}");
        assert!(run(&root, &[]).starts_with("usage"));
    }
}
