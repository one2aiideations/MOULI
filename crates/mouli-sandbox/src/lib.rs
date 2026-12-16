//! Keeps a process from writing outside the folders it was given.
//!
//! This uses Landlock, a Linux feature (kernel 5.13 and later) that lets a process shut doors on
//! itself: once [`restrict_writes`] has run, the process and everything it starts can create,
//! change, rename or delete files only under the folders listed, whatever bug or trick comes
//! later. Reading is not limited. The restriction cannot be undone by the process.
//!
//! It is a second lock behind the checks the tools already make (a path that escapes a folder is
//! refused by the tool first); it matters on the day one of those checks has a mistake.
//!
//! The three system calls are made through `libc`; that is the only `unsafe` in this crate, and
//! every call passes pointers to values that live through the call. It is written from the
//! kernel's public documentation of the interface (`Documentation/userspace-api/landlock.rst`).

#![allow(unsafe_code)]

use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

const SYS_CREATE_RULESET: libc::c_long = 444;
const SYS_ADD_RULE: libc::c_long = 445;
const SYS_RESTRICT_SELF: libc::c_long = 446;
const CREATE_RULESET_VERSION: u32 = 1;
const RULE_PATH_BENEATH: libc::c_int = 1;

// Access rights, by the bit the kernel gives each.
const WRITE_FILE: u64 = 1 << 1;
const REMOVE_DIR: u64 = 1 << 4;
const REMOVE_FILE: u64 = 1 << 5;
const MAKE_CHAR: u64 = 1 << 6;
const MAKE_DIR: u64 = 1 << 7;
const MAKE_REG: u64 = 1 << 8;
const MAKE_SOCK: u64 = 1 << 9;
const MAKE_FIFO: u64 = 1 << 10;
const MAKE_BLOCK: u64 = 1 << 11;
const MAKE_SYM: u64 = 1 << 12;
/// Moving a file between folders (from ABI 2).
const REFER: u64 = 1 << 13;
/// Cutting a file short (from ABI 3).
const TRUNCATE: u64 = 1 << 14;

#[repr(C)]
struct RulesetAttr {
    handled_access_fs: u64,
}

#[repr(C, packed)]
struct PathBeneathAttr {
    allowed_access: u64,
    parent_fd: i32,
}

/// What the kernel gave us.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Applied {
    /// The Landlock version the kernel speaks (1 to 3 or more).
    pub abi: u32,
}

/// The Landlock version this kernel offers, or why it offers none.
///
/// # Errors
/// A message when Landlock is missing or switched off.
pub fn abi() -> Result<u32, String> {
    // SAFETY: a null attribute with size 0 and the version flag asks only for the version.
    let r = unsafe {
        libc::syscall(
            SYS_CREATE_RULESET,
            std::ptr::null::<RulesetAttr>(),
            0usize,
            CREATE_RULESET_VERSION,
        )
    };
    if r < 0 {
        return Err(format!(
            "Landlock is not available here ({})",
            std::io::Error::last_os_error()
        ));
    }
    u32::try_from(r).map_err(|_| "Landlock gave an odd version".to_string())
}

fn writes_for(abi: u32) -> u64 {
    let mut m = WRITE_FILE
        | REMOVE_DIR
        | REMOVE_FILE
        | MAKE_CHAR
        | MAKE_DIR
        | MAKE_REG
        | MAKE_SOCK
        | MAKE_FIFO
        | MAKE_BLOCK
        | MAKE_SYM;
    if abi >= 2 {
        m |= REFER;
    }
    if abi >= 3 {
        m |= TRUNCATE;
    }
    m
}

/// From now on this process (and what it starts) may write, create, delete and rename files only
/// under the folders in `allowed`, and may write the device `/dev/null`. Reading stays free.
/// Folders must exist. Only threads started after this call, and this one, are limited: call it
/// before starting others.
///
/// # Errors
/// A message when the kernel has no Landlock or a folder cannot be opened; then nothing has
/// been restricted.
pub fn restrict_writes(allowed: &[&Path]) -> Result<Applied, String> {
    let abi = abi()?;
    let handled = writes_for(abi);
    let attr = RulesetAttr {
        handled_access_fs: handled,
    };
    // SAFETY: `attr` lives through the call and its size is passed.
    let fd = unsafe {
        libc::syscall(
            SYS_CREATE_RULESET,
            std::ptr::addr_of!(attr),
            std::mem::size_of::<RulesetAttr>(),
            0u32,
        )
    };
    if fd < 0 {
        return Err(format!(
            "creating the Landlock ruleset: {}",
            std::io::Error::last_os_error()
        ));
    }
    let ruleset = i32::try_from(fd).map_err(|_| "odd ruleset descriptor".to_string())?;
    let result = (|| {
        let null = Path::new("/dev/null");
        for (path, rights) in allowed
            .iter()
            .map(|p| (*p, handled))
            .chain(std::iter::once((null, WRITE_FILE | TRUNCATE & handled)))
        {
            add(ruleset, path, rights & handled)?;
        }
        // Without this the kernel refuses a restriction from a process that could gain rights.
        // SAFETY: plain flag-setting call with constant arguments.
        if unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) } != 0 {
            return Err(format!("no_new_privs: {}", std::io::Error::last_os_error()));
        }
        // SAFETY: `ruleset` is the descriptor made above.
        if unsafe { libc::syscall(SYS_RESTRICT_SELF, ruleset, 0u32) } != 0 {
            return Err(format!(
                "restricting this process: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(())
    })();
    // SAFETY: closing the descriptor made above, once.
    unsafe { libc::close(ruleset) };
    result.map(|()| Applied { abi })
}

fn add(ruleset: i32, path: &Path, rights: u64) -> Result<(), String> {
    let c = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| format!("{}: a name with a NUL byte", path.display()))?;
    // SAFETY: `c` is a valid NUL-ended string for the call.
    let fd = unsafe { libc::open(c.as_ptr(), libc::O_PATH | libc::O_CLOEXEC) };
    if fd < 0 {
        return Err(format!(
            "{}: {}",
            path.display(),
            std::io::Error::last_os_error()
        ));
    }
    let rule = PathBeneathAttr {
        allowed_access: rights,
        parent_fd: fd,
    };
    // SAFETY: `rule` lives through the call; `ruleset` and `fd` are open descriptors.
    let r = unsafe {
        libc::syscall(
            SYS_ADD_RULE,
            ruleset,
            RULE_PATH_BENEATH,
            std::ptr::addr_of!(rule),
            0u32,
        )
    };
    let err = std::io::Error::last_os_error();
    // SAFETY: closing the descriptor opened above, once.
    unsafe { libc::close(fd) };
    if r != 0 {
        return Err(format!("{}: {err}", path.display()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    /// Runs in a child process (the restriction cannot be undone, so the test binary starts
    /// itself again with `MOULI_SANDBOX_CHILD` set to a folder).
    #[test]
    fn child_helper() {
        let Ok(dir) = std::env::var("MOULI_SANDBOX_CHILD") else {
            return;
        };
        let (inside, outside) = (Path::new(&dir).join("in"), Path::new(&dir).join("out"));
        std::fs::create_dir_all(&inside).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("old"), "x").unwrap();
        restrict_writes(&[&inside]).unwrap();
        // Inside: everything works.
        std::fs::write(inside.join("a"), "1").unwrap();
        std::fs::rename(inside.join("a"), inside.join("b")).unwrap();
        std::fs::create_dir(inside.join("d")).unwrap();
        std::fs::remove_file(inside.join("b")).unwrap();
        // Outside: nothing may be made, changed or removed, but reading is free.
        assert!(std::fs::write(outside.join("new"), "1").is_err());
        assert!(std::fs::write(outside.join("old"), "2").is_err());
        assert!(std::fs::remove_file(outside.join("old")).is_err());
        assert!(std::fs::create_dir(outside.join("d")).is_err());
        assert!(std::fs::rename(outside.join("old"), inside.join("moved")).is_err());
        assert!(std::os::unix::fs::symlink("/etc", outside.join("l")).is_err());
        assert_eq!(std::fs::read_to_string(outside.join("old")).unwrap(), "x");
        // The null device still takes writes.
        std::fs::write("/dev/null", "gone").unwrap();
        // Children inherit the limit.
        let st = Command::new("/bin/sh")
            .arg("-c")
            .arg(format!("echo hi > {}/by_child", outside.display()))
            .stderr(std::process::Stdio::null())
            .status()
            .unwrap();
        assert!(!st.success());
    }

    #[test]
    fn writes_outside_the_folders_are_refused_and_inside_are_not() {
        if abi().is_err() {
            eprintln!("skipped: no Landlock on this kernel");
            return;
        }
        let dir = std::env::temp_dir().join(format!("mouli-sandbox-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let st = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "tests::child_helper", "--nocapture"])
            .env("MOULI_SANDBOX_CHILD", &dir)
            .status()
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(st.success());
    }

    #[test]
    fn a_missing_folder_is_reported_and_nothing_changes() {
        if abi().is_err() {
            return;
        }
        // Safe to run here: the folder check fails before the restriction is applied.
        let e = restrict_writes(&[Path::new("/definitely/not/here")]).unwrap_err();
        assert!(e.contains("/definitely/not/here"), "{e}");
    }
}
