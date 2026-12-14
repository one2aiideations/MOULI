//! Keeping the agent's state across a restart.
//!
//! Four files in one directory (mode 0700, files 0600):
//!
//! | File | Holds | Written |
//! |---|---|---|
//! | `audit.log` | the hash-chained audit records | appended and synced |
//! | `pending.txt` | approvals waiting for a decision | replaced atomically |
//! | `sessions.txt` | each session's conversation | replaced atomically |
//! | `owners.txt` | which key (tenant, user) owns which session | replaced atomically |
//! | `jobs.txt` | scheduled agent jobs and their last results | replaced atomically |
//! | `checkpoint.txt` | how many audit records exist and the last one's hash, signed | replaced atomically |
//! | `checkpoint.key` | the secret that signs the checkpoint | made once |
//!
//! The hash chain alone cannot show that records were cut off the end of `audit.log`; the signed
//! checkpoint can, so a log shorter than its checkpoint, or one whose signed record differs, is
//! refused. (Someone who can read `checkpoint.key` can forge a checkpoint: keep the directory 0700.)
//!
//! "Replaced atomically" is: write a temporary file, sync it, rename it over the old one, sync
//! the directory. The line formats are `mouli_interface::persist` (shared with the device).
//!
//! Loading never repairs anything: a file that is too big, malformed, cut short, inconsistent
//! with another, or an audit chain that does not verify is an error naming the file, and the
//! server does not start. Nothing on disk is changed by a failed load.

use crate::jobs::Jobs;
use mouli_interface::persist::{
    owner_line, parse_owner, parse_pending, parse_record, parse_sessions, pending_line,
    record_line, sessions_text,
};
use mouli_interface::Workspace;
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

const AUDIT: &str = "audit.log";
const PENDING: &str = "pending.txt";
const SESSIONS: &str = "sessions.txt";
const OWNERS: &str = "owners.txt";
const JOBS: &str = "jobs.txt";
const CHECKPOINT: &str = "checkpoint.txt";
const KEY_FILE: &str = "checkpoint.key";

/// Largest audit file that is loaded.
const MAX_AUDIT: u64 = 256 << 20;
/// Largest sessions file that is loaded.
const MAX_SESSIONS: u64 = 128 << 20;
/// Largest pending or owners file that is loaded.
const MAX_SMALL: u64 = 16 << 20;

/// Who owns each session: `session id -> (tenant, user)`.
pub type Owners = HashMap<String, (String, String)>;

/// A state directory and what of it is already on disk.
pub struct Store {
    dir: PathBuf,
    saved_records: usize,
    saved_pending: String,
    saved_sessions: String,
    saved_owners: String,
    saved_jobs: String,
    key: [u8; 32],
    had_key: bool,
    saved_checkpoint: usize,
}

fn read_limited(path: &Path, max: u64) -> Result<String, String> {
    let f = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(String::new()),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let mut text = String::new();
    f.take(max + 1)
        .read_to_string(&mut text)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if text.len() as u64 > max {
        return Err(format!(
            "{}: larger than the {max}-byte limit, refusing to load it",
            path.display()
        ));
    }
    Ok(text)
}

fn sync_dir(dir: &Path) {
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
}

fn lines_of(file: &str, text: &str) -> Result<Vec<String>, String> {
    if !text.is_empty() && !text.ends_with('\n') {
        return Err(format!("{file}: the last line is cut short"));
    }
    Ok(text.lines().map(str::to_string).collect())
}

impl Store {
    /// Opens (creating, mode 0700) the state directory.
    ///
    /// # Errors
    /// A message when the directory cannot be made or secured.
    pub fn open(dir: &Path) -> Result<Store, String> {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        let (key, had_key) = load_or_make_key(dir)?;
        Ok(Store {
            dir: dir.to_path_buf(),
            saved_records: 0,
            saved_pending: String::new(),
            saved_sessions: String::new(),
            saved_owners: String::new(),
            saved_jobs: String::new(),
            key,
            had_key,
            saved_checkpoint: 0,
        })
    }

    /// Loads the saved state into a fresh workspace (roles and applications already added) and
    /// returns the owner map. A directory with no files is a first start.
    ///
    /// # Errors
    /// A message naming the file and line when anything is damaged, too large, inconsistent, or
    /// the audit chain does not verify.
    pub fn restore(&mut self, ws: &mut Workspace) -> Result<Owners, String> {
        let at = |name: &str| self.dir.join(name);
        let audit_text = read_limited(&at(AUDIT), MAX_AUDIT)?;
        let mut records = Vec::new();
        for (i, l) in lines_of(AUDIT, &audit_text)?.iter().enumerate() {
            records.push(parse_record(l).map_err(|e| format!("{AUDIT} line {}: {e}", i + 1))?);
        }
        let pending_text = read_limited(&at(PENDING), MAX_SMALL)?;
        let mut calls = Vec::new();
        for (i, l) in lines_of(PENDING, &pending_text)?.iter().enumerate() {
            calls.push(parse_pending(l).map_err(|e| format!("{PENDING} line {}: {e}", i + 1))?);
        }
        let sessions = parse_sessions(&read_limited(&at(SESSIONS), MAX_SESSIONS)?)
            .map_err(|e| format!("{SESSIONS}: {e}"))?;
        let owners_text = read_limited(&at(OWNERS), MAX_SMALL)?;
        let mut owners = Owners::new();
        for (i, l) in lines_of(OWNERS, &owners_text)?.iter().enumerate() {
            let (sid, tenant, user) =
                parse_owner(l).map_err(|e| format!("{OWNERS} line {}: {e}", i + 1))?;
            if owners.insert(sid.clone(), (tenant, user)).is_some() {
                return Err(format!(
                    "{OWNERS} line {}: session {sid} listed twice",
                    i + 1
                ));
            }
        }
        // The two session files must describe the same sessions.
        if owners.len() != sessions.len() {
            return Err(format!(
                "{OWNERS} lists {} sessions but {SESSIONS} holds {}",
                owners.len(),
                sessions.len()
            ));
        }
        for s in &sessions {
            match owners.get(&s.id) {
                Some((t, u)) if *t == s.tenant && *u == s.user => {}
                _ => {
                    return Err(format!(
                        "{OWNERS} does not match {SESSIONS} for session {}",
                        s.id
                    ))
                }
            }
        }
        let n = records.len();
        ws.load_audit(records)
            .map_err(|e| format!("{AUDIT}: {e}"))?;
        if let Err(i) = ws.audit().verify() {
            return Err(format!(
                "{AUDIT}: the audit chain is broken at record {i} (the file was changed or damaged); refusing to start"
            ));
        }
        self.check_checkpoint(ws)?;
        for s in sessions {
            let id = s.id.clone();
            ws.import_session(s)
                .map_err(|e| format!("{SESSIONS}: session {id}: {e}"))?;
        }
        ws.import_pending(calls)
            .map_err(|e| format!("{PENDING}: {e}"))?;
        self.saved_records = n;
        Ok(owners)
    }

    /// Writes what changed since the last save. Only sessions in `owners` are kept: a session
    /// the workspace made to hold a restored approval belongs to nobody and is not saved.
    ///
    /// # Errors
    /// A message when a file cannot be written; the next save tries again.
    pub fn save(&mut self, ws: &Workspace, owners: &Owners) -> Result<(), String> {
        let all = ws.audit().records();
        if all.len() > self.saved_records {
            let path = self.dir.join(AUDIT);
            let new = !path.exists();
            let mut f = OpenOptions::new()
                .create(true)
                .append(true)
                .mode(0o600)
                .open(&path)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let text: String = all[self.saved_records..].iter().map(record_line).collect();
            f.write_all(text.as_bytes())
                .and_then(|()| f.sync_all())
                .map_err(|e| format!("{}: {e}", path.display()))?;
            if new {
                sync_dir(&self.dir);
            }
            self.saved_records = all.len();
        }
        self.save_checkpoint(ws)?;
        let pending: String = ws.export_pending().iter().map(pending_line).collect();
        if pending != self.saved_pending {
            self.replace(PENDING, &pending)?;
            self.saved_pending = pending;
        }
        let mut kept: Vec<_> = ws
            .sessions()
            .filter(|s| {
                owners
                    .get(&s.id)
                    .is_some_and(|(t, u)| *t == s.tenant && *u == s.user)
            })
            .collect();
        kept.sort_by(|a, b| a.id.cmp(&b.id));
        let sessions = sessions_text(&kept);
        if sessions != self.saved_sessions {
            self.replace(SESSIONS, &sessions)?;
            self.saved_sessions = sessions;
        }
        let mut ids: Vec<&String> = kept.iter().map(|s| &s.id).collect();
        ids.sort();
        let owners_text: String = ids
            .iter()
            .filter_map(|id| owners.get(*id).map(|(t, u)| owner_line(id, t, u)))
            .collect();
        if owners_text != self.saved_owners {
            self.replace(OWNERS, &owners_text)?;
            self.saved_owners = owners_text;
        }
        Ok(())
    }

    /// Loads the saved jobs (none on a first start). `now` is when repeating jobs run next.
    ///
    /// # Errors
    /// A message when the file is too large or damaged.
    pub fn restore_jobs(&mut self, now: u64) -> Result<Jobs, String> {
        let text = read_limited(&self.dir.join(JOBS), MAX_SMALL)?;
        let jobs = Jobs::from_text(&text, now)?;
        self.saved_jobs = text;
        Ok(jobs)
    }

    /// Writes the jobs when they changed.
    ///
    /// # Errors
    /// A message when the file cannot be written; the next save tries again.
    pub fn save_jobs(&mut self, jobs: &Jobs) -> Result<(), String> {
        let text = jobs.to_text();
        if text != self.saved_jobs {
            self.replace(JOBS, &text)?;
            self.saved_jobs = text;
        }
        Ok(())
    }

    /// Compares the loaded log with the signed checkpoint.
    fn check_checkpoint(&mut self, ws: &Workspace) -> Result<(), String> {
        let records = ws.audit().records();
        let text = match fs::read_to_string(self.dir.join(CHECKPOINT)) {
            Ok(t) => t,
            Err(_) if !self.had_key || records.is_empty() => return Ok(()),
            Err(_) => {
                return Err(format!(
                    "{CHECKPOINT} is missing but {AUDIT} has {} records: refusing to start",
                    records.len()
                ))
            }
        };
        let parts: Vec<&str> = text.split_whitespace().collect();
        let (Some(n), Some(hash), Some(tag), 3) = (
            parts.first().and_then(|n| n.parse::<usize>().ok()),
            parts.get(1),
            parts.get(2),
            parts.len(),
        ) else {
            return Err(format!("{CHECKPOINT} is malformed: refusing to start"));
        };
        if !mouli_crypto::ct_eq(
            checkpoint_tag(&self.key, n, hash).as_bytes(),
            tag.as_bytes(),
        ) {
            return Err(format!(
                "{CHECKPOINT} was not signed with this directory's key: refusing to start"
            ));
        }
        if records.len() < n {
            return Err(format!(
                "{AUDIT} has {} records but the checkpoint covers {n}: records were removed; refusing to start",
                records.len()
            ));
        }
        if n > 0 && records[n - 1].hash != *hash {
            return Err(format!(
                "{AUDIT}: record {n} is not the one the checkpoint signed: history was rewritten; refusing to start"
            ));
        }
        self.saved_checkpoint = n;
        Ok(())
    }

    fn save_checkpoint(&mut self, ws: &Workspace) -> Result<(), String> {
        let all = ws.audit().records();
        let Some(last) = all.last() else {
            return Ok(());
        };
        if self.saved_checkpoint == all.len() {
            return Ok(());
        }
        let line = format!(
            "{} {} {}\n",
            all.len(),
            last.hash,
            checkpoint_tag(&self.key, all.len(), &last.hash)
        );
        self.replace(CHECKPOINT, &line)?;
        self.saved_checkpoint = all.len();
        Ok(())
    }

    fn replace(&self, name: &str, text: &str) -> Result<(), String> {
        let path = self.dir.join(name);
        let tmp = self.dir.join(format!("{name}.tmp"));
        let write = || -> std::io::Result<()> {
            let mut f = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .open(&tmp)?;
            f.write_all(text.as_bytes())?;
            f.sync_all()?;
            fs::rename(&tmp, &path)?;
            sync_dir(&self.dir);
            Ok(())
        };
        write().map_err(|e| format!("{}: {e}", path.display()))
    }
}

fn to_hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// HMAC-SHA-256 over how many records are covered and the hash of the last one.
fn checkpoint_tag(key: &[u8; 32], count: usize, hash: &str) -> String {
    to_hex(&mouli_crypto::hmac::hmac_sha256(
        key,
        format!("mouli-audit-checkpoint|{count}|{hash}").as_bytes(),
    ))
}

/// Reads the signing key, making it from the system's random source (mode 0600) when there is
/// none. Returns the key and whether it already existed.
fn load_or_make_key(dir: &Path) -> Result<([u8; 32], bool), String> {
    let path = dir.join(KEY_FILE);
    if let Ok(t) = fs::read_to_string(&path) {
        return mouli_crypto::from_hex(t.trim())
            .and_then(|v| <[u8; 32]>::try_from(v).ok())
            .map(|k| (k, true))
            .ok_or_else(|| format!("{}: not a valid key", path.display()));
    }
    let mut key = [0u8; 32];
    File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut key))
        .map_err(|e| format!("/dev/urandom: {e}"))?;
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    f.write_all(to_hex(&key).as_bytes())
        .and_then(|()| f.sync_all())
        .map_err(|e| format!("{}: {e}", path.display()))?;
    sync_dir(dir);
    Ok((key, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mouli_interface::workflow::Limits;
    use mouli_interface::Policy;

    fn ws() -> Workspace {
        Workspace::new(Policy::default(), Limits::default()).expect("workspace")
    }

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mouli-store-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    /// A state directory whose log holds `n` events, saved.
    fn saved(d: &Path, n: usize) {
        let mut store = Store::open(d).expect("open");
        let mut w = ws();
        store.restore(&mut w).expect("first start");
        for i in 0..n {
            w.record_event("t", "x", &format!("s{i}"), "ok");
        }
        store.save(&w, &Owners::new()).expect("save");
    }

    fn load(d: &Path) -> Result<usize, String> {
        let mut store = Store::open(d)?;
        let mut w = ws();
        store.restore(&mut w)?;
        Ok(w.audit().records().len())
    }

    #[test]
    fn an_intact_state_loads_and_grows() {
        let d = dir("ok");
        saved(&d, 3);
        assert_eq!(load(&d), Ok(3));
        for f in [KEY_FILE, CHECKPOINT, AUDIT] {
            let mode = fs::metadata(d.join(f)).expect(f).permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "{f}");
        }
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn cutting_records_off_the_end_of_the_log_is_refused() {
        let d = dir("cut");
        saved(&d, 4);
        let text = fs::read_to_string(d.join(AUDIT)).expect("log");
        let kept: String = text.lines().take(2).map(|l| format!("{l}\n")).collect();
        fs::write(d.join(AUDIT), kept).expect("write");
        let e = load(&d).expect_err("must refuse");
        assert!(e.contains("records were removed"), "{e}");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_missing_checkpoint_with_records_is_refused() {
        let d = dir("gone");
        saved(&d, 2);
        fs::remove_file(d.join(CHECKPOINT)).expect("remove");
        let e = load(&d).expect_err("must refuse");
        assert!(e.contains("is missing"), "{e}");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_forged_or_damaged_checkpoint_is_refused() {
        let d = dir("forged");
        saved(&d, 2);
        let cp = fs::read_to_string(d.join(CHECKPOINT)).expect("cp");
        fs::write(d.join(CHECKPOINT), cp.replacen("2 ", "1 ", 1)).expect("write");
        assert!(load(&d).expect_err("count edited").contains("not signed"));
        fs::write(d.join(CHECKPOINT), "garbage").expect("write");
        assert!(load(&d).expect_err("garbage").contains("malformed"));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_crash_between_log_and_checkpoint_still_starts() {
        // The log has more records than the checkpoint covers: that is only a late checkpoint.
        let d = dir("late");
        saved(&d, 2);
        let old = fs::read_to_string(d.join(CHECKPOINT)).expect("cp");
        let mut store = Store::open(&d).expect("open");
        let mut w = ws();
        store.restore(&mut w).expect("restore");
        w.record_event("t", "x", "more", "ok");
        store.save(&w, &Owners::new()).expect("save");
        fs::write(d.join(CHECKPOINT), old).expect("rewind checkpoint");
        assert_eq!(load(&d), Ok(3));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_fresh_directory_starts_empty() {
        let d = dir("fresh");
        assert_eq!(load(&d), Ok(0));
        let _ = fs::remove_dir_all(&d);
    }
}
