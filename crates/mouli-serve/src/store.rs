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
//!
//! "Replaced atomically" is: write a temporary file, sync it, rename it over the old one, sync
//! the directory. The line formats are `mouli_interface::persist` (shared with the device).
//!
//! Loading never repairs anything: a file that is too big, malformed, cut short, inconsistent
//! with another, or an audit chain that does not verify is an error naming the file, and the
//! server does not start. Nothing on disk is changed by a failed load.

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
        Ok(Store {
            dir: dir.to_path_buf(),
            saved_records: 0,
            saved_pending: String::new(),
            saved_sessions: String::new(),
            saved_owners: String::new(),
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
