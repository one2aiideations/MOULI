//! Line formats for saving a workspace: audit records, held approvals, sessions and the owner
//! map. Pure text in and out; reading and writing files is the host's job (see `mouli-device`
//! and `mouli-serve`).
//!
//! One record per line, fields separated by a tab, with backslash, tab, newline and carriage
//! return escaped so a value can never break the line.

use crate::audit::AuditRecord;
use crate::message::{Role, Session};
use crate::workspace::PendingCall;

/// Escapes backslash, tab, newline and carriage return, so a value fits in one tab-separated line.
#[must_use]
pub fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => o.push_str("\\\\"),
            '\t' => o.push_str("\\t"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            c => o.push(c),
        }
    }
    o
}

/// Undoes [`esc`] (and `\\q`, the escaped `=` used in argument keys).
///
/// # Errors
/// `bad escape` for a backslash that starts no known escape.
pub fn unesc(s: &str) -> Result<String, String> {
    let mut o = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            o.push(c);
            continue;
        }
        match it.next() {
            Some('\\') => o.push('\\'),
            Some('t') => o.push('\t'),
            Some('n') => o.push('\n'),
            Some('r') => o.push('\r'),
            Some('q') => o.push('='),
            _ => return Err("bad escape".into()),
        }
    }
    Ok(o)
}

/// One record as a line. The wall-clock time is a ninth field written only when it is known, so
/// a log without times is byte-for-byte what earlier versions wrote.
#[must_use]
pub fn record_line(r: &AuditRecord) -> String {
    let mut line = format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        r.seq,
        r.tick,
        esc(&r.actor),
        esc(&r.action),
        esc(&r.subject),
        esc(&r.outcome),
        r.prev,
        r.hash
    );
    if r.at != 0 {
        line.push_str(&format!("\t{}", r.at));
    }
    line.push('\n');
    line
}

/// Reads one line made by [`record_line`] (without its newline).
///
/// # Errors
/// A short message when the line is not a record.
pub fn parse_record(line: &str) -> Result<AuditRecord, String> {
    let f: Vec<&str> = line.split('\t').collect();
    if f.len() != 8 && f.len() != 9 {
        return Err("wrong number of fields".into());
    }
    let at = match f.get(8) {
        Some(t) => t.parse().map_err(|_| "bad time")?,
        None => 0,
    };
    Ok(AuditRecord {
        seq: f[0].parse().map_err(|_| "bad seq")?,
        tick: f[1].parse().map_err(|_| "bad tick")?,
        at,
        actor: unesc(f[2])?,
        action: unesc(f[3])?,
        subject: unesc(f[4])?,
        outcome: unesc(f[5])?,
        prev: f[6].into(),
        hash: f[7].into(),
    })
}

/// One held call as a line.
#[must_use]
pub fn pending_line(c: &PendingCall) -> String {
    let args: Vec<String> = c
        .args
        .iter()
        .map(|(k, v)| format!("{}={}", esc(k).replace('=', "\\q"), esc(v)))
        .collect();
    format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
        esc(&c.id),
        esc(&c.tenant),
        esc(&c.user),
        esc(&c.role),
        esc(&c.capability),
        esc(&c.detail),
        c.tick,
        args.join("\t")
    )
}

/// Reads one line made by [`pending_line`] (without its newline).
///
/// # Errors
/// A short message when the line is not a held call.
pub fn parse_pending(line: &str) -> Result<PendingCall, String> {
    let f: Vec<&str> = line.split('\t').collect();
    if f.len() < 7 {
        return Err("wrong number of fields".into());
    }
    let mut args = std::collections::BTreeMap::new();
    // A call with no arguments is written with an empty last field; an argument is never empty
    // (it is at least `k=`).
    for a in f[7..].iter().filter(|a| !a.is_empty()) {
        let (k, v) = a.split_once('=').ok_or("bad argument")?;
        args.insert(unesc(k)?, unesc(v)?);
    }
    Ok(PendingCall {
        id: unesc(f[0])?,
        tenant: unesc(f[1])?,
        user: unesc(f[2])?,
        role: unesc(f[3])?,
        capability: unesc(f[4])?,
        detail: unesc(f[5])?,
        tick: f[6].parse().map_err(|_| "bad tick")?,
        args,
    })
}

/// One saved message: who wrote it, what, and when (logical time).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedMessage {
    /// Author role.
    pub role: Role,
    /// Text content.
    pub content: String,
    /// Logical time of creation.
    pub tick: u64,
}

/// A session in a form that can be saved and restored by [`crate::Workspace::import_session`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedSession {
    /// The session id.
    pub id: String,
    /// Tenant that owns it.
    pub tenant: String,
    /// User who opened it.
    pub user: String,
    /// Role the user acts in.
    pub role: String,
    /// The conversation, oldest first.
    pub messages: Vec<SavedMessage>,
}

fn role_char(r: Role) -> char {
    match r {
        Role::System => 's',
        Role::User => 'u',
        Role::Assistant => 'a',
        Role::Tool => 't',
    }
}

fn char_role(c: &str) -> Option<Role> {
    Some(match c {
        "s" => Role::System,
        "u" => Role::User,
        "a" => Role::Assistant,
        "t" => Role::Tool,
        _ => return None,
    })
}

/// The sessions as text: a line `S` per session followed by a line `M` per message, then a
/// closing `END` line with the number of sessions, so a file cut short is noticed.
#[must_use]
pub fn sessions_text(sessions: &[&Session]) -> String {
    let mut o = String::new();
    for s in sessions {
        o.push_str(&format!(
            "S\t{}\t{}\t{}\t{}\n",
            esc(&s.id),
            esc(&s.tenant),
            esc(&s.user),
            esc(&s.role)
        ));
        for m in s.messages() {
            o.push_str(&format!(
                "M\t{}\t{}\t{}\n",
                role_char(m.role),
                m.tick,
                esc(&m.content)
            ));
        }
    }
    o.push_str(&format!("END\t{}\n", sessions.len()));
    o
}

/// Reads text made by [`sessions_text`]. An empty text is no sessions.
///
/// # Errors
/// A message naming the line when anything is malformed, a message comes before a session, or
/// the closing line is missing or wrong (the file was cut short or edited).
pub fn parse_sessions(text: &str) -> Result<Vec<SavedSession>, String> {
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let mut out: Vec<SavedSession> = Vec::new();
    let mut ended = false;
    for (i, line) in text.lines().enumerate() {
        let n = i + 1;
        if ended {
            return Err(format!("line {n}: text after the closing line"));
        }
        let f: Vec<&str> = line.split('\t').collect();
        match (f[0], f.len()) {
            ("S", 5) => out.push(SavedSession {
                id: unesc(f[1]).map_err(|e| format!("line {n}: {e}"))?,
                tenant: unesc(f[2]).map_err(|e| format!("line {n}: {e}"))?,
                user: unesc(f[3]).map_err(|e| format!("line {n}: {e}"))?,
                role: unesc(f[4]).map_err(|e| format!("line {n}: {e}"))?,
                messages: Vec::new(),
            }),
            ("M", 4) => {
                let s = out
                    .last_mut()
                    .ok_or_else(|| format!("line {n}: a message before any session"))?;
                s.messages.push(SavedMessage {
                    role: char_role(f[1]).ok_or_else(|| format!("line {n}: bad role"))?,
                    tick: f[2].parse().map_err(|_| format!("line {n}: bad tick"))?,
                    content: unesc(f[3]).map_err(|e| format!("line {n}: {e}"))?,
                });
            }
            ("END", 2) => {
                let c: usize = f[1]
                    .parse()
                    .map_err(|_| format!("line {n}: bad closing count"))?;
                if c != out.len() {
                    return Err(format!(
                        "line {n}: the file closes with {c} sessions but holds {}",
                        out.len()
                    ));
                }
                ended = true;
            }
            _ => return Err(format!("line {n}: not a session line")),
        }
    }
    if ended {
        Ok(out)
    } else {
        Err("the closing line is missing (the file was cut short)".into())
    }
}

/// One entry of the session-owner map as a line: session id, tenant, user.
#[must_use]
pub fn owner_line(session: &str, tenant: &str, user: &str) -> String {
    format!("{}\t{}\t{}\n", esc(session), esc(tenant), esc(user))
}

/// Reads one line made by [`owner_line`] (without its newline) as `(session, tenant, user)`.
///
/// # Errors
/// A short message when the line is not an owner entry.
pub fn parse_owner(line: &str) -> Result<(String, String, String), String> {
    let f: Vec<&str> = line.split('\t').collect();
    if f.len() != 3 {
        return Err("wrong number of fields".into());
    }
    Ok((unesc(f[0])?, unesc(f[1])?, unesc(f[2])?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::IdGen;

    #[test]
    fn sessions_round_trip_and_detect_cuts() {
        let mut ids = IdGen::new();
        let mut a = Session::new("ses-1".into(), "t\t1", "ann", "user");
        a.add(Role::User, "hi\nthere\\", 3, &mut ids).unwrap();
        a.add(Role::Assistant, "ok", 4, &mut ids).unwrap();
        let b = Session::new("ses-2".into(), "t", "bob", "admin");
        let text = sessions_text(&[&a, &b]);
        let got = parse_sessions(&text).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].tenant, "t\t1");
        assert_eq!(got[0].messages[0].content, "hi\nthere\\");
        assert_eq!(got[0].messages[1].tick, 4);
        assert!(got[1].messages.is_empty());
        assert_eq!(parse_sessions("").unwrap(), vec![]);
        let cut = &text[..text.len() - 8];
        assert!(parse_sessions(cut).is_err(), "no closing line");
        assert!(parse_sessions(&text.replace("END\t2", "END\t1")).is_err());
        assert!(parse_sessions("M\tu\t1\tx\nEND\t0\n").is_err());
        assert!(parse_sessions(&format!("{text}S\ta\tb\tc\td\n")).is_err());
    }

    #[test]
    fn a_held_call_without_arguments_round_trips() {
        let c = PendingCall {
            id: "apr-1".into(),
            tenant: "t".into(),
            user: "u".into(),
            role: "clerk".into(),
            capability: "x.y".into(),
            args: std::collections::BTreeMap::new(),
            detail: String::new(),
            tick: 2,
        };
        let line = pending_line(&c);
        assert_eq!(parse_pending(line.trim_end_matches('\n')).unwrap(), c);
    }

    #[test]
    fn owner_lines_round_trip() {
        let l = owner_line("ses-1", "a\tb", "u");
        assert_eq!(
            parse_owner(l.trim_end_matches('\n')).unwrap(),
            ("ses-1".into(), "a\tb".into(), "u".into())
        );
        assert!(parse_owner("a\tb").is_err());
    }
}
