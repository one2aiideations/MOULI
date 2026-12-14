//! API keys. Only a SHA-256 hash of each key is stored, so a copy of the key file lets nobody in.
//! A key is checked against every entry without stopping at the first mismatch.

use sha2::{Digest, Sha256};

/// A key's hash.
#[must_use]
pub fn hash_key(key: &str) -> [u8; 32] {
    Sha256::digest(key.as_bytes()).into()
}

/// Lower-case hex.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

/// The line to add to the key file for a new key.
#[must_use]
pub fn key_line(name: &str, key: &str) -> String {
    format!("{name} {}", hex(&hash_key(key)))
}

/// [`key_line`] for a key that may also use the agent endpoints as this person.
#[must_use]
pub fn key_line_for(name: &str, key: &str, who: &Identity) -> String {
    format!(
        "{} {} {} {}",
        key_line(name, key),
        who.tenant,
        who.user,
        who.role
    )
}

/// Who a key acts as on the agent endpoints. The server uses these, never anything a request
/// claims about itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Identity {
    /// The organisation or account; sessions and approvals do not cross tenants.
    pub tenant: String,
    /// The person.
    pub user: String,
    /// Their role (what the workspace lets them do).
    pub role: String,
}

/// A key that matched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// The key's name.
    pub name: String,
    /// Who it acts as; `None` means it may use the model API only.
    pub identity: Option<Identity>,
}

fn plain(s: &str, max: usize) -> bool {
    !s.is_empty()
        && s.len() <= max
        && !s.starts_with('.')
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
}

/// The token in an `Authorization: Bearer <token>` header value.
#[must_use]
pub fn bearer(header: Option<&str>) -> Option<&str> {
    let v = header?;
    let (scheme, token) = v.split_once(' ')?;
    (scheme.eq_ignore_ascii_case("bearer") && !token.trim().is_empty()).then(|| token.trim())
}

/// The keys that may use the server.
#[derive(Debug, Clone, Default)]
pub struct KeyStore {
    entries: Vec<(Entry, [u8; 32])>,
}

impl KeyStore {
    /// Reads the key file: one `name hash` per line; blank lines and `#` comments are skipped.
    /// A name is 1 to 40 of letters, digits, `_`, `.`, `-` and may not repeat.
    ///
    /// # Errors
    /// A message naming the first bad line.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut entries: Vec<(Entry, [u8; 32])> = Vec::new();
        for (i, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let bad = |why: &str| format!("key file line {}: {why}", i + 1);
            let mut it = line.split_whitespace();
            let (Some(name), Some(h)) = (it.next(), it.next()) else {
                return Err(bad("expected `name hash`"));
            };
            let rest: Vec<&str> = it.collect();
            let identity = match rest[..] {
                [] => None,
                [t, u, r] if plain(t, 40) && plain(u, 40) && plain(r, 40) => Some(Identity {
                    tenant: t.into(),
                    user: u.into(),
                    role: r.into(),
                }),
                _ => return Err(bad("expected `name hash` or `name hash tenant user role`")),
            };
            if !plain(name, 40) {
                return Err(bad("bad name"));
            }
            let Some(hash) = unhex(h) else {
                return Err(bad("the hash must be 64 hex digits"));
            };
            if entries.iter().any(|(e, _)| e.name == name) {
                return Err(bad("name repeated"));
            }
            entries.push((
                Entry {
                    name: name.to_string(),
                    identity,
                },
                hash,
            ));
        }
        Ok(KeyStore { entries })
    }

    /// How many keys there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when no key is set (then every protected request is refused).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The key `token` matches, if any.
    #[must_use]
    pub fn lookup(&self, token: &str) -> Option<&Entry> {
        let h = hash_key(token);
        let mut found = None;
        for (entry, stored) in &self.entries {
            if mouli_crypto::ct_eq(&h, stored) && found.is_none() {
                found = Some(entry);
            }
        }
        found
    }

    /// The name of the key `token` matches, if any.
    #[must_use]
    pub fn check(&self, token: &str) -> Option<&str> {
        self.lookup(token).map(|e| e.name.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_matches_its_line_and_nothing_else() {
        let store = KeyStore::parse(&format!(
            "# keys\n\n{}\n{}\n",
            key_line("alice", "sk-alice-secret"),
            key_line("bob", "sk-bob-secret")
        ))
        .unwrap();
        assert_eq!(store.len(), 2);
        assert_eq!(store.check("sk-alice-secret"), Some("alice"));
        assert_eq!(store.check("sk-bob-secret"), Some("bob"));
        assert_eq!(store.check("sk-alice-secre"), None);
        assert_eq!(store.check(""), None);
        assert!(KeyStore::default().check("x").is_none() && KeyStore::default().is_empty());
    }

    #[test]
    fn the_key_file_never_holds_a_key() {
        let l = key_line("a", "sk-visible?");
        assert!(!l.contains("sk-visible"));
        assert_eq!(l.len(), 2 + 64);
    }

    #[test]
    fn bad_key_files_are_refused_with_the_line_number() {
        let h = hex(&hash_key("k"));
        for (text, line) in [
            ("justname\n", 1),
            (&format!("a {h} extra\n") as &str, 1),
            (&format!("{h}\nname nothex\n"), 1),
            (&format!("ok {h}\nbad/name {h}\n"), 2),
            (&format!("ok {h}\nok {h}\n"), 2),
            (&format!("{} {h}\n", "n".repeat(41)), 1),
            ("a 1234\n", 1),
        ] {
            let e = KeyStore::parse(text).unwrap_err();
            assert!(e.contains(&format!("line {line}")), "{text:?} -> {e}");
        }
    }

    #[test]
    fn a_key_may_carry_the_identity_it_acts_as() {
        let who = Identity {
            tenant: "acme".into(),
            user: "ann".into(),
            role: "user".into(),
        };
        let store = KeyStore::parse(&format!(
            "{}\n{}\n",
            key_line_for("ann-key", "sk-ann", &who),
            key_line("plain", "sk-plain")
        ))
        .unwrap();
        assert_eq!(
            store.lookup("sk-ann").unwrap().identity.as_ref(),
            Some(&who)
        );
        assert_eq!(store.lookup("sk-plain").unwrap().identity, None);
        let h = hex(&hash_key("k"));
        for bad in [
            format!("a {h} t u\n"),
            format!("a {h} t u r x\n"),
            format!("a {h} t u bad/role\n"),
            format!("a {h} .. u r\n"),
            format!("a {h} t .hidden r\n"),
            format!(".dot {h}\n"),
        ] {
            assert!(KeyStore::parse(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_bearer_header_is_read_strictly() {
        assert_eq!(bearer(Some("Bearer abc")), Some("abc"));
        assert_eq!(bearer(Some("bearer  abc ")), Some("abc"));
        assert_eq!(bearer(Some("Basic abc")), None);
        assert_eq!(bearer(Some("Bearer ")), None);
        assert_eq!(bearer(Some("Bearer")), None);
        assert_eq!(bearer(None), None);
    }
}
