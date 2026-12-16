//! A small vault of secrets that an agent can use without ever seeing them.
//!
//! An operator lists secrets in a file, one per line: `tenant name host-pattern value`. The value
//! is the rest of the line. A secret belongs to one tenant and may be sent only to the hosts in its
//! pattern. The agent knows names (`browser.secrets` lists them) and asks for a secret by name
//! (`browser.fill id=4 secret=bank-password`); the value is put into the request at the moment it
//! is sent, is never shown to the agent, and is removed from anything a page shows back.
//!
//! The file must be readable by its owner only, and a server that cannot read it does not start.

use crate::web::host_matches;
use std::collections::BTreeMap;

/// Shortest value that is looked for in page text to be hidden. Shorter ones would blank
/// ordinary words.
const MIN_SCRUB: usize = 4;

/// One secret and where it may go.
#[derive(Clone, PartialEq, Eq)]
pub struct Secret {
    hosts: Vec<String>,
    value: String,
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Secret({} hosts, value hidden)", self.hosts.len())
    }
}

impl Secret {
    /// The value. Only the code that sends the request calls this.
    pub(crate) fn value(&self) -> &str {
        &self.value
    }

    /// Whether this secret may be sent to `host`.
    #[must_use]
    pub fn allows(&self, host: &str) -> bool {
        self.hosts.iter().any(|p| host_matches(p, host))
    }
}

/// The secrets of every tenant.
#[derive(Debug, Clone, Default)]
pub struct Vault {
    by: BTreeMap<(String, String), Secret>,
}

fn plain(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
}

impl Vault {
    /// Reads a vault: one `tenant name host-pattern value` per line; blank lines and lines
    /// starting with `#` are ignored.
    ///
    /// # Errors
    /// A line that is not those four parts, a name with odd characters, or a name used twice
    /// for one tenant.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut by = BTreeMap::new();
        for (i, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut w = line.splitn(4, char::is_whitespace);
            let (Some(tenant), Some(name), Some(host)) = (w.next(), w.next(), w.next()) else {
                return Err(format!(
                    "line {}: expected `tenant name host-pattern value`",
                    i + 1
                ));
            };
            let value = w.next().unwrap_or("").trim();
            if value.is_empty() {
                return Err(format!("line {}: the value is missing", i + 1));
            }
            if !plain(name) {
                return Err(format!(
                    "line {}: a name is letters, digits, _ - . (up to 64)",
                    i + 1
                ));
            }
            let key = (tenant.to_string(), name.to_string());
            if by.contains_key(&key) {
                return Err(format!(
                    "line {}: {name} is listed twice for {tenant}",
                    i + 1
                ));
            }
            by.insert(
                key,
                Secret {
                    hosts: vec![host.to_string()],
                    value: value.to_string(),
                },
            );
        }
        Ok(Self { by })
    }

    /// Whether there is nothing in the vault.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by.is_empty()
    }

    /// The secret `name` of `tenant`.
    #[must_use]
    pub fn get(&self, tenant: &str, name: &str) -> Option<&Secret> {
        self.by.get(&(tenant.to_string(), name.to_string()))
    }

    /// Names and host patterns of `tenant`'s secrets, never values.
    #[must_use]
    pub fn names(&self, tenant: &str) -> Vec<(&str, &[String])> {
        self.by
            .iter()
            .filter(|((t, _), _)| t == tenant)
            .map(|((_, n), s)| (n.as_str(), s.hosts.as_slice()))
            .collect()
    }

    /// `text` with every value of `tenant`'s secrets replaced by `[secret name]`.
    #[must_use]
    pub fn scrub(&self, tenant: &str, text: &str) -> String {
        let mut out = text.to_string();
        for ((t, name), s) in &self.by {
            if t == tenant && s.value.len() >= MIN_SCRUB {
                out = out.replace(&s.value, &format!("[secret {name}]"));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_vault_is_read_line_by_line_and_bad_lines_are_refused() {
        let v = Vault::parse(
            "# bank\nacme bank-pass bank.example.com  correct horse battery\nacme api *.example.org tok_123\nbeta bank-pass other.net x1y2z3\n",
        )
        .unwrap();
        assert_eq!(
            v.get("acme", "bank-pass").unwrap().value(),
            "correct horse battery"
        );
        assert!(v
            .get("acme", "bank-pass")
            .unwrap()
            .allows("bank.example.com"));
        assert!(!v
            .get("acme", "bank-pass")
            .unwrap()
            .allows("evil.example.com"));
        assert!(v.get("acme", "api").unwrap().allows("a.example.org"));
        assert!(v.get("gamma", "api").is_none(), "another tenant has none");
        let names: Vec<&str> = v.names("acme").iter().map(|n| n.0).collect();
        assert_eq!(names, ["api", "bank-pass"]);
        for bad in [
            "acme a",
            "acme a host",
            "acme a host ",
            "acme b@d host v",
            "acme a h v\nacme a h w",
        ] {
            assert!(Vault::parse(bad).is_err(), "{bad}");
        }
        assert!(Vault::parse("").unwrap().is_empty());
    }

    #[test]
    fn values_are_hidden_from_text_and_from_debug_output() {
        let v = Vault::parse("acme pw h.example hunter2222\nacme tiny h.example abc\n").unwrap();
        assert_eq!(
            v.scrub("acme", "you sent hunter2222 and abc"),
            "you sent [secret pw] and abc"
        );
        assert_eq!(v.scrub("beta", "hunter2222"), "hunter2222");
        let shown = format!("{:?}", v.get("acme", "pw").unwrap());
        assert!(!shown.contains("hunter"), "{shown}");
        assert!(!format!("{v:?}").contains("hunter"));
    }
}
