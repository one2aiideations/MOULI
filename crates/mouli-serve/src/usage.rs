//! A daily token allowance for each API key.
//!
//! With a limit set, a key may use that many tokens (prompt plus generated) per UTC day. Once a
//! key has used the allowance, further chat requests are refused with 429 until the day rolls
//! over. A request that starts under the limit is allowed to finish, so a key can go over by at
//! most one request's tokens. Counts are kept in memory: a restart gives everyone a fresh day.

use std::collections::HashMap;
use std::sync::Mutex;

/// Seconds in a day.
pub const DAY: u64 = 86_400;

/// Tokens used today, per key.
pub struct Usage {
    limit: u64,
    used: Mutex<HashMap<String, (u64, u64)>>,
}

impl Usage {
    /// An allowance of `limit` tokens a day; `0` means no limit (usage is still counted).
    #[must_use]
    pub fn new(limit: u64) -> Self {
        Self {
            limit,
            used: Mutex::new(HashMap::new()),
        }
    }

    /// The daily limit, if there is one.
    #[must_use]
    pub fn limit(&self) -> Option<u64> {
        (self.limit > 0).then_some(self.limit)
    }

    /// Tokens `key` has used on the day `now` (Unix seconds) falls in.
    #[must_use]
    pub fn used(&self, key: &str, now: u64) -> u64 {
        let day = now / DAY;
        self.used
            .lock()
            .ok()
            .and_then(|m| m.get(key).copied())
            .filter(|(d, _)| *d == day)
            .map_or(0, |(_, n)| n)
    }

    /// Whether `key` may start another request now; if not, the seconds until its day resets.
    ///
    /// # Errors
    /// The seconds to wait, when the allowance is used up.
    pub fn check(&self, key: &str, now: u64) -> Result<(), u64> {
        match self.limit() {
            Some(l) if self.used(key, now) >= l => Err(DAY - now % DAY),
            _ => Ok(()),
        }
    }

    /// Adds `tokens` to `key`'s count for today and forgets counts from earlier days.
    pub fn add(&self, key: &str, now: u64, tokens: u64) {
        let day = now / DAY;
        if let Ok(mut m) = self.used.lock() {
            m.retain(|_, (d, _)| *d == day);
            let e = m.entry(key.to_string()).or_insert((day, 0));
            e.1 = e.1.saturating_add(tokens);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_is_refused_once_it_has_used_its_day_and_gets_a_fresh_one_after() {
        let u = Usage::new(100);
        let t0 = 5 * DAY + 3600;
        assert!(u.check("a", t0).is_ok());
        u.add("a", t0, 60);
        assert!(u.check("a", t0).is_ok());
        u.add("a", t0, 60); // 120 now: over by one request, which is allowed
        assert_eq!(u.used("a", t0), 120);
        assert_eq!(u.check("a", t0), Err(DAY - 3600));
        assert!(u.check("b", t0).is_ok(), "another key is not held back");
        assert!(u.check("a", t0 + DAY).is_ok(), "next day");
        assert_eq!(u.used("a", t0 + DAY), 0);
        u.add("b", t0 + DAY, 1);
        assert_eq!(u.used("a", t0), 0, "yesterday's counts are forgotten");
    }

    #[test]
    fn no_limit_means_no_refusal_but_still_counts() {
        let u = Usage::new(0);
        u.add("a", 10, u64::MAX);
        u.add("a", 10, 5);
        assert!(u.check("a", 10).is_ok());
        assert_eq!(u.used("a", 10), u64::MAX, "saturates, never wraps");
        assert_eq!(u.limit(), None);
    }
}
