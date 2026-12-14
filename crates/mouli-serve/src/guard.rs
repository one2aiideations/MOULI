//! Stops an agent session from calling the same thing over and over.
//!
//! A tool-using agent can get stuck: it asks for the same capability again and again, or
//! alternates between two or three calls that never get anywhere. Each session's recent
//! capability calls (the messages that start with `/`) are remembered as short fingerprints, and
//! the guard answers one of three ways: carry on, warn (the call is still allowed), or stop (the
//! call is refused). Ordinary chat is never counted; people repeat themselves in conversation.

use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

/// What to do with a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Nothing unusual.
    Fine,
    /// The call is repeating; it is allowed this time.
    Warn,
    /// The call is refused: the session is going round in circles.
    Stop,
}

/// Same call this many times in a row: warn.
pub const WARN_AFTER: usize = 3;
/// Same call this many times in a row: stop.
pub const STOP_AFTER: usize = 5;
/// A pattern of 2 or 3 different calls repeated this many times round: stop.
pub const CYCLES: usize = 3;
const WINDOW: usize = 16;
/// Sessions remembered at once; beyond this the oldest memory is dropped wholesale.
const SESSIONS: usize = 4096;

fn fingerprint(call: &str) -> u64 {
    let d = Sha256::digest(call.trim().as_bytes());
    u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])
}

/// The recent calls of one session.
#[derive(Default)]
pub struct LoopGuard {
    recent: VecDeque<u64>,
}

impl LoopGuard {
    /// Notes a call and says what to do with it.
    pub fn observe(&mut self, call: &str) -> Verdict {
        self.recent.push_back(fingerprint(call));
        if self.recent.len() > WINDOW {
            self.recent.pop_front();
        }
        let v: Vec<u64> = self.recent.iter().copied().collect();
        let last = v[v.len() - 1];
        let run = v.iter().rev().take_while(|h| **h == last).count();
        if run >= STOP_AFTER {
            return Verdict::Stop;
        }
        for period in 2..=3 {
            let need = period * CYCLES;
            if v.len() >= need {
                let tail = &v[v.len() - need..];
                let distinct = tail[..period]
                    .iter()
                    .collect::<std::collections::HashSet<_>>()
                    .len();
                if distinct > 1 && tail.iter().enumerate().all(|(i, h)| *h == tail[i % period]) {
                    return Verdict::Stop;
                }
            }
        }
        if run >= WARN_AFTER {
            Verdict::Warn
        } else {
            Verdict::Fine
        }
    }
}

/// A [`LoopGuard`] for each session.
#[derive(Default)]
pub struct Guards {
    by_session: Mutex<HashMap<String, LoopGuard>>,
}

impl Guards {
    /// Notes `call` in `session` and says what to do with it. A capability call is a message that
    /// starts with `/`; anything else is chat and always passes.
    pub fn observe(&self, session: &str, call: &str) -> Verdict {
        if !call.trim_start().starts_with('/') {
            return Verdict::Fine;
        }
        let Ok(mut m) = self.by_session.lock() else {
            return Verdict::Fine;
        };
        if m.len() >= SESSIONS && !m.contains_key(session) {
            m.clear();
        }
        m.entry(session.to_string()).or_default().observe(call)
    }

    /// Forgets a session's calls (when it is closed).
    pub fn forget(&self, session: &str) {
        if let Ok(mut m) = self.by_session.lock() {
            m.remove(session);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(calls: &[&str]) -> Vec<Verdict> {
        let mut g = LoopGuard::default();
        calls.iter().map(|c| g.observe(c)).collect()
    }

    #[test]
    fn the_same_call_warns_then_stops() {
        let v = run(&["/files.read a"; 6]);
        assert_eq!(
            v,
            [
                Verdict::Fine,
                Verdict::Fine,
                Verdict::Warn,
                Verdict::Warn,
                Verdict::Stop,
                Verdict::Stop
            ]
        );
    }

    #[test]
    fn varied_calls_never_trip_it_and_one_different_call_breaks_a_run() {
        let v = run(&["/a", "/b", "/c", "/a", "/b", "/c", "/d", "/a"]);
        assert!(v.iter().all(|x| *x == Verdict::Fine), "{v:?}");
        let v = run(&["/x", "/x", "/x", "/x", "/y", "/x"]);
        assert_eq!(v[3], Verdict::Warn);
        assert_eq!(v[4], Verdict::Fine, "a different call resets the run");
        assert_eq!(v[5], Verdict::Fine);
    }

    #[test]
    fn going_back_and_forth_is_caught_for_two_and_three_calls() {
        let v = run(&["/a", "/b", "/a", "/b", "/a", "/b"]);
        assert_eq!(v[4], Verdict::Fine);
        assert_eq!(v[5], Verdict::Stop);
        let v = run(&["/a", "/b", "/c", "/a", "/b", "/c", "/a", "/b", "/c"]);
        assert_eq!(v[7], Verdict::Fine);
        assert_eq!(v[8], Verdict::Stop);
    }

    #[test]
    fn chat_is_never_counted_and_sessions_are_separate() {
        let g = Guards::default();
        for _ in 0..20 {
            assert_eq!(g.observe("s1", "hello"), Verdict::Fine);
        }
        for _ in 0..4 {
            g.observe("s1", "/files.list");
        }
        assert_eq!(g.observe("s1", "/files.list"), Verdict::Stop);
        assert_eq!(g.observe("s2", "/files.list"), Verdict::Fine);
        g.forget("s1");
        assert_eq!(g.observe("s1", "/files.list"), Verdict::Fine);
    }
}
