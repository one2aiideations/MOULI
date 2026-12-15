//! A fair turn at the model.
//!
//! A model runs one generation at a time (or a few, when it has several slots). Instead of letting waiting requests race for a
//! lock (the busiest client wins), they queue here: each key has its own line, and the model
//! goes to the keys in turn, so a key that sends fifty requests cannot starve a key that sends
//! one. A waiter gives up after a time limit, and a key (and the server as a whole) can have
//! only so many waiting, so a flood is refused at once instead of piling up.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// Why a turn was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    /// This key (or the whole server) already has as many waiting as allowed.
    Full,
    /// The wait ran out.
    Timeout,
}

/// Limits on waiting.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Longest a request waits for its turn.
    pub wait: Duration,
    /// Most requests one key may have waiting.
    pub per_key: usize,
    /// Most requests waiting in all.
    pub total: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            wait: Duration::from_secs(60),
            per_key: 8,
            total: 64,
        }
    }
}

#[derive(Default)]
struct State {
    /// Turns being held right now.
    running: usize,
    /// How many may be held at once.
    slots: usize,
    next_ticket: u64,
    /// Waiting tickets of each key, oldest first.
    lines: BTreeMap<String, VecDeque<u64>>,
    /// The key served last; the next turn goes to the first key after it that is waiting.
    last: Option<String>,
    /// The ticket whose turn it is, once chosen.
    chosen: Option<u64>,
    waiting: usize,
}

impl State {
    /// Picks who goes next: the first waiting key after `last` (wrapping), oldest ticket first.
    fn choose(&mut self) {
        if self.running >= self.slots || self.chosen.is_some() {
            return;
        }
        let after = self.last.clone();
        let next = self
            .lines
            .iter()
            .filter(|(_, q)| !q.is_empty())
            .map(|(k, _)| k)
            .find(|k| after.as_ref().is_none_or(|l| *k > l))
            .or_else(|| {
                self.lines
                    .iter()
                    .find(|(_, q)| !q.is_empty())
                    .map(|(k, _)| k)
            })
            .cloned();
        if let Some(k) = next {
            self.chosen = self.lines.get(&k).and_then(|q| q.front().copied());
            self.last = Some(k);
        }
    }
}

/// The queue for one model.
pub struct Gate {
    limits: Limits,
    state: Mutex<State>,
    changed: Condvar,
}

/// A turn at the model; the next waiter is let in when this is dropped.
pub struct Turn<'a> {
    gate: &'a Gate,
    /// How long this request waited.
    pub waited: Duration,
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        if let Ok(mut s) = self.gate.state.lock() {
            s.running = s.running.saturating_sub(1);
            s.choose();
        }
        self.gate.changed.notify_all();
    }
}

impl Gate {
    /// A gate with these limits.
    pub fn new(limits: Limits) -> Gate {
        Gate::with_slots(limits, 1)
    }

    /// A gate that lets `slots` requests (at least one) hold a turn at once.
    pub fn with_slots(limits: Limits, slots: usize) -> Gate {
        Gate {
            limits,
            state: Mutex::new(State {
                slots: slots.max(1),
                ..State::default()
            }),
            changed: Condvar::new(),
        }
    }

    /// How many requests are waiting right now.
    pub fn waiting(&self) -> usize {
        self.state.lock().map_or(0, |s| s.waiting)
    }

    /// Waits for `key`'s turn.
    ///
    /// # Errors
    /// [`Refused::Full`] at once when too many are waiting, [`Refused::Timeout`] when the wait
    /// runs out (the request is then no longer in the line).
    pub fn enter(&self, key: &str) -> Result<Turn<'_>, Refused> {
        let start = Instant::now();
        let mut s = self.state.lock().map_err(|_| Refused::Full)?;
        let mine_waiting = s.lines.get(key).map_or(0, VecDeque::len);
        if mine_waiting >= self.limits.per_key || s.waiting >= self.limits.total {
            return Err(Refused::Full);
        }
        let ticket = s.next_ticket;
        s.next_ticket += 1;
        s.lines
            .entry(key.to_string())
            .or_default()
            .push_back(ticket);
        s.waiting += 1;
        s.choose();
        loop {
            if s.chosen == Some(ticket) {
                s.chosen = None;
                s.running += 1;
                s.waiting -= 1;
                if let Some(q) = s.lines.get_mut(key) {
                    q.retain(|t| *t != ticket);
                    if q.is_empty() {
                        s.lines.remove(key);
                    }
                }
                // Another slot may be free for the next in line.
                s.choose();
                drop(s);
                self.changed.notify_all();
                return Ok(Turn {
                    gate: self,
                    waited: start.elapsed(),
                });
            }
            let left = self.limits.wait.saturating_sub(start.elapsed());
            if left.is_zero() {
                s.waiting -= 1;
                if let Some(q) = s.lines.get_mut(key) {
                    q.retain(|t| *t != ticket);
                    if q.is_empty() {
                        s.lines.remove(key);
                    }
                }
                if s.chosen == Some(ticket) {
                    s.chosen = None;
                }
                s.choose();
                drop(s);
                self.changed.notify_all();
                return Err(Refused::Timeout);
            }
            s = self
                .changed
                .wait_timeout(s, left)
                .map_err(|_| Refused::Full)?
                .0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    fn gate(wait_ms: u64, per_key: usize, total: usize) -> Arc<Gate> {
        Arc::new(Gate::new(Limits {
            wait: Duration::from_millis(wait_ms),
            per_key,
            total,
        }))
    }

    #[test]
    fn a_free_gate_lets_one_in_at_once() {
        let g = gate(100, 2, 4);
        let t = g.enter("a").unwrap();
        assert!(t.waited < Duration::from_millis(50));
        drop(t);
        assert!(g.enter("a").is_ok());
    }

    #[test]
    fn two_slots_let_two_in_and_the_third_waits() {
        let g = Arc::new(Gate::with_slots(
            Limits {
                wait: Duration::from_millis(150),
                per_key: 4,
                total: 8,
            },
            2,
        ));
        let a = g.enter("a").unwrap();
        let b = g.enter("b").unwrap();
        assert_eq!(g.enter("c").err(), Some(Refused::Timeout));
        drop(a);
        let c = g.enter("c").unwrap();
        drop((b, c));
    }

    #[test]
    fn a_busy_gate_times_out_and_leaves_the_line() {
        let g = gate(60, 2, 4);
        let _held = g.enter("a").unwrap();
        assert_eq!(g.enter("b").err(), Some(Refused::Timeout));
        assert_eq!(g.waiting(), 0);
    }

    #[test]
    fn too_many_waiting_is_refused_at_once() {
        let g = gate(2_000, 1, 2);
        let _held = g.enter("a").unwrap();
        let g2 = Arc::clone(&g);
        let w = std::thread::spawn(move || g2.enter("b").map(|_| ()).is_ok());
        while g.waiting() < 1 {
            std::thread::yield_now();
        }
        // "b" already has one waiting: a second is refused without waiting.
        let t = Instant::now();
        assert_eq!(g.enter("b").err(), Some(Refused::Full));
        assert!(t.elapsed() < Duration::from_millis(500));
        drop(_held);
        assert!(w.join().unwrap());
    }

    #[test]
    fn keys_take_turns_instead_of_the_busiest_winning() {
        let g = gate(5_000, 8, 32);
        let held = g.enter("a").unwrap();
        let order = Arc::new(Mutex::new(Vec::<String>::new()));
        let mut handles = Vec::new();
        // Key "a" queues three more, then "b" queues one: "b" must not wait behind all of "a".
        for (i, key) in ["a", "a", "a", "b"].into_iter().enumerate() {
            let (gate, log) = (Arc::clone(&g), Arc::clone(&order));
            handles.push(std::thread::spawn(move || {
                let turn = gate.enter(key).unwrap();
                log.lock().unwrap().push(key.to_string());
                std::thread::sleep(Duration::from_millis(20));
                drop(turn);
            }));
            // Let each one join the line before the next.
            while g.waiting() < i + 1 {
                std::thread::yield_now();
            }
        }
        drop(held);
        for h in handles {
            h.join().unwrap();
        }
        let order = order.lock().unwrap().clone();
        let b_at = order.iter().position(|k| k == "b").unwrap();
        assert!(b_at <= 1, "b went at {b_at} in {order:?}");
    }

    #[test]
    fn a_dropped_turn_wakes_the_next_waiter() {
        let g = gate(5_000, 8, 8);
        let held = g.enter("a").unwrap();
        let got = Arc::new(AtomicBool::new(false));
        let (g2, got2) = (Arc::clone(&g), Arc::clone(&got));
        let h = std::thread::spawn(move || {
            let _t = g2.enter("b").unwrap();
            got2.store(true, Ordering::SeqCst);
        });
        while g.waiting() < 1 {
            std::thread::yield_now();
        }
        assert!(!got.load(Ordering::SeqCst));
        drop(held);
        h.join().unwrap();
        assert!(got.load(Ordering::SeqCst));
    }
}
