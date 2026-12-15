//! Several conversations decoded at once.
//!
//! Decoding one token reads every weight of the model from memory, and that read is what takes
//! the time, so two conversations decoded together cost little more than one. Each conversation
//! runs on its own thread (it samples, cuts text, sends pieces); when it needs its next token it
//! hands its session to a [`Batcher`]. Whoever arrives first becomes the leader, waits a moment
//! for the others that are about to arrive, runs all the waiting sessions through the network in
//! one pass (`Session::forward_batch`) and wakes them. Everything that uses the CPU for long
//! (a prompt, an embedding) goes through [`Batcher::exclusive`] in small pieces, so only one
//! thing computes at a time and the others wait their turn instead of fighting for the cores.

use mouli_llm::{LlmError, Session};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// How long the leader waits for conversations that are about to ask for their next token.
const GATHER: Duration = Duration::from_millis(4);

/// A session shared between its conversation's thread and the leader.
pub type Shared<'m> = Arc<Mutex<Session<'m>>>;

#[derive(Default)]
struct Done(Mutex<Option<Result<(), String>>>);

struct Req<'m> {
    session: Shared<'m>,
    token: u32,
    done: Arc<Done>,
}

struct State<'m> {
    queue: Vec<Req<'m>>,
    /// Someone is computing (a batch or an exclusive piece of work).
    leading: bool,
}

/// Collects the next-token requests of several conversations and runs them together.
pub struct Batcher<'m> {
    state: Mutex<State<'m>>,
    changed: Condvar,
    /// Conversations that are generating now (each will ask for a token soon).
    decoding: AtomicUsize,
}

/// Counts a conversation as decoding while it lives.
pub struct Decoding<'a, 'm>(&'a Batcher<'m>);

impl Drop for Decoding<'_, '_> {
    fn drop(&mut self) {
        self.0.decoding.fetch_sub(1, Ordering::SeqCst);
        self.0.changed.notify_all();
    }
}

/// Holds the right to compute; gives it back when dropped, also on a panic.
struct Lead<'a, 'm>(&'a Batcher<'m>);

impl Drop for Lead<'_, '_> {
    fn drop(&mut self) {
        lock(&self.0.state).leading = false;
        self.0.changed.notify_all();
    }
}

impl<'m> Default for Batcher<'m> {
    fn default() -> Self {
        Batcher::new()
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl<'m> Batcher<'m> {
    /// An idle batcher.
    #[must_use]
    pub fn new() -> Self {
        Batcher {
            state: Mutex::new(State {
                queue: Vec::new(),
                leading: false,
            }),
            changed: Condvar::new(),
            decoding: AtomicUsize::new(0),
        }
    }

    /// Marks one more conversation as generating until the returned guard is dropped.
    pub fn decoding(&self) -> Decoding<'_, 'm> {
        self.decoding.fetch_add(1, Ordering::SeqCst);
        Decoding(self)
    }

    /// Runs `f` while nothing else computes. Do long work in short pieces so decoding
    /// conversations are not kept waiting.
    pub fn exclusive<R>(&self, f: impl FnOnce() -> R) -> R {
        let mut st = lock(&self.state);
        while st.leading {
            st = self
                .changed
                .wait(st)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        st.leading = true;
        drop(st);
        let _lead = Lead(self);
        f()
    }

    /// Feeds `token` to the session and returns when its logits are ready
    /// ([`Session::logits`]); other conversations' tokens may ride in the same pass.
    ///
    /// # Errors
    /// A description of what failed.
    pub fn step(&self, session: &Shared<'m>, token: u32) -> Result<(), String> {
        let done = Arc::new(Done::default());
        let mut st = lock(&self.state);
        st.queue.push(Req {
            session: Arc::clone(session),
            token,
            done: Arc::clone(&done),
        });
        self.changed.notify_all();
        loop {
            if let Some(r) = lock(&done.0).take() {
                return r;
            }
            if st.leading {
                st = self
                    .changed
                    .wait(st)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                continue;
            }
            // Lead: wait a moment for the conversations that are about to ask, then run them all.
            st.leading = true;
            let until = Instant::now() + GATHER;
            while st.queue.len() < self.decoding.load(Ordering::SeqCst) {
                let left = until.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                st = self
                    .changed
                    .wait_timeout(st, left)
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .0;
            }
            let batch = std::mem::take(&mut st.queue);
            drop(st);
            run(&batch);
            st = lock(&self.state);
            st.leading = false;
            self.changed.notify_all();
        }
    }
}

/// Runs the requests through the network together and tells each its result.
fn run(batch: &[Req<'_>]) {
    // A panic must not leave the others waiting for ever.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_inner(batch)))
        .unwrap_or_else(|_| Err("the model thread panicked".into()));
    for r in batch {
        *lock(&r.done.0) = Some(result.clone());
    }
}

fn run_inner(batch: &[Req<'_>]) -> Result<(), String> {
    let mut guards: Vec<MutexGuard<'_, Session<'_>>> =
        batch.iter().map(|r| lock(&r.session)).collect();
    let tokens: Vec<u32> = batch.iter().map(|r| r.token).collect();
    if let [only] = guards.as_mut_slice() {
        // One conversation: the ordinary one-token path (it reads the weights just as fast).
        return only
            .forward(tokens[0])
            .map(|_| ())
            .map_err(|e| format!("{e:?}"));
    }
    let mut refs: Vec<&mut Session<'_>> = guards.iter_mut().map(|g| &mut **g).collect();
    match Session::forward_batch(&mut refs, &tokens) {
        Ok(()) => Ok(()),
        // A model that cannot be batched (Gemma 4): one after the other.
        Err(LlmError::BadConfig(_)) => {
            for (g, t) in guards.iter_mut().zip(&tokens) {
                g.forward(*t).map_err(|e| format!("{e:?}"))?;
            }
            Ok(())
        }
        Err(e) => Err(format!("{e:?}")),
    }
}
