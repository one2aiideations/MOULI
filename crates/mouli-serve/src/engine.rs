//! The real backend: `mouli-llm` loading GGUF models from a folder.
//!
//! Every `*.gguf` file in the folder is a model, named by its file name without the extension.
//! The first name in sorted order is the default. One model is held in memory at a time; asking
//! for another loads it (and drops the first). A request can only name a model from that list,
//! never a path.
//!
//! The text pieces are cut at UTF-8 boundaries, so a character the model writes in several tokens
//! (Indic scripts, emoji) is sent whole.
//!
//! The loaded model lives on its own thread together with one session, which is kept between
//! requests: a prompt that starts like the last one (a chat that grew by a turn) only processes
//! its new tokens.
//!
//! The pure parts (model listing, UTF-8 cutting) are tested in CI; load, prefill and generation
//! are tested against a real GGUF by `tests/real_model.rs` when `MOULI_TEST_MODEL` is set.

use crate::api::{Backend, ChatRequest, Finish, Lane, Role};
use crate::batch::{Batcher, Shared};
use crate::jsonmode::Json;
use mouli_llm::chat::{Message, Role as ChatRole, Template};
use mouli_llm::gguf::parse_header_only;
use mouli_llm::plan::{plan, Budget, Request, Verdict};
use mouli_llm::tokenizer::Tokenizer;
use mouli_llm::{Model, Sampler, Session};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// How much of a model file is read to find its tokenizer and chat template.
const HEADER_BYTES: u64 = 48 << 20;

/// The models in `dir`, sorted. A file counts only if its name is plain (letters, digits, `_`,
/// `.`, `-`) so it can be listed and asked for safely.
///
/// # Errors
/// The I/O error from reading the folder.
pub fn list_models(dir: &Path) -> std::io::Result<Vec<String>> {
    let mut names = Vec::new();
    for e in std::fs::read_dir(dir)? {
        let p = e?.path();
        if p.extension().and_then(|x| x.to_str()) != Some("gguf") || !p.is_file() {
            continue;
        }
        if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
            if !stem.is_empty()
                && stem
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
            {
                names.push(stem.to_string());
            }
        }
    }
    names.sort();
    Ok(names)
}

/// Removes and returns the text in `pending` that is complete UTF-8, keeping an unfinished
/// character at the end for the next call. Bytes that can never be valid become U+FFFD.
pub fn drain_utf8(pending: &mut Vec<u8>) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                out.push_str(s);
                pending.clear();
                return out;
            }
            Err(e) => {
                let ok = e.valid_up_to();
                out.push_str(&String::from_utf8_lossy(&pending[..ok]));
                match e.error_len() {
                    None => {
                        pending.drain(..ok);
                        return out;
                    }
                    Some(n) => {
                        out.push('\u{FFFD}');
                        pending.drain(..ok + n);
                    }
                }
            }
        }
    }
}

/// Tokens of context a model's cached session holds by default. A session's key/value cache is
/// sized up front, so this is a memory bound, not the model's trained context.
pub const DEFAULT_CACHE_TOKENS: usize = 4096;

/// One generation, handed to the worker that owns the model.
struct Job {
    messages: Vec<(Role, String)>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    /// Constrain the answer to one valid JSON object.
    json: bool,
    /// Texts to turn into vectors instead of generating (empty for a chat).
    embed: Vec<String>,
    /// Set by the caller when the client has gone.
    cancel: Arc<AtomicBool>,
    reply: Sender<Event>,
}

/// What a worker sends back while it generates.
enum Event {
    Piece(String),
    Done(Result<Finish, String>),
    /// The vectors for an embedding job, and how many tokens were read.
    Vectors(Result<(Vec<Vec<f32>>, usize), String>),
}

/// A model loaded on its own thread. The thread owns the model and its one cached session (a
/// session borrows its model, so the two must live together); dropping this frees both.
struct Worker {
    name: String,
    /// Size and modified time of the file when it was loaded; a change means a new file.
    stamp: Option<(u64, std::time::SystemTime)>,
    jobs: Option<Sender<Job>>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.jobs = None; // the thread sees the channel close and returns
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// What the worker keeps between requests: the session and the tokens whose cache it holds.
struct Cache<'m> {
    session: Shared<'m>,
    /// Exactly the tokens in the session's cache (`history.len() == session.position()`).
    history: Vec<u32>,
}

/// The sessions a model keeps between requests, one per slot. A request takes the one whose
/// cache shares the longest start with its prompt (so a conversation finds its own again) and
/// gives it back when done; when every slot is busy it waits.
struct Pool<'m> {
    free: Mutex<PoolState<'m>>,
    freed: Condvar,
    slots: usize,
}

struct PoolState<'m> {
    idle: Vec<Cache<'m>>,
    /// Sessions that exist, idle or in use.
    made: usize,
}

impl<'m> Pool<'m> {
    fn new(slots: usize) -> Self {
        Pool {
            free: Mutex::new(PoolState {
                idle: Vec::new(),
                made: 0,
            }),
            freed: Condvar::new(),
            slots: slots.max(1),
        }
    }

    fn acquire(&self, ids: &[u32], model: &'m Model, cap: usize) -> Result<Cache<'m>, String> {
        let mut st = self
            .free
            .lock()
            .map_err(|_| "the slots are broken".to_string())?;
        loop {
            let best = st
                .idle
                .iter()
                .enumerate()
                .max_by_key(|(_, c)| {
                    c.history
                        .iter()
                        .zip(ids)
                        .take_while(|(a, b)| a == b)
                        .count()
                })
                .map(|(i, _)| i);
            if let Some(i) = best {
                return Ok(st.idle.swap_remove(i));
            }
            if st.made < self.slots {
                st.made += 1;
                drop(st);
                return Session::new(model, cap)
                    .map(|s| Cache {
                        session: Arc::new(Mutex::new(s)),
                        history: Vec::new(),
                    })
                    .map_err(|e| {
                        self.release(None);
                        format!("{e:?}")
                    });
            }
            st = self
                .freed
                .wait(st)
                .map_err(|_| "the slots are broken".to_string())?;
        }
    }

    /// Gives a session back; `None` when it is not to be trusted any more (its slot is freed).
    fn release(&self, cache: Option<Cache<'m>>) {
        if let Ok(mut st) = self.free.lock() {
            match cache {
                Some(c) => st.idle.push(c),
                None => st.made = st.made.saturating_sub(1),
            }
        }
        self.freed.notify_one();
    }
}

/// A session as one conversation uses it. With a batcher (several slots) every use of the CPU
/// goes through it, so conversations take turns in small pieces and decode together.
struct Run<'a, 'm> {
    session: &'a Shared<'m>,
    batch: Option<&'a Batcher<'m>>,
}

impl<'m> Run<'_, 'm> {
    fn with<R>(&self, f: impl FnOnce(&mut Session<'m>) -> R) -> Result<R, String> {
        let go = || {
            let mut g = self
                .session
                .lock()
                .map_err(|_| "the session is broken".to_string())?;
            Ok(f(&mut g))
        };
        match self.batch {
            Some(b) => b.exclusive(go),
            None => go(),
        }
    }

    /// Reads the prompt and returns the logits after its last token. With a batcher it goes in
    /// chunks, so decoding conversations are not kept waiting for a whole long prompt.
    fn prefill(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let step = if self.batch.is_some() {
            64
        } else {
            tokens.len().max(1)
        };
        let mut logits = Vec::new();
        for part in tokens.chunks(step) {
            logits = self
                .with(|s| s.prefill(part).map(<[f32]>::to_vec))?
                .map_err(|e| format!("{e:?}"))?;
        }
        Ok(logits)
    }

    /// Feeds one token and returns the logits after it.
    fn step(&self, token: u32) -> Result<Vec<f32>, String> {
        match self.batch {
            Some(b) => {
                b.step(self.session, token)?;
                let g = self
                    .session
                    .lock()
                    .map_err(|_| "the session is broken".to_string())?;
                Ok(g.logits().to_vec())
            }
            None => self
                .with(|s| s.forward(token).map(<[f32]>::to_vec))?
                .map_err(|e| format!("{e:?}")),
        }
    }

    /// Reads something cheap from the session without taking a turn at the CPU.
    fn peek<R>(&self, f: impl FnOnce(&Session<'m>) -> R) -> Result<R, String> {
        let g = self
            .session
            .lock()
            .map_err(|_| "the session is broken".to_string())?;
        Ok(f(&g))
    }

    fn remaining(&self) -> Result<usize, String> {
        self.peek(Session::remaining)
    }
}

/// Serves the models in a folder with `mouli-llm`.
///
/// The loaded model keeps one session between requests, so a chat that grows by a turn only
/// processes the new tokens. Output is identical to a fresh session: the cache is only the
/// longest token prefix the two prompts share.
pub struct Engine {
    dir: PathBuf,
    names: Vec<String>,
    cache_tokens: usize,
    memory: Option<Budget>,
    stream: bool,
    slots: usize,
    /// Where the matrix work goes instead of the CPU, when asked for (`--gpu`).
    device: Option<Arc<dyn mouli_llm::backend::Backend>>,
    worker: Option<Worker>,
}

impl Engine {
    /// Looks in `dir` for models.
    ///
    /// # Errors
    /// A message when the folder cannot be read or holds no model.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let names = list_models(dir).map_err(|e| format!("reading {}: {e}", dir.display()))?;
        if names.is_empty() {
            return Err(format!("no .gguf model in {}", dir.display()));
        }
        Ok(Engine {
            dir: dir.to_path_buf(),
            names,
            cache_tokens: DEFAULT_CACHE_TOKENS,
            memory: None,
            stream: false,
            slots: 1,
            device: None,
            worker: None,
        })
    }

    /// Sets how many tokens the cached session holds (the default is
    /// [`DEFAULT_CACHE_TOKENS`]); `0` turns prompt reuse off. A request whose prompt plus answer
    /// does not fit is served by a one-off session. The loaded model is reloaded on the next
    /// request.
    pub fn set_cache_tokens(&mut self, n: usize) {
        self.cache_tokens = n;
        self.worker = None;
    }

    /// Sets the memory the models may use. Without this the RAM the machine reports as
    /// available is used. A model that does not fit is refused, and a cache that would not fit
    /// is made shorter. The loaded model is reloaded on the next request.
    pub fn set_memory(&mut self, budget: Budget) {
        self.memory = Some(budget);
        self.worker = None;
    }

    /// Sets how many requests are answered at once (default 1). Each slot has its own cached
    /// session, so the memory for the cache grows with it; the answers are decoded together,
    /// which costs little more than one. The loaded model is reloaded on the next request.
    pub fn set_slots(&mut self, n: usize) {
        self.slots = n.max(1);
        self.worker = None;
    }

    /// Runs models on `device` (a GPU) when it can run them whole; one it cannot run whole stays
    /// on the CPU. The loaded model is reloaded on the next request.
    pub fn set_device(&mut self, device: Arc<dyn mouli_llm::backend::Backend>) {
        self.device = Some(device);
        self.worker = None;
    }

    /// Lets a model that does not fit in RAM run by reading layers from its file as needed
    /// (slow, but it runs). Off by default. The loaded model is reloaded on the next request.
    pub fn allow_streaming(&mut self, on: bool) {
        self.stream = on;
        self.worker = None;
    }

    /// The models in the folder now, so a file added or removed while the server runs shows up
    /// without a restart. If the folder cannot be read, the list from the start is used.
    fn current_names(&self) -> Vec<String> {
        list_models(&self.dir).unwrap_or_else(|_| self.names.clone())
    }

    fn check_known(&self, model: &str) -> Result<(), String> {
        if self.current_names().iter().any(|n| n == model) {
            Ok(())
        } else {
            Err(format!("unknown model {model}"))
        }
    }

    fn stamp_of(&self, name: &str) -> Option<(u64, std::time::SystemTime)> {
        let m = std::fs::metadata(self.dir.join(format!("{name}.gguf"))).ok()?;
        Some((m.len(), m.modified().ok()?))
    }

    fn load(&mut self, name: &str) -> Result<(), String> {
        let stamp = self.stamp_of(name);
        if self
            .worker
            .as_ref()
            .is_some_and(|w| w.name == name && w.stamp == stamp)
        {
            return Ok(());
        }
        self.worker = None; // free the old one first
        let path = self.dir.join(format!("{name}.gguf"));
        let (jobs, rx) = channel::<Job>();
        let (ready_tx, ready_rx) = channel::<Result<(), String>>();
        let (label, cache_tokens, slots) = (name.to_string(), self.cache_tokens, self.slots);
        let device = self.device.clone();
        let memory = self
            .memory
            .clone()
            .or_else(Budget::detect_ram)
            .map(|b| Budget {
                stream_from_disk: self.stream,
                ..b
            });
        let thread = std::thread::Builder::new()
            .name(format!("mouli-model-{name}"))
            .spawn(move || {
                let config = WorkerConfig {
                    cache_tokens,
                    memory,
                    slots,
                    device,
                };
                run_worker(&path, &label, config, &rx, &ready_tx);
            })
            .map_err(|e| format!("starting the model thread: {e}"))?;
        let worker = Worker {
            name: name.to_string(),
            stamp,
            jobs: Some(jobs),
            thread: Some(thread),
        };
        ready_rx
            .recv()
            .map_err(|_| "the model thread stopped while loading".to_string())??;
        self.worker = Some(worker);
        Ok(())
    }
}

/// The worker thread: loads the model, reports whether that worked, then serves jobs until the
/// channel closes.
/// What a model's worker thread is told when it starts.
struct WorkerConfig {
    cache_tokens: usize,
    memory: Option<Budget>,
    slots: usize,
    device: Option<Arc<dyn mouli_llm::backend::Backend>>,
}

fn run_worker(
    path: &Path,
    name: &str,
    config: WorkerConfig,
    jobs: &Receiver<Job>,
    ready: &Sender<Result<(), String>>,
) {
    let WorkerConfig {
        cache_tokens,
        memory,
        slots,
        device,
    } = config;
    let mut cache_tokens = cache_tokens;
    let loaded = (|| {
        let mut stream_budget = None;
        let mut head = Vec::new();
        std::fs::File::open(path)
            .and_then(|f| f.take(HEADER_BYTES).read_to_end(&mut head))
            .map_err(|e| format!("reading {}: {e}", path.display()))?;
        let g = parse_header_only(&head).map_err(|e| format!("{name}: header: {e:?}"))?;
        if let Some(budget) = &memory {
            // The memory is shared by all the slots' caches.
            let fit = fit_memory(name, &g, budget, cache_tokens * slots.max(1))?;
            cache_tokens = fit.cache_tokens / slots.max(1);
            stream_budget = fit.stream_budget;
        }
        let tok = Tokenizer::from_gguf(&g).map_err(|e| format!("{name}: tokenizer: {e:?}"))?;
        let chat_template = g.get_str("tokenizer.chat_template").ok().map(str::to_owned);
        let template = Template::detect(chat_template.as_deref(), g.architecture().unwrap_or(""));
        let mut stops: Vec<u32> = tok.eos().into_iter().collect();
        for s in template.stop_strings() {
            let ids = tok.encode(s, false, true);
            if let [one] = ids[..] {
                stops.push(one);
            }
        }
        let mut model = match stream_budget {
            Some(bytes) => Model::open_streamed(path, bytes),
            None => Model::open(path),
        }
        .map_err(|e| format!("{name}: model: {e:?}"))?;
        if let Some(d) = &device {
            model.set_backend(Arc::clone(d));
            // Upload the weights now rather than on the first request, and say where it runs.
            match model.open_decoder(1) {
                Ok(Some(_)) => eprintln!("mouli-serve: {name} runs on {}", d.name()),
                Ok(None) => eprintln!(
                    "mouli-serve: {name} runs on the CPU (the device cannot run this model whole)"
                ),
                Err(e) => {
                    eprintln!("mouli-serve: {name}: the device failed ({e:?}); using the CPU");
                    model.set_backend(Arc::new(mouli_llm::backend::Cpu));
                }
            }
        }
        Ok::<_, String>((model, tok, template, stops))
    })();
    let (model, tok, template, stops) = match loaded {
        Ok(l) => {
            let _ = ready.send(Ok(()));
            l
        }
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    let cap = cache_cap(cache_tokens, model.config().n_ctx);
    let pool = Pool::new(slots);
    let parts = (&tok, &template, &stops[..]);
    if slots <= 1 {
        while let Ok(job) = jobs.recv() {
            if !job.embed.is_empty() {
                let r = embed_all(&model, &tok, cap, &job.embed);
                let _ = job.reply.send(Event::Vectors(r));
                continue;
            }
            let result = serve(&model, parts, cap, (&pool, None), &job);
            let _ = job.reply.send(Event::Done(result));
        }
        return;
    }
    // Several slots: each request runs on its own thread, and the batcher makes them take turns
    // at the CPU and decode together.
    let batcher = Batcher::new();
    std::thread::scope(|sc| {
        while let Ok(job) = jobs.recv() {
            if !job.embed.is_empty() {
                let r = batcher.exclusive(|| embed_all(&model, &tok, cap, &job.embed));
                let _ = job.reply.send(Event::Vectors(r));
                continue;
            }
            let (model, pool, batcher) = (&model, &pool, &batcher);
            sc.spawn(move || {
                let result = serve(model, parts, cap, (pool, Some(batcher)), &job);
                let _ = job.reply.send(Event::Done(result));
            });
        }
    });
}

/// A vector for each text (each read in a session of its own, so the chat cache stays as it was).
fn embed_all(
    model: &Model,
    tok: &Tokenizer,
    cap: usize,
    texts: &[String],
) -> Result<(Vec<Vec<f32>>, usize), String> {
    let (mut out, mut tokens) = (Vec::new(), 0);
    for t in texts {
        let mut ids = tok.encode(t, true, false);
        ids.truncate(cap);
        if ids.len() < 2 {
            return Err("the text is too short to embed".into());
        }
        tokens += ids.len();
        let mut s = Session::new_cpu(model, ids.len()).map_err(|e| format!("{e:?}"))?;
        out.push(s.embedding(&ids).map_err(|e| format!("{e:?}"))?);
    }
    Ok((out, tokens))
}

/// How to load a model that fits.
#[derive(Debug)]
struct Fit {
    /// Cache length to use: the wanted one, or a shorter one when the whole cache would not fit.
    cache_tokens: usize,
    /// When the weights do not all fit in RAM: the bytes of them to keep resident while the
    /// rest is read from the file as needed.
    stream_budget: Option<usize>,
}

/// Checks that the model fits the memory on offer and says how to load it. A plan that needs
/// layers read from disk is refused unless the budget allows streaming.
fn fit_memory(
    name: &str,
    g: &mouli_llm::gguf::Gguf,
    budget: &Budget,
    wanted: usize,
) -> Result<Fit, String> {
    let request = Request::for_session(g, wanted.max(1));
    let p = plan(g, budget, &request).map_err(|e| format!("{name}: {e}"))?;
    if p.context < wanted {
        eprintln!(
            "mouli-serve: {name}: cache shortened from {wanted} to {} tokens to fit memory",
            p.context
        );
    }
    let stream_budget = (p.verdict == Verdict::Streamed).then(|| {
        let kv: u64 = p.layers.iter().map(|l| l.kv).sum();
        let room = budget
            .ram
            .saturating_sub(budget.ram_reserve)
            .saturating_sub(kv)
            .saturating_sub(p.global_weights);
        usize::try_from(room).unwrap_or(usize::MAX)
    });
    if stream_budget.is_some() {
        eprintln!(
            "mouli-serve: {name}: {} MiB of weights are read from disk as needed",
            p.disk_bytes >> 20
        );
    }
    Ok(Fit {
        cache_tokens: wanted.min(p.context),
        stream_budget,
    })
}

/// How many tokens of conversation may be kept between requests: the wanted number, but no
/// more than the model holds. Prefix reuse was checked byte for byte against fresh sessions on
/// Llama, Qwen and Gemma 4 (`tests/real_model.rs`).
fn cache_cap(requested: usize, n_ctx: usize) -> usize {
    requested.min(n_ctx)
}

/// Runs one job, using and updating the cached session when the request fits it.
fn serve<'m>(
    model: &'m Model,
    (tok, template, stops): (&Tokenizer, &Template, &[u32]),
    cap: usize,
    (pool, batch): (&Pool<'m>, Option<&Batcher<'m>>),
    job: &Job,
) -> Result<Finish, String> {
    let msgs: Vec<Message<'_>> = job
        .messages
        .iter()
        .map(|(r, t)| Message {
            role: match r {
                Role::System => ChatRole::System,
                Role::User => ChatRole::User,
                Role::Assistant | Role::Raw => ChatRole::Assistant,
            },
            content: t,
        })
        .collect();
    let ids = match job.messages.as_slice() {
        // A plain completion: the text as it is, with the start-of-text token the model asks for.
        [(Role::Raw, text)] => tok.encode(text, true, false),
        _ => tok.encode(&template.render(&msgs, true), false, true),
    };
    let n_ctx = model.config().n_ctx;
    if ids.is_empty() || ids.len() >= n_ctx {
        return Err(format!(
            "the prompt is {} tokens; the model holds {n_ctx}",
            ids.len()
        ));
    }
    let max_new = job.max_tokens.min(n_ctx - ids.len());
    if ids.len() + max_new <= cap {
        let mut cache = pool.acquire(&ids, model, cap)?;
        let result = (|| {
            let run = Run {
                session: &cache.session,
                batch,
            };
            // Reuse the shared start, but always leave one token to process so the logits are fresh.
            let position = run.peek(Session::position)?;
            let keep = cache
                .history
                .iter()
                .zip(&ids)
                .take_while(|(a, b)| a == b)
                .count()
                .min(ids.len() - 1)
                .min(position);
            run.with(|s| s.truncate(keep))?
                .map_err(|e| format!("{e:?}"))?;
            cache.history.truncate(keep);
            generate(&run, &mut cache.history, &ids, max_new, stops, tok, job)
        })();
        // Never trust a cache after a failure.
        pool.release(result.is_ok().then_some(cache));
        result
    } else {
        let session: Shared<'m> = Arc::new(Mutex::new(
            Session::new(model, ids.len() + max_new).map_err(|e| format!("{e:?}"))?,
        ));
        let run = Run {
            session: &session,
            batch,
        };
        generate(&run, &mut Vec::new(), &ids, max_new, stops, tok, job)
    }
}

/// How many of the best-scored tokens are looked at when choosing under JSON mode.
const JSON_CANDIDATES: usize = 512;

thread_local! {
    /// The bytes every token stands for, built on first use (each model has its own thread).
    static VOCAB_BYTES: std::cell::RefCell<Vec<Vec<u8>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The next token under JSON mode: the model's choice among the tokens that keep the answer a
/// valid start of a JSON object (and feeds it to `state`). `None` when the object is complete or
/// no token fits.
fn pick_json(
    state: &mut Json,
    logits: &[f32],
    sampler: &mut Sampler,
    stops: &[u32],
    tok: &Tokenizer,
) -> Option<u32> {
    if state.done() {
        return None;
    }
    VOCAB_BYTES.with(|cell| {
        let mut table = cell.borrow_mut();
        if table.len() != logits.len() {
            *table = (0..logits.len() as u32)
                .map(|i| tok.decode_bytes(&[i]))
                .collect();
        }
        let fits = |id: u32| {
            let b = &table[id as usize];
            !b.is_empty() && !stops.contains(&id) && state.allows(b)
        };
        let mut order: Vec<u32> = (0..logits.len() as u32).collect();
        let top = JSON_CANDIDATES.min(order.len());
        let by_score = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);
        if top < order.len() {
            order.select_nth_unstable_by(top - 1, by_score);
            order.truncate(top);
        }
        order.sort_by(by_score);
        let mut allowed: Vec<u32> = order.iter().copied().filter(|&id| fits(id)).collect();
        if allowed.is_empty() {
            // None of the best few fits (rare): take the best one that does, anywhere.
            let best = (0..logits.len() as u32)
                .filter(|&id| logits[id as usize].is_finite() && fits(id))
                .max_by(|a, b| logits[*a as usize].total_cmp(&logits[*b as usize]))?;
            allowed.push(best);
        }
        let mut masked = vec![f32::NEG_INFINITY; logits.len()];
        for &id in &allowed {
            masked[id as usize] = logits[id as usize];
        }
        let id = sampler.sample(&masked);
        let id = if masked[id as usize].is_finite() {
            id
        } else {
            allowed[0]
        };
        for &b in table.get(id as usize).map_or(&[][..], Vec::as_slice) {
            state.push(b);
        }
        Some(id)
    })
}

/// Most tokens guessed ahead and checked together.
const DRAFT_TOKENS: usize = 4;

/// Processes `ids[history.len()..]` and generates, streaming pieces to the caller. `history` is
/// the tokens already in the session's cache; it is kept equal to what the cache holds.
fn generate(
    run: &Run<'_, '_>,
    history: &mut Vec<u32>,
    ids: &[u32],
    max_new: usize,
    stops: &[u32],
    tok: &Tokenizer,
    job: &Job,
) -> Result<Finish, String> {
    let mut sampler = Sampler::new(job.temperature, 0, job.top_p, job.seed);
    let mut logits = run.prefill(&ids[history.len()..])?;
    let _decoding = run.batch.map(Batcher::decoding);
    history.clear();
    history.extend_from_slice(ids);
    let (mut pending, mut produced, mut reason) = (Vec::new(), 0usize, "length");
    let mut cancelled = false;
    let mut json = job.json.then(Json::new);
    // Greedy answers can guess ahead from the text itself (see `mouli_llm::lookup_draft`):
    // a guess of a few tokens is checked in one pass, and the right ones cost no extra pass.
    let speculate = job.temperature <= 0.0
        && json.is_none()
        && std::env::var_os("MOULI_NO_SPECULATE").is_none()
        && !run.peek(Session::on_device)?;
    let mut text: Vec<u32> = if speculate { ids.to_vec() } else { Vec::new() };
    let mut ready: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
    let mut carried: Option<u32> = None;
    while produced < max_new {
        let cached = ready.pop_front();
        let next = match cached.or_else(|| carried.take()) {
            Some(t) => t,
            None => match &mut json {
                None => sampler.sample(&logits),
                Some(j) => match pick_json(j, &logits, &mut sampler, stops, tok) {
                    Some(id) => id,
                    None => {
                        reason = "stop";
                        break;
                    }
                },
            },
        };
        if stops.contains(&next) {
            reason = "stop";
            break;
        }
        produced += 1;
        pending.extend_from_slice(&tok.decode_bytes(&[next]));
        let piece = drain_utf8(&mut pending);
        if !piece.is_empty() {
            let _ = job.reply.send(Event::Piece(piece));
        }
        if job.cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        if produced == max_new || run.remaining()? == 0 {
            break;
        }
        if cached.is_some() {
            // Already in the cache from a checked guess.
            continue;
        }
        if speculate {
            text.push(next);
            let room = (max_new - produced).min(run.remaining()?.saturating_sub(1));
            let draft = mouli_llm::lookup_draft(&text, room.min(DRAFT_TOKENS));
            if !draft.is_empty() {
                let mut chunk = vec![next];
                chunk.extend_from_slice(&draft);
                let picks = run
                    .with(|s| {
                        let picks = s.forward_greedy(&chunk)?;
                        let ok = draft.iter().zip(&picks).take_while(|(d, p)| d == p).count();
                        let keep = s.position() - (draft.len() - ok);
                        s.truncate(keep)?;
                        Ok::<_, mouli_llm::LlmError>(picks)
                    })?
                    .map_err(|e| format!("{e:?}"))?;
                let ok = draft.iter().zip(&picks).take_while(|(d, p)| d == p).count();
                history.push(next);
                history.extend_from_slice(&draft[..ok]);
                text.extend_from_slice(&draft[..ok]);
                ready.extend(draft[..ok].iter().copied());
                carried = Some(picks[ok]);
                continue;
            }
        }
        logits = run.step(next)?;
        history.push(next);
    }
    if !cancelled {
        let rest = String::from_utf8_lossy(&pending).into_owned();
        if !rest.is_empty() {
            let _ = job.reply.send(Event::Piece(rest));
        }
    }
    Ok(Finish {
        reason,
        prompt_tokens: ids.len(),
        completion_tokens: produced,
    })
}

impl Backend for Engine {
    fn models(&self) -> Vec<String> {
        self.current_names()
    }

    fn embed(&mut self, model: &str, inputs: &[String]) -> Result<(Vec<Vec<f32>>, usize), String> {
        self.check_known(model)?;
        self.load(model)?;
        let (reply, events) = channel();
        let job = Job {
            messages: Vec::new(),
            max_tokens: 0,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            json: false,
            embed: inputs.to_vec(),
            cancel: Arc::new(AtomicBool::new(false)),
            reply,
        };
        let sent = self
            .worker
            .as_ref()
            .and_then(|w| w.jobs.as_ref())
            .is_some_and(|j| j.send(job).is_ok());
        if !sent {
            self.worker = None;
            return Err("the model thread is gone".into());
        }
        loop {
            match events.recv() {
                Ok(Event::Vectors(r)) => return r,
                Ok(_) => {}
                Err(_) => {
                    self.worker = None;
                    return Err("the model thread stopped".into());
                }
            }
        }
    }

    fn chat(
        &mut self,
        req: &ChatRequest,
        model: &str,
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Finish, String> {
        self.check_known(model)?;
        self.load(model)?;
        let jobs = self
            .worker
            .as_ref()
            .and_then(|w| w.jobs.clone())
            .ok_or("the model thread is gone")?;
        let result = run_job(&jobs, req, emit);
        if matches!(result, Err(JobError::Gone(_))) {
            self.worker = None;
        }
        result.map_err(|e| match e {
            JobError::Gone(m) | JobError::Failed(m) => m,
        })
    }

    fn slots(&self) -> usize {
        self.slots
    }

    fn lane(&mut self, model: &str) -> Result<Option<Lane>, String> {
        if self.slots <= 1 {
            return Ok(None);
        }
        self.check_known(model)?;
        self.load(model)?;
        let jobs = self
            .worker
            .as_ref()
            .and_then(|w| w.jobs.clone())
            .ok_or("the model thread is gone")?;
        Ok(Some(Arc::new(move |req, emit| {
            run_job(&jobs, req, emit).map_err(|e| match e {
                JobError::Gone(m) | JobError::Failed(m) => m,
            })
        })))
    }
}

/// Why a job did not finish.
enum JobError {
    /// The model thread is no longer there (the engine should load it again).
    Gone(String),
    /// The generation itself failed.
    Failed(String),
}

/// Sends one chat to the model thread and passes its text on to `emit` as it comes.
fn run_job(
    jobs: &Sender<Job>,
    req: &ChatRequest,
    emit: &mut dyn FnMut(&str) -> bool,
) -> Result<Finish, JobError> {
    let (reply, events) = channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let job = Job {
        messages: req.messages.clone(),
        max_tokens: req.max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        seed: req.seed,
        json: req.json,
        embed: Vec::new(),
        cancel: Arc::clone(&cancel),
        reply,
    };
    if jobs.send(job).is_err() {
        return Err(JobError::Gone("the model thread is gone".into()));
    }
    loop {
        match events.recv() {
            Ok(Event::Piece(p)) => {
                if !cancel.load(Ordering::Relaxed) && !emit(&p) {
                    cancel.store(true, Ordering::Relaxed);
                }
            }
            Ok(Event::Done(r)) => return r.map_err(JobError::Failed),
            Ok(Event::Vectors(_)) => {}
            Err(_) => return Err(JobError::Gone("the model thread stopped".into())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> mouli_llm::gguf::Gguf {
        use mouli_llm::gguf::{GgmlType, GgufWriter, Value};
        let mut w = GgufWriter::new();
        w.add_metadata("general.architecture", Value::String("llama".into()));
        for (k, v) in [
            ("block_count", 4),
            ("embedding_length", 64),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
            ("context_length", 1024),
        ] {
            w.add_metadata(&format!("llama.{k}"), Value::U32(v));
        }
        w.add_tensor("token_embd.weight", &[64], GgmlType::F32, vec![0; 256])
            .unwrap();
        for l in 0..4 {
            w.add_tensor(
                &format!("blk.{l}.ffn_up.weight"),
                &[1000],
                GgmlType::F32,
                vec![0; 4000],
            )
            .unwrap();
        }
        parse_header_only(&w.finish().unwrap()).unwrap()
    }

    fn ram(bytes: u64) -> Budget {
        Budget {
            ram_reserve: 0,
            gpu_reserve: 0,
            ..Budget::ram_only(bytes)
        }
    }

    #[test]
    fn a_model_that_does_not_fit_is_refused() {
        let e = fit_memory("t", &tiny(), &ram(5_000), 1024).unwrap_err();
        assert!(e.contains("more memory"), "{e}");
    }

    #[test]
    fn streaming_is_used_only_when_allowed_and_needed() {
        // Cache for 512 tokens costs 262144 (512 bytes a token, 16-bit numbers); the head 256;
        // each layer's weights 4000. Room for the caches, the head, the two-layer buffer (8000)
        // and one layer: not all four.
        let tight = Budget {
            stream_from_disk: true,
            ..ram(262_144 + 256 + 8000 + 4000)
        };
        let f = fit_memory("t", &tiny(), &tight, 512).unwrap();
        assert!(f.stream_budget.is_some());
        assert_eq!(f.cache_tokens, 512);
        let no = Budget {
            stream_from_disk: false,
            ..tight
        };
        assert!(fit_memory("t", &tiny(), &no, 512).is_err());
    }

    #[test]
    fn a_cache_that_does_not_fit_is_shortened() {
        // Weights 16256 bytes (embedding 256 is also the tied head); cache 512 bytes per token.
        let n = fit_memory("t", &tiny(), &ram(16_256 + 512 * 600), 1024).unwrap();
        assert_eq!(n.cache_tokens, 512);
        let n = fit_memory("t", &tiny(), &ram(1 << 30), 1024).unwrap();
        assert_eq!(n.cache_tokens, 1024);
        assert!(n.stream_budget.is_none());
    }

    #[test]
    fn prefix_reuse_is_bounded_by_the_context() {
        assert_eq!(cache_cap(4096, 8192), 4096);
        assert_eq!(cache_cap(4096, 2048), 2048);
        assert_eq!(cache_cap(0, 2048), 0, "reuse can still be turned off");
    }

    #[test]
    fn utf8_split_across_tokens_is_sent_whole() {
        // "नमस्ते" is 18 bytes; feed it three bytes shy of each boundary.
        let bytes = "नमस्ते 🙂".as_bytes();
        let mut pending = Vec::new();
        let mut out = String::new();
        for chunk in bytes.chunks(2) {
            pending.extend_from_slice(chunk);
            let piece = drain_utf8(&mut pending);
            assert!(std::str::from_utf8(piece.as_bytes()).is_ok());
            out.push_str(&piece);
        }
        assert!(pending.is_empty());
        assert_eq!(out, "नमस्ते 🙂");
    }

    #[test]
    fn invalid_bytes_become_a_replacement_character_and_do_not_stall() {
        let mut p = vec![b'a', 0xFF, b'b'];
        assert_eq!(drain_utf8(&mut p), "a\u{FFFD}b");
        assert!(p.is_empty());
        let mut p = vec![b'a', 0xE0, 0xA4]; // an unfinished three-byte character
        assert_eq!(drain_utf8(&mut p), "a");
        assert_eq!(p, vec![0xE0, 0xA4], "kept for the next piece");
    }

    #[test]
    fn models_added_or_removed_while_running_show_up_and_a_replaced_file_is_noticed() {
        let d = std::env::temp_dir().join(format!("mouli-serve-rescan-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("one.gguf"), b"x").unwrap();
        let e = Engine::open(&d).unwrap();
        assert_eq!(e.models(), vec!["one"]);
        std::fs::write(d.join("two.gguf"), b"xx").unwrap();
        assert_eq!(e.models(), vec!["one", "two"]);
        assert!(e.check_known("two").is_ok());
        std::fs::remove_file(d.join("one.gguf")).unwrap();
        assert_eq!(e.models(), vec!["two"]);
        assert!(e.check_known("one").is_err());
        let before = e.stamp_of("two");
        std::fs::write(d.join("two.gguf"), b"xxx").unwrap();
        assert_ne!(before, e.stamp_of("two"));
        assert_eq!(e.stamp_of("gone"), None);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn models_are_the_plain_named_gguf_files_sorted() {
        let d = std::env::temp_dir().join(format!("mouli-serve-models-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for f in [
            "b-model.gguf",
            "a_model.gguf",
            "notes.txt",
            "bad name.gguf",
            "c.GGUF",
            ".gguf",
        ] {
            std::fs::write(d.join(f), b"x").unwrap();
        }
        std::fs::create_dir_all(d.join("dir.gguf")).unwrap();
        assert_eq!(list_models(&d).unwrap(), vec!["a_model", "b-model"]);
        assert!(Engine::open(&d).is_ok());
        let empty = d.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(Engine::open(&empty).is_err());
        assert!(Engine::open(&d.join("missing")).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
