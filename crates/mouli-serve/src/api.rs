//! The OpenAI-compatible API: routing, authentication, limits, and the JSON in and out.
//!
//! `GET /health` needs no key. `GET /v1/models` and `POST /v1/chat/completions` (with or without
//! `"stream": true`) need `Authorization: Bearer <key>`. Requests are checked before the model is
//! touched: sizes, counts, roles and number ranges all have limits. Model errors are logged to
//! stderr and answered with a plain message; internals are not sent to the client.

use crate::agent::{Agent, AgentConfig};
use crate::auth::{bearer, KeyStore};
use crate::compat::{self, Extras, StopFilter};
use crate::gate::{Gate, Refused};
use crate::http::{self, ReadError};
use crate::metrics::Metrics;
use mouli_systems::gateway::json::{self, Value};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Who spoke in a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Instructions.
    System,
    /// The person.
    User,
    /// An earlier answer.
    Assistant,
    /// Text the model continues as it is, with no chat template (`/v1/completions`).
    Raw,
}

/// A validated chat request.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatRequest {
    /// The model asked for; `None` means the server's default.
    pub model: Option<String>,
    /// The conversation, in order.
    pub messages: Vec<(Role, String)>,
    /// Most tokens to generate.
    pub max_tokens: usize,
    /// Sampling temperature; 0 is greedy.
    pub temperature: f32,
    /// Nucleus sampling mass.
    pub top_p: f32,
    /// Sampler seed (the same seed gives the same draws).
    pub seed: u64,
    /// Whether to stream the answer as server-sent events.
    pub stream: bool,
    /// Whether the answer must be one valid JSON object (`response_format: json_object`); a
    /// backend that can constrain its output does, others rely on the instruction in the prompt.
    pub json: bool,
}

/// How a generation ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finish {
    /// `stop` (the model ended) or `length` (the limit was reached).
    pub reason: &'static str,
    /// Tokens in the prompt.
    pub prompt_tokens: usize,
    /// Tokens generated.
    pub completion_tokens: usize,
}

/// A way into one model that does not hold the backend while it answers, so several requests can
/// be answered together (see [`Backend::lane`]). It is what [`Backend::chat`] would do, for the
/// model it was made for.
pub type Lane = std::sync::Arc<
    dyn Fn(&ChatRequest, &mut dyn FnMut(&str) -> bool) -> Result<Finish, String> + Send + Sync,
>;

/// What produces answers. One request runs at a time unless the backend offers a [`Lane`].
pub trait Backend: Send {
    /// How many requests the backend can answer at the same time through [`Backend::lane`].
    fn slots(&self) -> usize {
        1
    }

    /// A lane for `model`, for a backend that answers several requests at once. `None` (the
    /// default) means requests go one at a time through [`Backend::chat`].
    ///
    /// # Errors
    /// A description of the failure (for example the model could not be loaded).
    fn lane(&mut self, _model: &str) -> Result<Option<Lane>, String> {
        Ok(None)
    }

    /// The names of the models that can be asked for; the first is the default.
    fn models(&self) -> Vec<String>;
    /// Generates an answer, calling `emit` with each new piece of text. `emit` returns `false`
    /// when the client has gone, and the backend should stop then.
    ///
    /// # Errors
    /// A description of the failure (logged, not sent to the client).
    fn chat(
        &mut self,
        req: &ChatRequest,
        model: &str,
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Finish, String>;

    /// One vector of length 1 for each text, and the number of tokens read. The default says
    /// the backend cannot.
    ///
    /// # Errors
    /// A description of the failure (logged, not sent to the client).
    fn embed(
        &mut self,
        _model: &str,
        _inputs: &[String],
    ) -> Result<(Vec<Vec<f32>>, usize), String> {
        Err("this backend cannot make embeddings".into())
    }
}

/// Answers through the lane when there is one, else through the locked backend.
fn run_chat<B: Backend>(
    lane: &Option<Lane>,
    held: &mut Option<std::sync::MutexGuard<'_, B>>,
    req: &ChatRequest,
    model: &str,
    emit: &mut dyn FnMut(&str) -> bool,
) -> Result<Finish, String> {
    match (lane, held.as_mut()) {
        (Some(l), _) => l(req, emit),
        (None, Some(b)) => b.chat(req, model, emit),
        (None, None) => Err("no backend".into()),
    }
}

/// Most texts one embeddings request may carry.
const MAX_EMBED_INPUTS: usize = 64;

/// Limits the server enforces.
#[derive(Debug, Clone)]
pub struct Config {
    /// Requests per key per minute.
    pub per_minute: u32,
    /// Largest `max_tokens` a request may ask for.
    pub max_tokens_cap: usize,
    /// `max_tokens` when a request gives none.
    pub default_max_tokens: usize,
    /// Most messages in one request.
    pub max_messages: usize,
    /// Largest total message text, in bytes.
    pub max_chars: usize,
    /// How long and how many requests may wait for the model.
    pub queue: crate::gate::Limits,
    /// Tokens (prompt plus generated) each key may use per UTC day; `0` means no limit.
    pub daily_tokens: u64,
    /// Serve the built-in chat page at `GET /`.
    pub ui: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            per_minute: 60,
            max_tokens_cap: 4096,
            default_max_tokens: 256,
            max_messages: 64,
            max_chars: 256 * 1024,
            queue: crate::gate::Limits::default(),
            daily_tokens: 0,
            ui: true,
        }
    }
}

/// A stream that notes the status of the response written to it.
struct Sniff<'a, S> {
    inner: &'a mut S,
    /// The first bytes written, enough to read the status from.
    head: Vec<u8>,
    status: Option<u16>,
}

impl<S: Read> Read for Sniff<'_, S> {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        self.inner.read(b)
    }
}

impl<S: Write> Write for Sniff<'_, S> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(b)?;
        if self.status.is_none() && self.head.len() < 12 {
            let room = 12 - self.head.len();
            self.head.extend_from_slice(&b[..n.min(room)]);
            if self.head.len() == 12 && self.head.starts_with(b"HTTP/1.1 ") {
                self.status = std::str::from_utf8(&self.head[9..12])
                    .ok()
                    .and_then(|v| v.parse().ok());
            }
        }
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// A key file the server re-reads when it changes, so a revoked key stops working without a restart.
struct KeyWatch {
    path: std::path::PathBuf,
    /// When the file was last looked at, and its modification time then.
    seen: Mutex<(std::time::Instant, Option<std::time::SystemTime>)>,
    every: std::time::Duration,
}

/// How often the key file is checked for changes.
const KEY_CHECK: std::time::Duration = std::time::Duration::from_secs(2);
/// Produces the JSON body of `GET /v1/fit`.
pub type FitReport = Arc<dyn Fn() -> String + Send + Sync>;

/// The server: keys, limits and one backend. Share it between connection threads.
pub struct Server<B: Backend> {
    keys: std::sync::RwLock<KeyStore>,
    key_file: Option<KeyWatch>,
    log: Option<Mutex<std::fs::File>>,
    cfg: Config,
    backend: Arc<Mutex<B>>,
    /// The model names, read once: listing them must not wait for an answer in progress.
    model_names: Vec<String>,
    gate: Arc<Gate>,
    metrics: Arc<Metrics>,
    usage: crate::usage::Usage,
    agent: Option<Agent>,
    fit: Option<FitReport>,
    /// Who a request with no valid key is, when the server runs without keys (`--no-auth`).
    open: Option<crate::auth::Entry>,
    windows: Mutex<HashMap<String, (u64, u32)>>,
    next_id: AtomicU64,
}

/// The status and message a client gets when generation fails. A machine that runs part of a
/// split model not answering is a temporary condition (503, try again); the machine's address
/// stays in the server's log.
fn failure(e: &dyn std::fmt::Display) -> (u16, &'static str) {
    if e.to_string().contains("device error: stage ") {
        (
            503,
            "part of the model runs on a machine that is not answering; try again shortly",
        )
    } else {
        (500, "the model failed")
    }
}

fn err_body(kind: &str, msg: &str) -> Vec<u8> {
    json::obj(vec![(
        "error",
        json::obj(vec![("message", json::s(msg)), ("type", json::s(kind))]),
    )])
    .to_json()
    .into_bytes()
}

fn num(v: &Value, key: &str) -> Result<Option<f64>, String> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Num(n)) if n.is_finite() => Ok(Some(*n)),
        Some(_) => Err(format!("{key} must be a number")),
    }
}

/// Reads and checks a chat request body.
///
/// # Errors
/// A message for the client naming what is wrong.
pub fn parse_chat(body: &[u8], cfg: &Config) -> Result<ChatRequest, String> {
    parse_chat_ext(body, cfg).map(|(c, _)| c)
}

/// Reads a `/v1/completions` body: `prompt` (a string, or an array holding one string) is
/// continued as plain text. The other fields mean what they mean for chat.
///
/// # Errors
/// A message for the client naming what is wrong.
pub fn parse_completion(body: &[u8], cfg: &Config) -> Result<(ChatRequest, Extras), String> {
    let text = std::str::from_utf8(body).map_err(|_| "the body must be UTF-8 JSON".to_string())?;
    let v = json::parse(text).map_err(|e| format!("invalid JSON: {e}"))?;
    let prompt = match v.get("prompt") {
        Some(Value::Str(p)) => p.clone(),
        Some(Value::Arr(a)) if a.len() == 1 => match &a[0] {
            Value::Str(p) => p.clone(),
            _ => return Err("prompt must be a string".into()),
        },
        _ => return Err("prompt must be a string (or an array holding one string)".into()),
    };
    if prompt.is_empty() || prompt.len() > cfg.max_chars {
        return Err("the prompt is empty or too long".into());
    }
    // The shared checks run on the same fields, with the prompt as the one user message.
    let Value::Obj(fields) = v else {
        return Err("the body must be a JSON object".into());
    };
    let mut fields: Vec<(String, Value)> = fields
        .into_iter()
        .filter(|(k, _)| {
            !matches!(
                k.as_str(),
                "prompt" | "messages" | "tools" | "response_format"
            )
        })
        .collect();
    fields.push((
        "messages".into(),
        Value::Arr(vec![json::obj(vec![
            ("role", json::s("user")),
            ("content", json::s(&prompt)),
        ])]),
    ));
    let (mut req, extras) = parse_chat_ext(Value::Obj(fields).to_json().as_bytes(), cfg)?;
    req.messages = vec![(Role::Raw, prompt)];
    Ok((req, extras))
}

/// Like [`parse_chat`], and also reads what the OpenAI API allows beyond plain messages: `stop`,
/// `tools` and `tool_choice` (with tool results and earlier calls in the messages),
/// `response_format` of `json_object`, `stream_options` and message content given as parts. The
/// functions and the JSON instruction are added to the system message, so a backend sees only text.
///
/// # Errors
/// A message for the client naming what is wrong.
pub fn parse_chat_ext(body: &[u8], cfg: &Config) -> Result<(ChatRequest, Extras), String> {
    let text = std::str::from_utf8(body).map_err(|_| "the body must be UTF-8 JSON".to_string())?;
    let v = json::parse(text).map_err(|e| format!("invalid JSON: {e}"))?;
    let Some(Value::Arr(items)) = v.get("messages") else {
        return Err("messages must be an array".into());
    };
    if items.is_empty() || items.len() > cfg.max_messages {
        return Err(format!(
            "messages must hold 1 to {} entries",
            cfg.max_messages
        ));
    }
    let mut messages = Vec::new();
    let mut chars = 0usize;
    for m in items {
        let (role, content) = match m.str("role") {
            Some("system") => (Role::System, compat::content_text(m)?),
            Some("user") => (Role::User, compat::content_text(m)?),
            Some("assistant") => match compat::calls_as_text(m) {
                Some(calls) => (Role::Assistant, calls),
                None => (Role::Assistant, compat::content_text(m)?),
            },
            // A function's result is shown to the model as something the user reports.
            Some("tool") => (
                Role::User,
                format!("Result of the function call: {}", compat::content_text(m)?),
            ),
            _ => return Err("each message needs a role of system, user, assistant or tool".into()),
        };
        if matches!(m.get("content"), None | Some(Value::Null)) && m.get("tool_calls").is_none() {
            return Err("each message needs text content".into());
        }
        chars += content.len();
        if chars > cfg.max_chars {
            return Err("the messages are too long".into());
        }
        messages.push((role, content));
    }
    if !matches!(messages.last(), Some((Role::User, _))) {
        return Err("the last message must be from the user".into());
    }
    let max_tokens = match num(&v, "max_tokens")?.or(num(&v, "max_completion_tokens")?) {
        None => cfg.default_max_tokens,
        Some(n) if n >= 1.0 && n.fract() == 0.0 && n <= cfg.max_tokens_cap as f64 => n as usize,
        Some(_) => {
            return Err(format!(
                "max_tokens must be a whole number from 1 to {}",
                cfg.max_tokens_cap
            ))
        }
    };
    let temperature = match num(&v, "temperature")? {
        None => 0.7,
        Some(t) if (0.0..=2.0).contains(&t) => t as f32,
        Some(_) => return Err("temperature must be from 0 to 2".into()),
    };
    let top_p = match num(&v, "top_p")? {
        None => 1.0,
        Some(p) if p > 0.0 && p <= 1.0 => p as f32,
        Some(_) => return Err("top_p must be above 0 and at most 1".into()),
    };
    let seed = match num(&v, "seed")? {
        None => 0,
        Some(s) if s >= 0.0 && s.fract() == 0.0 && s < 9.0e15 => s as u64,
        Some(_) => return Err("seed must be a whole number from 0".into()),
    };
    let stream = match v.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("stream must be true or false".into()),
    };
    let model = match v.get("model") {
        None | Some(Value::Null) => None,
        Some(Value::Str(s)) => Some(s.clone()),
        Some(_) => return Err("model must be a string".into()),
    };
    match num(&v, "n")? {
        None => {}
        Some(1.0) => {}
        Some(_) => return Err("only n = 1 is supported".into()),
    }
    for k in ["frequency_penalty", "presence_penalty"] {
        if num(&v, k)?.is_some_and(|p| p != 0.0) {
            return Err(format!("{k} is not supported (leave it at 0)"));
        }
    }
    let stop = compat::parse_stop(&v)?;
    let (tools, tool_choice) = compat::parse_tools(&v)?;
    let json_mode = match v.get("response_format") {
        None | Some(Value::Null) => false,
        Some(f) => match f.str("type") {
            Some("text") => false,
            Some("json_object") => true,
            _ => return Err("response_format must be text or json_object".into()),
        },
    };
    let include_usage = v
        .get("stream_options")
        .and_then(|o| o.bool("include_usage"))
        .unwrap_or(false);
    let extras = Extras {
        stop,
        tools,
        tool_choice,
        include_usage,
    };
    let mut preface = String::new();
    if extras.calls_possible() {
        preface.push_str(&compat::tool_prompt(&extras.tools, &extras.tool_choice));
    }
    if json_mode {
        preface.push_str("Reply with one valid JSON object and nothing else.\n");
    }
    if !preface.is_empty() {
        match messages.first_mut() {
            Some((Role::System, t)) => *t = format!("{preface}\n{t}"),
            _ => messages.insert(0, (Role::System, preface)),
        }
    }
    Ok((
        ChatRequest {
            model,
            messages,
            max_tokens,
            temperature,
            top_p,
            seed,
            stream,
            json: json_mode,
        },
        extras,
    ))
}

impl<B: Backend> Server<B> {
    /// A server with these keys, limits and backend.
    pub fn new(keys: KeyStore, cfg: Config, backend: B) -> Self {
        Server {
            keys: std::sync::RwLock::new(keys),
            key_file: None,
            log: None,
            gate: Arc::new(Gate::with_slots(cfg.queue, backend.slots())),
            metrics: Arc::new(Metrics::default()),
            usage: crate::usage::Usage::new(cfg.daily_tokens),
            cfg,
            model_names: backend.models(),
            backend: Arc::new(Mutex::new(backend)),
            agent: None,
            fit: None,
            open: None,
            windows: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
        }
    }

    /// Re-reads the key file whenever it changes (checked at most every two seconds). A file
    /// that no longer parses is ignored and the keys in use stay, so a typo cannot lock everyone out.
    pub fn watch_keys(&mut self, path: std::path::PathBuf) {
        self.watch_keys_every(path, KEY_CHECK);
    }

    /// [`Server::watch_keys`] with a chosen check interval.
    pub fn watch_keys_every(&mut self, path: std::path::PathBuf, every: std::time::Duration) {
        let mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
        self.key_file = Some(KeyWatch {
            path,
            seen: Mutex::new((std::time::Instant::now(), mtime)),
            every,
        });
    }

    fn reload_keys(&self) {
        let Some(w) = &self.key_file else { return };
        let Ok(mut seen) = w.seen.lock() else { return };
        if seen.0.elapsed() < w.every {
            return;
        }
        seen.0 = std::time::Instant::now();
        let mtime = std::fs::metadata(&w.path).and_then(|m| m.modified()).ok();
        if mtime == seen.1 {
            return;
        }
        seen.1 = mtime;
        match std::fs::read_to_string(&w.path)
            .map_err(|e| e.to_string())
            .and_then(|t| KeyStore::parse(&t))
        {
            Ok(k) => {
                if let Ok(mut cur) = self.keys.write() {
                    eprintln!("mouli-serve: key file reloaded ({} key(s))", k.len());
                    *cur = k;
                }
            }
            Err(e) => eprintln!("mouli-serve: key file changed but not reloaded: {e}"),
        }
    }

    /// Lets requests without a valid key in, as the person `local` (tenant `local`, role `user`).
    /// For a server that only this computer can reach.
    pub fn allow_without_key(&mut self) {
        self.open = Some(crate::auth::Entry {
            name: "local".into(),
            identity: Some(crate::auth::Identity {
                tenant: "local".into(),
                user: "local".into(),
                role: "user".into(),
            }),
            expires: None,
            models: None,
        });
    }

    /// Sets what `GET /v1/fit` answers with (it answers 404 until this is called).
    pub fn set_fit(&mut self, report: FitReport) {
        self.fit = Some(report);
    }

    /// Turns on the agent endpoints (`/v1/agent/...`), using this server's model backend. When
    /// `cfg.state` is set, the saved state is loaded first.
    ///
    /// # Errors
    /// A message when the saved state is unreadable, damaged or inconsistent, or its audit chain
    /// is broken. The agent is then not started.
    pub fn try_enable_agent(&mut self, cfg: &AgentConfig) -> Result<(), String>
    where
        B: 'static,
    {
        let models = self.backend.lock().map(|b| b.models()).unwrap_or_default();
        self.agent = Some(Agent::start(
            Arc::clone(&self.backend),
            Arc::clone(&self.gate),
            &models,
            cfg,
        )?);
        Ok(())
    }

    /// Like [`Server::try_enable_agent`] for a config that keeps no state.
    ///
    /// # Panics
    /// When `cfg.state` is set and cannot be loaded: use `try_enable_agent` for that.
    pub fn enable_agent(&mut self, cfg: &AgentConfig)
    where
        B: 'static,
    {
        if let Err(e) = self.try_enable_agent(cfg) {
            panic!("the agent could not start: {e}");
        }
    }

    /// Counts a request for `key` in the minute containing `now`; false when over the limit.
    fn allow(&self, key: &str, now: u64) -> bool {
        let minute = now / 60;
        let Ok(mut w) = self.windows.lock() else {
            return false;
        };
        // Drop other keys' old windows so the table cannot grow without bound.
        w.retain(|_, (m, _)| *m == minute);
        let e = w.entry(key.to_string()).or_insert((minute, 0));
        e.1 += 1;
        e.1 <= self.cfg.per_minute
    }

    /// Reads one request from `stream`, answers it and returns. `now` is the time in seconds.
    pub fn handle<S: Read + Write>(&self, stream: &mut S, now: u64) {
        // Every answer carries an id, so a client's error can be found in the log. A request's
        // own `X-Request-Id` is kept when it is plain; otherwise the server makes one.
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let made = format!(
            "req-{now:x}-{:x}",
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        );
        http::set_request_id(Some(made));
        let req = match http::read_request(stream) {
            Ok(r) => r,
            Err(ReadError::Closed) => {
                http::set_request_id(None);
                return;
            }
            Err(ReadError::Bad(status, why)) => {
                let _ = http::write_response(
                    stream,
                    status,
                    "application/json",
                    &err_body("invalid_request", why),
                    &[],
                );
                http::set_request_id(None);
                return;
            }
        };
        if let Some(given) = req
            .header("x-request-id")
            .filter(|g| http::plain_request_id(g))
        {
            http::set_request_id(Some(given.to_string()));
        }
        let started = std::time::Instant::now();
        let mut seen = Sniff {
            inner: stream,
            head: Vec::new(),
            status: None,
        };
        let _ = self.route(&mut seen, &req, now);
        self.log_request(&req, seen.status, now, started);
        http::set_request_id(None);
    }

    /// Writes one line to the request log, if there is one: when, which key (by name), what was
    /// asked, the status and the time taken. Never the request body or the answer.
    fn log_request(
        &self,
        req: &http::Request,
        status: Option<u16>,
        now: u64,
        started: std::time::Instant,
    ) {
        let Some(log) = &self.log else { return };
        let who = self.keys.read().ok().and_then(|k| {
            bearer(req.header("authorization"))
                .and_then(|t| k.lookup_at(t, now).map(|e| e.name.clone()))
        });
        let line = json::obj(vec![
            ("ts", Value::Num(now as f64)),
            (
                "id",
                http::request_id().as_deref().map_or(Value::Null, json::s),
            ),
            ("key", who.as_deref().map_or(Value::Null, json::s)),
            ("method", json::s(&req.method)),
            ("path", json::s(&req.path)),
            (
                "status",
                status.map_or(Value::Null, |s| Value::Num(f64::from(s))),
            ),
            ("ms", Value::Num(started.elapsed().as_millis() as f64)),
        ])
        .to_json();
        if let Ok(mut f) = log.lock() {
            let _ = writeln!(f, "{line}");
        }
    }

    /// Appends one JSON line per request to `path` (created private to the owner).
    ///
    /// # Errors
    /// When the file cannot be opened.
    pub fn set_log(&mut self, path: &std::path::Path) -> std::io::Result<()> {
        use std::os::unix::fs::OpenOptionsExt;
        let f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(path)?;
        self.log = Some(Mutex::new(f));
        Ok(())
    }

    fn route<S: Write>(&self, w: &mut S, req: &http::Request, now: u64) -> std::io::Result<()> {
        let json_type = "application/json";
        let reply = |w: &mut S, status: u16, kind: &str, msg: &str, extra: &[(&str, &str)]| {
            http::write_response(w, status, json_type, &err_body(kind, msg), extra)
        };
        if req.path == "/" && self.cfg.ui {
            if req.method != "GET" {
                return reply(w, 405, "invalid_request", "use GET", &[("Allow", "GET")]);
            }
            let (html, csp) = crate::ui::page();
            return http::write_response(
                w,
                200,
                "text/html; charset=utf-8",
                html.as_bytes(),
                &[
                    ("Content-Security-Policy", csp),
                    ("Referrer-Policy", "no-referrer"),
                ],
            );
        }
        if req.path == "/health" {
            if req.method != "GET" {
                return reply(w, 405, "invalid_request", "use GET", &[("Allow", "GET")]);
            }
            return http::write_response(w, 200, json_type, br#"{"status":"ok"}"#, &[]);
        }
        if req.method == "OPTIONS" && http::cors().is_some() && req.path.starts_with("/v1/") {
            // A browser's preflight: say what a page may send. No key is needed to ask.
            return http::write_response(
                w,
                204,
                json_type,
                b"",
                &[
                    ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
                    (
                        "Access-Control-Allow-Headers",
                        "Authorization, Content-Type",
                    ),
                    ("Access-Control-Max-Age", "600"),
                ],
            );
        }
        let agent_path = req.path.starts_with("/v1/agent/") || req.path == "/mcp";
        let known = agent_path
            || req.path.starts_with("/v1/models/")
            || matches!(
                req.path.as_str(),
                "/v1/models"
                    | "/v1/chat/completions"
                    | "/v1/completions"
                    | "/v1/embeddings"
                    | "/metrics"
                    | "/v1/usage"
                    | "/v1/fit"
            );
        if !known {
            return reply(w, 404, "not_found", "no such endpoint", &[]);
        }
        Metrics::add(&self.metrics.requests, 1);
        self.reload_keys();
        let entry = self
            .keys
            .read()
            .ok()
            .and_then(|k| {
                bearer(req.header("authorization")).and_then(|t| k.lookup_at(t, now).cloned())
            })
            .or_else(|| self.open.clone());
        let Some(entry) = entry else {
            Metrics::add(&self.metrics.unauthorized, 1);
            return reply(
                w,
                401,
                "invalid_api_key",
                "a valid API key is required",
                &[("WWW-Authenticate", "Bearer")],
            );
        };
        let key = entry.name.as_str();
        if !self.allow(key, now) {
            Metrics::add(&self.metrics.rate_limited, 1);
            return reply(
                w,
                429,
                "rate_limited",
                "too many requests; wait a minute",
                &[("Retry-After", "60")],
            );
        }
        if agent_path {
            let Some(agent) = &self.agent else {
                return reply(
                    w,
                    404,
                    "not_found",
                    "the agent endpoints are not enabled",
                    &[],
                );
            };
            let Some(who) = &entry.identity else {
                return reply(
                    w,
                    403,
                    "forbidden",
                    "this key has no identity; it cannot use the agent endpoints",
                    &[],
                );
            };
            return agent.route(w, req, who);
        }
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", p) if p.starts_with("/v1/models/") => {
                let id = &p["/v1/models/".len()..];
                let names = self.model_names.clone();
                if names.iter().any(|n| n == id) && entry.may_use(id) {
                    let body = json::obj(vec![
                        ("id", json::s(id)),
                        ("object", json::s("model")),
                        ("owned_by", json::s("mouli")),
                    ]);
                    http::write_response(w, 200, json_type, body.to_json().as_bytes(), &[])
                } else {
                    reply(w, 404, "model_not_found", "no such model", &[])
                }
            }
            ("GET", "/v1/models") => {
                let names = self.model_names.clone();
                let data = names
                    .iter()
                    .filter(|n| entry.may_use(n))
                    .map(|n| {
                        json::obj(vec![
                            ("id", json::s(n)),
                            ("object", json::s("model")),
                            ("owned_by", json::s("mouli")),
                        ])
                    })
                    .collect();
                let body = json::obj(vec![
                    ("object", json::s("list")),
                    ("data", Value::Arr(data)),
                ]);
                http::write_response(w, 200, json_type, body.to_json().as_bytes(), &[])
            }
            ("GET", "/v1/usage") => {
                let used = self.usage.used(key, now);
                let body = json::obj(vec![
                    ("object", json::s("usage")),
                    ("tokens_today", Value::Num(used as f64)),
                    (
                        "daily_limit",
                        self.usage
                            .limit()
                            .map_or(Value::Null, |l| Value::Num(l as f64)),
                    ),
                    (
                        "resets_in_seconds",
                        Value::Num((crate::usage::DAY - now % crate::usage::DAY) as f64),
                    ),
                ]);
                http::write_response(w, 200, json_type, body.to_json().as_bytes(), &[])
            }
            ("GET", "/v1/fit") => match self.fit.as_ref() {
                Some(f) => http::write_response(w, 200, json_type, f().as_bytes(), &[]),
                None => reply(w, 404, "not_found", "this server does not report fit", &[]),
            },
            ("GET", "/metrics") => {
                let models = self.model_names.len();
                let text = self.metrics.render(self.gate.waiting(), models);
                http::write_response(
                    w,
                    200,
                    "text/plain; version=0.0.4; charset=utf-8",
                    text.as_bytes(),
                    &[],
                )
            }
            (_, "/v1/usage") => reply(w, 405, "invalid_request", "use GET", &[("Allow", "GET")]),
            (_, "/v1/fit") => reply(w, 405, "invalid_request", "use GET", &[("Allow", "GET")]),
            (_, "/metrics") => reply(w, 405, "invalid_request", "use GET", &[("Allow", "GET")]),
            ("POST", "/v1/chat/completions" | "/v1/completions" | "/v1/embeddings")
                if !self.model_allowed(&entry, &req.body) =>
            {
                reply(w, 403, "forbidden", "this key may not use that model", &[])
            }
            ("POST", "/v1/chat/completions") => self.chat(w, req, now, key, false),
            ("POST", "/v1/completions") => self.chat(w, req, now, key, true),
            ("POST", "/v1/embeddings") => self.embeddings(w, req, now, key),
            (_, "/v1/models") => reply(w, 405, "invalid_request", "use GET", &[("Allow", "GET")]),
            _ => reply(w, 405, "invalid_request", "use POST", &[("Allow", "POST")]),
        }
    }

    /// Whether the key may use the model a request asks for (the server's first model when the
    /// request names none). A body that cannot be read is let through: the handler refuses it
    /// with the proper message.
    fn model_allowed(&self, entry: &crate::auth::Entry, body: &[u8]) -> bool {
        if entry.models.is_none() {
            return true;
        }
        let Ok(text) = std::str::from_utf8(body) else {
            return true;
        };
        let Ok(v) = json::parse(text) else {
            return true;
        };
        match v.get("model") {
            None | Some(Value::Null) => self
                .model_names
                .first()
                .is_none_or(|first| entry.may_use(first)),
            Some(Value::Str(s)) => entry.may_use(s),
            Some(_) => true,
        }
    }

    /// Counts a finished generation.
    fn record(
        &self,
        result: &Result<Finish, String>,
        started: std::time::Instant,
        key: &str,
        now: u64,
    ) {
        Metrics::add(
            &self.metrics.generation_ms,
            started.elapsed().as_millis() as u64,
        );
        match result {
            Ok(f) => {
                Metrics::add(&self.metrics.chats_ok, 1);
                Metrics::add(&self.metrics.prompt_tokens, f.prompt_tokens as u64);
                Metrics::add(&self.metrics.completion_tokens, f.completion_tokens as u64);
                self.usage
                    .add(key, now, (f.prompt_tokens + f.completion_tokens) as u64);
            }
            Err(_) => Metrics::add(&self.metrics.chats_failed, 1),
        }
    }

    /// `POST /v1/embeddings`: `input` is a text or a list of texts; each gets a vector.
    fn embeddings<S: Write>(
        &self,
        w: &mut S,
        req: &http::Request,
        now: u64,
        key: &str,
    ) -> std::io::Result<()> {
        let json_type = "application/json";
        let bad = |w: &mut S, m: &str| {
            http::write_response(w, 400, json_type, &err_body("invalid_request", m), &[])
        };
        let Ok(text) = std::str::from_utf8(&req.body) else {
            return bad(w, "the body must be UTF-8 JSON");
        };
        let Ok(v) = json::parse(text) else {
            return bad(w, "invalid JSON");
        };
        let inputs: Vec<String> = match v.get("input") {
            Some(Value::Str(t)) => vec![t.clone()],
            Some(Value::Arr(a)) if !a.is_empty() && a.len() <= MAX_EMBED_INPUTS => {
                let mut out = Vec::new();
                for x in a {
                    match x {
                        Value::Str(t) => out.push(t.clone()),
                        _ => return bad(w, "input must be a string or a list of strings"),
                    }
                }
                out
            }
            _ => return bad(w, "input must be a string or a short list of strings"),
        };
        if inputs
            .iter()
            .any(|t| t.is_empty() || t.len() > self.cfg.max_chars)
        {
            return bad(w, "an input is empty or too long");
        }
        let wanted = v.str("model").map(String::from);
        if let Err(wait) = self.usage.check(key, now) {
            Metrics::add(&self.metrics.quota_refused, 1);
            return http::write_response(
                w,
                429,
                json_type,
                &err_body(
                    "quota_exceeded",
                    "this key has used its daily token allowance",
                ),
                &[("Retry-After", &wait.to_string())],
            );
        }
        let turn = match self.gate.enter(key) {
            Ok(t) => t,
            Err(_) => {
                Metrics::add(&self.metrics.busy, 1);
                return http::write_response(
                    w,
                    503,
                    json_type,
                    &err_body("server_busy", "the model is busy; try again shortly"),
                    &[("Retry-After", "5")],
                );
            }
        };
        Metrics::add(&self.metrics.queue_wait_ms, turn.waited.as_millis() as u64);
        let Ok(mut backend) = self.backend.lock() else {
            return http::write_response(
                w,
                500,
                json_type,
                &err_body("server_error", "the model is unavailable"),
                &[],
            );
        };
        let names = backend.models();
        let model = match wanted {
            Some(m) if names.contains(&m) => m,
            Some(m) => {
                let msg = format!("the model '{m}' does not exist");
                return http::write_response(
                    w,
                    404,
                    json_type,
                    &err_body("model_not_found", &msg),
                    &[],
                );
            }
            None => match names.first() {
                Some(m) => m.clone(),
                None => {
                    return http::write_response(
                        w,
                        503,
                        json_type,
                        &err_body("server_error", "no model is loaded"),
                        &[],
                    )
                }
            },
        };
        match backend.embed(&model, &inputs) {
            Ok((vectors, tokens)) => {
                self.usage.add(key, now, tokens as u64);
                Metrics::add(&self.metrics.prompt_tokens, tokens as u64);
                let data: Vec<Value> = vectors
                    .iter()
                    .enumerate()
                    .map(|(i, e)| {
                        json::obj(vec![
                            ("object", json::s("embedding")),
                            ("index", Value::Num(i as f64)),
                            (
                                "embedding",
                                Value::Arr(e.iter().map(|x| Value::Num(f64::from(*x))).collect()),
                            ),
                        ])
                    })
                    .collect();
                let body = json::obj(vec![
                    ("object", json::s("list")),
                    ("data", Value::Arr(data)),
                    ("model", json::s(&model)),
                    (
                        "usage",
                        json::obj(vec![
                            ("prompt_tokens", Value::Num(tokens as f64)),
                            ("total_tokens", Value::Num(tokens as f64)),
                        ]),
                    ),
                ])
                .to_json();
                http::write_response(w, 200, json_type, body.as_bytes(), &[])
            }
            Err(e) => {
                eprintln!("mouli-serve: embedding failed: {e}");
                http::write_response(
                    w,
                    500,
                    json_type,
                    &err_body("server_error", "the model failed"),
                    &[],
                )
            }
        }
    }

    fn chat<S: Write>(
        &self,
        w: &mut S,
        req: &http::Request,
        now: u64,
        key: &str,
        plain: bool,
    ) -> std::io::Result<()> {
        let json_type = "application/json";
        let parsed = if plain {
            parse_completion(&req.body, &self.cfg)
        } else {
            parse_chat_ext(&req.body, &self.cfg)
        };
        let (chat, extras) = match parsed {
            Ok(c) => c,
            Err(m) => {
                return http::write_response(
                    w,
                    400,
                    json_type,
                    &err_body("invalid_request", &m),
                    &[],
                )
            }
        };
        if let Err(wait) = self.usage.check(key, now) {
            Metrics::add(&self.metrics.quota_refused, 1);
            return http::write_response(
                w,
                429,
                json_type,
                &err_body(
                    "quota_exceeded",
                    "this key has used its daily token allowance",
                ),
                &[("Retry-After", &wait.to_string())],
            );
        }
        // Wait for a turn: keys are served in turn, and a long wait is refused.
        let turn = match self.gate.enter(key) {
            Ok(t) => t,
            Err(why) => {
                Metrics::add(&self.metrics.busy, 1);
                let msg = match why {
                    Refused::Full => "too many requests are waiting; try again shortly",
                    Refused::Timeout => "the model stayed busy; try again shortly",
                };
                return http::write_response(
                    w,
                    503,
                    json_type,
                    &err_body("server_busy", msg),
                    &[("Retry-After", "5")],
                );
            }
        };
        Metrics::add(&self.metrics.queue_wait_ms, turn.waited.as_millis() as u64);
        let started = std::time::Instant::now();
        let Ok(mut backend) = self.backend.lock() else {
            return http::write_response(
                w,
                500,
                json_type,
                &err_body("server_error", "the model is unavailable"),
                &[],
            );
        };
        let names = backend.models();
        let model = match &chat.model {
            Some(m) if names.contains(m) => m.clone(),
            Some(m) => {
                let msg = format!("the model '{m}' does not exist");
                return http::write_response(
                    w,
                    404,
                    json_type,
                    &err_body("model_not_found", &msg),
                    &[],
                );
            }
            None => match names.first() {
                Some(m) => m.clone(),
                None => {
                    return http::write_response(
                        w,
                        503,
                        json_type,
                        &err_body("server_error", "no model is loaded"),
                        &[],
                    );
                }
            },
        };
        // A backend with several slots lets go of the lock now, so others can be answered at once.
        let lane = match backend.lane(&model) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("mouli-serve: could not open the model: {e}");
                return http::write_response(
                    w,
                    500,
                    json_type,
                    &err_body("server_error", "the model failed"),
                    &[],
                );
            }
        };
        let mut backend = if lane.is_some() {
            drop(backend);
            None
        } else {
            Some(backend)
        };
        let id = format!(
            "{}-{}",
            if plain { "cmpl" } else { "chatcmpl" },
            self.next_id.fetch_add(1, Ordering::Relaxed)
        );
        let chunk = |delta: Value, finish: Value| {
            if plain {
                // A text completion has no role and no delta: the piece is `text`.
                let piece = delta.str("content").unwrap_or("").to_string();
                return json::obj(vec![
                    ("id", json::s(&id)),
                    ("object", json::s("text_completion")),
                    ("created", Value::Num(now as f64)),
                    ("model", json::s(&model)),
                    (
                        "choices",
                        Value::Arr(vec![json::obj(vec![
                            ("index", Value::Num(0.0)),
                            ("text", json::s(&piece)),
                            ("finish_reason", finish),
                        ])]),
                    ),
                ])
                .to_json();
            }
            json::obj(vec![
                ("id", json::s(&id)),
                ("object", json::s("chat.completion.chunk")),
                ("created", Value::Num(now as f64)),
                ("model", json::s(&model)),
                (
                    "choices",
                    Value::Arr(vec![json::obj(vec![
                        ("index", Value::Num(0.0)),
                        ("delta", delta),
                        ("finish_reason", finish),
                    ])]),
                ),
            ])
            .to_json()
        };
        let call_id = format!("call_{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let usage_json = |f: &Finish| {
            json::obj(vec![
                ("prompt_tokens", Value::Num(f.prompt_tokens as f64)),
                ("completion_tokens", Value::Num(f.completion_tokens as f64)),
                (
                    "total_tokens",
                    Value::Num((f.prompt_tokens + f.completion_tokens) as f64),
                ),
            ])
        };
        let tool_call_json = |c: &compat::Call, with_index: bool| {
            let mut f = vec![
                ("id", json::s(&call_id)),
                ("type", json::s("function")),
                (
                    "function",
                    json::obj(vec![
                        ("name", json::s(&c.name)),
                        ("arguments", json::s(&c.arguments)),
                    ]),
                ),
            ];
            if with_index {
                f.insert(0, ("index", Value::Num(0.0)));
            }
            json::obj(f)
        };
        let mut filter = StopFilter::new(extras.stop.clone());
        // With functions on offer the whole answer is read before anything is sent, because a call
        // can only be recognised once it is complete.
        if !extras.calls_possible() && chat.stream {
            http::write_sse_head(w)?;
            if !plain {
                http::write_sse(
                    w,
                    &chunk(json::obj(vec![("role", json::s("assistant"))]), Value::Null),
                )?;
            }
            let mut gone = false;
            let mut send = |piece: &str| {
                let ok = http::write_sse(
                    &mut *w,
                    &chunk(json::obj(vec![("content", json::s(piece))]), Value::Null),
                )
                .is_ok();
                gone |= !ok;
                ok
            };
            let result = run_chat(&lane, &mut backend, &chat, &model, &mut |piece| {
                filter.push(piece, &mut send)
            });
            filter.finish(&mut send);
            self.record(&result, started, key, now);
            if gone {
                return Ok(());
            }
            match result {
                Ok(f) => {
                    let reason = if filter.hit { "stop" } else { f.reason };
                    http::write_sse(w, &chunk(json::obj(vec![]), json::s(reason)))?;
                    if extras.include_usage {
                        let u = json::obj(vec![
                            ("id", json::s(&id)),
                            ("object", json::s("chat.completion.chunk")),
                            ("created", Value::Num(now as f64)),
                            ("model", json::s(&model)),
                            ("choices", Value::Arr(vec![])),
                            ("usage", usage_json(&f)),
                        ]);
                        http::write_sse(w, &u.to_json())?;
                    }
                }
                Err(e) => {
                    eprintln!("mouli-serve: generation failed: {e}");
                    let m = String::from_utf8(err_body("server_error", failure(&e).1))
                        .unwrap_or_default();
                    http::write_sse(w, &m)?;
                }
            }
            return http::write_sse(w, "[DONE]");
        }
        let mut text = String::new();
        let mut keep = |piece: &str| {
            text.push_str(piece);
            true
        };
        let result = run_chat(&lane, &mut backend, &chat, &model, &mut |piece| {
            filter.push(piece, &mut keep)
        });
        filter.finish(&mut keep);
        self.record(&result, started, key, now);
        let f = match result {
            Ok(f) => f,
            Err(e) => {
                eprintln!("mouli-serve: generation failed: {e}");
                let (status, message) = failure(&e);
                let body = err_body("server_error", message);
                if chat.stream {
                    http::write_sse_head(w)?;
                    http::write_sse(w, &String::from_utf8(body).unwrap_or_default())?;
                    return http::write_sse(w, "[DONE]");
                }
                return http::write_response(w, status, json_type, &body, &[]);
            }
        };
        let call = if extras.calls_possible() {
            compat::find_call(&text, &extras.tools)
                .filter(|c| match &extras.tool_choice {
                    compat::ToolChoice::Named(n) => &c.name == n,
                    _ => true,
                })
                .or_else(|| match &extras.tool_choice {
                    compat::ToolChoice::Named(n) => extras
                        .tools
                        .iter()
                        .find(|t| &t.name == n)
                        .and_then(|t| compat::salvage_forced(&text, t)),
                    _ => None,
                })
        } else {
            None
        };
        let reason = match (&call, filter.hit) {
            (Some(_), _) => "tool_calls",
            (None, true) => "stop",
            (None, false) => f.reason,
        };
        if chat.stream {
            http::write_sse_head(w)?;
            if !plain {
                http::write_sse(
                    w,
                    &chunk(json::obj(vec![("role", json::s("assistant"))]), Value::Null),
                )?;
            }
            let delta = match &call {
                Some(c) => json::obj(vec![(
                    "tool_calls",
                    Value::Arr(vec![tool_call_json(c, true)]),
                )]),
                None => json::obj(vec![("content", json::s(&text))]),
            };
            http::write_sse(w, &chunk(delta, Value::Null))?;
            http::write_sse(w, &chunk(json::obj(vec![]), json::s(reason)))?;
            if extras.include_usage {
                let u = json::obj(vec![
                    ("id", json::s(&id)),
                    ("object", json::s("chat.completion.chunk")),
                    ("created", Value::Num(now as f64)),
                    ("model", json::s(&model)),
                    ("choices", Value::Arr(vec![])),
                    ("usage", usage_json(&f)),
                ]);
                http::write_sse(w, &u.to_json())?;
            }
            return http::write_sse(w, "[DONE]");
        }
        let message = match &call {
            Some(c) => json::obj(vec![
                ("role", json::s("assistant")),
                ("content", Value::Null),
                ("tool_calls", Value::Arr(vec![tool_call_json(c, false)])),
            ]),
            None => json::obj(vec![
                ("role", json::s("assistant")),
                ("content", json::s(&text)),
            ]),
        };
        if plain {
            let body = json::obj(vec![
                ("id", json::s(&id)),
                ("object", json::s("text_completion")),
                ("created", Value::Num(now as f64)),
                ("model", json::s(&model)),
                (
                    "choices",
                    Value::Arr(vec![json::obj(vec![
                        ("index", Value::Num(0.0)),
                        ("text", json::s(&text)),
                        ("finish_reason", json::s(reason)),
                    ])]),
                ),
                ("usage", usage_json(&f)),
            ]);
            return http::write_response(w, 200, json_type, body.to_json().as_bytes(), &[]);
        }
        let body = json::obj(vec![
            ("id", json::s(&id)),
            ("object", json::s("chat.completion")),
            ("created", Value::Num(now as f64)),
            ("model", json::s(&model)),
            (
                "choices",
                Value::Arr(vec![json::obj(vec![
                    ("index", Value::Num(0.0)),
                    ("message", message),
                    ("finish_reason", json::s(reason)),
                ])]),
            ),
            ("usage", usage_json(&f)),
        ]);
        http::write_response(w, 200, json_type, body.to_json().as_bytes(), &[])
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_stage_that_is_gone_is_a_503_that_does_not_name_it() {
        let gone = "device error: stage 10.0.0.9:8090 (layers 0-8) is gone";
        let (status, msg) = super::failure(&gone);
        assert_eq!(status, 503);
        assert!(msg.contains("try again") && !msg.contains("10.0.0.9"));
        assert_eq!(super::failure(&"something else").0, 500);
    }

    use super::*;
    use crate::agent::AgentConfig;
    use crate::auth::{key_line, with_models};
    use std::io::Cursor;

    /// A backend for the tests: answers with the last user message reversed, a word at a time.
    struct Echo;
    impl Backend for Echo {
        fn models(&self) -> Vec<String> {
            vec!["tiny".into(), "other".into()]
        }
        fn embed(&mut self, _: &str, inputs: &[String]) -> Result<(Vec<Vec<f32>>, usize), String> {
            if inputs.iter().any(|t| t == "FAIL") {
                return Err("boom".into());
            }
            let v = inputs.iter().map(|t| vec![t.len() as f32, 0.5]).collect();
            Ok((v, inputs.len() * 2))
        }
        fn chat(
            &mut self,
            req: &ChatRequest,
            model: &str,
            emit: &mut dyn FnMut(&str) -> bool,
        ) -> Result<Finish, String> {
            if req.messages.iter().any(|(_, t)| t == "FAIL") {
                return Err("boom with /secret/path".into());
            }
            let last = req.messages.last().map(|m| m.1.clone()).unwrap_or_default();
            let mut n = 0;
            for word in last.split(' ').rev() {
                n += 1;
                if !emit(&format!("{word} ")) {
                    break;
                }
            }
            Ok(Finish {
                reason: if model == "other" { "length" } else { "stop" },
                prompt_tokens: 3,
                completion_tokens: n,
            })
        }
    }

    struct Duplex {
        input: Cursor<Vec<u8>>,
        out: Vec<u8>,
    }
    impl Read for Duplex {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            self.input.read(b)
        }
    }
    impl Write for Duplex {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.out.extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn server(per_minute: u32) -> Server<Echo> {
        let keys = KeyStore::parse(&format!(
            "{}\n{}\n",
            key_line("alice", "sk-a"),
            key_line("bob", "sk-b")
        ))
        .unwrap();
        Server::new(
            keys,
            Config {
                per_minute,
                ..Config::default()
            },
            Echo,
        )
    }

    /// Sends a raw request and returns (status, headers+body text).
    fn call(
        s: &Server<Echo>,
        method: &str,
        path: &str,
        key: Option<&str>,
        body: &str,
        now: u64,
    ) -> (u16, String) {
        let auth = key
            .map(|k| format!("Authorization: Bearer {k}\r\n"))
            .unwrap_or_default();
        let raw = format!(
            "{method} {path} HTTP/1.1\r\n{auth}Content-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let mut d = Duplex {
            input: Cursor::new(raw.into_bytes()),
            out: Vec::new(),
        };
        s.handle(&mut d, now);
        let text = String::from_utf8(d.out).unwrap();
        let status = text
            .split(' ')
            .nth(1)
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        (status, text)
    }

    const CHAT: &str = r#"{"messages":[{"role":"user","content":"one two three"}]}"#;

    #[test]
    fn a_key_limited_to_some_models_cannot_use_or_see_the_others() {
        let keys = KeyStore::parse(&format!(
            "{}\n{}\n",
            with_models(&key_line("carol", "sk-c"), &["other".to_string()]),
            key_line("alice", "sk-a"),
        ))
        .unwrap();
        let s = Server::new(keys, Config::default(), Echo);
        let chat = |model: &str| {
            format!(r#"{{"model":"{model}","messages":[{{"role":"user","content":"hi there"}}]}}"#)
        };
        assert_eq!(
            call(
                &s,
                "POST",
                "/v1/chat/completions",
                Some("sk-c"),
                &chat("other"),
                0
            )
            .0,
            200
        );
        let (st, text) = call(
            &s,
            "POST",
            "/v1/chat/completions",
            Some("sk-c"),
            &chat("tiny"),
            0,
        );
        assert_eq!(st, 403, "{text}");
        assert!(text.contains("may not use that model"));
        // No model named: the server's first model (tiny) is used, which carol may not use.
        assert_eq!(
            call(&s, "POST", "/v1/chat/completions", Some("sk-c"), CHAT, 0).0,
            403
        );
        assert_eq!(
            call(
                &s,
                "POST",
                "/v1/completions",
                Some("sk-c"),
                r#"{"model":"tiny","prompt":"x"}"#,
                0
            )
            .0,
            403
        );
        assert_eq!(
            call(
                &s,
                "POST",
                "/v1/embeddings",
                Some("sk-c"),
                r#"{"model":"tiny","input":"x"}"#,
                0
            )
            .0,
            403
        );
        // The list and the single-model lookup hide what she may not use.
        let (_, list) = call(&s, "GET", "/v1/models", Some("sk-c"), "", 0);
        assert!(
            list.contains("\"other\"") && !list.contains("\"tiny\""),
            "{list}"
        );
        assert_eq!(
            call(&s, "GET", "/v1/models/tiny", Some("sk-c"), "", 0).0,
            404
        );
        assert_eq!(
            call(&s, "GET", "/v1/models/other", Some("sk-c"), "", 0).0,
            200
        );
        // A key with no limit is unchanged; a broken body still gets the handler's own error.
        assert_eq!(
            call(
                &s,
                "POST",
                "/v1/chat/completions",
                Some("sk-a"),
                &chat("tiny"),
                0
            )
            .0,
            200
        );
        assert_eq!(
            call(
                &s,
                "POST",
                "/v1/chat/completions",
                Some("sk-c"),
                "{not json",
                0
            )
            .0,
            400
        );
    }

    #[test]
    fn health_needs_no_key_and_everything_else_does() {
        let s = server(60);
        assert_eq!(call(&s, "GET", "/health", None, "", 0).0, 200);
        for (m, p) in [("GET", "/v1/models"), ("POST", "/v1/chat/completions")] {
            let (st, t) = call(&s, m, p, None, CHAT, 0);
            assert_eq!(st, 401, "{p}");
            assert!(t.contains("WWW-Authenticate: Bearer"));
            assert_eq!(call(&s, m, p, Some("sk-wrong"), CHAT, 0).0, 401);
        }
        assert_eq!(call(&s, "GET", "/v1/models", Some("sk-a"), "", 0).0, 200);
    }

    #[test]
    fn models_are_listed_in_the_openai_shape() {
        let (_, t) = call(&server(60), "GET", "/v1/models", Some("sk-a"), "", 0);
        let body = t.split("\r\n\r\n").nth(1).unwrap();
        let v = json::parse(body).unwrap();
        assert_eq!(v.str("object"), Some("list"));
        let Some(Value::Arr(d)) = v.get("data") else {
            panic!("{body}")
        };
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].str("id"), Some("tiny"));
    }

    #[test]
    fn metrics_need_a_key_and_count_what_happened() {
        let s = server(60);
        assert_eq!(call(&s, "GET", "/metrics", None, "", 0).0, 401);
        assert_eq!(call(&s, "POST", "/metrics", Some("sk-a"), "", 0).0, 405);
        assert_eq!(
            call(&s, "POST", "/v1/chat/completions", Some("sk-a"), CHAT, 0).0,
            200
        );
        let (st, t) = call(&s, "GET", "/metrics", Some("sk-a"), "", 0);
        assert_eq!(st, 200);
        assert!(t.contains("text/plain"), "{t}");
        assert!(t.contains("mouli_chats_ok_total 1\n"), "{t}");
        assert!(t.contains("mouli_unauthorized_total 1\n"), "{t}");
        assert!(t.contains("mouli_models 2\n"), "{t}");
    }

    #[test]
    fn a_busy_model_gives_a_503_with_retry_after_and_is_counted() {
        let keys = KeyStore::parse(&format!("{}\n", key_line("alice", "sk-a"))).unwrap();
        let s = Server::new(
            keys,
            Config {
                queue: crate::gate::Limits {
                    wait: std::time::Duration::from_millis(40),
                    per_key: 1,
                    total: 2,
                },
                ..Config::default()
            },
            Echo,
        );
        let held = s.gate.enter("someone else").unwrap();
        let (st, t) = call(&s, "POST", "/v1/chat/completions", Some("sk-a"), CHAT, 0);
        assert_eq!(st, 503);
        assert!(t.contains("Retry-After: 5"), "{t}");
        assert!(t.contains("server_busy"), "{t}");
        drop(held);
        assert_eq!(
            call(&s, "POST", "/v1/chat/completions", Some("sk-a"), CHAT, 0).0,
            200,
            "the next request gets its turn"
        );
        let (_, m) = call(&s, "GET", "/metrics", Some("sk-a"), "", 0);
        assert!(m.contains("mouli_busy_total 1\n"), "{m}");
    }

    #[test]
    fn a_chat_completion_returns_the_answer_and_usage() {
        let (st, t) = call(
            &server(60),
            "POST",
            "/v1/chat/completions",
            Some("sk-a"),
            CHAT,
            1_700_000_000,
        );
        assert_eq!(st, 200);
        let v = json::parse(t.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(v.str("object"), Some("chat.completion"));
        assert_eq!(
            v.str("model"),
            Some("tiny"),
            "the first model is the default"
        );
        let Some(Value::Arr(c)) = v.get("choices") else {
            panic!()
        };
        assert_eq!(
            c[0].get("message").unwrap().str("content"),
            Some("three two one ")
        );
        assert_eq!(c[0].str("finish_reason"), Some("stop"));
        assert_eq!(
            v.get("usage").unwrap().get("total_tokens"),
            Some(&Value::Num(6.0))
        );
    }

    #[test]
    fn a_named_model_is_used_and_an_unknown_one_is_404() {
        let s = server(60);
        let body = r#"{"model":"other","messages":[{"role":"user","content":"a"}]}"#;
        let (st, t) = call(&s, "POST", "/v1/chat/completions", Some("sk-a"), body, 0);
        assert!(
            st == 200 && t.contains("\"finish_reason\":\"length\""),
            "{t}"
        );
        let body = r#"{"model":"gpt-9","messages":[{"role":"user","content":"a"}]}"#;
        let (st, t) = call(&s, "POST", "/v1/chat/completions", Some("sk-a"), body, 0);
        assert!(st == 404 && t.contains("model_not_found"), "{t}");
    }

    #[test]
    fn streaming_sends_a_role_chunk_content_chunks_a_finish_and_done() {
        let body = r#"{"stream":true,"messages":[{"role":"user","content":"one two"}]}"#;
        let (st, t) = call(
            &server(60),
            "POST",
            "/v1/chat/completions",
            Some("sk-a"),
            body,
            5,
        );
        assert_eq!(st, 200);
        assert!(t.contains("Content-Type: text/event-stream"));
        let events: Vec<&str> = t
            .split("\r\n\r\n")
            .nth(1)
            .unwrap()
            .split("\n\n")
            .filter(|e| !e.is_empty())
            .collect();
        assert!(events[0].contains("\"role\":\"assistant\""), "{events:?}");
        assert!(
            events[1].contains("\"content\":\"two \"")
                && events[2].contains("\"content\":\"one \"")
        );
        assert!(events[3].contains("\"finish_reason\":\"stop\""));
        assert_eq!(*events.last().unwrap(), "data: [DONE]");
        for e in &events[..events.len() - 1] {
            json::parse(e.strip_prefix("data: ").unwrap()).expect("each chunk is JSON");
        }
    }

    #[test]
    fn a_failing_model_gives_a_plain_error_and_leaks_nothing() {
        let body = r#"{"messages":[{"role":"user","content":"FAIL"}]}"#;
        let (st, t) = call(
            &server(60),
            "POST",
            "/v1/chat/completions",
            Some("sk-a"),
            body,
            0,
        );
        assert_eq!(st, 500);
        assert!(t.contains("the model failed") && !t.contains("secret/path"));
        let streamed = r#"{"stream":true,"messages":[{"role":"user","content":"FAIL"}]}"#;
        let (_, t) = call(
            &server(60),
            "POST",
            "/v1/chat/completions",
            Some("sk-a"),
            streamed,
            0,
        );
        assert!(
            t.contains("the model failed")
                && !t.contains("secret/path")
                && t.ends_with("data: [DONE]\n\n")
        );
    }

    #[test]
    fn bad_requests_are_refused_before_the_model_runs() {
        let s = server(1000);
        let bad = [
            "not json",
            r#"{}"#,
            r#"{"messages":[]}"#,
            r#"{"messages":"hi"}"#,
            r#"{"messages":[{"role":"robot","content":"x"}]}"#,
            r#"{"messages":[{"role":"user"}]}"#,
            r#"{"messages":[{"role":"user","content":5}]}"#,
            r#"{"messages":[{"role":"assistant","content":"x"}]}"#,
            r#"{"max_tokens":0,"messages":[{"role":"user","content":"x"}]}"#,
            r#"{"max_tokens":1.5,"messages":[{"role":"user","content":"x"}]}"#,
            r#"{"max_tokens":99999,"messages":[{"role":"user","content":"x"}]}"#,
            r#"{"max_tokens":"5","messages":[{"role":"user","content":"x"}]}"#,
            r#"{"temperature":3,"messages":[{"role":"user","content":"x"}]}"#,
            r#"{"top_p":0,"messages":[{"role":"user","content":"x"}]}"#,
            r#"{"seed":-1,"messages":[{"role":"user","content":"x"}]}"#,
            r#"{"stream":"yes","messages":[{"role":"user","content":"x"}]}"#,
            r#"{"model":5,"messages":[{"role":"user","content":"x"}]}"#,
        ];
        for b in bad {
            assert_eq!(
                call(&s, "POST", "/v1/chat/completions", Some("sk-a"), b, 0).0,
                400,
                "{b}"
            );
        }
        let many = format!(
            r#"{{"messages":[{}]}}"#,
            vec![r#"{"role":"user","content":"x"}"#; 65].join(",")
        );
        assert_eq!(
            call(&s, "POST", "/v1/chat/completions", Some("sk-a"), &many, 0).0,
            400
        );
        let huge = format!(
            r#"{{"messages":[{{"role":"user","content":"{}"}}]}}"#,
            "a".repeat(300 * 1024)
        );
        assert_eq!(
            call(&s, "POST", "/v1/chat/completions", Some("sk-a"), &huge, 0).0,
            400
        );
    }

    #[test]
    fn a_key_is_limited_per_minute_and_each_key_has_its_own_count() {
        let s = server(2);
        for _ in 0..2 {
            assert_eq!(call(&s, "GET", "/v1/models", Some("sk-a"), "", 100).0, 200);
        }
        let (st, t) = call(&s, "GET", "/v1/models", Some("sk-a"), "", 110);
        assert!(st == 429 && t.contains("Retry-After: 60"));
        assert_eq!(
            call(&s, "GET", "/v1/models", Some("sk-b"), "", 110).0,
            200,
            "bob is unaffected"
        );
        assert_eq!(
            call(&s, "GET", "/v1/models", Some("sk-a"), "", 160).0,
            200,
            "a new minute starts fresh"
        );
    }

    #[test]
    fn unknown_paths_and_wrong_methods_are_answered_not_ignored() {
        let s = server(60);
        assert_eq!(call(&s, "GET", "/index.html", None, "", 0).0, 404);
        assert_eq!(call(&s, "GET", "/v1/other", Some("sk-a"), "", 0).0, 404);
        assert_eq!(call(&s, "POST", "/health", None, "", 0).0, 405);
        assert_eq!(call(&s, "POST", "/v1/models", Some("sk-a"), "", 0).0, 405);
        assert_eq!(
            call(&s, "GET", "/v1/chat/completions", Some("sk-a"), "", 0).0,
            405
        );
    }

    // ---- the agent endpoints -------------------------------------------------------------

    struct Notes;
    impl mouli_interface::Application for Notes {
        fn name(&self) -> &str {
            "notes"
        }
        fn capabilities(&self) -> Vec<mouli_interface::CapabilitySpec> {
            use mouli_interface::{CapabilitySpec, Risk};
            vec![
                CapabilitySpec::new("notes.list", "List notes", Risk::Read),
                CapabilitySpec::new("notes.delete", "Delete a note", Risk::Consequential),
            ]
        }
        fn invoke(
            &mut self,
            c: &mouli_interface::Call,
        ) -> mouli_interface::Result<mouli_interface::Output> {
            Ok(mouli_interface::Output {
                text: format!("ran {}", c.capability),
                artifacts: vec![],
            })
        }
    }

    fn agent_server() -> Server<Echo> {
        agent_server_at(None).unwrap()
    }

    fn agent_server_at(state: Option<std::path::PathBuf>) -> Result<Server<Echo>, String> {
        use crate::auth::{key_line_for, Identity};
        let who = |t: &str, u: &str, r: &str| Identity {
            tenant: t.into(),
            user: u.into(),
            role: r.into(),
        };
        let text = [
            key_line_for("ann", "sk-ann", &who("acme", "ann", "user")),
            key_line_for("bob", "sk-bob", &who("acme", "bob", "approver")),
            key_line_for("cat", "sk-cat", &who("acme", "cat", "admin")),
            key_line_for("dan", "sk-dan", &who("other", "dan", "user")),
            key_line("plain", "sk-plain"),
        ]
        .join("\n");
        let mut s = Server::new(KeyStore::parse(&text).unwrap(), Config::default(), Echo);
        s.try_enable_agent(&AgentConfig {
            roles: vec![
                ("user".into(), vec!["chat".into(), "notes.*".into()]),
                ("approver".into(), vec!["approve".into()]),
                (
                    "admin".into(),
                    vec!["chat".into(), "notes.*".into(), "approve".into()],
                ),
            ],
            apps: Arc::new(|| vec![Box::new(Notes)]),
            max_tokens: 64,
            state,
        })?;
        Ok(s)
    }

    fn body_of(t: &str) -> &str {
        t.split("\r\n\r\n").nth(1).unwrap_or("")
    }

    fn open_session(s: &Server<Echo>, key: &str) -> String {
        let (st, t) = call(s, "POST", "/v1/agent/sessions", Some(key), "", 0);
        assert_eq!(st, 200, "{t}");
        let v = json::parse(body_of(&t)).unwrap();
        let Some(Value::Arr(ev)) = v.get("events") else {
            panic!("{t}")
        };
        ev[0].str("session").expect("a session id").to_string()
    }

    #[test]
    fn a_session_can_be_closed_by_its_owner_and_a_person_has_a_limit() {
        let s = agent_server();
        let sid = open_session(&s, "sk-ann");
        let path = format!("/v1/agent/sessions/{sid}");
        // Not someone else's, not a made-up one, and only DELETE.
        assert_eq!(call(&s, "DELETE", &path, Some("sk-bob"), "", 0).0, 404);
        assert_eq!(
            call(
                &s,
                "DELETE",
                "/v1/agent/sessions/ses-nope",
                Some("sk-ann"),
                "",
                0
            )
            .0,
            404
        );
        assert_eq!(call(&s, "GET", &path, Some("sk-ann"), "", 0).0, 405);
        let (st, t) = call(&s, "DELETE", &path, Some("sk-ann"), "", 0);
        assert!(st == 200 && t.contains("closed"), "{t}");
        // It is gone, and closing again is "not found".
        assert_eq!(call(&s, "DELETE", &path, Some("sk-ann"), "", 0).0, 404);
        let msg = format!("{path}/messages");
        assert_eq!(
            call(&s, "POST", &msg, Some("sk-ann"), r#"{"text":"hi"}"#, 0).0,
            404
        );
        // A session with an approval waiting cannot be closed.
        let held = open_session(&s, "sk-ann");
        let msg = format!("/v1/agent/sessions/{held}/messages");
        let (st, _) = call(
            &s,
            "POST",
            &msg,
            Some("sk-ann"),
            r#"{"text":"/notes.delete"}"#,
            0,
        );
        assert_eq!(st, 200);
        let (st, t) = call(
            &s,
            "DELETE",
            &format!("/v1/agent/sessions/{held}"),
            Some("sk-ann"),
            "",
            0,
        );
        assert!(st == 400 && t.contains("approval pending"), "{st} {t}");
        // Ann has one open (held). Fill up to the limit, then the next is refused; another
        // person is not affected, and closing one makes room.
        let mut last = held.clone();
        for _ in 1..crate::agent::MAX_SESSIONS {
            last = open_session(&s, "sk-ann");
        }
        let (st, t) = call(&s, "POST", "/v1/agent/sessions", Some("sk-ann"), "", 0);
        assert!(
            st == 429 && t.contains("too many open sessions"),
            "{st} {t}"
        );
        let _ = open_session(&s, "sk-bob");
        assert_eq!(
            call(
                &s,
                "DELETE",
                &format!("/v1/agent/sessions/{last}"),
                Some("sk-ann"),
                "",
                0
            )
            .0,
            200
        );
        let _ = open_session(&s, "sk-ann");
    }

    #[test]
    fn the_agent_is_off_until_enabled_and_needs_a_key_with_an_identity() {
        let off = server(60);
        assert_eq!(
            call(&off, "POST", "/v1/agent/sessions", Some("sk-a"), "", 0).0,
            404
        );
        let s = agent_server();
        assert_eq!(call(&s, "POST", "/v1/agent/sessions", None, "", 0).0, 401);
        let (st, t) = call(&s, "POST", "/v1/agent/sessions", Some("sk-plain"), "", 0);
        assert!(st == 403 && t.contains("no identity"), "{t}");
        assert_eq!(
            call(&s, "GET", "/v1/agent/sessions", Some("sk-ann"), "", 0).0,
            405
        );
        assert_eq!(
            call(&s, "GET", "/v1/agent/nothing", Some("sk-ann"), "", 0).0,
            404
        );
    }

    #[test]
    fn a_person_opens_a_session_and_chats_through_the_governed_workspace() {
        let s = agent_server();
        let sid = open_session(&s, "sk-ann");
        let path = format!("/v1/agent/sessions/{sid}/messages");
        let (st, t) = call(
            &s,
            "POST",
            &path,
            Some("sk-ann"),
            r#"{"text":"one two"}"#,
            0,
        );
        assert_eq!(st, 200, "{t}");
        let v = json::parse(body_of(&t)).unwrap();
        let Some(Value::Arr(ev)) = v.get("events") else {
            panic!("{t}")
        };
        let last = ev.last().unwrap();
        assert_eq!(last.str("event"), Some("done"));
        assert_eq!(
            last.str("text"),
            Some("two one "),
            "the model answered through the bridge"
        );
        // The turn is in the history.
        let (st, t) = call(
            &s,
            "GET",
            &format!("/v1/agent/sessions/{sid}/history"),
            Some("sk-ann"),
            "",
            0,
        );
        assert!(
            st == 200 && t.contains("one two") && t.contains("two one"),
            "{t}"
        );
    }

    #[test]
    fn streaming_a_turn_sends_the_gateways_events_then_done() {
        let s = agent_server();
        let sid = open_session(&s, "sk-ann");
        let path = format!("/v1/agent/sessions/{sid}/messages");
        let (st, t) = call(
            &s,
            "POST",
            &path,
            Some("sk-ann"),
            r#"{"text":"a b","stream":true}"#,
            0,
        );
        assert_eq!(st, 200);
        assert!(
            t.contains("text/event-stream")
                && t.contains("\"event\":\"delta\"")
                && t.contains("\"event\":\"done\""),
            "{t}"
        );
        assert!(t.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn nobody_else_can_use_a_session_not_a_colleague_and_not_another_tenant() {
        let s = agent_server();
        let sid = open_session(&s, "sk-ann");
        let msg = format!("/v1/agent/sessions/{sid}/messages");
        let hist = format!("/v1/agent/sessions/{sid}/history");
        for who in ["sk-bob", "sk-cat", "sk-dan"] {
            assert_eq!(
                call(&s, "POST", &msg, Some(who), r#"{"text":"hi"}"#, 0).0,
                404,
                "{who} said"
            );
            assert_eq!(
                call(&s, "GET", &hist, Some(who), "", 0).0,
                404,
                "{who} read"
            );
        }
        assert_eq!(call(&s, "GET", &hist, Some("sk-ann"), "", 0).0, 200);
        // An id that is not plain never reaches the gateway.
        let (st, _) = call(
            &s,
            "POST",
            "/v1/agent/sessions/a%22b/messages",
            Some("sk-ann"),
            r#"{"text":"x"}"#,
            0,
        );
        assert_eq!(st, 404);
    }

    #[test]
    fn a_request_cannot_claim_another_identity() {
        let s = agent_server();
        let sid = open_session(&s, "sk-ann");
        let msg = format!("/v1/agent/sessions/{sid}/messages");
        // Claimed tenant, user and role in the body are ignored: the call still runs as ann.
        let claim = r#"{"text":"/notes.list","tenant":"other","user":"dan","role":"admin"}"#;
        let (st, t) = call(&s, "POST", &msg, Some("sk-ann"), claim, 0);
        assert!(st == 200 && t.contains("ran notes.list"), "{t}");
        // ann is not an approver, whatever the body says about her role.
        let (st, t) = call(
            &s,
            "POST",
            &msg,
            Some("sk-ann"),
            r#"{"text":"/notes.delete"}"#,
            0,
        );
        assert_eq!(st, 200, "{t}");
        let v = json::parse(body_of(&t)).unwrap();
        let Some(Value::Arr(ev)) = v.get("events") else {
            panic!("{t}")
        };
        assert_eq!(ev[0].str("event"), Some("approval"));
        let aid = ev[0].str("approval").unwrap().to_string();
        let path = format!("/v1/agent/approvals/{aid}/decision");
        let (st, t) = call(
            &s,
            "POST",
            &path,
            Some("sk-ann"),
            r#"{"approve":true,"role":"approver","approver":"bob"}"#,
            0,
        );
        assert_eq!(st, 403, "{t}");
    }

    /// One request to `/mcp`, with the session header when there is one.
    fn mcp(
        s: &Server<Echo>,
        method: &str,
        key: Option<&str>,
        sid: Option<&str>,
        body: &str,
    ) -> (u16, String) {
        let auth = key
            .map(|k| format!("Authorization: Bearer {k}\r\n"))
            .unwrap_or_default();
        let session = sid
            .map(|v| format!("Mcp-Session-Id: {v}\r\n"))
            .unwrap_or_default();
        let raw = format!(
            "{method} /mcp HTTP/1.1\r\n{auth}{session}Content-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let mut d = Duplex {
            input: Cursor::new(raw.into_bytes()),
            out: Vec::new(),
        };
        s.handle(&mut d, 0);
        let text = String::from_utf8(d.out).unwrap();
        let status = text
            .split(' ')
            .nth(1)
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        (status, text)
    }

    fn mcp_session(s: &Server<Echo>, key: &str) -> String {
        let (st, t) = mcp(
            s,
            "POST",
            Some(key),
            None,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#,
        );
        assert_eq!(st, 200, "{t}");
        t.lines()
            .find_map(|l| l.strip_prefix("Mcp-Session-Id: "))
            .expect("a session id header")
            .trim()
            .to_string()
    }

    #[test]
    fn an_mcp_client_lists_and_calls_the_governed_tools() {
        let s = agent_server();
        let sid = mcp_session(&s, "sk-ann");
        let (st, t) = mcp(
            &s,
            "POST",
            Some("sk-ann"),
            Some(&sid),
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        );
        assert_eq!(st, 202, "{t}");
        let (st, t) = mcp(
            &s,
            "POST",
            Some("sk-ann"),
            Some(&sid),
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
        );
        assert_eq!(st, 200, "{t}");
        let body = body_of(&t);
        assert!(
            body.contains("notes.list") && body.contains("notes.delete"),
            "{body}"
        );
        assert!(body.contains("\"destructiveHint\":true"), "{body}");
        let (st, t) = mcp(
            &s,
            "POST",
            Some("sk-ann"),
            Some(&sid),
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"notes.list","arguments":{}}}"#,
        );
        assert_eq!(st, 200, "{t}");
        assert!(
            body_of(&t).contains("ran notes.list") && body_of(&t).contains("\"isError\":false"),
            "{t}"
        );
    }

    #[test]
    fn an_mcp_call_that_needs_approval_is_held_until_a_different_person_decides() {
        let s = agent_server();
        let sid = mcp_session(&s, "sk-ann");
        let (st, t) = mcp(
            &s,
            "POST",
            Some("sk-ann"),
            Some(&sid),
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"notes.delete","arguments":{}}}"#,
        );
        assert_eq!(st, 200, "{t}");
        let v = json::parse(body_of(&t)).unwrap();
        let text = v
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(|c| match c {
                Value::Arr(a) => a.first(),
                _ => None,
            })
            .and_then(|c| c.str("text"))
            .unwrap_or("")
            .to_string();
        assert!(text.contains("Held for approval"), "{text}");
        let aid = text
            .split("approval id ")
            .nth(1)
            .and_then(|r| r.split(')').next())
            .expect("an approval id")
            .to_string();
        // The person who asked cannot approve it; someone else can, and then it runs.
        let path = format!("/v1/agent/approvals/{aid}/decision");
        let own = r#"{"approve":true,"role":"approver","approver":"ann"}"#;
        assert_eq!(call(&s, "POST", &path, Some("sk-ann"), own, 0).0, 403);
        let by_bob = r#"{"approve":true,"role":"approver","approver":"bob"}"#;
        let (st, t) = call(&s, "POST", &path, Some("sk-bob"), by_bob, 0);
        assert_eq!(st, 200, "{t}");
        assert!(t.contains("ran notes.delete"), "{t}");
    }

    #[test]
    fn mcp_needs_a_key_a_session_and_keeps_sessions_apart() {
        let s = agent_server();
        let init = r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#;
        assert_eq!(mcp(&s, "POST", None, None, init).0, 401);
        assert_eq!(mcp(&s, "POST", Some("sk-plain"), None, init).0, 403);
        assert_eq!(mcp(&s, "GET", Some("sk-ann"), None, "").0, 405);
        let ping = r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#;
        assert_eq!(
            mcp(&s, "POST", Some("sk-ann"), None, ping).0,
            400,
            "no session header"
        );
        let sid = mcp_session(&s, "sk-ann");
        assert_eq!(mcp(&s, "POST", Some("sk-ann"), Some(&sid), ping).0, 200);
        // Another person, and another tenant, cannot use ann's session.
        assert_eq!(mcp(&s, "POST", Some("sk-bob"), Some(&sid), ping).0, 404);
        assert_eq!(mcp(&s, "POST", Some("sk-dan"), Some(&sid), ping).0, 404);
        assert_eq!(mcp(&s, "POST", Some("sk-ann"), Some("a%22b"), ping).0, 404);
        // Bad JSON is a protocol error inside a 200, as JSON-RPC wants.
        let (st, t) = mcp(&s, "POST", Some("sk-ann"), Some(&sid), "{oops");
        assert!(st == 200 && body_of(&t).contains("-32700"), "{t}");
    }

    #[test]
    fn a_consequential_call_waits_for_a_different_person_with_the_approve_permission() {
        let s = agent_server();
        let sid = open_session(&s, "sk-ann");
        let msg = format!("/v1/agent/sessions/{sid}/messages");
        let (_, t) = call(
            &s,
            "POST",
            &msg,
            Some("sk-ann"),
            r#"{"text":"/notes.delete"}"#,
            0,
        );
        let v = json::parse(body_of(&t)).unwrap();
        let Some(Value::Arr(ev)) = v.get("events") else {
            panic!("{t}")
        };
        let aid = ev[0].str("approval").unwrap().to_string();
        let path = format!("/v1/agent/approvals/{aid}/decision");
        // Another tenant cannot even see it.
        assert_eq!(
            call(&s, "POST", &path, Some("sk-dan"), r#"{"approve":true}"#, 0).0,
            404
        );
        // A missing field is a plain 400.
        assert_eq!(call(&s, "POST", &path, Some("sk-bob"), r#"{}"#, 0).0, 400);
        // bob (approver, same tenant) decides: it runs.
        let (st, t) = call(&s, "POST", &path, Some("sk-bob"), r#"{"approve":true}"#, 0);
        assert!(st == 200 && t.contains("ran notes.delete"), "{t}");
        // Single use.
        assert_ne!(
            call(&s, "POST", &path, Some("sk-bob"), r#"{"approve":true}"#, 0).0,
            200
        );
    }

    #[test]
    fn nobody_approves_their_own_request_even_with_the_permission() {
        let s = agent_server();
        let sid = open_session(&s, "sk-cat"); // admin: may chat, call notes and approve
        let msg = format!("/v1/agent/sessions/{sid}/messages");
        let (_, t) = call(
            &s,
            "POST",
            &msg,
            Some("sk-cat"),
            r#"{"text":"/notes.delete"}"#,
            0,
        );
        let v = json::parse(body_of(&t)).unwrap();
        let Some(Value::Arr(ev)) = v.get("events") else {
            panic!("{t}")
        };
        let aid = ev[0]
            .str("approval")
            .expect("an approval was asked for")
            .to_string();
        let (st, t) = call(
            &s,
            "POST",
            &format!("/v1/agent/approvals/{aid}/decision"),
            Some("sk-cat"),
            r#"{"approve":true}"#,
            0,
        );
        assert_eq!(st, 403, "{t}");
    }

    #[test]
    fn a_failing_model_in_the_agent_gives_a_plain_error() {
        let s = agent_server();
        let sid = open_session(&s, "sk-ann");
        let (st, t) = call(
            &s,
            "POST",
            &format!("/v1/agent/sessions/{sid}/messages"),
            Some("sk-ann"),
            r#"{"text":"FAIL"}"#,
            0,
        );
        assert!(!t.contains("secret/path"), "{t}");
        assert!(
            st == 502 && t.contains("Bad Gateway") && t.contains("the model failed"),
            "{st} {t}"
        );
    }

    #[test]
    fn files_work_through_the_agent_with_tenants_apart_and_delete_needing_approval() {
        use crate::auth::{key_line_for, Identity};
        let root = std::env::temp_dir().join(format!("mouli-serve-e2e-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let who = |t: &str, u: &str, r: &str| Identity {
            tenant: t.into(),
            user: u.into(),
            role: r.into(),
        };
        let keys = [
            key_line_for("ann", "sk-ann", &who("acme", "ann", "user")),
            key_line_for("bob", "sk-bob", &who("acme", "bob", "approver")),
            key_line_for("dan", "sk-dan", &who("other", "dan", "user")),
        ]
        .join("\n");
        let mut s = Server::new(KeyStore::parse(&keys).unwrap(), Config::default(), Echo);
        let dir = root.clone();
        s.enable_agent(&AgentConfig {
            roles: vec![
                ("user".into(), vec!["chat".into(), "files.*".into()]),
                ("approver".into(), vec!["approve".into()]),
            ],
            apps: Arc::new(move || vec![Box::new(crate::tools::Files::new(&dir))]),
            max_tokens: 64,
            state: None,
        });
        let say = |key: &str, sid: &str, text: &str| {
            let body = json::obj(vec![("text", json::s(text))]).to_json();
            call(
                &s,
                "POST",
                &format!("/v1/agent/sessions/{sid}/messages"),
                Some(key),
                &body,
                0,
            )
        };
        let ann = open_session(&s, "sk-ann");
        let dan = open_session(&s, "sk-dan");
        let (st, t) = say(
            "sk-ann",
            &ann,
            "/files.write path=plan.txt text=\"launch on friday\"",
        );
        assert!(st == 200 && t.contains("wrote plan.txt (16 bytes)"), "{t}");
        let (_, t) = say("sk-ann", &ann, "/files.read path=plan.txt");
        assert!(t.contains("launch on friday"), "{t}");
        // Another tenant sees nothing, and cannot reach it by name or by a path trick.
        let (_, t) = say("sk-dan", &dan, "/files.list");
        assert!(t.contains("(no files)"), "{t}");
        let (st, t) = say("sk-dan", &dan, "/files.read path=plan.txt");
        assert_eq!(st, 404, "{t}");
        let (st, t) = say("sk-ann", &ann, "/files.read path=../other/x");
        assert_eq!(st, 400, "{t}");
        // Delete waits for another person; the file is still there until bob says yes.
        let (_, t) = say("sk-ann", &ann, "/files.delete path=plan.txt");
        let v = json::parse(body_of(&t)).unwrap();
        let Some(Value::Arr(ev)) = v.get("events") else {
            panic!("{t}")
        };
        assert_eq!(ev[0].str("event"), Some("approval"), "{t}");
        let aid = ev[0].str("approval").unwrap();
        assert!(say("sk-ann", &ann, "/files.read path=plan.txt")
            .1
            .contains("launch on friday"));
        let (st, t) = call(
            &s,
            "POST",
            &format!("/v1/agent/approvals/{aid}/decision"),
            Some("sk-bob"),
            r#"{"approve":true}"#,
            0,
        );
        assert!(st == 200 && t.contains("deleted plan.txt"), "{t}");
        assert_eq!(say("sk-ann", &ann, "/files.read path=plan.txt").0, 404);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_dropped_client_stops_the_generation() {
        struct Broken(usize);
        impl Write for Broken {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                if self.0 == 0 {
                    return Err(std::io::ErrorKind::BrokenPipe.into());
                }
                self.0 -= 1;
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let s = server(60);
        let chat = parse_chat(
            br#"{"stream":true,"messages":[{"role":"user","content":"a b c d e f"}]}"#,
            &Config::default(),
        )
        .unwrap();
        let req = http::Request {
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            headers: vec![("authorization".into(), "Bearer sk-a".into())],
            body: br#"{"stream":true,"messages":[{"role":"user","content":"a b c d e f"}]}"#
                .to_vec(),
        };
        assert!(chat.stream);
        // Allows the head and the role chunk, then breaks: the route returns without panicking.
        let _ = s.route(&mut Broken(4), &req, 0);
    }

    // ---- state that survives a restart ---------------------------------------------------

    fn state_dir(name: &str) -> std::path::PathBuf {
        let d =
            std::env::temp_dir().join(format!("mouli-serve-state-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn events_of(t: &str) -> Vec<Value> {
        let v = json::parse(body_of(t)).unwrap();
        let Some(Value::Arr(ev)) = v.get("events") else {
            panic!("{t}")
        };
        ev.clone()
    }

    fn audit_records(dir: &std::path::Path) -> Vec<mouli_interface::audit::AuditRecord> {
        std::fs::read_to_string(dir.join("audit.log"))
            .unwrap()
            .lines()
            .map(|l| mouli_interface::persist::parse_record(l).unwrap())
            .collect()
    }

    /// A first run: ann chats and asks for a delete; returns (session, approval).
    fn first_run(dir: &std::path::Path) -> (String, String) {
        let s = agent_server_at(Some(dir.to_path_buf())).unwrap();
        let sid = open_session(&s, "sk-ann");
        let msg = format!("/v1/agent/sessions/{sid}/messages");
        let (st, _) = call(&s, "POST", &msg, Some("sk-ann"), r#"{"text":"one two"}"#, 0);
        assert_eq!(st, 200);
        let (_, t) = call(
            &s,
            "POST",
            &msg,
            Some("sk-ann"),
            r#"{"text":"/notes.delete"}"#,
            0,
        );
        let aid = events_of(&t)[0].str("approval").unwrap().to_string();
        (sid, aid)
    }

    #[test]
    fn sessions_owners_approvals_and_the_audit_chain_survive_a_restart() {
        let dir = state_dir("restart");
        let (sid, aid) = first_run(&dir);
        let before = audit_records(&dir);
        assert!(
            mouli_interface::audit::AuditLog::from_records(before.clone())
                .verify()
                .is_ok()
        );

        // A new server over the same directory.
        let s = agent_server_at(Some(dir.clone())).unwrap();
        let hist = format!("/v1/agent/sessions/{sid}/history");
        let (st, t) = call(&s, "GET", &hist, Some("sk-ann"), "", 0);
        assert!(
            st == 200 && t.contains("one two") && t.contains("two one"),
            "{t}"
        );
        for other in ["sk-bob", "sk-cat", "sk-dan"] {
            assert_eq!(call(&s, "GET", &hist, Some(other), "", 0).0, 404, "{other}");
        }
        // The same person keeps chatting in the same session.
        let msg = format!("/v1/agent/sessions/{sid}/messages");
        let (st, _) = call(
            &s,
            "POST",
            &msg,
            Some("sk-ann"),
            r#"{"text":"three four"}"#,
            0,
        );
        assert_eq!(st, 200);
        // The approval is still pending and another person can decide it; a stranger cannot.
        let path = format!("/v1/agent/approvals/{aid}/decision");
        assert_eq!(
            call(&s, "POST", &path, Some("sk-dan"), r#"{"approve":true}"#, 0).0,
            404
        );
        let (st, t) = call(&s, "POST", &path, Some("sk-bob"), r#"{"approve":true}"#, 0);
        assert!(st == 200 && t.contains("ran notes.delete"), "{t}");
        // New ids do not collide with the saved ones.
        let fresh = open_session(&s, "sk-bob");
        assert_ne!(fresh, sid);
        assert!(fresh > sid, "{fresh} should come after {sid}");
        drop(s);

        let after = audit_records(&dir);
        assert!(after.len() > before.len(), "the chain grew");
        assert_eq!(
            &after[..before.len()],
            &before[..],
            "the old records are untouched"
        );
        assert!(mouli_interface::audit::AuditLog::from_records(after)
            .verify()
            .is_ok());

        // And a third start sees all of it, the decided approval gone.
        let s = agent_server_at(Some(dir.clone())).unwrap();
        let (st, t) = call(&s, "GET", &hist, Some("sk-ann"), "", 0);
        assert!(st == 200 && t.contains("three four"), "{t}");
        assert_ne!(
            call(&s, "POST", &path, Some("sk-bob"), r#"{"approve":true}"#, 0).0,
            200,
            "decided once, not again after a restart"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_state_files_are_private() {
        use std::os::unix::fs::PermissionsExt;
        let dir = state_dir("modes");
        first_run(&dir);
        let mode =
            |p: std::path::PathBuf| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(dir.clone()), 0o700);
        for f in ["audit.log", "pending.txt", "sessions.txt", "owners.txt"] {
            assert_eq!(mode(dir.join(f)), 0o600, "{f}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_changed_audit_record_stops_the_server_from_starting() {
        let dir = state_dir("tamper");
        first_run(&dir);
        let path = dir.join("audit.log");
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("\tok\t"));
        let tampered = text.replacen("\tok\t", "\tdenied\t", 1);
        std::fs::write(&path, &tampered).unwrap();
        let err = agent_server_at(Some(dir.clone()))
            .err()
            .expect("must refuse");
        assert!(err.contains("audit chain is broken at record"), "{err}");
        // Nothing was changed by the refusal.
        assert_eq!(std::fs::read_to_string(&path).unwrap(), tampered);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn damaged_state_files_stop_the_server_and_are_named() {
        type Case = (&'static str, fn(&str) -> String, &'static str);
        let cases: [Case; 6] = [
            (
                "sessions.txt",
                |t| t[..t.len() - 3].to_string(),
                "sessions.txt",
            ),
            ("sessions.txt", |_| "garbage\n".into(), "sessions.txt"),
            (
                "pending.txt",
                |_| "only\tthree\tfields\n".into(),
                "pending.txt line 1",
            ),
            ("owners.txt", |_| String::new(), "owners.txt"),
            ("audit.log", |t| format!("{t}1\t2\n"), "audit.log line"),
            ("owners.txt", |t| t.replace("ann", "bob"), "does not match"),
        ];
        for (i, (file, damage, expect)) in cases.iter().enumerate() {
            let dir = state_dir(&format!("corrupt{i}"));
            first_run(&dir);
            let path = dir.join(file);
            let text = std::fs::read_to_string(&path).unwrap();
            std::fs::write(&path, damage(&text)).unwrap();
            let err = agent_server_at(Some(dir.clone()))
                .err()
                .unwrap_or_else(|| panic!("case {i} started"));
            assert!(err.contains(expect), "case {i}: {err}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn a_huge_state_file_is_refused_not_read() {
        let dir = state_dir("huge");
        first_run(&dir);
        let big = vec![b'x'; (16 << 20) + 1];
        std::fs::write(dir.join("owners.txt"), big).unwrap();
        let err = agent_server_at(Some(dir.clone()))
            .err()
            .expect("must refuse");
        assert!(err.contains("limit"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn without_a_state_directory_nothing_is_written_or_kept() {
        let s = agent_server();
        let sid = open_session(&s, "sk-ann");
        let s2 = agent_server();
        assert_eq!(
            call(
                &s2,
                "GET",
                &format!("/v1/agent/sessions/{sid}/history"),
                Some("sk-ann"),
                "",
                0
            )
            .0,
            404
        );
    }

    fn unix() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
    }

    fn jobs_of(s: &Server<Echo>, key: &str) -> Vec<Value> {
        let (st, t) = call(s, "GET", "/v1/agent/jobs", Some(key), "", 0);
        assert_eq!(st, 200, "{t}");
        match json::parse(body_of(&t)).unwrap().get("jobs") {
            Some(Value::Arr(a)) => a.clone(),
            _ => panic!("{t}"),
        }
    }

    #[test]
    fn cors_is_off_until_an_origin_is_set_then_answers_preflights() {
        for bad in [
            "",
            "app.example.com",
            "https://a.example/",
            "https://a b",
            "ftp://x",
        ] {
            assert!(http::set_cors(bad).is_err(), "{bad}");
        }
        let s = server(100);
        let (st, t) = call(&s, "OPTIONS", "/v1/chat/completions", None, "", 0);
        assert_ne!(st, 204, "{t}");
        assert!(!t.contains("Access-Control"));
        http::set_cors("https://app.example.com").unwrap();
        assert!(http::set_cors("*").is_err(), "only once");
        let (st, t) = call(&s, "OPTIONS", "/v1/chat/completions", None, "", 0);
        assert_eq!(st, 204, "{t}");
        assert!(t.contains("Access-Control-Allow-Origin: https://app.example.com"));
        assert!(t.contains("Access-Control-Allow-Headers: Authorization, Content-Type"));
        let (st, t) = call(&s, "GET", "/v1/models", Some("sk-a"), "", 0);
        assert_eq!(st, 200);
        assert!(t.contains("Access-Control-Allow-Origin: https://app.example.com"));
        let (st, t) = call(&s, "OPTIONS", "/metrics", None, "", 0);
        assert_ne!(st, 204, "{t}");
    }

    #[test]
    fn embeddings_take_one_text_or_a_list_and_count_tokens() {
        let s = server(100);
        let url = "/v1/embeddings";
        let (st, t) = call(&s, "POST", url, Some("sk-a"), r#"{"input":"abc"}"#, 0);
        assert_eq!(st, 200, "{t}");
        assert!(t.contains(r#""object":"list""#) && t.contains(r#""index":0"#));
        assert!(t.contains(r#""embedding":[3,0.5]"#), "{t}");
        assert!(t.contains(r#""model":"tiny""#) && t.contains(r#""total_tokens":2"#));
        let body = r#"{"model":"other","input":["a","bcd"]}"#;
        let (st, t) = call(&s, "POST", url, Some("sk-a"), body, 0);
        assert_eq!(st, 200, "{t}");
        assert!(t.contains(r#""index":1"#) && t.contains(r#""embedding":[3,0.5]"#));
        assert!(t.contains(r#""total_tokens":4"#));
        for bad in [
            "{}",
            r#"{"input":""}"#,
            r#"{"input":[]}"#,
            r#"{"input":[1]}"#,
            r#"{"input":{"a":1}}"#,
            "not json",
        ] {
            assert_eq!(call(&s, "POST", url, Some("sk-a"), bad, 0).0, 400, "{bad}");
        }
        let (st, _) = call(
            &s,
            "POST",
            url,
            Some("sk-a"),
            r#"{"model":"nope","input":"a"}"#,
            0,
        );
        assert_eq!(st, 404);
        assert_eq!(call(&s, "POST", url, None, r#"{"input":"a"}"#, 0).0, 401);
        assert_eq!(call(&s, "GET", url, Some("sk-a"), "", 0).0, 405);
        let (st, t) = call(&s, "POST", url, Some("sk-a"), r#"{"input":"FAIL"}"#, 0);
        assert_eq!(st, 500);
        assert!(!t.contains("boom"));
    }

    #[test]
    fn a_daily_token_allowance_stops_a_key_and_resets_with_the_day() {
        let keys = KeyStore::parse(&format!(
            "{}\n{}\n",
            key_line("alice", "sk-a"),
            key_line("bob", "sk-b")
        ))
        .unwrap();
        let s = Server::new(
            keys,
            Config {
                daily_tokens: 10,
                per_minute: 1000,
                ..Config::default()
            },
            Echo,
        );
        let day = 7 * crate::usage::DAY;
        let ask = |key: &str, now: u64| {
            call(
                &s,
                "POST",
                "/v1/chat/completions",
                Some(key),
                r#"{"model":"tiny","messages":[{"role":"user","content":"a b c d e"}]}"#,
                now,
            )
        };
        // Each answer costs 3 prompt + 5 generated = 8 tokens: the second starts under the limit
        // (8 < 10) and finishes over it; the third is refused.
        assert_eq!(ask("sk-a", day + 100).0, 200);
        assert_eq!(ask("sk-a", day + 101).0, 200);
        let (st, t) = ask("sk-a", day + 102);
        assert_eq!(st, 429, "{t}");
        assert!(t.contains("quota_exceeded"), "{t}");
        assert!(t.to_ascii_lowercase().contains("retry-after: 86298"), "{t}");
        assert_eq!(
            ask("sk-b", day + 102).0,
            200,
            "another key is not held back"
        );
        let (st, u) = call(&s, "GET", "/v1/usage", Some("sk-a"), "", day + 103);
        assert_eq!(st, 200, "{u}");
        assert!(
            u.contains("\"tokens_today\":16") && u.contains("\"daily_limit\":10"),
            "{u}"
        );
        assert_eq!(call(&s, "GET", "/v1/usage", None, "", day).0, 401);
        assert_eq!(ask("sk-a", day + crate::usage::DAY + 5).0, 200, "next day");
        let (_, m) = call(&s, "GET", "/metrics", Some("sk-a"), "", day + 104);
        assert!(m.contains("mouli_quota_refused_total 1"), "{m}");
    }

    #[test]
    fn a_revoked_or_expired_key_stops_working_without_a_restart() {
        let dir = std::env::temp_dir().join(format!("mouli-keys-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("keys.txt");
        let both = format!(
            "{}\n{}\n",
            key_line("alice", "sk-a"),
            key_line("bob", "sk-b")
        );
        std::fs::write(&file, &both).unwrap();
        let mut s = Server::new(KeyStore::parse(&both).unwrap(), Config::default(), Echo);
        s.watch_keys_every(file.clone(), std::time::Duration::ZERO);
        assert_eq!(call(&s, "GET", "/v1/models", Some("sk-a"), "", 0).0, 200);
        assert_eq!(call(&s, "GET", "/v1/models", Some("sk-b"), "", 0).0, 200);
        // Revoke alice: the file changes; the next request sees it.
        std::thread::sleep(std::time::Duration::from_millis(30));
        std::fs::write(&file, format!("{}\n", key_line("bob", "sk-b"))).unwrap();
        assert_eq!(call(&s, "GET", "/v1/models", Some("sk-a"), "", 0).0, 401);
        assert_eq!(call(&s, "GET", "/v1/models", Some("sk-b"), "", 0).0, 200);
        // A damaged file changes nothing: bob still works.
        std::thread::sleep(std::time::Duration::from_millis(30));
        std::fs::write(&file, "this is not a key file\n").unwrap();
        assert_eq!(call(&s, "GET", "/v1/models", Some("sk-b"), "", 0).0, 200);
        // An expiry: valid before the time, refused from it.
        std::thread::sleep(std::time::Duration::from_millis(30));
        std::fs::write(
            &file,
            format!(
                "{}\n",
                crate::auth::with_expiry(&key_line("bob", "sk-b"), 1000)
            ),
        )
        .unwrap();
        assert_eq!(call(&s, "GET", "/v1/models", Some("sk-b"), "", 999).0, 200);
        assert_eq!(call(&s, "GET", "/v1/models", Some("sk-b"), "", 1000).0, 401);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Sends a raw request with one extra header line and returns the whole answer.
    fn call_with_header(s: &Server<Echo>, path: &str, header: &str) -> String {
        let raw = format!("GET {path} HTTP/1.1\r\n{header}\r\nContent-Length: 0\r\n\r\n");
        let mut d = Duplex {
            input: Cursor::new(raw.into_bytes()),
            out: Vec::new(),
        };
        s.handle(&mut d, 5);
        String::from_utf8(d.out).unwrap()
    }

    fn id_of(answer: &str) -> String {
        answer
            .lines()
            .find_map(|l| l.strip_prefix("X-Request-Id: "))
            .unwrap_or_default()
            .to_string()
    }

    #[test]
    fn every_answer_carries_a_request_id_and_the_log_has_the_same_one() {
        let mut s = server(60);
        let path = std::env::temp_dir().join(format!("mouli-reqid-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&path);
        s.set_log(&path).unwrap();
        // Made by the server: present on a success and on an error, and different each time.
        let (_, a) = call(&s, "GET", "/health", None, "", 7);
        let (st, b) = call(&s, "GET", "/v1/models", None, "", 7);
        assert_eq!(st, 401);
        let (ia, ib) = (id_of(&a), id_of(&b));
        assert!(
            ia.starts_with("req-") && ib.starts_with("req-") && ia != ib,
            "{ia} {ib}"
        );
        // A plain id from the client is kept; one that is not is replaced.
        let kept = call_with_header(&s, "/health", "X-Request-Id: client-123.abc_9");
        assert_eq!(id_of(&kept), "client-123.abc_9");
        for bad in [
            "X-Request-Id: has space",
            &format!("X-Request-Id: {}", "x".repeat(65)),
            "X-Request-Id: a<b>",
        ] {
            let got = id_of(&call_with_header(&s, "/health", bad));
            assert!(got.starts_with("req-"), "{bad} -> {got}");
        }
        // The log line names the same id the client was given.
        let log = std::fs::read_to_string(&path).unwrap();
        let rows: Vec<Value> = log.lines().map(|l| json::parse(l).unwrap()).collect();
        assert_eq!(rows[0].str("id"), Some(ia.as_str()));
        assert_eq!(rows[1].str("id"), Some(ib.as_str()));
        assert_eq!(rows[2].str("id"), Some("client-123.abc_9"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn the_request_log_names_the_key_and_the_status_but_never_the_content() {
        let path = std::env::temp_dir().join(format!("mouli-log-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut s = server(60);
        s.set_log(&path).unwrap();
        let body = r#"{"model":"tiny","messages":[{"role":"user","content":"SECRET-WORDS"}]}"#;
        call(&s, "POST", "/v1/chat/completions", Some("sk-a"), body, 100);
        call(&s, "GET", "/v1/models", Some("wrong"), "", 101);
        call(&s, "GET", "/nope", None, "", 102);
        let log = std::fs::read_to_string(&path).unwrap();
        let rows: Vec<Value> = log.lines().map(|l| json::parse(l).unwrap()).collect();
        assert_eq!(rows.len(), 3, "{log}");
        assert_eq!(rows[0].str("key"), Some("alice"));
        assert_eq!(rows[0].str("path"), Some("/v1/chat/completions"));
        assert!(
            matches!(rows[0].get("status"), Some(Value::Num(n)) if *n == 200.0),
            "{log}"
        );
        assert!(matches!(rows[1].get("key"), Some(Value::Null)));
        assert!(matches!(rows[1].get("status"), Some(Value::Num(n)) if *n == 401.0));
        assert!(matches!(rows[2].get("status"), Some(Value::Num(n)) if *n == 404.0));
        assert!(
            !log.contains("SECRET-WORDS") && !log.contains("sk-a"),
            "{log}"
        );
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn an_agent_session_that_repeats_one_call_is_stopped_but_chat_is_not() {
        let s = agent_server();
        let sid = open_session(&s, "sk-ann");
        let path = format!("/v1/agent/sessions/{sid}/messages");
        let say = |text: &str| {
            call(
                &s,
                "POST",
                &path,
                Some("sk-ann"),
                &format!(r#"{{"text":"{text}"}}"#),
                0,
            )
            .0
        };
        for _ in 0..8 {
            assert_eq!(say("say hello"), 200, "repeating chat is fine");
        }
        let mut codes = Vec::new();
        for _ in 0..6 {
            codes.push(say("/files.list"));
        }
        assert_eq!(codes[3], codes[0], "warned calls still go through");
        assert_eq!(codes[4], 429, "{codes:?}");
        assert_eq!(codes[5], 429);
        assert_ne!(
            say("/files.read x"),
            429,
            "a different call is allowed again"
        );
    }

    #[test]
    fn fit_needs_a_key_and_is_absent_until_set() {
        let mut s = server(60);
        assert_eq!(call(&s, "GET", "/v1/fit", Some("sk-a"), "", 0).0, 404);
        s.set_fit(Arc::new(|| r#"{"object":"list","data":[]}"#.to_string()));
        assert_eq!(call(&s, "GET", "/v1/fit", None, "", 0).0, 401);
        let (st, t) = call(&s, "GET", "/v1/fit", Some("sk-a"), "", 0);
        assert_eq!(st, 200, "{t}");
        assert!(t.contains("\"object\":\"list\""), "{t}");
        assert_eq!(call(&s, "POST", "/v1/fit", Some("sk-a"), "{}", 0).0, 405);
    }

    #[test]
    fn jobs_are_private_checked_limited_and_removable() {
        let s = agent_server();
        let make = |key: &str, body: &str| call(&s, "POST", "/v1/agent/jobs", Some(key), body, 0);
        let (st, t) = make("sk-ann", r#"{"text":"say hello","every_seconds":3600}"#);
        assert_eq!(st, 201, "{t}");
        // Nobody else sees it, and nobody else can remove it.
        assert!(jobs_of(&s, "sk-bob").is_empty());
        assert!(jobs_of(&s, "sk-dan").is_empty());
        let id = match json::parse(body_of(&t)).unwrap().get("id") {
            Some(Value::Num(n)) => *n as u64,
            _ => panic!("{t}"),
        };
        let path = format!("/v1/agent/jobs/{id}");
        assert_eq!(call(&s, "DELETE", &path, Some("sk-dan"), "", 0).0, 404);
        assert_eq!(call(&s, "DELETE", &path, Some("sk-bob"), "", 0).0, 404);
        assert_eq!(jobs_of(&s, "sk-ann").len(), 1);
        // Bad requests.
        for bad in [
            r#"{"every_seconds":3600}"#,
            r#"{"text":"x"}"#,
            r#"{"text":"x","every_seconds":3600,"daily_at":"09:00"}"#,
            r#"{"text":"x","daily_at":"25:00"}"#,
            r#"{"text":"x","daily_at":"nine"}"#,
            r#"{"text":"x","at":1}"#,
            r#"{"text":"x","every_seconds":-5}"#,
            "not json",
        ] {
            let (st, t) = make("sk-ann", bad);
            assert!(st == 400 || st == 429, "{bad}: {st} {t}");
            assert_eq!(jobs_of(&s, "sk-ann").len(), 1, "{bad} must add nothing");
        }
        // Too fast is refused with the limit status.
        assert_eq!(make("sk-ann", r#"{"text":"x","every_seconds":5}"#).0, 429);
        // Ten per person.
        for _ in 1..crate::jobs::MAX_PER_USER {
            assert_eq!(make("sk-ann", r#"{"text":"x","daily_at":"09:00"}"#).0, 201);
        }
        assert_eq!(make("sk-ann", r#"{"text":"x","daily_at":"09:00"}"#).0, 429);
        // Another person is not held back by ann's count.
        assert_eq!(make("sk-bob", r#"{"text":"x","daily_at":"09:00"}"#).0, 201);
        assert_eq!(call(&s, "DELETE", &path, Some("sk-ann"), "", 0).0, 200);
        assert_eq!(call(&s, "DELETE", &path, Some("sk-ann"), "", 0).0, 404);
        assert_eq!(call(&s, "GET", "/v1/agent/jobs", None, "", 0).0, 401);
    }

    #[test]
    fn a_due_job_runs_as_its_owner_and_keeps_the_rules() {
        let s = agent_server();
        let at = unix() + 2;
        let chat = format!(r#"{{"text":"say hello","at":{at}}}"#);
        let held = format!(r#"{{"text":"/notes.delete","at":{at}}}"#);
        assert_eq!(
            call(&s, "POST", "/v1/agent/jobs", Some("sk-ann"), &chat, 0).0,
            201
        );
        assert_eq!(
            call(&s, "POST", "/v1/agent/jobs", Some("sk-ann"), &held, 0).0,
            201
        );
        let mut done = Vec::new();
        for _ in 0..40 {
            std::thread::sleep(std::time::Duration::from_millis(250));
            done = jobs_of(&s, "sk-ann");
            if done
                .iter()
                .all(|j| j.str("status").is_some_and(|s| !s.is_empty()))
            {
                break;
            }
        }
        assert_eq!(done.len(), 2);
        assert_eq!(done[0].str("status"), Some("ok"), "{done:?}");
        assert!(!done[0].str("result").unwrap_or("").is_empty());
        // A consequential action waits for someone else; the job does not count it as a failure.
        assert_eq!(
            done[1].str("status"),
            Some("waiting for approval"),
            "{done:?}"
        );
        assert!(done[1].str("result").unwrap_or("").contains("apr-"));
        // Bob (not the job's owner) sees none of it.
        assert!(jobs_of(&s, "sk-bob").is_empty());
    }

    #[test]
    fn jobs_survive_a_restart() {
        let dir = std::env::temp_dir().join(format!("mouli-serve-jobs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        {
            let s = agent_server_at(Some(dir.clone())).unwrap();
            let b = r#"{"text":"weekly\tsummary","daily_at":"09:30","utc_offset_minutes":330}"#;
            assert_eq!(
                call(&s, "POST", "/v1/agent/jobs", Some("sk-ann"), b, 0).0,
                201
            );
            // Saving happens on the agent thread; wait for the file.
            for _ in 0..40 {
                if std::fs::read_to_string(dir.join("jobs.txt"))
                    .is_ok_and(|t| t.contains("summary"))
                {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        }
        let s = agent_server_at(Some(dir.clone())).unwrap();
        let jobs = jobs_of(&s, "sk-ann");
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].str("text"), Some("weekly\tsummary"));
        assert_eq!(
            jobs[0].str("schedule"),
            Some("daily at 09:30 (UTC+330 min)")
        );
        assert!(jobs_of(&s, "sk-bob").is_empty());
        // The next job gets a new number, not the old one again.
        let (_, t) = call(
            &s,
            "POST",
            "/v1/agent/jobs",
            Some("sk-ann"),
            r#"{"text":"b","daily_at":"10:00"}"#,
            0,
        );
        assert!(t.contains(r#""id":2"#), "{t}");
        let mode = std::fs::metadata(dir.join("jobs.txt"))
            .unwrap()
            .permissions();
        assert_eq!(
            std::os::unix::fs::PermissionsExt::mode(&mode) & 0o777,
            0o600
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    const WEATHER: &str = r#""tools":[{"type":"function","function":{"name":"get_weather","description":"Weather.","parameters":{"type":"object"}}}]"#;

    fn post(s: &Server<Echo>, body: &str) -> (u16, String) {
        call(s, "POST", "/v1/chat/completions", Some("sk-a"), body, 0)
    }

    #[test]
    fn stop_strings_end_the_answer_streaming_or_not() {
        let s = server(60);
        let body = r#"{"stop":["STOP"],"messages":[{"role":"user","content":"a b STOP c"}]}"#;
        let (st, t) = post(&s, body);
        assert_eq!(st, 200, "{t}");
        assert!(
            t.contains(r#""content":"c ""#) && !t.contains("STOP"),
            "{t}"
        );
        assert!(t.contains(r#""finish_reason":"stop""#), "{t}");
        let streamed = body.replacen('{', r#"{"stream":true,"#, 1);
        let (st, t2) = post(&s, &streamed);
        assert_eq!(st, 200, "{t2}");
        assert!(
            !t2.contains("STOP") && t2.contains(r#""content":"c ""#),
            "{t2}"
        );
        assert!(
            t2.contains(r#""finish_reason":"stop""#) && t2.contains("[DONE]"),
            "{t2}"
        );
    }

    #[test]
    fn a_function_call_in_the_answer_becomes_tool_calls() {
        let s = server(60);
        let call_text = r#"{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Pune\"}}"#;
        let body =
            format!(r#"{{{WEATHER},"messages":[{{"role":"user","content":"{call_text}"}}]}}"#);
        let (st, t) = post(&s, &body);
        assert_eq!(st, 200, "{t}");
        let v = json::parse(t.split("\r\n\r\n").nth(1).unwrap_or("")).unwrap();
        let Some(Value::Arr(c)) = v.get("choices") else {
            panic!("{t}")
        };
        assert_eq!(c[0].str("finish_reason"), Some("tool_calls"), "{t}");
        let m = c[0].get("message").unwrap();
        assert!(matches!(m.get("content"), Some(Value::Null)));
        let Some(Value::Arr(calls)) = m.get("tool_calls") else {
            panic!("{t}")
        };
        assert_eq!(calls[0].str("type"), Some("function"));
        let f = calls[0].get("function").unwrap();
        assert_eq!(f.str("name"), Some("get_weather"));
        assert_eq!(f.str("arguments"), Some(r#"{"city":"Pune"}"#));
        // The same, streamed: the call comes as one delta.
        let (_, t) = post(&s, &body.replacen('{', r#"{"stream":true,"#, 1));
        assert!(
            t.contains(r#""tool_calls":[{"index":0"#)
                && t.contains(r#""finish_reason":"tool_calls""#),
            "{t}"
        );
        // With tool_choice none the same words are just an answer.
        let (_, t) = post(&s, &body.replacen('{', r#"{"tool_choice":"none","#, 1));
        assert!(
            t.contains(r#""finish_reason":"stop""#) && !t.contains("tool_calls"),
            "{t}"
        );
        // A function that was not offered is not a call.
        let other =
            body.replace("get_weather", "get_stocks")
                .replacen("get_stocks", "get_weather", 1);
        let (_, t) = post(&s, &other);
        assert!(t.contains(r#""finish_reason":"stop""#), "{t}");
    }

    #[test]
    fn tool_results_parts_json_mode_and_unsupported_options() {
        let cfg = Config::default();
        let b = format!(
            r#"{{{WEATHER},"response_format":{{"type":"json_object"}},"messages":[
            {{"role":"system","content":[{{"type":"text","text":"Be brief."}}]}},
            {{"role":"user","content":"Weather in Pune?"}},
            {{"role":"assistant","content":null,"tool_calls":[{{"id":"c1","type":"function","function":{{"name":"get_weather","arguments":"{{\"city\":\"Pune\"}}"}}}}]}},
            {{"role":"tool","tool_call_id":"c1","content":"31 C"}}]}}"#
        );
        let (req, extras) = parse_chat_ext(b.as_bytes(), &cfg).unwrap();
        assert!(req.json);
        assert_eq!(req.messages.len(), 4);
        assert!(extras.calls_possible());
        let (role, sys) = &req.messages[0];
        assert!(
            matches!(role, Role::System)
                && sys.contains("get_weather")
                && sys.contains("JSON object")
                && sys.contains("Be brief."),
            "{sys}"
        );
        assert!(req.messages[2].1.contains("get_weather") && req.messages[2].1.contains("Pune"));
        assert!(matches!(req.messages[3].0, Role::User) && req.messages[3].1.contains("31 C"));
        for (bad, why) in [
            (r#"{"n":2,"messages":[{"role":"user","content":"x"}]}"#, "n"),
            (
                r#"{"presence_penalty":0.5,"messages":[{"role":"user","content":"x"}]}"#,
                "presence_penalty",
            ),
            (
                r#"{"response_format":{"type":"json_schema"},"messages":[{"role":"user","content":"x"}]}"#,
                "response_format",
            ),
            (r#"{"messages":[{"role":"user"}]}"#, "content"),
            (
                r#"{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}"#,
                "text",
            ),
        ] {
            let e = parse_chat_ext(bad.as_bytes(), &cfg).unwrap_err();
            assert!(e.contains(why), "{bad}: {e}");
        }
        // Zero penalties and n = 1 are what clients send by default.
        let ok = r#"{"n":1,"frequency_penalty":0,"presence_penalty":0,"user":"u","messages":[{"role":"user","content":"x"}]}"#;
        assert!(parse_chat_ext(ok.as_bytes(), &cfg).is_ok());
    }

    #[test]
    fn streaming_can_end_with_a_usage_chunk() {
        let s = server(60);
        let body = r#"{"stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"a b"}]}"#;
        let (st, t) = post(&s, body);
        assert_eq!(st, 200, "{t}");
        assert!(
            t.contains(r#""choices":[]"#) && t.contains(r#""total_tokens":"#),
            "{t}"
        );
        let (_, t) = post(
            &s,
            r#"{"stream":true,"messages":[{"role":"user","content":"a b"}]}"#,
        );
        assert!(!t.contains("total_tokens"), "{t}");
    }

    #[test]
    fn one_model_can_be_asked_for_by_name() {
        let s = server(60);
        let (st, t) = call(&s, "GET", "/v1/models/tiny", Some("sk-a"), "", 0);
        assert_eq!(st, 200, "{t}");
        assert!(t.contains(r#""id":"tiny""#));
        assert_eq!(
            call(&s, "GET", "/v1/models/nope", Some("sk-a"), "", 0).0,
            404
        );
        assert_eq!(call(&s, "GET", "/v1/models/tiny", None, "", 0).0, 401);
    }

    #[test]
    fn the_chat_page_is_served_without_a_key_and_can_be_turned_off() {
        let s = server(60);
        let (st, t) = call(&s, "GET", "/", None, "", 0);
        assert_eq!(st, 200, "{t}");
        assert!(
            t.contains("Content-Type: text/html")
                && t.contains("Content-Security-Policy: default-src 'none'"),
            "{t}"
        );
        assert!(t.contains("<title>MOULI</title>"));
        assert_eq!(call(&s, "POST", "/", None, "", 0).0, 405);
        let keys = KeyStore::parse(&format!("{}\n", key_line("alice", "sk-a"))).unwrap();
        let off = Server::new(
            keys,
            Config {
                ui: false,
                ..Config::default()
            },
            Echo,
        );
        assert_eq!(call(&off, "GET", "/", None, "", 0).0, 404);
    }

    #[test]
    fn the_model_list_and_metrics_do_not_wait_for_an_answer_in_progress() {
        let keys = KeyStore::parse("").unwrap();
        let mut s = Server::new(keys, Config::default(), Echo);
        s.allow_without_key();
        // Hold the backend as a long generation would.
        let _busy = s.backend.lock().unwrap();
        let (st, t) = call(&s, "GET", "/v1/models", None, "", 0);
        assert_eq!(st, 200, "{t}");
        assert_eq!(call(&s, "GET", "/metrics", None, "", 0).0, 200);
    }

    #[test]
    fn without_keys_a_local_server_lets_anyone_in_as_local() {
        let keys = KeyStore::parse("").unwrap();
        let mut s = Server::new(keys, Config::default(), Echo);
        assert_eq!(call(&s, "GET", "/v1/models", None, "", 0).0, 401);
        s.allow_without_key();
        assert_eq!(call(&s, "GET", "/v1/models", None, "", 0).0, 200);
        assert_eq!(
            call(&s, "GET", "/v1/models", Some("sk-anything"), "", 0).0,
            200
        );
        let (st, t) = call(&s, "POST", "/v1/chat/completions", None, CHAT, 0);
        assert_eq!(st, 200, "{t}");
        let (_, u) = call(&s, "GET", "/v1/usage", None, "", 0);
        assert!(u.contains("tokens_today"), "{u}");
    }

    #[test]
    fn a_plain_completion_continues_the_prompt_without_roles() {
        let s = server(100);
        let body = r#"{"prompt":"one two three","max_tokens":5,"stop":["two"]}"#;
        let (st, t) = call(&s, "POST", "/v1/completions", Some("sk-a"), body, 0);
        assert_eq!(st, 200, "{t}");
        let v = json::parse(t.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(v.str("object"), Some("text_completion"));
        assert!(v.str("id").unwrap().starts_with("cmpl-"));
        let Some(Value::Arr(c)) = v.get("choices") else {
            panic!("{t}")
        };
        assert_eq!(c[0].str("text"), Some("three "));
        assert_eq!(c[0].str("finish_reason"), Some("stop"));
        assert!(c[0].get("message").is_none());
        // The prompt may be given as an array of one string.
        let (st, _) = call(
            &s,
            "POST",
            "/v1/completions",
            Some("sk-a"),
            r#"{"prompt":["a b"]}"#,
            0,
        );
        assert_eq!(st, 200);
    }

    #[test]
    fn a_streamed_completion_sends_text_pieces() {
        let s = server(100);
        let body = r#"{"prompt":"x y","stream":true}"#;
        let (st, t) = call(&s, "POST", "/v1/completions", Some("sk-a"), body, 0);
        assert_eq!(st, 200, "{t}");
        assert!(t.contains(r#""text":"y ""#), "{t}");
        assert!(t.contains("text_completion"), "{t}");
        assert!(!t.contains("\"delta\"") && !t.contains("\"role\""), "{t}");
        assert!(t.trim_end().ends_with("data: [DONE]"), "{t}");
    }

    #[test]
    fn a_completion_needs_a_text_prompt_and_a_key() {
        let s = server(100);
        for b in [
            r#"{}"#,
            r#"{"prompt":""}"#,
            r#"{"prompt":5}"#,
            r#"{"prompt":["a","b"]}"#,
            r#"{"prompt":"a","temperature":9}"#,
        ] {
            let (st, t) = call(&s, "POST", "/v1/completions", Some("sk-a"), b, 0);
            assert_eq!(st, 400, "{b} {t}");
        }
        assert_eq!(call(&s, "POST", "/v1/completions", None, "{}", 0).0, 401);
        assert_eq!(
            call(&s, "GET", "/v1/completions", Some("sk-a"), "", 0).0,
            405
        );
    }
}
