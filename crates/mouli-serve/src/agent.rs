//! The agent endpoints: the governed gateway (`mouli_systems::gateway`) behind HTTP.
//!
//! Everything a request does goes through [`mouli_interface::Workspace`], so policy, approvals,
//! data washing and audit apply as they do for any other caller. What this module adds is the
//! part the gateway leaves open: **who is asking**. The tenant, user and role come from the API
//! key (see [`crate::auth::Identity`]); nothing in a request body can change them. A session
//! belongs to the key that opened it, and anyone else, in the same tenant or not, is told it
//! does not exist.
//!
//! | Request | Does |
//! |---|---|
//! | `POST /v1/agent/sessions` | opens a session for the key's person |
//! | `POST /v1/agent/sessions/{id}/messages` `{"text":"..","stream":false}` | a chat turn or a `/capability` call |
//! | `GET /v1/agent/sessions/{id}/history` | the conversation |
//! | `POST /v1/agent/approvals/{id}/decision` `{"approve":true}` | the key's person decides an approval |
//!
//! The answer is the gateway's events: `{"events":[...]}`, or the same events as server-sent
//! events with `"stream":true`. A refused request answers with the matching HTTP status and the
//! gateway's error event as the body.
//!
//! The workspace is not `Send` (an application need not be), so it lives on one thread of its
//! own, and requests reach it through a channel. Requests are therefore handled one at a time.

use crate::api::{Backend, ChatRequest, Role};
use crate::auth::Identity;
use crate::gate::Gate;
use crate::http::{self, Request};
use crate::jobs::{Jobs, Outcome, MAX_RESULT};
use crate::store::{Owners, Store};
use mouli_agentic::jobs::schedule::Schedule;
use mouli_interface::capability::Application;
use mouli_interface::routing::{ModelEntry, Route};
use mouli_interface::workflow::Limits;
use mouli_interface::{Permissions, Policy, Workspace};
use mouli_systems::gateway::gateway::{Backend as GatewayBackend, Gateway};
use mouli_systems::gateway::json::{self, Value};
use std::io::Write;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// How long to wait for the next event before giving up on a request.
const EVENT_WAIT: Duration = Duration::from_secs(600);

/// What the agent runs with.
#[derive(Clone)]
pub struct AgentConfig {
    /// Roles and what each may do: `(role, permissions)`. `chat` lets a person talk to the
    /// model, `approve` lets them decide approvals, and `name.*` or `name.capability` allow
    /// application capabilities.
    pub roles: Vec<(String, Vec<String>)>,
    /// Builds the applications (tools) the agent may call. None are built in.
    pub apps: Arc<dyn Fn() -> Vec<Box<dyn Application>> + Send + Sync>,
    /// Longest answer the model is asked for in a chat turn.
    pub max_tokens: usize,
    /// Where to keep sessions, owners, held approvals and the audit chain so they survive a
    /// restart. `None` keeps everything in memory only.
    pub state: Option<PathBuf>,
}

impl Default for AgentConfig {
    fn default() -> Self {
        let own =
            |r: &str, p: &[&str]| (r.to_string(), p.iter().map(|x| (*x).to_string()).collect());
        AgentConfig {
            roles: vec![
                own("user", &["chat"]),
                own("approver", &["approve"]),
                own("admin", &["chat", "approve"]),
            ],
            apps: Arc::new(Vec::new),
            max_tokens: 512,
            state: None,
        }
    }
}

/// Lets the gateway use the server's model backend.
struct Bridge<B: Backend> {
    shared: Arc<Mutex<B>>,
    gate: Arc<Gate>,
    max_tokens: usize,
}

impl<B: Backend> GatewayBackend for Bridge<B> {
    fn complete(
        &mut self,
        route: &Route,
        history: &[(String, String)],
        prompt: &str,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<String, String> {
        let mut messages: Vec<(Role, String)> = history
            .iter()
            .filter_map(|(r, t)| match r.as_str() {
                "system" => Some((Role::System, t.clone())),
                "user" => Some((Role::User, t.clone())),
                "assistant" => Some((Role::Assistant, t.clone())),
                _ => None,
            })
            .collect();
        messages.push((Role::User, prompt.to_string()));
        let req = ChatRequest {
            model: Some(route.model.clone()),
            messages,
            max_tokens: self.max_tokens,
            temperature: 0.7,
            top_p: 1.0,
            seed: 0,
            stream: true,
            json: false,
        };
        // The agent waits its turn like any other client.
        let _turn = self
            .gate
            .enter("agent")
            .map_err(|_| "the model is busy".to_string())?;
        let mut backend = self
            .shared
            .lock()
            .map_err(|_| "the model is unavailable".to_string())?;
        let mut full = String::new();
        backend
            .chat(&req, &route.model, &mut |piece| {
                full.push_str(piece);
                on_delta(piece);
                true
            })
            .map_err(|e| {
                eprintln!("mouli-serve: agent generation failed: {e}");
                "the model failed".to_string()
            })?;
        Ok(full)
    }
}

/// What the agent thread is told.
enum Msg {
    /// A line for the gateway.
    Line(Job),
    /// The job table changed: write it to disk.
    SaveJobs,
}

struct Job {
    line: String,
    out: Sender<String>,
    /// Set for `open`: who the new session will belong to.
    owner: Option<(String, String)>,
}

/// Most sessions one person may have open at once.
pub const MAX_SESSIONS: usize = 32;

/// The running agent: a thread that owns the gateway, and the record of who owns which session.
pub struct Agent {
    pub(crate) guards: crate::guard::Guards,
    tx: Mutex<Sender<Msg>>,
    owners: Arc<Mutex<Owners>>,
    jobs: Arc<Mutex<Jobs>>,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Session and approval ids in a path: plain characters only, so they can never alter a request.
pub(crate) fn plain_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
}

fn status_for(kind: &str) -> u16 {
    match kind {
        "invalid" | "protocol" => 400,
        "denied" => 403,
        "not_found" => 404,
        "conflict" | "state" => 409,
        "limit" => 429,
        "model" => 502,
        _ => 500,
    }
}

fn error_line(kind: &str, message: &str) -> String {
    json::obj(vec![
        ("event", json::s("error")),
        ("kind", json::s(kind)),
        ("message", json::s(message)),
    ])
    .to_json()
}

impl Agent {
    /// Starts the gateway thread. `models` are the names the backend can serve; each becomes a
    /// local text model in the workspace's routing table. With `cfg.state` set, the saved state
    /// is loaded first and saved again after every request.
    ///
    /// # Errors
    /// A message when the saved state cannot be read, is damaged or is inconsistent (including a
    /// broken audit chain). Nothing is started and nothing on disk is changed.
    pub fn start<B: Backend + 'static>(
        shared: Arc<Mutex<B>>,
        gate: Arc<Gate>,
        models: &[String],
        cfg: &AgentConfig,
    ) -> Result<Agent, String> {
        let (tx, rx) = mpsc::channel::<Msg>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let owners: Arc<Mutex<Owners>> = Arc::new(Mutex::new(Owners::new()));
        let jobs: Arc<Mutex<Jobs>> = Arc::new(Mutex::new(Jobs::new()));
        let (cfg, names, shared_owners) = (cfg.clone(), models.to_vec(), Arc::clone(&owners));
        let shared_jobs = Arc::clone(&jobs);
        std::thread::spawn(move || {
            let built = (|| {
                let mut ws = Workspace::new(Policy::default(), Limits::default())
                    .map_err(|e| e.to_string())?;
                for (role, perms) in &cfg.roles {
                    let p: Vec<&str> = perms.iter().map(String::as_str).collect();
                    ws.add_role(Permissions::new(role, &p));
                }
                for n in &names {
                    ws.add_model(ModelEntry::new(n, "local", true, &["text"], 4096, 0, 50));
                }
                for app in (cfg.apps.as_ref())() {
                    if let Err(e) = ws.register_app(app) {
                        eprintln!("mouli-serve: an application was refused: {e}");
                    }
                }
                let store = match &cfg.state {
                    Some(dir) => {
                        let mut store = Store::open(dir)?;
                        let loaded = store.restore(&mut ws)?;
                        if let Ok(mut o) = shared_owners.lock() {
                            *o = loaded;
                        }
                        let saved = store.restore_jobs(unix_now())?;
                        if let Ok(mut j) = shared_jobs.lock() {
                            *j = saved;
                        }
                        Some(store)
                    }
                    None => None,
                };
                Ok::<_, String>((ws, store))
            })();
            let (ws, mut store) = match built {
                Ok(x) => x,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            let mut gw = Gateway::new(
                ws,
                Bridge {
                    shared,
                    gate,
                    max_tokens: cfg.max_tokens,
                },
            );
            // Restoring added audit records (restored approvals); write them before serving.
            let save = |store: &mut Option<Store>, gw: &Gateway<_>| {
                if let Some(st) = store {
                    let snapshot = shared_owners.lock().map(|o| o.clone()).unwrap_or_default();
                    if let Err(e) = st.save(gw.workspace(), &snapshot) {
                        eprintln!("mouli-serve: could not save the agent state: {e}");
                    }
                }
            };
            if let Some(st) = &mut store {
                let snapshot = shared_owners.lock().map(|o| o.clone()).unwrap_or_default();
                if let Err(e) = st.save(gw.workspace(), &snapshot) {
                    let _ = ready_tx.send(Err(format!("could not save the agent state: {e}")));
                    return;
                }
            }
            let save_jobs = |store: &mut Option<Store>| {
                if let (Some(st), Ok(j)) = (store, shared_jobs.lock()) {
                    if let Err(e) = st.save_jobs(&j) {
                        eprintln!("mouli-serve: could not save the jobs: {e}");
                    }
                }
            };
            save_jobs(&mut store);
            let _ = ready_tx.send(Ok(()));
            loop {
                // A person's request always goes before a scheduled job.
                let now = unix_now();
                let next = shared_jobs.lock().ok().and_then(|j| j.next_wake());
                let wait = match next {
                    Some(t) => Duration::from_secs(t.saturating_sub(now).min(60)),
                    None => Duration::from_secs(60),
                };
                match rx.recv_timeout(wait) {
                    Ok(Msg::Line(job)) => {
                        let mut session = None;
                        let mut closed = None;
                        gw.handle(&job.line, &mut |l| {
                            if l.contains("\"event\":\"closed\"") {
                                closed = json::parse(&l)
                                    .ok()
                                    .and_then(|v| v.str("session").map(str::to_string));
                            }
                            if job.owner.is_some() && session.is_none() {
                                session = json::parse(&l)
                                    .ok()
                                    .and_then(|v| v.str("session").map(str::to_string));
                            }
                            let _ = job.out.send(l);
                        });
                        // The owner is recorded here, before the reply is complete, so a saved
                        // session never lacks its owner.
                        if let (Some(sid), Some(who)) = (session, job.owner) {
                            if let Ok(mut o) = shared_owners.lock() {
                                o.insert(sid, who);
                            }
                        }
                        // A closed session has no owner any more.
                        if let Some(sid) = closed {
                            if let Ok(mut o) = shared_owners.lock() {
                                o.remove(&sid);
                            }
                        }
                        save(&mut store, &gw);
                    }
                    Ok(Msg::SaveJobs) => save_jobs(&mut store),
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        let due = shared_jobs
                            .lock()
                            .ok()
                            .and_then(|mut j| j.take_due(unix_now()));
                        if let Some(due) = due {
                            let (outcome, text) = run_job(&mut gw, &due);
                            if let Ok(mut j) = shared_jobs.lock() {
                                j.finish(due.id, unix_now(), outcome, &text);
                            }
                            save(&mut store, &gw);
                            save_jobs(&mut store);
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        });
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Agent {
                guards: crate::guard::Guards::default(),
                tx: Mutex::new(tx),
                owners,
                jobs,
            }),
            Ok(Err(e)) => Err(e),
            Err(_) => Err("the agent thread stopped while starting".into()),
        }
    }

    pub(crate) fn submit(
        &self,
        line: String,
        owner: Option<(String, String)>,
    ) -> Option<Receiver<String>> {
        let (out, rx) = mpsc::channel();
        self.tx
            .lock()
            .ok()?
            .send(Msg::Line(Job { line, out, owner }))
            .ok()?;
        Some(rx)
    }

    fn save_jobs(&self) {
        if let Ok(tx) = self.tx.lock() {
            let _ = tx.send(Msg::SaveJobs);
        }
    }

    /// How many sessions `who` has open.
    fn sessions_of(&self, who: &Identity) -> usize {
        self.owners.lock().map_or(0, |o| {
            o.values()
                .filter(|(t, u)| *t == who.tenant && *u == who.user)
                .count()
        })
    }

    pub(crate) fn owns(&self, sid: &str, who: &Identity) -> bool {
        self.owners.lock().is_ok_and(|o| {
            o.get(sid)
                .is_some_and(|(t, u)| *t == who.tenant && *u == who.user)
        })
    }

    /// Answers a request under `/v1/agent/` for the person `who`.
    ///
    /// # Errors
    /// I/O errors from the stream.
    pub fn route<W: Write>(&self, w: &mut W, req: &Request, who: &Identity) -> std::io::Result<()> {
        if req.path == "/mcp" {
            return crate::mcp::route(self, w, req, who);
        }
        let rest = req.path.strip_prefix("/v1/agent/").unwrap_or("");
        let seg: Vec<&str> = rest.split('/').collect();
        let fail = |w: &mut W, kind: &str, msg: &str| {
            http::write_response(
                w,
                status_for(kind),
                "application/json",
                error_line(kind, msg).as_bytes(),
                &[],
            )
        };
        let wrong_method = |w: &mut W, allow: &str| {
            http::write_response(
                w,
                405,
                "application/json",
                error_line("invalid", "wrong method").as_bytes(),
                &[("Allow", allow)],
            )
        };
        let body = || -> Result<Value, String> {
            let text = std::str::from_utf8(&req.body)
                .map_err(|_| "the body must be UTF-8 JSON".to_string())?;
            if text.trim().is_empty() {
                return Ok(Value::Obj(vec![]));
            }
            json::parse(text).map_err(|e| format!("invalid JSON: {e}"))
        };
        match seg[..] {
            ["sessions"] => {
                if req.method != "POST" {
                    return wrong_method(w, "POST");
                }
                if self.sessions_of(who) >= MAX_SESSIONS {
                    return fail(
                        w,
                        "limit",
                        "too many open sessions; close one with DELETE /v1/agent/sessions/{id}",
                    );
                }
                let line = json::obj(vec![
                    ("op", json::s("open")),
                    ("tenant", json::s(&who.tenant)),
                    ("user", json::s(&who.user)),
                    ("role", json::s(&who.role)),
                ])
                .to_json();
                let owner = Some((who.tenant.clone(), who.user.clone()));
                let Some(rx) = self.submit(line, owner) else {
                    return fail(w, "handler", "the agent is unavailable");
                };
                let events = collect(&rx);
                respond(w, &events)
            }
            ["sessions", sid] => {
                if req.method != "DELETE" {
                    return wrong_method(w, "DELETE");
                }
                if !plain_id(sid) || !self.owns(sid, who) {
                    return fail(w, "not_found", "no such session");
                }
                let line = json::obj(vec![
                    ("op", json::s("close")),
                    ("tenant", json::s(&who.tenant)),
                    ("session", json::s(sid)),
                ])
                .to_json();
                let Some(rx) = self.submit(line, None) else {
                    return fail(w, "handler", "the agent is unavailable");
                };
                respond(w, &collect(&rx))
            }
            ["sessions", sid, "messages"] => {
                if req.method != "POST" {
                    return wrong_method(w, "POST");
                }
                if !plain_id(sid) || !self.owns(sid, who) {
                    return fail(w, "not_found", "no such session");
                }
                let v = match body() {
                    Ok(v) => v,
                    Err(m) => return fail(w, "invalid", &m),
                };
                let Some(text) = v.str("text") else {
                    return fail(w, "invalid", "text is required");
                };
                let stream = v.bool("stream").unwrap_or(false);
                if self.guards.observe(sid, text) == crate::guard::Verdict::Stop {
                    return fail(
                        w,
                        "limit",
                        "this session keeps repeating the same call; ask for something different",
                    );
                }
                let line = json::obj(vec![
                    ("op", json::s("say")),
                    ("tenant", json::s(&who.tenant)),
                    ("session", json::s(sid)),
                    ("text", json::s(text)),
                ])
                .to_json();
                let Some(rx) = self.submit(line, None) else {
                    return fail(w, "handler", "the agent is unavailable");
                };
                if stream {
                    respond_stream(w, &rx)
                } else {
                    respond(w, &collect(&rx))
                }
            }
            ["sessions", sid, "history"] => {
                if req.method != "GET" {
                    return wrong_method(w, "GET");
                }
                if !plain_id(sid) || !self.owns(sid, who) {
                    return fail(w, "not_found", "no such session");
                }
                let line = json::obj(vec![
                    ("op", json::s("history")),
                    ("tenant", json::s(&who.tenant)),
                    ("session", json::s(sid)),
                ])
                .to_json();
                let Some(rx) = self.submit(line, None) else {
                    return fail(w, "handler", "the agent is unavailable");
                };
                respond(w, &collect(&rx))
            }
            ["jobs"] => match req.method.as_str() {
                "POST" => {
                    let v = match body() {
                        Ok(v) => v,
                        Err(m) => return fail(w, "invalid", &m),
                    };
                    let now = unix_now();
                    let schedule = match schedule_from(&v, now) {
                        Ok(s) => s,
                        Err(m) => return fail(w, "invalid", &m),
                    };
                    let text = v.str("text").unwrap_or("");
                    let added =
                        self.jobs
                            .lock()
                            .map_err(|_| "busy".to_string())
                            .and_then(|mut j| {
                                j.add((&who.tenant, &who.user, &who.role), text, schedule, now)
                            });
                    match added {
                        Ok(id) => {
                            self.save_jobs();
                            http::write_response(
                                w,
                                201,
                                "application/json",
                                json::obj(vec![("id", Value::Num(id as f64))])
                                    .to_json()
                                    .as_bytes(),
                                &[],
                            )
                        }
                        Err(m) => fail(w, "limit", &m),
                    }
                }
                "GET" => {
                    let list: Vec<Value> = self.jobs.lock().map_or_else(
                        |_| Vec::new(),
                        |j| {
                            j.list(&who.tenant, &who.user)
                                .into_iter()
                                .map(job_json)
                                .collect()
                        },
                    );
                    http::write_response(
                        w,
                        200,
                        "application/json",
                        json::obj(vec![("jobs", Value::Arr(list))])
                            .to_json()
                            .as_bytes(),
                        &[],
                    )
                }
                _ => wrong_method(w, "GET, POST"),
            },
            ["jobs", id] => {
                if req.method != "DELETE" {
                    return wrong_method(w, "DELETE");
                }
                let removed = id.parse::<u64>().is_ok_and(|id| {
                    self.jobs
                        .lock()
                        .is_ok_and(|mut j| j.remove(id, &who.tenant, &who.user))
                });
                if !removed {
                    return fail(w, "not_found", "no such job");
                }
                self.save_jobs();
                http::write_response(w, 200, "application/json", b"{\"removed\":true}", &[])
            }
            ["approvals", aid, "decision"] => {
                if req.method != "POST" {
                    return wrong_method(w, "POST");
                }
                if !plain_id(aid) {
                    return fail(w, "not_found", "no such approval");
                }
                let v = match body() {
                    Ok(v) => v,
                    Err(m) => return fail(w, "invalid", &m),
                };
                let Some(approve) = v.bool("approve") else {
                    return fail(w, "invalid", "approve (true or false) is required");
                };
                // The approver and role are the key's, whatever the body says.
                let line = json::obj(vec![
                    ("op", json::s("decide")),
                    ("tenant", json::s(&who.tenant)),
                    ("approval", json::s(aid)),
                    ("approver", json::s(&who.user)),
                    ("role", json::s(&who.role)),
                    ("approve", Value::Bool(approve)),
                ])
                .to_json();
                let Some(rx) = self.submit(line, None) else {
                    return fail(w, "handler", "the agent is unavailable");
                };
                respond(w, &collect(&rx))
            }
            _ => fail(w, "not_found", "no such endpoint"),
        }
    }
}

fn number(v: &Value, key: &str) -> Option<f64> {
    match v.get(key) {
        Some(Value::Num(n)) if n.is_finite() => Some(*n),
        _ => None,
    }
}

/// The schedule a request asks for: exactly one of `every_seconds`, `daily_at` ("HH:MM", with an
/// optional `utc_offset_minutes`) or `at` (Unix seconds).
fn schedule_from(v: &Value, now: u64) -> Result<Schedule, String> {
    let every = number(v, "every_seconds");
    let daily = v.str("daily_at");
    let once = number(v, "at");
    match (every, daily, once) {
        (Some(p), None, None) => {
            if p < 1.0 || p > 31_536_000.0 {
                return Err("every_seconds is out of range".into());
            }
            let period = p as u64;
            Ok(Schedule::Every {
                start: now + period,
                period,
            })
        }
        (None, Some(t), None) => {
            let (h, m) = t.split_once(':').ok_or("daily_at must look like 09:30")?;
            let (h, m) = (
                h.parse::<u32>()
                    .map_err(|_| "daily_at must look like 09:30")?,
                m.parse::<u32>()
                    .map_err(|_| "daily_at must look like 09:30")?,
            );
            if h > 23 || m > 59 {
                return Err("daily_at must look like 09:30".into());
            }
            let off = number(v, "utc_offset_minutes").unwrap_or(0.0);
            if !(-1440.0..=1440.0).contains(&off) {
                return Err("utc_offset_minutes is out of range".into());
            }
            Ok(Schedule::Daily {
                second_of_day: h * 3600 + m * 60,
                utc_offset: (off as i32) * 60,
            })
        }
        (None, None, Some(at)) => {
            if at < now as f64 || at > 4_102_444_800.0 {
                return Err("at must be a time in the future (Unix seconds)".into());
            }
            Ok(Schedule::Once { at: at as u64 })
        }
        _ => Err("give exactly one of every_seconds, daily_at or at".into()),
    }
}

fn job_json(r: &crate::jobs::Record) -> Value {
    let when = match r.schedule {
        Schedule::Once { at } => format!("once at {at}"),
        Schedule::Every { period, .. } => format!("every {period} seconds"),
        Schedule::Daily {
            second_of_day,
            utc_offset,
        } => format!(
            "daily at {:02}:{:02} (UTC{:+} min)",
            second_of_day / 3600,
            second_of_day % 3600 / 60,
            utc_offset / 60
        ),
    };
    json::obj(vec![
        ("id", Value::Num(r.id as f64)),
        ("text", json::s(&r.text)),
        ("schedule", json::s(&when)),
        ("status", json::s(&r.status)),
        (
            "last_run",
            r.last_run.map_or(Value::Null, |t| Value::Num(t as f64)),
        ),
        ("result", json::s(&r.result)),
        ("failures", Value::Num(f64::from(r.failures))),
        ("paused", Value::Bool(r.paused)),
    ])
}

/// Runs one due job as its owner: a fresh session, one message, and what came back.
fn run_job<G: GatewayBackend>(gw: &mut Gateway<G>, due: &crate::jobs::Due) -> (Outcome, String) {
    let mut events = Vec::new();
    let open = json::obj(vec![
        ("op", json::s("open")),
        ("tenant", json::s(&due.tenant)),
        ("user", json::s(&due.user)),
        ("role", json::s(&due.role)),
    ])
    .to_json();
    gw.handle(&open, &mut |l| events.push(l));
    let parsed: Vec<Value> = events.iter().filter_map(|l| json::parse(l).ok()).collect();
    let Some(session) = parsed
        .iter()
        .find_map(|v| v.str("session"))
        .map(str::to_string)
    else {
        return (Outcome::Failed, failure_text(&parsed));
    };
    events.clear();
    let say = json::obj(vec![
        ("op", json::s("say")),
        ("tenant", json::s(&due.tenant)),
        ("session", json::s(&session)),
        ("text", json::s(&due.text)),
    ])
    .to_json();
    gw.handle(&say, &mut |l| events.push(l));
    let parsed: Vec<Value> = events.iter().filter_map(|l| json::parse(l).ok()).collect();
    let mut result = (Outcome::Failed, failure_text(&parsed));
    for v in &parsed {
        match v.str("event") {
            Some("done" | "output") => {
                result = (Outcome::Ok, v.str("text").unwrap_or("").to_string());
                break;
            }
            Some("approval") => {
                let id = v.str("approval").unwrap_or("?");
                result = (Outcome::Waiting, format!("waiting for approval {id}"));
                break;
            }
            _ => {}
        }
    }
    // The run is over: forget its session, unless an approval still needs it.
    if result.0 != Outcome::Waiting {
        let close = json::obj(vec![
            ("op", json::s("close")),
            ("tenant", json::s(&due.tenant)),
            ("session", json::s(&session)),
        ])
        .to_json();
        gw.handle(&close, &mut |_| {});
    }
    result
}

fn failure_text(events: &[Value]) -> String {
    let text = events
        .iter()
        .find(|v| v.str("event") == Some("error") || v.str("event") == Some("refused"))
        .map_or("no answer", |v| {
            v.str("message").or(v.str("by")).unwrap_or("refused")
        });
    text.chars().take(MAX_RESULT).collect()
}

pub(crate) fn collect(rx: &Receiver<String>) -> Vec<String> {
    let mut v = Vec::new();
    while let Ok(l) = rx.recv_timeout(EVENT_WAIT) {
        v.push(l);
    }
    v
}

fn error_kind(line: &str) -> Option<String> {
    let v = json::parse(line).ok()?;
    (v.str("event") == Some("error")).then(|| v.str("kind").unwrap_or("handler").to_string())
}

fn respond<W: Write>(w: &mut W, events: &[String]) -> std::io::Result<()> {
    let Some(first) = events.first() else {
        return http::write_response(
            w,
            500,
            "application/json",
            error_line("handler", "no answer").as_bytes(),
            &[],
        );
    };
    if let Some(kind) = error_kind(first) {
        return http::write_response(
            w,
            status_for(&kind),
            "application/json",
            first.as_bytes(),
            &[],
        );
    }
    let body = format!("{{\"events\":[{}]}}", events.join(","));
    http::write_response(w, 200, "application/json", body.as_bytes(), &[])
}

/// Streams events as they arrive. The first one decides the status: an error answers as a
/// plain response, anything else starts the event stream.
fn respond_stream<W: Write>(w: &mut W, rx: &Receiver<String>) -> std::io::Result<()> {
    let Ok(first) = rx.recv_timeout(EVENT_WAIT) else {
        return http::write_response(
            w,
            500,
            "application/json",
            error_line("handler", "no answer").as_bytes(),
            &[],
        );
    };
    if let Some(kind) = error_kind(&first) {
        return http::write_response(
            w,
            status_for(&kind),
            "application/json",
            first.as_bytes(),
            &[],
        );
    }
    http::write_sse_head(w)?;
    http::write_sse(w, &first)?;
    while let Ok(l) = rx.recv_timeout(EVENT_WAIT) {
        http::write_sse(w, &l)?;
    }
    http::write_sse(w, "[DONE]")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jobs::Due;

    struct Echo;

    impl GatewayBackend for Echo {
        fn complete(
            &mut self,
            _route: &Route,
            _history: &[(String, String)],
            prompt: &str,
            on_delta: &mut dyn FnMut(&str),
        ) -> Result<String, String> {
            on_delta(prompt);
            Ok(format!("echo {prompt}"))
        }
    }

    fn gateway() -> Gateway<Echo> {
        let mut ws = Workspace::new(Policy::default(), Limits::default()).unwrap();
        ws.add_role(Permissions::new("user", &["chat"]));
        ws.add_model(ModelEntry::new("m", "local", true, &["text"], 4096, 0, 50));
        Gateway::new(ws, Echo)
    }

    fn due(text: &str) -> Due {
        Due {
            id: 1,
            tenant: "acme".into(),
            user: "ann".into(),
            role: "user".into(),
            text: text.into(),
        }
    }

    #[test]
    fn a_finished_job_run_leaves_no_session_behind() {
        let mut gw = gateway();
        for _ in 0..5 {
            let (outcome, text) = run_job(&mut gw, &due("hello"));
            assert_eq!(outcome, Outcome::Ok);
            assert_eq!(text, "echo hello");
        }
        assert_eq!(gw.workspace().sessions().count(), 0);
    }

    #[test]
    fn a_failed_job_run_also_leaves_none() {
        let mut gw = gateway();
        let mut d = due("hello");
        d.role = "no-such-role".into();
        let (outcome, _) = run_job(&mut gw, &d);
        assert_eq!(outcome, Outcome::Failed);
        assert_eq!(gw.workspace().sessions().count(), 0);
    }
}
