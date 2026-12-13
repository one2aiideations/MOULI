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
use crate::http::{self, Request};
use crate::store::{Owners, Store};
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
use std::time::Duration;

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
        };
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

struct Job {
    line: String,
    out: Sender<String>,
    /// Set for `open`: who the new session will belong to.
    owner: Option<(String, String)>,
}

/// The running agent: a thread that owns the gateway, and the record of who owns which session.
pub struct Agent {
    tx: Mutex<Sender<Job>>,
    owners: Arc<Mutex<Owners>>,
}

/// Session and approval ids in a path: plain characters only, so they can never alter a request.
fn plain_id(s: &str) -> bool {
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
        models: &[String],
        cfg: &AgentConfig,
    ) -> Result<Agent, String> {
        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let owners: Arc<Mutex<Owners>> = Arc::new(Mutex::new(Owners::new()));
        let (cfg, names, shared_owners) = (cfg.clone(), models.to_vec(), Arc::clone(&owners));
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
            let _ = ready_tx.send(Ok(()));
            for job in rx {
                let mut session = None;
                gw.handle(&job.line, &mut |l| {
                    if job.owner.is_some() && session.is_none() {
                        session = json::parse(&l)
                            .ok()
                            .and_then(|v| v.str("session").map(str::to_string));
                    }
                    let _ = job.out.send(l);
                });
                // The owner is recorded here, before the reply is complete, so a saved session
                // never lacks its owner.
                if let (Some(sid), Some(who)) = (session, job.owner) {
                    if let Ok(mut o) = shared_owners.lock() {
                        o.insert(sid, who);
                    }
                }
                save(&mut store, &gw);
            }
        });
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Agent {
                tx: Mutex::new(tx),
                owners,
            }),
            Ok(Err(e)) => Err(e),
            Err(_) => Err("the agent thread stopped while starting".into()),
        }
    }

    fn submit(&self, line: String, owner: Option<(String, String)>) -> Option<Receiver<String>> {
        let (out, rx) = mpsc::channel();
        self.tx.lock().ok()?.send(Job { line, out, owner }).ok()?;
        Some(rx)
    }

    fn owns(&self, sid: &str, who: &Identity) -> bool {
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

fn collect(rx: &Receiver<String>) -> Vec<String> {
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
