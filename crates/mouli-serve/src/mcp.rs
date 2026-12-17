//! The agent's tools over the Model Context Protocol, at `POST /mcp`.
//!
//! An MCP client (an assistant, an editor, an agent framework) connects with the same API key as
//! for `/v1/agent/`, so it is a person with a tenant and a role, and every call goes through the
//! one gateway: policy, approval and audit are the same as for any other caller. The protocol
//! itself is in `mouli-mcp`; this file only connects it to the gateway.
//!
//! - `initialize` opens an agent session for the key's person and returns its id in the
//!   `Mcp-Session-Id` header. Later requests must send it back; a session that belongs to someone
//!   else is "not found".
//! - A tool that needs a second person to approve is answered as held, with the approval id. The
//!   approver decides it at `/v1/agent/approvals/{id}/decision`, as always.
//! - Answers are plain JSON (no event stream), so `GET` is not allowed.

use crate::agent::{collect, plain_id, Agent};
use crate::auth::Identity;
use crate::guard::Verdict;
use crate::http::{self, Request};
use mouli_mcp::{Host, Outcome, Reply, Risk, Tool};
use mouli_systems::gateway::json::{self, Value};
use std::collections::BTreeMap;
use std::io::Write;

/// The gateway, for one session of one person.
struct Session<'a> {
    agent: &'a Agent,
    who: &'a Identity,
    sid: &'a str,
}

impl Session<'_> {
    /// Sends one request line to the gateway and returns the events.
    fn ask(&self, line: &str) -> Vec<Value> {
        let Some(rx) = self.agent.submit(line.to_string(), None) else {
            return Vec::new();
        };
        collect(&rx)
            .iter()
            .filter_map(|l| json::parse(l).ok())
            .collect()
    }
}

impl Host for Session<'_> {
    fn tools(&mut self) -> Result<Vec<Tool>, String> {
        let events = self.ask(&json::obj(vec![("op", json::s("tools"))]).to_json());
        let Some(Value::Arr(items)) = events
            .iter()
            .find(|e| e.str("event") == Some("tools"))
            .and_then(|e| e.get("capabilities"))
        else {
            return Err("the agent could not list its tools".into());
        };
        Ok(items
            .iter()
            .filter_map(|c| {
                Some(Tool {
                    name: c.str("name")?.to_string(),
                    about: c.str("about").unwrap_or("").to_string(),
                    risk: match c.str("risk") {
                        Some("read") => Risk::Read,
                        Some("write") => Risk::Write,
                        _ => Risk::Consequential,
                    },
                    required: match c.get("required") {
                        Some(Value::Arr(a)) => a
                            .iter()
                            .filter_map(|v| match v {
                                Value::Str(s) => Some(s.clone()),
                                _ => None,
                            })
                            .collect(),
                        _ => Vec::new(),
                    },
                })
            })
            .collect())
    }

    fn call(&mut self, name: &str, args: BTreeMap<String, String>) -> Outcome {
        // The loop guard looks at the same text a person's command would have.
        let shown: String = args
            .iter()
            .map(|(k, v)| format!(" {k}={v}"))
            .collect::<String>();
        if self
            .agent
            .guards
            .observe(self.sid, &format!("/{name}{shown}"))
            == Verdict::Stop
        {
            return Outcome::Failed(
                "this session keeps repeating the same call; ask for something different".into(),
            );
        }
        let members = args.iter().map(|(k, v)| (k.as_str(), json::s(v))).collect();
        let line = json::obj(vec![
            ("op", json::s("call")),
            ("tenant", json::s(&self.who.tenant)),
            ("session", json::s(self.sid)),
            ("capability", json::s(name)),
            ("args", json::obj(members)),
        ])
        .to_json();
        for e in self.ask(&line) {
            match e.str("event") {
                Some("output") => {
                    return Outcome::Text(e.str("text").unwrap_or("").to_string());
                }
                Some("approval") => {
                    return Outcome::Held {
                        approval: e.str("approval").unwrap_or("?").to_string(),
                    };
                }
                Some("refused") => {
                    return Outcome::Failed(format!(
                        "refused by {}",
                        e.str("by").unwrap_or("an approver")
                    ));
                }
                Some("error") => {
                    return Outcome::Failed(e.str("message").unwrap_or("the call failed").into());
                }
                _ => {}
            }
        }
        Outcome::Failed("the agent gave no answer".into())
    }
}

/// Answers a request to `/mcp` for the person `who`.
///
/// # Errors
/// I/O errors from the stream.
pub fn route<W: Write>(
    agent: &Agent,
    w: &mut W,
    req: &Request,
    who: &Identity,
) -> std::io::Result<()> {
    let plain = |w: &mut W, status: u16, msg: &str| {
        let body = json::obj(vec![("error", json::s(msg))]).to_json();
        http::write_response(w, status, "application/json", body.as_bytes(), &[])
    };
    if req.method != "POST" {
        return http::write_response(
            w,
            405,
            "application/json",
            json::obj(vec![("error", json::s("use POST"))])
                .to_json()
                .as_bytes(),
            &[("Allow", "POST")],
        );
    }
    let Ok(body) = std::str::from_utf8(&req.body) else {
        return plain(w, 400, "the body must be UTF-8 JSON");
    };
    let mut headers: Vec<(&str, String)> = Vec::new();
    let sid = if mouli_mcp::method(body).as_deref() == Some("initialize") {
        let line = json::obj(vec![
            ("op", json::s("open")),
            ("tenant", json::s(&who.tenant)),
            ("user", json::s(&who.user)),
            ("role", json::s(&who.role)),
        ])
        .to_json();
        let owner = Some((who.tenant.clone(), who.user.clone()));
        let Some(rx) = agent.submit(line, owner) else {
            return plain(w, 503, "the agent is unavailable");
        };
        let opened = collect(&rx)
            .iter()
            .filter_map(|l| json::parse(l).ok())
            .find_map(|e| e.str("session").map(str::to_string));
        let Some(sid) = opened else {
            return plain(w, 429, "no more sessions can be opened");
        };
        headers.push(("Mcp-Session-Id", sid.clone()));
        sid
    } else {
        let Some(sid) = req.header("mcp-session-id") else {
            return plain(w, 400, "send the Mcp-Session-Id from initialize");
        };
        if !plain_id(sid) || !agent.owns(sid, who) {
            // The client should start again with initialize.
            return plain(w, 404, "no such session");
        }
        sid.to_string()
    };
    let mut host = Session {
        agent,
        who,
        sid: &sid,
    };
    let extra: Vec<(&str, &str)> = headers.iter().map(|(k, v)| (*k, v.as_str())).collect();
    match mouli_mcp::handle(&mut host, body) {
        Reply::Response(r) => {
            http::write_response(w, 200, "application/json", r.as_bytes(), &extra)
        }
        Reply::Nothing => http::write_response(w, 202, "application/json", b"", &extra),
    }
}
