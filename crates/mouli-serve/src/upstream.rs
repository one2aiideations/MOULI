//! Other servers as models: `--upstream NAME=https://host/v1#remote-model` makes `NAME` appear
//! in the model list and sends its chats to that OpenAI-compatible server (another MOULI box, a
//! hosted service). Nothing leaves this computer unless the operator names such a server; the
//! key, if any, is read from a file, never from a command line.
//!
//! A server that keeps failing is left alone for a while (a circuit breaker) so a dead upstream
//! costs one quick error, not a long wait, and `--fallback NAME` lets a failed local chat run on
//! one instead.

use crate::api::{Backend, ChatRequest, Finish, Role};
use mouli_http::{Client, Request, Url};
use mouli_systems::gateway::json::{self, Value};
use std::io::Read;
use std::time::{Duration, Instant};

/// Failures in a row that open the breaker, and how long it stays open.
const FAILURES: u32 = 3;
const COOL_DOWN: Duration = Duration::from_secs(30);
/// Most bytes of one server-sent line (a guard against a server that never ends a line).
const MAX_LINE: usize = 1 << 20;

/// One remote model.
pub struct Upstream {
    /// The name clients ask for.
    pub name: String,
    url: Url,
    remote_model: String,
    key: Option<String>,
    failures: u32,
    open_until: Option<Instant>,
}

impl Upstream {
    /// From `NAME=URL` or `NAME=URL#REMOTE-MODEL` (the base address ends in `/v1`; the remote
    /// model defaults to `NAME`).
    ///
    /// # Errors
    /// A message when the text or the address is unusable.
    pub fn parse(spec: &str, key: Option<String>) -> Result<Upstream, String> {
        let (name, rest) = spec
            .split_once('=')
            .ok_or_else(|| format!("{spec}: use NAME=https://host/v1"))?;
        let (address, remote) = rest.split_once('#').unwrap_or((rest, name));
        if name.is_empty()
            || !name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "-_.:".contains(c))
        {
            return Err(format!(
                "{name}: a model name uses letters, digits and -_.:"
            ));
        }
        let base = address.trim_end_matches('/');
        let url = Url::parse(&format!("{base}/chat/completions"))
            .map_err(|_| format!("{address}: not a usable address"))?;
        Ok(Upstream {
            name: name.to_string(),
            url,
            remote_model: remote.to_string(),
            key,
            failures: 0,
            open_until: None,
        })
    }

    fn body(&self, req: &ChatRequest) -> Vec<u8> {
        let messages = req
            .messages
            .iter()
            .map(|(role, text)| {
                let role = match role {
                    Role::System => "system",
                    Role::Assistant => "assistant",
                    Role::User | Role::Raw => "user",
                };
                json::obj(vec![("role", json::s(role)), ("content", json::s(text))])
            })
            .collect();
        let mut fields = vec![
            ("model", json::s(&self.remote_model)),
            ("messages", Value::Arr(messages)),
            ("stream", Value::Bool(true)),
            (
                "stream_options",
                json::obj(vec![("include_usage", Value::Bool(true))]),
            ),
            ("max_tokens", Value::Num(req.max_tokens as f64)),
            ("temperature", Value::Num(f64::from(req.temperature))),
            ("top_p", Value::Num(f64::from(req.top_p))),
        ];
        if req.json {
            fields.push((
                "response_format",
                json::obj(vec![("type", json::s("json_object"))]),
            ));
        }
        json::obj(fields).to_json().into_bytes()
    }

    /// Sends the chat and passes each piece of the answer to `emit` as it arrives.
    fn chat_with(
        &mut self,
        client: &Client,
        req: &ChatRequest,
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Finish, String> {
        if self.open_until.is_some_and(|t| Instant::now() < t) {
            return Err(format!(
                "{}: the server is resting after failures",
                self.name
            ));
        }
        let result = self.exchange(client, req, emit);
        match &result {
            Ok(_) => {
                self.failures = 0;
                self.open_until = None;
            }
            Err(_) => {
                self.failures += 1;
                if self.failures >= FAILURES {
                    self.open_until = Some(Instant::now() + COOL_DOWN);
                    self.failures = 0;
                }
            }
        }
        result
    }

    fn exchange(
        &self,
        client: &Client,
        req: &ChatRequest,
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Finish, String> {
        let mut http = Request::post(self.url.clone(), "application/json", self.body(req))
            .header("Accept", "text/event-stream")
            .header("User-Agent", "mouli-serve");
        if let Some(k) = &self.key {
            http = http.header("Authorization", &format!("Bearer {k}"));
        }
        let mut resp = client
            .request(&http)
            .map_err(|e| format!("{}: the request failed: {e:?}", self.name))?;
        if resp.status != 200 {
            return Err(format!("{}: the server said {}", self.name, resp.status));
        }
        let (mut line, mut buf) = (Vec::new(), [0u8; 4096]);
        let (mut text_len, mut reason) = (0usize, "stop");
        let (mut prompt, mut completion): (Option<usize>, Option<usize>) = (None, None);
        let mut pieces = 0usize;
        loop {
            let n = resp
                .body
                .read(&mut buf)
                .map_err(|e| format!("{}: the answer broke off: {e}", self.name))?;
            if n == 0 {
                break;
            }
            for &b in &buf[..n] {
                if b != b'\n' {
                    if line.len() >= MAX_LINE {
                        return Err(format!("{}: a line is too long", self.name));
                    }
                    line.push(b);
                    continue;
                }
                let text = String::from_utf8_lossy(&line).trim().to_string();
                line.clear();
                let Some(data) = text.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" {
                    return Ok(finish(reason, prompt, completion, text_len, pieces, req));
                }
                let Ok(v) = json::parse(data) else { continue };
                if let Some(Value::Arr(choices)) = v.get("choices") {
                    if let Some(c) = choices.first() {
                        if let Some(p) = c
                            .get("delta")
                            .and_then(|d| d.str("content"))
                            .filter(|p| !p.is_empty())
                        {
                            pieces += 1;
                            text_len += p.len();
                            if !emit(p) {
                                return Ok(finish(
                                    reason, prompt, completion, text_len, pieces, req,
                                ));
                            }
                        }
                        match c.str("finish_reason") {
                            Some("length") => reason = "length",
                            Some(_) => reason = "stop",
                            None => {}
                        }
                    }
                }
                if let Some(u) = v.get("usage") {
                    let n = |k: &str| match u.get(k) {
                        Some(Value::Num(x)) if *x >= 0.0 => Some(*x as usize),
                        _ => None,
                    };
                    prompt = n("prompt_tokens").or(prompt);
                    completion = n("completion_tokens").or(completion);
                }
            }
        }
        // The stream ended without [DONE]: accept it only if something arrived.
        if pieces == 0 {
            return Err(format!("{}: the answer was empty", self.name));
        }
        Ok(finish(reason, prompt, completion, text_len, pieces, req))
    }
}

/// The counts: what the server reported, else a rough guess of four characters a token.
fn finish(
    reason: &'static str,
    prompt: Option<usize>,
    completion: Option<usize>,
    text_len: usize,
    pieces: usize,
    req: &ChatRequest,
) -> Finish {
    Finish {
        reason,
        prompt_tokens: prompt
            .unwrap_or_else(|| req.messages.iter().map(|(_, t)| t.len()).sum::<usize>() / 4 + 1),
        completion_tokens: completion.unwrap_or_else(|| (text_len / 4).max(pieces.min(1))),
    }
}

/// The local models plus any upstream ones, with an optional upstream to fall back on.
pub struct Router<B: Backend> {
    local: B,
    remotes: Vec<Upstream>,
    fallback: Option<String>,
    client: Client,
}

impl<B: Backend> Router<B> {
    /// `fallback` names an upstream that takes over when a local chat fails before any text
    /// was sent.
    ///
    /// # Errors
    /// A message when the fallback names no upstream, or two models share a name.
    pub fn new(
        local: B,
        remotes: Vec<Upstream>,
        fallback: Option<String>,
        client: Client,
    ) -> Result<Router<B>, String> {
        let mut seen = local.models();
        for r in &remotes {
            if seen.contains(&r.name) {
                return Err(format!("the model name {} is used twice", r.name));
            }
            seen.push(r.name.clone());
        }
        if let Some(f) = &fallback {
            if !remotes.iter().any(|r| &r.name == f) {
                return Err(format!("--fallback {f}: no such upstream"));
            }
        }
        Ok(Router {
            local,
            remotes,
            fallback,
            client,
        })
    }
}

impl<B: Backend> Backend for Router<B> {
    fn slots(&self) -> usize {
        self.local.slots()
    }

    /// Local models answer through the local lane. With a `--fallback` every local chat goes
    /// through `chat` instead, because only that can hand a failed answer to the fallback.
    fn lane(&mut self, model: &str) -> Result<Option<crate::api::Lane>, String> {
        if self.fallback.is_some() || self.remotes.iter().any(|r| r.name == model) {
            return Ok(None);
        }
        self.local.lane(model)
    }

    fn models(&self) -> Vec<String> {
        let mut m = self.local.models();
        m.extend(self.remotes.iter().map(|r| r.name.clone()));
        m
    }

    fn chat(
        &mut self,
        req: &ChatRequest,
        model: &str,
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Finish, String> {
        if let Some(r) = self.remotes.iter_mut().find(|r| r.name == model) {
            return r.chat_with(&self.client, req, emit);
        }
        let mut sent = false;
        let result = self.local.chat(req, model, &mut |p| {
            sent |= !p.is_empty();
            emit(p)
        });
        match (&result, &self.fallback) {
            (Err(e), Some(f)) if !sent => {
                eprintln!("mouli-serve: {model} failed ({e}); trying {f}");
                let f = f.clone();
                match self.remotes.iter_mut().find(|r| r.name == f) {
                    Some(r) => r.chat_with(&self.client, req, emit),
                    None => result,
                }
            }
            _ => result,
        }
    }

    fn embed(&mut self, model: &str, inputs: &[String]) -> Result<(Vec<Vec<f32>>, usize), String> {
        self.local.embed(model, inputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// A server on a loopback port that answers each request with `reply` (raw bytes after the
    /// status line) and counts them.
    fn fake(
        status: &'static str,
        reply: &'static str,
    ) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let h = std::sync::Arc::clone(&hits);
        std::thread::spawn(move || {
            for s in l.incoming() {
                let Ok(mut s) = s else { return };
                let mut buf = vec![0u8; 65536];
                let _ = s.read(&mut buf);
                h.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let _ = write!(
                    s,
                    "HTTP/1.1 {status}\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()
                );
            }
        });
        (format!("http://127.0.0.1:{port}/v1"), hits)
    }

    fn req() -> ChatRequest {
        ChatRequest {
            model: None,
            messages: vec![(Role::User, "hello there".into())],
            max_tokens: 50,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            stream: false,
            json: false,
        }
    }

    const STREAM: &str = "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\" you\"},\"finish_reason\":\"length\"}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n";

    struct Local;
    impl Backend for Local {
        fn models(&self) -> Vec<String> {
            vec!["mine".into()]
        }
        fn chat(
            &mut self,
            r: &ChatRequest,
            _: &str,
            emit: &mut dyn FnMut(&str) -> bool,
        ) -> Result<Finish, String> {
            if r.messages.iter().any(|(_, t)| t == "BREAK") {
                return Err("local failure".into());
            }
            emit("local");
            Ok(Finish {
                reason: "stop",
                prompt_tokens: 1,
                completion_tokens: 1,
            })
        }
        fn embed(&mut self, _: &str, inputs: &[String]) -> Result<(Vec<Vec<f32>>, usize), String> {
            Ok((inputs.iter().map(|_| vec![1.0]).collect(), 1))
        }
    }

    fn router(url: &str, fallback: Option<&str>) -> Router<Local> {
        let up = Upstream::parse(&format!("far={url}#big"), None).unwrap();
        Router::new(
            Local,
            vec![up],
            fallback.map(String::from),
            Client::new(Default::default()),
        )
        .unwrap()
    }

    #[test]
    fn specs_are_checked() {
        assert!(Upstream::parse("far=https://x.example/v1", None).is_ok());
        assert!(Upstream::parse("far", None).is_err());
        assert!(Upstream::parse("=https://x.example/v1", None).is_err());
        assert!(Upstream::parse("a b=https://x.example/v1", None).is_err());
        assert!(Upstream::parse("far=not a url", None).is_err());
        let up = Upstream::parse("far=https://x.example/v1/#big", Some("k".into())).unwrap();
        let body = String::from_utf8(up.body(&req())).unwrap();
        assert!(
            body.contains(r#""model":"big""#) && body.contains(r#""stream":true"#),
            "{body}"
        );
        assert!(Router::new(
            Local,
            vec![],
            Some("nope".into()),
            Client::new(Default::default())
        )
        .is_err());
    }

    #[test]
    fn a_remote_model_streams_through_with_its_counts() {
        let (url, hits) = fake("200 OK", STREAM);
        let mut r = router(&url, None);
        assert_eq!(r.models(), vec!["mine", "far"]);
        let mut got = String::new();
        let f = r
            .chat(&req(), "far", &mut |p| {
                got.push_str(p);
                true
            })
            .unwrap();
        assert_eq!(got, "Hi you");
        assert_eq!(
            (f.reason, f.prompt_tokens, f.completion_tokens),
            ("length", 7, 2)
        );
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
        // Embeddings are answered by the local backend.
        assert_eq!(r.embed("mine", &["x".to_string()]).unwrap().1, 1);
        // The local model is untouched.
        let mut got = String::new();
        r.chat(&req(), "mine", &mut |p| {
            got.push_str(p);
            true
        })
        .unwrap();
        assert_eq!(got, "local");
    }

    #[test]
    fn errors_open_the_breaker_and_a_fallback_takes_over() {
        let (url, hits) = fake("500 Internal Server Error", "boom");
        let mut r = router(&url, None);
        for _ in 0..3 {
            assert!(r
                .chat(&req(), "far", &mut |_| true)
                .unwrap_err()
                .contains("500"));
        }
        // Open now: no request goes out.
        assert!(r
            .chat(&req(), "far", &mut |_| true)
            .unwrap_err()
            .contains("resting"));
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 3);

        let (url, _) = fake("200 OK", STREAM);
        let mut r = router(&url, Some("far"));
        let mut broken = req();
        broken.messages = vec![(Role::User, "BREAK".into())];
        let mut got = String::new();
        r.chat(&broken, "mine", &mut |p| {
            got.push_str(p);
            true
        })
        .unwrap();
        assert_eq!(got, "Hi you");
    }
}
