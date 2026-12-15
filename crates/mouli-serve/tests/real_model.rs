//! Tests against a real GGUF model. They run only when `MOULI_TEST_MODEL` names a `.gguf` file;
//! otherwise each test prints that it was skipped and passes, so CI needs no model.
//!
//! The model file is only linked (a symlink in a temporary folder), never copied or changed.
//! Run with `cargo test --release -p mouli-serve --test real_model -- --nocapture` to see timings.

use mouli_serve::api::{Backend, ChatRequest, Config, Finish, Role, Server};
use mouli_serve::auth::{key_line, KeyStore};
use mouli_serve::engine::Engine;
use mouli_systems::gateway::json::{self, Value};
use std::io::{Cursor, Read, Write};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

/// Tests share the CPU and the model, so they take turns.
static TURN: Mutex<()> = Mutex::new(());

/// A temporary folder holding one symlink to the model; removed on drop.
struct Fixture {
    dir: PathBuf,
    name: String,
    _turn: MutexGuard<'static, ()>,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn fixture(test: &str) -> Option<Fixture> {
    let Ok(path) = std::env::var("MOULI_TEST_MODEL") else {
        eprintln!("{test}: skipped: set MOULI_TEST_MODEL to a .gguf file to run this");
        return None;
    };
    let turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let src = PathBuf::from(&path);
    assert!(src.is_file(), "MOULI_TEST_MODEL is not a file: {path}");
    // The served name must be plain, so link under a safe name.
    let name = "testmodel".to_string();
    let dir = std::env::temp_dir().join(format!("mouli-real-{}-{test}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::os::unix::fs::symlink(&src, dir.join(format!("{name}.gguf"))).unwrap();
    Some(Fixture {
        dir,
        name,
        _turn: turn,
    })
}

fn req(messages: &[(Role, &str)], max_tokens: usize) -> ChatRequest {
    ChatRequest {
        model: None,
        messages: messages.iter().map(|(r, t)| (*r, t.to_string())).collect(),
        max_tokens,
        temperature: 0.0,
        top_p: 1.0,
        seed: 0,
        stream: false,
        json: false,
    }
}

/// Runs one request, returning the text, the pieces and how it ended.
fn ask(e: &mut Engine, name: &str, r: &ChatRequest) -> (String, Vec<String>, Finish) {
    let mut pieces = Vec::new();
    let f = e
        .chat(r, name, &mut |p| {
            pieces.push(p.to_string());
            true
        })
        .expect("chat");
    (pieces.concat(), pieces, f)
}

const FRANCE: &[(Role, &str)] = &[(
    Role::User,
    "What is the capital of France? Answer with just the city name.",
)];

#[test]
fn engine_answers_a_simple_question() {
    let Some(fx) = fixture("engine_answers_a_simple_question") else {
        return;
    };
    let mut e = Engine::open(&fx.dir).unwrap();
    let t = Instant::now();
    let (text, _, f) = ask(&mut e, &fx.name, &req(FRANCE, 40));
    eprintln!("answer {text:?} {f:?} in {:?}", t.elapsed());
    assert!(text.contains("Paris"), "{text:?}");
    assert_eq!(f.reason, "stop");
    assert!(
        (5..200).contains(&f.prompt_tokens),
        "prompt {}",
        f.prompt_tokens
    );
    assert!((1..=40).contains(&f.completion_tokens));
}

#[test]
fn engine_length_limit_and_two_requests_in_a_row() {
    let Some(fx) = fixture("engine_length_limit_and_two_requests_in_a_row") else {
        return;
    };
    let mut e = Engine::open(&fx.dir).unwrap();
    let (text, _, f) = ask(&mut e, &fx.name, &req(FRANCE, 1));
    assert_eq!((f.reason, f.completion_tokens), ("length", 1), "{text:?}");
    // Reuse of the loaded model: the same greedy request twice gives the same answer.
    let (a, _, fa) = ask(&mut e, &fx.name, &req(FRANCE, 40));
    let (b, _, fb) = ask(&mut e, &fx.name, &req(FRANCE, 40));
    assert_eq!(a, b);
    assert_eq!(fa, fb);
    assert!(a.contains("Paris"));
}

#[test]
fn engine_streaming_pieces_equal_the_whole_and_are_whole_characters() {
    let Some(fx) = fixture("engine_streaming_pieces_equal_the_whole") else {
        return;
    };
    let mut e = Engine::open(&fx.dir).unwrap();
    let r = req(
        &[(
            Role::User,
            "Say hello in Hindi (देवनागरी script) and add a smiling emoji 🙂.",
        )],
        60,
    );
    let (whole, pieces, _) = ask(&mut e, &fx.name, &r);
    assert!(!pieces.is_empty());
    for p in &pieces {
        assert!(!p.contains('\u{FFFD}'), "replacement character in {p:?}");
        assert!(!p.is_empty());
    }
    let (again, pieces2, _) = ask(&mut e, &fx.name, &r);
    assert_eq!(whole, again);
    assert_eq!(pieces, pieces2);
    eprintln!("hindi/emoji answer: {whole}");
}

#[test]
fn engine_stops_when_the_client_goes() {
    let Some(fx) = fixture("engine_stops_when_the_client_goes") else {
        return;
    };
    let mut e = Engine::open(&fx.dir).unwrap();
    let r = req(
        &[(Role::User, "Count from 1 to 500, one number per line.")],
        400,
    );
    let mut got = 0usize;
    let t = Instant::now();
    let f = e
        .chat(&r, &fx.name, &mut |_| {
            got += 1;
            false
        })
        .unwrap();
    let took = t.elapsed();
    eprintln!("stopped after {got} pieces, {f:?}, in {took:?}");
    assert_eq!(got, 1, "no piece after the client left");
    assert!(f.completion_tokens <= 3, "{f:?}");
    // The engine is still healthy afterwards.
    let (text, _, _) = ask(&mut e, &fx.name, &req(FRANCE, 40));
    assert!(text.contains("Paris"));
}

#[test]
fn engine_refuses_an_unknown_model() {
    let Some(fx) = fixture("engine_refuses_an_unknown_model") else {
        return;
    };
    let mut e = Engine::open(&fx.dir).unwrap();
    assert_eq!(e.models(), vec![fx.name.clone()]);
    assert!(e.chat(&req(FRANCE, 5), "nope", &mut |_| true).is_err());
    assert!(e
        .chat(&req(FRANCE, 5), "../../etc/passwd", &mut |_| true)
        .is_err());
    // And it still serves the real one.
    assert!(ask(&mut e, &fx.name, &req(FRANCE, 40)).0.contains("Paris"));
}

/// A growing conversation: after each answer the next user turn is added. Returns the answers
/// and the time of each turn.
fn conversation(
    e: &mut Engine,
    name: &str,
    other: Option<&ChatRequest>,
) -> (Vec<String>, Vec<std::time::Duration>) {
    let background = "You are a careful assistant. Facts to remember: the museum opens at nine, \
        the library at ten, the market at seven, and the harbour at six. The ferry leaves from \
        pier four, the bus from the square, and the train from the old station. Keep every \
        answer to one short sentence.";
    let questions = [
        "When does the market open?",
        "And which pier does the ferry use?",
        "Where does the train leave from?",
        "Which opens first, the museum or the library?",
    ];
    let mut msgs: Vec<(Role, String)> = vec![(Role::System, background.to_string())];
    let (mut answers, mut times) = (Vec::new(), Vec::new());
    for q in questions {
        msgs.push((Role::User, q.to_string()));
        let r = ChatRequest {
            messages: msgs.clone(),
            ..req(&[], 30)
        };
        let t = Instant::now();
        let (text, _, _) = ask(e, name, &r);
        times.push(t.elapsed());
        msgs.push((Role::Assistant, text.clone()));
        answers.push(text);
        if let Some(o) = other {
            // A different conversation in between must not leak into this one.
            ask(e, name, o);
        }
    }
    (answers, times)
}

#[test]
fn cached_conversation_is_byte_identical_to_uncached_and_isolated() {
    let Some(fx) = fixture("cached_conversation_is_byte_identical") else {
        return;
    };
    let mut cached = Engine::open(&fx.dir).unwrap();
    let mut plain = Engine::open(&fx.dir).unwrap();
    plain.set_cache_tokens(0); // no prompt reuse: every request starts a fresh session
    let (want, t_plain) = conversation(&mut plain, &fx.name, None);
    let (got, t_cached) = conversation(&mut cached, &fx.name, None);
    eprintln!("answers: {want:?}");
    eprintln!("per-turn time, no reuse: {t_plain:?}");
    eprintln!("per-turn time, reuse   : {t_cached:?}");
    assert_eq!(got, want, "reuse changed the answers");
    assert!(want.iter().all(|a| !a.is_empty()));
    // With an unrelated conversation in between every turn, the answers are still the same.
    let other = req(
        &[
            (Role::System, "You speak only about the moon."),
            (Role::User, "Name one fact about the moon."),
        ],
        30,
    );
    let (mixed, _) = conversation(&mut cached, &fx.name, Some(&other));
    assert_eq!(mixed, want, "another conversation leaked into this one");
}

// ---- through the HTTP server, over an in-memory stream ----

/// Reads a canned request; collects what is written; can start failing after `fail_after` bytes.
struct Duplex {
    input: Cursor<Vec<u8>>,
    out: Vec<u8>,
    fail_after: usize,
}
impl Read for Duplex {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        self.input.read(b)
    }
}
impl Write for Duplex {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        if self.out.len() >= self.fail_after {
            return Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe));
        }
        self.out.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn server(fx: &Fixture) -> Server<Engine> {
    let keys = KeyStore::parse(&key_line("t", "sk-test")).unwrap();
    Server::new(keys, Config::default(), Engine::open(&fx.dir).unwrap())
}

/// POSTs a chat body; returns (status, body text, bytes written).
fn post(s: &Server<Engine>, body: &str, fail_after: usize) -> (u16, String) {
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer sk-test\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let mut d = Duplex {
        input: Cursor::new(raw.into_bytes()),
        out: Vec::new(),
        fail_after,
    };
    s.handle(&mut d, 1_700_000_000);
    let text = String::from_utf8(d.out).expect("the response is UTF-8");
    let status = text.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap();
    (status, text)
}

fn body(model: &str, user: &str, max_tokens: usize, stream: bool) -> String {
    json::obj(vec![
        ("model", json::s(model)),
        (
            "messages",
            Value::Arr(vec![json::obj(vec![
                ("role", json::s("user")),
                ("content", json::s(user)),
            ])]),
        ),
        ("max_tokens", Value::Num(max_tokens as f64)),
        ("temperature", Value::Num(0.0)),
        ("stream", Value::Bool(stream)),
    ])
    .to_json()
}

/// The JSON of a non-streaming reply.
fn parse_reply(text: &str) -> Value {
    json::parse(text.split("\r\n\r\n").nth(1).unwrap()).unwrap()
}

/// (content, finish_reason) from a streamed reply, checking every event is JSON.
fn parse_stream(text: &str) -> (String, Option<String>) {
    let events = text.split("\r\n\r\n").nth(1).unwrap();
    let (mut content, mut finish) = (String::new(), None);
    for e in events.split("\n\n").filter(|e| !e.is_empty()) {
        let data = e.strip_prefix("data: ").expect("an SSE event");
        if data == "[DONE]" {
            continue;
        }
        let v = json::parse(data).expect("each chunk is JSON");
        let Some(Value::Arr(ch)) = v.get("choices") else {
            panic!("no choices in {data}")
        };
        if let Some(c) = ch[0].get("delta").and_then(|d| d.str("content")) {
            content.push_str(c);
        }
        if let Some(f) = ch[0].str("finish_reason") {
            finish = Some(f.to_string());
        }
    }
    (content, finish)
}

fn message_of(v: &Value) -> (String, String) {
    let Some(Value::Arr(ch)) = v.get("choices") else {
        panic!("no choices")
    };
    let c = ch[0].get("message").and_then(|m| m.str("content")).unwrap();
    (
        c.to_string(),
        ch[0].str("finish_reason").unwrap().to_string(),
    )
}

fn usage(v: &Value, key: &str) -> f64 {
    match v.get("usage").and_then(|u| u.get(key)) {
        Some(Value::Num(n)) => *n,
        _ => panic!("no usage.{key}"),
    }
}

#[test]
fn server_answers_streams_and_refuses() {
    let Some(fx) = fixture("server_answers_streams_and_refuses") else {
        return;
    };
    let s = server(&fx);
    let q = FRANCE[0].1;
    // A greedy answer.
    let (st, t) = post(&s, &body(&fx.name, q, 40, false), usize::MAX);
    assert_eq!(st, 200, "{t}");
    let v = parse_reply(&t);
    let (answer, finish) = message_of(&v);
    assert!(answer.contains("Paris"), "{answer:?}");
    assert_eq!(finish, "stop");
    let (p, c) = (usage(&v, "prompt_tokens"), usage(&v, "completion_tokens"));
    assert!((5.0..200.0).contains(&p) && (1.0..=40.0).contains(&c));
    assert_eq!(usage(&v, "total_tokens"), p + c);
    // max_tokens = 1 ends with length.
    let (_, t) = post(&s, &body(&fx.name, q, 1, false), usize::MAX);
    let v = parse_reply(&t);
    assert_eq!(message_of(&v).1, "length");
    assert_eq!(usage(&v, "completion_tokens"), 1.0);
    // The stream gives the same text, in a second request on the same model.
    let (st, t) = post(&s, &body(&fx.name, q, 40, true), usize::MAX);
    assert_eq!(st, 200);
    let (streamed, finish) = parse_stream(&t);
    assert_eq!(streamed, answer);
    assert_eq!(finish.as_deref(), Some("stop"));
    assert!(t.ends_with("data: [DONE]\n\n"));
    // An unknown model is refused before anything runs.
    let (st, t) = post(&s, &body("nope", q, 5, false), usize::MAX);
    assert_eq!(st, 404, "{t}");
    assert!(!t.contains(fx.dir.to_str().unwrap()));
}

#[test]
fn server_streams_hindi_and_emoji_cleanly() {
    let Some(fx) = fixture("server_streams_hindi_and_emoji_cleanly") else {
        return;
    };
    let s = server(&fx);
    let q = "नमस्ते! Reply with a short Hindi greeting (देवनागरी) and one emoji 🙂.";
    let (st, t) = post(&s, &body(&fx.name, q, 60, true), usize::MAX);
    assert_eq!(st, 200);
    // `post` already required the whole response to be valid UTF-8.
    let (streamed, finish) = parse_stream(&t);
    assert!(!streamed.is_empty());
    assert!(!streamed.contains('\u{FFFD}'), "{streamed:?}");
    assert!(finish.is_some());
    let (_, t) = post(&s, &body(&fx.name, q, 60, false), usize::MAX);
    assert_eq!(message_of(&parse_reply(&t)).0, streamed);
}

#[test]
fn server_stops_generating_when_the_client_disconnects() {
    let Some(fx) = fixture("server_stops_generating_when_the_client_disconnects") else {
        return;
    };
    let s = server(&fx);
    let q = "Count from 1 to 500, one number per line.";
    let t = Instant::now();
    // The stream breaks after the headers and the first few events (about 700 bytes).
    let (_, text) = post(&s, &body(&fx.name, q, 400, true), 700);
    let took = t.elapsed();
    eprintln!("disconnect handled in {took:?}, {} bytes", text.len());
    assert!(text.len() < 3000, "kept writing after the client left");
    // A full 400-token run would take far longer than the few tokens the server finished.
    let t = Instant::now();
    let (_, full) = post(&s, &body(&fx.name, q, 400, true), usize::MAX);
    let full_took = t.elapsed();
    eprintln!(
        "full 400-token stream: {full_took:?} ({} bytes)",
        full.len()
    );
    assert!(took < full_took / 3, "{took:?} vs {full_took:?}");
}

#[test]
fn several_slots_answer_together_as_one_after_the_other_would() {
    let Some(fx) = fixture("slots") else { return };
    let asks = [
        "Name three rivers.",
        "What is two plus two? Explain.",
        "Write one sentence about the moon.",
        "Say hello in Hindi.",
    ];
    let mut one = Engine::open(&fx.dir).unwrap();
    let want: Vec<String> = asks
        .iter()
        .map(|a| ask(&mut one, &fx.name, &req(&[(Role::User, a)], 40)).0)
        .collect();
    drop(one);
    let mut engine = Engine::open(&fx.dir).unwrap();
    engine.set_slots(3);
    assert_eq!(engine.slots(), 3);
    // All four at once through the lane, as the server does (three slots, so one waits its turn
    // inside the worker).
    let lane = engine.lane(&fx.name).unwrap().expect("a lane with slots");
    let got: Vec<String> = std::thread::scope(|s| {
        let hs: Vec<_> = asks
            .iter()
            .map(|a| {
                let (lane, r) = (&lane, req(&[(Role::User, a)], 40));
                s.spawn(move || {
                    let mut text = String::new();
                    lane(&r, &mut |p| {
                        text.push_str(p);
                        true
                    })
                    .unwrap();
                    text
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(got, want);
}
