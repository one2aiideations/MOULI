//! Run the offline use-case package against a real GGUF model with our own engine:
//! `cargo run --release -p mouli-agentic --example usecases -- MODEL.gguf [scenario-id]`
//! The model sees the Qwen/ChatML turn format; every scenario starts a fresh session.
use mouli_agentic::toolkit::{run, scenarios, Device, Model as ToolModel};
use mouli_llm::gguf::parse_header_only;
use mouli_llm::tokenizer::Tokenizer;
use mouli_llm::{Model, Sampler, Session};
use std::io::Read;

struct Engine {
    #[allow(dead_code)]
    model: &'static Model,
    tok: Tokenizer,
    /// Tokens whose cache the session already holds, and the session itself.
    seen: Vec<u32>,
    sess: Option<Session<'static>>,
}

/// Turn the toolkit's plain transcript into ChatML turns.
fn chatml(convo: &str) -> String {
    let (system, rest) = convo.split_once("\n\nUser: ").unwrap_or((convo, ""));
    let mut out = format!("<|im_start|>system\n{system}<|im_end|>\n");
    // `rest` is "user text\nAssistant: ...\nTool result: ...\n..."
    let mut role = "user";
    let mut buf = String::new();
    let flush = |role: &str, buf: &mut String, out: &mut String| {
        if !buf.trim().is_empty() {
            out.push_str(&format!(
                "<|im_start|>{role}\n{}<|im_end|>\n",
                buf.trim_end()
            ));
        }
        buf.clear();
    };
    for line in rest.lines() {
        let (r, text) = if let Some(t) = line.strip_prefix("Assistant: ") {
            ("assistant", t.to_string())
        } else if let Some(t) = line.strip_prefix("Tool result: ") {
            ("user", format!("<tool_response>\n{t}\n</tool_response>"))
        } else if let Some(t) = line.strip_prefix("Tool error: ") {
            ("user", format!("<tool_response>\n{t}\n</tool_response>"))
        } else {
            (role, line.to_string())
        };
        if r != role {
            flush(role, &mut buf, &mut out);
            role = r;
        }
        buf.push_str(&text);
        buf.push('\n');
    }
    flush(role, &mut buf, &mut out);
    out.push_str("<|im_start|>assistant\n");
    out
}

impl ToolModel for Engine {
    fn complete(&mut self, conversation: &str) -> String {
        let text = chatml(conversation);
        let ids = self.tok.encode(&text, false, true);
        let stop: Vec<u32> = ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|s| self.tok.id_of(s))
            .collect();
        let sess = self.sess.as_mut().expect("session");
        let out = sess
            .generate_cached(&mut self.seen, &ids, 200, &mut Sampler::greedy(), &stop)
            .expect("generate");
        let reply = self.tok.decode(&out).trim().to_string();
        if std::env::var_os("VERBOSE").is_some() {
            eprintln!("  prompt tokens {} -> {reply:?}", ids.len());
        }
        reply
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let Some(path) = a.get(1) else {
        eprintln!("usage: usecases MODEL.gguf [scenario-id]");
        std::process::exit(2);
    };
    let only = a.get(2);
    let mut head = Vec::new();
    std::fs::File::open(path)
        .expect("open")
        .take(48 << 20)
        .read_to_end(&mut head)
        .expect("read");
    let tok = Tokenizer::from_gguf(&parse_header_only(&head).expect("header")).expect("tokenizer");
    // The model lives for the whole run; leaking it gives the session a 'static borrow.
    // MOULI_SLICE_KEEP=0.6 first cuts each layer's feed-forward width to that fraction, keeping the
    // neurons whose down-projection columns have the largest norm (a weights-only plan).
    let model = match std::env::var("MOULI_SLICE_KEEP")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
    {
        Some(keep) => {
            let file = std::fs::read(path).expect("read model");
            let analysis = mouli_slice::analysis::analyse_gguf(&file).expect("analyse");
            let importance: Vec<Vec<f64>> = analysis.iter().map(|a| a.out_norm.clone()).collect();
            let plan = mouli_slice::plan::make_plan_from_importance(
                &importance,
                keep,
                mouli_slice::plan::Rule::Uniform,
            )
            .expect("plan");
            let out = mouli_slice::gguf_slice::slice_gguf(
                &file,
                &plan.keep,
                mouli_slice::gguf_slice::DownType::Q8_0,
            )
            .expect("slice");
            eprintln!(
                "sliced to {} of {} neurons: {} MB -> {} MB",
                out.d_ff_after,
                out.d_ff_before,
                out.bytes_before / 1_000_000,
                out.bytes_after / 1_000_000
            );
            Model::from_bytes(out.bytes).expect("sliced model")
        }
        None => Model::open(path).expect("model"),
    };
    let model: &'static Model = Box::leak(Box::new(model));
    let mut eng = Engine {
        model,
        tok,
        seen: Vec::new(),
        sess: Some(Session::new(model, 2048).expect("session")),
    };
    let dev = Device::sample();
    let (mut pass, mut total) = (0, 0);
    for s in scenarios()
        .iter()
        .filter(|s| only.is_none_or(|o| o == s.id))
    {
        let t = std::time::Instant::now();
        let sc = run(s, &dev, &mut eng);
        total += 1;
        if sc.passed() {
            pass += 1;
        }
        println!(
            "{:<14} {} tool={} args={} grounded={} lang={} reply={} rounds={} {:.0}s {:?}",
            s.id,
            if sc.passed() { "PASS" } else { "FAIL" },
            sc.tool_ok,
            sc.args_valid,
            sc.grounded,
            sc.reply_lang_ok,
            sc.reply_ok,
            sc.rounds,
            t.elapsed().as_secs_f32(),
            sc.notes
        );
    }
    println!("{pass}/{total} passed");
}
