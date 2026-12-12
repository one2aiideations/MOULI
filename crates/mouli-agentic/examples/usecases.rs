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

/// Whether the model uses Gemma 4's turn format (`MOULI_FORMAT=gemma4`) instead of ChatML.
fn gemma() -> bool {
    static G: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *G.get_or_init(|| std::env::var("MOULI_FORMAT").as_deref() == Ok("gemma4"))
}

/// The start and end of one turn in the model's format.
fn turn(role: &str) -> (String, &'static str) {
    if gemma() {
        let r = if role == "assistant" { "model" } else { role };
        (format!("<|turn>{r}\n"), "<turn|>\n")
    } else {
        (format!("<|im_start|>{role}\n"), "<|im_end|>\n")
    }
}

/// Turn the toolkit's plain transcript into the model's turns.
fn chatml(convo: &str) -> String {
    let (system, rest) = convo.split_once("\n\nUser: ").unwrap_or((convo, ""));
    let (a, b) = turn("system");
    let mut out = format!("{}{a}{system}{b}", if gemma() { "<bos>" } else { "" });
    // `rest` is "user text\nAssistant: ...\nTool result: ...\n..."
    let mut role = "user";
    let mut buf = String::new();
    let flush = |role: &str, buf: &mut String, out: &mut String| {
        if !buf.trim().is_empty() {
            let (a, b) = turn(role);
            out.push_str(&format!("{a}{}{b}", buf.trim_end()));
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
    out.push_str(&turn("assistant").0);
    out
}

impl ToolModel for Engine {
    fn complete(&mut self, conversation: &str) -> String {
        let text = chatml(conversation);
        let ids = self.tok.encode(&text, false, true);
        let stop: Vec<u32> = ["<|im_end|>", "<|endoftext|>", "<turn|>"]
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

/// Requests used only to profile which neurons fire; none is a scenario.
const PROFILE_REQUESTS: [&str; 12] = [
    "What is 17 times 23?",
    "Weather in Delhi please",
    "Remind me to call mom at 6pm",
    "Send a message to Ravi saying I'm late",
    "Tell me a joke",
    "भारत की राजधानी क्या है?",
    "Book a cab to the station",
    "வணக்கம், நீங்கள் யார்?",
    "హైదరాబాద్ లో వాతావరణం ఎలా ఉంది?",
    "How do I boil an egg?",
    "5*8 कितना होता है?",
    "Set an alarm for tomorrow 5am",
];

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
            // Mapped, not read: file-backed pages can be dropped under memory pressure, which
            // matters on a machine where the 5 GB model plus its sliced copy do not both fit.
            let mapped = mouli_llm::gguf::MappedGguf::open(path).expect("map model");
            let file = mapped.bytes();
            let analysis = mouli_slice::analysis::analyse_gguf(file).expect("analyse");
            // MOULI_SLICE_PLAN=profile ranks neurons by saliency on prompts that are NOT the
            // scenarios: the same system prompt with other requests.
            let mut cal: Option<mouli_slice::compensate::Calibration> = None;
            let importance: Vec<Vec<f64>> =
                if std::env::var("MOULI_SLICE_PLAN").as_deref() == Ok("profile") {
                    let full = Model::open(path).expect("model");
                    let system = mouli_agentic::toolkit::system_prompt(&Device::sample());
                    let prompts: Vec<String> = PROFILE_REQUESTS
                        .iter()
                        .map(|u| chatml(&format!("{system}\n\nUser: {u}")))
                        .collect();
                    // Not `profile_prompts`: the tool prompt is longer than its 512-token limit.
                    let cfg = full.config();
                    let mut profiler = mouli_slice::profile::Profiler::new(cfg.n_layer, cfg.n_ff)
                        .expect("profiler");
                    // The tool prompt is the same in every request, so it is read once; each request
                    // then adds only its own tokens to the profile.
                    let all: Vec<Vec<u32>> =
                        prompts.iter().map(|p| tok.encode(p, false, true)).collect();
                    let common = all.iter().skip(1).fold(all[0].len(), |c, o| {
                        c.min(all[0].iter().zip(o).take_while(|(x, y)| x == y).count())
                    });
                    // MOULI_SLICE_COMP=1 also keeps the activations to refit the kept down weights.
                    if std::env::var_os("MOULI_SLICE_COMP").is_some() {
                        cal = Some(
                            mouli_slice::compensate::Calibration::new(cfg.n_layer, cfg.n_ff, 1000)
                                .expect("calibration"),
                        );
                    }
                    let longest = all.iter().map(Vec::len).max().unwrap_or(1);
                    let mut sess = Session::new(&full, longest).expect("session");
                    mouli_slice::ActivationSink::begin_prompt(&mut profiler);
                    if let Some(c) = cal.as_mut() {
                        mouli_slice::ActivationSink::begin_prompt(c);
                    }
                    sess.prefill_observed(&all[0][..common], &mut |l, a| {
                        let c = cal
                            .as_mut()
                            .is_none_or(|c| mouli_slice::ActivationSink::observe(c, l, a).is_ok());
                        c && mouli_slice::ActivationSink::observe(&mut profiler, l, a).is_ok()
                    })
                    .expect("profile");
                    let mut n = common;
                    for ids in &all {
                        sess.truncate(common).expect("rewind");
                        mouli_slice::ActivationSink::begin_prompt(&mut profiler);
                        if let Some(c) = cal.as_mut() {
                            mouli_slice::ActivationSink::begin_prompt(c);
                        }
                        sess.prefill_observed(&ids[common..], &mut |l, a| {
                            let c = cal.as_mut().is_none_or(|c| {
                                mouli_slice::ActivationSink::observe(c, l, a).is_ok()
                            });
                            c && mouli_slice::ActivationSink::observe(&mut profiler, l, a).is_ok()
                        })
                        .expect("profile");
                        n += ids.len() - common;
                    }
                    eprintln!("profiled {n} tokens on {} prompts", prompts.len());
                    mouli_slice::analysis::saliency_scores(&profiler, &analysis).expect("scores")
                } else {
                    analysis.iter().map(|a| a.out_norm.clone()).collect()
                };
            let plan = mouli_slice::plan::make_plan_from_importance(
                &importance,
                keep,
                mouli_slice::plan::Rule::Uniform,
            )
            .expect("plan");
            let corrections: Option<Vec<Vec<f32>>> = cal.as_ref().map(|c| {
                let comps = mouli_slice::compensate::compensate_gguf(file, c, &plan.keep, 4)
                    .expect("compensate");
                let mean = comps.iter().map(|c| c.error_after).sum::<f64>() / comps.len() as f64;
                eprintln!(
                    "compensation fitted; mean held-out error {mean:.3} of the removed output"
                );
                comps.into_iter().map(|c| c.correction).collect()
            });
            // The calibration activations (about 1.5 GB for Gemma) are no longer needed.
            drop(cal);
            let down_type = match std::env::var("MOULI_SLICE_DOWN").as_deref() {
                Ok("q4_0") => mouli_slice::gguf_slice::DownType::Q4_0,
                Ok("q5_0") => mouli_slice::gguf_slice::DownType::Q5_0,
                _ => mouli_slice::gguf_slice::DownType::Q8_0,
            };
            let out = mouli_slice::gguf_slice::slice_gguf_compensated_owned(
                file,
                &plan.keep,
                down_type,
                corrections.unwrap_or_default(),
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
