//! The tokenizer and the chat formats against the real model files.
//!
//! The model files are large and are not in the repository. Set `MOULI_TEST_MODEL_DIR` to a folder
//! holding any of the files named below; models that are not there are skipped (and said so), so
//! the test passes on a machine without them.
//!
//! ```text
//! MOULI_TEST_MODEL_DIR=/path/to/models cargo test -p mouli-llm --test real_models -- --nocapture
//! ```

use mouli_llm::chat::{Message, Role, Template};
use mouli_llm::gguf::{parse_header_only, Gguf};
use mouli_llm::tokenizer::Tokenizer;
use std::io::Read;
use std::path::PathBuf;

/// (file name, the format its chat template must be detected as, a marker that starts its prompt,
/// the marker that ends an answer).
const MODELS: [(&str, Template, &str, &str); 3] = [
    (
        "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        Template::ChatMl,
        "<|im_start|>",
        "<|im_end|>",
    ),
    (
        "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        Template::Llama3,
        "<|begin_of_text|>",
        "<|eot_id|>",
    ),
    (
        "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        Template::Llama3,
        "<|begin_of_text|>",
        "<|eot_id|>",
    ),
];

/// The metadata of a model, read from the start of the file (the tokenizer is a few megabytes).
fn load(file: &str) -> Option<(Gguf, Tokenizer)> {
    let dir = PathBuf::from(std::env::var_os("MOULI_TEST_MODEL_DIR")?);
    let path = dir.join(file);
    let mut head = Vec::new();
    std::fs::File::open(&path)
        .ok()?
        .take(48 << 20)
        .read_to_end(&mut head)
        .ok()?;
    let g = parse_header_only(&head).expect("the header of a real model parses");
    let t = Tokenizer::from_gguf(&g).expect("a real model's tokenizer builds");
    Some((g, t))
}

fn for_each_model(mut check: impl FnMut(&str, &Gguf, &Tokenizer, Template, &str, &str)) -> usize {
    let mut ran = 0;
    for (file, template, open, close) in MODELS {
        match load(file) {
            Some((g, t)) => {
                check(file, &g, &t, template, open, close);
                ran += 1;
            }
            None => eprintln!("skipped {file}: set MOULI_TEST_MODEL_DIR to a folder that holds it"),
        }
    }
    ran
}

#[test]
fn text_round_trips_through_each_real_tokenizer() {
    let texts = [
        "",
        "Hello, world!",
        "  leading and trailing spaces  ",
        "line one\nline two\n\n\tindented\r\nwindows line",
        "fn main() { println!(\"{}\", 1 + 2); } // code",
        "Numbers 3.14159 and 1,000,000 and 0xDEADBEEF",
        "नमस्ते दुनिया",
        "你好，世界",
        "Emoji 🙂🚀 and accents: café naïve Zürich",
        "<|not a special token|> stays plain text",
        &"repeat ".repeat(200),
    ];
    let ran = for_each_model(|file, _, t, _, _, _| {
        for text in texts {
            let ids = t.encode(text, false, false);
            assert_eq!(t.decode(&ids), text, "{file}: round trip of {text:?}");
            if !text.is_empty() {
                assert!(!ids.is_empty(), "{file}: {text:?} gave no tokens");
            }
        }
    });
    eprintln!("tokenizer round trip checked on {ran} real model(s)");
}

#[test]
fn each_models_chat_format_is_detected_and_its_markers_are_single_tokens() {
    let ran = for_each_model(|file, g, t, template, open, close| {
        let chat_template = g.get_str("tokenizer.chat_template").ok();
        let arch = g.architecture().expect("architecture");
        assert_eq!(Template::detect(chat_template, arch), template, "{file}");
        // The markers the format writes are one token each when read as special tokens, and plain
        // text (several tokens) when not.
        for marker in [open, close] {
            assert_eq!(
                t.encode(marker, false, true).len(),
                1,
                "{file}: {marker} as a special token"
            );
            assert!(
                t.encode(marker, false, false).len() > 1,
                "{file}: {marker} as plain text"
            );
        }
        // A rendered conversation encodes with exactly as many special tokens as markers written.
        let conversation = [
            Message {
                role: Role::System,
                content: "Be brief.",
            },
            Message {
                role: Role::User,
                content: "What is 2+2?",
            },
            Message {
                role: Role::Assistant,
                content: "4.",
            },
            Message {
                role: Role::User,
                content: "And 3+3?",
            },
        ];
        let text = template.render(&conversation, true);
        let ids = t.encode(&text, false, true);
        let marker_id = t.encode(close, false, true)[0];
        let wrote = text.matches(close).count();
        assert_eq!(
            ids.iter().filter(|i| **i == marker_id).count(),
            wrote,
            "{file}: {close} tokens"
        );
        assert_eq!(
            ids[0],
            t.encode(open, false, true)[0],
            "{file}: starts with {open}"
        );
        // The text between the markers survives: decoding drops the markers but keeps the words.
        let words = t.decode(&ids);
        for w in ["Be brief.", "What is 2+2?", "And 3+3?"] {
            assert!(words.contains(w), "{file}: {w:?} missing from {words:?}");
        }
        // And the stop strings are the closing marker, so a reply is cut where the model ends it.
        assert!(template.stop_strings().contains(&close), "{file}");
    });
    eprintln!("chat formats checked on {ran} real model(s)");
}

/// Token ids that llama.cpp (build b12628, `llama-tokenize --ids`) gives for the same text. Our
/// tokenizer must agree exactly, or the model reads different tokens than it was trained on.
type IdCases = &'static [(&'static str, &'static [u32])];

const LLAMACPP_IDS: [(&str, IdCases); 2] = [
    (
        "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        &[
            (
                "भारत की राजधानी",
                &[
                    146101, 31411, 108, 79238, 47809, 43647, 14925, 108, 31411, 250, 146821, 31411,
                    101, 43647,
                ],
            ),
            (
                "இந்தியாவின் தலைநகரம்",
                &[
                    147344, 20026, 101, 63400, 97, 99012, 107, 20026, 122, 147583, 99012, 102,
                    46354, 70597, 97, 147077, 31501, 230, 20026, 101, 146673, 148209, 146150,
                    46354,
                ],
            ),
            (
                "It's 3.14159 and 2,000 items; don't stop.",
                &[
                    2132, 594, 220, 18, 13, 16, 19, 16, 20, 24, 323, 220, 17, 11, 15, 15, 15, 3589,
                    26, 1513, 944, 2936, 13,
                ],
            ),
            ("tab\tseparated\tvalues", &[6192, 84686, 49600, 45939]),
            (
                "ভারতের রাজধানী কী?",
                &[
                    148222, 49128, 108, 147645, 58908, 72258, 35178, 108, 49128, 250, 147997,
                    49128, 101, 26927, 222, 35178, 243, 26927, 222, 30,
                ],
            ),
            (
                "Mixed: Delhi दिल्ली சென்னை హైదరాబాద్ 123",
                &[
                    86433, 25, 21996, 14925, 99, 42311, 110, 30484, 110, 43647, 70597, 248, 31501,
                    228, 147811, 63400, 102, 31501, 230, 93255, 117, 52798, 230, 150431, 149533,
                    31305, 122, 148977, 31305, 122, 150431, 52798, 235, 220, 16, 17, 18,
                ],
            ),
        ],
    ),
    (
        "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        &[
            (
                "भारत की राजधानी",
                &[
                    128000, 100600, 101753, 48909, 44747, 100303, 100675, 100486, 100306, 44747,
                ],
            ),
            (
                "இந்தியாவின் தலைநகரம்",
                &[
                    128000, 20627, 229, 20627, 101, 64500, 97, 100112, 107, 20627, 122, 20627, 113,
                    100112, 102, 47454, 71697, 97, 20627, 110, 32601, 230, 20627, 101, 20627, 243,
                    20627, 108, 20627, 106, 47454,
                ],
            ),
            (
                "It's 3.14159 and 2,000 items; don't stop.",
                &[
                    128000, 2181, 596, 220, 18, 13, 9335, 2946, 323, 220, 17, 11, 931, 3673, 26,
                    1541, 956, 3009, 13,
                ],
            ),
            (
                "tab\tseparated\tvalues",
                &[128000, 6323, 85786, 50700, 47039],
            ),
            (
                "ভারতের রাজধানী কী?",
                &[
                    128000, 11372, 255, 50228, 108, 11372, 97, 60008, 73358, 36278, 108, 50228,
                    250, 11372, 100, 50228, 101, 28025, 222, 36278, 243, 28025, 222, 30,
                ],
            ),
            (
                "Mixed: Delhi दिल्ली சென்னை హైదరాబాద్ 123",
                &[
                    128000, 87533, 25, 22767, 100291, 100482, 100914, 44747, 71697, 248, 32601,
                    228, 20627, 102, 64500, 102, 32601, 230, 94355, 117, 53898, 230, 32405, 99,
                    32405, 108, 32405, 122, 32405, 105, 32405, 122, 32405, 99, 53898, 235, 220,
                    4513,
                ],
            ),
        ],
    ),
];

#[test]
fn token_ids_equal_llamacpp_including_indic_scripts() {
    let mut ran = 0;
    for (file, cases) in LLAMACPP_IDS {
        let Some((_, tok)) = load(file) else { continue };
        for (text, want) in cases {
            assert_eq!(tok.encode_default(text), *want, "{file}: {text:?}");
        }
        ran += 1;
    }
    eprintln!("token ids against llama.cpp checked on {ran} real model(s)");
}

/// What llama.cpp (b12628, `llama-server` with `n_probs`) gives as the top next-token
/// probabilities after a prompt: (model file, prompt, [(token id, probability)]).
type TopCase = (&'static str, &'static str, &'static [(u32, f64)]);

const LLAMACPP_TOP: [TopCase; 3] = [
    (
        "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "The capital of France is",
        &[
            (12095, 0.3381),
            (264, 0.0535),
            (7407, 0.0505),
            (1304, 0.0467),
        ],
    ),
    (
        "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        "The capital of France is",
        &[
            (12366, 0.6230),
            (264, 0.0645),
            (539, 0.0440),
            (1131, 0.0259),
        ],
    ),
    (
        "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        "भारत की राजधानी",
        &[
            (117569, 0.3339),
            (100282, 0.0951),
            (100291, 0.0862),
            (48909, 0.0660),
        ],
    ),
];

/// The two engines round differently (llama.cpp also rounds its activations to 8 bits), so exact
/// equality of generated text is the wrong test. The right one: same most likely token, same four
/// most likely tokens, probabilities within 0.03.
#[test]
fn next_token_distribution_agrees_with_llamacpp() {
    let Some(dir) = std::env::var_os("MOULI_TEST_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set MOULI_TEST_MODEL_DIR");
        return;
    };
    let mut ran = 0;
    for (file, prompt, want) in LLAMACPP_TOP {
        let path = dir.join(file);
        if !path.exists() {
            eprintln!("skipped {file}");
            continue;
        }
        let (_, tok) = load(file).expect("tokenizer");
        let model = mouli_llm::Model::open(&path).expect("model");
        let ids = tok.encode_default(prompt);
        let mut session = mouli_llm::Session::new(&model, ids.len() + 2).expect("session");
        let logits = session.prefill(&ids).expect("prefill").to_vec();
        let max = logits.iter().copied().fold(f32::MIN, f32::max);
        let sum: f64 = logits.iter().map(|l| f64::from(l - max).exp()).sum();
        let prob = |i: usize| f64::from(logits[i] - max).exp() / sum;
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
        let ours: Vec<u32> = order.iter().take(want.len()).map(|i| *i as u32).collect();
        assert_eq!(ours[0], want[0].0, "{file} {prompt:?}: most likely token");
        let mut a = ours.clone();
        let mut b: Vec<u32> = want.iter().map(|w| w.0).collect();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "{file} {prompt:?}: the four most likely tokens");
        for (id, p) in want {
            let q = prob(*id as usize);
            assert!(
                (q - p).abs() < 0.03,
                "{file} {prompt:?}: token {id}: ours {q:.4} vs {p:.4}"
            );
        }
        ran += 1;
    }
    eprintln!("next-token distribution checked against llama.cpp on {ran} case(s)");
}

/// Partial loading: a model streamed from the file with a small byte budget gives the same
/// logits as the fully mapped model, while holding no more than the budget.
#[test]
fn a_streamed_model_equals_a_fully_loaded_one_within_its_budget() {
    let Some(dir) = std::env::var_os("MOULI_TEST_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set MOULI_TEST_MODEL_DIR");
        return;
    };
    let path = dir.join("Llama-3.2-1B-Instruct-Q4_K_M.gguf");
    if !path.exists() {
        eprintln!("skipped: model not present");
        return;
    }
    let (_, tok) = load("Llama-3.2-1B-Instruct-Q4_K_M.gguf").expect("tokenizer");
    let ids = tok.encode_default("The capital of France is");
    let full = mouli_llm::Model::open(&path).expect("model");
    let want = mouli_llm::Session::new(&full, ids.len() + 2)
        .expect("session")
        .prefill(&ids)
        .expect("prefill")
        .to_vec();
    // The largest tensor is the 128256 x 2048 embedding (about 150 MB at Q4_K/Q6_K); a budget of
    // 200 MB holds a layer or two at a time but not the whole 800 MB model.
    let budget = 200 << 20;
    let streamed = mouli_llm::Model::open_streamed(&path, budget).expect("streamed model");
    let got = mouli_llm::Session::new(&streamed, ids.len() + 2)
        .expect("session")
        .prefill(&ids)
        .expect("prefill")
        .to_vec();
    assert_eq!(
        got, want,
        "streamed logits must equal the full load exactly"
    );
    let st = streamed.stream_stats().expect("streaming stats");
    eprintln!("streamed: {st:?}");
    assert!(
        st.peak_bytes <= budget,
        "peak {} over budget",
        st.peak_bytes
    );
    assert!(st.evictions > 0, "the budget should force evictions");
}

const GEMMA4: &str = "gemma-4-E4B-it-Q4_K_M.gguf";

/// Token ids llama.cpp (b12628, `/tokenize` with special parsing) gives for the Gemma 4 vocabulary.
const GEMMA4_IDS: [(&str, &[u32]); 11] = [
    ("The capital of France is", &[2, 818, 5279, 529, 7001, 563]),
    (
        "भारत की राजधानी क्या है?",
        &[2, 34782, 1165, 65103, 5234, 820, 236881],
    ),
    (
        "தமிழ்நாட்டின் தலைநகரம் என்ன?",
        &[2, 124546, 30592, 68345, 225680, 23503, 28694, 236881],
    ),
    (
        "తెలంగాణ రాజధాని ఏది?",
        &[
            2, 237151, 60524, 17666, 238326, 60749, 238056, 19857, 25497, 19501, 236881,
        ],
    ),
    (
        "Hello,  world!\n\nNew line\tTab   spaces",
        &[
            2, 9259, 236764, 138, 12392, 236888, 108, 4199, 1757, 255968, 7874, 139, 35220,
        ],
    ),
    (
        "fn main() { println!(\"{}\", 1 + 2); }",
        &[
            2, 15059, 1689, 825, 642, 32374, 183228, 236743, 236770, 900, 236743, 236778, 626, 682,
        ],
    ),
    (
        "emoji 😀 and café naïve",
        &[2, 67906, 163543, 532, 33443, 120362],
    ),
    ("Line1\n\n\n\nLine5", &[2, 4539, 236770, 110, 4539, 236810]),
    (
        "  leading and trailing  ",
        &[2, 138, 26016, 532, 45330, 138],
    ),
    (
        "2+2 = 4, 3.14159 and 1,000,000",
        &[
            2, 236778, 236862, 236778, 578, 236743, 236812, 236764, 236743, 236800, 236761, 236770,
            236812, 236770, 236810, 236819, 532, 236743, 236770, 236764, 236771, 236771, 236771,
            236764, 236771, 236771, 236771,
        ],
    ),
    (
        "<|turn>user\nहाय<turn|>\n<|turn>model\n",
        &[2, 105, 2364, 107, 20197, 106, 107, 105, 4368, 107],
    ),
];

#[test]
fn gemma4_token_ids_equal_llamacpp() {
    let Some((_, tok)) = load(GEMMA4) else {
        eprintln!("skipped: Gemma 4 model not present");
        return;
    };
    for (text, want) in GEMMA4_IDS {
        assert_eq!(tok.encode(text, true, true), want, "{text:?}");
    }
}

/// The next-token distribution of Gemma 4 E4B (Q4_K_M) after a plain prompt and after an Indic
/// chat turn, against llama.cpp. The architecture (per-layer embeddings, shared key/value layers,
/// sliding and global attention, logit cap) is checked end to end by this.
#[test]
fn gemma4_next_token_distribution_agrees_with_llamacpp() {
    let Some(dir) = std::env::var_os("MOULI_TEST_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set MOULI_TEST_MODEL_DIR");
        return;
    };
    let path = dir.join(GEMMA4);
    if !path.exists() {
        eprintln!("skipped: Gemma 4 model not present");
        return;
    }
    let (g, tok) = load(GEMMA4).expect("tokenizer");
    let template = Template::detect(g.get_str("tokenizer.chat_template").ok(), "gemma4");
    assert_eq!(template, Template::Gemma4);
    let chat = tok.encode(
        &template.render(
            &[Message {
                role: Role::User,
                content: "भारत की राजधानी क्या है?",
            }],
            true,
        ),
        false,
        true,
    );
    let model = mouli_llm::Model::open(&path).expect("model");
    type Case<'a> = (Vec<u32>, &'a [(u32, f64)]);
    let cases: [Case; 2] = [
        (
            tok.encode("The capital of France is", true, false),
            &[
                (9079, 0.99626),
                (5213, 0.00254),
                (1390, 0.00021),
                (236881, 0.00019),
            ],
        ),
        (chat, &[(34782, 1.0)]),
    ];
    for (ids, want) in cases {
        let mut session = mouli_llm::Session::new(&model, ids.len() + 2).expect("session");
        let logits = session.prefill(&ids).expect("prefill").to_vec();
        let max = logits.iter().copied().fold(f32::MIN, f32::max);
        let sum: f64 = logits.iter().map(|l| f64::from(l - max).exp()).sum();
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
        assert_eq!(order[0] as u32, want[0].0, "most likely token");
        let mut a: Vec<u32> = order.iter().take(want.len()).map(|i| *i as u32).collect();
        let mut b: Vec<u32> = want.iter().map(|w| w.0).collect();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "the most likely tokens");
        for (id, p) in want {
            let q = f64::from(logits[*id as usize] - max).exp() / sum;
            assert!((q - p).abs() < 0.01, "token {id}: ours {q:.5} vs {p:.5}");
        }
    }
}

#[test]
fn gemma4_batched_prompt_reading_equals_token_by_token() {
    let Some(dir) = std::env::var_os("MOULI_TEST_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set MOULI_TEST_MODEL_DIR");
        return;
    };
    let path = dir.join(GEMMA4);
    if !path.exists() {
        eprintln!("skipped: Gemma 4 model not present");
        return;
    }
    let model = mouli_llm::Model::open(&path).expect("model");
    let prompt = [2u32, 9079, 5213, 1390, 236881, 34782, 1109];
    let mut a = mouli_llm::Session::new(&model, 16).expect("session");
    let batched = a.prefill(&prompt).expect("prefill").to_vec();
    let mut b = mouli_llm::Session::new(&model, 16).expect("session");
    let mut stepwise = Vec::new();
    for &t in &prompt {
        stepwise = b.forward(t).expect("forward").to_vec();
    }
    let worst = batched
        .iter()
        .zip(&stepwise)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(worst < 2e-2, "logits differ by {worst}");
}

#[test]
fn gemma4_streamed_with_a_small_budget_equals_fully_loaded() {
    let Some(dir) = std::env::var_os("MOULI_TEST_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set MOULI_TEST_MODEL_DIR");
        return;
    };
    let path = dir.join(GEMMA4);
    if !path.exists() {
        eprintln!("skipped: Gemma 4 model not present");
        return;
    }
    let prompt = [2u32, 9079, 5213, 1390];
    let full = mouli_llm::Model::open(&path).expect("model");
    let streamed = mouli_llm::Model::open_streamed(&path, 400 << 20).expect("streamed");
    let mut a = mouli_llm::Session::new(&full, 8).expect("session");
    let mut b = mouli_llm::Session::new(&streamed, 8).expect("session");
    let (x, y) = (
        a.prefill(&prompt).expect("a").to_vec(),
        b.prefill(&prompt).expect("b").to_vec(),
    );
    assert_eq!(x, y, "streamed logits must equal the loaded ones");
}
