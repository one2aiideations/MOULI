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
            ("भारत की राजधानी", &[146101, 31411, 108, 79238, 47809, 43647, 14925, 108, 31411, 250, 146821, 31411, 101, 43647]),
            ("இந்தியாவின் தலைநகரம்", &[147344, 20026, 101, 63400, 97, 99012, 107, 20026, 122, 147583, 99012, 102, 46354, 70597, 97, 147077, 31501, 230, 20026, 101, 146673, 148209, 146150, 46354]),
            ("It's 3.14159 and 2,000 items; don't stop.", &[2132, 594, 220, 18, 13, 16, 19, 16, 20, 24, 323, 220, 17, 11, 15, 15, 15, 3589, 26, 1513, 944, 2936, 13]),
            ("tab\tseparated\tvalues", &[6192, 84686, 49600, 45939]),
            ("ভারতের রাজধানী কী?", &[148222, 49128, 108, 147645, 58908, 72258, 35178, 108, 49128, 250, 147997, 49128, 101, 26927, 222, 35178, 243, 26927, 222, 30]),
            ("Mixed: Delhi दिल्ली சென்னை హైదరాబాద్ 123", &[86433, 25, 21996, 14925, 99, 42311, 110, 30484, 110, 43647, 70597, 248, 31501, 228, 147811, 63400, 102, 31501, 230, 93255, 117, 52798, 230, 150431, 149533, 31305, 122, 148977, 31305, 122, 150431, 52798, 235, 220, 16, 17, 18]),
        ],
    ),
    (
        "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        &[
            ("भारत की राजधानी", &[128000, 100600, 101753, 48909, 44747, 100303, 100675, 100486, 100306, 44747]),
            ("இந்தியாவின் தலைநகரம்", &[128000, 20627, 229, 20627, 101, 64500, 97, 100112, 107, 20627, 122, 20627, 113, 100112, 102, 47454, 71697, 97, 20627, 110, 32601, 230, 20627, 101, 20627, 243, 20627, 108, 20627, 106, 47454]),
            ("It's 3.14159 and 2,000 items; don't stop.", &[128000, 2181, 596, 220, 18, 13, 9335, 2946, 323, 220, 17, 11, 931, 3673, 26, 1541, 956, 3009, 13]),
            ("tab\tseparated\tvalues", &[128000, 6323, 85786, 50700, 47039]),
            ("ভারতের রাজধানী কী?", &[128000, 11372, 255, 50228, 108, 11372, 97, 60008, 73358, 36278, 108, 50228, 250, 11372, 100, 50228, 101, 28025, 222, 36278, 243, 28025, 222, 30]),
            ("Mixed: Delhi दिल्ली சென்னை హైదరాబాద్ 123", &[128000, 87533, 25, 22767, 100291, 100482, 100914, 44747, 71697, 248, 32601, 228, 20627, 102, 64500, 102, 32601, 230, 94355, 117, 53898, 230, 32405, 99, 32405, 108, 32405, 122, 32405, 105, 32405, 122, 32405, 99, 53898, 235, 220, 4513]),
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
