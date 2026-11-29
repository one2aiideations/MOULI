//! Greedy output of our engine for a raw prompt, to compare with a reference run:
//! `cargo run --release -p mouli-llm --example parity -- MODEL.gguf "The capital of France is" [N]`
//! Prints the prompt token ids, the generated token ids and the text.
use mouli_llm::gguf::parse_header_only;
use std::io::Read;
use mouli_llm::tokenizer::Tokenizer;
use mouli_llm::{Model, Sampler, Session};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (Some(path), Some(prompt)) = (a.get(1), a.get(2)) else {
        eprintln!("usage: parity MODEL.gguf PROMPT [N=24]");
        std::process::exit(2);
    };
    let n: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(24);
    // The header (with the tokenizer) is in the first few megabytes.
    let mut head = Vec::new();
    std::fs::File::open(path)
        .expect("open")
        .take(48 << 20)
        .read_to_end(&mut head)
        .expect("read");
    let g = parse_header_only(&head).expect("header");
    let tok = Tokenizer::from_gguf(&g).expect("tokenizer");
    let model = Model::open(path).expect("model");
    let ids = tok.encode_default(prompt);
    println!("prompt tokens: {ids:?}");
    let mut s = Session::new(&model, ids.len() + n + 1).expect("session");
    let out = s
        .generate(&ids, n, &mut Sampler::greedy(), &[])
        .expect("generate");
    println!("generated tokens: {out:?}");
    println!("text: {}", tok.decode(&out));
}
