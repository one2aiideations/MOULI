//! Token ids for each line read from standard input, as the model's own tokenizer would make them:
//! `printf 'one line\nanother\n' | cargo run --release -p mouli-llm --example tokids -- MODEL.gguf`.
//! Prints one `[id, id, ...]` per line, in the format of `llama-tokenize --ids`.
use mouli_llm::gguf::parse_header_only;
use mouli_llm::tokenizer::Tokenizer;
use std::io::{BufRead, Read};

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: tokids MODEL.gguf < lines");
    let mut head = Vec::new();
    std::fs::File::open(&path)
        .expect("open")
        .take(48 << 20)
        .read_to_end(&mut head)
        .expect("read");
    let tok = Tokenizer::from_gguf(&parse_header_only(&head).expect("header")).expect("tokenizer");
    for line in std::io::stdin().lock().lines() {
        let ids = tok.encode_default(&line.expect("line"));
        println!("{ids:?}");
    }
}
