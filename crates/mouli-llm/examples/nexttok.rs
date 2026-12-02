//! Print the token ids of a prompt and the most likely next tokens with their probabilities:
//! `nexttok MODEL.gguf "text" [--chat] [N=8]` (`--chat` wraps the text as one user turn).
use mouli_llm::chat::{Message, Role, Template};
use mouli_llm::gguf::parse_header_only;
use mouli_llm::tokenizer::Tokenizer;
use mouli_llm::{Model, Session};
use std::io::Read;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (Some(path), Some(text)) = (a.get(1), a.get(2)) else {
        eprintln!("usage: nexttok MODEL.gguf \"text\" [--chat] [N]");
        std::process::exit(2);
    };
    let chat = a.iter().any(|x| x == "--chat");
    let n: usize = a.iter().skip(3).find_map(|x| x.parse().ok()).unwrap_or(8);
    let mut head = Vec::new();
    std::fs::File::open(path)
        .expect("open")
        .take(48 << 20)
        .read_to_end(&mut head)
        .expect("read");
    let g = parse_header_only(&head).expect("header");
    let tok = Tokenizer::from_gguf(&g).expect("tokenizer");
    let ids = if chat {
        let template = g.get_str("tokenizer.chat_template").ok().map(str::to_owned);
        let t = Template::detect(template.as_deref(), g.architecture().unwrap_or(""));
        let msgs = [Message {
            role: Role::User,
            content: text,
        }];
        tok.encode(&t.render(&msgs, true), false, true)
    } else {
        tok.encode_default(text)
    };
    println!("ids: {ids:?}");
    let model = Model::open(path).expect("model");
    let started = std::time::Instant::now();
    let mut s = Session::new(&model, ids.len() + 2).expect("session");
    let logits = s.prefill(&ids).expect("prefill").to_vec();
    eprintln!(
        "prefill {} tokens in {:.1}s",
        ids.len(),
        started.elapsed().as_secs_f64()
    );
    let max = logits.iter().copied().fold(f32::MIN, f32::max);
    let z: f64 = logits.iter().map(|l| f64::from(l - max).exp()).sum();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|x, y| logits[*y].total_cmp(&logits[*x]));
    for i in order.into_iter().take(n) {
        println!(
            "{i}\t{:.4}\t{:?}",
            f64::from(logits[i] - max).exp() / z,
            tok.decode(&[i as u32])
        );
    }
}
