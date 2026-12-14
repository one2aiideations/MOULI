//! Generate the same tokens on the CPU and on the GPU: `compare MODEL.gguf [TOKENS]`.
use mouli_gpu::Gpu;
use mouli_llm::tokenizer::Tokenizer;
use mouli_llm::{Model, Sampler, Session};
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let Some(path) = a.get(1) else {
        eprintln!("usage: compare MODEL.gguf [TOKENS]");
        std::process::exit(2);
    };
    let n: usize = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(16);
    let mut model = Model::open(path).expect("open model");
    let tok = Tokenizer::from_gguf(model.gguf()).expect("tokenizer");
    let prompt = tok.encode("The three primary colours are", true, false);
    let run = |model: &Model| {
        let mut s = Session::new(model, 256).expect("session");
        let t = Instant::now();
        let out = s
            .generate(&prompt, n, &mut Sampler::greedy(), &[])
            .expect("generate");
        (out, t.elapsed())
    };
    let (cpu, t_cpu) = run(&model);
    let gpu = Gpu::new().expect("GPU");
    println!("GPU: {:?}", gpu.info());
    model.set_backend(Arc::new(gpu));
    let (_, t_first) = run(&model);
    println!("gpu first run (uploads the weights): {t_first:?}");
    let (dev, t_gpu) = run(&model);
    println!("cpu {t_cpu:?}: {:?}", tok.decode(&cpu));
    println!("gpu {t_gpu:?}: {:?}", tok.decode(&dev));
    println!("same tokens: {}", cpu == dev);
}
