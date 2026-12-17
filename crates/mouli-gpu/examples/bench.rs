//! Time the device decoder: `bench MODEL.gguf [TOKENS]` prints milliseconds per token.
use mouli_gpu::Gpu;
use mouli_llm::{Model, Session};
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let Some(path) = a.get(1) else {
        eprintln!("usage: bench MODEL.gguf [TOKENS]");
        std::process::exit(2);
    };
    let n: usize = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(32);
    let mut model = Model::open(path).expect("open model");
    let gpu = Gpu::new().expect("GPU").decoder_only();
    println!("{:?}", gpu.info());
    println!("memory read speed: {:?} GB/s", gpu.bandwidth_gbps());
    model.set_backend(Arc::new(gpu));
    let t = Instant::now();
    let mut s = Session::new(&model, n + 8).expect("session");
    println!(
        "session (uploads weights the first time): {:?}",
        t.elapsed()
    );
    s.forward(1).expect("warm up");
    s.reset();
    let t = Instant::now();
    for i in 0..n {
        s.forward(1 + (i as u32 % 50)).expect("forward");
    }
    let e = t.elapsed();
    println!(
        "{n} tokens: {e:?} = {:.1} ms per token",
        e.as_secs_f64() * 1000.0 / n as f64
    );
}
