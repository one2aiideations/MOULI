//! Time one quantised matrix-vector product: `kbench [q4k|q6k] [ROWS] [COLS] [ITERS]`.
use mouli_llm::gguf::GgmlType;
use mouli_llm::quant::{matmat, matvec};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let kind = a.get(1).map_or("q4k", String::as_str);
    let num = |i: usize, d: usize| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (rows, cols, iters) = (num(2, 8960), num(3, 1536), num(4, 20));
    let (ty, bs, be) = if kind == "q6k" {
        (GgmlType::Q6_K, 210, 256)
    } else {
        (GgmlType::Q4_K, 144, 256)
    };
    let mut bytes = vec![0u8; rows * cols / be * bs];
    let mut s = 12345u32;
    for (i, b) in bytes.iter_mut().enumerate() {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *b = (s >> 24) as u8;
        // a small positive f16 scale at the block's d / dmin positions
        let p = i % bs;
        if (ty == GgmlType::Q4_K && p < 4) || (ty == GgmlType::Q6_K && p >= 208) {
            *b = if p % 2 == 0 { 0x00 } else { 0x2c };
        }
    }
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
        .collect();
    let mut out = vec![0.0f32; rows];
    matvec(ty, &bytes, rows, cols, &x, &mut out).unwrap();
    let t = Instant::now();
    for _ in 0..iters {
        matvec(ty, &bytes, rows, cols, &x, &mut out).unwrap();
    }
    let dt = t.elapsed().as_secs_f64() / iters as f64;
    // T=32 also times a batch of 32 input vectors (what prompt reading does).
    if let Some(tn) = std::env::var("T")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        let xs: Vec<f32> = (0..cols * tn)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
            .collect();
        let mut o = vec![0.0f32; rows * tn];
        matmat(ty, &bytes, rows, cols, &xs, tn, &mut o).unwrap();
        let t2 = Instant::now();
        for _ in 0..iters {
            matmat(ty, &bytes, rows, cols, &xs, tn, &mut o).unwrap();
        }
        let d2 = t2.elapsed().as_secs_f64() / iters as f64;
        println!(
            "matmat t={tn}: {:.2} ms, {:.2} ms per vector (matvec {:.2} ms)",
            d2 * 1e3,
            d2 * 1e3 / tn as f64,
            dt * 1e3
        );
    }
    println!(
        "{kind} {rows}x{cols}: {:.2} ms, {:.2} GB/s of weights, {:.2} Gmac/s, out[0]={}",
        dt * 1e3,
        bytes.len() as f64 / dt / 1e9,
        (rows * cols) as f64 / dt / 1e9,
        out[0]
    );
}
