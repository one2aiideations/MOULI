//! The whole network on the device against the CPU engine, on small synthetic models.
//!
//! Skipped (and says so) on a machine with no GPU adapter.

use mouli_gpu::{Gpu, GpuError};
use mouli_llm::gguf::{GgmlType, GgufWriter, Value};
use mouli_llm::quant::{f16_to_f32, f32_to_f16};
use mouli_llm::{Model, Session};
use std::sync::Arc;

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * scale).collect()
    }
}

#[derive(Clone)]
struct Spec {
    arch: &'static str,
    n_embd: usize,
    n_layer: usize,
    n_head: usize,
    n_head_kv: usize,
    head: usize,
    n_ff: usize,
    n_vocab: usize,
    n_ctx: usize,
    rope_dim: Option<usize>,
    /// An output head in a format the device does not run.
    f32_output: bool,
}

impl Spec {
    fn llama() -> Spec {
        Spec {
            arch: "llama",
            n_embd: 64,
            n_layer: 3,
            n_head: 4,
            n_head_kv: 2,
            head: 16,
            n_ff: 96,
            n_vocab: 48,
            n_ctx: 64,
            rope_dim: None,
            f32_output: false,
        }
    }
}

fn q8_0(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for block in data.chunks(32) {
        let amax = block.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let hb = f32_to_f16(amax / 127.0);
        let d = f16_to_f32(hb);
        out.extend_from_slice(&hb.to_le_bytes());
        for v in block {
            let q = if d == 0.0 {
                0
            } else {
                (v / d).round().clamp(-127.0, 127.0) as i8
            };
            out.push(q as u8);
        }
    }
    out
}

fn f32_bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn model(s: &Spec, seed: u64) -> Model {
    let mut r = Rng(seed);
    let mut g = GgufWriter::new();
    let a = s.arch;
    let (e, qd, kv, ff, v) = (
        s.n_embd,
        s.n_head * s.head,
        s.n_head_kv * s.head,
        s.n_ff,
        s.n_vocab,
    );
    g.add_metadata("general.architecture", Value::String(a.into()));
    let u = |n: usize| Value::U32(n as u32);
    g.add_metadata(&format!("{a}.embedding_length"), u(e));
    g.add_metadata(&format!("{a}.block_count"), u(s.n_layer));
    g.add_metadata(&format!("{a}.attention.head_count"), u(s.n_head));
    g.add_metadata(&format!("{a}.attention.head_count_kv"), u(s.n_head_kv));
    g.add_metadata(&format!("{a}.feed_forward_length"), u(ff));
    g.add_metadata(&format!("{a}.context_length"), u(s.n_ctx));
    g.add_metadata(&format!("{a}.rope.freq_base"), Value::F32(10_000.0));
    g.add_metadata(
        &format!("{a}.attention.layer_norm_rms_epsilon"),
        Value::F32(1e-5),
    );
    g.add_metadata(&format!("{a}.attention.key_length"), u(s.head));
    if let Some(rd) = s.rope_dim {
        g.add_metadata(&format!("{a}.rope.dimension_count"), u(rd));
    }
    let mat = |g: &mut GgufWriter, name: &str, cols: usize, rows: usize, data: &[f32]| {
        g.add_tensor(
            name,
            &[cols as u64, rows as u64],
            GgmlType::Q8_0,
            q8_0(data),
        )
        .unwrap();
    };
    let vec1 = |g: &mut GgufWriter, name: &str, data: &[f32]| {
        g.add_tensor(name, &[data.len() as u64], GgmlType::F32, f32_bytes(data))
            .unwrap();
    };
    let vec2 = |g: &mut GgufWriter, name: &str, cols: usize, rows: usize, data: &[f32]| {
        g.add_tensor(
            name,
            &[cols as u64, rows as u64],
            GgmlType::F32,
            f32_bytes(data),
        )
        .unwrap();
    };
    let norm = |r: &mut Rng, n: usize| -> Vec<f32> {
        r.vec(n, 0.2).into_iter().map(|x| 1.0 + x).collect()
    };
    let embd = r.vec(v * e, 1.0);
    mat(&mut g, "token_embd.weight", e, v, &embd);
    let out_norm = norm(&mut r, e);
    vec1(&mut g, "output_norm.weight", &out_norm);
    let output = r.vec(v * e, 1.0);
    if s.f32_output {
        vec2(&mut g, "output.weight", e, v, &output);
    } else {
        mat(&mut g, "output.weight", e, v, &output);
    }
    for l in 0..s.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        let an = norm(&mut r, e);
        vec1(&mut g, &p("attn_norm.weight"), &an);
        for (n, rows, cols) in [
            ("attn_q.weight", qd, e),
            ("attn_k.weight", kv, e),
            ("attn_v.weight", kv, e),
            ("attn_output.weight", e, qd),
        ] {
            let d = r.vec(rows * cols, 0.8);
            mat(&mut g, &p(n), cols, rows, &d);
        }
        if a == "qwen2" {
            for (n, len) in [
                ("attn_q.bias", qd),
                ("attn_k.bias", kv),
                ("attn_v.bias", kv),
            ] {
                let d = r.vec(len, 0.5);
                vec1(&mut g, &p(n), &d);
            }
        }
        if a == "qwen3" {
            for n in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                let d = norm(&mut r, s.head);
                vec1(&mut g, &p(n), &d);
            }
        }
        let fnorm = norm(&mut r, e);
        vec1(&mut g, &p("ffn_norm.weight"), &fnorm);
        for (n, rows, cols) in [
            ("ffn_gate.weight", ff, e),
            ("ffn_up.weight", ff, e),
            ("ffn_down.weight", e, ff),
        ] {
            let d = r.vec(rows * cols, 0.8);
            mat(&mut g, &p(n), cols, rows, &d);
        }
    }
    Model::from_bytes(g.finish().unwrap()).unwrap()
}

fn gpu() -> Option<Gpu> {
    gpu_with(false)
}

fn gpu_with(int8: bool) -> Option<Gpu> {
    match Gpu::new() {
        Ok(g) => {
            eprintln!("testing on {:?} (8-bit input: {int8})", g.info());
            Some(g.decoder_only().with_int8(int8))
        }
        Err(GpuError::NoAdapter) => {
            eprintln!("skipped: no GPU adapter on this machine");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

const TOKENS: [u32; 14] = [3, 17, 5, 41, 9, 9, 22, 30, 1, 12, 44, 7, 25, 18];

fn off_by(a: &[f32], b: &[f32]) -> f32 {
    let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter()
        .zip(b)
        .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
        / scale
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold((0, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m })
        .0
}

/// CPU logits after each token, then the device's, which must stay close all the way.
fn check(spec: &Spec, seed: u64) {
    check_with(spec, seed, false);
}

fn check_with(spec: &Spec, seed: u64, int8: bool) {
    let Some(gpu) = gpu_with(int8) else { return };
    let mut m = model(spec, seed);
    let mut cpu = Session::new(&m, 32).unwrap();
    let want: Vec<Vec<f32>> = TOKENS
        .iter()
        .map(|&t| cpu.forward(t).unwrap().to_vec())
        .collect();
    drop(cpu);
    m.set_backend(Arc::new(gpu));
    let mut dev = Session::new(&m, 32).unwrap();
    for (i, &t) in TOKENS.iter().enumerate() {
        let got = dev.forward(t).unwrap();
        let d = off_by(&want[i], got);
        // Eight-bit input is a small rounding of every vector: the tiny random network shows it
        // more than a real one (the real model gives the same text, see `compare`).
        let limit = if int8 { 0.25 } else { 0.05 };
        assert!(d < limit, "{} token {i}: logits differ by {d}", spec.arch);
        if i + 1 == TOKENS.len() {
            // The strongest check: the same next token.
            let mut sorted = want[i].clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            if !int8 && sorted[0] - sorted[1] > 0.05 * sorted[0].abs() {
                assert_eq!(
                    argmax(&want[i]),
                    argmax(got),
                    "{} picked another token",
                    spec.arch
                );
            }
        }
    }
}

#[test]
fn llama_on_the_device_matches_the_cpu() {
    check(&Spec::llama(), 11);
}

#[test]
fn llama_with_8_bit_input_and_integer_dot_products_matches_the_cpu() {
    check_with(&Spec::llama(), 11, true);
}

#[test]
fn qwen2_with_biases_and_split_half_rope_matches() {
    check(
        &Spec {
            arch: "qwen2",
            ..Spec::llama()
        },
        12,
    );
}

#[test]
fn qwen3_with_query_and_key_norm_matches() {
    check(
        &Spec {
            arch: "qwen3",
            ..Spec::llama()
        },
        13,
    );
}

#[test]
fn partial_rope_matches() {
    check(
        &Spec {
            rope_dim: Some(8),
            ..Spec::llama()
        },
        14,
    );
}

#[test]
fn prefill_rewind_and_replay_agree_on_the_device() {
    let Some(gpu) = gpu() else { return };
    let mut m = model(&Spec::llama(), 21);
    m.set_backend(Arc::new(gpu));
    let mut a = Session::new(&m, 32).unwrap();
    let step = {
        let mut last = Vec::new();
        for &t in &TOKENS {
            last = a.forward(t).unwrap().to_vec();
        }
        last
    };
    // The same tokens as one prefill.
    let mut b = Session::new(&m, 32).unwrap();
    let pre = b.prefill(&TOKENS).unwrap().to_vec();
    assert!(off_by(&step, &pre) < 1e-4, "prefill differs from stepping");
    // Rewind to 5, replay the rest: the cache past 5 is overwritten, not read.
    b.truncate(5).unwrap();
    assert_eq!(b.position(), 5);
    let again = b.prefill(&TOKENS[5..]).unwrap().to_vec();
    assert!(
        off_by(&step, &again) < 1e-4,
        "a replay after a rewind differs"
    );
    // Reset starts over.
    b.reset();
    let fresh = b.prefill(&TOKENS).unwrap().to_vec();
    assert!(
        off_by(&step, &fresh) < 1e-4,
        "a replay after a reset differs"
    );
}

#[test]
fn a_full_context_is_refused_not_overrun() {
    let Some(gpu) = gpu() else { return };
    let mut m = model(&Spec::llama(), 31);
    m.set_backend(Arc::new(gpu));
    let mut s = Session::new(&m, 4).unwrap();
    for &t in &TOKENS[..4] {
        s.forward(t).unwrap();
    }
    assert!(s.forward(TOKENS[4]).is_err());
}

#[test]
fn what_the_device_cannot_run_goes_to_the_cpu() {
    let Some(gpu) = gpu() else { return };
    // An F32 output head is not a format the device runs, so the whole model stays on the CPU
    // (a model half on the device would be slower than either) and gives the CPU's answer.
    let spec = Spec {
        f32_output: true,
        ..Spec::llama()
    };
    let cpu_only = model(&spec, 41);
    let mut cpu = Session::new(&cpu_only, 16).unwrap();
    let want = cpu.forward(5).unwrap().to_vec();
    let mut m = model(&spec, 41);
    m.set_backend(Arc::new(gpu));
    let mut s = Session::new(&m, 16).unwrap();
    assert_eq!(s.forward(5).unwrap(), &want[..]);
}

/// A long prompt runs in batches on the device (several whole batches and a remainder that goes
/// one token at a time): the logits after it, and the next token after that, must match the CPU's.
fn check_batched(spec: &Spec, seed: u64) {
    let Some(gpu) = gpu() else { return };
    let spec = Spec {
        n_ctx: 128,
        ..spec.clone()
    };
    let prompt: Vec<u32> = (0..100u32)
        .map(|i| (i * 7 + 3) % spec.n_vocab as u32)
        .collect();
    let mut m = model(&spec, seed);
    let mut cpu = Session::new(&m, 128).unwrap();
    let want = cpu.prefill(&prompt).unwrap().to_vec();
    let want_next = cpu.forward(5).unwrap().to_vec();
    drop(cpu);
    m.set_backend(Arc::new(gpu));
    let mut dev = Session::new(&m, 128).unwrap();
    let got = dev.prefill(&prompt).unwrap().to_vec();
    let d = off_by(&want, &got);
    assert!(
        d < 0.05,
        "{}: logits after a batched prompt differ by {d}",
        spec.arch
    );
    let next = dev.forward(5).unwrap().to_vec();
    let d = off_by(&want_next, &next);
    assert!(
        d < 0.05,
        "{}: the token after a batched prompt differs by {d}",
        spec.arch
    );
}

#[test]
fn a_long_prompt_in_batches_matches_the_cpu() {
    check_batched(&Spec::llama(), 31);
    check_batched(
        &Spec {
            arch: "qwen2",
            ..Spec::llama()
        },
        32,
    );
    check_batched(
        &Spec {
            arch: "qwen3",
            ..Spec::llama()
        },
        33,
    );
    check_batched(
        &Spec {
            rope_dim: Some(8),
            ..Spec::llama()
        },
        34,
    );
}
