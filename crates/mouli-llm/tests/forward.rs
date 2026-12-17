//! The forward pass against an independent naive implementation, on tiny synthetic models.

use mouli_llm::gguf::types::GgmlType;
use mouli_llm::gguf::{GgufWriter, Value};
use mouli_llm::{lookup_draft, LlmError, Model, Sampler, Session};

#[derive(Clone)]
struct Spec {
    arch: &'static str,
    n_embd: usize,
    n_layer: usize,
    n_head: usize,
    n_head_kv: usize,
    n_ff: usize,
    n_vocab: usize,
    n_ctx: usize,
    rope_dim: Option<usize>,
    /// A head width that is not `n_embd / n_head` (stored as `attention.key_length`).
    head: Option<usize>,
    tied: bool,
    quant: bool,
    base: f32,
    /// Metadata that lies about the tensors (for loading-error tests).
    meta_head: Option<usize>,
    meta_ff: Option<usize>,
    meta_layer: Option<usize>,
}

impl Spec {
    fn llama() -> Spec {
        Spec {
            arch: "llama",
            n_embd: 16,
            n_layer: 2,
            n_head: 4,
            n_head_kv: 2,
            n_ff: 24,
            n_vocab: 13,
            n_ctx: 16,
            rope_dim: None,
            head: None,
            tied: false,
            quant: false,
            base: 10_000.0,
            meta_head: None,
            meta_ff: None,
            meta_layer: None,
        }
    }
    fn head_dim(&self) -> usize {
        self.head.unwrap_or(self.n_embd / self.n_head)
    }
    /// Width of the query projection and of the attention output.
    fn qd(&self) -> usize {
        self.n_head * self.head_dim()
    }
    fn qk_norm(&self) -> bool {
        self.arch == "qwen3"
    }
    fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim()
    }
    fn bias(&self) -> bool {
        self.arch == "qwen2"
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

struct LayerW {
    attn_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    bq: Vec<f32>,
    bk: Vec<f32>,
    bv: Vec<f32>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

struct Weights {
    embd: Vec<f32>,
    out_norm: Vec<f32>,
    output: Vec<f32>,
    layers: Vec<LayerW>,
}

fn weights(s: &Spec, seed: u64) -> Weights {
    let mut r = Rng(seed);
    let (e, kv, ff, v, qd) = (s.n_embd, s.kv_dim(), s.n_ff, s.n_vocab, s.qd());
    let norm = |r: &mut Rng, n| {
        r.vec(n, 0.2)
            .into_iter()
            .map(|x| 1.0 + x)
            .collect::<Vec<f32>>()
    };
    let embd = r.vec(v * e, 1.0);
    let output = if s.tied {
        embd.clone()
    } else {
        r.vec(v * e, 1.0)
    };
    let layers = (0..s.n_layer)
        .map(|_| LayerW {
            attn_norm: norm(&mut r, e),
            wq: r.vec(qd * e, 0.8),
            wk: r.vec(kv * e, 0.8),
            wv: r.vec(kv * e, 0.8),
            wo: r.vec(e * qd, 0.8),
            bq: if s.bias() { r.vec(e, 0.5) } else { vec![] },
            bk: if s.bias() { r.vec(kv, 0.5) } else { vec![] },
            bv: if s.bias() { r.vec(kv, 0.5) } else { vec![] },
            qn: if s.qk_norm() {
                norm(&mut r, s.head_dim())
            } else {
                vec![]
            },
            kn: if s.qk_norm() {
                norm(&mut r, s.head_dim())
            } else {
                vec![]
            },
            ffn_norm: norm(&mut r, e),
            gate: r.vec(ff * e, 0.8),
            up: r.vec(ff * e, 0.8),
            down: r.vec(e * ff, 0.8),
        })
        .collect();
    Weights {
        embd,
        out_norm: norm(&mut r, e),
        output,
        layers,
    }
}

// ------------------------------------------------------------ Q8_0 test encoder

fn f32_to_f16_bits(x: f32) -> u16 {
    // Enough for scales: round-to-nearest for normal range, flush tiny values to zero.
    if x == 0.0 || x.abs() < 6.2e-5 {
        return 0;
    }
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x007f_ffff;
    let mut h = ((exp as u32) << 10) | (man >> 13);
    if man & 0x1000 != 0 && (man & 0x2fff != 0) {
        h += 1;
    }
    sign | h as u16
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x3ff);
    if exp == 0 {
        return f32::from_bits(sign);
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

fn q8_0(data: &[f32]) -> Vec<u8> {
    assert_eq!(data.len() % 32, 0);
    let mut out = Vec::new();
    for block in data.chunks(32) {
        let amax = block.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let hb = f32_to_f16_bits(amax / 127.0);
        let d = f16_bits_to_f32(hb);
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

fn gguf(s: &Spec, w: &Weights) -> Vec<u8> {
    let mut g = GgufWriter::new();
    let a = s.arch;
    g.add_metadata("general.architecture", Value::String(a.into()));
    g.add_metadata(
        &format!("{a}.embedding_length"),
        Value::U32(s.n_embd as u32),
    );
    g.add_metadata(
        &format!("{a}.block_count"),
        Value::U32(s.meta_layer.unwrap_or(s.n_layer) as u32),
    );
    g.add_metadata(
        &format!("{a}.attention.head_count"),
        Value::U32(s.meta_head.unwrap_or(s.n_head) as u32),
    );
    g.add_metadata(
        &format!("{a}.attention.head_count_kv"),
        Value::U32(s.meta_head.unwrap_or(s.n_head_kv) as u32),
    );
    g.add_metadata(
        &format!("{a}.feed_forward_length"),
        Value::U32(s.meta_ff.unwrap_or(s.n_ff) as u32),
    );
    g.add_metadata(&format!("{a}.context_length"), Value::U32(s.n_ctx as u32));
    g.add_metadata(&format!("{a}.rope.freq_base"), Value::F32(s.base));
    g.add_metadata(
        &format!("{a}.attention.layer_norm_rms_epsilon"),
        Value::F32(1e-5),
    );
    if let Some(h) = s.head {
        g.add_metadata(&format!("{a}.attention.key_length"), Value::U32(h as u32));
    }
    if let Some(rd) = s.rope_dim {
        g.add_metadata(&format!("{a}.rope.dimension_count"), Value::U32(rd as u32));
    }
    let mat = |g: &mut GgufWriter, name: &str, cols: usize, rows: usize, data: &[f32]| {
        if s.quant {
            g.add_tensor(
                name,
                &[cols as u64, rows as u64],
                GgmlType::Q8_0,
                q8_0(data),
            )
            .unwrap();
        } else {
            g.add_tensor(
                name,
                &[cols as u64, rows as u64],
                GgmlType::F32,
                f32_bytes(data),
            )
            .unwrap();
        }
    };
    let vec1 = |g: &mut GgufWriter, name: &str, data: &[f32]| {
        g.add_tensor(name, &[data.len() as u64], GgmlType::F32, f32_bytes(data))
            .unwrap();
    };
    let (e, kv, ff, v, qd) = (s.n_embd, s.kv_dim(), s.n_ff, s.n_vocab, s.qd());
    mat(&mut g, "token_embd.weight", e, v, &w.embd);
    vec1(&mut g, "output_norm.weight", &w.out_norm);
    if !s.tied {
        mat(&mut g, "output.weight", e, v, &w.output);
    }
    for (l, lw) in w.layers.iter().enumerate() {
        let p = |n: &str| format!("blk.{l}.{n}");
        vec1(&mut g, &p("attn_norm.weight"), &lw.attn_norm);
        mat(&mut g, &p("attn_q.weight"), e, qd, &lw.wq);
        mat(&mut g, &p("attn_k.weight"), e, kv, &lw.wk);
        mat(&mut g, &p("attn_v.weight"), e, kv, &lw.wv);
        mat(&mut g, &p("attn_output.weight"), qd, e, &lw.wo);
        if s.bias() {
            vec1(&mut g, &p("attn_q.bias"), &lw.bq);
            vec1(&mut g, &p("attn_k.bias"), &lw.bk);
            vec1(&mut g, &p("attn_v.bias"), &lw.bv);
        }
        if s.qk_norm() {
            vec1(&mut g, &p("attn_q_norm.weight"), &lw.qn);
            vec1(&mut g, &p("attn_k_norm.weight"), &lw.kn);
        }
        vec1(&mut g, &p("ffn_norm.weight"), &lw.ffn_norm);
        mat(&mut g, &p("ffn_gate.weight"), e, ff, &lw.gate);
        mat(&mut g, &p("ffn_up.weight"), e, ff, &lw.up);
        mat(&mut g, &p("ffn_down.weight"), ff, e, &lw.down);
    }
    g.finish().unwrap()
}

// ------------------------------------------------------------ naive reference (f64)

struct Reference<'a> {
    s: &'a Spec,
    w: &'a Weights,
    k: Vec<Vec<Vec<f64>>>, // [layer][pos] -> kv_dim
    v: Vec<Vec<Vec<f64>>>,
}

fn mv(m: &[f32], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    (0..rows)
        .map(|r| (0..cols).map(|c| f64::from(m[r * cols + c]) * x[c]).sum())
        .collect()
}

fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + 1e-5f32 as f64).sqrt();
    x.iter()
        .zip(w)
        .map(|(v, w)| v * inv * f64::from(*w))
        .collect()
}

impl<'a> Reference<'a> {
    fn new(s: &'a Spec, w: &'a Weights) -> Self {
        Reference {
            s,
            w,
            k: vec![vec![]; s.n_layer],
            v: vec![vec![]; s.n_layer],
        }
    }

    fn rope(&self, x: &mut [f64], heads: usize, pos: usize) {
        let hd = self.s.head_dim();
        let rd = self.s.rope_dim.unwrap_or(hd);
        for h in 0..heads {
            for i in 0..rd / 2 {
                let theta = f64::from(self.s.base).powf(-(2.0 * i as f64) / rd as f64);
                let ang = pos as f64 * theta;
                let (sn, cs) = ang.sin_cos();
                let (a, b) = if self.s.arch == "llama" {
                    (h * hd + 2 * i, h * hd + 2 * i + 1)
                } else {
                    (h * hd + i, h * hd + i + rd / 2)
                };
                let (x0, x1) = (x[a], x[b]);
                x[a] = x0 * cs - x1 * sn;
                x[b] = x0 * sn + x1 * cs;
            }
        }
    }

    fn step(&mut self, token: usize, pos: usize) -> Vec<f64> {
        let s = self.s;
        let (e, hd, kvd, qd) = (s.n_embd, s.head_dim(), s.kv_dim(), s.qd());
        let mut x: Vec<f64> = self.w.embd[token * e..(token + 1) * e]
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        for l in 0..s.n_layer {
            let lw = &self.w.layers[l];
            let xn = rms(&x, &lw.attn_norm);
            let mut q = mv(&lw.wq, qd, e, &xn);
            let mut k = mv(&lw.wk, kvd, e, &xn);
            let mut v = mv(&lw.wv, kvd, e, &xn);
            if s.bias() {
                for (a, b) in q.iter_mut().zip(&lw.bq) {
                    *a += f64::from(*b);
                }
                for (a, b) in k.iter_mut().zip(&lw.bk) {
                    *a += f64::from(*b);
                }
                for (a, b) in v.iter_mut().zip(&lw.bv) {
                    *a += f64::from(*b);
                }
            }
            if s.qk_norm() {
                for h in 0..s.n_head {
                    let n = rms(&q[h * hd..(h + 1) * hd], &lw.qn);
                    q[h * hd..(h + 1) * hd].copy_from_slice(&n);
                }
                for h in 0..s.n_head_kv {
                    let n = rms(&k[h * hd..(h + 1) * hd], &lw.kn);
                    k[h * hd..(h + 1) * hd].copy_from_slice(&n);
                }
            }
            self.rope(&mut q, s.n_head, pos);
            self.rope(&mut k, s.n_head_kv, pos);
            // The session keeps its cache as 16-bit numbers; so does the reference.
            let half = |x: &Vec<f64>| -> Vec<f64> {
                x.iter()
                    .map(|a| f64::from(f16_bits_to_f32(f32_to_f16_bits(*a as f32))))
                    .collect()
            };
            self.k[l].push(half(&k));
            self.v[l].push(half(&v));
            let mut ctx = vec![0.0f64; qd];
            for h in 0..s.n_head {
                let kvh = h * s.n_head_kv / s.n_head;
                let mut sc: Vec<f64> = (0..=pos)
                    .map(|p| {
                        (0..hd)
                            .map(|d| q[h * hd + d] * self.k[l][p][kvh * hd + d])
                            .sum::<f64>()
                            / (hd as f64).sqrt()
                    })
                    .collect();
                let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let mut z = 0.0;
                for v in sc.iter_mut() {
                    *v = (*v - m).exp();
                    z += *v;
                }
                for p in 0..=pos {
                    for d in 0..hd {
                        ctx[h * hd + d] += sc[p] / z * self.v[l][p][kvh * hd + d];
                    }
                }
            }
            let o = mv(&lw.wo, e, qd, &ctx);
            for (a, b) in x.iter_mut().zip(&o) {
                *a += b;
            }
            let xn = rms(&x, &lw.ffn_norm);
            let g = mv(&lw.gate, s.n_ff, e, &xn);
            let u = mv(&lw.up, s.n_ff, e, &xn);
            let hdn: Vec<f64> = g
                .iter()
                .zip(&u)
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            let d = mv(&lw.down, e, s.n_ff, &hdn);
            for (a, b) in x.iter_mut().zip(&d) {
                *a += b;
            }
        }
        let xn = rms(&x, &self.w.out_norm);
        mv(&self.w.output, s.n_vocab, e, &xn)
    }
}

fn max_diff(a: &[f32], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - y).abs())
        .fold(0.0, f64::max)
}

fn check_against_reference(s: &Spec, seed: u64, tol: f64) {
    let w = weights(s, seed);
    let model = Model::from_bytes(gguf(s, &w)).unwrap();
    let mut sess = Session::new(&model, s.n_ctx).unwrap();
    let mut reference = Reference::new(s, &w);
    let tokens = [3usize, 0, 7, 7, 12, 5, 1, 9];
    for (pos, t) in tokens.iter().enumerate() {
        let got = sess.forward(*t as u32).unwrap().to_vec();
        let want = reference.step(*t, pos);
        let d = max_diff(&got, &want);
        assert!(d < tol, "{} pos {pos}: max |diff| {d}", s.arch);
    }
    assert_eq!(sess.position(), tokens.len());
}

// ------------------------------------------------------------------- tests

#[test]
fn llama_matches_the_reference() {
    check_against_reference(&Spec::llama(), 1, 2e-4);
}

#[test]
fn qwen2_with_biases_and_split_half_rope_matches() {
    let s = Spec {
        arch: "qwen2",
        ..Spec::llama()
    };
    check_against_reference(&s, 2, 2e-4);
}

#[test]
fn qwen3_with_qk_norm_matches() {
    let s = Spec {
        arch: "qwen3",
        ..Spec::llama()
    };
    check_against_reference(&s, 21, 2e-4);
}

#[test]
fn qwen3_with_a_head_width_that_is_not_embedding_over_heads() {
    // 4 heads of 8 over an embedding of 16 would be width 4; the file says 8, so the query
    // projection is 32 wide and the output projection reads 32 columns.
    let s = Spec {
        arch: "qwen3",
        head: Some(8),
        tied: true,
        ..Spec::llama()
    };
    check_against_reference(&s, 22, 2e-4);
}

#[test]
fn partial_rope_dimensions() {
    let mut s = Spec::llama();
    s.rope_dim = Some(2); // only the first pair of each 4-wide head rotates
    check_against_reference(&s, 3, 2e-4);
    let q = Spec {
        arch: "qwen2",
        rope_dim: Some(2),
        ..Spec::llama()
    };
    check_against_reference(&q, 4, 2e-4);
}

#[test]
fn grouped_query_and_multi_head_variants() {
    // MHA (kv heads == heads) and MQA (one kv head)
    for kv in [4, 1] {
        let s = Spec {
            n_head_kv: kv,
            ..Spec::llama()
        };
        check_against_reference(&s, 10 + kv as u64, 2e-4);
    }
}

#[test]
fn tied_embeddings() {
    let s = Spec {
        tied: true,
        ..Spec::llama()
    };
    check_against_reference(&s, 5, 2e-4);
}

#[test]
fn rope_base_matters() {
    let a = Spec::llama();
    let b = Spec {
        base: 500.0,
        ..Spec::llama()
    };
    check_against_reference(&b, 6, 2e-4);
    let w = weights(&a, 6);
    let ma = Model::from_bytes(gguf(&a, &w)).unwrap();
    let mb = Model::from_bytes(gguf(
        &Spec {
            base: 500.0,
            ..a.clone()
        },
        &w,
    ))
    .unwrap();
    let (mut sa, mut sb) = (
        Session::new(&ma, 16).unwrap(),
        Session::new(&mb, 16).unwrap(),
    );
    let mut last = (vec![], vec![]);
    for t in [1u32, 2, 3, 4] {
        last = (
            sa.forward(t).unwrap().to_vec(),
            sb.forward(t).unwrap().to_vec(),
        );
    }
    assert_ne!(last.0, last.1);
}

#[test]
fn q8_0_weights_stay_close_to_f32() {
    let base = Spec {
        n_embd: 32,
        n_head: 4,
        n_head_kv: 2,
        n_ff: 64,
        n_vocab: 16,
        ..Spec::llama()
    };
    let w = weights(&base, 7);
    let exact = Model::from_bytes(gguf(&base, &w)).unwrap();
    let quant = Model::from_bytes(gguf(
        &Spec {
            quant: true,
            ..base.clone()
        },
        &w,
    ))
    .unwrap();
    let (mut se, mut sq) = (
        Session::new(&exact, 16).unwrap(),
        Session::new(&quant, 16).unwrap(),
    );
    for t in [4u32, 9, 1, 15, 0, 7] {
        let a = se.forward(t).unwrap().to_vec();
        let b = sq.forward(t).unwrap().to_vec();
        let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = a
            .iter()
            .zip(&b)
            .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(
            d < 0.08 * scale.max(1.0),
            "token {t}: diff {d} vs scale {scale}"
        );
    }
}

#[test]
fn prefill_equals_stepwise_and_reset_replays() {
    let s = Spec::llama();
    let w = weights(&s, 8);
    let model = Model::from_bytes(gguf(&s, &w)).unwrap();
    let toks = [2u32, 5, 11, 0, 4];
    let mut a = Session::new(&model, 16).unwrap();
    let mut last = vec![];
    for t in toks {
        last = a.forward(t).unwrap().to_vec();
    }
    let mut b = Session::new(&model, 16).unwrap();
    assert_eq!(b.prefill(&toks).unwrap(), &last[..]);
    assert_eq!(b.position(), 5);
    assert_eq!(b.remaining(), 11);
    b.reset();
    assert_eq!(b.position(), 0);
    assert_eq!(b.prefill(&toks).unwrap(), &last[..]);
}

#[test]
fn context_limit_and_input_errors() {
    let s = Spec::llama();
    let model = Model::from_bytes(gguf(&s, &weights(&s, 9))).unwrap();
    let mut sess = Session::new(&model, 3).unwrap();
    for t in 0..3 {
        sess.forward(t).unwrap();
    }
    assert!(matches!(sess.forward(1), Err(LlmError::ContextFull)));
    let mut sess = Session::new(&model, 3).unwrap();
    assert!(matches!(
        sess.prefill(&[1, 2, 3, 4]),
        Err(LlmError::ContextFull)
    ));
    assert!(matches!(sess.prefill(&[]), Err(LlmError::BadConfig(_))));
    assert!(matches!(sess.forward(13), Err(LlmError::BadToken(13))));
    assert_eq!(sess.position(), 0, "a failed forward must not advance");
    assert!(matches!(
        Session::new(&model, 0),
        Err(LlmError::BadConfig(_))
    ));
    assert!(matches!(
        Session::new(&model, 17),
        Err(LlmError::BadConfig(_))
    ));
}

#[test]
fn greedy_generation_is_deterministic_and_stops() {
    let s = Spec::llama();
    let model = Model::from_bytes(gguf(&s, &weights(&s, 12))).unwrap();
    let run = |stop: &[u32]| {
        let mut sess = Session::new(&model, 16).unwrap();
        sess.generate(&[1, 2], 8, &mut Sampler::greedy(), stop)
            .unwrap()
    };
    let full = run(&[]);
    assert_eq!(full.len(), 8);
    assert_eq!(full, run(&[]));
    // stopping on the third generated token cuts the output there and excludes the stop token
    let stop = full[2];
    let cut = run(&[stop]);
    let first_hit = full.iter().position(|t| *t == stop).unwrap();
    assert_eq!(cut, full[..first_hit].to_vec());
    // limited by the context window
    let mut tiny = Session::new(&model, 4).unwrap();
    let out = tiny
        .generate(&[1, 2], 100, &mut Sampler::greedy(), &[])
        .unwrap();
    // 4-token window, 2-token prompt: tokens at positions 2 and 3 are fed back, and the
    // logits after the last fed token still yield one more sample.
    assert_eq!(out.len(), 3);
}

#[test]
fn seeded_sampling_is_reproducible() {
    let s = Spec::llama();
    let model = Model::from_bytes(gguf(&s, &weights(&s, 13))).unwrap();
    let run = |seed| {
        let mut sess = Session::new(&model, 16).unwrap();
        sess.generate(&[1], 10, &mut Sampler::new(1.0, 0, 1.0, seed), &[])
            .unwrap()
    };
    assert_eq!(run(3), run(3));
}

#[test]
fn loading_errors_are_clear() {
    let s = Spec::llama();
    let w = weights(&s, 14);
    // unsupported architecture
    let mut g = GgufWriter::new();
    g.add_metadata("general.architecture", Value::String("mamba".into()));
    assert!(matches!(
        Model::from_bytes(g.finish().unwrap()),
        Err(LlmError::UnsupportedArch(_))
    ));
    // metadata promises a third layer that the file does not contain
    let layers = Spec {
        meta_layer: Some(3),
        ..s.clone()
    };
    assert!(matches!(
        Model::from_bytes(gguf(&layers, &w)),
        Err(LlmError::MissingTensor(_))
    ));
    // head count that does not divide the embedding width
    let heads = Spec {
        meta_head: Some(5),
        ..s.clone()
    };
    assert!(matches!(
        Model::from_bytes(gguf(&heads, &w)),
        Err(LlmError::BadConfig(_))
    ));
    // feed-forward width that disagrees with the tensors
    let ff = Spec {
        meta_ff: Some(25),
        ..s.clone()
    };
    assert!(matches!(
        Model::from_bytes(gguf(&ff, &w)),
        Err(LlmError::BadTensorShape(_))
    ));
    // garbage
    assert!(matches!(
        Model::from_bytes(vec![1, 2, 3]),
        Err(LlmError::Gguf(_))
    ));
}

#[test]
fn open_from_a_file_matches_from_bytes() {
    let s = Spec::llama();
    let bytes = gguf(&s, &weights(&s, 15));
    let path = std::env::temp_dir().join(format!("mouli-llm-test-{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let a = Model::from_bytes(bytes).unwrap();
    let b = Model::open(&path).unwrap();
    let (mut sa, mut sb) = (Session::new(&a, 16).unwrap(), Session::new(&b, 16).unwrap());
    for t in [1u32, 8, 3] {
        assert_eq!(sa.forward(t).unwrap(), sb.forward(t).unwrap());
    }
    assert_eq!(a.config(), b.config());
    drop(b);
    std::fs::remove_file(path).unwrap();
}

/// Every (layer, activations) the observer is shown, in order.
fn collect_stepwise(model: &Model, toks: &[u32]) -> (Vec<(usize, Vec<f32>)>, Vec<f32>) {
    let mut seen = Vec::new();
    let mut s = Session::new(model, 16).unwrap();
    let mut logits = vec![];
    for &t in toks {
        logits = s
            .forward_observed(t, &mut |l, a| {
                seen.push((l, a.to_vec()));
                true
            })
            .unwrap()
            .to_vec();
    }
    (seen, logits)
}

#[test]
fn the_observer_sees_every_layer_of_every_token_and_changes_nothing() {
    let s = Spec::llama();
    let w = weights(&s, 8);
    let model = Model::from_bytes(gguf(&s, &w)).unwrap();
    let toks = [2u32, 5, 11, 0, 4];

    let mut plain = Session::new(&model, 16).unwrap();
    let mut expected = vec![];
    for t in toks {
        expected = plain.forward(t).unwrap().to_vec();
    }

    let (seen, logits) = collect_stepwise(&model, &toks);
    assert_eq!(logits, expected, "observing must not change the result");
    assert_eq!(seen.len(), toks.len() * s.n_layer);
    for (i, (layer, a)) in seen.iter().enumerate() {
        assert_eq!(
            *layer,
            i % s.n_layer,
            "layers arrive in order for each token"
        );
        assert_eq!(a.len(), s.n_ff);
        assert!(a.iter().all(|v| v.is_finite()));
    }
    assert!(seen.iter().any(|(_, a)| a.iter().any(|v| *v != 0.0)));
}

#[test]
fn prefill_observed_shows_the_same_activations_as_stepwise() {
    let s = Spec::llama();
    let w = weights(&s, 8);
    let model = Model::from_bytes(gguf(&s, &w)).unwrap();
    let toks = [2u32, 5, 11, 0, 4];

    let (stepwise, last) = collect_stepwise(&model, &toks);

    let mut chunk: Vec<Vec<(usize, Vec<f32>)>> = vec![Vec::new(); s.n_layer];
    let mut b = Session::new(&model, 16).unwrap();
    let logits = b
        .prefill_observed(&toks, &mut |l, a| {
            chunk[l].push((l, a.to_vec()));
            true
        })
        .unwrap()
        .to_vec();
    assert_eq!(logits.len(), last.len());

    // The prefill path reaches the same activations by a different route (matrix-matrix).
    // The chunk path visits layer by layer, so group the stepwise ones the same way.
    for (layer, seen_here) in chunk.iter().enumerate() {
        let step: Vec<&Vec<f32>> = stepwise
            .iter()
            .filter(|(l, _)| *l == layer)
            .map(|(_, a)| a)
            .collect();
        assert_eq!(step.len(), toks.len());
        assert_eq!(seen_here.len(), toks.len());
        for (token, a) in step.iter().enumerate() {
            for (x, y) in a.iter().zip(&seen_here[token].1) {
                assert!(
                    (x - y).abs() < 1e-4,
                    "layer {layer} token {token}: {x} vs {y}"
                );
            }
        }
    }

    // A single token takes the ordinary path and is observed too.
    let mut count = 0;
    let mut c = Session::new(&model, 16).unwrap();
    c.prefill_observed(&toks[..1], &mut |_, _| {
        count += 1;
        true
    })
    .unwrap();
    assert_eq!(count, s.n_layer);
}

#[test]
fn an_observer_that_says_stop_ends_the_pass_with_an_error() {
    let s = Spec::llama();
    let w = weights(&s, 8);
    let model = Model::from_bytes(gguf(&s, &w)).unwrap();
    let mut a = Session::new(&model, 16).unwrap();
    assert!(a.forward_observed(3, &mut |_, _| false).is_err());
    let mut b = Session::new(&model, 16).unwrap();
    assert!(b.prefill_observed(&[1, 2, 3], &mut |_, _| false).is_err());
}

#[test]
fn truncate_reuses_a_shared_prefix_with_the_same_result() {
    let s = Spec::llama();
    let model = Model::from_bytes(gguf(&s, &weights(&s, 8))).unwrap();
    let prefix = [2u32, 5, 11, 0];
    let first = [3u32, 7];
    let second = [9u32, 1, 6];
    let full: Vec<u32> = prefix.iter().chain(&second).copied().collect();
    // Reference: the second prompt from scratch.
    let mut fresh = Session::new(&model, 16).unwrap();
    let want = fresh.prefill(&full).unwrap().to_vec();
    // Reuse: run prefix+first, rewind to the prefix, feed only the new tail.
    let mut s1 = Session::new(&model, 16).unwrap();
    let both: Vec<u32> = prefix.iter().chain(&first).copied().collect();
    s1.prefill(&both).unwrap();
    s1.truncate(prefix.len()).unwrap();
    assert_eq!(s1.position(), prefix.len());
    let got = s1.prefill(&second).unwrap().to_vec();
    let d = want
        .iter()
        .zip(&got)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(d < 1e-3, "diff {d}");
    // Cannot rewind forward.
    assert!(matches!(s1.truncate(99), Err(LlmError::BadConfig(_))));
}

#[test]
fn generate_cached_matches_a_fresh_run_and_reuses_the_prefix() {
    let s = Spec::llama();
    let model = Model::from_bytes(gguf(&s, &weights(&s, 8))).unwrap();
    let system = [2u32, 5, 11, 0, 4];
    let p1: Vec<u32> = system.iter().copied().chain([3, 7]).collect();
    let p2: Vec<u32> = system.iter().copied().chain([9, 1, 6]).collect();
    let mut cached = Session::new(&model, 16).unwrap();
    let mut hist = Vec::new();
    let r1 = cached
        .generate_cached(&mut hist, &p1, 4, &mut Sampler::greedy(), &[])
        .unwrap();
    assert_eq!(hist.len(), p1.len() + r1.len());
    let r2 = cached
        .generate_cached(&mut hist, &p2, 4, &mut Sampler::greedy(), &[])
        .unwrap();
    let mut fresh = Session::new(&model, 16).unwrap();
    let want = fresh.generate(&p2, 4, &mut Sampler::greedy(), &[]).unwrap();
    assert_eq!(r2, want);
    // The same prompt again still works (one token is always reprocessed).
    let r3 = cached
        .generate_cached(&mut hist, &p2, 4, &mut Sampler::greedy(), &[])
        .unwrap();
    assert_eq!(r3, want);
    // An empty or oversized prompt is refused.
    assert!(cached
        .generate_cached(&mut hist, &[], 1, &mut Sampler::greedy(), &[])
        .is_err());
    let big = vec![1u32; 17];
    assert!(cached
        .generate_cached(&mut hist, &big, 1, &mut Sampler::greedy(), &[])
        .is_err());
}

#[test]
fn a_streamed_model_gives_the_same_logits_as_a_loaded_one() {
    let s = Spec::llama();
    let bytes = gguf(&s, &weights(&s, 12));
    let path = std::env::temp_dir().join(format!("mouli-streamed-{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let whole = Model::from_bytes(bytes.clone()).unwrap();
    let toks = [3u32, 0, 7, 7, 12, 5, 1, 9];
    let mut a = Session::new(&whole, s.n_ctx).unwrap();
    let want: Vec<Vec<f32>> = toks
        .iter()
        .map(|t| a.forward(*t).unwrap().to_vec())
        .collect();
    // A third of the file: tensors are dropped and re-read as the layers go round (every token
    // reads each layer again, so nothing is ever found in the cache).
    let small = bytes.len() / 3;
    let streamed = Model::open_streamed(&path, small).unwrap();
    assert_eq!(streamed.config().n_layer, whole.config().n_layer);
    let mut b = Session::new(&streamed, s.n_ctx).unwrap();
    for (t, w) in toks.iter().zip(&want) {
        assert_eq!(b.forward(*t).unwrap(), &w[..], "token {t}");
    }
    let st = streamed.stream_stats().unwrap();
    assert!(st.evictions > 0 && st.peak_bytes <= small, "{st:?}");
    // A budget that holds everything: read once, then every later token hits the cache.
    let roomy = Model::open_streamed(&path, bytes.len() * 2).unwrap();
    let mut c = Session::new(&roomy, s.n_ctx).unwrap();
    for (t, w) in toks.iter().zip(&want) {
        assert_eq!(c.forward(*t).unwrap(), &w[..], "token {t}");
    }
    let st = roomy.stream_stats().unwrap();
    assert!(st.hits > 0 && st.evictions == 0, "{st:?}");
    assert!(whole.stream_stats().is_none());
    drop((streamed, roomy));
    std::fs::remove_file(&path).unwrap();
    assert!(Model::open_streamed(&path, 1 << 20).is_err());
}

#[test]
fn qwen3_prefill_equals_stepwise() {
    let s = Spec {
        arch: "qwen3",
        head: Some(8),
        ..Spec::llama()
    };
    let model = Model::from_bytes(gguf(&s, &weights(&s, 23))).unwrap();
    let toks = [2u32, 5, 11, 0, 4, 9];
    let mut a = Session::new(&model, 16).unwrap();
    let mut last = vec![];
    for t in toks {
        last = a.forward(t).unwrap().to_vec();
    }
    let mut b = Session::new(&model, 16).unwrap();
    let got = b.prefill(&toks).unwrap().to_vec();
    let d = got
        .iter()
        .zip(&last)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(d < 1e-4, "prefill and stepwise differ by {d}");
}

#[test]
fn threaded_prompt_attention_gives_exactly_the_stepwise_answer() {
    let s = Spec::llama();
    let w = weights(&s, 8);
    let model = Model::from_bytes(gguf(&s, &w)).unwrap();
    let toks = [2u32, 5, 11, 0, 4, 3, 9, 1];
    let mut a = Session::new(&model, 16).unwrap();
    let mut last = vec![];
    for t in toks {
        last = a.forward(t).unwrap().to_vec();
    }
    // Threshold 1: every chunk of four or more tokens shares its attention among threads.
    let mut b = Session::new(&model, 16).unwrap();
    b.set_attention_threading_threshold(1);
    assert_eq!(b.prefill(&toks).unwrap(), &last[..]);
    // A second prompt after the first, so the chunk starts mid-context.
    let more = [8u32, 2, 2, 10, 5];
    for t in more {
        last = a.forward(t).unwrap().to_vec();
    }
    assert_eq!(b.prefill(&more).unwrap(), &last[..]);
}

// ---- the backend seam ----

use mouli_llm::backend::{Backend, BackendError, Cpu, Weights as Mat};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Counts the products it is asked for and either computes them on the CPU or declines.
struct Counting {
    calls: AtomicUsize,
    keys: std::sync::Mutex<std::collections::BTreeSet<usize>>,
    decline: bool,
}

impl Counting {
    fn new(decline: bool) -> Arc<Counting> {
        Arc::new(Counting {
            calls: AtomicUsize::new(0),
            keys: Default::default(),
            decline,
        })
    }
    fn note(&self, w: &Mat<'_>) {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.keys.lock().unwrap().insert(w.key);
    }
}

impl Backend for Counting {
    fn name(&self) -> &str {
        "counting"
    }
    fn matvec(&self, w: &Mat<'_>, x: &[f32], out: &mut [f32]) -> Result<(), BackendError> {
        self.note(w);
        if self.decline {
            return Err(BackendError::Unsupported);
        }
        Cpu.matvec(w, x, out)
    }
    fn matmat(
        &self,
        w: &Mat<'_>,
        xs: &[f32],
        t: usize,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        self.note(w);
        if self.decline {
            return Err(BackendError::Unsupported);
        }
        Cpu.matmat(w, xs, t, out)
    }
}

fn run_with(backend: Option<Arc<dyn Backend>>) -> Vec<f32> {
    let s = Spec::llama();
    let w = weights(&s, 8);
    let mut model = Model::from_bytes(gguf(&s, &w)).unwrap();
    if let Some(b) = backend {
        model.set_backend(b);
    }
    let mut session = Session::new(&model, 16).unwrap();
    // A prompt (batched products) then one more token (single-vector products).
    session.prefill(&[2, 5, 11, 0, 4]).unwrap();
    session.forward(3).unwrap().to_vec()
}

#[test]
fn a_backend_sees_every_product_and_changes_nothing() {
    let want = run_with(None);
    let b = Counting::new(false);
    let got = run_with(Some(b.clone()));
    assert_eq!(got, want);
    // Two layers with seven matrices each, plus the output head: at least one call each.
    assert!(b.calls.load(Ordering::SeqCst) >= 15);
    assert!(
        b.keys.lock().unwrap().len() >= 15,
        "every matrix has its own key"
    );
}

#[test]
fn a_backend_that_declines_falls_back_to_the_cpu() {
    let want = run_with(None);
    let b = Counting::new(true);
    assert_eq!(run_with(Some(b.clone())), want);
    assert!(b.calls.load(Ordering::SeqCst) > 0);
}

#[test]
fn forward_greedy_picks_what_stepwise_would() {
    let s = Spec::llama();
    let w = weights(&s, 9);
    let model = Model::from_bytes(gguf(&s, &w)).unwrap();
    let toks = [2u32, 5, 11, 0, 4, 7];
    let mut a = Session::new(&model, 16).unwrap();
    let mut greedy = Sampler::greedy();
    let mut want = vec![];
    for t in toks {
        want.push(greedy.sample(a.forward(t).unwrap()));
    }
    let mut b = Session::new(&model, 16).unwrap();
    assert_eq!(b.forward_greedy(&toks).unwrap(), want);
    assert_eq!(b.position(), 6);
    // After a rewind the session carries on as if the dropped tokens never came.
    b.truncate(3).unwrap();
    let next = greedy.sample(b.forward(0).unwrap());
    assert_eq!(next, want[3]);
    assert!(b.forward_greedy(&[1]).is_err());
}

#[test]
fn a_batch_of_sessions_steps_as_each_would_alone() {
    for spec in [
        Spec::llama(),
        Spec {
            arch: "qwen2",
            ..Spec::llama()
        },
        Spec {
            arch: "qwen3",
            ..Spec::llama()
        },
    ] {
        let w = weights(&spec, 13);
        let model = Model::from_bytes(gguf(&spec, &w)).unwrap();
        // Three conversations of different lengths, fed on together, a token at a time.
        let starts: [&[u32]; 3] = [&[1, 4, 9, 2], &[7], &[3, 3, 5, 8, 0, 6]];
        let more = [[5u32, 2, 7], [1, 1, 4], [9, 0, 2]];
        let mut alone: Vec<Session> = starts
            .iter()
            .map(|st| {
                let mut s = Session::new(&model, 16).unwrap();
                s.prefill(st).unwrap();
                s
            })
            .collect();
        let mut together: Vec<Session> = starts
            .iter()
            .map(|st| {
                let mut s = Session::new(&model, 16).unwrap();
                s.prefill(st).unwrap();
                s
            })
            .collect();
        for step in 0..3 {
            let toks: Vec<u32> = more.iter().map(|m| m[step]).collect();
            let mut refs: Vec<&mut Session> = together.iter_mut().collect();
            Session::forward_batch(&mut refs, &toks).unwrap();
            for (i, a) in alone.iter_mut().enumerate() {
                let want = a.forward(toks[i]).unwrap().to_vec();
                let got = together[i].logits();
                assert_eq!(together[i].position(), a.position());
                let d = want
                    .iter()
                    .zip(got)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(d < 1e-4, "{} session {i} step {step}: {d}", spec.arch);
            }
        }
    }
}

#[test]
fn lookup_draft_finds_repeats() {
    assert_eq!(lookup_draft(&[1, 2, 3, 4, 5, 1, 2, 3], 4), vec![4, 5, 1, 2]);
    assert_eq!(lookup_draft(&[1, 2, 3, 4, 5, 1, 2, 3], 2), vec![4, 5]);
    // Two tokens match when three do not.
    assert_eq!(lookup_draft(&[9, 1, 2, 7, 8, 5, 1, 2], 3), vec![7, 8, 5]);
    assert!(lookup_draft(&[1, 2, 3, 4], 4).is_empty());
    assert!(lookup_draft(&[1, 1], 4).is_empty());
    assert!(lookup_draft(&[1, 2, 1, 2], 0).is_empty());
    // The latest earlier match wins and the copy stops at the end of the text.
    assert_eq!(
        lookup_draft(&[1, 2, 3, 9, 1, 2, 3, 8, 1, 2, 3], 5),
        vec![8, 1, 2, 3]
    );
}

#[test]
fn embedding_is_a_unit_vector_that_depends_on_the_text() {
    let s = Spec::llama();
    let w = weights(&s, 10);
    let model = Model::from_bytes(gguf(&s, &w)).unwrap();
    let embed = |toks: &[u32]| Session::new(&model, 16).unwrap().embedding(toks).unwrap();
    let a = embed(&[2, 5, 11, 0]);
    assert_eq!(a.len(), s.n_embd);
    let len: f32 = a.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((len - 1.0).abs() < 1e-4, "length {len}");
    assert_eq!(a, embed(&[2, 5, 11, 0]));
    assert_ne!(a, embed(&[7, 3, 1, 9]));
    let mut one = Session::new(&model, 16).unwrap();
    assert!(one.embedding(&[3]).is_err());
}

#[test]
fn a_network_cut_into_stages_gives_the_same_logits_and_rewinds() {
    let s = Spec::llama();
    let model = Model::from_bytes(gguf(&s, &weights(&s, 21))).unwrap();
    let toks = [3u32, 7, 1, 9, 4];
    let mut whole = Session::new_cpu(&model, 16).unwrap();
    let mut expect = Vec::new();
    for t in toks {
        expect.push(whole.forward(t).unwrap().to_vec());
    }
    // Two stages, each with its own session, as two machines would have.
    let mut first = Session::new_cpu(&model, 16).unwrap();
    let mut second = Session::new_cpu(&model, 16).unwrap();
    let run = |first: &mut Session, second: &mut Session, t: u32, pos: usize| {
        let mut x = vec![0.0f32; s.n_embd];
        model.embed(t, &mut x).unwrap();
        assert!(first.run_stage(0..1, &mut x, pos, false).unwrap().is_none());
        second
            .run_stage(1..s.n_layer, &mut x, pos, true)
            .unwrap()
            .unwrap()
            .to_vec()
    };
    for (pos, t) in toks.iter().enumerate() {
        assert_eq!(
            run(&mut first, &mut second, *t, pos),
            expect[pos],
            "position {pos}"
        );
    }
    // Going back to position 2 and giving the same token again overwrites the cache there.
    assert_eq!(run(&mut first, &mut second, toks[2], 2), expect[2]);
    assert_eq!(run(&mut first, &mut second, toks[3], 3), expect[3]);
    // Bad input is refused, not computed.
    let mut x = vec![0.0f32; s.n_embd];
    assert!(first.run_stage(0..9, &mut x, 0, false).is_err());
    assert!(first.run_stage(0..1, &mut x[..3], 0, false).is_err());
    assert!(first.run_stage(0..1, &mut x, 16, false).is_err());
}
