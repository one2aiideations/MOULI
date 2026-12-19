//! A whole decoder network on the device.
//!
//! The weights are uploaded once (and shared between decoders of the same model), the key/value
//! cache is kept on the device, and everything a token needs, from the first norm to the logits,
//! is one submission of about fourteen dispatches per layer. Only the token's embedding goes in
//! and the logits come out (or nothing, for a prompt token whose logits nobody asks for).
//!
//! The steps are the CPU engine's, in the same order: RMSNorm, the three projections, optional
//! biases and per-head norms, RoPE, the cache write, attention over every cached position,
//! the output projection and a residual add, then the same for the feed-forward block (SwiGLU).
//! The cache holds binary16 like the CPU's does.

use super::Core;
use mouli_llm::backend::{BackendError, Decoder, DevicePlan, MatRef, MatSource, Weights};
use mouli_llm::gguf::GgmlType;
use mouli_llm::RopeStyle;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

const DECODE: &str = include_str!("decode.wgsl");

const STORE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);

/// The pipelines for the steps between matrix products, and their shared bind group layout.
pub(crate) struct Kernels {
    layout: wgpu::BindGroupLayout,
    pipes: HashMap<&'static str, wgpu::ComputePipeline>,
}

impl Kernels {
    pub(crate) fn new(device: &wgpu::Device) -> Kernels {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mouli-decode"),
            source: wgpu::ShaderSource::Wgsl(DECODE.into()),
        });
        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mouli-decode-layout"),
            entries: &[
                entry(0, rw),
                entry(1, rw),
                entry(2, rw),
                entry(3, rw),
                entry(4, rw),
                entry(5, wgpu::BufferBindingType::Uniform),
                entry(6, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let mut pipes = HashMap::new();
        for name in [
            "rmsnorm",
            "add_vec",
            "add_rows",
            "swiglu",
            "head_norm",
            "rope",
            "kv_store",
            "attention",
        ] {
            pipes.insert(
                name,
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                }),
            );
        }
        Kernels { layout, pipes }
    }
}

fn block_of(ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::Q4_K | GgmlType::Q6_K => Some(256),
        GgmlType::Q8_0 => Some(32),
        _ => None,
    }
}

/// Whether the device handles this matrix.
fn mat_ok(core: &Core, m: &MatRef) -> bool {
    let Some(block) = block_of(m.ty) else {
        return false;
    };
    m.cols != 0
        && m.cols.is_multiple_of(block)
        && m.rows != 0
        && m.len.is_multiple_of(m.rows)
        && m.len / m.rows < 1 << 30
        && (m.len.div_ceil(4) * 4) as u64 <= core.max_binding
}

pub(crate) fn can_run(core: &Core, plan: &DevicePlan, max_ctx: usize) -> bool {
    can_run_range(core, plan, max_ctx, 0..plan.layers.len(), true)
}

/// Like [`can_run`] for layers `layers` only, with the output head when `head` (one stage of a
/// model split across machines).
pub(crate) fn can_run_range(
    core: &Core,
    plan: &DevicePlan,
    max_ctx: usize,
    layers: Range<usize>,
    head: bool,
) -> bool {
    let c = &plan.config;
    let Some(mine) = plan.layers.get(layers) else {
        return false;
    };
    if mine.is_empty() {
        return false;
    }
    if c.gemma4.is_some()
        || max_ctx == 0
        || c.n_head == 0
        || c.n_head_kv == 0
        || !c.n_head.is_multiple_of(c.n_head_kv)
        || c.head_dim == 0
        || !c.head_dim.is_multiple_of(2)
        || c.rope_dim == 0
        || c.rope_dim > c.head_dim
        || !c.rope_dim.is_multiple_of(2)
    {
        return false;
    }
    let cache = (c.n_head_kv * max_ctx * c.head_dim / 2 * 4) as u64;
    let scores = (c.n_head * max_ctx * 4) as u64;
    let logits = if head { (c.n_vocab * 4) as u64 } else { 0 };
    if cache.max(scores).max(logits) > core.max_binding.min(core.info.max_buffer) {
        return false;
    }
    mine.iter().all(|l| {
        [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down]
            .into_iter()
            .all(|m| mat_ok(core, m))
    }) && (!head || mat_ok(core, &plan.output))
}

/// Prompt tokens run together by [`Decoder::advance_many`]: each matrix is then read once for the
/// whole batch instead of once per token.
const BATCH: usize = 64;

/// The activations of one pass: one row per token (one row for the plain path).
struct Acts {
    x: wgpu::Buffer,
    xn: wgpu::Buffer,
    q: wgpu::Buffer,
    kb: wgpu::Buffer,
    vb: wgpu::Buffer,
    attn: wgpu::Buffer,
    gate: wgpu::Buffer,
    up: wgpu::Buffer,
    hidden: wgpu::Buffer,
    scores: wgpu::Buffer,
    rope_tab: wgpu::Buffer,
}

/// What a layer keeps on the device besides its matrices: its cache and its small vectors.
struct LayerWeights {
    kc: wgpu::Buffer,
    vc: wgpu::Buffer,
    attn_norm: wgpu::Buffer,
    ffn_norm: wgpu::Buffer,
    bq: Option<wgpu::Buffer>,
    bk: Option<wgpu::Buffer>,
    bv: Option<wgpu::Buffer>,
    q_norm: Option<wgpu::Buffer>,
    k_norm: Option<wgpu::Buffer>,
}

/// What to copy into the read-back buffer after a step.
enum Copy {
    Nothing,
    Logits,
    Hidden,
}

#[derive(Clone, Copy)]
enum Pipe {
    Matrix(GgmlType),
    /// A matrix product reading the input as 8-bit blocks (see `int8.wgsl`).
    Int8(GgmlType),
    /// A matrix product over a batch of tokens, in tiles of rows and tokens (see `shader.wgsl`).
    Batched(GgmlType),
    /// Turns a vector into those 8-bit blocks.
    Quant,
    Step(&'static str),
}

struct Op {
    pipe: Pipe,
    group: wgpu::BindGroup,
    groups: [u32; 3],
}

struct Resident {
    core: Arc<Core>,
    max_ctx: usize,
    n_embd: usize,
    n_vocab: usize,
    /// Whether this decoder ends the network (has the output head).
    head: bool,
    /// `freq[i]` of the rotation, so the table for a position is made exactly as the CPU makes it.
    freqs: Vec<f32>,
    x: wgpu::Buffer,
    ctl: wgpu::Buffer,
    rope_tab: wgpu::Buffer,
    logits: wgpu::Buffer,
    read: wgpu::Buffer,
    body: Vec<Op>,
    tail: Vec<Op>,
    /// Tokens in a batch (0 when batches do not fit the device), and the batch's input, rotation
    /// table and steps (no output head: a batch is only ever prompt tokens).
    batch: usize,
    bx: Option<wgpu::Buffer>,
    brope: Option<wgpu::Buffer>,
    bbody: Vec<Op>,
}

fn dev(e: impl std::fmt::Display) -> BackendError {
    BackendError::Device(e.to_string())
}

pub(crate) fn build(
    core: &Arc<Core>,
    plan: &DevicePlan,
    source: &dyn MatSource,
    max_ctx: usize,
    int8: bool,
) -> Result<Option<Box<dyn Decoder>>, BackendError> {
    build_range(
        core,
        plan,
        source,
        max_ctx,
        0..plan.layers.len(),
        true,
        int8,
    )
}

/// Builds a decoder for layers `layers` of the network, with the output head when `head`.
pub(crate) fn build_range(
    core: &Arc<Core>,
    plan: &DevicePlan,
    source: &dyn MatSource,
    max_ctx: usize,
    layers: Range<usize>,
    head: bool,
    int8: bool,
) -> Result<Option<Box<dyn Decoder>>, BackendError> {
    if !can_run_range(core, plan, max_ctx, layers.clone(), head) {
        return Ok(None);
    }
    let int8 = int8 && core.int8().is_some();
    let c = &plan.config;
    let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
    let (qd, kvd) = (nh * hd, nkv * hd);
    let device = &core.device;
    let queue = &core.queue;

    let make = |size: usize, usage: wgpu::BufferUsages| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (size.max(4) as u64).div_ceil(4) * 4,
            usage,
            mapped_at_creation: false,
        })
    };
    let floats = |data: &[f32]| {
        let b = make(data.len() * 4, STORE);
        let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        queue.write_buffer(&b, 0, &raw);
        b
    };
    let f32s = |n: usize| make(n * 4, STORE);

    let acts = |rows: usize| Acts {
        x: f32s(rows * c.n_embd),
        xn: f32s(rows * c.n_embd),
        q: f32s(rows * qd),
        kb: f32s(rows * kvd),
        vb: f32s(rows * kvd),
        attn: f32s(rows * qd),
        gate: f32s(rows * c.n_ff),
        up: f32s(rows * c.n_ff),
        hidden: f32s(rows * c.n_ff),
        scores: f32s(rows * nh * max_ctx),
        rope_tab: f32s(rows * c.rope_dim),
    };
    let one = acts(1);
    // A batch needs its scores (tokens x heads x context) in one binding.
    let limit = core.max_binding.min(core.info.max_buffer).min(256 << 20);
    let batch = if ((BATCH * nh * max_ctx * 4) as u64) <= limit {
        BATCH
    } else {
        0
    };
    let many = (batch > 0).then(|| acts(batch));
    // The 8-bit copies of the three vectors that feed matrix products (12 words per 32 values).
    let blocks = |n: usize| make(n.div_ceil(32) * 12 * 4, STORE);
    let (xq_n, xq_a, xq_h) = if int8 {
        (
            Some(blocks(c.n_embd)),
            Some(blocks(qd)),
            Some(blocks(c.n_ff)),
        )
    } else {
        (None, None, None)
    };
    let logits = f32s(if head { c.n_vocab } else { 1 });
    let ctl = make(16, STORE);
    let read = make(
        c.n_vocab.max(c.n_embd) * 4,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    // Slots a step does not use get their own unused buffers: one buffer may not be bound twice
    // in a dispatch when one of the bindings can write.
    let spare: Vec<wgpu::Buffer> = (0..5).map(|_| make(16, STORE)).collect();

    let style = match c.rope_style {
        RopeStyle::Interleaved => 0,
        RopeStyle::SplitHalf => 1,
    };
    let scale = 1.0 / (hd as f32).sqrt();
    let group = nh / nkv;

    let step = |name: &'static str,
                bufs: [Option<&wgpu::Buffer>; 5],
                n: [u32; 4],
                f: [f32; 4],
                groups: [u32; 3]|
     -> Op {
        let mut raw = Vec::with_capacity(32);
        for v in n {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        for v in f {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let params = make(
            32,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        queue.write_buffer(&params, 0, &raw);
        let pick = |i: usize| bufs[i].unwrap_or(&spare[i]);
        let group_ = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(name),
            layout: &core.kernels.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pick(0).as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pick(1).as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pick(2).as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pick(3).as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pick(4).as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: ctl.as_entire_binding(),
                },
            ],
        });
        Op {
            pipe: Pipe::Step(name),
            group: group_,
            groups,
        }
    };
    let quant = |input: &wgpu::Buffer, xq: &Option<wgpu::Buffer>, n: usize| -> Option<Op> {
        let xq = xq.as_ref()?;
        let mut raw = Vec::with_capacity(16);
        for v in [0u32, n as u32, 1, 0] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let params = make(
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        queue.write_buffer(&params, 0, &raw);
        let group_ = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &core.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: xq.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        Some(Op {
            pipe: Pipe::Quant,
            group: group_,
            groups: [((n / 32) as u32).div_ceil(32), 1, 1],
        })
    };
    let matrix = |m: &MatRef,
                  input: &wgpu::Buffer,
                  xq: &Option<wgpu::Buffer>,
                  output: &wgpu::Buffer,
                  tokens: usize|
     -> Result<Op, BackendError> {
        let weights = core.weights_cached(m, source)?;
        let row_bytes = (m.len / m.rows) as u32;
        let mut raw = Vec::with_capacity(16);
        // A batch's kernel works on tiles of rows and tokens; Q8_0 has none and goes one
        // workgroup per token.
        let batched = tokens > 1 && xq.is_none() && core.batched.contains_key(&m.ty);
        for v in [m.rows as u32, m.cols as u32, tokens as u32, row_bytes] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let params = make(
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        queue.write_buffer(&params, 0, &raw);
        let group_ = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &core.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: weights.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: xq.as_ref().unwrap_or(input).as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let rows = m.rows as u32;
        Ok(Op {
            pipe: if xq.is_some() {
                Pipe::Int8(m.ty)
            } else if batched {
                Pipe::Batched(m.ty)
            } else {
                Pipe::Matrix(m.ty)
            },
            group: group_,
            // The batch kernel answers 64 rows x 64 tokens per workgroup; the others 4 rows of one.
            groups: if batched {
                let g = rows.div_ceil(64);
                [
                    g.min(65535),
                    (tokens as u32).div_ceil(64),
                    g.div_ceil(65535),
                ]
            } else {
                let g = rows.div_ceil(4);
                [g.min(65535), tokens as u32, g.div_ceil(65535)]
            },
        })
    };
    let div = |n: usize| (n as u32).div_ceil(64);
    let add = |target: &wgpu::Buffer, other: &wgpu::Buffer, n: usize| {
        step(
            "add_vec",
            [Some(target), Some(other), None, None, None],
            [n as u32, 0, 0, 0],
            [0.0; 4],
            [div(n), 1, 1],
        )
    };
    let norm = |input: &wgpu::Buffer, weight: &wgpu::Buffer, out: &wgpu::Buffer, rows: usize| {
        step(
            "rmsnorm",
            [Some(out), Some(input), Some(weight), None, None],
            [c.n_embd as u32, 0, 0, 0],
            [c.rms_eps, 0.0, 0.0, 0.0],
            [1, rows as u32, 1],
        )
    };
    let no_int8: Option<wgpu::Buffer> = None;

    // The steps of one layer over `rows` tokens held in `a`, with these 8-bit input copies.
    let layer = |l: &mouli_llm::backend::DeviceLayer,
                 weights: &LayerWeights,
                 a: &Acts,
                 rows: usize,
                 (xq_n, xq_a, xq_h): (
        &Option<wgpu::Buffer>,
        &Option<wgpu::Buffer>,
        &Option<wgpu::Buffer>,
    )|
     -> Result<Vec<Op>, BackendError> {
        let r = rows as u32;
        let mut ops = Vec::new();
        ops.push(norm(&a.x, &weights.attn_norm, &a.xn, rows));
        ops.extend(quant(&a.xn, xq_n, c.n_embd));
        ops.push(matrix(&l.wq, &a.xn, xq_n, &a.q, rows)?);
        ops.push(matrix(&l.wk, &a.xn, xq_n, &a.kb, rows)?);
        ops.push(matrix(&l.wv, &a.xn, xq_n, &a.vb, rows)?);
        for (target, bias, n) in [
            (&a.q, &weights.bq, qd),
            (&a.kb, &weights.bk, kvd),
            (&a.vb, &weights.bv, kvd),
        ] {
            if let Some(b) = bias {
                ops.push(step(
                    "add_rows",
                    [Some(target), Some(b), None, None, None],
                    [(n * rows) as u32, n as u32, 0, 0],
                    [0.0; 4],
                    [div(n * rows), 1, 1],
                ));
            }
        }
        if let (Some(qn), Some(kn)) = (&weights.q_norm, &weights.k_norm) {
            for (target, w, heads) in [(&a.q, qn, nh), (&a.kb, kn, nkv)] {
                ops.push(step(
                    "head_norm",
                    [Some(target), None, Some(w), None, None],
                    [heads as u32, hd as u32, 0, 0],
                    [c.rms_eps, 0.0, 0.0, 0.0],
                    [(heads * rows) as u32, 1, 1],
                ));
            }
        }
        for (target, heads) in [(&a.q, nh), (&a.kb, nkv)] {
            ops.push(step(
                "rope",
                [Some(target), Some(&a.rope_tab), None, None, None],
                [heads as u32, hd as u32, c.rope_dim as u32, style],
                [0.0; 4],
                [div(heads * c.rope_dim / 2), r, 1],
            ));
        }
        ops.push(step(
            "kv_store",
            [
                None,
                Some(&a.kb),
                Some(&a.vb),
                Some(&weights.kc),
                Some(&weights.vc),
            ],
            [nkv as u32, hd as u32, max_ctx as u32, 0],
            [0.0; 4],
            [div(nkv * hd / 2), r, 1],
        ));
        ops.push(step(
            "attention",
            [
                Some(&a.attn),
                Some(&a.q),
                Some(&a.scores),
                Some(&weights.kc),
                Some(&weights.vc),
            ],
            [nh as u32, hd as u32, max_ctx as u32, group as u32],
            [scale, 0.0, 0.0, 0.0],
            [nh as u32, r, 1],
        ));
        ops.extend(quant(&a.attn, xq_a, qd));
        ops.push(matrix(&l.wo, &a.attn, xq_a, &a.xn, rows)?);
        ops.push(add(&a.x, &a.xn, c.n_embd * rows));
        ops.push(norm(&a.x, &weights.ffn_norm, &a.xn, rows));
        ops.extend(quant(&a.xn, xq_n, c.n_embd));
        ops.push(matrix(&l.w_gate, &a.xn, xq_n, &a.gate, rows)?);
        ops.push(matrix(&l.w_up, &a.xn, xq_n, &a.up, rows)?);
        ops.push(step(
            "swiglu",
            [Some(&a.hidden), Some(&a.gate), Some(&a.up), None, None],
            [(c.n_ff * rows) as u32, 0, 0, 0],
            [0.0; 4],
            [div(c.n_ff * rows), 1, 1],
        ));
        ops.extend(quant(&a.hidden, xq_h, c.n_ff));
        ops.push(matrix(&l.w_down, &a.hidden, xq_h, &a.xn, rows)?);
        ops.push(add(&a.x, &a.xn, c.n_embd * rows));
        Ok(ops)
    };

    let mut body = Vec::new();
    let mut bbody = Vec::new();
    for l in &plan.layers[layers] {
        // The cache is shared by both paths: a batch writes the positions the next token reads.
        let weights = LayerWeights {
            kc: make(nkv * max_ctx * hd / 2 * 4, STORE),
            vc: make(nkv * max_ctx * hd / 2 * 4, STORE),
            attn_norm: floats(&l.attn_norm),
            ffn_norm: floats(&l.ffn_norm),
            bq: l.bq.as_deref().map(floats),
            bk: l.bk.as_deref().map(floats),
            bv: l.bv.as_deref().map(floats),
            q_norm: l.q_norm.as_deref().map(floats),
            k_norm: l.k_norm.as_deref().map(floats),
        };
        body.extend(layer(l, &weights, &one, 1, (&xq_n, &xq_a, &xq_h))?);
        if let Some(m) = &many {
            // The 8-bit path quantises one vector; a batch reads its input as floats.
            bbody.extend(layer(
                l,
                &weights,
                m,
                batch,
                (&no_int8, &no_int8, &no_int8),
            )?);
        }
    }
    let tail = if head {
        let out_norm = floats(&plan.output_norm);
        let mut ops = vec![norm(&one.x, &out_norm, &one.xn, 1)];
        ops.extend(quant(&one.xn, &xq_n, c.n_embd));
        ops.push(matrix(&plan.output, &one.xn, &xq_n, &logits, 1)?);
        ops
    } else {
        Vec::new()
    };
    let freqs = (0..c.rope_dim / 2)
        .map(|i| c.rope_base.powf(-((2 * i) as f32) / c.rope_dim as f32))
        .collect();
    Ok(Some(Box::new(Resident {
        core: Arc::clone(core),
        max_ctx,
        n_embd: c.n_embd,
        n_vocab: c.n_vocab,
        head,
        freqs,
        x: one.x,
        ctl,
        rope_tab: one.rope_tab,
        logits,
        read,
        body,
        tail,
        batch,
        bx: many.as_ref().map(|m| m.x.clone()),
        brope: many.as_ref().map(|m| m.rope_tab.clone()),
        bbody,
    })))
}

impl Resident {
    fn encode(&self, ops: &[&[Op]], copy: Copy) -> wgpu::CommandBuffer {
        let core = &self.core;
        let mut enc = core
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            for op in ops.iter().flat_map(|s| s.iter()) {
                let pipe = match op.pipe {
                    Pipe::Matrix(ty) => &core.pipelines[&ty],
                    Pipe::Batched(ty) => &core.batched[&ty],
                    Pipe::Int8(ty) => &core.int8().expect("checked when built").mats[&ty],
                    Pipe::Quant => &core.int8().expect("checked when built").quant,
                    Pipe::Step(name) => &core.kernels.pipes[name],
                };
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &op.group, &[]);
                pass.dispatch_workgroups(op.groups[0], op.groups[1], op.groups[2]);
            }
        }
        match copy {
            Copy::Nothing => {}
            Copy::Logits => {
                enc.copy_buffer_to_buffer(
                    &self.logits,
                    0,
                    &self.read,
                    0,
                    (self.n_vocab * 4) as u64,
                );
            }
            Copy::Hidden => {
                enc.copy_buffer_to_buffer(&self.x, 0, &self.read, 0, (self.n_embd * 4) as u64);
            }
        }
        enc.finish()
    }

    /// Uploads what changes from token to token.
    fn feed(&self, x: &[f32], pos: usize) -> Result<(), BackendError> {
        self.feed_rows(x, pos, 1, &self.x, &self.rope_tab)
    }

    /// Uploads `rows` consecutive tokens starting at `pos` into `xb`, with their rotation table.
    fn feed_rows(
        &self,
        x: &[f32],
        pos: usize,
        rows: usize,
        xb: &wgpu::Buffer,
        tab_b: &wgpu::Buffer,
    ) -> Result<(), BackendError> {
        if x.len() != self.n_embd * rows {
            return Err(dev("the embedding has the wrong length"));
        }
        if pos + rows > self.max_ctx {
            return Err(dev(
                "the position is past the context this decoder was made for",
            ));
        }
        let q = &self.core.queue;
        let raw: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        q.write_buffer(xb, 0, &raw);
        q.write_buffer(&self.ctl, 0, &(pos as u32).to_le_bytes());
        let mut tab = Vec::with_capacity(rows * self.freqs.len() * 8);
        for r in 0..rows {
            for f in &self.freqs {
                let (s, c) = ((pos + r) as f32 * f).sin_cos();
                tab.extend_from_slice(&c.to_le_bytes());
                tab.extend_from_slice(&s.to_le_bytes());
            }
        }
        q.write_buffer(tab_b, 0, &tab);
        Ok(())
    }
}

impl Decoder for Resident {
    fn forward(&mut self, x: &[f32], pos: usize, logits: &mut [f32]) -> Result<(), BackendError> {
        if logits.len() != self.n_vocab {
            return Err(dev("the logits have the wrong length"));
        }
        self.feed(x, pos)?;
        let cb = self.encode(&[&self.body, &self.tail], Copy::Logits);
        self.core.queue.submit(Some(cb));
        let slice = self.read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.core.device.poll(wgpu::PollType::Wait);
        rx.recv()
            .map_err(|_| dev("the device never answered"))?
            .map_err(dev)?;
        {
            let data = slice.get_mapped_range();
            for (o, c) in logits.iter_mut().zip(data.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*c);
            }
        }
        self.read.unmap();
        Ok(())
    }

    fn advance(&mut self, x: &[f32], pos: usize) -> Result<(), BackendError> {
        self.feed(x, pos)?;
        let cb = self.encode(&[&self.body], Copy::Nothing);
        self.core.queue.submit(Some(cb));
        // Not waited for: the queue runs in order, and the next call (or the final `forward`)
        // comes after this work. Poll so finished work is released.
        let _ = self.core.device.poll(wgpu::PollType::Poll);
        Ok(())
    }

    fn advance_many(&mut self, xs: &[f32], pos0: usize, n: usize) -> Result<(), BackendError> {
        if n == 0 || xs.len() != n * self.n_embd {
            return Err(dev("the embeddings do not split into equal parts"));
        }
        let w = self.n_embd;
        let mut done = 0;
        if let (Some(bx), Some(brope)) = (&self.bx, &self.brope) {
            while n - done >= self.batch {
                let rows = self.batch;
                self.feed_rows(
                    &xs[done * w..(done + rows) * w],
                    pos0 + done,
                    rows,
                    bx,
                    brope,
                )?;
                let cb = self.encode(&[&self.bbody], Copy::Nothing);
                self.core.queue.submit(Some(cb));
                let _ = self.core.device.poll(wgpu::PollType::Poll);
                done += rows;
            }
        }
        // What is left (fewer than a batch) goes one token at a time.
        for i in done..n {
            self.advance(&xs[i * w..(i + 1) * w], pos0 + i)?;
        }
        Ok(())
    }

    fn stage(
        &mut self,
        x: &mut [f32],
        pos: usize,
        logits: Option<&mut [f32]>,
    ) -> Result<(), BackendError> {
        let want = logits.is_some();
        if want && !self.head {
            return Err(dev("this decoder has no output head"));
        }
        self.feed(x, pos)?;
        let (tail, copy, n) = if want {
            (&self.tail[..], Copy::Logits, self.n_vocab)
        } else {
            (&[][..], Copy::Hidden, self.n_embd)
        };
        let cb = self.encode(&[&self.body, tail], copy);
        self.core.queue.submit(Some(cb));
        let slice = self.read.slice(..(n * 4) as u64);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.core.device.poll(wgpu::PollType::Wait);
        rx.recv()
            .map_err(|_| dev("the device never answered"))?
            .map_err(dev)?;
        {
            let data = slice.get_mapped_range();
            let out: &mut [f32] = match logits {
                Some(l) => l,
                None => x,
            };
            if out.len() != n {
                return Err(dev("the output has the wrong length"));
            }
            for (o, c) in out.iter_mut().zip(data.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*c);
            }
        }
        self.read.unmap();
        Ok(())
    }
}

impl Core {
    /// The device copy of a matrix, uploaded the first time and found again by its key.
    pub(crate) fn weights_cached(
        &self,
        m: &MatRef,
        source: &dyn MatSource,
    ) -> Result<Arc<wgpu::Buffer>, BackendError> {
        if let Some((len, buf)) = self
            .resident
            .lock()
            .map_err(|_| dev("weight table poisoned"))?
            .get(&m.key)
        {
            if *len == m.len {
                return Ok(Arc::clone(buf));
            }
        }
        let bytes = source.bytes(m)?;
        self.weights_buffer(&Weights {
            key: m.key,
            ty: m.ty,
            bytes: &bytes,
            rows: m.rows,
            cols: m.cols,
        })
    }
}
