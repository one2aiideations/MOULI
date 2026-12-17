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

    let x = f32s(c.n_embd);
    let xn = f32s(c.n_embd);
    let q = f32s(qd);
    let kb = f32s(kvd);
    let vb = f32s(kvd);
    let attn = f32s(qd);
    let gate = f32s(c.n_ff);
    let up = f32s(c.n_ff);
    let hidden = f32s(c.n_ff);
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
    let scores = f32s(nh * max_ctx);
    let rope_tab = f32s(c.rope_dim);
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
                  output: &wgpu::Buffer|
     -> Result<Op, BackendError> {
        let weights = core.weights_cached(m, source)?;
        let row_bytes = (m.len / m.rows) as u32;
        let mut raw = Vec::with_capacity(16);
        for v in [m.rows as u32, m.cols as u32, 1u32, row_bytes] {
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
            } else {
                Pipe::Matrix(m.ty)
            },
            group: group_,
            groups: [
                rows.div_ceil(4).min(65535),
                1,
                rows.div_ceil(4).div_ceil(65535),
            ],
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
    let norm = |input: &wgpu::Buffer, weight: &wgpu::Buffer, out: &wgpu::Buffer| {
        step(
            "rmsnorm",
            [Some(out), Some(input), Some(weight), None, None],
            [c.n_embd as u32, 0, 0, 0],
            [c.rms_eps, 0.0, 0.0, 0.0],
            [1, 1, 1],
        )
    };

    let mut body = Vec::new();
    for l in &plan.layers[layers] {
        let (kc, vc) = (
            make(nkv * max_ctx * hd / 2 * 4, STORE),
            make(nkv * max_ctx * hd / 2 * 4, STORE),
        );
        let attn_norm = floats(&l.attn_norm);
        body.push(norm(&x, &attn_norm, &xn));
        body.extend(quant(&xn, &xq_n, c.n_embd));
        body.push(matrix(&l.wq, &xn, &xq_n, &q)?);
        body.push(matrix(&l.wk, &xn, &xq_n, &kb)?);
        body.push(matrix(&l.wv, &xn, &xq_n, &vb)?);
        for (target, bias, n) in [(&q, &l.bq, qd), (&kb, &l.bk, kvd), (&vb, &l.bv, kvd)] {
            if let Some(b) = bias {
                let b = floats(b);
                body.push(add(target, &b, n));
            }
        }
        if let (Some(qn), Some(kn)) = (&l.q_norm, &l.k_norm) {
            for (target, w, heads) in [(&q, qn, nh), (&kb, kn, nkv)] {
                let w = floats(w);
                body.push(step(
                    "head_norm",
                    [Some(target), None, Some(&w), None, None],
                    [heads as u32, hd as u32, 0, 0],
                    [c.rms_eps, 0.0, 0.0, 0.0],
                    [heads as u32, 1, 1],
                ));
            }
        }
        for (target, heads) in [(&q, nh), (&kb, nkv)] {
            body.push(step(
                "rope",
                [Some(target), Some(&rope_tab), None, None, None],
                [heads as u32, hd as u32, c.rope_dim as u32, style],
                [0.0; 4],
                [div(heads * c.rope_dim / 2), 1, 1],
            ));
        }
        body.push(step(
            "kv_store",
            [None, Some(&kb), Some(&vb), Some(&kc), Some(&vc)],
            [nkv as u32, hd as u32, max_ctx as u32, 0],
            [0.0; 4],
            [div(nkv * hd / 2), 1, 1],
        ));
        body.push(step(
            "attention",
            [Some(&attn), Some(&q), Some(&scores), Some(&kc), Some(&vc)],
            [nh as u32, hd as u32, max_ctx as u32, group as u32],
            [scale, 0.0, 0.0, 0.0],
            [nh as u32, 1, 1],
        ));
        body.extend(quant(&attn, &xq_a, qd));
        body.push(matrix(&l.wo, &attn, &xq_a, &xn)?);
        body.push(add(&x, &xn, c.n_embd));
        let ffn_norm = floats(&l.ffn_norm);
        body.push(norm(&x, &ffn_norm, &xn));
        body.extend(quant(&xn, &xq_n, c.n_embd));
        body.push(matrix(&l.w_gate, &xn, &xq_n, &gate)?);
        body.push(matrix(&l.w_up, &xn, &xq_n, &up)?);
        body.push(step(
            "swiglu",
            [Some(&hidden), Some(&gate), Some(&up), None, None],
            [c.n_ff as u32, 0, 0, 0],
            [0.0; 4],
            [div(c.n_ff), 1, 1],
        ));
        body.extend(quant(&hidden, &xq_h, c.n_ff));
        body.push(matrix(&l.w_down, &hidden, &xq_h, &xn)?);
        body.push(add(&x, &xn, c.n_embd));
    }
    let tail = if head {
        let out_norm = floats(&plan.output_norm);
        let mut ops = vec![norm(&x, &out_norm, &xn)];
        ops.extend(quant(&xn, &xq_n, c.n_embd));
        ops.push(matrix(&plan.output, &xn, &xq_n, &logits)?);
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
        x,
        ctl,
        rope_tab,
        logits,
        read,
        body,
        tail,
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
        if x.len() != self.n_embd {
            return Err(dev("the embedding has the wrong length"));
        }
        if pos >= self.max_ctx {
            return Err(dev(
                "the position is past the context this decoder was made for",
            ));
        }
        let q = &self.core.queue;
        let raw: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        q.write_buffer(&self.x, 0, &raw);
        q.write_buffer(&self.ctl, 0, &(pos as u32).to_le_bytes());
        let mut tab = Vec::with_capacity(self.freqs.len() * 8);
        for f in &self.freqs {
            let (s, c) = (pos as f32 * f).sin_cos();
            tab.extend_from_slice(&c.to_le_bytes());
            tab.extend_from_slice(&s.to_le_bytes());
        }
        q.write_buffer(&self.rope_tab, 0, &tab);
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
