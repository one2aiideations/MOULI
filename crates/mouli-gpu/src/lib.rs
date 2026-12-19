//! # mouli-gpu
//!
//! A GPU [`Backend`] for the MOULI engine, through `wgpu`: Vulkan on Linux and Android, Metal on
//! Apple, DirectX 12 on Windows.
//!
//! **The whole network on the device.** [`Backend::decoder`] uploads a model's weights once and
//! keeps its key/value cache on the device; a token is then one submission (about fourteen
//! dispatches per layer: norms, the projections, biases, RoPE, the cache write, attention, the
//! feed-forward block) and only the embedding goes in and the logits come out. This is what the
//! server's `--gpu` uses. It runs the Llama and Qwen families (not Gemma 4) whose matrices are
//! Q4_K, Q6_K or Q8_0; anything else, or a model whose cache or matrices do not fit the device,
//! is declined and runs on the CPU ([`Gpu::can_run`]).
//!
//! **One product at a time.** The matrix products alone can also be sent to the device
//! ([`Gpu::new`] allows it; [`Gpu::decoder_only`] turns it off). That path waits for the device
//! after each product and is slower than the CPU; it is kept for tests and measurements.
//!
//! Use one [`Gpu`] per model: the cache of uploaded matrices is keyed by [`Weights::key`],
//! which is only unique within a model.

use mouli_llm::backend::{Backend, BackendError, Weights};
use mouli_llm::gguf::GgmlType;
use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};

mod resident;

const SHADER: &str = include_str!("shader.wgsl");
const QUANT: &str = include_str!("quant.wgsl");
const INT8: &str = include_str!("int8.wgsl");

/// Pipelines that read the input as 8-bit blocks and add up with the integer dot product.
pub(crate) struct Int8 {
    pub(crate) quant: wgpu::ComputePipeline,
    pub(crate) mats: HashMap<GgmlType, wgpu::ComputePipeline>,
}

/// Why no GPU could be used.
#[derive(Debug)]
pub enum GpuError {
    /// No adapter (GPU, or software Vulkan) is present.
    NoAdapter,
    /// The device could not be opened.
    Device(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::NoAdapter => f.write_str("no GPU adapter found"),
            GpuError::Device(m) => write!(f, "opening the GPU: {m}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// What was found, for logs and the memory planner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    /// The adapter's name.
    pub name: String,
    /// `"Vulkan"`, `"Metal"`, ...
    pub api: String,
    /// `"discrete"`, `"integrated"`, `"software"` or `"other"`.
    pub kind: String,
    /// Largest single buffer the device allows, in bytes.
    pub max_buffer: u64,
}

/// The device and what is built on it, shared by the [`Gpu`] handle and the decoders made from it.
struct Core {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: HashMap<GgmlType, wgpu::ComputePipeline>,
    /// The same products for a batch of prompt tokens (`q4_k_b`, `q6_k_b` in `shader.wgsl`).
    batched: HashMap<GgmlType, wgpu::ComputePipeline>,
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    resident: Mutex<HashMap<usize, (usize, Arc<wgpu::Buffer>)>>,
    info: GpuInfo,
    max_binding: u64,
    kernels: resident::Kernels,
    int8: std::sync::OnceLock<Option<Int8>>,
}

struct Park(std::thread::Thread);

impl Wake for Park {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// Runs a future to completion on this thread.
fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::from(Arc::new(Park(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::park();
    }
}

impl Core {
    fn new() -> Result<Core, GpuError> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))
        .map_err(|_| GpuError::NoAdapter)?;
        let ai = adapter.get_info();
        // Ask for everything the adapter allows: model matrices are big.
        let limits = adapter.limits();
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("mouli-gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: limits.clone(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| GpuError::Device(e.to_string()))?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mouli-matrix"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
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
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mouli-matrix-layout"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                entry(3, wgpu::BufferBindingType::Uniform),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let mut pipelines = HashMap::new();
        for (ty, entry_point) in [
            (GgmlType::Q4_K, "q4_k"),
            (GgmlType::Q6_K, "q6_k"),
            (GgmlType::Q8_0, "q8_0"),
        ] {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            pipelines.insert(ty, pipeline);
        }
        let mut batched = HashMap::new();
        for (ty, entry_point) in [(GgmlType::Q4_K, "q4_k_b"), (GgmlType::Q6_K, "q6_k_b")] {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            batched.insert(ty, pipeline);
        }
        let info = GpuInfo {
            name: ai.name.clone(),
            api: format!("{:?}", ai.backend),
            kind: match ai.device_type {
                wgpu::DeviceType::DiscreteGpu => "discrete",
                wgpu::DeviceType::IntegratedGpu => "integrated",
                wgpu::DeviceType::Cpu => "software",
                _ => "other",
            }
            .to_string(),
            max_buffer: limits.max_buffer_size,
        };
        let kernels = resident::Kernels::new(&device);
        Ok(Core {
            device,
            queue,
            pipelines,
            batched,
            layout,
            pipeline_layout,
            resident: Mutex::new(HashMap::new()),
            info,
            max_binding: u64::from(limits.max_storage_buffer_binding_size),
            kernels,
            int8: std::sync::OnceLock::new(),
        })
    }

    /// The integer-dot pipelines, built the first time they are asked for; `None` when this
    /// device or driver refuses them.
    pub(crate) fn int8(&self) -> Option<&Int8> {
        self.int8
            .get_or_init(|| {
                self.device.push_error_scope(wgpu::ErrorFilter::Validation);
                let built = self.build_int8();
                let failed = block_on(self.device.pop_error_scope()).is_some();
                if failed {
                    None
                } else {
                    Some(built)
                }
            })
            .as_ref()
    }

    fn build_int8(&self) -> Int8 {
        let make = |label: &str, src: &str, entry: &str| {
            let module = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                });
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&self.pipeline_layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                })
        };
        let mut mats = HashMap::new();
        for (ty, name) in [
            (GgmlType::Q4_K, "q4_k"),
            (GgmlType::Q6_K, "q6_k"),
            (GgmlType::Q8_0, "q8_0"),
        ] {
            mats.insert(ty, make("mouli-int8", INT8, name));
        }
        Int8 {
            quant: make("mouli-quant", QUANT, "quant_x"),
            mats,
        }
    }

    fn resident_bytes(&self) -> u64 {
        self.resident
            .lock()
            .map_or(0, |m| m.values().map(|(n, _)| *n as u64).sum())
    }

    fn weights_buffer(&self, w: &Weights<'_>) -> Result<Arc<wgpu::Buffer>, BackendError> {
        let mut map = self
            .resident
            .lock()
            .map_err(|_| BackendError::Device("weight table poisoned".into()))?;
        if let Some((len, buf)) = map.get(&w.key) {
            if *len == w.bytes.len() {
                return Ok(Arc::clone(buf));
            }
        }
        // Whole 32-bit words: pad the end with zeros.
        let padded = w.bytes.len().div_ceil(4) * 4;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("weights"),
            size: padded as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut data = w.bytes.to_vec();
        data.resize(padded, 0);
        self.queue.write_buffer(&buf, 0, &data);
        let buf = Arc::new(buf);
        map.insert(w.key, (w.bytes.len(), Arc::clone(&buf)));
        Ok(buf)
    }

    fn run(
        &self,
        w: &Weights<'_>,
        xs: &[f32],
        t: usize,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        let Some(one) = self.pipelines.get(&w.ty) else {
            return Err(BackendError::Unsupported);
        };
        // Several vectors go in tiles of 64 rows x 64 tokens where the format has that kernel.
        let batched = self.batched.get(&w.ty).filter(|_| t > 1);
        let pipeline = batched.unwrap_or(one);
        let block = if w.ty == GgmlType::Q8_0 { 32 } else { 256 };
        if w.cols == 0 || !w.cols.is_multiple_of(block) || t == 0 || t > 65535 {
            return Err(BackendError::Unsupported);
        }
        let row_bytes = w.bytes.len() / w.rows.max(1);
        if w.bytes.len() != row_bytes * w.rows
            || xs.len() != t * w.cols
            || out.len() != t * w.rows
            || row_bytes >= 1 << 30
        {
            return Err(BackendError::Unsupported);
        }
        let padded = w.bytes.len().div_ceil(4) as u64 * 4;
        let (xb, ob) = ((xs.len() * 4) as u64, (out.len() * 4) as u64);
        if padded > self.max_binding || xb > self.max_binding || ob > self.max_binding {
            return Err(BackendError::Unsupported);
        }
        let weights = self.weights_buffer(w)?;
        let storage = |size: u64, usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let x_buf = storage(
            xb,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let o_buf = storage(
            ob,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let read_buf = storage(
            ob,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let params = [w.rows as u32, w.cols as u32, t as u32, row_bytes as u32];
        let p_buf = storage(
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let mut raw = Vec::with_capacity(xs.len() * 4);
        for v in xs {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.queue.write_buffer(&x_buf, 0, &raw);
        let mut praw = Vec::with_capacity(16);
        for v in params {
            praw.extend_from_slice(&v.to_le_bytes());
        }
        self.queue.write_buffer(&p_buf, 0, &praw);
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: weights.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: o_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: p_buf.as_entire_binding(),
                },
            ],
        });
        // A dispatch dimension holds at most 65535 groups: rows beyond that go in z.
        let rows = w.rows as u32;
        let groups = rows.div_ceil(if batched.is_some() { 64 } else { 4 });
        let (gx, gz) = (groups.min(65535), groups.div_ceil(65535));
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            let gy = if batched.is_some() {
                (t as u32).div_ceil(64)
            } else {
                t as u32
            };
            pass.dispatch_workgroups(gx, gy, gz);
        }
        enc.copy_buffer_to_buffer(&o_buf, 0, &read_buf, 0, ob);
        self.queue.submit(Some(enc.finish()));
        let slice = read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait);
        rx.recv()
            .map_err(|_| BackendError::Device("the device never answered".into()))?
            .map_err(|e| BackendError::Device(e.to_string()))?;
        {
            let data = slice.get_mapped_range();
            for (o, c) in out.iter_mut().zip(data.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*c);
            }
        }
        read_buf.unmap();
        Ok(())
    }
}

/// A GPU. As a [`Backend`] it runs a whole model on the device when it can (see
/// [`Backend::decoder`]): weights and the key/value cache stay there and a token is one
/// submission. Products one at a time are available too, but are slower than the CPU, so they are
/// off unless asked for with [`Gpu::with_products`].
pub struct Gpu {
    core: Arc<Core>,
    products: bool,
    int8: bool,
}

impl Gpu {
    /// Opens the best adapter on this machine (a software one if that is all there is). Products
    /// one at a time are on (for tests and measurements); see [`Gpu::decoder_only`].
    ///
    /// # Errors
    /// [`GpuError`] when there is no adapter or the device cannot be opened.
    pub fn new() -> Result<Gpu, GpuError> {
        let core = Arc::new(Core::new()?);
        // Quantising the input to 8 bits pays where the hardware has a fast integer dot product
        // (discrete cards); an integrated GPU does better with plain floats. `MOULI_GPU_INT8`
        // (1 or 0) overrides the guess.
        let int8 = match std::env::var("MOULI_GPU_INT8").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => core.info.kind == "discrete",
        };
        Ok(Gpu {
            core,
            products: true,
            int8,
        })
    }

    /// The same device, but a model it cannot run whole goes to the CPU instead of being sent
    /// to the device one product at a time (which is slower than the CPU).
    #[must_use]
    pub fn decoder_only(mut self) -> Gpu {
        self.products = false;
        self
    }

    /// Chooses whether the whole-model decoder reads its input as 8-bit blocks and adds up with
    /// the integer dot product (slightly different rounding than floats; faster where the device
    /// has hardware for it). The default is on for discrete GPUs only; see `MOULI_GPU_INT8`.
    #[must_use]
    pub fn with_int8(mut self, on: bool) -> Gpu {
        self.int8 = on;
        self
    }

    /// What was opened.
    pub fn info(&self) -> &GpuInfo {
        &self.core.info
    }

    /// Bytes of weights now held on the device.
    pub fn resident_bytes(&self) -> u64 {
        self.core.resident_bytes()
    }

    /// Whether this device can run the whole of `plan` (every matrix in a format and size it
    /// handles, and the caches fit). When not, use the CPU.
    pub fn can_run(&self, plan: &mouli_llm::backend::DevicePlan, max_ctx: usize) -> bool {
        resident::can_run(&self.core, plan, max_ctx)
    }
}

impl Gpu {
    /// Measures how fast the device reads its own memory, in GB/s: a kernel adds up a 128 MB
    /// buffer (the best of several runs). Token generation reads every weight once, so this is
    /// what bounds its speed. `None` if the device refuses the buffer.
    pub fn bandwidth_gbps(&self) -> Option<f64> {
        let core = &self.core;
        let bytes: u64 = (128u64 << 20).min(core.max_binding & !15);
        if bytes < 1 << 20 {
            return None;
        }
        let device = &core.device;
        let buf = |size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let data = buf(
            bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        core.queue
            .write_buffer(&data, 0, &vec![1u8; bytes as usize]);
        let groups = 1024u32;
        let sums = buf(u64::from(groups) * 64 * 4, wgpu::BufferUsages::STORAGE);
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mouli-bandwidth"),
            source: wgpu::ShaderSource::Wgsl(include_str!("bandwidth.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("read_all"),
            layout: None,
            module: &module,
            entry_point: Some("read_all"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: data.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sums.as_entire_binding(),
                },
            ],
        });
        if block_on(device.pop_error_scope()).is_some() {
            return None;
        }
        let mut best = 0.0f64;
        for round in 0..6 {
            let mut enc =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            let t = std::time::Instant::now();
            core.queue.submit([enc.finish()]);
            let _ = device.poll(wgpu::PollType::Wait);
            // The first run warms the device up.
            if round > 0 {
                best = best.max(bytes as f64 / t.elapsed().as_secs_f64().max(1e-9) / 1e9);
            }
        }
        Some(best)
    }
}

impl Backend for Gpu {
    fn name(&self) -> &str {
        &self.core.info.name
    }

    fn decoder(
        &self,
        plan: &mouli_llm::backend::DevicePlan,
        source: &dyn mouli_llm::backend::MatSource,
        max_ctx: usize,
    ) -> Result<Option<Box<dyn mouli_llm::backend::Decoder>>, BackendError> {
        resident::build(&self.core, plan, source, max_ctx, self.int8)
    }

    fn stage_decoder(
        &self,
        plan: &mouli_llm::backend::DevicePlan,
        layers: std::ops::Range<usize>,
        head: bool,
        source: &dyn mouli_llm::backend::MatSource,
        max_ctx: usize,
    ) -> Result<Option<Box<dyn mouli_llm::backend::Decoder>>, BackendError> {
        resident::build_range(&self.core, plan, source, max_ctx, layers, head, self.int8)
    }

    fn matvec(&self, w: &Weights<'_>, x: &[f32], out: &mut [f32]) -> Result<(), BackendError> {
        if !self.products {
            return Err(BackendError::Unsupported);
        }
        self.core.run(w, x, 1, out)
    }

    fn matmat(
        &self,
        w: &Weights<'_>,
        xs: &[f32],
        t: usize,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        if !self.products {
            return Err(BackendError::Unsupported);
        }
        self.core.run(w, xs, t, out)
    }
}
