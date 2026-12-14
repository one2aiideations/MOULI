//! # mouli-gpu
//!
//! A GPU [`Backend`] for the MOULI engine. The weight-matrix products (Q4_K, Q6_K, Q8_0) run
//! as compute shaders through `wgpu`, which uses Vulkan on Linux and Android, Metal on Apple
//! and DirectX 12 on Windows. Weights are uploaded once per matrix and stay on the device;
//! only the input and output vectors cross per product. Anything else (other formats, a matrix
//! larger than the device allows) is declined, and the engine runs it on the CPU.
//!
//! This first version moves only the matrix products: norms, rope and attention still run on
//! the CPU, so each product waits for the device. It is correct and keeps the weights off the
//! CPU, but it is not yet fast; running whole layers on the device is the next step.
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

const SHADER: &str = include_str!("shader.wgsl");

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

/// A GPU used to compute weight-matrix products.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: HashMap<GgmlType, wgpu::ComputePipeline>,
    layout: wgpu::BindGroupLayout,
    resident: Mutex<HashMap<usize, (usize, Arc<wgpu::Buffer>)>>,
    info: GpuInfo,
    max_binding: u64,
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

impl Gpu {
    /// Opens the best adapter on this machine (a software one if that is all there is).
    ///
    /// # Errors
    /// [`GpuError`] when there is no adapter or the device cannot be opened.
    pub fn new() -> Result<Gpu, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))
        .ok_or(GpuError::NoAdapter)?;
        let ai = adapter.get_info();
        // Ask for everything the adapter allows: model matrices are big.
        let limits = adapter.limits();
        let (device, queue) = block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("mouli-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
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
                entry_point,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            pipelines.insert(ty, pipeline);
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
        Ok(Gpu {
            device,
            queue,
            pipelines,
            layout,
            resident: Mutex::new(HashMap::new()),
            info,
            max_binding: u64::from(limits.max_storage_buffer_binding_size),
        })
    }

    /// What was opened.
    pub fn info(&self) -> &GpuInfo {
        &self.info
    }

    /// Bytes of weights now held on the device.
    pub fn resident_bytes(&self) -> u64 {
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
        let Some(pipeline) = self.pipelines.get(&w.ty) else {
            return Err(BackendError::Unsupported);
        };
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
        let (gx, gz) = (rows.min(65535), rows.div_ceil(65535));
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
            pass.dispatch_workgroups(gx, t as u32, gz);
        }
        enc.copy_buffer_to_buffer(&o_buf, 0, &read_buf, 0, ob);
        self.queue.submit(Some(enc.finish()));
        let slice = read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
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

impl Backend for Gpu {
    fn name(&self) -> &str {
        &self.info.name
    }

    fn matvec(&self, w: &Weights<'_>, x: &[f32], out: &mut [f32]) -> Result<(), BackendError> {
        self.run(w, x, 1, out)
    }

    fn matmat(
        &self,
        w: &Weights<'_>,
        xs: &[f32],
        t: usize,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        self.run(w, xs, t, out)
    }
}
