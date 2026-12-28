//! Ferric core — L0 (portable device/fabric abstraction) + L1 (kernel dispatch), on `wgpu`.
//!
//! `wgpu` gives us one API over WebGPU (browser), Vulkan, Metal, DX12, and GL. This crate wraps it
//! into a tiny `Context` and the first real kernel (matmul), written ONCE in WGSL and run on any
//! fabric. The same source compiles to native (Metal/Vulkan/DX12) and to `wasm32` for the browser.
//! Numerics are validated against a plain-Rust CPU reference so "runs everywhere" also means
//! "computes the same everywhere".



pub type Result<T> = std::result::Result<T, String>;

/// Lavapipe on Mesa 26.2 (Ubuntu 26.04, the software-GPU CI runner) SIGSEGVs in the Vulkan
/// loader when two threads use devices at once: `vkGetDeviceProcAddr` during `vkCreateDevice`,
/// and `vkSetDebugUtilsObjectNameEXT` while another thread compiles a pipeline. A server opens
/// one device and keeps it; the unit tests open one per test, several at a time. One live
/// `Context` a process keeps those tests running together and changes no kernel.
///
/// The lock is reentrant for the thread that holds it, so that thread can still enumerate
/// adapters or open a second context. Depth and owner live in atomics, not thread-locals, so a
/// `Context` moved to another thread still unlocks when the last guard drops.
struct DeviceLifetimeGuard;
impl Drop for DeviceLifetimeGuard {
    fn drop(&mut self) {
        if DEVICE_LIFETIME_DEPTH.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
            DEVICE_LIFETIME_OWNER.store(0, std::sync::atomic::Ordering::Release);
            DEVICE_LIFETIME_HELD.store(false, std::sync::atomic::Ordering::Release);
        }
    }
}
static DEVICE_LIFETIME_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static DEVICE_LIFETIME_OWNER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DEVICE_LIFETIME_DEPTH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static DEVICE_LIFETIME_NEXT_THREAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
thread_local! {
    static DEVICE_LIFETIME_THREAD: u64 =
        DEVICE_LIFETIME_NEXT_THREAD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
fn device_lifetime_thread() -> u64 {
    DEVICE_LIFETIME_THREAD.with(|id| *id)
}
fn lock_device_lifetime() -> DeviceLifetimeGuard {
    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
    let me = device_lifetime_thread();
    loop {
        if DEVICE_LIFETIME_HELD.load(Acquire) && DEVICE_LIFETIME_OWNER.load(Acquire) == me {
            let depth = DEVICE_LIFETIME_DEPTH.load(Relaxed);
            if depth > 0
                && DEVICE_LIFETIME_DEPTH
                    .compare_exchange(depth, depth + 1, Acquire, Relaxed)
                    .is_ok()
            {
                if DEVICE_LIFETIME_OWNER.load(Acquire) == me {
                    return DeviceLifetimeGuard;
                }
                // The last guard dropped on another thread between the owner check and the bump.
                if DEVICE_LIFETIME_DEPTH.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
                    DEVICE_LIFETIME_OWNER.store(0, Release);
                    DEVICE_LIFETIME_HELD.store(false, Release);
                }
            }
            continue;
        }
        if DEVICE_LIFETIME_HELD
            .compare_exchange_weak(false, true, Acquire, Relaxed)
            .is_ok()
        {
            DEVICE_LIFETIME_OWNER.store(me, Release);
            DEVICE_LIFETIME_DEPTH.store(1, Release);
            return DeviceLifetimeGuard;
        }
        std::thread::yield_now();
    }
}

mod kernels;
pub use kernels::cpu; // CPU references for validation
pub use kernels::{layernorm_tree_cpu, rmsnorm_sg_cpu, rmsnorm_tree_cpu, softmax_tree_cpu};
pub mod demo; // a small deterministic Llama-style LM, same code native + browser

/// A compute context bound to one GPU adapter on whatever fabric is available.
pub struct Context {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub backend: wgpu::Backend,
    pub adapter_name: String,
    /// Whether the `subgroups` WGSL feature is enabled on this device — lets kernels use
    /// `subgroupAdd`/`subgroupBroadcast` (a hardware warp op) instead of a shared-memory barrier
    /// tree. Shipped natively (Vulkan/Metal/DX12) and in browsers (Chrome 134+); kernels that use it
    /// must guard on this flag and keep a barrier-tree fallback for the portable floor.
    pub subgroups: bool,
    /// `maxStorageBufferBindingSize` for this device — the ceiling on a single bound storage buffer
    /// (WebGPU baseline 128 MB; Safari 256 MB–1 GB; native GPUs much higher). A weight above this must
    /// be sharded across buffers, so packed-quant loaders split oversized tensors along output rows.
    pub max_binding: u64,
    /// Whether `TIMESTAMP_QUERY` was enabled — set only when `FERRIC_GPUPROF` asked for it AND the
    /// adapter offers it. Lets a compute pass record GPU-side start/end ticks around a dispatch.
    pub timestamps: bool,
    /// GPU ticks → nanoseconds for this device's timestamp counter.
    pub timestamp_period: f32,
    /// Whether `EXPERIMENTAL_COOPERATIVE_MATRIX` is enabled — the WGSL `coop_mat` types that lower to
    /// the hardware matrix units (Metal `simdgroup_matrix`, Vulkan `KHR_cooperative_matrix` → tensor
    /// cores / MFMA). Native-only (no browser spec yet); the path to real GEMM throughput on the
    /// M5's matrix hardware and NVIDIA tensor cores. Kernels using it are feature-gated + fp-order
    /// dependent, so like subgroups they stay off the bit-identical cross-fabric default path.
    pub coop_matrix: bool,
    /// Whether `SHADER_F16` is enabled — `enable f16;` + `array<f16>` in WGSL. Required for the NVIDIA
    /// tensor-core coop path: the RTX 4050 (and Intel) enumerate only f16-input cooperative-matrix
    /// configs (A/B = f16, C = f32), never f32×f32, so mixed-precision coop needs native f16 storage.
    pub shader_f16: bool,
    /// Whether `PASSTHROUGH_SHADERS` is enabled on a **Metal** device — hand-written MSL compiled by
    /// the driver and dispatched as an ordinary wgpu compute pipeline (same bind groups, same queue,
    /// same batched pass as every WGSL kernel). It is how the Metal-4 tensor-unit quantized GEMMs
    /// (`ferric_tensor::native_qgemm`) reach the M5 matrix hardware without a second command queue
    /// or a host round trip per GEMM. Metal-only on purpose: nothing else ships MSL.
    pub native_msl: bool,
    /// Held for the life of this context: see [`lock_device_lifetime`].
    _lifetime: DeviceLifetimeGuard,
}

/// An f32 tensor living in GPU memory. Ops chain Tensor→Tensor with no host readback until `to_vec`,
/// so a whole model runs on-device — this is the L2/L3 substrate (the graph executor works on these).
pub struct Tensor {
    pub buf: wgpu::Buffer,
    pub shape: Vec<usize>,
}
impl Tensor {
    pub fn len(&self) -> usize { self.shape.iter().product() }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
}

impl Context {
    /// Submit an empty batch and wait for the device to go idle — commits any pending buffer
    /// initializations. Call periodically during huge allocation bursts (tens of GB across tens of
    /// thousands of `create_buffer_init` calls, e.g. loading a mixture-of-experts model), where Metal
    /// otherwise silently drops later buffers' contents (they read back as zeros, with no error).
    pub fn flush(&self) {
        self.queue.submit(std::iter::empty());
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Whether the cooperative-matrix GEMM path produces **correct** results here. Metal only.
    /// Metal (MSL → simdgroup_matrix) is exact f32 — verified with constant operands (a=0.01, b=0.02,
    /// every output = K·2e-4, relΔ ~1e-5 across M=8…2048, square and non-square). On Vulkan the kernel
    /// now *compiles* (after let-binding the coop pointer indices to dodge the naga "Expression is not
    /// cached" panic) but every `coopLoad`/`coopMultiplyAdd`/`coopStore` chain returns **all zeros** on
    /// the RTX 4050 — both the RB and plain 8×8 kernels, at every shape. A separate, unfixed naga
    /// SPIR-V codegen bug for KHR_cooperative_matrix, distinct from the compile panic. The old
    /// "9.4/21.7 TFLOP/s on NVIDIA" numbers were zero-output false passes: coop_gemm.rs validated coop
    /// vs naive with sin inputs that cancel to ~1e-2 under a 6e-2 threshold, so an all-zero result
    /// "passed". Gated off on Vulkan until the coop ops actually compute. (The cross-fabric MODEL parity
    /// is unaffected — it runs the scalar quant matmul, never coop.)
    pub fn coop_gemm_ok(&self) -> bool {
        self.coop_matrix && matches!(self.backend, wgpu::Backend::Metal)
    }

    /// Whether the **16×16 f16-input** cooperative-matrix path is usable (NVIDIA tensor cores / Intel
    /// XMX). Those vendors enumerate only f16 A/B configs (A=B=f16, C=f32), never f32×f32, and at
    /// 16×16 (NVIDIA) — so the Metal 8×8-f32 kernel matches no supported config there and runs as
    /// zeros. This path converts A/B to f16 and uses `coop_mat16x16<f16>` with an f32 accumulator.
    /// Vulkan-only (Metal keeps the exact-f32 8×8 path); needs both coop matrix and f16.
    pub fn coop16_ok(&self) -> bool {
        self.coop_matrix && self.shader_f16 && matches!(self.backend, wgpu::Backend::Vulkan)
    }

    /// Whether the dequant-tile→`coopLoad` quant-coop prefill path is worth taking here. The kernels
    /// dequantize a weight tile into shared memory and `coopLoad` it onto the matrix unit.
    /// **Measured on an RTX 4050 (Vulkan), M = 64…2048:** it is now **correct** (rel|Δ| = 0.0 vs the
    /// scalar kernel — the old column-major coop-load garbage was fixed by transposing in the dequant so
    /// the load is row-major) but **exactly 1.0× at every M**. Both the coop path and the scalar split-K
    /// path plateau at ~1.2 TFLOP/s: reading + unpacking the 2-bit weights into shared is the ceiling, so
    /// the tensor cores (9.4 TFLOP/s on f32-coop here) sit idle waiting on dequant, and no M amortizes it
    /// (dequant scales with the weight, not with M). So on NVIDIA there is simply **no win to gate in** —
    /// this is Metal-only because Metal's scalar quant path is the slower baseline coop beats (1.6–3.3× on
    /// real models), not because NVIDIA is broken. The only tensor-core-prefill route on NVIDIA is a
    /// one-time dequant to f16 in VRAM (8× footprint) feeding the f32/f16 coop GEMM — a separate trade.
    /// `FERRIC_COOP_SHARED_FORCE` overrides the gate for debugging.
    pub fn coop_shared_ok(&self) -> bool {
        self.coop_matrix && (matches!(self.backend, wgpu::Backend::Metal) || std::env::var("FERRIC_COOP_SHARED_FORCE").is_ok())
    }
}

impl Context {
    /// Acquire the best available compute device on this fabric (native GPU or browser WebGPU).
    pub async fn new() -> Result<Self> {
        let lifetime = lock_device_lifetime();
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("no compute adapter: {e:?}"))?;
        let info = adapter.get_info();
        // Opt into subgroups when the adapter has it (native GPUs + modern browsers); harmless to
        // omit where absent, and the flag lets kernels pick a subgroup path or the barrier fallback.
        let af = adapter.features();
        let subgroups = af.contains(wgpu::Features::SUBGROUP);
        let coop_matrix = af.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);
        let shader_f16 = af.contains(wgpu::Features::SHADER_F16);
        let native_msl = af.contains(wgpu::Features::PASSTHROUGH_SHADERS) && info.backend == wgpu::Backend::Metal;
        // ⭐ GPU TIMESTAMPS: per-dispatch device time with NO host synchronisation. Every attribution
        // instrument in this repo so far either synced at the boundary it was attributing — which
        // inflated the smaller category and produced a retracted "attention is 52%" claim — or
        // aggregated a whole step and hid the answer. A timestamp query records on the GPU's own
        // clock and is read back once, so measuring costs nothing it is measuring.
        let timestamps = af.contains(wgpu::Features::TIMESTAMP_QUERY);
        // ⭐ FERRIC_MAX_BINDING reproduces a CONSTRAINED FABRIC ON ANY MACHINE.
        // Native asks for `adapter.limits()` below so big models get big buffers. The cost of that
        // is invisible and it bit hard: nothing on a developer's Metal box fails when a path
        // outgrows the 134,217,728-byte (128 MiB) `max_storage_buffer_binding_size` that lavapipe
        // AND the WebGPU baseline enforce — and "run everywhere, browser first" makes that the
        // target which must pass FIRST. `examples/flash.rs` sized a 288,000,000-byte score buffer,
        // ran green on every machine anyone here owns, and panicked the first time CI executed it
        // on a software rasterizer. Clamping only this one limit isolates the variable exactly,
        // rather than swapping in a whole downlevel profile that would also change unrelated ones.
        //     FERRIC_MAX_BINDING=134217728 cargo run -p ferric-tensor --example flash
        let requested = std::env::var("FERRIC_MAX_BINDING").ok().and_then(|v| v.parse::<u64>().ok());
        let mut limits = adapter.limits();
        if let Some(cap) = requested {
            limits.max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size.min(cap);
        }
        let max_binding = limits.max_storage_buffer_binding_size as u64;
        let mut want = wgpu::Features::empty();
        if subgroups { want |= wgpu::Features::SUBGROUP; }
        if coop_matrix { want |= wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX; }
        if shader_f16 { want |= wgpu::Features::SHADER_F16; }
        // Requesting it changes no existing kernel: it only permits `create_shader_module_passthrough`.
        if native_msl { want |= wgpu::Features::PASSTHROUGH_SHADERS; }
        // Only when asked: a query set costs memory and some drivers slow down with it enabled.
        if timestamps && std::env::var("FERRIC_GPUPROF").is_ok() {
            want |= wgpu::Features::TIMESTAMP_QUERY;
        }
        // wgpu gates EXPERIMENTAL_* features behind an explicit acknowledgment token (WIP APIs that
        // may have UB). We opt in only when the adapter advertises cooperative matrix.
        let experimental = if coop_matrix {
            unsafe { wgpu::ExperimentalFeatures::enabled() }
        } else {
            wgpu::ExperimentalFeatures::disabled()
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("ferric"),
                required_features: want,
                // request the adapter's real limits: native gets big buffers (big models); in a
                // browser this resolves to the WebGPU baseline, so cross-fabric portability holds.
                // `limits` is that, with FERRIC_MAX_BINDING optionally clamping the binding size so
                // the constrained fabric can be reproduced here — see above.
                required_limits: limits,
                experimental_features: experimental,
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("no compute device: {e:?}"))?;
        let ts_on = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let period = queue.get_timestamp_period();
        Ok(Self { device, queue, backend: info.backend, adapter_name: info.name, subgroups, max_binding,
                  timestamps: ts_on, timestamp_period: period, coop_matrix, shader_f16, native_msl,
                  _lifetime: lifetime })
    }

    /// Enumerate EVERY compute adapter present (all GPUs across all backends + software/CPU adapters),
    /// so the scheduler can use all of them, not just one. Returns (name, backend, device_type).
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn enumerate() -> Vec<(String, wgpu::Backend, wgpu::DeviceType)> {
        let _lifetime = lock_device_lifetime();
        let instance = wgpu::Instance::default();
        instance.enumerate_adapters(wgpu::Backends::all()).await.iter()
            .map(|a| { let i = a.get_info(); (i.name, i.backend, i.device_type) })
            .collect()
    }

    /// Build a Context on a specific enumerated adapter (by index into `enumerate()`), so each GPU in
    /// the machine can be its own device in the fabric.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn for_adapter(idx: usize) -> Result<Self> {
        let lifetime = lock_device_lifetime();
        let instance = wgpu::Instance::default();
        let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
        let adapter = adapters.into_iter().nth(idx).ok_or_else(|| format!("no adapter at index {idx}"))?;
        let info = adapter.get_info();
        let subgroups = adapter.features().contains(wgpu::Features::SUBGROUP);
        let max_binding = wgpu::Limits::downlevel_defaults().max_storage_buffer_binding_size as u64;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("ferric"),
                required_features: if subgroups { wgpu::Features::SUBGROUP } else { wgpu::Features::empty() },
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("no compute device: {e:?}"))?;
        Ok(Self { device, queue, backend: info.backend, adapter_name: info.name, subgroups, max_binding,
                  timestamps: false, timestamp_period: 1.0, coop_matrix: false, shader_f16: false, native_msl: false,
                  _lifetime: lifetime })
    }

    pub(crate) fn storage(&self, label: &str, data: &[f32]) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    }
    pub(crate) fn storage_u32(&self, label: &str, data: &[u32]) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    }
    /// Copy a buffer into a fresh one of the same byte length (used for Reshape/Cast — data unchanged).
    pub(crate) fn copy_buf(&self, src: &wgpu::Buffer, len: usize) -> wgpu::Buffer {
        let dst = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dup"),
            size: (len * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, 0, &dst, 0, (len * 4) as u64);
        self.queue.submit([enc.finish()]);
        dst
    }
    pub(crate) fn uniform_u32(&self, label: &str, data: &[u32]) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::UNIFORM,
        })
    }
    /// An empty output storage buffer of `len` f32s (readable back via `readback`).
    pub(crate) fn out_buffer(&self, len: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out"),
            size: (len * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }
    /// Compile WGSL to a shader module, honouring `FERRIC_UNCHECKED_SHADERS`.
    ///
    /// WebGPU mandates bounds checks on every buffer and array access, and they are not free: LlamaWeb
    /// measured **14% of decode and 23% of prefill** attributable to them, up to 42% on some devices.
    /// That is a large enough share to be worth measuring on this runtime rather than inheriting as a
    /// given, and wgpu exposes the switch — `create_shader_module_trusted`. **No fork change is needed**;
    /// an earlier note in this workspace assumed one was.
    ///
    /// # Safety and why this is off by default
    ///
    /// Unchecked means an out-of-bounds access in any kernel is undefined behaviour rather than a
    /// clamped read. Ferric's kernels compute indices from uniform-buffer dimensions, so a wrong
    /// `info` value becomes a wild read instead of a harmless clamp. It is therefore:
    ///   * **opt-in by environment variable**, never a default,
    ///   * **native-only** — under WebGPU the browser enforces its own checks and this must not be
    ///     reachable from the wasm build at all.
    ///
    /// Use it to measure the tax, and to ship only behind an explicit, documented flag.
    fn shader_module(&self, label: &str, src: String) -> wgpu::ShaderModule {
        let desc = wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(src)),
        };
        #[cfg(not(target_arch = "wasm32"))]
        if unchecked_shaders() {
            // SAFETY: opt-in via FERRIC_UNCHECKED_SHADERS. The caller has asserted that every kernel
            // indexes in bounds; nothing here can verify that, which is exactly why it is not a default.
            return unsafe {
                self.device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked())
            };
        }
        self.device.create_shader_module(desc)
    }

    /// Compile a WGSL compute pipeline (entry `main`, auto bind-group layout).
    /// Kernels that reference `det_` get the deterministic-math preamble
    /// prepended — the exact-ops transcendentals that keep every kernel on the
    /// cross-fabric bit-identical path (see kernels::DET_MATH_WGSL).
    pub(crate) fn pipeline(&self, label: &str, wgsl: &str) -> wgpu::ComputePipeline {
        let src = if wgsl.contains("det_") {
            format!("{}\n{wgsl}", kernels::DET_MATH_WGSL)
        } else {
            wgsl.to_string()
        };
        let module = self.shader_module(label, src);
        self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    }
    /// Dispatch a compute pipeline over `binds` with `groups` workgroups (queue-ordered before readback).
    pub(crate) fn dispatch(&self, pipeline: &wgpu::ComputePipeline, binds: &[&wgpu::Buffer], groups: (u32, u32, u32)) {
        let entries: Vec<wgpu::BindGroupEntry> = binds.iter().enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
            .collect();
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        self.queue.submit([enc.finish()]);
    }
    /// Read `len` f32s back from a storage buffer (works native + wasm).
    pub(crate) async fn readback(&self, buf: &wgpu::Buffer, len: usize) -> Result<Vec<f32>> {
        let bytes = (len * 4) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, bytes);
        self.queue.submit([enc.finish()]);
        let (tx, rx) = flume::bounded(1);
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv_async().await.map_err(|e| format!("recv: {e:?}"))?.map_err(|e| format!("map: {e:?}"))?;
        let data = staging.slice(..).get_mapped_range().map_err(|e| format!("map range: {e:?}"))?;
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }

    /// C = A(m×k) · B(k×n), row-major, f32. One kernel, any fabric.
    pub async fn matmul(&self, a: &[f32], b: &[f32], m: u32, k: u32, n: u32) -> Result<Vec<f32>> {
        assert_eq!(a.len(), (m * k) as usize);
        assert_eq!(b.len(), (k * n) as usize);
        let out_len = (m * n) as usize;
        let out_bytes = (out_len * 4) as u64;

        let a_buf = self.storage("a", a);
        let b_buf = self.storage("b", b);
        let dims_buf = self.uniform_u32("dims", &[m, k, n, 0]);
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Same det-math preamble rule as Context::pipeline, and routed through the same
        // `shader_module` helper so the bounds-check policy cannot drift between the two paths.
        let shader = self.shader_module(
            "matmul",
            format!("{}\n{MATMUL_WGSL}", kernels::DET_MATH_WGSL),
        );
        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("matmul"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matmul-bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: a_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dims_buf.as_entire_binding() },
            ],
        });

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("matmul"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let gx = (m + 15) / 16;
            let gy = (n + 15) / 16;
            pass.dispatch_workgroups(gx, gy, 1);
        }
        // copy to a mappable staging buffer for readback
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_bytes);
        self.queue.submit([enc.finish()]);

        // async readback that works on native (poll blocks) and wasm (browser drives the queue)
        let (tx, rx) = flume::bounded(1);
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv_async().await.map_err(|e| format!("recv: {e:?}"))?.map_err(|e| format!("map: {e:?}"))?;
        let data = staging.slice(..).get_mapped_range().map_err(|e| format!("map range: {e:?}"))?;
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }
}

pub(crate) const MATMUL_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read>       a: array<f32>;
@group(0) @binding(1) var<storage, read>       b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform>             dims: vec4<u32>; // m, k, n, _

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let m = dims.x; let k = dims.y; let n = dims.z;
    let row = gid.x; let col = gid.y;
    if (row >= m || col >= n) { return; }
    var acc: f32 = 0.0;
    // portable-det: barriered MAC — forces the plain rounded sequence even on
    // compilers we can't configure (the browser's). Value-identical under
    // strict compilers; see kernels::DET_MATH_WGSL.
    for (var i: u32 = 0u; i < k; i = i + 1u) {
        acc = det_bar(acc + det_bar(a[row * k + i] * b[i * n + col], dims.w), dims.w);
    }
    out[row * n + col] = acc;
}
"#;

/// Plain-Rust CPU reference (the source of truth for validation).
pub fn matmul_cpu(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += a[row * k + i] * b[i * n + col];
            }
            c[row * n + col] = acc;
        }
    }
    c
}

/// Max absolute difference between two equal-length vectors.
pub fn max_abs_diff(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

/// `FERRIC_UNCHECKED_SHADERS=1` compiles kernels with WebGPU's mandatory bounds checks relaxed.
///
/// Read once: the value cannot change meaningfully mid-process, and a per-compile `var()` would put a
/// lock on a path that runs for every kernel.
#[cfg(not(target_arch = "wasm32"))]
fn unchecked_shaders() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("FERRIC_UNCHECKED_SHADERS").as_deref(), Ok("1") | Ok("true")))
}
