//! Ferric L2 — a general N-dimensional tensor runtime on the GPU fabric.
//!
//! This is the substrate the whole ecosystem is meant to stand on: not fixed-shape, hand-fused
//! kernels for one architecture, but a real tensor with **arbitrary rank, strided views, and
//! broadcasting**, plus **general** elementwise ops, **general** reductions over any axes, and
//! **batched** matmul. The transformer kernels in `ferric-core` become fused fast-paths of this.
//!
//! Design: eager execution, tensors are `Arc`-shared f32 buffers described by (shape, strides,
//! offset). Views (`reshape`/`permute`/`transpose`/`broadcast_to`) are zero-copy stride tricks;
//! `contiguous()` materializes. One general strided kernel powers elementwise + broadcasting; a
//! segmented kernel powers reductions; a batched kernel powers matmul. Validated against a strided
//! CPU reference on general shapes (broadcasting, non-contiguous inputs, arbitrary reduction axes).
//!
//! Next fabric layers (in progress): dtypes (f16/bf16/int), autograd tape for training, op fusion,
//! and the heterogeneous scheduler.

use ferric_core::Context;
use std::sync::Arc;
use wgpu::util::DeviceExt;

pub mod autograd; // reverse-mode autodiff (training)
pub mod cpu; // strided CPU reference (validation source of truth)
pub mod cpu_simd; // CPU vector-unit kernels + worker pool: the fabric's second compute unit
pub mod iq_grids;
pub mod iq_grids2; // IQ2_XS / IQ2_S / IQ3_S / IQ1_S grids for the raw-block kernels
pub mod iq_raw; // IQ1_S / IQ1_M / IQ2_XS / IQ2_S / IQ3_S packed matmul
pub mod gq; // grouped-int / FP8 / FP4 packed matmul for GPTQ, AWQ, compressed-tensors, FP8, ModelOpt
pub mod dtype; // f16/bf16 half-precision storage + on-device dequant
#[cfg(not(target_arch = "wasm32"))]
pub mod bound; // keeping weights held, sequence state and working memory within N bytes
#[cfg(not(target_arch = "wasm32"))]
pub mod filew; // file-backed weights: the model file's pages are the device buffer, no copies
#[cfg(not(target_arch = "wasm32"))]
pub mod mlxq; // matrices as MLX writes them to safetensors (8-bit affine, BF16), read from the file's own bytes
pub mod survey; // what a loader will hold, found by running it on nothing

/// Run `build` under error scopes that catch both Validation and Internal failures.
///
/// Metal reports a failed `newComputePipelineState` as `PipelineError::Linkage`, and wgpu maps
/// Linkage to `CreateComputePipelineError::Internal`. A Validation-only scope misses that error,
/// and wgpu's default uncaptured handler panics. Tensor-unit probes must decline the route instead.
#[cfg(target_os = "macos")]
pub(crate) fn catch_pipeline_errors<T>(dev: &wgpu::Device, build: impl FnOnce() -> T) -> Result<T, wgpu::Error> {
    let internal = dev.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = dev.push_error_scope(wgpu::ErrorFilter::Validation);
    let built = build();
    let validation_err = pollster::block_on(validation.pop());
    let internal_err = pollster::block_on(internal.pop());
    match validation_err.or(internal_err) {
        Some(e) => Err(e),
        None => Ok(built),
    }
}
pub mod fuse; // kernel fusion via runtime WGSL codegen (the optimizing-compiler seed)
pub mod fwht; // blockwise Walsh–Hadamard transform (PrismML Bonsai 2 rotated-basis activations)
pub mod kvquant; // block-quantized KV cache: q8_0/q4_0/q4_1 blocks that grow one row at a time
mod attn; // causal attention in one kernel for every head width, off Metal
mod lanes; // the norms and the delta net's steps, a row to a workgroup, off Metal
mod four; // convolution, matrix product and attention of picture networks, four numbers at a time
pub mod nn; // transformer blocks expressed on the general runtime
pub mod wave; // what a vocoder adds: the snake, causal convolutions made in pieces
pub mod optim; // optimizers (Adam)
#[cfg(all(target_os = "macos", not(target_arch = "wasm32")))]
pub mod metal4;
#[cfg(all(target_os = "macos", not(target_arch = "wasm32")))]
pub mod native_qgemm;
/// NVIDIA native tier (driver API over dlopen; linux/windows only). See `cuda.rs`.
pub mod cuda;
/// Tenstorrent native tier, host side (tt-kmd ioctl UAPI; linux only). See `tenstorrent.rs`.
pub mod tenstorrent;
#[cfg(all(target_os = "macos", target_arch = "aarch64", not(target_arch = "wasm32")))]
pub mod npu_coreml; // Metal 4 tensor-unit GEMM backend (~280× the WGSL path on Apple silicon)
#[cfg(not(target_arch = "wasm32"))]
pub mod sched; // L7 heterogeneous scheduler (GPU + CPU as one fabric)
#[cfg(not(target_arch = "wasm32"))]
pub mod ws; // WebSocket bridge so a browser tab is a scheduler device
pub mod sciml; // physics-informed / scientific-ML building blocks (SIREN PINN net + differentiable deriv)
pub use autograd::{grad, Var};
pub use sciml::{deriv, flatten, mse, rar_select, scalar, unflatten, Act, Causal, FourierNet, Lbfgs, LbfgsResult, LbfgsStop, LossBalancer, Mlp, NtkBalancer, Rba, Siren};
pub mod image; // PPM in, preprocessed tensor out — no image-codec dependency
pub use dtype::{Iq4XsWeights, Iq4NlWeights, Mxfp4Weights, DType, Half, QMatrix, QShard, Q2_0Weights, Q4_0Weights, Q4_1Weights, Q5_0Weights, Q5_1Weights, Q4_KWeights, Q5_KWeights, Q6_KWeights, Q8_0Weights, QRow, QTensor, Ternary};
pub use optim::Adam;

/// A general N-D f32 tensor: an Arc-shared device buffer viewed through (shape, strides, offset).
#[derive(Clone)]
pub struct Tensor {
    ctx: Arc<Context>,
    buf: Arc<wgpu::Buffer>,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>, // element strides (row-major by default)
    offset: usize,
}

fn contig_strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}
fn numel(shape: &[usize]) -> usize { shape.iter().product() }

/// Broadcast two shapes NumPy-style (right-aligned). Returns the result shape.
fn broadcast_shapes(a: &[usize], b: &[usize]) -> Vec<usize> {
    let r = a.len().max(b.len());
    let mut out = vec![0usize; r];
    for i in 0..r {
        let da = if i + a.len() >= r { a[i + a.len() - r] } else { 1 };
        let db = if i + b.len() >= r { b[i + b.len() - r] } else { 1 };
        assert!(da == db || da == 1 || db == 1, "shapes {a:?} and {b:?} not broadcastable at dim {i}");
        out[i] = da.max(db);
    }
    out
}

impl Tensor {
    pub fn numel(&self) -> usize { numel(&self.shape) }
    /// The underlying wgpu buffer (external interop — e.g. handing tensors to the Metal-4 resident
    /// path or other raw-backend consumers). Offsets/strides still apply; see `offset`/`strides`.
    pub fn buffer(&self) -> &wgpu::Buffer { &self.buf }
    /// The refcounted buffer. `Metal4`'s resident API (`bmm_resident`, `linear_resident`) is public and takes
    /// `&Arc<wgpu::Buffer>`, but `buffer()` hands out a plain `&wgpu::Buffer` — so there was no way to call
    /// those entry points from outside this crate. In-crate callers reached the private field directly.
    pub fn buf_arc(&self) -> &Arc<wgpu::Buffer> { &self.buf }
    pub fn rank(&self) -> usize { self.shape.len() }
    /// Is this view already laid out as a packed row-major buffer?
    ///
    /// A dimension of extent 1 imposes no constraint on its stride — there is no second element for it to
    /// reach — so comparing it against the packed stride reports a false negative. That matters on the hot
    /// path: during decode `t == 1`, so `qkv.narrow(1, 0, q_out)` is *physically* contiguous while the
    /// naive predicate calls it strided and forces a materialising copy every layer, every token.
    ///
    /// `offset == 0` deliberately stays required, and the reason is stronger than it first looked. An
    /// audit of all 57 kernels found that exactly **three** thread a tensor's `offset` into every read:
    /// `cat`, `gather` and `binary`. The other 52 index from element 0. (An earlier version of this
    /// comment said "9", counted by grepping `offset as u32` — which double-counts call sites and, worse,
    /// catches `rope`/`rope_scaled`, whose `offset` parameter is the **sequence position**, not a buffer
    /// offset. The error ran in the dangerous direction: it made this guard look optional.)
    ///
    /// Two of the hazards are not kernels at all, which is what makes relaxing this genuinely unsafe:
    /// `reshape` and `reduce` both rely on `contiguous()` having materialised, and read from the buffer
    /// start. Both are corrected below, but the invariant is now explicit rather than accidental:
    /// **`contiguous()` returns a tensor whose data begins at its `offset`, and callers that ignore
    /// `offset` must not consume its result.**
    ///
    /// There is also a platform trap: `metal4_linear` honours offsets while its WGSL fallbacks
    /// `matmul_bt` / `matmul_bt_act` do not, so relaxing this would make correctness depend on macOS and
    /// `FERRIC_METAL4` — silently. `examples/dispatch_budget.rs` measures what the remaining copies cost;
    /// the intended fix is a fused split kernel at the one call site that needs it, not 52 kernel edits.
    pub fn is_contiguous(&self) -> bool {
        if self.offset != 0 { return false; }
        let c = contig_strides(&self.shape);
        self.shape.iter().zip(&self.strides).zip(&c).all(|((&d, &s), &cs)| d == 1 || s == cs)
    }

    // ---- construction / io ----
    pub fn from_vec(ctx: &Arc<Context>, data: &[f32], shape: &[usize]) -> Tensor {
        assert_eq!(data.len(), numel(shape), "data len != shape product");
        fresh_bytes(ctx, data.len() * 4);
        let data = survey::first_page(data);
        let buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tensor"),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        });
        Tensor { ctx: ctx.clone(), buf: Arc::new(buf), shape: shape.to_vec(), strides: contig_strides(shape), offset: 0 }
    }

    /// A contiguous [shape] view over a shared GPU buffer (offset 0). The buffer may be **larger**
    /// than `numel(shape)` — e.g. a preallocated KV cache; the kernel reads only the first
    /// `numel(shape)` elements. This is what lets the cache grow-in-place without re-copying.
    pub fn from_arc(ctx: &Arc<Context>, buf: Arc<wgpu::Buffer>, shape: &[usize]) -> Tensor {
        Tensor { ctx: ctx.clone(), buf, shape: shape.to_vec(), strides: contig_strides(shape), offset: 0 }
    }
    pub fn zeros(ctx: &Arc<Context>, shape: &[usize]) -> Tensor { Self::from_vec(ctx, &vec![0.0; numel(shape)], shape) }
    /// Wrap a freshly-computed contiguous device buffer as a tensor (crate-internal).
    pub(crate) fn from_parts(ctx: &Arc<Context>, buf: wgpu::Buffer, shape: Vec<usize>) -> Tensor {
        let strides = contig_strides(&shape);
        Tensor { ctx: ctx.clone(), buf: Arc::new(buf), shape, strides, offset: 0 }
    }

    /// Materialize (contiguous) and read back to host in logical row-major order.
    pub async fn to_vec(&self) -> Vec<f32> {
        let c = self.contiguous();
        readback(&c.ctx, &c.buf, c.numel()).await
    }

    // ---- zero-copy views ----
    pub fn reshape(&self, shape: &[usize]) -> Tensor {
        assert_eq!(numel(shape), self.numel(), "reshape changes numel");
        let c = self.contiguous();
        // Carry `c.offset` rather than hardcoding 0. Today `contiguous()` always materialises when the
        // offset is nonzero, so this is identical — but hardcoding it meant that the moment that stopped
        // being true, every reshape would silently alias the HEAD of the parent buffer. Shapes and numel
        // still match, nothing asserts, and the model emits fluent wrong text.
        Tensor { ctx: c.ctx, buf: c.buf, strides: contig_strides(shape), shape: shape.to_vec(), offset: c.offset }
    }
    pub fn permute(&self, perm: &[usize]) -> Tensor {
        assert_eq!(perm.len(), self.rank(), "permute rank mismatch");
        Tensor {
            ctx: self.ctx.clone(), buf: self.buf.clone(), offset: self.offset,
            shape: perm.iter().map(|&p| self.shape[p]).collect(),
            strides: perm.iter().map(|&p| self.strides[p]).collect(),
        }
    }
    pub fn transpose(&self, a: usize, b: usize) -> Tensor {
        let mut p: Vec<usize> = (0..self.rank()).collect();
        p.swap(a, b);
        self.permute(&p)
    }
    /// Broadcast to a larger shape (right-aligned); broadcast dims get stride 0.
    pub fn broadcast_to(&self, shape: &[usize]) -> Tensor {
        let r = shape.len();
        assert!(r >= self.rank(), "cannot broadcast to fewer dims");
        let mut strides = vec![0usize; r];
        for i in 0..self.rank() {
            let (si, di) = (self.rank() - 1 - i, r - 1 - i);
            if self.shape[si] == shape[di] {
                strides[di] = self.strides[si];
            } else {
                assert_eq!(self.shape[si], 1, "cannot broadcast dim {} of {:?} to {:?}", si, self.shape, shape);
                strides[di] = 0;
            }
        }
        Tensor { ctx: self.ctx.clone(), buf: self.buf.clone(), shape: shape.to_vec(), strides, offset: self.offset }
    }

    /// Zero-copy slice along `dim`: rows/cols [start, start+len). A strided view — no copy until an
    /// op materializes it. This is how interleaved projections (e.g. Qwen3.5's fused qkvz) get split.
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Tensor {
        assert!(start + len <= self.shape[dim], "narrow {start}+{len} out of range for dim {dim} ({})", self.shape[dim]);
        let mut shape = self.shape.clone();
        shape[dim] = len;
        Tensor {
            ctx: self.ctx.clone(), buf: self.buf.clone(), shape,
            strides: self.strides.clone(), offset: self.offset + start * self.strides[dim],
        }
    }

    /// Concatenate two tensors along `dim`. Both may be strided views (no pre-materialization).
    /// Output-indexed: each thread decides which side it reads from, so this stays within the
    /// WebGPU baseline 4-storage-buffer limit. `cat_all` folds a slice of tensors through this.
    pub fn cat(&self, other: &Tensor, dim: usize) -> Tensor {
        assert_eq!(self.rank(), other.rank(), "cat: rank mismatch");
        for d in 0..self.rank() {
            if d != dim { assert_eq!(self.shape[d], other.shape[d], "cat: dim {d} mismatch {:?} vs {:?}", self.shape, other.shape); }
        }
        let mut shape = self.shape.clone();
        shape[dim] += other.shape[dim];
        let n = numel(&shape);
        let out = empty(&self.ctx, n);
        // info: [rank, dim, n, offA, offB, aDim, shape[r], aStr[r], bStr[r]]
        // 2D grid: n can exceed the 65535-workgroup (4.19M-element) 1D cap — a long-prompt hybrid
        // prefill's rope/proj concats do.
        let (grid, rs) = groups2d(n);
        let mut info = vec![self.rank() as u32, dim as u32, n as u32, self.offset as u32, other.offset as u32, self.shape[dim] as u32];
        info.extend(shape.iter().map(|&x| x as u32));
        info.extend(self.strides.iter().map(|&x| x as u32));
        info.extend(other.strides.iter().map(|&x| x as u32));
        info.push(rs);
        run(&self.ctx, CAT_WGSL, "cat", &[&self.buf, &other.buf, &out, &u32buf(&self.ctx, &info)], grid);
        Tensor::from_parts(&self.ctx, out, shape)
    }

    /// A **private** copy of this tensor's contents in a buffer nobody else holds.
    ///
    /// [`Tensor::contiguous`] is deliberately not this: for an already-contiguous input it returns
    /// `self.clone()`, and since [`Tensor`]'s buffer is an `Arc<wgpu::Buffer>`, that shares the same
    /// GPU allocation. Sharing is right for read-only use and is why decode is cheap. It is wrong for
    /// any kernel that writes its input **in place**, where every other handle silently observes the
    /// write — including handles taken specifically to undo it. See
    /// `examples/gdn_state_aliasing.rs`, which reproduces exactly that against a snapshot.
    pub fn deep_copy(&self) -> Tensor {
        let src = self.contiguous();
        let n = src.numel();
        // The copy must see every dispatch queued before it, or it duplicates stale contents — the
        // same ordering hazard `readback` flushes for.
        flush_batch(&self.ctx);
        let dst = empty(&self.ctx, n);
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src.buf.as_ref(), (src.offset * 4) as u64, &dst, 0, (n * 4) as u64);
        self.ctx.queue.submit([enc.finish()]);
        Tensor::from_parts(&self.ctx, dst, src.shape.clone())
    }

    /// Materialize a (possibly strided/broadcast) view into a fresh contiguous buffer.
    ///
    /// ⚠ Returns `self.clone()` — the SAME device buffer — when the input is already contiguous. If
    /// you need a buffer you can write without the caller seeing it, use [`Tensor::deep_copy`].
    pub fn contiguous(&self) -> Tensor {
        if self.is_contiguous() {
            return self.clone();
        }
        let n = self.numel();
        let out = empty(&self.ctx, n);
        // info: [rank, n, offset, row_stride, shape..., strides...]; 2D grid so n can exceed 4.19M.
        let (grid, rs) = groups2d(n);
        let mut info = vec![self.rank() as u32, n as u32, self.offset as u32, rs];
        info.extend(self.shape.iter().map(|&x| x as u32));
        info.extend(self.strides.iter().map(|&x| x as u32));
        run(&self.ctx, GATHER_WGSL, "gather", &[&self.buf, &out, &u32buf(&self.ctx, &info)], grid);
        Tensor { ctx: self.ctx.clone(), buf: Arc::new(out), shape: self.shape.clone(), strides: contig_strides(&self.shape), offset: 0 }
    }

    // ---- general broadcasting elementwise ----
    fn binary(&self, other: &Tensor, op: u32) -> Tensor {
        let shape = broadcast_shapes(&self.shape, &other.shape);
        let a = self.broadcast_to(&shape);
        let b = other.broadcast_to(&shape);
        let n = numel(&shape);
        let out = empty(&self.ctx, n);
        // info: [rank, op, n, offA, offB, shape..., aStr..., bStr...]
        let mut info = vec![shape.len() as u32, op, n as u32, a.offset as u32, b.offset as u32];
        info.extend(shape.iter().map(|&x| x as u32));
        info.extend(a.strides.iter().map(|&x| x as u32));
        info.extend(b.strides.iter().map(|&x| x as u32));
        let (bgrid, brs) = groups2d(n); info.push(brs);
        run(&self.ctx, BINARY_WGSL, "binary", &[&a.buf, &b.buf, &out, &u32buf(&self.ctx, &info)], bgrid);
        Tensor { ctx: self.ctx.clone(), buf: Arc::new(out), shape: shape.clone(), strides: contig_strides(&shape), offset: 0 }
    }
    pub fn add(&self, o: &Tensor) -> Tensor { self.binary(o, 0) }
    pub fn sub(&self, o: &Tensor) -> Tensor { self.binary(o, 1) }
    pub fn mul(&self, o: &Tensor) -> Tensor { self.binary(o, 2) }
    pub fn div(&self, o: &Tensor) -> Tensor { self.binary(o, 3) }
    pub fn maximum(&self, o: &Tensor) -> Tensor { self.binary(o, 4) }

    fn unary(&self, op: u32) -> Tensor {
        let c = self.contiguous();
        let n = c.numel();
        let out = empty(&self.ctx, n);
        let (ugrid, urs) = groups2d(n);
        run(&self.ctx, UNARY_WGSL, "unary", &[&c.buf, &out, &u32buf(&self.ctx, &[op, n as u32, urs])], ugrid);
        Tensor { ctx: self.ctx.clone(), buf: Arc::new(out), shape: c.shape, strides: c.strides, offset: 0 }
    }
    pub fn exp(&self) -> Tensor { self.unary(0) }
    pub fn neg(&self) -> Tensor { self.unary(1) }
    pub fn relu(&self) -> Tensor { self.unary(2) }
    pub fn sqrt(&self) -> Tensor { self.unary(3) }
    pub fn relu_mask(&self) -> Tensor { self.unary(4) } // 1 where x>0 else 0 (relu' )
    pub fn abs(&self) -> Tensor { self.unary(5) }
    pub fn sigmoid(&self) -> Tensor { self.unary(6) }
    pub fn silu(&self) -> Tensor { self.unary(7) }
    pub fn gelu(&self) -> Tensor { self.unary(8) }
    /// GELU via the tanh approximation (`gelu_pytorch_tanh`) — what Gemma and GPT-2 actually use, vs
    /// the exact erf `gelu()`. Matters for matching those models' reference numerics.
    pub fn gelu_tanh(&self) -> Tensor { self.unary(12) }
    /// `tanh` (clamped to ±15 for f32 stability). Building block for Gemma-2 logit softcapping.
    pub fn tanh(&self) -> Tensor { self.unary(13) }
    /// Gemma-2 logit softcap: `cap · tanh(x / cap)` — squashes logits into (−cap, cap).
    pub fn softcap(&self, cap: f32) -> Tensor { self.mul(&self.scalar(1.0 / cap)).tanh().mul(&self.scalar(cap)) }
    pub fn log(&self) -> Tensor { self.unary(9) }
    pub fn sin(&self) -> Tensor { self.unary(14) }
    pub fn cos(&self) -> Tensor { self.unary(15) }
    pub fn relu2(&self) -> Tensor { self.unary(10) } // ReLU² (BitNet FFN)
    pub fn softplus(&self) -> Tensor { self.unary(11) } // log(1+eˣ) — Qwen3.5 gate
    pub fn scalar(&self, s: f32) -> Tensor { Tensor::from_vec(&self.ctx, &[s], &[1]) }

    // ---- fused transformer fast-paths (same result as composing primitives, fewer dispatches) ----
    /// Softmax over `axis` (fused: per-row max/exp/sum/div in one kernel).
    pub fn softmax(&self, axis: usize) -> Tensor {
        let r = self.rank();
        let mut perm: Vec<usize> = (0..r).collect();
        perm.remove(axis);
        perm.push(axis);
        let p = self.permute(&perm).contiguous();
        let d = p.shape[r - 1];
        let rows = p.numel() / d;
        let out = empty(&self.ctx, p.numel());
        run(&self.ctx, SOFTMAX_WGSL, "softmax", &[p.buf.as_ref(), &out, &u32buf(&self.ctx, &[rows as u32, d as u32])],
            { let gx = (rows as u32).min(32768).max(1); (gx, (rows as u32).div_ceil(gx), 1) });
        let sm = Tensor::from_parts(&self.ctx, out, p.shape.clone());
        let mut inv = vec![0usize; r];
        for (i, &pp) in perm.iter().enumerate() { inv[pp] = i; }
        sm.permute(&inv).contiguous()
    }
    /// RMSNorm over the last dim: x/sqrt(mean(x²)+eps)·weight (fused).
    /// RMS norm with **no learned weight** — `x / sqrt(mean(x²) + eps)`, nothing else.
    ///
    /// Distinct from `rmsnorm` with a ones-vector only in that the caller does not have to invent the
    /// ones. Muse Glimmer applies exactly this to the embedding rows before layer 0 (llama.cpp:
    /// `build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1)`), and on the multimodal path it lands on
    /// image rows as well as text ones.
    pub fn rmsnorm_weightless(&self, eps: f32) -> Tensor {
        let d = *self.shape.last().expect("rmsnorm_weightless needs a last dim");
        let ones = Tensor::from_vec(&self.ctx, &vec![1f32; d], &[d]);
        self.rmsnorm(&ones, eps)
    }

    pub fn rmsnorm(&self, weight: &Tensor, eps: f32) -> Tensor {
        let c = self.contiguous();
        let d = *c.shape.last().unwrap();
        let rows = c.numel() / d;
        if let Some(y) = lanes::rmsnorm(&c, weight, eps) { return y; }
        let out = empty(&self.ctx, c.numel());
                // One workgroup per ROW now (see RMSNORM_WGSL), 2D because a 1D grid caps at 65535.
        let gx = (rows as u32).min(32768);
        let grid = (gx.max(1), (rows as u32).div_ceil(gx.max(1)), 1);
        run(&self.ctx, RMSNORM_WGSL, "rmsnorm", &[c.buf.as_ref(), weight.contiguous().buf.as_ref(), &out, &u32buf(&self.ctx, &[rows as u32, d as u32, eps.to_bits()])], grid);
        Tensor::from_parts(&self.ctx, out, c.shape.clone())
    }

    /// LayerNorm over the last dim: `(x−mean)/sqrt(var+eps)·weight + bias` (SigLIP/ViT-style, with bias).
    pub fn layernorm(&self, weight: &Tensor, bias: &Tensor, eps: f32) -> Tensor {
        let c = self.contiguous();
        let d = *c.shape.last().unwrap();
        let rows = c.numel() / d;
        let out = empty(&self.ctx, c.numel());
        run(&self.ctx, LAYERNORM_WGSL, "layernorm",
            &[c.buf.as_ref(), weight.contiguous().buf.as_ref(), bias.contiguous().buf.as_ref(), &out,
              &u32buf(&self.ctx, &[rows as u32, d as u32, eps.to_bits()])],
            { let gx = (rows as u32).min(32768).max(1); (gx, (rows as u32).div_ceil(gx), 1) });
        Tensor::from_parts(&self.ctx, out, c.shape.clone())
    }

    /// Fused residual-add + RMSNorm: returns `(sum, rmsnorm(sum)·weight)` where `sum = self + other`.
    /// Every transformer layer boundary does exactly `xy = x + y; xy.rmsnorm(w)` and needs *both* the
    /// sum (as the next residual) and its norm (as the next block's input) — so folding the add into
    /// the norm kernel removes one dispatch per layer from the latency-bound decode chain, with output
    /// **bit-identical** to `self.add(other).rmsnorm(w)` (same f32 ops, same order).
    pub fn add_rmsnorm(&self, other: &Tensor, weight: &Tensor, eps: f32) -> (Tensor, Tensor) {
        let a = self.contiguous();
        let b = other.contiguous();
        assert_eq!(a.shape, b.shape, "add_rmsnorm: shape mismatch {:?} vs {:?}", a.shape, b.shape);
        if let Some(y) = lanes::add_rmsnorm(&a, &b, weight, eps) { return y; }
        let d = *a.shape.last().unwrap();
        let rows = a.numel() / d;
        let sumo = empty(&self.ctx, a.numel());
        let normo = empty(&self.ctx, a.numel());
        run(&self.ctx, ADD_RMSNORM_WGSL, "add_rmsnorm",
            &[a.buf.as_ref(), b.buf.as_ref(), weight.contiguous().buf.as_ref(), &sumo, &normo,
              &u32buf(&self.ctx, &[rows as u32, d as u32, eps.to_bits()])], {
                let gx = (rows as u32).min(32768).max(1);
                (gx, (rows as u32).div_ceil(gx), 1)
              });
        (Tensor::from_parts(&self.ctx, sumo, a.shape.clone()), Tensor::from_parts(&self.ctx, normo, a.shape.clone()))
    }
    /// L2 normalize over the last dim: `x / max(√Σx², eps)`. Distinct from RMSNorm — no mean, no
    /// learned weight, and eps clamps the divisor rather than being added under the root. This is
    /// what Qwen3.5 / Bonsai applies to the gated-delta-net q and k.
    pub fn l2norm(&self, eps: f32) -> Tensor {
        let c = self.contiguous();
        let d = *c.shape.last().unwrap();
        let rows = c.numel() / d;
        let out = empty(&self.ctx, c.numel());
        run(&self.ctx, L2NORM_WGSL, "l2norm", &[c.buf.as_ref(), &out, &u32buf(&self.ctx, &[rows as u32, d as u32, eps.to_bits()])], groups(rows));
        Tensor::from_parts(&self.ctx, out, c.shape.clone())
    }

    /// The rope kernel with its pair layout substituted in. Both variants come from one source so the
    /// angle computation cannot drift between them.
    fn rope_src(interleaved: bool) -> String {
        if interleaved {
            ROPE_WGSL.replace("__PAIRLO__", "2u * c").replace("__PAIRHI__", "2u * c + 1u")
        } else {
            ROPE_WGSL.replace("__PAIRLO__", "c").replace("__PAIRHI__", "c + half")
        }
    }

    /// Rotary position embedding, **interleaved (ggml NORM)**: partners are `2c` and `2c+1`.
    ///
    /// llama.cpp resolves each architecture to NORM or NEOX; Muse Glimmer is NORM, and its GGUF
    /// converter permutes Q/K rows out of HF's rotate-half layout to match. Running NEOX on those rows
    /// rotates the wrong pairs — no error, finite logits, garbage text.
    pub fn rope_interleaved(&self, n_heads: usize, head_dim: usize, base: f32, offset: usize) -> Tensor {
        self.rope_impl(n_heads, head_dim, base, offset, true)
    }

    /// Rotary position embedding (NeoX rotate-half) on a [T, n_heads·head_dim] tensor.
    pub fn rope(&self, n_heads: usize, head_dim: usize, base: f32, offset: usize) -> Tensor {
        self.rope_impl(n_heads, head_dim, base, offset, false)
    }

    fn rope_impl(&self, n_heads: usize, head_dim: usize, base: f32, offset: usize, interleaved: bool) -> Tensor {
        self.rope_full(n_heads, head_dim, base, offset, interleaved, head_dim)
    }

    /// **Partial rope**: rotate only the first `n_rot` dims of each head; the rest pass through.
    /// Nemotron-H rotates 84 of 128 (`rope.dimension_count`). `n_rot == head_dim` is the ordinary
    /// full rotation every other architecture here uses.
    pub fn rope_partial(&self, n_heads: usize, head_dim: usize, base: f32, offset: usize, n_rot: usize) -> Tensor {
        self.rope_full(n_heads, head_dim, base, offset, false, n_rot)
    }

    #[allow(clippy::too_many_arguments)]
    fn rope_full(&self, n_heads: usize, head_dim: usize, base: f32, offset: usize, interleaved: bool, n_rot: usize) -> Tensor {
        assert!(n_rot <= head_dim && n_rot % 2 == 0, "n_rot must be even and <= head_dim");
        // A rank-2 row-major window is read in place; anything else is packed first. The kernel addresses
        // the input as (src_off + row * src_row_stride + col), which describes exactly that family of
        // views and nothing more — a permuted or higher-rank view must still be materialised, and saying
        // so here is far cheaper than a shader that quietly reads the wrong elements.
        let owned;
        let c = if self.rank() == 2 && self.strides[1] == 1 {
            self
        } else {
            owned = self.contiguous();
            &owned
        };
        let t = c.numel() / (n_heads * head_dim);
        let out = empty(&self.ctx, c.numel());
        // `src_row_stride` lets a strided window (e.g. `qkv.narrow(1, ..)`) be read in place rather than
        // packed first — one fewer `gather` dispatch per layer per token. A packed input gives
        // src_off = 0 and src_row_stride = h*dh, which reduces ib to exactly the old shared base.
        let srs = if t > 1 { c.strides[0] } else { n_heads * head_dim };
        let mut info = vec![t as u32, n_heads as u32, head_dim as u32, base.to_bits(), offset as u32,
                            c.offset as u32, srs as u32, n_rot as u32];
        info.extend((0..t).map(|i| (offset + i) as u32));
        run(&self.ctx, &Self::rope_src(interleaved), "rope", &[c.buf.as_ref(), &out, &u32buf(&self.ctx, &info)], groups(t * n_heads));
        Tensor::from_parts(&self.ctx, out, c.shape.clone())
    }

    /// **Multimodal RoPE**, the `qwen2vl` (MROPE) and `qwen3vl`/`qwen35` (IMROPE) rule.
    ///
    /// `pos` is **section-major**, `4 * t` entries: all `t` time positions, then height, then width,
    /// then the 4th component — the same layout `llama_batch.pos` uses, so a reference trace drops in
    /// without reshaping. For a pure-text token llama.cpp sets `t = h = w = position` and `e = 0`
    /// (`llm_graph_input_pos::set_input`), which is why text-only inference needs no vision tower.
    ///
    /// `sections` is `rope.dimension_sections` from the GGUF: `[24,20,20,0]` for Qwen3-VL,
    /// `[16,24,24,0]` for Qwen2-VL. `imrope` picks interleaved (`[ttyxttyx…]`) over chunked
    /// (`[tttt…yy…xx…]`).
    ///
    /// ⚠ **This deliberately reproduces llama.cpp, which differs from HuggingFace.** With
    /// `[24,20,20,0]` and `head_dim 128`, sectors 61 and 62 match neither arm and fall to the 4th
    /// component, which is always 0 here — so they do not rotate. HF assigns them the time position.
    /// The gap is ~4e-4 rad at position 1000. Ferric follows llama.cpp because every other port here
    /// is checked against llama.cpp; the choice is the point, not the default.
    pub fn rope_mrope(
        &self, n_heads: usize, head_dim: usize, base: f32, pos: &[u32], sections: [u32; 4], mode: MropeMode,
    ) -> Tensor {
        let owned;
        let c = if self.rank() == 2 && self.strides[1] == 1 { self } else { owned = self.contiguous(); &owned };
        let t = c.numel() / (n_heads * head_dim);
        assert_eq!(pos.len(), t * 4, "rope_mrope wants 4 positions per row (section-major): {} rows needs {}, got {}", t, t * 4, pos.len());
        assert!(sections.iter().sum::<u32>() > 0, "rope_mrope needs non-empty sections");
        let out = empty(&self.ctx, c.numel());
        let srs = if t > 1 { c.strides[0] } else { n_heads * head_dim };
        let mut info = vec![t as u32, n_heads as u32, head_dim as u32, base.to_bits(),
                            mode as u32, c.offset as u32, srs as u32, head_dim as u32];
        info.extend_from_slice(&sections);
        info.extend_from_slice(pos);
        run(&self.ctx, ROPE_MROPE_WGSL, "rope_mrope",
            &[c.buf.as_ref(), &out, &u32buf(&self.ctx, &info)], groups(t * n_heads));
        Tensor::from_parts(&self.ctx, out, c.shape.clone())
    }

    /// RoPE where every row carries its **own absolute position**.
    ///
    /// [`rope`](Self::rope) assumes rows are consecutive (`offset + i`), which holds for one sequence.
    /// Batched decode puts N *different* sequences in one call, each at whatever position its own history
    /// has reached, so the positions must be given explicitly. Same kernel, same math — only where the
    /// angle's position comes from differs.
    pub fn rope_at(&self, n_heads: usize, head_dim: usize, base: f32, positions: &[u32]) -> Tensor {
        let owned;
        let c = if self.rank() == 2 && self.strides[1] == 1 { self } else { owned = self.contiguous(); &owned };
        let t = c.numel() / (n_heads * head_dim);
        assert_eq!(positions.len(), t, "rope_at needs one position per row: {t} rows, {} given", positions.len());
        let out = empty(&self.ctx, c.numel());
        let srs = if t > 1 { c.strides[0] } else { n_heads * head_dim };
        let mut info = vec![t as u32, n_heads as u32, head_dim as u32, base.to_bits(), 0u32,
                            c.offset as u32, srs as u32, head_dim as u32];
        info.extend_from_slice(positions);
        run(&self.ctx, &Self::rope_src(false), "rope", &[c.buf.as_ref(), &out, &u32buf(&self.ctx, &info)], groups(t * n_heads));
        Tensor::from_parts(&self.ctx, out, c.shape.clone())
    }

    /// [`Tensor::rope_at`] with the pairing and per-dimension scale a model actually needs.
    ///
    /// `rope_at` was NEOX-only and unscaled, which made batched decode **silently diverge** from
    /// `forward_cached` on every model with `rope_freqs` or NORM pairing: the batched path dropped the
    /// frequency scaling and rotated the wrong partners, with no error and fluent output. Demonstrated
    /// on Llama-3.2-1B, where sequence 0 diverged at token 2.
    ///
    /// Both variants reuse existing kernels rather than adding one — `ROPE_SCALED_WGSL` already takes
    /// per-row positions at `info[8 + i]`, and both rope kernels take the same `__PAIRLO__`/`__PAIRHI__`
    /// pairing substitution. The capability was one parameter away the whole time.
    pub fn rope_at_ex(&self, n_heads: usize, head_dim: usize, base: f32, positions: &[u32],
                      freq_scale: Option<&Tensor>, interleaved: bool) -> Tensor {
        let owned;
        let c = if self.rank() == 2 && self.strides[1] == 1 { self } else { owned = self.contiguous(); &owned };
        let t = c.numel() / (n_heads * head_dim);
        assert_eq!(positions.len(), t, "rope_at_ex needs one position per row: {t} rows, {} given", positions.len());
        let out = empty(&self.ctx, c.numel());
        match freq_scale {
            None => {
                let srs = if t > 1 { c.strides[0] } else { n_heads * head_dim };
                let mut info = vec![t as u32, n_heads as u32, head_dim as u32, base.to_bits(), 0u32,
                                    c.offset as u32, srs as u32, head_dim as u32];
                info.extend_from_slice(positions);
                run(&self.ctx, &Self::rope_src(interleaved), "rope",
                    &[c.buf.as_ref(), &out, &u32buf(&self.ctx, &info)], groups(t * n_heads));
            }
            Some(fs) => {
                // ROPE_SCALED_WGSL reads its per-row position from info[8 + i], so arbitrary positions
                // drop straight in where the single-sequence path writes `offset + i`.
                let src = if interleaved {
                    ROPE_SCALED_WGSL.replace("__PAIRLO__", "2u * c").replace("__PAIRHI__", "2u * c + 1u")
                } else {
                    ROPE_SCALED_WGSL.replace("__PAIRLO__", "c").replace("__PAIRHI__", "c + half")
                };
                let mut info = vec![t as u32, n_heads as u32, head_dim as u32, base.to_bits(), 0, 0, 0, 0];
                info.extend_from_slice(positions);
                let cc = c.contiguous();
                run(&self.ctx, &src, "rope_scaled",
                    &[cc.buf.as_ref(), &out, fs.contiguous().buf.as_ref(), &u32buf(&self.ctx, &info)],
                    groups(t * n_heads));
            }
        }
        Tensor::from_parts(&self.ctx, out, c.shape.clone())
    }

    /// Apply RoPE from a precomputed per-token cos/sin table with the **interleaved-pair** convention
    /// (`rotate((x0,x1)) = (x0·c0 − x1·s0, x1·c1 + x0·s1)` on adjacent pairs) — used by V-JEPA 2's 3-axis
    /// RoPE. cos/sin are each `[n_tokens, head_dim]` (per-index, already encoding the axis slices);
    /// `self` is `[n_tokens, n_heads*head_dim]`, cos/sin broadcast across heads.
    pub fn apply_rope_interleaved(&self, cos: &Tensor, sin: &Tensor, n_heads: usize, head_dim: usize) -> Tensor {
        let c = self.contiguous();
        let t = c.numel() / (n_heads * head_dim);
        let out = empty(&self.ctx, c.numel());
        run(&self.ctx, ROPE_INTERLEAVED_WGSL, "rope_il",
            &[c.buf.as_ref(), cos.contiguous().buf.as_ref(), sin.contiguous().buf.as_ref(), &out,
              &u32buf(&self.ctx, &[t as u32, n_heads as u32, head_dim as u32])], groups(t * n_heads));
        Tensor::from_parts(&self.ctx, out, c.shape.clone())
    }

    /// Apply RoPE from a PRECOMPUTED per-token cos/sin table (each `[n_tokens, head_dim]`, the
    /// `[freqs, freqs]`-doubled layout) with the split-half `rotate_half` convention — used for
    /// Cosmos 3 Edge's interleaved 3-axis mRoPE, whose table `cosmos::interleaved_mrope` builds.
    /// `self` is `[n_tokens, n_heads*head_dim]`; cos/sin broadcast across heads.
    /// Fused per-head QK RMSNorm + RoPE for `q` `[t, nh*dh]` and `k` `[t, nkv*dh]`, one dispatch
    /// instead of four. NEOX pairing, full rotation, single sequence at absolute position `pos`.
    /// Equivalent to `q.reshape([t,nh,dh]).rmsnorm(qw,eps).reshape(..).rope(nh,dh,base,pos)` and the
    /// same for k — pinned to exactly that by `qk_norm_rope_eq_composed`.
    /// Fused per-head QK RMSNorm + RoPE, one dispatch instead of four (rmsnorm q, rmsnorm k, rope q,
    /// rope k) — plus the `gather` that materialising `k`'s offset view would have cost.
    ///
    /// `src` is the fused QKV output; q and k are read IN PLACE at `q_off`/`k_off` with row stride
    /// `rs`. NEOX pairing, full rotation, one sequence at absolute position `pos`. Equivalent to
    /// `narrow.reshape([t,h,dh]).rmsnorm(w,eps).reshape(..).rope(h,dh,base,pos)` for each of q and k,
    /// and pinned to exactly that by `qk_norm_rope_eq_composed`.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope(src: &Tensor, q_col: usize, k_col: usize,
                        qw: &Tensor, kw: &Tensor, t: usize,
                        nh: usize, nkv: usize, dh: usize, base: f32, pos: usize, eps: f32)
                        -> (Tensor, Tensor) {
        // `q_col`/`k_col` are COLUMN offsets within a row of `src`; the buffer offset and row stride
        // are the tensor's own business, not the caller's.
        assert_eq!(src.rank(), 2, "qk_norm_rope: src is the 2D [t, qkv_width] projection output");
        let rs = src.strides[0];
        let (q_off, k_off) = (src.offset + q_col, src.offset + k_col);
        let (qo, ko) = (empty(&src.ctx, t * nh * dh), empty(&src.ctx, t * nkv * dh));
        run(&src.ctx, QK_NORM_ROPE_WGSL, "qk_norm_rope",
            &[src.buf.as_ref(), qw.contiguous().buf.as_ref(), kw.contiguous().buf.as_ref(), &qo, &ko,
              &u32buf(&src.ctx, &[t as u32, nh as u32, nkv as u32, dh as u32,
                                  base.to_bits(), pos as u32, eps.to_bits(),
                                  q_off as u32, k_off as u32, rs as u32])],
            groups(t * (nh + nkv)));
        (Tensor::from_parts(&src.ctx, qo, vec![t, nh * dh]),
         Tensor::from_parts(&src.ctx, ko, vec![t, nkv * dh]))
    }

    /// [`Tensor::qk_norm_rope`] with the angles read from HOST-BUILT tables instead of derived on the
    /// device — see [`Tensor::rope_with_table`] for why. `cos`/`sin` are `[t, dh/2]`, row `i` for q's and
    /// k's row `i`. Pinned to the composed rmsnorm + `rope_with_table` by `qk_norm_rope_table_eq_composed`.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_table(src: &Tensor, q_col: usize, k_col: usize,
                              qw: &Tensor, kw: &Tensor, t: usize,
                              nh: usize, nkv: usize, dh: usize, cos: &Tensor, sin: &Tensor, eps: f32)
                              -> (Tensor, Tensor) {
        assert_eq!(src.rank(), 2, "qk_norm_rope_table: src is the 2D [t, qkv_width] projection output");
        assert!(cos.numel() == t * dh / 2 && sin.numel() == t * dh / 2,
                "qk_norm_rope_table: cos/sin must be [t, dh/2] = [{t}, {}], got {} and {}", dh / 2, cos.numel(), sin.numel());
        let rs = src.strides[0];
        let (q_off, k_off) = (src.offset + q_col, src.offset + k_col);
        let (qo, ko) = (empty(&src.ctx, t * nh * dh), empty(&src.ctx, t * nkv * dh));
        run(&src.ctx, &qk_norm_rope_table_src(), "qk_norm_rope",
            &[src.buf.as_ref(), qw.contiguous().buf.as_ref(), kw.contiguous().buf.as_ref(), &qo, &ko,
              &u32buf(&src.ctx, &[t as u32, nh as u32, nkv as u32, dh as u32,
                                  0, 0, eps.to_bits(), q_off as u32, k_off as u32, rs as u32]),
              cos.contiguous().buf.as_ref(), sin.contiguous().buf.as_ref()],
            groups(t * (nh + nkv)));
        (Tensor::from_parts(&src.ctx, qo, vec![t, nh * dh]),
         Tensor::from_parts(&src.ctx, ko, vec![t, nkv * dh]))
    }

    /// **RoPE with the angles built on the HOST** — the rotation of [`Tensor::rope`] /
    /// [`Tensor::rope_interleaved`] (same kernel source, same pairing substitution, same in-place read
    /// of a row-major strided window), with `cos`/`sin` read from `[t, head_dim/2]` tables instead of
    /// computed on the device.
    ///
    /// ⛔ WHY. The device derives the inverse frequency as `exp(-2c/d * ln base)`; the authors'
    /// `1 / base^(2c/d)` in float32 lands an ulp away in some dimensions, and the position multiplies
    /// that. At position 30,000 Qwen2.5-0.5B sat 18x and Llama-3.2-1B 46x the authors' own
    /// float32-vs-float64 distance (their float64 run SHARES their float32 angles, so its floor cannot
    /// absorb a different angle formula); at position 0, 1.3x and 3.6x. Even the system `powf` is not
    /// the authors' value (base 500000: dims 3 and 16 differ by an ulp — dim 3 alone is 9e-4 rad at
    /// 30k). The caller builds the table the authors' way; see `qwen3::rope_inv_freq`.
    ///
    /// A table also takes the device's transcendental accuracy out of the answer: WGSL bounds `cos`
    /// only on [-pi, pi], and a rope angle at position 30,000 is ~3e4 rad.
    pub fn rope_with_table(&self, cos: &Tensor, sin: &Tensor, n_heads: usize, head_dim: usize, interleaved: bool) -> Tensor {
        let owned;
        let c = if self.rank() == 2 && self.strides[1] == 1 { self } else { owned = self.contiguous(); &owned };
        let t = c.numel() / (n_heads * head_dim);
        assert!(cos.numel() == t * head_dim / 2 && sin.numel() == t * head_dim / 2,
                "rope_with_table: cos/sin must be [t, head_dim/2] = [{t}, {}], got {} and {}",
                head_dim / 2, cos.numel(), sin.numel());
        let out = empty(&self.ctx, c.numel());
        let srs = if t > 1 { c.strides[0] } else { n_heads * head_dim };
        let info = [t as u32, n_heads as u32, head_dim as u32, 0, 0, c.offset as u32, srs as u32, head_dim as u32];
        run(&self.ctx, &rope_table_src(interleaved), "rope",
            &[c.buf.as_ref(), &out, &u32buf(&self.ctx, &info), cos.contiguous().buf.as_ref(), sin.contiguous().buf.as_ref()],
            groups(t * n_heads));
        Tensor::from_parts(&self.ctx, out, c.shape.clone())
    }

    pub fn apply_rope_costable(&self, cos: &Tensor, sin: &Tensor, n_heads: usize, head_dim: usize) -> Tensor {
        let c = self.contiguous();
        let t = c.numel() / (n_heads * head_dim);
        let out = empty(&self.ctx, c.numel());
        run(&self.ctx, ROPE_COSTABLE_WGSL, "rope_ct",
            &[c.buf.as_ref(), cos.contiguous().buf.as_ref(), sin.contiguous().buf.as_ref(), &out,
              &u32buf(&self.ctx, &[t as u32, n_heads as u32, head_dim as u32])], groups(t * n_heads));
        Tensor::from_parts(&self.ctx, out, c.shape.clone())
    }

    /// RoPE with a per-frequency scale (`freq_scale` is `[head_dim/2]`) — Llama-3's rope-scaling, where
    /// `rope_freqs.weight` multiplies each inverse frequency to stretch the effective context window.
    pub fn rope_scaled(&self, freq_scale: &Tensor, n_heads: usize, head_dim: usize, base: f32, offset: usize) -> Tensor {
        self.rope_scaled_impl(freq_scale, n_heads, head_dim, base, offset, false)
    }

    /// [`Tensor::rope_scaled`] with **interleaved (ggml NORM)** pairing: partners are `2c` and `2c+1`.
    ///
    /// llama.cpp resolves each architecture to NORM or NEOX, and `deepseek2` is NORM — listed under
    /// "normal RoPE, operating on pairs of consecutive head values". Running the split-half pairing on
    /// those rows rotates the wrong partners: finite logits, no error, wrong text. A YaRN model needs
    /// both the per-dim scale AND the right pairing, and having only the split-half scaled kernel is
    /// how you silently get one of the two.
    pub fn rope_scaled_interleaved(&self, freq_scale: &Tensor, n_heads: usize, head_dim: usize, base: f32, offset: usize) -> Tensor {
        self.rope_scaled_impl(freq_scale, n_heads, head_dim, base, offset, true)
    }

    fn rope_scaled_impl(&self, freq_scale: &Tensor, n_heads: usize, head_dim: usize, base: f32, offset: usize, interleaved: bool) -> Tensor {
        let c = self.contiguous();
        let t = c.numel() / (n_heads * head_dim);
        let out = empty(&self.ctx, c.numel());
        let src = if interleaved {
            ROPE_SCALED_WGSL.replace("__PAIRLO__", "2u * c").replace("__PAIRHI__", "2u * c + 1u")
        } else {
            ROPE_SCALED_WGSL.replace("__PAIRLO__", "c").replace("__PAIRHI__", "c + half")
        };
        // ⚠ The kernel reads each row's position from info[8 + i]. This buffer used to hold FIVE
        // u32s, so every one of those reads was out of bounds — and WGSL robust access returns 0, so
        // the angle was always 0, cos = 1, sin = 0. `rope_scaled` applied NO ROTATION AT ALL.
        //
        // It is the silent-failure archetype: a rope that returns its input is a plain no-rope model,
        // which still generates fluent text, still passes every shape and finiteness check, and only
        // shows up as degraded quality. Found by diffing k_pe against llama-eval-callback and noticing
        // the sum was unchanged by the rotation to within 0.04%.
        let mut info = vec![t as u32, n_heads as u32, head_dim as u32, base.to_bits(), offset as u32, 0, 0, 0];
        info.extend((0..t).map(|i| (offset + i) as u32));
        run(&self.ctx, &src, "rope_scaled",
            &[c.buf.as_ref(), &out, freq_scale.contiguous().buf.as_ref(),
              &u32buf(&self.ctx, &info)],
            groups(t * n_heads));
        Tensor::from_parts(&self.ctx, out, c.shape.clone())
    }
    /// **Gated delta rule** — the linear-attention recurrence behind Qwen3-Next / Qwen3.5 (and so
    /// PrismML Bonsai-27B, whose 64 layers are 75% linear attention). Per head, a recurrent state
    /// `S [dk, dv]` evolves over the sequence:
    ///   `S = S·gₜ` ; `Δ = (vₜ − kₜᵀS)·βₜ` ; `S += kₜ ⊗ Δ` ; `outₜ = qₜᵀS`
    /// self = q [T,H,dk] (expected L2-normed and scaled), k [T,H,dk], v [T,H,dv], gb [T,H,2] = (g, β)
    /// where the decay is `exp(g)`. Returns [T,H,dv]. One thread owns a column S[:,j] and walks T.
    pub fn gated_delta_rule(&self, k: &Tensor, v: &Tensor, gb: &Tensor, h: usize, dk: usize, dv: usize) -> Tensor {
        self.gated_delta_rule_stateful(k, v, gb, h, dk, dv, None).0
    }

    /// Gated delta rule that can **resume from a carried state** and returns the evolved one —
    /// what turns generation from re-running the whole prefix per token into a single step.
    /// `state` is `[H, dv, dk]`; `None` starts from zero. Returns `(out [T,H,dv], state)`.
    pub fn gated_delta_rule_stateful(&self, k: &Tensor, v: &Tensor, gb: &Tensor, h: usize, dk: usize, dv: usize, state: Option<&Tensor>) -> (Tensor, Tensor) {
        assert!(dk <= 128, "gated_delta_rule: head_k_dim ≤ 128");
        let (q, k, v, gb) = (self.contiguous(), k.contiguous(), v.contiguous(), gb.contiguous());
        let t = q.numel() / (h * dk);
        let out = empty(&self.ctx, t * h * dv);
        // The kernel reads and writes state IN PLACE, so it must be handed a buffer no one else holds.
        // `contiguous()` does NOT provide that — for an already-contiguous input (which a carried
        // state always is) it returns `self.clone()`, the same `Arc<wgpu::Buffer>`. This read as
        // correct for a long time because the ordinary decode loop reassigns `st = new_st` every step,
        // so aliasing and copying are indistinguishable there. They are not indistinguishable to
        // anyone holding a second handle: `qwen35::Cache::snapshot()` takes one for speculative-decode
        // rollback, and the draft steps were advancing the very state the rollback restores.
        //
        // Copy-on-write, so the common path keeps costing nothing: copy only when another handle
        // exists. `strong_count == 1` means the caller's is the only one, since every handle is a
        // separate Arc clone.
        let st = match state {
            Some(s) if Arc::strong_count(&s.buf) > 1 => s.deep_copy(),
            Some(s) => s.contiguous(),
            None => Tensor::zeros(&self.ctx, &[h, dv, dk]),
        };
        // each step reads the state twice and writes it once
        work(3 * t * h * dv * dk);
        if lanes::delta(&self.ctx, [&q, &k, &v, &gb], &out, &st.buf, t, h, dk, dv, state.is_some()) { return (Tensor::from_parts(&self.ctx, out, vec![t, h, dv]), st); }
        run(&self.ctx, GATED_DELTA_WGSL, "gdn",
            &[q.buf.as_ref(), k.buf.as_ref(), v.buf.as_ref(), gb.buf.as_ref(), &out, st.buf.as_ref(),
              &u32buf(&self.ctx, &[t as u32, h as u32, dk as u32, dv as u32, state.is_some() as u32])],
            groups(h * dv));
        (Tensor::from_parts(&self.ctx, out, vec![t, h, dv]), st)
    }

    /// 3D rotary position embedding (V-JEPA 2): head_dim split into 3 groups (temporal/height/width),
    /// each rotated by the token's coordinate along that axis. self is [T, n_heads·head_dim], T=gt·gh·gw.
    pub fn rope_3d(&self, n_heads: usize, head_dim: usize, base: f32, gt: usize, gh: usize, gw: usize) -> Tensor {
        let c = self.contiguous();
        let t = c.numel() / (n_heads * head_dim);
        assert_eq!(t, gt * gh * gw, "T must equal gt·gh·gw");
        assert_eq!(head_dim % 6, 0, "head_dim must be divisible by 6 for 3D RoPE");
        let out = empty(&self.ctx, c.numel());
        run(&self.ctx, ROPE_3D_WGSL, "rope3d", &[c.buf.as_ref(), &out, &u32buf(&self.ctx, &[t as u32, n_heads as u32, head_dim as u32, gt as u32, gh as u32, gw as u32, base.to_bits()])], groups(t * n_heads));
        Tensor::from_parts(&self.ctx, out, c.shape.clone())
    }


    /// **Mamba-2 selective scan** — the sequential state-space recurrence, per (head, head_dim) lane.
    ///
    /// ```text
    /// h[t][p][n] = h[t-1][p][n] · dA[t][hd] + dtx[t][hd][p] · B[t][g][n]
    /// y[t][hd][p] = Σ_n C[t][g][n] · h[t][p][n] + D[hd] · x[t][hd][p]
    /// ```
    /// where `hd` indexes heads, `p` head_dim, `n` state, and `g = hd / (n_head/n_group)` is the
    /// B/C group this head reads (Mamba-2 shares B and C across a group of heads, which is what makes
    /// it cheaper than Mamba-1's per-channel B/C).
    ///
    /// Deliberately takes **dA and dt·x already formed**. Whether `A` is stored as `A_log` needing
    /// `-exp()` or already negated, and which slice of the input projection is which, are properties of
    /// a *checkpoint convention* — getting them wrong yields finite, fluent, wrong output, so they are
    /// resolved at the call site against the reference rather than baked into a kernel that cannot be
    /// A/B'd. The recurrence itself is not in dispute.
    ///
    /// Shapes: `self` = x [T, n_head·head_dim]; `da` [T, n_head]; `b`/`c` [T, n_group·state];
    /// `d_skip` [n_head]. Returns y [T, n_head·head_dim]. `h0` is the incoming state
    /// [n_head·head_dim·state] (zeros at sequence start); the final state is written back into it.
    #[allow(clippy::too_many_arguments)]
    pub fn ssm_scan(&self, da: &Tensor, dt: &Tensor, b: &Tensor, c: &Tensor, d_skip: &Tensor,
                    h0: &Tensor, n_head: usize, head_dim: usize, state: usize, n_group: usize) -> Tensor {
        let x = self.contiguous();
        let t = x.numel() / (n_head * head_dim);
        assert_eq!(da.numel(), t * n_head, "da is [T, n_head]");
        assert_eq!(dt.numel(), t * n_head, "dt is [T, n_head]");
        assert_eq!(b.numel(), t * n_group * state, "b is [T, n_group*state]");
        assert_eq!(c.numel(), t * n_group * state, "c is [T, n_group*state]");
        assert_eq!(h0.numel(), n_head * head_dim * state, "h0 is [n_head*head_dim*state]");
        let out = empty(&self.ctx, t * n_head * head_dim);
        // One lane per (head, head_dim); each walks the whole sequence and owns `state` accumulators.
        let lanes = n_head * head_dim;
        let (grid, rs) = groups2d(lanes);
        run(&self.ctx, SSM_SCAN_WGSL, "ssm_scan",
            &[x.buf.as_ref(), da.contiguous().buf.as_ref(), dt.contiguous().buf.as_ref(),
              b.contiguous().buf.as_ref(), c.contiguous().buf.as_ref(), d_skip.contiguous().buf.as_ref(),
              h0.buf.as_ref(), &out,
              &u32buf(&self.ctx, &[t as u32, n_head as u32, head_dim as u32, state as u32, n_group as u32, rs])],
            grid);
        Tensor::from_parts(&self.ctx, out, vec![t, n_head * head_dim])
    }


    /// **Bilinear resize** of a `[H, W, C]` tensor to `[out_h, out_w, C]`, half-pixel centres.
    ///
    /// Two callers need exactly this and neither can use nearest-neighbour: preprocessing an image to
    /// the encoder's fixed input size, and resizing a learned position-embedding grid to the patch
    /// grid — which is what `resize_position_embeddings(GGML_SCALE_MODE_BILINEAR)` does in llama.cpp's
    /// vision graphs.
    ///
    /// Matches ggml's `GGML_SCALE_MODE_BILINEAR`: `src = (dst + 0.5)/scale - 0.5`, clamped at the
    /// edges. The half-pixel offset is not cosmetic — dropping it (`src = dst/scale`, "align corners")
    /// shifts every sample by half a pixel, which survives as a plausible-looking image and a wrong
    /// embedding.
    pub fn resize_bilinear(&self, out_h: usize, out_w: usize) -> Tensor {
        self.resize_bilinear_impl(out_h, out_w, false)
    }

    /// The **align-corners** sibling: `src = dst * (in-1)/(out-1)`, endpoints preserved exactly.
    ///
    /// ⛔ Not a variant spelling of the above — the two differ by half a pixel everywhere, and the
    /// doc on `resize_bilinear` exists because that difference is invisible downstream. Qwen3-VL's
    /// learned position grid needs THIS one: llama.cpp passes `GGML_SCALE_FLAG_ALIGN_CORNERS` and
    /// HF's hand-rolled `fast_pos_embed_interpolate` uses `linspace(0, side-1, n)`, which is the
    /// same rule. Image preprocessing still needs the half-pixel form, so both ship.
    pub fn resize_bilinear_align_corners(&self, out_h: usize, out_w: usize) -> Tensor {
        self.resize_bilinear_impl(out_h, out_w, true)
    }

    fn resize_bilinear_impl(&self, out_h: usize, out_w: usize, align: bool) -> Tensor {
        let c = self.contiguous();
        assert_eq!(c.rank(), 3, "resize_bilinear expects [H, W, C]");
        let (h, w, ch) = (c.shape[0], c.shape[1], c.shape[2]);
        let out = empty(&self.ctx, out_h * out_w * ch);
        let n = out_h * out_w * ch;
        let (grid, rs) = groups2d(n);
        run(&self.ctx, RESIZE_BILINEAR_WGSL, "resize_bilinear",
            &[c.buf.as_ref(), &out,
              &u32buf(&self.ctx, &[h as u32, w as u32, ch as u32, out_h as u32, out_w as u32, rs,
                                   n as u32, u32::from(align)])],
            grid);
        Tensor::from_parts(&self.ctx, out, vec![out_h, out_w, ch])
    }

    /// Causal depthwise conv1d — the LFM2 / Liquid AI short-conv mixer. self is [T, C] (sequence ×
    /// channels), weight is [C, L] (per-channel kernel of length L). Causal: out[t] sees only t-L+1..t.
    pub fn depthwise_conv1d_causal(&self, weight: &Tensor, l: usize) -> Tensor {
        let c = self.contiguous();
        let (t, ch) = (c.shape[0], c.shape[1]);
        let out = empty(&self.ctx, t * ch);
        run(&self.ctx, CONV1D_WGSL, "conv1d", &[c.buf.as_ref(), weight.contiguous().buf.as_ref(), &out, &u32buf(&self.ctx, &[t as u32, ch as u32, l as u32, 0])], groups(t * ch));
        Tensor::from_parts(&self.ctx, out, vec![t, ch])
    }

    /// Fused **SwiGLU**: `self` is a [t, 2d] tensor holding [gate | up] side by side; returns
    /// `silu(gate) ⊙ up` as [t, d] in one kernel. Replaces the silu + mul pair in every FFN.
    pub fn swiglu(&self, d: usize) -> Tensor {
        let c = self.contiguous();
        let t = c.numel() / (2 * d);
        let out = empty(&self.ctx, t * d);
        let (grid, rs) = groups2d(t * d);
        run(&self.ctx, SWIGLU_WGSL, "swiglu",
            &[c.buf.as_ref(), &out, &u32buf(&self.ctx, &[(t * d) as u32, d as u32, rs])], grid);
        Tensor::from_parts(&self.ctx, out, vec![t, d])
    }

    /// **Flash-attention prefill** (causal, GQA) — one workgroup per (query, head) runs three shared-
    /// memory phases (scores over keys ≤ query → softmax → weighted-V), so it **never materializes the
    /// [nh, T, T] scores matrix** the composed `causal_attention` does (268 MB at T=2048). O(T) memory
    /// instead of O(T²). `self`=q [T, nh·dh], k/v [T, nkv·dh]. Any T (keys are streamed in 2048-key
    /// chunks with online softmax); T ≤ 65535 for the dispatch grid. Same math as `causal_attention`.
    pub fn flash_attention_prefill(&self, k: &Tensor, v: &Tensor, nh: usize, nkv: usize, dh: usize) -> Tensor {
        self.flash_attention_prefill_at(k, v, nh, nkv, dh, 0)
    }

    /// [`Self::flash_attention_prefill`] for a query block that CONTINUES a cache: `self` holds the
    /// queries at positions `off..off+T`, `k`/`v` all `off + T` keys, and query `i` attends keys
    /// `0..=off+i`. That is a prefix-cache hit's suffix and each chunk of a chunked prefill; before it they
    /// fell to the composed `chunked_attention`, and a 6,587-token prompt fed in 512-token chunks took 2.4x
    /// as long as the same prompt prefilled whole. `off = 0` is the full-prefill kernel instruction for
    /// instruction (plus one add), so full prefill is unchanged bit for bit.
    pub fn flash_attention_prefill_at(&self, k: &Tensor, v: &Tensor, nh: usize, nkv: usize, dh: usize, off: usize) -> Tensor {
        if let Some(y) = self.attention(k, v, nh, nkv, 0, 0.0) { return y; }
        let (q, k, v) = (self.contiguous(), k.contiguous(), v.contiguous());
        let t = q.shape[0];
        assert!(dh <= 128 && t <= 65535, "flash prefill: head_dim ≤ 128, T ≤ 65535");
        assert_eq!(k.numel(), (off + t) * nkv * dh, "flash prefill: keys must be the {off} cached + {t} new rows");
        let out = empty(&self.ctx, t * nh * dh);
        let scale = 1.0 / (dh as f32).sqrt();
        // every query against the keys up to its own, then as many values
        work(2 * nh * dh * t * (off + t / 2 + 1));
        run(&self.ctx, FLASH_ATTN_PREFILL_WGSL, "flash_prefill",
            &[q.buf.as_ref(), k.buf.as_ref(), v.buf.as_ref(), &out,
              &unibuf(&self.ctx, &[nh as u32, nkv as u32, dh as u32, t as u32, scale.to_bits(), off as u32, 0, 0])],
            (nh as u32, t as u32, 1));
        Tensor::from_parts(&self.ctx, out, vec![t, nh * dh])
    }

    /// **Fused single-query attention** (the decode step). `self`=q [1, nh·dh], k/v [S, nkv·dh].
    /// One workgroup per query head runs the whole head in one pass — scores, softmax, and the
    /// weighted V-sum — with no intermediate tensors. Replaces the ~12-dispatch composed path
    /// (reshape/permute/contiguous/broadcast/matmul/softmax/matmul), which dominates decode when a
    /// model has attention in every layer. Any cache length S (keys stream in 2048-key chunks with
    /// online softmax — O(dh) state, no S cap). Returns [1, nh·dh].
    pub fn fused_decode_attention(&self, k: &Tensor, v: &Tensor, nh: usize, nkv: usize, dh: usize) -> Tensor {
        if let Some(y) = self.attention(k, v, nh, nkv, 0, 0.0) { return y; }
        let (q, k, v) = (self.contiguous(), k.contiguous(), v.contiguous());
        let s = k.numel() / (nkv * dh);
        assert!(dh <= 128, "fused_decode_attention: head_dim ≤ 128");
        let out = empty(&self.ctx, nh * dh);
        let scale = 1.0 / (dh as f32).sqrt();
        let splits = decode_splits(s, nh);
        if splits > 1 {
            // Split-KV: partition the cache across workgroups, then merge. Two dispatches instead of
            // one, which is why it is gated on there being enough keys for the extra launch to pay.
            let part = empty(&self.ctx, nh * splits * (dh + 2));
            work(2 * nh * dh * s);
            run(&self.ctx, FUSED_ATTN_SPLIT_WGSL, "fattn_split",
                &[q.buf.as_ref(), k.buf.as_ref(), v.buf.as_ref(), &part,
                  &unibuf(&self.ctx, &[nh as u32, nkv as u32, dh as u32, s as u32,
                                       scale.to_bits(), splits as u32, 0, 0])],
                (nh as u32, splits as u32, 1));
            run(&self.ctx, FUSED_ATTN_COMBINE_WGSL, "fattn_combine",
                &[&part, &out, &unibuf(&self.ctx, &[nh as u32, dh as u32, splits as u32, 0])],
                (nh as u32, 1, 1));
        } else {
            work(2 * nh * dh * s);
            run(&self.ctx, FUSED_ATTN_WGSL, "fattn",
                &[q.buf.as_ref(), k.buf.as_ref(), v.buf.as_ref(), &out,
                  &unibuf(&self.ctx, &[nh as u32, nkv as u32, dh as u32, s as u32, scale.to_bits(), 0, 0, 0])],
                (nh as u32, 1, 1));
        }
        Tensor::from_parts(&self.ctx, out, vec![1, nh * dh])
    }

    /// y = x·Wᵀ where x is [rows,in] and W is stored [out,in] (HF linear convention) — computed
    /// directly, without materializing Wᵀ. Essential for big tied LM heads (avoids a huge transpose).
    pub fn matmul_bt(&self, w: &Tensor) -> Tensor {
        let x = self.contiguous();
        assert_eq!(x.rank(), 2, "matmul_bt is 2D");
        let (rows, inn) = (x.shape[0], x.shape[1]);
        let wc = w.contiguous();
        let out_f = wc.shape[0];
        assert_eq!(inn, wc.shape[1], "inner dims mismatch");
        #[cfg(all(target_os = "macos", not(target_arch = "wasm32")))]
        if let Some(t) = metal4_linear(&self.ctx, &x, &wc, rows, inn, out_f, 0) {
            return t;
        }
        let out = empty(&self.ctx, rows * out_f);
        let (grid, rs) = groups2d(rows * out_f);
        work(rows * out_f * inn);
        run(&self.ctx, MATMUL_BT_WGSL, "matmul_bt", &[x.buf.as_ref(), wc.buf.as_ref(), &out, &u32buf(&self.ctx, &[rows as u32, out_f as u32, inn as u32, rs])], grid);
        Tensor::from_parts(&self.ctx, out, vec![rows, out_f])
    }

    /// y = act(x·Wᵀ) — a linear projection with the activation fused into the matmul epilogue (one
    /// kernel, no intermediate). act: 0 identity, 1 relu, 2 silu, 3 gelu, 4 sigmoid. Every gated FFN
    /// (silu(x·Wgateᵀ)) and every relu/gelu MLP hidden layer collapses to a single dispatch.
    pub fn matmul_bt_act(&self, w: &Tensor, act: u32) -> Tensor {
        let x = self.contiguous();
        assert_eq!(x.rank(), 2, "matmul_bt_act is 2D");
        let (rows, inn) = (x.shape[0], x.shape[1]);
        let wc = w.contiguous();
        let out_f = wc.shape[0];
        #[cfg(all(target_os = "macos", not(target_arch = "wasm32")))]
        if let Some(t) = metal4_linear(&self.ctx, &x, &wc, rows, inn, out_f, act) {
            return t;
        }
        let out = empty(&self.ctx, rows * out_f);
        let (grid, rs) = groups2d(rows * out_f);
        work(rows * out_f * inn);
        run(&self.ctx, MATMUL_BT_ACT_WGSL, "matmul_bt_act", &[x.buf.as_ref(), wc.buf.as_ref(), &out, &u32buf(&self.ctx, &[rows as u32, out_f as u32, inn as u32, act, rs])], grid);
        Tensor::from_parts(&self.ctx, out, vec![rows, out_f])
    }

    /// 2D convolution: `self` is NHWC activations `[n, h, w, c]`, `w` is HWIO weights
    /// `[kh, kw, c, o]` (the MPP/TF layout family), output NHWO `[n, ho, wo, o]` with
    /// `ho = (h + 2·pad.0 − kh)/stride.0 + 1` (and likewise for width). Direct portable kernel —
    /// the fabric's conv baseline on every backend.
    pub fn conv2d(&self, w: &Tensor, stride: (usize, usize), pad: (usize, usize)) -> Tensor {
        let x = self.contiguous();
        let wc = w.contiguous();
        assert_eq!(x.rank(), 4, "conv2d activations must be [n,h,w,c]");
        assert_eq!(wc.rank(), 4, "conv2d weights must be [kh,kw,c,o]");
        let (n, h, wd, c) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
        let (kh, kw, wc_c, o) = (wc.shape[0], wc.shape[1], wc.shape[2], wc.shape[3]);
        assert_eq!(c, wc_c, "conv2d channel mismatch: activations {c} vs weights {wc_c}");
        assert!(h + 2 * pad.0 >= kh && wd + 2 * pad.1 >= kw, "kernel larger than padded input");
        let ho = (h + 2 * pad.0 - kh) / stride.0 + 1;
        let wo = (wd + 2 * pad.1 - kw) / stride.1 + 1;
        // Metal-4 conv tensor-unit resident path — same opt-in + precision doctrine and the same
        // batch()-deferral behaviour as the GEMM routes (convs join External segments and share
        // multi-op command buffers; consecutive same-config convs split into their own runs).
        #[cfg(all(target_os = "macos", not(target_arch = "wasm32")))]
        if crate::metal4::resident_ready(&self.ctx, 2 * n * ho * wo * o * kh * kw * c) {
            if let Some(g) = crate::metal4::resident_for(&self.ctx) {
                let (out, fresh) = crate::metal4::pooled_out(&self.ctx, n * ho * wo * o);
                let op = crate::metal4::ConvOp {
                    x: x.buf.clone(),
                    x_off: x.offset * 4,
                    w: wc.buf.clone(),
                    w_off: wc.offset * 4,
                    out: out.clone(),
                    n,
                    h,
                    wd,
                    c,
                    kh,
                    kw,
                    o,
                    stride,
                    pad,
                };
                let mut op_slot = Some(op);
                let deferred = BATCH.with(|bl| {
                    let mut bo = bl.borrow_mut();
                    let Some(segs) = bo.as_mut() else { return false };
                    if fresh {
                        if !matches!(segs.last_mut(), Some(Seg::Wgsl(..))) {
                            segs.push(Seg::Wgsl(self.ctx.device.create_command_encoder(&Default::default()), Vec::new(), None));
                        }
                        let Some(Seg::Wgsl(enc, _, pass)) = segs.last_mut() else { unreachable!() };
                        // ⚠ `clear_buffer` is an ENCODER command and is illegal while a compute pass
                        // is open. The batched dispatch path now leaves one open, so close it here.
                        drop(pass.take());
                        enc.clear_buffer(&out, 0, None);
                    }
                    if !matches!(segs.last_mut(), Some(Seg::External(_))) {
                        segs.push(Seg::External(Vec::new()));
                    }
                    let Some(Seg::External(ops)) = segs.last_mut() else { unreachable!() };
                    ops.push(crate::metal4::ExtOp::Conv(op_slot.take().unwrap()));
                    true
                });
                let ok = if deferred {
                    true
                } else {
                    let op = crate::metal4::ExtOp::Conv(op_slot.take().unwrap());
                    if fresh {
                        let mut enc = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                        enc.clear_buffer(&out, 0, None);
                        self.ctx.queue.submit([enc.finish()]);
                    } else {
                        self.ctx.queue.submit([]);
                    }
                    device_sync(&self.ctx);
                    g.run_resident_many(std::slice::from_ref(&op)).is_some()
                };
                if ok {
                    return Tensor::from_arc(&self.ctx, out, &[n, ho, wo, o]);
                }
            }
        }
        if let Some(y) = x.conv2d_by_four(&wc, None, stride, pad, (ho, wo)) { return y; }
        let out = empty(&self.ctx, n * ho * wo * o);
        let (grid, rs) = groups2d(n * ho * wo * o);
        work(n * ho * wo * o * kh * kw * c);
        run(&self.ctx, CONV2D_WGSL, "conv2d",
            &[&x.buf, &wc.buf, &out,
              &u32buf(&self.ctx, &[n as u32, h as u32, wd as u32, c as u32, kh as u32, kw as u32,
                  o as u32, ho as u32, wo as u32, stride.0 as u32, stride.1 as u32,
                  pad.0 as u32, pad.1 as u32, rs])],
            grid);
        Tensor::from_parts(&self.ctx, out, vec![n, ho, wo, o])
    }

    /// Direct 3D convolution for the Wan VAE decoder. `self` is `[T,H,W,C]` activations, `w` is
    /// `[kT,kH,kW,C,O]` weights (transpose PyTorch's `[O,C,kT,kH,kW]`), `bias` is `[O]`. Spatial
    /// padding `pad_hw` is symmetric; the temporal axis is NOT padded here — callers pre-pad T
    /// causally (left-pad with `2*padT` zero frames). Returns `[To,Ho,Wo,O]`.
    pub fn conv3d(&self, w: &Tensor, bias: &Tensor, stride: (usize, usize, usize), pad_hw: (usize, usize)) -> Tensor {
        let x = self.contiguous();
        let wc = w.contiguous();
        let bc = bias.contiguous();
        assert_eq!(x.rank(), 4, "conv3d activations must be [t,h,w,c]");
        assert_eq!(wc.rank(), 5, "conv3d weights must be [kt,kh,kw,c,o]");
        let (ti, hi, wi, c) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
        let (kt, kh, kw, wcc, o) = (wc.shape[0], wc.shape[1], wc.shape[2], wc.shape[3], wc.shape[4]);
        assert_eq!(c, wcc, "conv3d channel mismatch: activations {c} vs weights {wcc}");
        let (st, sh, sw) = stride;
        let (ph, pw) = pad_hw;
        let to = (ti - kt) / st + 1;
        let ho = (hi + 2 * ph - kh) / sh + 1;
        let wo = (wi + 2 * pw - kw) / sw + 1;
        let out = empty(&self.ctx, to * ho * wo * o);
        let (grid, rs) = groups2d(to * ho * wo * o);
        run(&self.ctx, CONV3D_WGSL, "conv3d",
            &[&x.buf, &wc.buf, &bc.buf, &out,
              &u32buf(&self.ctx, &[ti as u32, hi as u32, wi as u32, c as u32, kt as u32, kh as u32, kw as u32,
                  o as u32, to as u32, ho as u32, wo as u32, st as u32, sh as u32, sw as u32,
                  ph as u32, pw as u32, rs])],
            grid);
        Tensor::from_parts(&self.ctx, out, vec![to, ho, wo, o])
    }

    /// Input gradient of [`Self::conv2d`]: `self` is the output gradient `[n, ho, wo, o]`, `w` the
    /// forward weights `[kh, kw, c, o]`, `in_hw` the forward input's spatial dims. Returns
    /// `[n, h, w, c]` — the stride-aware transposed convolution, portable WGSL.

    /// Depthwise 2D convolution — `[n,h,w,C]` activations against `[kh,kw,1,C]` weights, output
    /// channel `o` reading input channel `o` only.
    ///
    /// `conv2d` cannot serve this: it asserts `activations.c == weights.c_in`, and a depthwise stage
    /// stores `c_in = 1` while the activations carry C. That assert is what kept parakeet's
    /// `dw_striding` subsampling stack on the CPU, where it measured 38-65% of total encode time.
    pub fn depthwise_conv2d(&self, w: &Tensor, stride: (usize, usize), pad: (usize, usize)) -> Tensor {
        let x = self.contiguous();
        let wc = w.contiguous();
        assert_eq!(x.rank(), 4, "depthwise_conv2d activations must be [n,h,w,c]");
        assert_eq!(wc.rank(), 4, "depthwise_conv2d weights must be [kh,kw,1,c]");
        let (n, h, wd, c) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
        let (kh, kw, cin, cout) = (wc.shape[0], wc.shape[1], wc.shape[2], wc.shape[3]);
        assert_eq!(cin, 1, "depthwise weights must have c_in = 1, got {cin}");
        assert_eq!(cout, c, "depthwise output channels {cout} must equal input channels {c}");
        let ho = (h + 2 * pad.0 - kh) / stride.0 + 1;
        let wo = (wd + 2 * pad.1 - kw) / stride.1 + 1;
        let out = empty(&self.ctx, n * ho * wo * c);
        let (grid, rs) = groups2d(n * ho * wo * c);
        run(&self.ctx, DEPTHWISE_CONV2D_WGSL, "depthwise_conv2d",
            &[&x.buf, &wc.buf, &out, &u32buf(&self.ctx, &[n as u32, h as u32, wd as u32, c as u32,
                kh as u32, kw as u32, ho as u32, wo as u32,
                stride.0 as u32, stride.1 as u32, pad.0 as u32, pad.1 as u32, rs])], grid);
        Tensor::from_parts(&self.ctx, out, vec![n, ho, wo, c])
    }

    pub fn conv2d_dx(&self, w: &Tensor, stride: (usize, usize), pad: (usize, usize), in_hw: (usize, usize)) -> Tensor {
        let g = self.contiguous();
        let wc = w.contiguous();
        let (n, ho, wo, o) = (g.shape[0], g.shape[1], g.shape[2], g.shape[3]);
        let (kh, kw, c, wo_) = (wc.shape[0], wc.shape[1], wc.shape[2], wc.shape[3]);
        assert_eq!(o, wo_, "conv2d_dx channel mismatch");
        let (h, wd) = in_hw;
        let out = empty(&self.ctx, n * h * wd * c);
        let (grid, rs) = groups2d(n * h * wd * c);
        run(&self.ctx, CONV2D_DX_WGSL, "conv2d_dx",
            &[&g.buf, &wc.buf, &out,
              &u32buf(&self.ctx, &[n as u32, h as u32, wd as u32, c as u32, kh as u32, kw as u32,
                  o as u32, ho as u32, wo as u32, stride.0 as u32, stride.1 as u32,
                  pad.0 as u32, pad.1 as u32, rs])],
            grid);
        Tensor::from_parts(&self.ctx, out, vec![n, h, wd, c])
    }

    /// Weight gradient of [`Self::conv2d`]: `self` is the forward input `[n, h, w, c]`, `g` the
    /// output gradient `[n, ho, wo, o]`, `k_hw` the kernel's spatial dims. Returns `[kh, kw, c, o]`.
    pub fn conv2d_dw(&self, g: &Tensor, stride: (usize, usize), pad: (usize, usize), k_hw: (usize, usize)) -> Tensor {
        let x = self.contiguous();
        let gc = g.contiguous();
        let (n, h, wd, c) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
        let (gn, ho, wo, o) = (gc.shape[0], gc.shape[1], gc.shape[2], gc.shape[3]);
        assert_eq!(n, gn, "conv2d_dw batch mismatch");
        let (kh, kw) = k_hw;
        let out = empty(&self.ctx, kh * kw * c * o);
        let (grid, rs) = groups2d(kh * kw * c * o);
        run(&self.ctx, CONV2D_DW_WGSL, "conv2d_dw",
            &[&x.buf, &gc.buf, &out,
              &u32buf(&self.ctx, &[n as u32, h as u32, wd as u32, c as u32, kh as u32, kw as u32,
                  o as u32, ho as u32, wo as u32, stride.0 as u32, stride.1 as u32,
                  pad.0 as u32, pad.1 as u32, rs])],
            grid);
        Tensor::from_parts(&self.ctx, out, vec![kh, kw, c, o])
    }

    /// Row gather (embedding lookup): self is a [vocab, d] table; returns [idx.len(), d].
    pub fn gather_rows(&self, idx: &[u32]) -> Tensor {
        let d = *self.shape.last().unwrap();
        let c = self.contiguous();
        let out = empty(&self.ctx, idx.len() * d);
        let idxbuf = u32buf(&self.ctx, idx);
        let (ggrid, grs) = groups2d(idx.len() * d);
        run(&self.ctx, GATHER_ROWS_WGSL, "gather_rows", &[c.buf.as_ref(), &idxbuf, &out, &u32buf(&self.ctx, &[idx.len() as u32, d as u32, grs])], ggrid);
        Tensor::from_parts(&self.ctx, out, vec![idx.len(), d])
    }
    /// **Transformer-XL relative-position shift**, `[t, 2t-1] → [t, t]`.
    ///
    /// `out[i, j] = self[i, (t-1) - i + j]`, so row `i` reads relative offset `i - j`. Conformer /
    /// Transformer-XL attention needs this between the position term and the softmax.
    ///
    /// It exists as a KERNEL because the obvious host-side loop costs a GPU→CPU readback PER HEAD
    /// PER LAYER — 336 syncs for a 42-layer 8-head encoder, which is both the native latency
    /// ceiling and an absolute blocker in wasm, where blocking on a readback is not possible at all.
    /// Browser-native speech needs the whole forward pass to stay on-device.
    pub fn rel_shift(&self) -> Tensor {
        let c = self.contiguous();
        assert_eq!(c.shape.len(), 2, "rel_shift wants [t, 2t-1]");
        let (t, np) = (c.shape[0], c.shape[1]);
        assert_eq!(np, 2 * t - 1, "rel_shift: [{t}, {np}] is not [t, 2t-1]");
        let out = empty(&self.ctx, t * t);
        let (grid, rs) = groups2d(t * t);
        run(&self.ctx, REL_SHIFT_WGSL, "rel_shift",
            &[c.buf.as_ref(), &out, &u32buf(&self.ctx, &[t as u32, np as u32, rs])], grid);
        Tensor::from_parts(&self.ctx, out, vec![t, t])
    }

    /// The device context this tensor lives on.
    ///
    /// Public because a downstream crate that computes something on the host — a top-k selection, a
    /// weight repacking — has to build the result tensor back on the same device, and threading a
    /// context through every such call is ceremony around a value the tensor already holds.
    pub fn ctx_arc(&self) -> Arc<Context> { self.ctx.clone() }

    // ---- general reduction over arbitrary axes ----
    fn reduce(&self, axes: &[usize], op: u32, keepdim: bool) -> Tensor {
        let mut ax: Vec<usize> = axes.to_vec();
        ax.sort_unstable();
        ax.dedup();
        let keep: Vec<usize> = (0..self.rank()).filter(|d| !ax.contains(d)).collect();
        // permute reduced axes to the end, materialize → [outer, red]
        let perm: Vec<usize> = keep.iter().chain(ax.iter()).copied().collect();
        let moved = self.permute(&perm).contiguous();
        let red: usize = ax.iter().map(|&d| self.shape[d]).product();
        let outer: usize = moved.numel() / red.max(1);
        // Large reduced axes go through staged grid-stride passes so the work parallelizes —
        // the plain kernel gives each output ONE thread, catastrophic when outer is small
        // (a scalar sum over 8M elements = one thread, ~100 ms).
        // The reduce kernels index from element 0, so this discards `moved`'s offset. Sound only while
        // `contiguous()` materialises a fresh packed buffer. Asserted rather than assumed: if that
        // invariant ever changes, this fails loudly here instead of quietly reducing the wrong elements.
        debug_assert_eq!(moved.offset, 0, "reduce reads from the buffer start; contiguous() must materialise");
        let mut src = moved.buf.clone();
        let mut red = red;
        while red > 4096 {
            let nchunk = red.div_ceil(4096);
            let stage = Arc::new(empty(&self.ctx, outer * nchunk));
            run(&self.ctx, REDUCE_STAGE_WGSL, "reduce_stage",
                &[&src, &stage, &u32buf(&self.ctx, &[outer as u32, red as u32, nchunk as u32, op])],
                groups(outer * nchunk));
            src = stage;
            red = nchunk;
        }
        let out = empty(&self.ctx, outer);
        run(&self.ctx, REDUCE_WGSL, "reduce", &[&src, &out, &u32buf(&self.ctx, &[outer as u32, red as u32, op])], groups(outer));
        let mut oshape: Vec<usize> = keep.iter().map(|&d| self.shape[d]).collect();
        if keepdim {
            oshape = (0..self.rank()).map(|d| if ax.contains(&d) { 1 } else { self.shape[d] }).collect();
        }
        if oshape.is_empty() { oshape.push(1); }
        Tensor { ctx: self.ctx.clone(), buf: Arc::new(out), strides: contig_strides(&oshape), shape: oshape, offset: 0 }
    }
    pub fn sum(&self, axes: &[usize], keepdim: bool) -> Tensor { self.reduce(axes, 0, keepdim) }
    pub fn max(&self, axes: &[usize], keepdim: bool) -> Tensor { self.reduce(axes, 1, keepdim) }
    pub fn mean(&self, axes: &[usize], keepdim: bool) -> Tensor {
        let n: usize = axes.iter().map(|&d| self.shape[d]).product();
        let s = self.sum(axes, keepdim);
        let inv = Tensor::from_vec(&self.ctx, &[1.0 / n as f32], &[1]);
        s.mul(&inv)
    }

    // ---- batched matmul: [..., m, k] x [..., k, n] -> [..., m, n], batch dims broadcast ----
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        let (ra, rb) = (self.rank(), other.rank());
        assert!(ra >= 2 && rb >= 2, "matmul needs rank >= 2");
        let (m, ka) = (self.shape[ra - 2], self.shape[ra - 1]);
        let (kb, n) = (other.shape[rb - 2], other.shape[rb - 1]);
        assert_eq!(ka, kb, "matmul inner dims {ka} != {kb}");
        let batch_a = &self.shape[..ra - 2];
        let batch_b = &other.shape[..rb - 2];
        let batch = broadcast_shapes(batch_a, batch_b);
        let bn: usize = numel(&batch);
        let a_full: Vec<usize> = batch.iter().chain([m, ka].iter()).copied().collect();
        let b_full: Vec<usize> = batch.iter().chain([kb, n].iter()).copied().collect();
        // Cooperative-matrix (tensor-core) fast path — opt-in (`FERRIC_COOP=1`), for the f32-GEMM
        // heavy paths (training, prefill) where the 6–32× beats naive. Not the default: coop is
        // fp-order/precision dependent (NVIDIA TF32), so it must not silently change inference logits
        // or the bit-identical cross-fabric guarantee. Only plain 2D GEMMs with 8-aligned dims.
        if bn == 1 && ra == 2 && rb == 2 && m % 8 == 0 && ka % 8 == 0 && n % 8 == 0
            && self.ctx.coop_gemm_ok() && std::env::var("FERRIC_COOP").is_ok()
        {
            return self.matmul_coop(other);
        }
        let a = self.broadcast_to(&a_full).contiguous();
        let b = other.broadcast_to(&b_full).contiguous();
        // Metal-4 tensor-unit resident path — opt-in (`FERRIC_METAL4=1`): like FERRIC_COOP, a
        // precision-changing fast path (fp16 inputs by contract) must never silently alter default
        // results. Inside a batch() the op DEFERS into the segment list (multi-op command buffers,
        // one wait per run); otherwise it executes immediately. See metal4_gemm_route.
        #[cfg(all(target_os = "macos", not(target_arch = "wasm32")))]
        if let Some(out) = metal4_gemm_route(&self.ctx, &a, &b, bn, m, ka, n, false, 0) {
            let oshape: Vec<usize> = batch.iter().chain([m, n].iter()).copied().collect();
            return Tensor::from_arc(&self.ctx, out, &oshape);
        }
        let out = empty(&self.ctx, bn * m * n);
        work(bn * m * ka * n);
        // Pick the GEMM kernel by what the autotuner measured fastest for this shape+device (naive vs
        // register-blocked tiled). No single kernel wins on every GPU, so we select by measurement:
        // on M5 Max/Metal that's naive (~587 GFLOP/s); on GPUs where tiling wins, it's tiled. Untuned
        // shapes default to naive (never a regression). See `autotune_matmul` + docs/SOTA.md #1/#6.
        let use_tiled = bn == 1 && gemm_choice(m, ka, n) == Gemm::Tiled;
        if use_tiled {
            let (gx, gy) = ((n as u32).div_ceil(64), (m as u32).div_ceil(64));
            run(&self.ctx, TILED_MATMUL_WGSL, "mm_tiled", &[&a.buf, &b.buf, &out, &u32buf(&self.ctx, &[m as u32, ka as u32, n as u32, 0])], (gx, gy, 1));
        } else {
            let (grid, rs) = groups2d(bn * m * n);
            run(&self.ctx, MATMUL_WGSL, "bmm", &[&a.buf, &b.buf, &out, &u32buf(&self.ctx, &[bn as u32, m as u32, ka as u32, n as u32, rs])], grid);
        }
        let oshape: Vec<usize> = batch.iter().chain([m, n].iter()).copied().collect();
        Tensor { ctx: self.ctx.clone(), buf: Arc::new(out), strides: contig_strides(&oshape), shape: oshape, offset: 0 }
    }

    /// Autotune the GEMM kernel for this shape on this device: time naive vs tiled and cache the
    /// winner (keyed by shape bucket). Subsequent `matmul`s of the same bucket use it. Returns the
    /// choice. This is how GEMM stays fast *portably* — the winner differs across GPUs.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn autotune_matmul(&self, other: &Tensor) -> &'static str {
        let (m, ka) = (self.shape[self.rank() - 2], self.shape[self.rank() - 1]);
        let n = other.shape[other.rank() - 1];
        let time = |f: &dyn Fn() -> Tensor| {
            let t0 = std::time::Instant::now();
            for _ in 0..8 { let _ = pollster::block_on(f().to_vec()); }
            t0.elapsed()
        };
        let naive = time(&|| self.matmul_naive(other));
        let tiled = time(&|| self.matmul_tiled(other));
        let win = if tiled < naive { Gemm::Tiled } else { Gemm::Naive };
        GEMM_CACHE.with(|c| c.borrow_mut().insert(gemm_bucket(m, ka, n), win));
        if win == Gemm::Tiled { "tiled" } else { "naive" }
    }

    /// Force the register-blocked tiled 2D GEMM (for benchmarking / large matmuls).
    pub fn matmul_tiled(&self, other: &Tensor) -> Tensor {
        let (m, ka) = (self.shape[self.rank() - 2], self.shape[self.rank() - 1]);
        let n = other.shape[other.rank() - 1];
        let (a, b) = (self.contiguous(), other.contiguous());
        let out = empty(&self.ctx, m * n);
        let (gx, gy) = ((n as u32).div_ceil(64), (m as u32).div_ceil(64));
        run(&self.ctx, TILED_MATMUL_WGSL, "mm_tiled", &[&a.buf, &b.buf, &out, &u32buf(&self.ctx, &[m as u32, ka as u32, n as u32, 0])], (gx, gy, 1));
        Tensor::from_parts(&self.ctx, out, vec![m, n])
    }

    /// Register-tiled 2D matmul (1×8 per thread). Requires n % 8 == 0. The measured-fastest f32 GEMM
    /// on Apple Silicon — it beats both naive and shared-memory tiling by reusing each A load across
    /// 8 columns while letting the hardware cache serve reuse instead of staging through shared memory.
    pub fn matmul_rt(&self, other: &Tensor) -> Tensor {
        let (m, ka) = (self.shape[self.rank() - 2], self.shape[self.rank() - 1]);
        let n = other.shape[other.rank() - 1];
        assert_eq!(n % 8, 0, "matmul_rt needs n % 8 == 0");
        let (a, b) = (self.contiguous(), other.contiguous());
        let out = empty(&self.ctx, m * n);
        let (grid, rs) = groups2d(m * (n / 8));
        run(&self.ctx, MATMUL_RT_WGSL, "mm_rt", &[&a.buf, &b.buf, &out, &u32buf(&self.ctx, &[m as u32, ka as u32, n as u32, rs])], grid);
        Tensor::from_parts(&self.ctx, out, vec![m, n])
    }

    /// The naive (non-tiled) matmul, kept for benchmarking the tiled fast-path against.
    pub fn matmul_naive(&self, other: &Tensor) -> Tensor {
        let (ra, rb) = (self.rank(), other.rank());
        let (m, ka) = (self.shape[ra - 2], self.shape[ra - 1]);
        let n = other.shape[rb - 1];
        let a = self.contiguous();
        let b = other.contiguous();
        let out = empty(&self.ctx, m * n);
        let (grid, rs) = groups2d(m * n);
        run(&self.ctx, MATMUL_WGSL, "bmm", &[&a.buf, &b.buf, &out, &u32buf(&self.ctx, &[1, m as u32, ka as u32, n as u32, rs])], grid);
        Tensor::from_parts(&self.ctx, out, vec![m, n])
    }
}

// Append K/V rows into a preallocated cache buffer in place, reading a **strided rank-2 view** of the
// source directly rather than a packed copy of it.
//
// That last part is the point. The V tensor arrives as `qkv.narrow(1, off, kv_out)` — a window onto the
// fused QKV output — and the previous version called `.contiguous()` on it, which is a whole extra
// `gather` dispatch per layer per token doing nothing but moving bytes. Reading the view in place folds
// that copy into the write that was happening anyway: 2 dispatches become 1.
//
// Both source terms are seeded from the *tensor's* `offset` and `strides`, which is the `gather`/`cat`
// pattern. It is deliberately NOT the `rope` pattern, where a parameter named `offset` is the sequence
// position — see `Tensor::is_contiguous`.
//
// Dispatched through `run()`, so it inherits batch ordering + buffer retention.
const KV_WRITE_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>       src: array<f32>;
@group(0) @binding(1) var<storage,read_write> dst: array<f32>;
// info[0] = (dst_off, n, grid_w, src_off);  info[1] = (cols, row_stride, _, _)
@group(0) @binding(2) var<uniform>            info: array<vec4<u32>, 2>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * info[0].z;
    if (i >= info[0].y) { return; }
    let cols = info[1].x;
    let r = i / cols;
    let c = i - r * cols;
    dst[info[0].x + i] = src[info[0].w + r * info[1].y + c];
}
"#;
// The same copy, for TWO independent (src -> dst) pairs in ONE dispatch.
//
// K and V are appended to the cache at the same point in every layer, into different buffers. Issuing
// them as two dispatches costs 2 launches per layer per token, and launches are ~85% of a decode step
// (see ferric-tensor/examples/dispatch_vs_submit.rs). Threads below `na` serve pair A, the rest pair B.
//
// The two sources may have different strides and offsets — K is a window onto the roped Q|K output, V a
// window onto the fused QKV output — so each pair carries its own (offset, row_stride, cols).
const KV_WRITE2_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>       sa: array<f32>;
@group(0) @binding(1) var<storage,read>       sb: array<f32>;
@group(0) @binding(2) var<storage,read_write> da: array<f32>;
@group(0) @binding(3) var<storage,read_write> db: array<f32>;
// info[0] = (na, nb, grid_w, _)
// info[1] = (a_dst_off, a_src_off, a_cols, a_row_stride)
// info[2] = (b_dst_off, b_src_off, b_cols, b_row_stride)
@group(0) @binding(4) var<uniform>            info: array<vec4<u32>, 3>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * info[0].z;
    if (i < info[0].x) {
        let r = i / info[1].z;
        let c = i - r * info[1].z;
        da[info[1].x + i] = sa[info[1].y + r * info[1].w + c];
    } else if (i < info[0].x + info[0].y) {
        let j = i - info[0].x;
        let r = j / info[2].z;
        let c = j - r * info[2].z;
        db[info[2].x + j] = sb[info[2].y + r * info[2].w + c];
    }
}
"#;

/// `(offset, row_stride, cols)` for reading a rank-2 row-major view in place, packing it first if it is
/// not one. Shared by the single- and double-destination writers so they cannot disagree about what
/// counts as readable in place.
fn row_major_src<'a>(src: &'a Tensor, owned: &'a mut Option<Tensor>) -> (&'a Tensor, u32, u32, u32) {
    let v = if src.strides[1] == 1 {
        src
    } else {
        *owned = Some(src.contiguous());
        owned.as_ref().unwrap()
    };
    let (rows, cols) = (v.shape[0], v.shape[1]);
    let row_stride = if rows > 1 { v.strides[0] } else { cols };
    (v, v.offset as u32, row_stride as u32, cols as u32)
}

/// Copy `src` (a rank-2 `[rows, cols]` tensor, possibly a strided/offset **view**) into `dst` starting at
/// element `dst_off`, packed.
///
/// `src` is NOT materialised first. It does not need to be: the kernel reads through `src.offset` and
/// `src.strides[0]`, so a window onto a larger buffer is read in place. This is correct for both decode
/// (`rows == 1`, a contiguous run at an offset) and prefill (`rows > 1`, genuinely strided).
fn write_rows(ctx: &Context, dst: &wgpu::Buffer, dst_off: usize, src: &Tensor) {
    assert_eq!(src.rank(), 2, "write_rows expects a 2D [rows, cols] tensor");
    let n = src.numel();
    if n == 0 { return; }
    let (rows, cols) = (src.shape[0], src.shape[1]);
    // Only a row-major view can be read by (row_stride, +1) addressing. Anything else — a permute, a
    // narrow along dim 1 of a >2D tensor flattened oddly — must still be packed first, and saying so
    // here is cheaper than a shader that silently reads the wrong elements.
    let src_owned;
    let v = if src.strides[1] == 1 {
        src
    } else {
        src_owned = src.contiguous();
        &src_owned
    };
    let row_stride = if rows > 1 { v.strides[0] } else { cols };
    let (grid, rs) = groups2d(n);
    run(ctx, KV_WRITE_WGSL, "kv_write",
        &[&v.buf, dst, &unibuf(ctx, &[
            dst_off as u32, n as u32, rs, v.offset as u32,
            cols as u32, row_stride as u32, 0, 0,
        ])], grid);
}

/// Two `write_rows` in one dispatch. Returns false if it declined, so the caller can fall back.
fn write_rows2(
    ctx: &Context,
    a: (&wgpu::Buffer, usize, &Tensor),
    b: (&wgpu::Buffer, usize, &Tensor),
) -> bool {
    let (da, a_off, sa) = a;
    let (db, b_off, sb) = b;
    if sa.rank() != 2 || sb.rank() != 2 { return false; }
    let (na, nb) = (sa.numel(), sb.numel());
    if na == 0 || nb == 0 { return false; }
    let (mut oa, mut ob) = (None, None);
    let (va, a_src, a_rs, a_cols) = row_major_src(sa, &mut oa);
    let (vb, b_src, b_rs, b_cols) = row_major_src(sb, &mut ob);
    let (grid, rs) = groups2d(na + nb);
    run(ctx, KV_WRITE2_WGSL, "kv_write2",
        &[&va.buf, &vb.buf, da, db, &unibuf(ctx, &[
            na as u32, nb as u32, rs, 0,
            a_off as u32, a_src, a_cols, a_rs,
            b_off as u32, b_src, b_cols, b_rs,
        ])], grid);
    true
}

/// A **grow-in-place K/V cache buffer**. Instead of re-concatenating the whole history every decode
/// step (`pk.cat(&k, 0)` — O(len) copy per step, O(T²) total), this preallocates and appends only the
/// new rows into a capacity buffer that doubles when full — amortized O(1) rows copied per step, so a
/// long generation is O(T) not O(T²). Attention reads a zero-copy [len, width] view of the buffer.
/// The stored data is byte-identical to the concatenated tensor, so logits are unchanged.
#[derive(Default)]
pub struct KvBuf {
    buf: Option<Arc<wgpu::Buffer>>,
    len: usize,   // filled rows
    cap: usize,   // capacity rows
    width: usize, // row width in elements
}
impl KvBuf {
    pub fn len(&self) -> usize { self.len }
    /// Keep the first `n` rows (the buffer stays; later appends overwrite the rest). How a speculative
    /// step forgets the drafts it rejected.
    pub fn truncate(&mut self, n: usize) { assert!(n <= self.len, "KvBuf::truncate({n}) past {} rows", self.len); self.len = n; }
    /// Append `src` ([t, width]) rows in place, growing (doubling) if needed, and return a contiguous
    /// [len, width] view over the cache buffer covering all rows so far.
    pub fn append(&mut self, ctx: &Arc<Context>, src: &Tensor) -> Tensor {
        assert_eq!(src.rank(), 2, "KvBuf::append expects a 2D [t, width] tensor");
        let (t, width) = (src.shape[0], src.shape[1]);
        if self.width == 0 { self.width = width; }
        assert_eq!(width, self.width, "KvBuf width changed");
        let need = self.len + t;
        if self.cap < need {
            let new_cap = grown_rows(self.cap, need);
            let nb = Arc::new(empty(ctx, new_cap * width));
            if self.len > 0 {
                // carry the existing rows into the bigger buffer (amortized — happens log(T) times)
                let old = Tensor::from_arc(ctx, self.buf.clone().unwrap(), &[self.len, width]);
                write_rows(ctx, &nb, 0, &old);
            }
            self.buf = Some(nb);
            moved(self.cap * width * 4, new_cap * width * 4);
            self.cap = new_cap;
        }
        write_rows(ctx, self.buf.as_ref().unwrap(), self.len * width, src);
        self.len = need;
        Tensor::from_arc(ctx, self.buf.clone().unwrap(), &[self.len, width])
    }

    /// Make room for `t` more rows and return `(buffer, destination element offset)`.
    ///
    /// Split out of [`append`](Self::append) so that two caches can be written by a **single** dispatch:
    /// reserve both, issue one fused write, then take both views. `len` is bumped here, so a caller that
    /// reserves must go on to write — the rows are accounted for either way.
    pub fn reserve(&mut self, ctx: &Arc<Context>, t: usize, width: usize) -> (Arc<wgpu::Buffer>, usize) {
        if self.width == 0 { self.width = width; }
        assert_eq!(width, self.width, "KvBuf width changed");
        let need = self.len + t;
        if self.cap < need {
            let new_cap = grown_rows(self.cap, need);
            let nb = Arc::new(empty(ctx, new_cap * width));
            if self.len > 0 {
                let old = Tensor::from_arc(ctx, self.buf.clone().unwrap(), &[self.len, width]);
                write_rows(ctx, &nb, 0, &old);
            }
            self.buf = Some(nb);
            moved(self.cap * width * 4, new_cap * width * 4);
            self.cap = new_cap;
        }
        let off = self.len * width;
        self.len = need;
        (self.buf.clone().unwrap(), off)
    }

    /// Contiguous `[len, width]` view over everything written so far.
    pub fn view(&self, ctx: &Arc<Context>) -> Tensor {
        Tensor::from_arc(ctx, self.buf.clone().expect("view before any append"), &[self.len, self.width])
    }

    /// A new cache holding a **copy** of this one's first `rows`.
    ///
    /// This is what makes prefix reuse possible with a contiguous cache: a request sharing a long prompt
    /// gets that prompt's KV copied device-to-device instead of recomputed. On a 24-layer model an 8k
    /// shared prefix is on the order of a hundred megabytes of copy against *seconds* of prefill.
    ///
    /// A copy rather than a shared `Arc`: `append` writes in place, so two sequences pointing at one
    /// buffer would overwrite each other's history — silently, since both would still read
    /// plausible-looking KV.
    pub fn clone_prefix(&self, ctx: &Arc<Context>, rows: usize) -> KvBuf {
        let rows = rows.min(self.len);
        if rows == 0 || self.width == 0 { return KvBuf::default(); }
        let cap = rows.max(64);
        let nb = Arc::new(empty(ctx, cap * self.width));
        let src = Tensor::from_arc(ctx, self.buf.clone().expect("len>0 implies a buffer"), &[rows, self.width]);
        write_rows(ctx, &nb, 0, &src);
        KvBuf { buf: Some(nb), len: rows, cap, width: self.width }
    }

    /// The most rows a buffer may take up once it has held `n`, grown row by row under a memory bound
    /// (`bound`): what to reckon with for a sequence that may reach `n`.
    pub fn rows_for(n: usize) -> usize { (n + n / 4).max(64) }

    /// Row width in elements, or 0 before the first append.
    pub fn width(&self) -> usize { self.width }
}

/// Append to **two** caches in a single dispatch, returning both views.
///
/// K and V are appended at the same point in every layer, so issuing them separately spends two GPU
/// launches where one will do — and launches are ~85% of a decode step (see
/// `examples/dispatch_vs_submit.rs`). Byte-identical to two [`KvBuf::append`] calls.
///
/// Growth is handled inside `reserve`, which may issue its own copy; that is amortised (log T times) and
/// is why this returns views rather than assuming the buffers were already large enough.
pub fn append2(
    ctx: &Arc<Context>,
    ka: &mut KvBuf, ks: &Tensor,
    va: &mut KvBuf, vs: &Tensor,
) -> (Tensor, Tensor) {
    assert_eq!(ks.rank(), 2, "append2 expects 2D [t, width] tensors");
    assert_eq!(vs.rank(), 2, "append2 expects 2D [t, width] tensors");
    assert_eq!(ks.shape[0], vs.shape[0], "K and V must append the same number of rows");
    let (kbuf, koff) = ka.reserve(ctx, ks.shape[0], ks.shape[1]);
    let (vbuf, voff) = va.reserve(ctx, vs.shape[0], vs.shape[1]);
    if !write_rows2(ctx, (&kbuf, koff, ks), (&vbuf, voff, vs)) {
        // Declined (an empty or non-rank-2 source). The rows are already accounted for by `reserve`, so
        // fall back to writing them individually rather than leaving the cache short.
        write_rows(ctx, &kbuf, koff, ks);
        write_rows(ctx, &vbuf, voff, vs);
    }
    (ka.view(ctx), va.view(ctx))
}

// ---------- device plumbing (uses ferric-core Context's public device/queue) ----------
/// The Metal-4 resident linear fast path (`y = act(x·Wᵀ)`, W in HF [out,in] layout) — opt-in via
/// `FERRIC_METAL4=1` under the same precision doctrine as the matmul fast path (fp16 inputs by
/// contract, never silently on), with the same ~1e8-flop floor and the same sync contract: the
/// clear-or-empty submit flushes staged uploads and marks a fresh out buffer initialized, the poll
/// drains wgpu, then the tensor units consume the wgpu buffers directly (NT — no Wᵀ materialized,
/// activation fused into the unpad epilogue).
#[cfg(all(target_os = "macos", not(target_arch = "wasm32")))]
fn metal4_linear(ctx: &Arc<Context>, x: &Tensor, w: &Tensor, rows: usize, inn: usize, out_f: usize, act: u32) -> Option<Tensor> {
    let out = metal4_gemm_route(ctx, x, w, 1, rows, inn, out_f, true, act)?;
    Some(Tensor::from_arc(ctx, out, &[rows, out_f]))
}

/// The shared Metal-4 GEMM router (NN and NT+act families). Applies the opt-in gate; then either
/// **defers** the op into the open batch's segment list — the fresh-buffer init clear records into
/// the preceding Wgsl segment, the op joins (or opens) an External segment, and the whole segment
/// later runs as one MTL4 command buffer with a single wait — or, outside a batch, executes
/// immediately under the established contract (clear-or-flush submit, poll, dispatch, wait).
#[cfg(all(target_os = "macos", not(target_arch = "wasm32")))]
#[allow(clippy::too_many_arguments)]
fn metal4_gemm_route(
    ctx: &Arc<Context>,
    a: &Tensor,
    b: &Tensor,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    bt: bool,
    act: u32,
) -> Option<Arc<wgpu::Buffer>> {
    if !crate::metal4::resident_ready(ctx, 2 * batch * m * k * n) {
        return None;
    }
    let g = crate::metal4::resident_for(ctx)?;
    let (out, fresh) = crate::metal4::pooled_out(ctx, batch * m * n);
    let op = crate::metal4::ResOp {
        a: a.buf.clone(),
        a_off: a.offset * 4,
        b: b.buf.clone(),
        b_off: b.offset * 4,
        out: out.clone(),
        batch,
        m,
        k,
        n,
        bt,
        act,
    };
    let mut op_slot = Some(op);
    let deferred = BATCH.with(|bl| {
        let mut bo = bl.borrow_mut();
        let Some(segs) = bo.as_mut() else { return false };
        if fresh {
            // the init-marking clear must be SUBMITTED before the external queue writes the buffer
            if !matches!(segs.last_mut(), Some(Seg::Wgsl(..))) {
                segs.push(Seg::Wgsl(ctx.device.create_command_encoder(&Default::default()), Vec::new(), None));
            }
            let Some(Seg::Wgsl(enc, _, pass)) = segs.last_mut() else { unreachable!() };
            // ⚠ See above: encoder command, so the open compute pass must be closed first.
            drop(pass.take());
            enc.clear_buffer(&out, 0, None);
        }
        if !matches!(segs.last_mut(), Some(Seg::External(_))) {
            segs.push(Seg::External(Vec::new()));
        }
        let Some(Seg::External(ops)) = segs.last_mut() else { unreachable!() };
        ops.push(crate::metal4::ExtOp::Gemm(op_slot.take().unwrap()));
        true
    });
    if !deferred {
        let op = crate::metal4::ExtOp::Gemm(op_slot.take().unwrap());
        if fresh {
            let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            enc.clear_buffer(&out, 0, None);
            ctx.queue.submit([enc.finish()]);
        } else {
            ctx.queue.submit([]);
        }
        device_sync(ctx);
        g.run_resident_many(std::slice::from_ref(&op))?;
    }
    Some(out)
}

/// `bytes` of fresh device memory are about to be made: the one place a bound on this process's memory
/// ([`bound`]) counts working memory.
fn fresh_bytes(ctx: &Context, bytes: usize) {
    #[cfg(not(target_arch = "wasm32"))]
    bound::before_alloc(ctx, bytes as u64);
    #[cfg(target_arch = "wasm32")]
    let _ = (ctx, bytes);
}
#[cfg(not(target_arch = "wasm32"))]
use bound::{grown_rows, moved, small_buffers};
#[cfg(target_arch = "wasm32")]
fn small_buffers() -> usize { 4096 }
#[cfg(target_arch = "wasm32")]
fn grown_rows(cap: usize, need: usize) -> usize { need.max(cap * 2).max(64) }
#[cfg(target_arch = "wasm32")]
fn moved(_old: usize, _new: usize) {}

fn empty(ctx: &Context, n: usize) -> wgpu::Buffer {
    fresh_bytes(ctx, n.max(1) * 4);
    let n = survey::working(n);
    ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("t"), size: (n.max(1) * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

// ---- why the info buffers are NOT pooled ----
//
// `run()` needs a small buffer holding each kernel's info/uniform array, and allocates a fresh one per
// dispatch. That is ~290 allocations per decode token costing 1.29 ms — 12% of a decode step (measured;
// see `host_ns` and examples/matvec_roofline.rs). It looks like obvious waste.
//
// It was pooled, and pooling made it WORSE. A ring of pre-allocated buffers rewritten with
// `queue.write_buffer` measured 1.47-1.78 ms/token against 1.29 for straight allocation, with total
// decode time unchanged inside noise (10.77-11.79 vs 10.81). `write_buffer` routes through wgpu's
// staging belt — its own allocation, copy, and bookkeeping — which for a few dozen bytes costs more than
// `create_buffer_init` does outright.
//
// Recorded here because "allocating per dispatch is obviously wasteful" is exactly the kind of claim
// that gets re-implemented by the next person. Two candidates remain untested and are the real options:
// packing every info array of a token into ONE buffer read at dynamic offsets, or native push constants
// (not available on the WebGPU baseline). Neither is a small change, and neither should be attempted
// without an A/B like the one above.

/// The per-dispatch info buffer, CONTENT-CACHED — the same treatment `unibuf` already gets, applied
/// to the storage-usage variant that `run()` actually calls.
///
/// Measured at 31.6 ms per speech encode — **84% of all host time in `run()`** (pipeline 4%,
/// bindgroup 11%, record 1%). The cache takes that to **0.7 ms, a 45x reduction**, and the encoder's
/// repeated shapes across 42 layers make the content key hit constantly.
///
/// ⛔ **AND IT BUYS NOTHING END-TO-END. Keep it, but do not claim a speedup.** Speech encode moved
/// 392 -> 378 ms (inside a 40% spread) and LLM decode 25.44 -> 25.88 ms/token — i.e. nothing, twice.
/// Host time is only ~2.4% of a speech encode (8.9 ms of 378 ms) and it OVERLAPS GPU execution, so
/// the dominant share of it was never on the critical path. This is the trap of optimising the
/// largest term of a small quantity: the 84% was real and the 45x is real, and both are irrelevant.
/// Kept because it is free, correctness-verified (WER and 163 tests unchanged) and cuts allocation
/// churn — which may matter on a fabric where buffer creation is dearer. Toggle to re-measure:
/// `FERRIC_NO_INFOBUF_CACHE=1`.
///
/// Safe to share without lifetime reasoning for the same reason `unibuf` is: these are READ-ONLY
/// (`var<storage,read>`, usage STORAGE|COPY_SRC — nothing writes them), so two dispatches holding
/// the same contents can hold the same buffer.
fn u32buf(ctx: &Context, data: &[u32]) -> wgpu::Buffer {
    let _t = profclock::now();
    let _g = scopeguard_ns(_t, 3);
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    data.hash(&mut h);
    // Device-keyed too, so a buffer from one GPU is never handed to another.
    let key = ((&ctx.device as *const wgpu::Device) as usize, h.finish());
    let fresh = |ctx: &Context| ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("info"), contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    // Control arm, same discipline as the unibuf cache: an in-binary switch, because comparing
    // across builds on a contended machine is how a win gets mistaken for a regression.
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var_os("FERRIC_NO_INFOBUF_CACHE").is_some()) {
        return fresh(ctx);
    }
    INFOBUFS.with(|c| {
        let mut m = c.borrow_mut();
        // Bounded, so a workload with genuinely unique info per dispatch degrades to the old
        // behaviour instead of growing without limit.
        if m.len() > small_buffers() { m.clear(); }
        m.entry(key).or_insert_with(|| fresh(ctx)).clone()
    })
}

thread_local! {
    /// Content-keyed cache of the storage info buffers `run()` binds. See `u32buf`.
    static INFOBUFS: std::cell::RefCell<std::collections::HashMap<(usize, u64), wgpu::Buffer>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}
thread_local! {
    /// Content-keyed cache of uniform info buffers.
    ///
    /// `examples/matvec_roofline.rs` measured this allocation at **1.29 ms per token — 12% of a decode
    /// step** — because `run()` built a fresh uniform buffer on every one of ~290 dispatches to move a
    /// few dozen bytes.
    ///
    /// Keyed by CONTENT, which is what makes the reuse safe without any lifetime reasoning: these
    /// buffers are written once at creation and never mutated, so two dispatches handed the same
    /// buffer for the same bytes cannot race or read stale data. A slot-pool keyed by size would need
    /// per-submit recycling to avoid exactly that; this does not.
    ///
    /// The hit rate is high because a transformer repeats shapes: every one of N layers issues the same
    /// dispatches with the same dimensions, so one token's ~290 info buffers cover far fewer distinct
    /// contents.
    static UNIBUFS: std::cell::RefCell<std::collections::HashMap<(usize, u64), wgpu::Buffer>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

pub(crate) fn unibuf(ctx: &Context, data: &[u32]) -> wgpu::Buffer {
    let _t = profclock::now();
    let _g = scopeguard_ns(_t, 3);
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    data.hash(&mut h);
    // Keyed on the device too, so a buffer from one GPU is never handed to another.
    let key = ((&ctx.device as *const wgpu::Device) as usize, h.finish());
    // Control arm for the A/B. Without an in-binary switch the only comparison is across builds,
    // which is how a contended machine gets mistaken for a regression.
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var_os("FERRIC_NO_UNIBUF_CACHE").is_some()) {
        return ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uinfo"), contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
    }
    UNIBUFS.with(|c| {
        let mut m = c.borrow_mut();
        // Bounded so a workload with genuinely unique info per dispatch degrades to the old behaviour
        // rather than growing without limit.
        if m.len() > small_buffers() { m.clear(); }
        m.entry(key).or_insert_with(|| {
            ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("uinfo"), contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        }).clone()
    })
}
/// The profiling clock, made a no-op on wasm32 in ONE place so every call site stays identical.
///
/// `std::time::Instant` LINKS on wasm32-unknown-unknown and only PANICS at runtime ("time not
/// implemented on this platform") — which is why the wasm build stayed green while the first kernel
/// dispatch in a real Chrome tab died: `u32buf`/`unibuf` run on every dispatch, and their `_t`/`_g`
/// profiling pair reached this clock before any output existed. Found by the in-browser test, not by
/// any compile: a portability break that only exists at runtime can only be caught by running.
mod profclock {
    #[cfg(not(target_arch = "wasm32"))]
    pub type T = std::time::Instant;
    #[cfg(not(target_arch = "wasm32"))]
    pub fn now() -> T { std::time::Instant::now() }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn elapsed_ns(t: &T) -> u64 { t.elapsed().as_nanos() as u64 }

    /// In a tab the host-time ledger reads zero rather than crashing the model: HOST_NS is a native
    /// instrument, and the browser's own devtools own that job there.
    #[cfg(target_arch = "wasm32")]
    #[derive(Clone, Copy)]
    pub struct T;
    #[cfg(target_arch = "wasm32")]
    pub fn now() -> T { T }
    #[cfg(target_arch = "wasm32")]
    pub fn elapsed_ns(_t: &T) -> u64 { 0 }
}

/// Charge the elapsed time of the enclosing scope to a HOST_NS slot on drop.
struct NsGuard(profclock::T, usize);
impl Drop for NsGuard { fn drop(&mut self) { add_ns(self.1, profclock::elapsed_ns(&self.0)); } }
fn scopeguard_ns(t: profclock::T, slot: usize) -> NsGuard { NsGuard(t, slot) }

/// How many KV partitions to split a decode attention across.
///
/// `fattn` gives one workgroup per query head, so a 14-head model occupies 14 workgroups no matter how
/// long the cache is — on a device with hundreds of cores that is nearly idle. Splitting the KV axis
/// creates `nh * splits` workgroups instead.
///
/// Two guards, both earning their place: each split must keep at least `MIN_KEYS_PER_SPLIT` keys, or the
/// partitions are too small to amortise their own setup and the combine pass; and total workgroups are
/// capped so a huge head count does not spawn thousands of tiny ones. Below the threshold this returns 1
/// and the original single-dispatch path runs unchanged.
///
/// wgpu exposes no core count, so these are tuned constants rather than a derived value. `FERRIC_SPLITKV`
/// overrides for A/B (0 or 1 disables).
fn decode_splits(s: usize, nh: usize) -> usize {
    if let Ok(v) = std::env::var("FERRIC_SPLITKV") {
        if let Ok(n) = v.parse::<usize>() { return n.max(1); }
    }
    // Measured on an M5 Max (Qwen2.5-0.5B Q8_0, 14 query heads, examples/prefill_bench.rs): one
    // workgroup per head leaves a 40-core GPU mostly idle, and 512 keys per split kept it that way until
    // 1024 keys. At ~64 keys per split and up to 512 workgroups, decode ran 112 → 177 tok/s at 384 keys
    // of context, ~85 → 146 at 1780 and 89 → 126 at 4096; finer (128 splits at 4096) got slower again.
    const MIN_KEYS_PER_SPLIT: usize = 64;
    const MAX_WORKGROUPS: usize = 512;
    if nh == 0 || s < 2 * MIN_KEYS_PER_SPLIT { return 1; }
    (s / MIN_KEYS_PER_SPLIT).min(MAX_WORKGROUPS / nh.max(1)).max(1)
}

fn groups(n: usize) -> (u32, u32, u32) { (((n as u32) + 63) / 64, 1, 1) }
/// 2D workgroup grid for large launches: a 1D grid caps at 65535 workgroups. Returns the grid plus
/// `row_stride` (threads per grid row = gx·64) so the kernel can reconstruct a flat index.
pub(crate) fn groups2d(n: usize) -> ((u32, u32, u32), u32) {
    let wg = (n as u32).div_ceil(64);
    let gx = wg.min(32768);
    let gy = wg.div_ceil(gx);
    ((gx, gy, 1), gx * 64)
}

// Compile each WGSL kernel's pipeline ONCE and reuse it — recompiling every dispatch (as before)
// dominated runtime for real workloads. Every SOTA runtime caches compiled kernels; this is the
// single biggest per-op overhead removed.
//
// ⚠ This comment used to say the key was "the kernel's &'static str address (stable per kernel);
// assumes one device per thread". BOTH halves are stale and the first one is dangerous: read
// literally it says a heap-allocated shader string is unsafe to pass, because a freed String's
// address can be reused and hand back a pipeline built from different WGSL. `pipeline_for` in fact
// keys on `(device pointer, CONTENT HASH of the wgsl)`, so a generated `String` is fine and
// multiple devices on one thread are fine. A stale comment about a cache key reads exactly like a
// live hazard — this one cost a wrong bug report before anyone read the function it describes.
thread_local! {
    // Pipeline AND its bind-group layout. The layout is cached because `get_bind_group_layout` is
    // not a getter on every backend: on WebGPU it materialises a fresh JS object per call, and
    // `run()` called it once per dispatch — 6303 times per speech encode.
    static PIPELINES: std::cell::RefCell<std::collections::HashMap<(usize, u64), (wgpu::ComputePipeline, std::rc::Rc<wgpu::BindGroupLayout>)>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
    // Autotuner: shape-bucket → measured-fastest GEMM kernel for this device.
    static GEMM_CACHE: std::cell::RefCell<std::collections::HashMap<(u32, u32, u32), Gemm>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}
#[derive(Clone, Copy, PartialEq)]
enum Gemm { Naive, Tiled }
fn gemm_bucket(m: usize, k: usize, n: usize) -> (u32, u32, u32) {
    let b = |x: usize| -> u32 { if x <= 128 { 128 } else if x <= 256 { 256 } else if x <= 512 { 512 } else { 1024 } };
    (b(m), b(k), b(n))
}
fn gemm_choice(m: usize, k: usize, n: usize) -> Gemm {
    GEMM_CACHE.with(|c| c.borrow().get(&gemm_bucket(m, k, n)).copied()).unwrap_or(Gemm::Naive)
}
fn pipeline_for(ctx: &Context, wgsl: &str, label: &str) -> (wgpu::ComputePipeline, std::rc::Rc<wgpu::BindGroupLayout>) {
    // key by (device, content-hash): caches dynamically-generated fusion shaders too, and stays
    // correct across multiple GPUs (a device-A pipeline is never reused on device B).
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    wgsl.hash(&mut h);
    let key = ((&ctx.device as *const wgpu::Device) as usize, h.finish());
    PIPELINES.with(|c| {
        c.borrow_mut().entry(key).or_insert_with(|| {
            let module = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label), source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(wgsl)),
            });
            let p = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label), layout: None, module: &module, entry_point: Some("main"),
                compilation_options: Default::default(), cache: None,
            });
            let bgl = std::rc::Rc::new(p.get_bind_group_layout(0));
            (p, bgl)
        }).clone()
    })
}
thread_local! {
    // Diagnostics: how many dispatches issued, and how many actual queue submits they cost.
    // With batching those diverge — one submit can carry hundreds of dispatches.
    static DISPATCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static SUBMITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    // Times the host stopped to read the device, and how long it stood there.
    static READS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    // ⭐ WHICH kernels, not just how many. A per-token dispatch total says a budget was exceeded; it
    // cannot say WHAT is issuing them, and that is the question when a count regresses. Keyed by the
    // label already passed to `run`, so it costs nothing to maintain and cannot drift from reality.
    // Off unless FERRIC_CENSUS is set — a HashMap insert per dispatch is not free.
    static CENSUS: std::cell::RefCell<std::collections::BTreeMap<String, u64>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
    // When Some, ops record into an ordered SEGMENT LIST instead of executing immediately — the
    // op-DAG's linearized form. Wgsl segments hold a command encoder plus every bind group a
    // recorded pass references (dropping one mid-batch would free a buffer the encoder still
    // points at). External segments hold deferred tensor-unit ops; at flush they run as ONE MTL4
    // command buffer per run with a single completion wait, instead of a full
    // submit/poll/dispatch/wait round-trip per op.
    static BATCH: std::cell::RefCell<Option<Vec<Seg>>> = const { std::cell::RefCell::new(None) };
}

enum Seg {
    /// An encoder, the bind groups its dispatches reference (kept alive until submit), and a
    /// COMPUTE PASS held open across consecutive dispatches.
    ///
    /// ⚠ The open pass is the point. `begin_compute_pass` per dispatch costs ~18 us on Metal (a
    /// fresh `MTLComputeCommandEncoder` each time) — measured in `examples/compute_pass_cost.rs`:
    /// 1000 dispatches take 20.03 ms one-pass-each vs 1.99 ms in a single pass. At the ~6300
    /// dispatches of one speech encode that is ~114 ms, and it is why native ran 2.2x slower than
    /// the SAME kernels in Chrome, which issues the same 6319 dispatches in the same 61 submits.
    ///
    /// ⚠ The pass MUST be dropped before `encoder.finish()`. `flush_batch` does that explicitly;
    /// `forget_lifetime` detaches the borrow so both can live in this struct, and it is then on us
    /// to keep the order right — the compiler no longer checks it.
    Wgsl(wgpu::CommandEncoder, Vec<wgpu::BindGroup>, Option<wgpu::ComputePass<'static>>),
    #[cfg(all(target_os = "macos", not(target_arch = "wasm32")))]
    External(Vec<crate::metal4::ExtOp>),
}

/// One queue submission as [`submit_log`] saw it.
#[derive(Debug, Clone)]
pub struct SubmitTime { pub kernels: Vec<String>, pub ms: f64 }

struct SubmitLog { stop_ms: f64, separate: bool, open: Vec<String>, done: Vec<SubmitTime> }
thread_local! { static SUBMIT_LOG: std::cell::RefCell<Option<SubmitLog>> = const { std::cell::RefCell::new(None) }; }

/// **How long does one submission run?** While on, every submission made by a kernel is waited for, and
/// its time from submit to done kept with the names of the kernels in it.
///
/// A graphics driver kills a submission that runs too long, whatever it was doing: amdgpu's limit is
/// 2,000 ms on Linux 7.0 (`modinfo amdgpu`, `lockup_timeout`), after which it resets the ring and every
/// buffer the job was to write reads back as zeros. So this must be asked with small inputs first, and
/// a submission past `stop_ms` ends the process at once, before a longer one is tried. `separate` gives
/// every dispatch its own submission, batched or not, to see which kernel it is.
pub fn submit_log(stop_ms: f64, separate: bool) {
    SUBMIT_LOG.with(|l| *l.borrow_mut() = Some(SubmitLog { stop_ms, separate, open: Vec::new(), done: Vec::new() }));
}
/// The submissions since the last call (or since [`submit_log`]); the log goes on.
pub fn submit_log_take() -> Vec<SubmitTime> {
    SUBMIT_LOG.with(|l| l.borrow_mut().as_mut().map(|l| std::mem::take(&mut l.done)).unwrap_or_default())
}
fn submit_separately() -> bool { SUBMIT_LOG.with(|l| l.borrow().as_ref().is_some_and(|l| l.separate)) }

/// **Device time by kernel**, on the device's own clock: every dispatch is given a pass of its own with a
/// timestamp at both ends, and the results are read after each submission. For measuring only: the passes and
/// the reads cost time of their own (which the device's clock does not see), so a run is timed without it.
/// Needs `FERRIC_GPUPROF=1` when the context is made, and an adapter with timestamp queries.
struct GpuProf { set: wgpu::QuerySet, open: Vec<String>, last_end: u64, by: std::collections::BTreeMap<String, (u64, f64)> }
const GPU_PROF_MAX: u32 = 2048;
thread_local! { static GPU_PROF: std::cell::RefCell<Option<GpuProf>> = const { std::cell::RefCell::new(None) }; }

/// Start measuring (or start again from nothing). `false`: this device cannot.
pub fn gpu_prof_start(ctx: &Context) -> bool {
    if !ctx.timestamps { return false; }
    let set = ctx.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("gpuprof"), ty: wgpu::QueryType::Timestamp, count: 2 * GPU_PROF_MAX });
    GPU_PROF.with(|g| *g.borrow_mut() = Some(GpuProf { set, open: Vec::new(), last_end: 0, by: Default::default() }));
    true
}
/// Stop, and return (kernel, dispatches, milliseconds) by falling time.
pub fn gpu_prof_take() -> Vec<(String, u64, f64)> {
    let Some(p) = GPU_PROF.with(|g| g.borrow_mut().take()) else { return Vec::new() };
    let mut v: Vec<_> = p.by.into_iter().map(|(k, (n, ms))| (k, n, ms)).collect();
    v.sort_by(|a, b| b.2.total_cmp(&a.2));
    v
}
/// The pair of queries for the next dispatch, when measuring.
fn gpu_prof_slot(label: &str) -> Option<(wgpu::QuerySet, u32)> {
    GPU_PROF.with(|g| g.borrow_mut().as_mut().filter(|g| g.open.len() < GPU_PROF_MAX as usize).map(|g| { g.open.push(label.to_string()); (g.set.clone(), 2 * (g.open.len() as u32 - 1)) }))
}
fn gpu_prof_collect(ctx: &Context) {
    let Some((set, n)) = GPU_PROF.with(|g| g.borrow().as_ref().filter(|g| !g.open.is_empty()).map(|g| (g.set.clone(), 2 * g.open.len() as u32))) else { return };
    let bytes = n as u64 * 8;
    let mk = |usage| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("gpuprof"), size: bytes, usage, mapped_at_creation: false });
    let (ticks, host) = (mk(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC), mk(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.resolve_query_set(&set, 0..n, &ticks, 0);
    enc.copy_buffer_to_buffer(&ticks, 0, &host, 0, bytes);
    ctx.queue.submit([enc.finish()]);
    host.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    let v: Vec<u64> = bytemuck::cast_slice(&host.slice(..).get_mapped_range().unwrap()).to_vec();
    GPU_PROF.with(|g| {
        let mut g = g.borrow_mut();
        let g = g.as_mut().expect("checked above");
        for (label, t) in std::mem::take(&mut g.open).into_iter().zip(v.as_chunks::<2>().0) {
            // A pass may be stamped as begun while the one before it still runs.
            let ms = t[1].saturating_sub(t[0].max(g.last_end)) as f64 * ctx.timestamp_period as f64 / 1e6;
            g.last_end = g.last_end.max(t[1]);
            let e = g.by.entry(label).or_default();
            *e = (e.0 + 1, e.1 + ms);
        }
    });
}

/// Every kernel submission goes through here.
fn submit(ctx: &Context, enc: wgpu::CommandEncoder) {
    submit_plain(ctx, enc);
    if ctx.timestamps { gpu_prof_collect(ctx); }
}
fn submit_plain(ctx: &Context, enc: wgpu::CommandEncoder) {
    let buf = enc.finish();
    if !SUBMIT_LOG.with(|l| l.borrow().is_some()) {
        ctx.queue.submit([buf]);
        SUBMITS.with(|c| c.set(c.get() + 1));
        return;
    }
    let t = profclock::now();
    ctx.queue.submit([buf]);
    SUBMITS.with(|c| c.set(c.get() + 1));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    let ms = profclock::elapsed_ns(&t) as f64 / 1e6;
    SUBMIT_LOG.with(|l| {
        let mut l = l.borrow_mut();
        let l = l.as_mut().expect("checked above");
        let kernels = std::mem::take(&mut l.open);
        if ms > l.stop_ms {
            eprintln!("STOP: one submission took {ms:.0} ms (allowed here: {:.0}): {}", l.stop_ms, kernels.join(" "));
            std::process::exit(4);
        }
        l.done.push(SubmitTime { kernels, ms });
    });
}

/// (dispatches, submits) issued so far on this thread.
pub fn op_counters() -> (u64, u64) { (DISPATCHES.with(|c| c.get()), SUBMITS.with(|c| c.get())) }
/// (times the host read the device, nanoseconds it waited there) since the last [`reset_op_counters`].
pub fn read_counters() -> (u64, u64) { READS.with(|c| c.get()) }
/// Dispatches issued per kernel LABEL since the last reset. Empty unless `FERRIC_CENSUS` is set.
/// Answers "which kernel is issuing these?", which a total cannot.
pub fn op_census() -> Vec<(String, u64)> {
    CENSUS.with(|c| c.borrow().iter().map(|(k, v)| (k.clone(), *v)).collect())
}
pub fn reset_op_census() { CENSUS.with(|c| c.borrow_mut().clear()); }
/// Count one dispatch of `label` in the census — for kernels that bypass [`run`].
#[allow(dead_code)]
pub(crate) fn census_bump(label: &str) { CENSUS.with(|c| *c.borrow_mut().entry(label.to_string()).or_insert(0) += 1); }
pub fn reset_op_counters() { DISPATCHES.with(|c| c.set(0)); SUBMITS.with(|c| c.set(0)); READS.with(|c| c.set((0, 0))); }

/// Every backend caps workgroups-per-dimension; WebGPU's floor is 65,535 and wgpu enforces it.
///
/// Exceeding it is not a slowdown — the driver rejects the dispatch. A per-element kernel over a large
/// matrix hits this quickly: a one-pass 1024-token prefill on a 14-head model already asks for 155,648
/// groups in x. The proper fix is to fold the excess into y and have the shader linearise via
/// `num_workgroups`, which is a change to every shader; until then this turns an opaque validation error
/// into one that names the kernel and says what to do.
const MAX_WORKGROUPS_PER_DIM: u32 = 65_535;

thread_local! {
    /// Host-side cost breakdown in nanoseconds: (pipeline lookup, bind group, encode, buffer creation).
    pub(crate) static HOST_NS: std::cell::Cell<(u64, u64, u64, u64)> = const { std::cell::Cell::new((0, 0, 0, 0)) };
}
/// (pipeline_ns, bindgroup_ns, encode_ns, bufcreate_ns) since the last reset.
pub fn host_ns() -> (u64, u64, u64, u64) { HOST_NS.with(|c| c.get()) }
pub fn reset_host_ns() { HOST_NS.with(|c| c.set((0, 0, 0, 0))); }

/// Whether consecutive batched dispatches share one compute pass. On by default — it is worth
/// 1.6x on a speech encode (629 -> 392 ms) because `begin_compute_pass` costs ~18 us on Metal.
/// `FERRIC_NO_PASS_REUSE=1` restores the old behaviour.
fn pass_reuse() -> bool {
    #[cfg(target_arch = "wasm32")]
    { true }   // no env on wasm; an env-var flag there silently pins to one arm
    #[cfg(not(target_arch = "wasm32"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("FERRIC_NO_PASS_REUSE").is_err())
    }
}

fn add_ns(slot: usize, ns: u64) {
    HOST_NS.with(|c| { let mut v = c.get();
        match slot { 0 => v.0 += ns, 1 => v.1 += ns, 2 => v.2 += ns, _ => v.3 += ns }; c.set(v); });
}

fn run(ctx: &Context, wgsl: &str, label: &str, binds: &[&wgpu::Buffer], g: (u32, u32, u32)) {
    assert!(
        g.0 <= MAX_WORKGROUPS_PER_DIM && g.1 <= MAX_WORKGROUPS_PER_DIM && g.2 <= MAX_WORKGROUPS_PER_DIM,
        "kernel '{label}' asked for {:?} workgroups; the per-dimension limit is {MAX_WORKGROUPS_PER_DIM}. \
         This is a hard driver limit on every fabric, not a memory-pressure slowdown. Either process the \
         input in chunks (see nn::chunked_attention and examples/chunked_prefill.rs) or fold the excess \
         into the y dimension and linearise in the shader via num_workgroups.",
        g
    );
    if std::env::var("FERRIC_CENSUS").is_ok() {
        CENSUS.with(|c| *c.borrow_mut().entry(label.to_string()).or_insert(0) += 1);
    }
    // A gather only lines an input up for the kernel the estimate is for.
    let macs = if label == "gather" { 0 } else { WORK.take() };
    if macs > 0 && let Some(budget) = submission_budget_ms(ctx) {
        let cost = estimated_ms(label, macs);
        if cost > budget && run_in_pieces(ctx, wgsl, label, binds, g, cost, budget) { return; }
        charge(ctx, cost, budget);
    }
    let _t = profclock::now();
    let (pipe, bgl) = pipeline_for(ctx, wgsl, label);
    add_ns(0, profclock::elapsed_ns(&_t));
    record_dispatch(ctx, label, &pipe, &bgl, binds, g);
}

// ---- no submission runs long enough for a driver to kill it ----
//
// A graphics driver resets the ring under a submission that runs past its limit: 2,000 ms on amdgpu
// (Linux 7.0). The job's outputs then read back as zeros, everything else on that GPU suffers, and
// another program's job in the meantime makes ours take longer still. Ferric met it twice on a Radeon
// 8060S: a LM head over every row of a 30-token prompt, and over 131 rows, one dispatch each.
//
// So the kernels whose work grows with the prompt say how many multiply-adds they are about to do
// (`work`), and outside Metal no submission is given more than about `BUDGET_MS` of them: a dispatch
// larger than that is run in pieces, and an open batch is submitted before it grows past it.
//
// The pieces are ranges of the SAME workgroup grid, with the range's start added to the workgroup id, so
// every output is computed by the same instructions from the same inputs as before: bit-identical, with
// nothing copied. (WebGPU has no way to start a dispatch elsewhere than at 0.)

thread_local! {
    /// Multiply-adds of the next kernel, as its caller counted them.
    static WORK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Estimated milliseconds already in the open batch.
    static BATCH_MS: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
}

/// The next kernel this thread runs does `macs` multiply-adds.
pub(crate) fn work(macs: usize) { WORK.set(macs as u64); }

/// Estimated milliseconds one submission may hold. The estimate is a slow device's (see
/// [`estimated_ms`]) and the smallest limit known is 2,000 ms.
const BUDGET_MS: f64 = 100.0;

/// `None` where submissions are not bounded: Metal, whose limit is long and whose kernels were measured
/// without this, and the browser. `FERRIC_SUBMIT_MS=<ms>` sets the budget anywhere, 0 turns it off.
fn submission_budget_ms(ctx: &Context) -> Option<f64> {
    if let Some(b) = SUBMIT_BUDGET.get() { return Some(b).filter(|b| *b > 0.0); }
    #[cfg(not(target_arch = "wasm32"))]
    {
        static ASKED: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
        if let Some(b) = *ASKED.get_or_init(|| std::env::var("FERRIC_SUBMIT_MS").ok().and_then(|v| v.parse().ok())) {
            return Some(b).filter(|b| *b > 0.0);
        }
    }
    (!matches!(ctx.backend, wgpu::Backend::Metal | wgpu::Backend::BrowserWebGpu)).then_some(BUDGET_MS)
}
thread_local! { static SUBMIT_BUDGET: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) }; }
/// Set this thread's budget (0: unbounded), or give it back to the default: for tests and measurements.
pub fn set_submission_budget_ms(ms: Option<f64>) { SUBMIT_BUDGET.set(ms); }

/// What a kernel takes on a slow device, in milliseconds. The rates are at or under the lowest ones seen
/// on a Radeon 8060S (RADV, Mesa 26.2.4) on 26 December 2026, by `examples/submit_rates.rs` and by
/// ferric-llama's `examples/submit_times.rs` on three real models. On that card a kernel that gives each of
/// 64 lanes its own weight row to stream falls far behind, the more so the larger the weight: Q8_0 does
/// 460 G multiply-adds a second with the `splitk` kernel and 3 with `flat`; Q6_K `flat` does 6.8 on a
/// 32,768 x 2,048 matrix and 1.5 on a 248,320 x 5,120 head. So every `flat` kernel is taken at the slowest
/// one's rate, Q2_0 excepted (26 on a real 27B). In G/s: 16-bit flat 1.4, matmul_bt 1.5, NVFP4 1.9, IQ4
/// 6.4, MXFP4 6.5 (small matrix only), K-quants splitk 9.4, fused SwiGLU 18.8, attention 25, delta net 36,
/// plain matmul 200. A guess too low costs a few more submissions; one too high is what this exists to
/// prevent.
fn estimated_ms(label: &str, macs: u64) -> f64 {
    let g_per_s = if label == "matmul_q2_0_flat" { 10.0 }
        else if label.contains("_flat") || label.starts_with("matmul_bt") || label.contains("nvfp4") || label.contains("mxfp4") { 1.4 }
        else if label.contains("_iq4_") { 5.0 }
        else if label.starts_with("matmul") { 8.0 }
        else { 20.0 };
    macs as f64 / (g_per_s * 1e6)
}

/// Count `ms` against the open batch, and submit what it holds first if together they are too much.
fn charge(ctx: &Context, ms: f64, budget: f64) {
    if !BATCH.with(|b| b.borrow().is_some()) { return; }
    let held = BATCH_MS.get();
    if held > 0.0 && held + ms > budget {
        let segs = BATCH.with(|b| b.borrow_mut().replace(Vec::new())).expect("checked above");
        submit_segments(ctx, segs);
        BATCH_MS.set(ms);
    } else {
        BATCH_MS.set(held + ms);
    }
}

/// `wgsl` with `piece_base` (a uniform at binding `at`) added to its workgroup id, or `None` for a kernel
/// this cannot be done to by its text: one that asks how many workgroups there are, or for neither id.
fn with_base(wgsl: &str, at: usize) -> Option<String> {
    if wgsl.contains("num_workgroups") { return None; }
    let main = wgsl.find("fn main(")?;
    let open = main + wgsl[main..].find('{')?;
    let size: Vec<&str> = {
        let w = wgsl[..main].rfind("@workgroup_size(")? + "@workgroup_size(".len();
        wgsl[w..w + wgsl[w..].find(')')?].split(',').map(str::trim).collect()
    };
    let axis = |i: usize| size.get(i).copied().unwrap_or("1");
    let (mut head, mut lets) = (wgsl[main..open].to_string(), String::new());
    for (what, scale) in [("@builtin(global_invocation_id) ", format!(" * vec3<u32>({}, {}, {})", axis(0), axis(1), axis(2))), ("@builtin(workgroup_id) ", String::new())] {
        let Some(i) = head.find(what).map(|i| i + what.len()) else { continue };
        let name = head[i..i + head[i..].find(':')?].trim().to_string();
        head.replace_range(i..i + name.len(), &format!("{name}_in_piece"));
        lets.push_str(&format!(" let {name} = {name}_in_piece + piece_base.xyz{scale};"));
    }
    if lets.is_empty() { return None; }
    Some(format!("{}{head}{{{lets}{}\n@group(0) @binding({at}) var<uniform> piece_base: vec4<u32>;\n", &wgsl[..main], &wgsl[open + 1..]))
}

/// Run one dispatch as several, each a range of its grid along the longest axis. `false`: not possible,
/// nothing was run.
fn run_in_pieces(ctx: &Context, wgsl: &str, label: &str, binds: &[&wgpu::Buffer], g: (u32, u32, u32), cost: f64, budget: f64) -> bool {
    let Some(src) = with_base(wgsl, binds.len()) else { return false };
    let g = [g.0, g.1, g.2];
    let axis = (0..3).max_by_key(|&i| (g[i], std::cmp::Reverse(i))).expect("three axes");
    let pieces = ((cost / budget).ceil() as u32).clamp(1, g[axis]);
    let (pipe, bgl) = pipeline_for(ctx, &src, label);
    let step = g[axis].div_ceil(pieces);
    for from in (0..g[axis]).step_by(step as usize) {
        let mut size = g;
        size[axis] = step.min(g[axis] - from);
        let mut base = [0u32; 4];
        base[axis] = from;
        charge(ctx, cost * size[axis] as f64 / g[axis] as f64, budget);
        let base = unibuf(ctx, &base);
        let mut all = binds.to_vec();
        all.push(&base);
        record_dispatch(ctx, label, &pipe, &bgl, &all, (size[0], size[1], size[2]));
    }
    true
}

/// Bind `binds` (as bindings 0..n of group 0) and dispatch `pipe` — into the open batch's compute
/// pass when batching, else as its own submit. Shared by [`run`] (WGSL) and the passthrough-MSL
/// native kernels ([`native_qgemm`]), so a native kernel is ordered, batched and kept alive exactly
/// like every portable one: same encoder, same pass, same submit.
pub(crate) fn record_dispatch(ctx: &Context, label: &str, pipe: &wgpu::ComputePipeline, bgl: &wgpu::BindGroupLayout,
                              binds: &[&wgpu::Buffer], g: (u32, u32, u32)) {
    let _t = profclock::now();
    let entries: Vec<wgpu::BindGroupEntry> = binds.iter().enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label), layout: bgl, entries: &entries,
    });
    add_ns(1, profclock::elapsed_ns(&_t));
    record_bound(ctx, label, pipe, bg, g);
}

/// Dispatch a bound pipeline: into the open batch's compute pass when batching, else as its own submit.
pub(crate) fn record_bound(ctx: &Context, label: &str, pipe: &wgpu::ComputePipeline, bg: wgpu::BindGroup, g: (u32, u32, u32)) {
    DISPATCHES.with(|c| c.set(c.get() + 1));
    SUBMIT_LOG.with(|l| if let Some(l) = l.borrow_mut().as_mut() { l.open.push(label.to_string()); });
    // Kernel-name tracing, cached: this sits on the hot path (hundreds of dispatches per token), so the
    // env lookup happens once rather than per dispatch. Worth keeping — tracing labels is what showed the
    // per-token cost was 3 `gather` copies per layer rather than the attention everyone assumes.
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *TRACE.get_or_init(|| std::env::var_os("FERRIC_TRACE_KERNELS").is_some()) {
        eprintln!("KERNEL\t{label}");
    }
    let slot = if ctx.timestamps { gpu_prof_slot(label) } else { None };
    let stamps = slot.as_ref().map(|(set, i)| wgpu::ComputePassTimestampWrites {
        query_set: set, beginning_of_pass_write_index: Some(*i), end_of_pass_write_index: Some(*i + 1) });
    // Record into an ALREADY-OPEN pass when batching, opening one only if the segment has none.
    // Pipeline and bind group are set per dispatch because consecutive ops differ in both; only the
    // pass boundary is amortised.
    let record_into = |slot: &mut Option<wgpu::ComputePass<'static>>,
                       enc: &mut wgpu::CommandEncoder, bg: &wgpu::BindGroup| {
        let _t = profclock::now();
        if stamps.is_some() { drop(slot.take()); }
        if slot.is_none() {
            *slot = Some(enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("batch"), timestamp_writes: stamps.clone() }).forget_lifetime());
        }
        {
            let pass = slot.as_mut().expect("just opened");
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(g.0, g.1, g.2);
        }
        // Escape hatch AND measurement arm: closing the pass after every dispatch reproduces the old
        // one-pass-per-dispatch behaviour exactly, so the change can be re-measured, or switched off
        // if the hand-maintained drop-order invariant ever misbehaves on a fabric.
        //
        // ⚠ `pass_reuse()` is a `OnceLock` read, so this canNOT be flipped mid-process — the two
        // arms are separate launches. That is the weaker comparison, and comparing launches on a
        // contended machine is what produced two wrong conclusions in the work that added this.
        // Re-measure both arms back to back on a quiet machine before quoting a ratio.
        if !pass_reuse() || stamps.is_some() { drop(slot.take()); }
        add_ns(2, profclock::elapsed_ns(&_t));
    };
    // Unbatched: one pass for the single dispatch, as before.
    let record = |enc: &mut wgpu::CommandEncoder, bg: &wgpu::BindGroup| {
        let _t = profclock::now();
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: stamps.clone() });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(g.0, g.1, g.2);
        drop(pass);
        add_ns(2, profclock::elapsed_ns(&_t));
    };
    // If a batch is open, append to its current (or a fresh) Wgsl segment and defer the submit;
    // otherwise submit this op alone. `bg` comes back out when unbatched.
    let bg = BATCH.with(|b| {
        let mut b = b.borrow_mut();
        if let Some(segs) = b.as_mut() {
            if !matches!(segs.last_mut(), Some(Seg::Wgsl(..))) {
                segs.push(Seg::Wgsl(ctx.device.create_command_encoder(&Default::default()), Vec::new(), None));
            }
            #[allow(irrefutable_let_patterns)] // `Seg` has a second variant on macOS only
            let Some(Seg::Wgsl(enc, keep, pass)) = segs.last_mut() else { unreachable!() };
            record_into(pass, enc, &bg);
            keep.push(bg);
            None
        } else {
            Some(bg)
        }
    });
    if let Some(bg) = bg {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        record(&mut enc, &bg);
        submit(ctx, enc);
    }
}

/// Batch every dispatch issued inside `f` into a single command submission. Ops still run in issue
/// order (compute passes on one queue execute serially), so results are identical — this only
/// removes the per-op encoder+submit overhead, which dominates when a forward pass issues hundreds
/// of small kernels. Buffers read inside `f` (`to_vec`) flush the batch first, so reads stay correct.
/// Flush (and end) any open thread-local [`batch`] — paths that hand work to an EXTERNAL queue
/// (the Metal-4 tensor units, the ANE) or read results back must see all prior compute, and a
/// `queue.submit([])` does NOT include an open batch's recorded-but-unsubmitted dispatches. Ops
/// recorded after this fall back to per-op submits: correctness over batching.
pub(crate) fn flush_batch(ctx: &Context) {
    let Some(segs) = BATCH.with(|b| b.borrow_mut().take()) else { return };
    BATCH_MS.set(0.0);
    submit_segments(ctx, segs);
}

/// Submit what an open [`batch`] holds so far and leave it open.
pub(crate) fn submit_open(ctx: &Context) {
    let Some(segs) = BATCH.with(|b| b.borrow_mut().as_mut().map(std::mem::take)) else { return };
    BATCH_MS.set(0.0);
    submit_segments(ctx, segs);
}

fn submit_segments(ctx: &Context, segs: Vec<Seg>) {
    for seg in segs {
        match seg {
            Seg::Wgsl(enc, _keep, pass) => {
                // ⚠ ORDER. The pass borrows the encoder's recording state; `forget_lifetime` hid
                // that from the compiler, so dropping it first is now a hand-maintained invariant.
                drop(pass);
                submit(ctx, enc);
            }
            #[cfg(all(target_os = "macos", not(target_arch = "wasm32")))]
            Seg::External(ops) => {
                // prior wgpu segments — AND pending staged uploads, which only flush on a submit
                // (the submit-then-poll contract) — must LAND before the external queue reads
                ctx.queue.submit([]);
                device_sync(ctx);
                if let Some(g) = crate::metal4::resident_for(ctx) {
                    g.run_resident_many(&ops);
                }
            }
        }
    }
}

pub fn batch<R>(ctx: &Arc<Context>, f: impl FnOnce() -> R) -> R {
    if submit_separately() { return f(); }
    if PASS.get().is_some() { return batch_of_pass(ctx, f); }
    // Re-entrant safe: an inner batch() just joins the outer one.
    let outermost = BATCH.with(|b| {
        if b.borrow().is_some() { false } else {
            *b.borrow_mut() = Some(Vec::new());
            BATCH_MS.set(0.0);
            true
        }
    });
    let r = f();
    if outermost {
        flush_batch(ctx);
    }
    r
}
/// As [`batch`], and a read inside `f` does not end it: what was recorded is submitted, the value read,
/// and recording goes on into the next submission. For a whole forward pass that has to look at a few
/// numbers on the way: as many submissions as reads, plus one. (A plain [`batch`] leaves everything after
/// its first read one submission a kernel.)
pub fn batch_through<R>(ctx: &Arc<Context>, f: impl FnOnce() -> R) -> R {
    let before = REOPEN.replace(true);
    let r = batch(ctx, f);
    REOPEN.set(before);
    r
}
thread_local! { static REOPEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

/// Metal, whose kernels and submissions were chosen by measurement there, and the browser, which shares them: what was
/// done for other devices since is not for these.
pub fn as_measured_on_metal(ctx: &Context) -> bool { matches!(ctx.backend, wgpu::Backend::Metal | wgpu::Backend::BrowserWebGpu) }

/// **A whole forward pass in a few submissions**, whatever its layers do: inside `f` a [`batch`] ends without being
/// submitted, and what has gathered goes out after the first of them, then after two more, four more, and so on up to 32. So the
/// device starts at once and stays ahead of the host. A submission costs the host about a millisecond where a model is large
/// (a Radeon 8060S with a 27B: 66 of the 160 ms a token took); the budget that keeps submissions short stands as it is.
///
/// Off Metal only, where a pass was one submission a layer and stays so, and not under a memory bound ([`bound::set`]), which
/// has its own say in what goes out when. For a model that keeps its weights, and whose passes write no buffer from the
/// host that work already recorded reads.
pub fn pass<R>(ctx: &Arc<Context>, f: impl FnOnce() -> R) -> R {
    #[cfg(not(target_arch = "wasm32"))]
    if bound::on() { return f(); }
    if as_measured_on_metal(ctx) || submit_separately() || BATCH.with(|b| b.borrow().is_some()) { return f(); }
    PASS.set(Some((0, 1)));
    let before = REOPEN.replace(true);
    let r = f();
    REOPEN.set(before);
    PASS.set(None);
    flush_batch(ctx);
    r
}
thread_local! {
    /// Inside [`pass`]: batches ended since the last submission, and how many bring on the next one.
    static PASS: std::cell::Cell<Option<(u32, u32)>> = const { std::cell::Cell::new(None) };
}
fn batch_of_pass<R>(ctx: &Arc<Context>, f: impl FnOnce() -> R) -> R {
    // Nothing is open at the start of the pass, nor after something in it ended the batch to hand work out itself.
    BATCH.with(|b| { b.borrow_mut().get_or_insert_with(|| { BATCH_MS.set(0.0); Vec::new() }); });
    let r = f();
    if let Some((ended, next)) = PASS.get() {
        if ended + 1 < next { PASS.set(Some((ended + 1, next))); } else { submit_open(ctx); PASS.set(Some((0, (2 * next).min(32)))); }
    }
    r
}

async fn readback(ctx: &Context, buf: &wgpu::Buffer, n: usize) -> Vec<f32> {
    // A read must see all prior compute, so flush any open batch first — otherwise the copy below
    // would be submitted ahead of the deferred dispatches and read stale data.
    let open = REOPEN.get() && BATCH.with(|b| b.borrow().is_some());
    flush_batch(ctx);
    if open { BATCH.with(|b| *b.borrow_mut() = Some(Vec::new())); }
    let bytes = (n * 4) as u64;
    // The staging buffer and the host's copy of it.
    fresh_bytes(ctx, n * 8);
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging"), size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(buf, 0, &staging, 0, bytes);
    ctx.queue.submit([enc.finish()]);
    let (tx, rx) = flume::bounded(1);
    staging.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
    let t = profclock::now();
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv_async().await.unwrap().unwrap();
    READS.with(|c| { let (n, ns) = c.get(); c.set((n + 1, ns + profclock::elapsed_ns(&t))); });
    let data = staging.slice(..).get_mapped_range().unwrap();
    let out = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    staging.unmap();
    drop(staging);
    #[cfg(not(target_arch = "wasm32"))]
    bound::idle();
    out
}

/// The first `n` f32s of `buf` in the middle of a pass, which goes on in the batch that is open: for a few numbers the
/// host needs many times a pass. The copy is the last command of what was recorded so far, not a submission of its
/// own, into `to` (`MAP_READ`, the caller's to keep); and the host asks for up to `spin` whether it is there before it goes to
/// sleep, since waking up takes about as long as the device needs for a block of a model.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn read_between(ctx: &Context, buf: &wgpu::Buffer, n: usize, to: &wgpu::Buffer, spin: std::time::Duration) -> Vec<f32> {
    let bytes = (n * 4) as u64;
    let mut segs = BATCH.with(|b| b.borrow_mut().as_mut().map(std::mem::take)).unwrap_or_default();
    BATCH_MS.set(0.0);
    if !matches!(segs.last(), Some(Seg::Wgsl(..))) { segs.push(Seg::Wgsl(ctx.device.create_command_encoder(&Default::default()), Vec::new(), None)); }
    #[allow(irrefutable_let_patterns)] // `Seg` has a second variant on macOS only
    if let Some(Seg::Wgsl(enc, _, pass)) = segs.last_mut() {
        drop(pass.take()); // before the encoder is used: see `submit_segments`
        enc.copy_buffer_to_buffer(buf, 0, to, 0, bytes);
    }
    submit_segments(ctx, segs);
    let t = profclock::now();
    let (tx, rx) = flume::bounded(1);
    to.slice(..bytes).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
    let mapped = loop {
        let _ = ctx.device.poll(wgpu::PollType::Poll);
        if let Ok(r) = rx.try_recv() { break r; }
        if t.elapsed() > spin { let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely()); break rx.recv().expect("mapped or lost"); }
        std::hint::spin_loop();
    };
    mapped.expect("map for reading");
    READS.with(|c| { let (n, ns) = c.get(); c.set((n + 1, ns + profclock::elapsed_ns(&t))); });
    let out = bytemuck::cast_slice(&to.slice(..bytes).get_mapped_range().expect("mapped")).to_vec();
    to.unmap();
    bound::idle();
    out
}

// ---------- general kernels ----------
// row-major decode of a linear output index into per-input strided offsets.
const CAT_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        a: array<f32>;
@group(0) @binding(1) var<storage,read>        b: array<f32>;
@group(0) @binding(2) var<storage,read_write>  out: array<f32>;
@group(0) @binding(3) var<storage,read>        info: array<u32>; // rank,dim,n,offA,offB,aDim,shape[r],aStr[r],bStr[r],row_stride
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rank = info[0]; let dim = info[1]; let n = info[2]; let aDim = info[5];
    let i = gid.x + gid.y * info[6u + 3u * rank];   // 2D grid: n can exceed 4.19M
    if (i >= n) { return; }
    // decompose i over the OUTPUT shape, then route each thread to whichever side owns its slot
    var rem = i; var from_a = true; var idx_at_dim: u32 = 0u;
    var coord = array<u32, 8>();
    for (var dd: u32 = 0u; dd < rank; dd = dd + 1u) {
        let d = rank - 1u - dd;
        let sz = info[6u + d];
        coord[d] = rem % sz; rem = rem / sz;
    }
    idx_at_dim = coord[dim];
    from_a = idx_at_dim < aDim;
    if (!from_a) { coord[dim] = idx_at_dim - aDim; }
    let stride_base = select(6u + 2u * rank, 6u + rank, from_a);
    var src = select(info[4], info[3], from_a);
    for (var d: u32 = 0u; d < rank; d = d + 1u) { src = src + coord[d] * info[stride_base + d]; }
    out[i] = select(b[src], a[src], from_a);
}
"#;

const BINARY_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        a: array<f32>;
@group(0) @binding(1) var<storage,read>        b: array<f32>;
@group(0) @binding(2) var<storage,read_write>  out: array<f32>;
@group(0) @binding(3) var<storage,read>        info: array<u32>; // rank,op,n,offA,offB,shape[r],aStr[r],bStr[r]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rank = info[0]; let op = info[1]; let n = info[2];
    let i = gid.x + gid.y * info[5u + 3u * rank];   // 2D grid: n can exceed 4.19M
    if (i >= n) { return; }
    var ia = info[3]; var ib = info[4]; var rem = i;
    for (var dd: u32 = 0u; dd < rank; dd = dd + 1u) {
        let d = rank - 1u - dd;
        let sz = info[5u + d];
        let idx = rem % sz; rem = rem / sz;
        ia = ia + idx * info[5u + rank + d];
        ib = ib + idx * info[5u + 2u * rank + d];
    }
    let x = a[ia]; let y = b[ib];
    var r: f32 = 0.0;
    switch (op) {
        case 0u: { r = x + y; }
        case 1u: { r = x - y; }
        case 2u: { r = x * y; }
        case 3u: { r = x / y; }
        case 4u: { r = max(x, y); }
        default: { r = x + y; }
    }
    out[i] = r;
}
"#;

const UNARY_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;
@group(0) @binding(1) var<storage,read_write>  out: array<f32>;
@group(0) @binding(2) var<storage,read>        info: array<u32>; // op, n, row_stride
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * info[2]; if (i >= info[1]) { return; }
    let v = x[i]; var r: f32 = v;
    switch (info[0]) {
        case 0u: { r = exp(v); }
        case 1u: { r = -v; }
        case 2u: { r = max(v, 0.0); }
        case 3u: { r = sqrt(v); }
        case 4u: { if (v > 0.0) { r = 1.0; } else { r = 0.0; } }
        case 5u: { r = abs(v); }
        case 6u: { r = 1.0 / (1.0 + exp(-v)); }
        case 7u: { r = v / (1.0 + exp(-v)); }
        case 8u: {
            let t = 1.0 / (1.0 + 0.3275911 * abs(v * 0.7071067811865476));
            let e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-(v * 0.7071067811865476) * (v * 0.7071067811865476));
            let erf = select(-e, e, v >= 0.0);
            r = 0.5 * v * (1.0 + erf);
        }
        case 9u: { r = log(v); }
        case 10u: { let z = max(v, 0.0); r = z * z; } // ReLU² (BitNet FFN)
        case 11u: { r = max(v, 0.0) + log(1.0 + exp(-abs(v))); } // softplus (stable)
        case 12u: { let a = 0.7978845608028654 * (v + 0.044715 * v * v * v); r = 0.5 * v * (1.0 + tanh(clamp(a, -15.0, 15.0))); } // gelu (tanh approx — Gemma/GPT-2); clamp: tanh saturates by ±15 and its exp form overflows f32 past ~44
        case 13u: { r = tanh(clamp(v, -15.0, 15.0)); } // tanh (clamped — WGSL tanh's exp form overflows f32 past ~44); used for Gemma-2 logit softcapping c·tanh(x/c)
        case 14u: { r = sin(v); }
        case 15u: { r = cos(v); }
        default: { r = v; }
    }
    out[i] = r;
}
"#;

const REL_SHIFT_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;    // [t, 2t-1]
@group(0) @binding(1) var<storage,read_write>  out: array<f32>;  // [t, t]
@group(0) @binding(2) var<storage,read>        info: array<u32>; // t, np, row_stride
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * info[2]; let t = info[0]; let np = info[1];
    if (i >= t * t) { return; }
    let r = i / t; let c = i % t;
    // (t-1) - r + c is in [0, 2t-2] for r,c in [0,t), so it never leaves the row.
    out[i] = x[r * np + (t - 1u - r + c)];
}
"#;

const GATHER_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;
@group(0) @binding(1) var<storage,read_write>  out: array<f32>;
@group(0) @binding(2) var<storage,read>        info: array<u32>; // rank,n,offset,row_stride,shape[r],strides[r]
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * info[3]; let rank = info[0]; let n = info[1]; // 2D grid: n can exceed 4.19M
    if (i >= n) { return; }
    var src = info[2]; var rem = i;
    for (var dd: u32 = 0u; dd < rank; dd = dd + 1u) {
        let d = rank - 1u - dd;
        let sz = info[4u + d];
        let idx = rem % sz; rem = rem / sz;
        src = src + idx * info[4u + rank + d];
    }
    out[i] = x[src];
}
"#;

// One stage of a large-axis reduction: [outer, red] → [outer, nchunk], thread c of each outer row
// accumulating the grid-stride slice {c, c+nchunk, c+2·nchunk, …} (coalesced across threads). The
// driver loops stages until red is small, then the plain kernel finishes. Without this, a scalar
// sum over N elements ran on ONE thread — 40–170 ms per training step at MLP sizes.
const REDUCE_STAGE_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;   // [outer, red] contiguous
@group(0) @binding(1) var<storage,read_write>  out: array<f32>; // [outer, nchunk]
@group(0) @binding(2) var<storage,read>        info: array<u32>; // outer, red, nchunk, op
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; let outer = info[0]; let red = info[1]; let nchunk = info[2]; let op = info[3];
    if (i >= outer * nchunk) { return; }
    let o = i / nchunk; let c = i % nchunk;
    let base = o * red;
    var acc = x[base + c]; // c < red always (nchunk <= red)
    if (op == 1u) {
        for (var j = c + nchunk; j < red; j = j + nchunk) { acc = max(acc, x[base + j]); }
    } else {
        for (var j = c + nchunk; j < red; j = j + nchunk) { acc = acc + x[base + j]; }
    }
    out[i] = acc;
}
"#;

const REDUCE_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;   // [outer, red] contiguous
@group(0) @binding(1) var<storage,read_write>  out: array<f32>; // [outer]
@group(0) @binding(2) var<storage,read>        info: array<u32>; // outer, red, op(0=sum,1=max)
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; let outer = info[0]; let red = info[1]; let op = info[2];
    if (i >= outer) { return; }
    let base = i * red;
    if (op == 1u) {
        var acc = x[base];
        for (var j: u32 = 1u; j < red; j = j + 1u) { acc = max(acc, x[base + j]); }
        out[i] = acc;
    } else {
        var acc = 0.0;
        for (var j: u32 = 0u; j < red; j = j + 1u) { acc = acc + x[base + j]; }
        out[i] = acc;
    }
}
"#;

const SOFTMAX_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;
@group(0) @binding(1) var<storage,read_write>  out: array<f32>;
@group(0) @binding(2) var<storage,read>        info: array<u32>; // rows, d
// ⛔ Same one-thread-per-row defect as RMSNORM_WGSL, and worse: THREE serial passes over `d`.
// One workgroup per row, two cooperative reductions (max, then sum).
var<workgroup> pmax: array<f32, 64>;
var<workgroup> psum: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let rows = info[0]; let d = info[1];
    let row = wg.x + wg.y * 32768u;
    if (row >= rows) { return; }        // uniform per workgroup: the barriers stay uniform
    let t = lid.x; let base = row * d;
    // A lane with no elements must not poison the max; -inf is the identity.
    var mx = -3.40282347e38;
    for (var j: u32 = t; j < d; j = j + 64u) { mx = max(mx, x[base + j]); }
    pmax[t] = mx;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (t < s) { pmax[t] = max(pmax[t], pmax[t + s]); }
        workgroupBarrier();
    }
    let m = pmax[0];
    var sum = 0.0;
    // Each lane reads back only the elements it wrote, so no cross-thread visibility is needed.
    for (var j: u32 = t; j < d; j = j + 64u) { let e = exp(x[base + j] - m); out[base + j] = e; sum = sum + e; }
    psum[t] = sum;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (t < s) { psum[t] = psum[t] + psum[t + s]; }
        workgroupBarrier();
    }
    let inv = 1.0 / psum[0];
    for (var j: u32 = t; j < d; j = j + 64u) { out[base + j] = out[base + j] * inv; }
}
"#;

/// ⛔ ONE WORKGROUP PER ROW, not one THREAD per row. The original mapped `row = gid.x`, so with 64
/// threads per workgroup and `rows == 1` — which is EVERY decode step — sixty-three threads returned
/// immediately and a single GPU thread walked the row twice. Measured: **220.7 us for a [1,4096]
/// rmsnorm reading 16 KiB**, against 39.9 us for a matmul reading 176 KiB. A norm cost five times a
/// matmul that moved eleven times the data.
///
/// It is the same defect as the split-K matmul's idle lanes, in a different kernel: a grid sized by
/// ROWS starves whenever the batch is one. The reduction is now cooperative across the workgroup.
const RMSNORM_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;
@group(0) @binding(1) var<storage,read>        weight: array<f32>;
@group(0) @binding(2) var<storage,read_write>  out: array<f32>;
@group(0) @binding(3) var<storage,read>        info: array<u32>; // rows, d, bitcast(eps)
var<workgroup> part: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let rows = info[0]; let d = info[1]; let eps = bitcast<f32>(info[2]);
    // `row` is uniform across the workgroup, so this early return keeps the barriers below in
    // uniform control flow — a per-thread guard around a barrier is undefined behaviour.
    let row = wg.x + wg.y * 32768u;
    if (row >= rows) { return; }
    let t = lid.x; let base = row * d;
    var ms = 0.0;
    for (var j: u32 = t; j < d; j = j + 64u) { let v = x[base + j]; ms = ms + v * v; }
    part[t] = ms;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (t < s) { part[t] = part[t] + part[t + s]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(part[0] / f32(d) + eps);
    for (var j: u32 = t; j < d; j = j + 64u) { out[base + j] = x[base + j] * inv * weight[j]; }
}
"#;

const LAYERNORM_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;
@group(0) @binding(1) var<storage,read>        weight: array<f32>;
@group(0) @binding(2) var<storage,read>        bias: array<f32>;
@group(0) @binding(3) var<storage,read_write>  out: array<f32>;
@group(0) @binding(4) var<storage,read>        info: array<u32>; // rows, d, bitcast(eps)
// ⛔ Same defect again, three serial passes. One workgroup per row; mean then variance, cooperatively.
var<workgroup> pm: array<f32, 64>;
var<workgroup> pv: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let rows = info[0]; let d = info[1]; let eps = bitcast<f32>(info[2]);
    let row = wg.x + wg.y * 32768u;
    if (row >= rows) { return; }
    let t = lid.x; let base = row * d;
    var s1 = 0.0;
    for (var j: u32 = t; j < d; j = j + 64u) { s1 = s1 + x[base + j]; }
    pm[t] = s1;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (t < s) { pm[t] = pm[t] + pm[t + s]; }
        workgroupBarrier();
    }
    let mean = pm[0] / f32(d);
    var s2 = 0.0;
    for (var j: u32 = t; j < d; j = j + 64u) { let c = x[base + j] - mean; s2 = s2 + c * c; }
    pv[t] = s2;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (t < s) { pv[t] = pv[t] + pv[t + s]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(pv[0] / f32(d) + eps);
    for (var j: u32 = t; j < d; j = j + 64u) { out[base + j] = (x[base + j] - mean) * inv * weight[j] + bias[j]; }
}
"#;

// Fused (a+b) then RMSNorm — one workgroup-thread per row, two outputs (the sum and its norm).
const ADD_RMSNORM_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        a: array<f32>;
@group(0) @binding(1) var<storage,read>        b: array<f32>;
@group(0) @binding(2) var<storage,read>        weight: array<f32>;
@group(0) @binding(3) var<storage,read_write>  sumo:  array<f32>;   // a + b (the next residual)
@group(0) @binding(4) var<storage,read_write>  normo: array<f32>;   // rmsnorm(a+b)·weight
@group(0) @binding(5) var<storage,read>        info: array<u32>;    // rows, d, bitcast(eps)
// ⛔ Same defect as RMSNORM_WGSL, and worse: this walks `d` TWICE on one thread. One workgroup per
// row, cooperative reduction. `sumo` is written in the first pass so the second can re-read it
// instead of recomputing a+b.
var<workgroup> part: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let rows = info[0]; let d = info[1]; let eps = bitcast<f32>(info[2]);
    let row = wg.x + wg.y * 32768u;
    if (row >= rows) { return; }        // uniform per workgroup: barriers below stay uniform
    let t = lid.x; let base = row * d;
    var ms = 0.0;
    for (var j: u32 = t; j < d; j = j + 64u) {
        let sv = a[base + j] + b[base + j];
        sumo[base + j] = sv;
        ms = ms + sv * sv;
    }
    part[t] = ms;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (t < s) { part[t] = part[t] + part[t + s]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(part[0] / f32(d) + eps);
    for (var j: u32 = t; j < d; j = j + 64u) { normo[base + j] = sumo[base + j] * inv * weight[j]; }
}
"#;

const L2NORM_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;
@group(0) @binding(1) var<storage,read_write>  out: array<f32>;
@group(0) @binding(2) var<storage,read>        info: array<u32>; // rows, d, bitcast(eps)
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x; let rows = info[0]; let d = info[1]; let eps = bitcast<f32>(info[2]);
    if (row >= rows) { return; }
    let base = row * d;
    var ss = 0.0;
    for (var j: u32 = 0u; j < d; j = j + 1u) { let v = x[base + j]; ss = ss + v * v; }
    let inv = 1.0 / max(sqrt(ss), eps);   // eps clamps the divisor (not added under the root)
    for (var j: u32 = 0u; j < d; j = j + 1u) { out[base + j] = x[base + j] * inv; }
}
"#;

// Like ROPE_WGSL but each inverse frequency is multiplied by scale[c] (Llama-3 rope_freqs.weight).
const ROPE_SCALED_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;
@group(0) @binding(1) var<storage,read_write>  out: array<f32>;
@group(0) @binding(2) var<storage,read>        scale: array<f32>; // [dh/2] per-freq multiplier
@group(0) @binding(3) var<storage,read>        info: array<u32>;  // t, h, dh, bitcast(base), offset
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = info[0]; let h = info[1]; let dh = info[2]; let base = bitcast<f32>(info[3]); let off = info[4];
    let id = gid.x; if (id >= t * h) { return; }
    let i = id / h; let head = id % h; let half = dh / 2u;
    let o = (i * h + head) * dh; let lb = log(base);
    for (var c: u32 = 0u; c < half; c = c + 1u) {
        let inv = exp(-2.0 * f32(c) / f32(dh) * lb) * scale[c];
        // Per-row position. Batched decode puts N sequences in one call, each at a DIFFERENT position,
        // so a scalar base + row index cannot express it. info[8 + i] is that row's absolute position;
        // the single-sequence path fills it with off + i and is unchanged.
        let ang = f32(info[8u + i]) * inv; let cs = cos(ang); let sn = sin(ang);
        let lo = __PAIRLO__; let hi = __PAIRHI__;
        let x1 = x[o + lo]; let x2 = x[o + hi];
        out[o + lo] = x1 * cs - x2 * sn;
        out[o + hi] = x2 * cs + x1 * sn;
    }
}
"#;

/// Which sector rule a multimodal RoPE follows. These are ggml's three `GGML_ROPE_TYPE_*` variants
/// that take four positions per token, kept as one enum because a bool cannot express three cases and
/// the third is the one a vision tower needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum MropeMode {
    /// `MROPE` (8) — contiguous chunks `[tttt…yy…xx…]`. Qwen2-VL's text model.
    Chunked = 0,
    /// `IMROPE` (40) — interleaved `[ttyxttyx…]`. Qwen3-VL / Qwen3.5 text.
    Interleaved = 1,
    /// `VISION` (24) — contiguous chunks **and** `indep_sects`: each component's frequency ladder
    /// RESTARTS at its section boundary. Qwen2-VL and Qwen3-VL vision towers, where the two axes
    /// must each span the full frequency range rather than share one ladder.
    Vision = 2,
}

/// **Multimodal RoPE (ggml `MROPE` / `IMROPE`)** — the position a dimension rotates by depends on
/// which *section* it lands in, so one token can carry a time, a height and a width at once.
///
/// ⛔ **The four positions are section-major (SoA), exactly as llama.cpp lays them out**: `info[8..]`
/// holds `t[0..n)`, then `h[0..n)`, then `w[0..n)`, then `e[0..n)`. Matching the reference's memory
/// layout rather than inventing an interleaved one keeps the port checkable against it.
///
/// The sector→component rule is transcribed from `ggml_mrope_cache_init`
/// (`ggml/src/ggml-cpu/ops.cpp`). ⚠ Note the `else` arm: a sector that matches **neither** the modulus
/// nor the bound falls to `e`, which for Qwen3-VL is **always 0** — that is what leaves two dimensions
/// unrotated, and it is a real divergence from HuggingFace, not a rounding difference. See
/// `mrope_text_positions_match_plain_rope_except_where_llama_cpp_drops_them`.
const ROPE_MROPE_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;
@group(0) @binding(1) var<storage,read_write>  out: array<f32>;
// info: t, h, dh, bitcast(base), mode, src_off, src_row_stride, n_rot,
//       s0, s1, s2, s3, then 4*t positions (section-major: t, h, w, e)
@group(0) @binding(2) var<storage,read>        info: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = info[0]; let h = info[1]; let dh = info[2]; let base = bitcast<f32>(info[3]);
    let mode = info[4];   // 0 = chunked MROPE, 1 = interleaved IMROPE, 2 = VISION
    let id = gid.x; if (id >= t * h) { return; }
    let i = id / h; let head = id % h;
    let n_rot = info[7]; let half = n_rot / 2u;
    let s0 = info[8]; let s1 = info[9]; let s2 = info[10]; let s3 = info[11];
    let sect_dims = s0 + s1 + s2 + s3;
    let pbase = 12u;
    let ob = (i * h + head) * dh;
    let ib = info[5] + i * info[6] + head * dh;
    let lb = log(base);
    for (var c: u32 = 0u; c < half; c = c + 1u) {
        // Which position component does this sector rotate by?
        let sector = c % sect_dims;
        let sec_w = s0 + s1;
        let sec_e = sec_w + s2;
        var comp: u32 = 3u;                       // default = e, the 4th component
        var start: u32 = sec_e;                   // where this component's section begins
        if (mode == 1u) {                         // IMROPE — interleaved (qwen3vl text)
            if      (sector % 3u == 1u && sector < 3u * s1) { comp = 1u; start = s0; }
            else if (sector % 3u == 2u && sector < 3u * s2) { comp = 2u; start = sec_w; }
            else if (sector % 3u == 0u && sector < 3u * s0) { comp = 0u; start = 0u; }
        } else {                                  // MROPE / VISION — contiguous chunks
            if      (sector < s0)    { comp = 0u; start = 0u; }
            else if (sector < sec_w) { comp = 1u; start = s0; }
            else if (sector < sec_e) { comp = 2u; start = sec_w; }
        }
        // ⛔ VISION resets each component's frequency ladder at its section start (ggml's
        // `indep_sects`), so the exponent counts from the SECTION, not from dim 0. Without this a
        // vision tower's two axes share one ladder and every patch lands at the wrong angle.
        var e: u32 = c;
        var denom: u32 = n_rot;
        if (mode == 2u) {
            e = c - start;
            // ⛔ VISION passes n_dims = head_dim/2 to ggml_rope_multi while the cache loop runs over
            // ne0 = head_dim, and `theta_scale = freq_base^(-2/n_dims)` uses THAT n_dims. Using the
            // full head width here halves every exponent — the angles stay smooth and plausible, so
            // nothing looks broken; the tower just attends to the wrong places.
            denom = n_rot / 2u;
        }
        let inv2 = exp(-2.0 * f32(e) / f32(denom) * lb);
        let pos = info[pbase + comp * t + i];
        let ang = f32(pos) * inv2; let cs = cos(ang); let sn = sin(ang);
        // NEOX pairing: ggml applies MROPE and IMROPE with the split-half partner layout.
        let p0 = c; let p1 = c + half;
        let x1 = x[ib + p0]; let x2 = x[ib + p1];
        out[ob + p0] = x1 * cs - x2 * sn;
        out[ob + p1] = x2 * cs + x1 * sn;
    }
    for (var c: u32 = n_rot; c < dh; c = c + 1u) {
        out[ob + c] = x[ib + c];
    }
}
"#;

const ROPE_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;
@group(0) @binding(1) var<storage,read_write>  out: array<f32>;
// info: t, h, dh, bitcast(base), pos_off, src_off, src_row_stride, n_rot, then t per-row positions
//
// `pos_off` (info[4]) is the SEQUENCE POSITION — the token's index in the stream. `src_off` (info[5]) is
// the input tensor's BUFFER offset. They are different things that have both been called "offset", and
// conflating them is the standard way to get this wrong; they are kept in separate slots deliberately.
@group(0) @binding(2) var<storage,read>        info: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = info[0]; let h = info[1]; let dh = info[2]; let base = bitcast<f32>(info[3]); let off = info[4];
    let id = gid.x; if (id >= t * h) { return; }
    let i = id / h; let head = id % h;
    // PARTIAL rope: only the first `n_rot` dims rotate; dims >= n_rot are copied. Nemotron-H rotates
    // 84 of 128. n_rot == dh (what every other model here passes) leaves the copy loop empty and the
    // rotation bit-identical, so this is not a behaviour change for full-rope architectures.
    let n_rot = info[7]; let half = n_rot / 2u;
    // Input and output bases MUST stay separate. `out` is allocated packed at exactly numel, so folding
    // src_off into a single shared base would push every write past the end — and WGSL silently discards
    // out-of-bounds stores, which would make rope return zeros with no crash and no error.
    let ob = (i * h + head) * dh;
    let ib = info[5] + i * info[6] + head * dh;
    let lb = log(base);
    for (var c: u32 = 0u; c < half; c = c + 1u) {
        let inv = exp(-2.0 * f32(c) / f32(n_rot) * lb);
        // Per-row position. Batched decode puts N sequences in one call, each at a DIFFERENT position,
        // so a scalar base + row index cannot express it. info[7 + i] is that row's absolute position;
        // the single-sequence path fills it with off + i and is unchanged.
        let ang = f32(info[8u + i]) * inv; let cs = cos(ang); let sn = sin(ang);
        // __PAIRLO__/__PAIRHI__ select the rotary partner layout. ggml calls these NEOX (split-half,
        // partners c and c+half) and NORM (interleaved, partners 2c and 2c+1); a model built for one
        // and run with the other loads fine, produces finite logits, and emits fluent garbage.
        let p0 = __PAIRLO__; let p1 = __PAIRHI__;
        let x1 = x[ib + p0]; let x2 = x[ib + p1];
        out[ob + p0] = x1 * cs - x2 * sn;
        out[ob + p1] = x2 * cs + x1 * sn;
    }
    // Un-rotated tail. Without this the output buffer keeps whatever `empty()` left there.
    for (var c: u32 = n_rot; c < dh; c = c + 1u) {
        out[ob + c] = x[ib + c];
    }
}
"#;

/// Substitute each `(from, to)` in `src`, refusing unless every `from` occurs EXACTLY once. A derived
/// kernel whose substitution silently matched nothing would be the original kernel under a new name —
/// device angles where a table was asked for, with no error.
fn derive_kernel(src: &str, subs: &[(&str, &str)]) -> String {
    let mut s = src.to_string();
    for (from, to) in subs {
        assert_eq!(s.matches(from).count(), 1, "kernel derivation: {from:?} must occur exactly once");
        s = s.replacen(from, to, 1);
    }
    s
}

/// ROPE_WGSL reading cos/sin from host-built `[t, n_rot/2]` tables (bindings 3 and 4) in place of the
/// device's `exp`/`cos`/`sin`. Everything else — strided in-place input, pairing, the partial-rope
/// tail — is the same source. See [`Tensor::rope_with_table`].
fn rope_table_src(interleaved: bool) -> String {
    let s = derive_kernel(ROPE_WGSL, &[
        ("@group(0) @binding(2) var<storage,read>        info: array<u32>;\n",
         "@group(0) @binding(2) var<storage,read>        info: array<u32>;\n\
          @group(0) @binding(3) var<storage,read>        ctab: array<f32>;   // [t, n_rot/2] host-built cos\n\
          @group(0) @binding(4) var<storage,read>        stab: array<f32>;   // [t, n_rot/2] host-built sin\n"),
        ("    let lb = log(base);\n", ""),
        ("        let inv = exp(-2.0 * f32(c) / f32(n_rot) * lb);\n", ""),
        ("let ang = f32(info[8u + i]) * inv; let cs = cos(ang); let sn = sin(ang);",
         "let cs = ctab[i * half + c]; let sn = stab[i * half + c];"),
    ]);
    if interleaved {
        s.replace("__PAIRLO__", "2u * c").replace("__PAIRHI__", "2u * c + 1u")
    } else {
        s.replace("__PAIRLO__", "c").replace("__PAIRHI__", "c + half")
    }
}

/// QK_NORM_ROPE_WGSL reading host-built cos/sin tables (bindings 6 and 7). See
/// [`Tensor::qk_norm_rope_table`].
fn qk_norm_rope_table_src() -> String {
    derive_kernel(QK_NORM_ROPE_WGSL, &[
        ("@group(0) @binding(5) var<storage,read>        info: array<u32>;\n",
         "@group(0) @binding(5) var<storage,read>        info: array<u32>;\n\
          @group(0) @binding(6) var<storage,read>        ctab: array<f32>;   // [t, dh/2] host-built cos\n\
          @group(0) @binding(7) var<storage,read>        stab: array<f32>;   // [t, dh/2] host-built sin\n"),
        ("    let lb = log(base);\n", ""),
        ("        let fr = exp(-2.0 * f32(c) / f32(dh) * lb);\n", ""),
        ("let ang = f32(pos + i) * fr; let cs = cos(ang); let sn = sin(ang);",
         "let cs = ctab[i * half + c]; let sn = stab[i * half + c];"),
    ])
}

// Apply RoPE from a per-token cos/sin table (per-index), INTERLEAVED-pair convention (V-JEPA 2):
// out[2j]=x[2j]·cos[2j]−x[2j+1]·sin[2j]; out[2j+1]=x[2j+1]·cos[2j+1]+x[2j]·sin[2j+1].
const ROPE_INTERLEAVED_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x:   array<f32>;   // [N, h*dh]
@group(0) @binding(1) var<storage,read>        cs:  array<f32>;   // [N, dh]
@group(0) @binding(2) var<storage,read>        sn:  array<f32>;   // [N, dh]
@group(0) @binding(3) var<storage,read_write>  out: array<f32>;
@group(0) @binding(4) var<storage,read>        info: array<u32>;  // N, h, dh
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = info[0]; let h = info[1]; let dh = info[2];
    let id = gid.x; if (id >= n * h) { return; }
    let i = id / h; let head = id % h; let half = dh / 2u;
    let o = (i * h + head) * dh; let ct = i * dh;
    for (var j: u32 = 0u; j < half; j = j + 1u) {
        let k = 2u * j;
        let x0 = x[o + k]; let x1 = x[o + k + 1u];
        out[o + k]      = x0 * cs[ct + k]      - x1 * sn[ct + k];
        out[o + k + 1u] = x1 * cs[ct + k + 1u] + x0 * sn[ct + k + 1u];
    }
}
"#;

// Apply RoPE from a precomputed per-token cos/sin table (doubled [freqs,freqs] layout), split-half
// rotate_half convention. Matches ROPE_WGSL's rotation but reads angles from the table (mRoPE).
/// **QK-norm + RoPE, fused.** Replaces four dispatches (rmsnorm q, rmsnorm k, rope q, rope k) with
/// one, for the architectures that carry a per-head QK RMSNorm — Qwen3 and its descendants.
///
/// ⛔ WHY IT EXISTS. Ablation puts the attention SUBLAYER at 50% of a decode step while the fused
/// attention kernel inside it is 5.5%: the cost is ~8 small dispatches per layer around a cheap
/// kernel, each paying launch latency that a 1x1024 tensor cannot hide. These four are the largest
/// removable group. ⚠ The fused-RoPE fast path is unavailable here on purpose — it needs q and k
/// ADJACENT, and QK-norm normalises them separately with different weights, which breaks that.
/// This kernel keeps them separate and fuses anyway.
///
/// ⚠ NEOX (split-half) pairing and FULL rotation only. `rope_interleaved`, `rope_scaled`, partial
/// rope and YaRN each change the rotation, and a model built for one pairing and run with the other
/// loads fine and emits fluent garbage — so the caller must gate, and `qk_norm_rope_eq_composed`
/// pins this against the composed path rather than against itself.
const QK_NORM_ROPE_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x:  array<f32>;    // the fused QKV output
@group(0) @binding(1) var<storage,read>        qw: array<f32>;    // [dh] q_norm
@group(0) @binding(2) var<storage,read>        kw: array<f32>;    // [dh] k_norm
@group(0) @binding(3) var<storage,read_write>  qo: array<f32>;
@group(0) @binding(4) var<storage,read_write>  ko: array<f32>;
// t,nh,nkv,dh,bits(base),pos,bits(eps),q_off,k_off,row_stride
// ⚠ q and k are read IN PLACE from the QKV buffer. Calling `.contiguous()` on `qkv.narrow(1, q_out, ..)`
// instead would materialise a copy — `is_contiguous()` refuses any view with a non-zero offset — and
// that copy is the `gather` the census shows at ~1.17 per layer. Reading through an offset removes it.
@group(0) @binding(5) var<storage,read>        info: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = info[0]; let nh = info[1]; let nkv = info[2]; let dh = info[3];
    let base = bitcast<f32>(info[4]); let pos = info[5]; let eps = bitcast<f32>(info[6]);
    let q_off = info[7]; let k_off = info[8]; let rs = info[9];
    let id = gid.x; let nq = t * nh;
    if (id >= nq + t * nkv) { return; }
    let is_k = id >= nq;
    var i: u32; var head: u32; var hc: u32; var src: u32;
    if (is_k) { let d = id - nq; hc = nkv; i = d / nkv; head = d % nkv; src = k_off; }
    else      { hc = nh; i = id / nh; head = id % nh; src = q_off; }
    let o = (i * hc + head) * dh;          // packed output row
    let ib = src + i * rs + head * dh;     // strided input row, read in place
    let half = dh / 2u;
    // RMS over THIS HEAD's dh values — the same reduction `rmsnorm` does with rows = t*heads, d = dh.
    var ms = 0.0;
    for (var j: u32 = 0u; j < dh; j = j + 1u) {
        let v = x[ib + j];
        ms = ms + v * v;
    }
    let inv = 1.0 / sqrt(ms / f32(dh) + eps);
    let lb = log(base);
    for (var c: u32 = 0u; c < half; c = c + 1u) {
        let fr = exp(-2.0 * f32(c) / f32(dh) * lb);
        let ang = f32(pos + i) * fr; let cs = cos(ang); let sn = sin(ang);
        let a = x[ib + c]; let b = x[ib + c + half];
        var w1: f32; var w2: f32;
        if (is_k) { w1 = kw[c]; w2 = kw[c + half]; } else { w1 = qw[c]; w2 = qw[c + half]; }
        // Norm THEN rotate, in that order — the composed path is rmsnorm(x)·w followed by rope.
        let x1 = a * inv * w1; let x2 = b * inv * w2;
        let r1 = x1 * cs - x2 * sn; let r2 = x2 * cs + x1 * sn;
        if (is_k) { ko[o + c] = r1; ko[o + c + half] = r2; }
        else      { qo[o + c] = r1; qo[o + c + half] = r2; }
    }
}
"#;

const ROPE_COSTABLE_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x:   array<f32>;   // [N, h*dh]
@group(0) @binding(1) var<storage,read>        cs:  array<f32>;   // [N, dh]
@group(0) @binding(2) var<storage,read>        sn:  array<f32>;   // [N, dh]
@group(0) @binding(3) var<storage,read_write>  out: array<f32>;
@group(0) @binding(4) var<storage,read>        info: array<u32>;  // N, h, dh
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = info[0]; let h = info[1]; let dh = info[2];
    let id = gid.x; if (id >= n * h) { return; }
    let i = id / h; let head = id % h; let half = dh / 2u;
    let o = (i * h + head) * dh; let ct = i * dh;
    for (var c: u32 = 0u; c < half; c = c + 1u) {
        let cc = cs[ct + c]; let ss = sn[ct + c];
        let x1 = x[o + c]; let x2 = x[o + c + half];
        out[o + c] = x1 * cc - x2 * ss;
        out[o + c + half] = x2 * cc + x1 * ss;
    }
}
"#;

const GATED_DELTA_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        q:  array<f32>;   // [T,H,dk] (L2-normed, scaled)
@group(0) @binding(1) var<storage,read>        k:  array<f32>;   // [T,H,dk] (L2-normed)
@group(0) @binding(2) var<storage,read>        v:  array<f32>;   // [T,H,dv]
@group(0) @binding(3) var<storage,read>        gb: array<f32>;   // [T,H,2] = (g, beta)
@group(0) @binding(4) var<storage,read_write>  out: array<f32>;  // [T,H,dv]
@group(0) @binding(5) var<storage,read_write>  state: array<f32>; // [H,dv,dk] — carried across calls
@group(0) @binding(6) var<storage,read>        info: array<u32>; // T,H,dk,dv,load_state
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let t_len = info[0]; let h = info[1]; let dk = info[2]; let dv = info[3];
    let load_state = info[4];
    if (idx >= h * dv) { return; }
    let head = idx / dv; let j = idx % dv;   // this thread owns state column S[:, j]
    let sbase = (head * dv + j) * dk;
    var s: array<f32, 128>;
    // Resume from the carried state (incremental decode) or start fresh (prefill).
    if (load_state == 1u) {
        for (var i: u32 = 0u; i < dk; i = i + 1u) { s[i] = state[sbase + i]; }
    } else {
        for (var i: u32 = 0u; i < dk; i = i + 1u) { s[i] = 0.0; }
    }
    for (var t: u32 = 0u; t < t_len; t = t + 1u) {
        let gbase = (t * h + head) * 2u;
        let decay = exp(gb[gbase]);
        let beta = gb[gbase + 1u];
        let kb = (t * h + head) * dk;
        // decay the state, and accumulate kv_mem = kᵀ·S[:,j] against the DECAYED state
        var kv = 0.0;
        for (var i: u32 = 0u; i < dk; i = i + 1u) { s[i] = s[i] * decay; kv = kv + s[i] * k[kb + i]; }
        let delta = (v[(t * h + head) * dv + j] - kv) * beta;
        // rank-1 update S[:,j] += k·delta, then read out = qᵀ·S[:,j] from the UPDATED state
        var o = 0.0;
        for (var i: u32 = 0u; i < dk; i = i + 1u) { s[i] = s[i] + k[kb + i] * delta; o = o + s[i] * q[kb + i]; }
        out[(t * h + head) * dv + j] = o;
    }
    // Hand the evolved state back so the next call can continue the sequence.
    for (var i: u32 = 0u; i < dk; i = i + 1u) { state[sbase + i] = s[i]; }
}
"#;

const ROPE_3D_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;
@group(0) @binding(1) var<storage,read_write>  out: array<f32>;
@group(0) @binding(2) var<storage,read>        info: array<u32>; // T, H, dh, gt, gh, gw, bitcast(base)
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tt = info[0]; let h = info[1]; let dh = info[2];
    let gt = info[3]; let gh = info[4]; let gw = info[5]; let base = bitcast<f32>(info[6]);
    let id = gid.x; if (id >= tt * h) { return; }
    let t = id / h; let head = id % h;
    var co = array<u32, 3>(t / (gh * gw), (t / gw) % gh, t % gw); // (it, ih, iw)
    let g = dh / 3u; let half = g / 2u; let lb = log(base);
    for (var gi: u32 = 0u; gi < 3u; gi = gi + 1u) {
        let coord = f32(co[gi]);
        let off = (t * h + head) * dh + gi * g;
        for (var c: u32 = 0u; c < half; c = c + 1u) {
            let inv = exp(-2.0 * f32(c) / f32(g) * lb);
            let ang = coord * inv; let cs = cos(ang); let sn = sin(ang);
            let x1 = x[off + c]; let x2 = x[off + c + half];
            out[off + c] = x1 * cs - x2 * sn;
            out[off + c + half] = x2 * cs + x1 * sn;
        }
    }
}
"#;


const SSM_SCAN_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x:   array<f32>;  // [T, H*P]
@group(0) @binding(1) var<storage,read>        da:  array<f32>;  // [T, H]   exp(dt*A), already formed
@group(0) @binding(2) var<storage,read>        dt:  array<f32>;  // [T, H]   softplus'd timestep
@group(0) @binding(3) var<storage,read>        bb:  array<f32>;  // [T, G*N]
@group(0) @binding(4) var<storage,read>        cc:  array<f32>;  // [T, G*N]
@group(0) @binding(5) var<storage,read>        dsk: array<f32>;  // [H]
@group(0) @binding(6) var<storage,read_write>  h:   array<f32>;  // [H*P*N] carried state, updated
@group(0) @binding(7) var<storage,read_write>  out: array<f32>;  // [T, H*P]
@group(0) @binding(8) var<storage,read>        info: array<u32>;  // T, H, P, N, G, row_stride

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nt = info[0]; let nh = info[1]; let np = info[2]; let ns = info[3];
    let ng = info[4]; let rs = info[5];
    let lane = gid.x + gid.y * rs;
    if (lane >= nh * np) { return; }
    let hd = lane / np;          // head index
    let p  = lane % np;          // position within the head
    let hpg = nh / ng;           // heads per B/C group
    let g  = hd / hpg;           // this head's group
    let hb = lane * ns;          // base of this lane's state block

    let dv = dsk[hd];
    for (var t: u32 = 0u; t < nt; t = t + 1u) {
        let xv = x[t * nh * np + hd * np + p];
        let a  = da[t * nh + hd];
        let dtv = dt[t * nh + hd];
        let bo = t * ng * ns + g * ns;
        var acc = 0.0;
        // One pass over the state: decay, inject dt*B*x, and read out through C. Fusing the update and
        // the readout keeps the state in registers-adjacent memory instead of two sweeps over it.
        for (var n: u32 = 0u; n < ns; n = n + 1u) {
            let hv = h[hb + n] * a + dtv * bb[bo + n] * xv;
            h[hb + n] = hv;
            acc = acc + cc[bo + n] * hv;
        }
        out[t * nh * np + hd * np + p] = acc + dv * xv;
    }
}
"#;


const RESIZE_BILINEAR_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x:    array<f32>;   // [H, W, C]
@group(0) @binding(1) var<storage,read_write>  out:  array<f32>;   // [OH, OW, C]
@group(0) @binding(2) var<storage,read>        info: array<u32>;   // H, W, C, OH, OW, rs, tot, align
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = info[0]; let w = info[1]; let ch = info[2];
    let oh = info[3]; let ow = info[4]; let rs = info[5]; let tot = info[6];
    let idx = gid.x + gid.y * rs;
    if (idx >= tot) { return; }
    let c  = idx % ch;
    let ox = (idx / ch) % ow;
    let oy = idx / (ch * ow);
    // Two conventions, and they are NOT interchangeable — half a pixel of shift survives as a
    // plausible image and a wrong embedding.
    //   align == 0 : half-pixel centres, GGML_SCALE_MODE_BILINEAR
    //   align == 1 : ALIGN_CORNERS, src = dst * (in-1)/(out-1) — what Qwen3-VL's position grid uses
    //                (llama.cpp sets GGML_SCALE_FLAG_ALIGN_CORNERS; HF's hand-rolled version is
    //                linspace(0, side-1, n) + floor/ceil weights, which is the same thing)
    var sx: f32; var sy: f32;
    if (info[7] == 1u) {
        sx = select(0.0, f32(ox) * f32(w - 1u) / f32(ow - 1u), ow > 1u);
        sy = select(0.0, f32(oy) * f32(h - 1u) / f32(oh - 1u), oh > 1u);
    } else {
        sx = (f32(ox) + 0.5) * f32(w) / f32(ow) - 0.5;
        sy = (f32(oy) + 0.5) * f32(h) / f32(oh) - 0.5;
    }
    let x0 = max(i32(floor(sx)), 0);
    let y0 = max(i32(floor(sy)), 0);
    let x1 = min(x0 + 1, i32(w) - 1);
    let y1 = min(y0 + 1, i32(h) - 1);
    let fx = clamp(sx - f32(x0), 0.0, 1.0);
    let fy = clamp(sy - f32(y0), 0.0, 1.0);
    let ux0 = u32(max(x0, 0)); let uy0 = u32(max(y0, 0));
    let ux1 = u32(max(x1, 0)); let uy1 = u32(max(y1, 0));
    let p00 = x[(uy0 * w + ux0) * ch + c];
    let p01 = x[(uy0 * w + ux1) * ch + c];
    let p10 = x[(uy1 * w + ux0) * ch + c];
    let p11 = x[(uy1 * w + ux1) * ch + c];
    let top = p00 + (p01 - p00) * fx;
    let bot = p10 + (p11 - p10) * fx;
    out[idx] = top + (bot - top) * fy;
}
"#;

const CONV1D_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;      // [T, C]
@group(0) @binding(1) var<storage,read>        w: array<f32>;      // [C, L]
@group(0) @binding(2) var<storage,read_write>  out: array<f32>;    // [T, C]
@group(0) @binding(3) var<storage,read>        info: array<u32>;   // T, C, L
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x; let t = info[0]; let ch = info[1]; let l = info[2];
    if (idx >= t * ch) { return; }
    let row = idx / ch; let c = idx % ch;
    var acc = 0.0;
    for (var k: u32 = 0u; k < l; k = k + 1u) {
        // causal: source position = row - (L-1) + k
        let off = i32(row) - i32(l) + 1 + i32(k);
        if (off >= 0) { acc = acc + w[c * l + k] * x[u32(off) * ch + c]; }
    }
    out[idx] = acc;
}
"#;

const MATMUL_BT_ACT_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;    // [rows, in]
@group(0) @binding(1) var<storage,read>        w: array<f32>;    // [out, in]
@group(0) @binding(2) var<storage,read_write>  out: array<f32>;  // [rows, out]
@group(0) @binding(3) var<storage,read>        info: array<u32>; // rows, out, in, act, rs
fn act(v: f32, a: u32) -> f32 {
    switch (a) {
        case 1u: { return max(v, 0.0); }
        case 2u: { return v / (1.0 + exp(-v)); }
        case 3u: {
            let t = 1.0 / (1.0 + 0.3275911 * abs(v * 0.7071067811865476));
            let e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-(v * 0.7071067811865476) * (v * 0.7071067811865476));
            let erf = select(-e, e, v >= 0.0);
            return 0.5 * v * (1.0 + erf);
        }
        case 4u: { return 1.0 / (1.0 + exp(-v)); }
        default: { return v; }
    }
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * info[4]; let rows = info[0]; let o_dim = info[1]; let in_dim = info[2];
    if (idx >= rows * o_dim) { return; }
    let o = idx % o_dim; let r = idx / o_dim;
    var acc = 0.0;
    for (var c: u32 = 0u; c < in_dim; c = c + 1u) { acc = acc + x[r * in_dim + c] * w[o * in_dim + c]; }
    out[idx] = act(acc, info[3]);
}
"#;

const MATMUL_BT_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;    // [rows, in]
@group(0) @binding(1) var<storage,read>        w: array<f32>;    // [out, in]  (HF layout)
@group(0) @binding(2) var<storage,read_write>  out: array<f32>;  // [rows, out]
@group(0) @binding(3) var<storage,read>        info: array<u32>; // rows, out, in, rs
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * info[3]; let rows = info[0]; let o_dim = info[1]; let in_dim = info[2];
    if (idx >= rows * o_dim) { return; }
    let o = idx % o_dim; let r = idx / o_dim;
    var acc = 0.0;
    for (var c: u32 = 0u; c < in_dim; c = c + 1u) { acc = acc + x[r * in_dim + c] * w[o * in_dim + c]; }
    out[idx] = acc;
}
"#;

// Direct 2D convolution, NHWC activations x HWIO weights -> NHWO (the MPP/TF layout family).
// One thread per output element; the portable baseline every backend must match.
const CONV2D_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;   // [n, h, w, c]
@group(0) @binding(1) var<storage,read>        wt: array<f32>;  // [kh, kw, c, o]
@group(0) @binding(2) var<storage,read_write>  out: array<f32>; // [n, ho, wo, o]
@group(0) @binding(3) var<storage,read>        info: array<u32>; // n,h,w,c,kh,kw,o,ho,wo,sh,sw,ph,pw,rs
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rs = info[13];
    let i = gid.x + gid.y * rs;
    let n = info[0]; let h = info[1]; let w = info[2]; let c = info[3];
    let kh = info[4]; let kw = info[5]; let o = info[6]; let ho = info[7]; let wo = info[8];
    if (i >= n * ho * wo * o) { return; }
    let oc = i % o; let r1 = i / o;
    let xo = r1 % wo; let r2 = r1 / wo;
    let yo = r2 % ho; let b = r2 / ho;
    var acc = 0.0;
    for (var ky: u32 = 0u; ky < kh; ky = ky + 1u) {
        let yi = i32(yo * info[9]) + i32(ky) - i32(info[11]);
        if (yi < 0 || yi >= i32(h)) { continue; }
        for (var kx: u32 = 0u; kx < kw; kx = kx + 1u) {
            let xi = i32(xo * info[10]) + i32(kx) - i32(info[12]);
            if (xi < 0 || xi >= i32(w)) { continue; }
            let xb = ((b * h + u32(yi)) * w + u32(xi)) * c;
            let wb = (ky * kw + kx) * c * o + oc;
            for (var ci: u32 = 0u; ci < c; ci = ci + 1u) {
                acc = acc + x[xb + ci] * wt[wb + ci * o];
            }
        }
    }
    out[i] = acc;
}
"#;

// Direct 3D convolution, [T,H,W,C] activations × [kT,kH,kW,C,O] weights → [To,Ho,Wo,O]. Symmetric
// spatial padding (ph,pw); temporal is unpadded (callers pre-pad T causally). One thread per output.
const CONV3D_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;    // [Ti,Hi,Wi,C]
@group(0) @binding(1) var<storage,read>        wt: array<f32>;   // [kT,kH,kW,C,O]
@group(0) @binding(2) var<storage,read>        bias: array<f32>; // [O]
@group(0) @binding(3) var<storage,read_write>  out: array<f32>;  // [To,Ho,Wo,O]
@group(0) @binding(4) var<storage,read>        info: array<u32>; // Ti,Hi,Wi,C,kT,kH,kW,O,To,Ho,Wo,st,sh,sw,ph,pw,rs
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rs = info[16];
    let i = gid.x + gid.y * rs;
    let ti = info[0]; let hi = info[1]; let wi = info[2]; let c = info[3];
    let kt = info[4]; let kh = info[5]; let kw = info[6]; let o = info[7];
    let ho = info[9]; let wo = info[10];
    let st = info[11]; let sh = info[12]; let sw = info[13]; let ph = info[14]; let pw = info[15];
    if (i >= info[8] * ho * wo * o) { return; }
    let oc = i % o; let r1 = i / o;
    let xo = r1 % wo; let r2 = r1 / wo;
    let yo = r2 % ho; let tob = r2 / ho;
    var acc = bias[oc];
    for (var a: u32 = 0u; a < kt; a = a + 1u) {
        let it = tob * st + a;
        for (var ky: u32 = 0u; ky < kh; ky = ky + 1u) {
            let yi = i32(yo * sh) + i32(ky) - i32(ph);
            if (yi < 0 || yi >= i32(hi)) { continue; }
            for (var kx: u32 = 0u; kx < kw; kx = kx + 1u) {
                let xi = i32(xo * sw) + i32(kx) - i32(pw);
                if (xi < 0 || xi >= i32(wi)) { continue; }
                let xb = ((it * hi + u32(yi)) * wi + u32(xi)) * c;
                let wb = (((a * kh + ky) * kw + kx) * c) * o + oc;
                for (var ci: u32 = 0u; ci < c; ci = ci + 1u) {
                    acc = acc + x[xb + ci] * wt[wb + ci * o];
                }
            }
        }
    }
    out[i] = acc;
}
"#;

// Input gradient of conv2d (the stride-aware transposed convolution): for each input element,
// gather every output position whose window covered it. Same info table as the forward.

// Depthwise 2D convolution: each output channel reads ONE input channel. Weights are [kh, kw, 1, C]
// — the `[kh,kw,c_in,c_out]` layout with c_in == 1, which is exactly how a depthwise stage is stored
// and exactly what `conv2d`'s `c == wc_c` assert rejects when the activations carry C channels.
//
// ⚠ The weight index is `(ky*kw + kx) * C + oc`, NOT `... * c_in * C`. With c_in == 1 those are the
// same arithmetic, which is why the shared kernel LOOKED reusable; the difference is that here `oc`
// selects the input channel too, so there is no reduction over c_in at all.
const DEPTHWISE_CONV2D_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;   // [n, h, w, c]
@group(0) @binding(1) var<storage,read>        wt: array<f32>;  // [kh, kw, 1, c]
@group(0) @binding(2) var<storage,read_write>  out: array<f32>; // [n, ho, wo, c]
@group(0) @binding(3) var<storage,read>        info: array<u32>; // n,h,w,c,kh,kw,ho,wo,sh,sw,ph,pw,rs
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * info[12];
    let n = info[0]; let h = info[1]; let w = info[2]; let c = info[3];
    let kh = info[4]; let kw = info[5]; let ho = info[6]; let wo = info[7];
    if (i >= n * ho * wo * c) { return; }
    let oc = i % c; let r1 = i / c;
    let xo = r1 % wo; let r2 = r1 / wo;
    let yo = r2 % ho; let b = r2 / ho;
    var acc = 0.0;
    for (var ky: u32 = 0u; ky < kh; ky = ky + 1u) {
        let yi = i32(yo * info[8]) + i32(ky) - i32(info[10]);
        if (yi < 0 || yi >= i32(h)) { continue; }
        for (var kx: u32 = 0u; kx < kw; kx = kx + 1u) {
            let xi = i32(xo * info[9]) + i32(kx) - i32(info[11]);
            if (xi < 0 || xi >= i32(w)) { continue; }
            acc = acc + x[((b * h + u32(yi)) * w + u32(xi)) * c + oc] * wt[(ky * kw + kx) * c + oc];
        }
    }
    out[i] = acc;
}
"#;

const CONV2D_DX_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        g: array<f32>;   // [n, ho, wo, o]
@group(0) @binding(1) var<storage,read>        wt: array<f32>;  // [kh, kw, c, o]
@group(0) @binding(2) var<storage,read_write>  dx: array<f32>;  // [n, h, w, c]
@group(0) @binding(3) var<storage,read>        info: array<u32>; // n,h,w,c,kh,kw,o,ho,wo,sh,sw,ph,pw,rs
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rs = info[13];
    let i = gid.x + gid.y * rs;
    let n = info[0]; let h = info[1]; let w = info[2]; let c = info[3];
    let kh = info[4]; let kw = info[5]; let o = info[6]; let ho = info[7]; let wo = info[8];
    let sh = info[9]; let sw = info[10];
    if (i >= n * h * w * c) { return; }
    let ci = i % c; let r1 = i / c;
    let xi = r1 % w; let r2 = r1 / w;
    let yi = r2 % h; let b = r2 / h;
    var acc = 0.0;
    for (var ky: u32 = 0u; ky < kh; ky = ky + 1u) {
        let yt = i32(yi) + i32(info[11]) - i32(ky);
        if (yt < 0 || yt % i32(sh) != 0) { continue; }
        let yo = u32(yt) / sh;
        if (yo >= ho) { continue; }
        for (var kx: u32 = 0u; kx < kw; kx = kx + 1u) {
            let xt = i32(xi) + i32(info[12]) - i32(kx);
            if (xt < 0 || xt % i32(sw) != 0) { continue; }
            let xo = u32(xt) / sw;
            if (xo >= wo) { continue; }
            let gb = ((b * ho + yo) * wo + xo) * o;
            let wb = (ky * kw + kx) * c * o + ci * o;
            for (var oc: u32 = 0u; oc < o; oc = oc + 1u) {
                acc = acc + g[gb + oc] * wt[wb + oc];
            }
        }
    }
    dx[i] = acc;
}
"#;

// Weight gradient of conv2d: each weight tap correlates the input window with the output grad.
const CONV2D_DW_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x: array<f32>;   // [n, h, w, c]
@group(0) @binding(1) var<storage,read>        g: array<f32>;   // [n, ho, wo, o]
@group(0) @binding(2) var<storage,read_write>  dw: array<f32>;  // [kh, kw, c, o]
@group(0) @binding(3) var<storage,read>        info: array<u32>; // n,h,w,c,kh,kw,o,ho,wo,sh,sw,ph,pw,rs
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rs = info[13];
    let i = gid.x + gid.y * rs;
    let n = info[0]; let h = info[1]; let w = info[2]; let c = info[3];
    let kh = info[4]; let kw = info[5]; let o = info[6]; let ho = info[7]; let wo = info[8];
    if (i >= kh * kw * c * o) { return; }
    let oc = i % o; let r1 = i / o;
    let ci = r1 % c; let r2 = r1 / c;
    let kx = r2 % kw; let ky = r2 / kw;
    var acc = 0.0;
    for (var b: u32 = 0u; b < n; b = b + 1u) {
        for (var yo: u32 = 0u; yo < ho; yo = yo + 1u) {
            let yi = i32(yo * info[9] + ky) - i32(info[11]);
            if (yi < 0 || yi >= i32(h)) { continue; }
            for (var xo: u32 = 0u; xo < wo; xo = xo + 1u) {
                let xi = i32(xo * info[10] + kx) - i32(info[12]);
                if (xi < 0 || xi >= i32(w)) { continue; }
                acc = acc + x[((b * h + u32(yi)) * w + u32(xi)) * c + ci] * g[((b * ho + yo) * wo + xo) * o + oc];
            }
        }
    }
    dw[i] = acc;
}
"#;

const GATHER_ROWS_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        table: array<f32>;
@group(0) @binding(1) var<storage,read>        idx: array<u32>;
@group(0) @binding(2) var<storage,read_write>  out: array<f32>;
@group(0) @binding(3) var<storage,read>        info: array<u32>; // n, d
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // 2D grid: idx.len()*d exceeds the 65,535-workgroup 1D cap on any wide model at long context.
    let n = info[0]; let d = info[1]; let t = gid.x + gid.y * info[2];
    if (t >= n * d) { return; }
    let i = t / d; let j = t % d;
    out[i * d + j] = table[idx[i] * d + j];
}
"#;

// High-intensity register-blocked GEMM: an 8×8 workgroup (64 threads) computes a 64×64 output tile,
// EACH THREAD an 8×8 micro-tile held in 64 registers. Per K-step every thread loads 8 A-values and
// 8 B-values from shared memory and does 64 FMAs — arithmetic intensity 4× the 4×4 version, which is
// what lifts a WebGPU GEMM toward the >1 TFLOP tier (vs. a cache-friendly naive kernel). BM=BN=64,
// BK=8, TM=TN=8, 64 threads.
// Register-blocked tiled GEMM. 16×16 = 256 threads per workgroup, each owning a **4×4** output
// micro-tile → a 64×64 output tile per workgroup, with a K-tile depth of 16.
//
// The 4×4 (16-accumulator) micro-tile is the crux. The previous version used an 8×8 tile = 64
// accumulators per thread, and WGSL/Metal spills a 64-element register array to thread-local memory,
// which made the "fast" path 2-13× *slower* than the naive kernel it was meant to beat. 16 f32
// accumulators stay in registers (the loops are constant-bound, so they unroll), so each FMA hits a
// register rather than a memory round-trip — the difference between spilling and not.
// Fused single-query attention, one workgroup (128 threads) per query head. GQA: query head h reads
// key/value head h/(nh/nkv). Three phases through shared memory — no per-key barrier, no intermediate
// tensors: (1) each thread computes scores for its slice of the S keys (full dh-dot), (2) a parallel
// max+exp+sum softmax over the shared scores, (3) each thread accumulates the weighted-V for its
// slice of the dh output dims. S ≤ 2048 so scores fit in shared memory.
// gate_up is [t, 2d] laid out row-major as [gate(d) | up(d)] per row; out[i] = silu(gate)·up.
const SWIGLU_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        gu:  array<f32>;   // [t, 2d]
@group(0) @binding(1) var<storage,read_write>  out: array<f32>;   // [t, d]
@group(0) @binding(2) var<storage,read>        info: array<u32>;  // n(=t·d), d, row_stride
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // 2D grid: n = t·d exceeds the 65,535-workgroup 1D cap at ~862 tokens on a 4864-wide FFN, which is
    // LINEAR in prompt length — the ceiling was the SwiGLU elementwise kernel, not attention.
    let i = gid.x + gid.y * info[2]; let n = info[0]; let d = info[1];
    if (i >= n) { return; }
    let row = i / d; let col = i % d;
    let g = gu[row * 2u * d + col];
    let u = gu[row * 2u * d + d + col];
    out[i] = (g / (1.0 + exp(-g))) * u;   // silu(g)·u
}
"#;

// Flash prefill: grid (nh, T). Workgroup (head=wg.x, query=wg.y) attends over causal keys 0..=query,
// processed in chunks of 2048 with **online softmax** (running max m_run, sum l_run, per-thread output
// accumulator accd), so any context length works with O(dh) state — never a [T,T] scores matrix, and
// no 2048 cap. m_run/l_run stay identical across threads (both derive from shared reductions).
const FLASH_ATTN_PREFILL_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        q:   array<f32>;   // [T, nh·dh]
@group(0) @binding(1) var<storage,read>        k:   array<f32>;   // [T, nkv·dh]
@group(0) @binding(2) var<storage,read>        v:   array<f32>;   // [T, nkv·dh]
@group(0) @binding(3) var<storage,read_write>  out: array<f32>;   // [T, nh·dh]
struct Info { a: vec4<u32>, b: vec4<u32> }         // a = (nh,nkv,dh,T); b.x = scale bits, b.y = key offset
@group(0) @binding(4) var<uniform>             info: Info;
var<workgroup> qs: array<f32, 128>;
var<workgroup> sc: array<f32, 2048>;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let nh = info.a.x; let nkv = info.a.y; let dh = info.a.z;
    let scale = bitcast<f32>(info.b.x);
    let head = wg.x; let qi = wg.y; let t = lid.x;
    let g = nh / nkv; let kvh = head / g;
    let s = info.b.y + qi + 1u;               // causal: query qi sits at position off+qi, keys 0..=off+qi
    let qbase = qi * nh * dh + head * dh; let kvbase = kvh * dh;
    if (t < dh) { qs[t] = q[qbase + t]; }
    workgroupBarrier();
    var m_run = -3.0e38; var l_run = 0.0; var accd = 0.0;   // running online-softmax state
    for (var c0 = 0u; c0 < s; c0 = c0 + 2048u) {
        let clen = min(2048u, s - c0);
        for (var i = t; i < clen; i = i + 128u) {
            var dot = 0.0; let kb = (c0 + i) * nkv * dh + kvbase;
            for (var d = 0u; d < dh; d = d + 1u) { dot = dot + qs[d] * k[kb + d]; }
            sc[i] = dot * scale;
        }
        workgroupBarrier();
        var cm = -3.0e38;
        for (var i = t; i < clen; i = i + 128u) { cm = max(cm, sc[i]); }
        red[t] = cm; workgroupBarrier();
        for (var stride = 64u; stride > 0u; stride = stride >> 1u) { if (t < stride) { red[t] = max(red[t], red[t + stride]); } workgroupBarrier(); }
        let m_new = max(m_run, red[0]); let corr = exp(m_run - m_new); workgroupBarrier();
        var cs = 0.0;
        for (var i = t; i < clen; i = i + 128u) { let e = exp(sc[i] - m_new); sc[i] = e; cs = cs + e; }
        red[t] = cs; workgroupBarrier();
        for (var stride = 64u; stride > 0u; stride = stride >> 1u) { if (t < stride) { red[t] = red[t] + red[t + stride]; } workgroupBarrier(); }
        l_run = l_run * corr + red[0];
        if (t < dh) {
            var a = 0.0;
            for (var i = 0u; i < clen; i = i + 1u) { a = a + sc[i] * v[(c0 + i) * nkv * dh + kvbase + t]; }
            accd = accd * corr + a;
        }
        m_run = m_new;
        workgroupBarrier();
    }
    if (t < dh) { out[qbase + t] = accd / l_run; }
}
"#;

const FUSED_ATTN_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        q:   array<f32>;   // [nh·dh]
@group(0) @binding(1) var<storage,read>        k:   array<f32>;   // [S, nkv·dh]
@group(0) @binding(2) var<storage,read>        v:   array<f32>;   // [S, nkv·dh]
@group(0) @binding(3) var<storage,read_write>  out: array<f32>;   // [nh·dh]
struct Info { a: vec4<u32>, b: vec4<u32> }         // a = (nh,nkv,dh,S); b.x = scale bits
@group(0) @binding(4) var<uniform>             info: Info;
var<workgroup> qs: array<f32, 128>;        // this head's query
var<workgroup> sc: array<f32, 2048>;       // scores over the S keys
var<workgroup> red: array<f32, 128>;       // reduction scratch
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let nh = info.a.x; let nkv = info.a.y; let dh = info.a.z; let s = info.a.w;
    let scale = bitcast<f32>(info.b.x);
    let head = wg.x; let t = lid.x;
    let g = nh / nkv; let kvh = head / g;
    let qbase = head * dh; let kvbase = kvh * dh;
    // load this head's query into shared
    if (t < dh) { qs[t] = q[qbase + t]; }
    workgroupBarrier();
    // Stream the S keys in 2048-key chunks with online softmax (running max m_run, sum l_run,
    // per-thread output accumulator accd) — O(dh) state, so any cache length works with no S cap.
    var m_run = -3.0e38; var l_run = 0.0; var accd = 0.0;
    for (var c0 = 0u; c0 < s; c0 = c0 + 2048u) {
        let clen = min(2048u, s - c0);
        for (var i = t; i < clen; i = i + 128u) {
            var dot = 0.0; let kb = (c0 + i) * nkv * dh + kvbase;
            for (var d = 0u; d < dh; d = d + 1u) { dot = dot + qs[d] * k[kb + d]; }
            sc[i] = dot * scale;
        }
        workgroupBarrier();
        var cm = -3.0e38;
        for (var i = t; i < clen; i = i + 128u) { cm = max(cm, sc[i]); }
        red[t] = cm; workgroupBarrier();
        for (var stride = 64u; stride > 0u; stride = stride >> 1u) { if (t < stride) { red[t] = max(red[t], red[t + stride]); } workgroupBarrier(); }
        let m_new = max(m_run, red[0]); let corr = exp(m_run - m_new); workgroupBarrier();
        var cs = 0.0;
        for (var i = t; i < clen; i = i + 128u) { let e = exp(sc[i] - m_new); sc[i] = e; cs = cs + e; }
        red[t] = cs; workgroupBarrier();
        for (var stride = 64u; stride > 0u; stride = stride >> 1u) { if (t < stride) { red[t] = red[t] + red[t + stride]; } workgroupBarrier(); }
        l_run = l_run * corr + red[0];
        if (t < dh) {
            var a = 0.0;
            for (var i = 0u; i < clen; i = i + 1u) { a = a + sc[i] * v[(c0 + i) * nkv * dh + kvbase + t]; }
            accd = accd * corr + a;
        }
        m_run = m_new;
        workgroupBarrier();
    }
    if (t < dh) { out[head * dh + t] = accd / l_run; }
}
"#;


// **Split-KV decode attention** (flash-decoding). Same math as FUSED_ATTN_WGSL, but the KV axis is
// partitioned across workgroups instead of walked serially inside one.
//
// The problem it solves: `fattn` dispatches (nh, 1, 1) — one workgroup per query head — and each
// workgroup loops the whole cache in 2048-key chunks. At batch 1 with a long context, that is 14-32
// workgroups on a device with hundreds of cores: almost entirely idle. Paged KV, continuous batching and
// batched decode all parallelise across SEQUENCES and do nothing here, because there is only one.
//
// Each workgroup now owns one (head, split) and emits an UNNORMALISED partial: the accumulator, plus the
// running max and sum needed to merge it. `FUSED_ATTN_COMBINE_WGSL` does the merge. That merge is the
// same rescale already used between chunks — `corr = exp(m_old - m_new)` — applied across partitions.
const FUSED_ATTN_SPLIT_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        q:    array<f32>;
@group(0) @binding(1) var<storage,read>        k:    array<f32>;
@group(0) @binding(2) var<storage,read>        v:    array<f32>;
@group(0) @binding(3) var<storage,read_write>  part: array<f32>;  // [nh, splits, dh+2]
struct Info { a: vec4<u32>, b: vec4<u32> }        // a=(nh,nkv,dh,S); b=(scale,splits,_,_)
@group(0) @binding(4) var<uniform>             info: Info;
var<workgroup> qs: array<f32, 128>;
var<workgroup> sc: array<f32, 2048>;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let nh = info.a.x; let nkv = info.a.y; let dh = info.a.z; let s = info.a.w;
    let scale = bitcast<f32>(info.b.x); let splits = info.b.y;
    let head = wg.x; let sp = wg.y; let t = lid.x;
    let g = nh / nkv; let kvh = head / g;
    let qbase = head * dh; let kvbase = kvh * dh;
    let pbase = (head * splits + sp) * (dh + 2u);

    // Contiguous key range for this split. Ranges partition [0, s) exactly, so every key is counted once.
    let per = (s + splits - 1u) / splits;
    let beg = sp * per;
    let end = min(s, beg + per);

    if (t < dh) { qs[t] = q[qbase + t]; }
    workgroupBarrier();

    var m_run = -3.0e38; var l_run = 0.0; var accd = 0.0;
    for (var c0 = beg; c0 < end; c0 = c0 + 2048u) {
        let clen = min(2048u, end - c0);
        for (var i = t; i < clen; i = i + 128u) {
            var dot = 0.0; let kb = (c0 + i) * nkv * dh + kvbase;
            for (var d = 0u; d < dh; d = d + 1u) { dot = dot + qs[d] * k[kb + d]; }
            sc[i] = dot * scale;
        }
        workgroupBarrier();
        var cm = -3.0e38;
        for (var i = t; i < clen; i = i + 128u) { cm = max(cm, sc[i]); }
        red[t] = cm; workgroupBarrier();
        for (var stride = 64u; stride > 0u; stride = stride >> 1u) { if (t < stride) { red[t] = max(red[t], red[t + stride]); } workgroupBarrier(); }
        let m_new = max(m_run, red[0]); let corr = exp(m_run - m_new); workgroupBarrier();
        var cs = 0.0;
        for (var i = t; i < clen; i = i + 128u) { let e = exp(sc[i] - m_new); sc[i] = e; cs = cs + e; }
        red[t] = cs; workgroupBarrier();
        for (var stride = 64u; stride > 0u; stride = stride >> 1u) { if (t < stride) { red[t] = red[t] + red[t + stride]; } workgroupBarrier(); }
        l_run = l_run * corr + red[0];
        if (t < dh) {
            var a = 0.0;
            for (var i = 0u; i < clen; i = i + 1u) { a = a + sc[i] * v[(c0 + i) * nkv * dh + kvbase + t]; }
            accd = accd * corr + a;
        }
        m_run = m_new;
        workgroupBarrier();
    }
    // UNNORMALISED — dividing by l_run here would lose the information the merge needs.
    if (t < dh) { part[pbase + t] = accd; }
    if (t == 0u) { part[pbase + dh] = m_run; part[pbase + dh + 1u] = l_run; }
}
"#;

// Merge the per-split partials. One workgroup per head; thread `t` owns output element `t`.
//
// An empty split (beg >= end, possible when splits does not divide S) leaves m = -3.0e38 and l = 0, so
// its weight `exp(m - M)` is 0 and it contributes nothing — no special case needed.
const FUSED_ATTN_COMBINE_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        part: array<f32>;  // [nh, splits, dh+2]
@group(0) @binding(1) var<storage,read_write>  out:  array<f32>;  // [nh·dh]
struct Info { a: vec4<u32> }                      // (nh, dh, splits, _)
@group(0) @binding(2) var<uniform>             info: Info;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let dh = info.a.y; let splits = info.a.z;
    let head = wg.x; let t = lid.x;
    if (t >= dh) { return; }
    let row = dh + 2u;
    var M = -3.0e38;
    for (var j = 0u; j < splits; j = j + 1u) { M = max(M, part[(head * splits + j) * row + dh]); }
    var L = 0.0; var A = 0.0;
    for (var j = 0u; j < splits; j = j + 1u) {
        let b = (head * splits + j) * row;
        let w = exp(part[b + dh] - M);
        L = L + part[b + dh + 1u] * w;
        A = A + part[b + t] * w;
    }
    out[head * dh + t] = A / L;
}
"#;

const TILED_MATMUL_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        a: array<f32>;   // [M,K]
@group(0) @binding(1) var<storage,read>        b: array<f32>;   // [K,N]
@group(0) @binding(2) var<storage,read_write>  out: array<f32>; // [M,N]
@group(0) @binding(3) var<storage,read>        info: array<u32>; // M,K,N
const TILE = 64u; const KT = 16u; const TW = 16u; // 16×16 threads, 4×4 each
var<workgroup> As: array<f32, 1024>; // 64×16
var<workgroup> Bs: array<f32, 1024>; // 16×64
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
    let m = info[0]; let k = info[1]; let n = info[2];
    let row0 = wid.y * TILE; let col0 = wid.x * TILE;
    let tr = (li / TW) * 4u; let tc = (li % TW) * 4u; // this thread's 4×4 micro-tile origin in the tile
    var acc: array<f32, 16>;
    for (var i = 0u; i < 16u; i++) { acc[i] = 0.0; }
    let ntiles = (k + KT - 1u) / KT;
    for (var t = 0u; t < ntiles; t++) {
        // 256 threads stage A[64×16] and B[16×64] = 1024 elems each → 4 loads per thread.
        for (var e = 0u; e < 4u; e++) {
            let ia = li + e * 256u;
            let ar = ia / KT; let ak = ia % KT;        // As is 64 rows × 16 cols
            let gr = row0 + ar; let gk = t * KT + ak;
            As[ia] = select(0.0, a[gr * k + gk], gr < m && gk < k);
            let br = ia / TILE; let bc = ia % TILE;     // Bs is 16 rows × 64 cols
            let gk2 = t * KT + br; let gc = col0 + bc;
            Bs[ia] = select(0.0, b[gk2 * n + gc], gk2 < k && gc < n);
        }
        workgroupBarrier();
        for (var kk = 0u; kk < KT; kk++) {
            var ra: array<f32, 4>; var rb: array<f32, 4>;
            for (var i = 0u; i < 4u; i++) { ra[i] = As[(tr + i) * KT + kk]; rb[i] = Bs[kk * TILE + tc + i]; }
            for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) { acc[i * 4u + j] = acc[i * 4u + j] + ra[i] * rb[j]; } }
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < 4u; i++) {
        for (var j = 0u; j < 4u; j++) {
            let r = row0 + tr + i; let c = col0 + tc + j;
            if (r < m && c < n) { out[r * n + c] = acc[i * 4u + j]; }
        }
    }
}
"#;

// info[4] = threads per grid row: a 1D dispatch caps at 65535 workgroups = 4.19M threads, which a
// 2048³ matmul (4.19M outputs) reaches exactly, so the grid is 2D and idx is reconstructed here.
// Register-tiled GEMM: one thread computes a **1×8** row segment. It loads each A value once per k
// and reuses it across 8 output columns (8 FMAs), so the A-load instruction count drops 8× and the
// 8 independent accumulators give the scheduler ILP to hide latency. No shared memory, no barriers —
// it leans on the Apple GPU's caches (which already serve the reuse) rather than fighting them, which
// is why hand-tiling with barriers lost. 2D grid: outputs = m·(n/8), which can exceed the 1D cap.
const MATMUL_RT_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        a: array<f32>;   // [M,K]
@group(0) @binding(1) var<storage,read>        b: array<f32>;   // [K,N]
@group(0) @binding(2) var<storage,read_write>  out: array<f32>; // [M,N]
@group(0) @binding(3) var<storage,read>        info: array<u32>; // M,K,N, row_stride
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let m = info[0]; let k = info[1]; let n = info[2];
    let blocks = n / 8u;                       // columns are handled 8 at a time (n multiple of 8)
    let idx = gid.x + gid.y * info[3];
    if (idx >= m * blocks) { return; }
    let i = idx / blocks; let j0 = (idx % blocks) * 8u;
    let ao = i * k;
    var acc = array<f32, 8>();
    for (var l = 0u; l < k; l++) {
        let av = a[ao + l];                    // one load, reused 8×
        let bo = l * n + j0;
        for (var jj = 0u; jj < 8u; jj++) { acc[jj] = acc[jj] + av * b[bo + jj]; }
    }
    for (var jj = 0u; jj < 8u; jj++) { out[i * n + j0 + jj] = acc[jj]; }
}
"#;

const MATMUL_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        a: array<f32>;   // [batch, m, k]
@group(0) @binding(1) var<storage,read>        b: array<f32>;   // [batch, k, n]
@group(0) @binding(2) var<storage,read_write>  out: array<f32>; // [batch, m, n]
@group(0) @binding(3) var<storage,read>        info: array<u32>; // batch, m, k, n, row_stride
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * info[4]; let batch = info[0]; let m = info[1]; let k = info[2]; let n = info[3];
    if (idx >= batch * m * n) { return; }
    let j = idx % n; let i = (idx / n) % m; let bt = idx / (m * n);
    let ao = bt * m * k + i * k; let bo = bt * k * n;
    var acc = 0.0;
    for (var l: u32 = 0u; l < k; l = l + 1u) { acc = acc + a[ao + l] * b[bo + l * n + j]; }
    out[idx] = acc;
}
"#;

/// Read-bandwidth probe: stream a buffer that is far larger than any cache and do only enough
/// arithmetic to keep the loads live. Isolates *memory* throughput from the ALU work a real kernel
/// layers on top, which is the only way to tell a bandwidth wall from an ALU wall.
/// `per_thread` = 1 reads scalar u32s, 4 reads vec4<u32>. Returns (seconds, bytes).
pub async fn probe_read_bandwidth(ctx: &Arc<Context>, bytes: usize, per_thread: u32) -> (f64, usize) {
    let words = bytes / 4;
    let src = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bw.src"), size: (words * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let nwg = 16384usize; // enough workgroups to fill the machine; each strides over the buffer
    let out = empty(ctx, nwg);
    // `per_thread` selects the variant: 1 = scalar wg64 (the original), 4 = vec4 wg64,
    // 256/1024 = scalar at that workgroup size. Apple GPUs run 32-wide SIMD groups, so a 64-thread
    // workgroup is only two of them and may not hide memory latency — worth measuring rather than
    // assuming, since the ceiling this probe reports is load-bearing for Ferric's positioning.
    let (wgsl_owned, unit);
    match per_thread {
        4 => { wgsl_owned = BW_VEC4_WGSL.to_string(); unit = words / 4; }
        n if n >= 128 => {
            wgsl_owned = BW_SCALAR_WGSL.replace("64u", &format!("{n}u")).replace("workgroup_size(64)", &format!("workgroup_size({n})")).replace("array<u32, 64>", &format!("array<u32, {n}>"));
            unit = words;
        }
        _ => { wgsl_owned = BW_SCALAR_WGSL.to_string(); unit = words; }
    }
    let wgsl: &str = &wgsl_owned;
    let info = unibuf(ctx, &[unit as u32, nwg as u32, 0, 0]);
    // warm (shader compile + first touch)
    run(ctx, wgsl, "bw", &[&src, &out, &info], (nwg as u32, 1, 1));
    let _ = readback(ctx, &out, 1).await;
    let reps = 3;
    let t0 = std::time::Instant::now();
    for _ in 0..reps { run(ctx, wgsl, "bw", &[&src, &out, &info], (nwg as u32, 1, 1)); }
    let _ = readback(ctx, &out, 1).await;
    ((t0.elapsed().as_secs_f64()) / reps as f64, words * 4)
}

const BW_SCALAR_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>       src:  array<u32>;
@group(0) @binding(1) var<storage,read_write> out:  array<f32>;
@group(0) @binding(2) var<uniform>            info: vec4<u32>; // n_units, n_workgroups
var<workgroup> partial: array<u32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = info.x; let nwg = info.y;
    // Each workgroup takes a contiguous slab; within it threads read consecutive words.
    let per = (n + nwg - 1u) / nwg;
    let start = wg.x * per;
    var acc = 0u;
    for (var i: u32 = start + lid.x; i < min(start + per, n); i = i + 64u) { acc = acc + src[i]; }
    partial[lid.x] = acc;
    workgroupBarrier();
    if (lid.x == 0u) {
        var s = 0u;
        for (var j: u32 = 0u; j < 64u; j = j + 1u) { s = s + partial[j]; }
        out[wg.x] = f32(s);   // consumed, so the reads can't be optimized away
    }
}
"#;

const BW_VEC4_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>       src:  array<vec4<u32>>;
@group(0) @binding(1) var<storage,read_write> out:  array<f32>;
@group(0) @binding(2) var<uniform>            info: vec4<u32>; // n_units (vec4s), n_workgroups
var<workgroup> partial: array<u32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = info.x; let nwg = info.y;
    let per = (n + nwg - 1u) / nwg;
    let start = wg.x * per;
    var acc = 0u;
    for (var i: u32 = start + lid.x; i < min(start + per, n); i = i + 64u) {
        let v = src[i];
        acc = acc + v.x + v.y + v.z + v.w;
    }
    partial[lid.x] = acc;
    workgroupBarrier();
    if (lid.x == 0u) {
        var s = 0u;
        for (var j: u32 = 0u; j < 64u; j = j + 1u) { s = s + partial[j]; }
        out[wg.x] = f32(s);
    }
}
"#;

// ---- lightweight GPU profiler: force a device sync, then attribute the elapsed wall time to a
// named bucket. Off unless FERRIC_PROFILE is set. Perturbs timing (it serializes the pipeline), so
// it measures *where* work is, not the fastest achievable — exactly what's needed to pick a target.
thread_local! {
    static PROF: std::cell::RefCell<(std::collections::BTreeMap<String, f64>, Option<std::time::Instant>)>
        = std::cell::RefCell::new((std::collections::BTreeMap::new(), None));
}

/// Block until the GPU has finished all submitted work.
pub fn device_sync(ctx: &Context) { let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely()); }

/// Sync, then charge the time since the previous mark to `label`. First call in a region just
/// starts the clock. No-op unless FERRIC_PROFILE is set.
pub fn prof(ctx: &Context, label: &str) {
    if std::env::var("FERRIC_PROFILE").is_err() { return; }
    device_sync(ctx);
    PROF.with(|c| {
        let mut b = c.borrow_mut();
        let now = std::time::Instant::now();
        if let Some(prev) = b.1 {
            let dt = now.duration_since(prev).as_secs_f64() * 1e3;
            *b.0.entry(label.to_string()).or_insert(0.0) += dt;
        }
        b.1 = Some(now);
    });
}

/// Print the accumulated buckets (descending) and reset. No-op unless FERRIC_PROFILE is set.
pub fn prof_report() {
    if std::env::var("FERRIC_PROFILE").is_err() { return; }
    PROF.with(|c| {
        let mut b = c.borrow_mut();
        let mut v: Vec<_> = b.0.iter().map(|(k, &t)| (k.clone(), t)).collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let total: f64 = v.iter().map(|(_, t)| t).sum();
        eprintln!("  ── profile (ms, {total:.1} total) ──");
        for (k, t) in v { eprintln!("    {k:<16} {t:8.1}  {:4.1}%", 100.0 * t / total); }
        b.0.clear(); b.1 = None;
    });
}

/// Spike/validation for the `subgroups` feature: 64 threads contribute their index; each subgroup
/// sums via `subgroupAdd` (a hardware warp reduction), lane 0 of each subgroup atomic-adds its
/// partial, thread 0 writes the total. Correct total = sum(0..64) = 2016. Confirms the primitive
/// that will replace the split-K barrier-tree reduction. Returns out[0].
pub async fn run_subgroup_sum_test(ctx: &Arc<Context>) -> f32 {
    let out = empty(ctx, 1);
    run(ctx, SUBGROUP_SUM_WGSL, "sg_sum", &[&out], (1, 1, 1));
    readback(ctx, &out, 1).await[0]
}

const SUBGROUP_SUM_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read_write> out: array<f32>;
var<workgroup> total: atomic<u32>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(subgroup_invocation_id) sglid: u32) {
    if (lid.x == 0u) { atomicStore(&total, 0u); }
    workgroupBarrier();
    let s = subgroupAdd(lid.x);            // sum of lid.x within this subgroup
    if (sglid == 0u) { atomicAdd(&total, s); }
    workgroupBarrier();
    if (lid.x == 0u) { out[0] = f32(atomicLoad(&total)); }
}
"#;

/// Spike: an 8×8 f32 matmul C = A·B on the **hardware matrix unit** via WGSL `coop_mat` (lowers to
/// Metal simdgroup_matrix / Vulkan cooperative-matrix → tensor cores). Proves the tensor-core path
/// compiles + runs + is correct through our fork before building a full tiled GEMM on it. `a`/`b` are
/// row-major 8×8; returns C (64 f32). One subgroup cooperates on the tile.
pub async fn run_coop_matmul_test(ctx: &Arc<Context>, a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), 64); assert_eq!(b.len(), 64);
    let ab = Tensor::from_vec(ctx, a, &[8, 8]);
    let bb = Tensor::from_vec(ctx, b, &[8, 8]);
    let cb = empty(ctx, 64); // zero-initialized accumulator
    run(ctx, COOP_MATMUL_WGSL, "coop_mm", &[ab.buf.as_ref(), bb.buf.as_ref(), &cb], (1, 1, 1));
    readback(ctx, &cb, 64).await
}

const COOP_MATMUL_WGSL: &str = r#"
enable wgpu_cooperative_matrix;
@group(0) @binding(0) var<storage,read>       a: array<f32>;
@group(0) @binding(1) var<storage,read>       b: array<f32>;
@group(0) @binding(2) var<storage,read_write> c: array<f32>;
@compute @workgroup_size(32)
fn main() {
    let ma = coopLoadT<coop_mat8x8<f32, A>>(&a[0], 8u);
    let mb = coopLoadT<coop_mat8x8<f32, B>>(&b[0], 8u);
    var mc = coopLoadT<coop_mat8x8<f32, C>>(&c[0], 8u);
    mc = coopMultiplyAdd(ma, mb, mc);
    coopStoreT(mc, &c[0], 8u);
}
"#;

impl Tensor {
    /// f32 GEMM C=A·B on the **hardware matrix unit** via cooperative-matrix 8×8 tiles: one subgroup
    /// accumulates an 8×8 output tile across the K dimension with `coopMultiplyAdd`. Requires M,K,N
    /// multiples of 8 and `ctx.coop_matrix`; the caller falls back to the naive kernel otherwise.
    /// fp-order differs from the scalar kernels (hardware reduction), so this is a fast-path, not the
    /// bit-identical default. **8×8 is the portable tile size**: Metal's `simdgroup_matrix<f32>` is
    /// 8×8 only (no `simdgroup_float16x16`), so `coop_mat16x16` crashes MSL — don't use 16×16 for f32.
    pub fn matmul_coop(&self, other: &Tensor) -> Tensor {
        let (m, k) = (self.shape[self.rank() - 2], self.shape[self.rank() - 1]);
        let n = other.shape[other.rank() - 1];
        assert!(m % 8 == 0 && k % 8 == 0 && n % 8 == 0, "matmul_coop needs M,K,N multiples of 8");
        let (a, b) = (self.contiguous(), other.contiguous());
        let out = empty(&self.ctx, m * n); // zeroed accumulator
        // Register-blocked (2×2 of 8×8 tiles per workgroup) when M,N are 16-aligned: each subgroup
        // reuses 2 A-tiles + 2 B-tiles across 4 MMAs (half the loads per MMA), so it's compute-denser.
        if m % 16 == 0 && n % 16 == 0 {
            run(&self.ctx, COOP_GEMM_RB_WGSL, "coop_gemm_rb",
                &[a.buf.as_ref(), b.buf.as_ref(), &out, &unibuf(&self.ctx, &[m as u32, k as u32, n as u32, 0])],
                ((n / 16) as u32, (m / 16) as u32, 1));
        } else {
            run(&self.ctx, COOP_GEMM_WGSL, "coop_gemm",
                &[a.buf.as_ref(), b.buf.as_ref(), &out, &unibuf(&self.ctx, &[m as u32, k as u32, n as u32, 0])],
                ((n / 8) as u32, (m / 8) as u32, 1));
        }
        Tensor::from_parts(&self.ctx, out, vec![m, n])
    }

    /// **NVIDIA / Intel tensor-core GEMM** (`coop16_ok()` fabrics). Those vendors enumerate only
    /// f16-input cooperative-matrix configs (A=B=f16, C=f32) at 16×16 — never the 8×8 f32 the Metal
    /// path uses — so this converts A,B to f16 and accumulates in f32 on the matrix unit. Mixed
    /// precision → NOT bit-identical (f16 rounding on the inputs), an opt-in fast path. C=A·B.
    pub fn matmul_coop16(&self, other: &Tensor) -> Tensor {
        let (m, k) = (self.shape[self.rank() - 2], self.shape[self.rank() - 1]);
        let n = other.shape[other.rank() - 1];
        assert!(m % 16 == 0 && k % 16 == 0 && n % 16 == 0, "matmul_coop16 needs M,K,N multiples of 16");
        let ah = self.contiguous().to_half(dtype::DType::F16);
        let bh = other.contiguous().to_half(dtype::DType::F16);
        let out = empty(&self.ctx, m * n); // zeroed f32 accumulator
        // Register-blocked (2×2 of 16×16 tiles / workgroup) when M,N are 32-aligned — each subgroup
        // reuses 2 A-tiles + 2 B-tiles across 4 MMAs, ~halving loads per MMA. Else the single-tile path.
        if m % 32 == 0 && n % 32 == 0 {
            run(&self.ctx, COOP_GEMM16_RB_WGSL, "coop_gemm16_rb",
                &[ah.buffer(), bh.buffer(), &out, &unibuf(&self.ctx, &[m as u32, k as u32, n as u32, 0])],
                ((n / 32) as u32, (m / 32) as u32, 1));
        } else {
            run(&self.ctx, COOP_GEMM16_WGSL, "coop_gemm16",
                &[ah.buffer(), bh.buffer(), &out, &unibuf(&self.ctx, &[m as u32, k as u32, n as u32, 0])],
                ((n / 16) as u32, (m / 16) as u32, 1));
        }
        Tensor::from_parts(&self.ctx, out, vec![m, n])
    }
}

// Register-blocked 16×16 f16 coop GEMM: one workgroup (subgroup) owns a 32×32 output block = 2×2 grid
// of 16×16 tiles in 4 f32 accumulators. Per K-step loads 2 A-tiles (top/bottom 16 rows) + 2 B-tiles
// (left/right 16 cols) and issues 4 coopMultiplyAdd, reusing each loaded tile twice. Same shape lesson
// as the Metal f32 RB (2×2 sweet spot); f16 A/B, f32 accumulate — the NVIDIA tensor-core config.
const COOP_GEMM16_RB_WGSL: &str = r#"
enable wgpu_cooperative_matrix;
enable f16;
@group(0) @binding(0) var<storage,read>       a: array<f16>;
@group(0) @binding(1) var<storage,read>       b: array<f16>;
@group(0) @binding(2) var<storage,read_write> c: array<f32>;
@group(0) @binding(3) var<uniform>            dims: vec4<u32>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3<u32>) {
    let kk = dims.y; let nn = dims.z;
    let r0 = wid.y * 32u; let r1 = r0 + 16u;
    let c0 = wid.x * 32u; let c1 = c0 + 16u;
    let i00 = r0 * nn + c0; let i01 = r0 * nn + c1; let i10 = r1 * nn + c0; let i11 = r1 * nn + c1;
    var a00 = coopLoadT<coop_mat16x16<f32, C>>(&c[i00], nn);
    var a01 = coopLoadT<coop_mat16x16<f32, C>>(&c[i01], nn);
    var a10 = coopLoadT<coop_mat16x16<f32, C>>(&c[i10], nn);
    var a11 = coopLoadT<coop_mat16x16<f32, C>>(&c[i11], nn);
    for (var k: u32 = 0u; k < kk; k = k + 16u) {
        let ja0 = r0 * kk + k; let ja1 = r1 * kk + k; let jb0 = k * nn + c0; let jb1 = k * nn + c1;
        let ma0 = coopLoadT<coop_mat16x16<f16, A>>(&a[ja0], kk);
        let ma1 = coopLoadT<coop_mat16x16<f16, A>>(&a[ja1], kk);
        let mb0 = coopLoadT<coop_mat16x16<f16, B>>(&b[jb0], nn);
        let mb1 = coopLoadT<coop_mat16x16<f16, B>>(&b[jb1], nn);
        a00 = coopMultiplyAdd(ma0, mb0, a00);
        a01 = coopMultiplyAdd(ma0, mb1, a01);
        a10 = coopMultiplyAdd(ma1, mb0, a10);
        a11 = coopMultiplyAdd(ma1, mb1, a11);
    }
    coopStoreT(a00, &c[i00], nn);
    coopStoreT(a01, &c[i01], nn);
    coopStoreT(a10, &c[i10], nn);
    coopStoreT(a11, &c[i11], nn);
}
"#;

// 16×16 f16-input coop GEMM for NVIDIA tensor cores / Intel XMX: one workgroup (one subgroup, 32
// lanes) owns a 16×16 output tile, streams K in steps of 16 loading f16 A/B tiles, accumulates in an
// f32 coop matrix. This is the ONLY coop shape/type those vendors support (verified by querying
// VkCooperativeMatrixPropertiesKHR: A=B=f16, C=f32, M=N=K=16); the 8×8-f32 kernel matches nothing
// there and executes as zeros. Metal keeps the exact-f32 8×8 path.
const COOP_GEMM16_WGSL: &str = r#"
enable wgpu_cooperative_matrix;
enable f16;
@group(0) @binding(0) var<storage,read>       a: array<f16>;   // [M,K] row-major f16
@group(0) @binding(1) var<storage,read>       b: array<f16>;   // [K,N] row-major f16
@group(0) @binding(2) var<storage,read_write> c: array<f32>;   // [M,N] f32 (zeroed)
@group(0) @binding(3) var<uniform>            dims: vec4<u32>; // M, K, N, _
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3<u32>) {
    let kk = dims.y; let nn = dims.z;
    let trow = wid.y * 16u; let tcol = wid.x * 16u;
    let ci = trow * nn + tcol;                    // let-bind coop pointer indices (naga SPIR-V caching)
    var acc = coopLoadT<coop_mat16x16<f32, C>>(&c[ci], nn);
    for (var k: u32 = 0u; k < kk; k = k + 16u) {
        let ai = trow * kk + k; let bi = k * nn + tcol;
        let ma = coopLoadT<coop_mat16x16<f16, A>>(&a[ai], kk);
        let mb = coopLoadT<coop_mat16x16<f16, B>>(&b[bi], nn);
        acc = coopMultiplyAdd(ma, mb, acc);
    }
    coopStoreT(acc, &c[ci], nn);
}
"#;

// Register-blocked coop GEMM: one workgroup owns a 16×16 output block = a 2×2 grid of 8×8 tiles, held
// in 4 accumulators. **2×2 is the measured sweet spot on the M5**: a 4×4 grid (16 accumulators + 4+4
// operand tiles = 24 coop matrices/subgroup) spills registers and runs ~50× slower (9500 → 155 GFLOP/s). Per K-step it loads 2 A-tiles (top/bottom 8 rows) and 2 B-tiles (left/right 8
// cols) and issues 4 coopMultiplyAdd — reusing each loaded tile twice, halving loads per MMA.
const COOP_GEMM_RB_WGSL: &str = r#"
enable wgpu_cooperative_matrix;
@group(0) @binding(0) var<storage,read>       a: array<f32>;
@group(0) @binding(1) var<storage,read>       b: array<f32>;
@group(0) @binding(2) var<storage,read_write> c: array<f32>;
@group(0) @binding(3) var<uniform>            dims: vec4<u32>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3<u32>) {
    let kk = dims.y; let nn = dims.z;
    let r0 = wid.y * 16u; let r1 = r0 + 8u;
    let c0 = wid.x * 16u; let c1 = c0 + 8u;
    // Every coop pointer index is let-bound: the forked naga SPIR-V backend panics
    // ("Expression is not cached", write_bounds_check under the Unchecked policy) when a coopLoad/
    // coopStore pointer arg is indexed by an inline compound expression. This is what kept the RB
    // kernel Metal-only — MSL is unaffected; Vulkan/SPIR-V is not. Same fix as COOP_GEMM_WGSL.
    let i00 = r0 * nn + c0; let i01 = r0 * nn + c1; let i10 = r1 * nn + c0; let i11 = r1 * nn + c1;
    var a00 = coopLoadT<coop_mat8x8<f32, C>>(&c[i00], nn);
    var a01 = coopLoadT<coop_mat8x8<f32, C>>(&c[i01], nn);
    var a10 = coopLoadT<coop_mat8x8<f32, C>>(&c[i10], nn);
    var a11 = coopLoadT<coop_mat8x8<f32, C>>(&c[i11], nn);
    for (var k: u32 = 0u; k < kk; k = k + 8u) {
        let ja0 = r0 * kk + k; let ja1 = r1 * kk + k; let jb0 = k * nn + c0; let jb1 = k * nn + c1;
        let ma0 = coopLoadT<coop_mat8x8<f32, A>>(&a[ja0], kk);
        let ma1 = coopLoadT<coop_mat8x8<f32, A>>(&a[ja1], kk);
        let mb0 = coopLoadT<coop_mat8x8<f32, B>>(&b[jb0], nn);
        let mb1 = coopLoadT<coop_mat8x8<f32, B>>(&b[jb1], nn);
        a00 = coopMultiplyAdd(ma0, mb0, a00);
        a01 = coopMultiplyAdd(ma0, mb1, a01);
        a10 = coopMultiplyAdd(ma1, mb0, a10);
        a11 = coopMultiplyAdd(ma1, mb1, a11);
    }
    coopStoreT(a00, &c[i00], nn);
    coopStoreT(a01, &c[i01], nn);
    coopStoreT(a10, &c[i10], nn);
    coopStoreT(a11, &c[i11], nn);
}
"#;

const COOP_GEMM_WGSL: &str = r#"
enable wgpu_cooperative_matrix;
@group(0) @binding(0) var<storage,read>       a: array<f32>;   // [M,K] row-major
@group(0) @binding(1) var<storage,read>       b: array<f32>;   // [K,N] row-major
@group(0) @binding(2) var<storage,read_write> c: array<f32>;   // [M,N] (zeroed)
@group(0) @binding(3) var<uniform>            dims: vec4<u32>; // M, K, N, _
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3<u32>) {
    let mm = dims.x; let kk = dims.y; let nn = dims.z;
    let trow = wid.y * 8u; let tcol = wid.x * 8u;
    let ci = trow * nn + tcol;                    // let-bind indices so the SPIR-V backend caches them
    var acc = coopLoadT<coop_mat8x8<f32, C>>(&c[ci], nn);
    for (var k: u32 = 0u; k < kk; k = k + 8u) {
        let ai = trow * kk + k;
        let bi = k * nn + tcol;
        let ma = coopLoadT<coop_mat8x8<f32, A>>(&a[ai], kk);
        let mb = coopLoadT<coop_mat8x8<f32, B>>(&b[bi], nn);
        acc = coopMultiplyAdd(ma, mb, acc);
    }
    coopStoreT(acc, &c[ci], nn);
}
"#;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod reduce_tests {
    use super::*;

    /// Staged large-axis reduction vs exact expectations — the sizes that used to run on one thread.
    #[test]
    fn large_axis_reductions_are_exact_and_parallel() {
        let Ok(ctx) = pollster::block_on(Context::new()) else {
            eprintln!("no GPU — skipping");
            return;
        };
        let ctx = std::sync::Arc::new(ctx);
        // scalar sum over 8M elements (multi-stage: 8M → 2048 → final)
        let n = 8 * 1024 * 1024;
        let t = Tensor::from_vec(&ctx, &vec![0.25f32; n], &[n]);
        let s = pollster::block_on(t.sum(&[0], false).to_vec())[0];
        assert_eq!(s, 0.25 * n as f32, "8M scalar sum");
        // max with a planted needle (staged max path)
        let mut v = vec![-1.0f32; n];
        v[5_000_017] = 42.5;
        let t = Tensor::from_vec(&ctx, &v, &[n]);
        let m = pollster::block_on(t.max(&[0], false).to_vec())[0];
        assert_eq!(m, 42.5, "8M scalar max");
        // 2D: reduce a large axis with outer kept — [8, 1<<20] sum over axis 1
        let (o, r) = (8usize, 1 << 20);
        let v: Vec<f32> = (0..o * r).map(|i| ((i / r) + 1) as f32 * 1e-3).collect();
        let t = Tensor::from_vec(&ctx, &v, &[o, r]);
        let s = pollster::block_on(t.sum(&[1], false).to_vec());
        for (i, &x) in s.iter().enumerate() {
            let want = (i + 1) as f32 * 1e-3 * r as f32;
            assert!((x - want).abs() < want * 1e-4, "row {i}: {x} vs {want}");
        }
        // small axes must still hit the single-pass path and stay exact
        let t = Tensor::from_vec(&ctx, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        assert_eq!(pollster::block_on(t.sum(&[1], false).to_vec()), vec![6.0, 15.0]);
        assert_eq!(pollster::block_on(t.max(&[0], false).to_vec()), vec![4.0, 5.0, 6.0]);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod conv_tests {
    use super::*;

    fn cpu_conv2d(
        x: &[f32], w: &[f32], n: usize, h: usize, wd: usize, c: usize,
        kh: usize, kw: usize, o: usize, stride: (usize, usize), pad: (usize, usize),
    ) -> Vec<f32> {
        let ho = (h + 2 * pad.0 - kh) / stride.0 + 1;
        let wo = (wd + 2 * pad.1 - kw) / stride.1 + 1;
        let mut out = vec![0.0f32; n * ho * wo * o];
        for b in 0..n {
            for yo in 0..ho {
                for xo in 0..wo {
                    for oc in 0..o {
                        let mut acc = 0.0f32;
                        for ky in 0..kh {
                            let yi = (yo * stride.0 + ky) as isize - pad.0 as isize;
                            if yi < 0 || yi >= h as isize { continue; }
                            for kx in 0..kw {
                                let xi = (xo * stride.1 + kx) as isize - pad.1 as isize;
                                if xi < 0 || xi >= wd as isize { continue; }
                                for ci in 0..c {
                                    acc += x[((b * h + yi as usize) * wd + xi as usize) * c + ci]
                                        * w[((ky * kw + kx) * c + ci) * o + oc];
                                }
                            }
                        }
                        out[((b * ho + yo) * wo + xo) * o + oc] = acc;
                    }
                }
            }
        }
        out
    }

    /// The portable conv2d against a CPU oracle: 1x1 identity, 3x3 same-pad, strided, batched,
    /// asymmetric kernel + rectangular input.
    #[test]
    fn conv2d_matches_the_cpu_oracle() {
        let Ok(ctx) = pollster::block_on(Context::new()) else {
            eprintln!("no GPU — skipping");
            return;
        };
        let ctx = std::sync::Arc::new(ctx);
        let check = |n: usize, h: usize, wd: usize, c: usize, kh: usize, kw: usize, o: usize,
                     stride: (usize, usize), pad: (usize, usize)| {
            let x: Vec<f32> = (0..n * h * wd * c).map(|i| 0.1 * (((i + 3) % 11) as f32 - 5.0)).collect();
            let w: Vec<f32> = (0..kh * kw * c * o).map(|i| 0.1 * (((i + 5) % 7) as f32 - 3.0)).collect();
            let xt = Tensor::from_vec(&ctx, &x, &[n, h, wd, c]);
            let wt = Tensor::from_vec(&ctx, &w, &[kh, kw, c, o]);
            let got = pollster::block_on(xt.conv2d(&wt, stride, pad).to_vec());
            let want = cpu_conv2d(&x, &w, n, h, wd, c, kh, kw, o, stride, pad);
            let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 1e-4, "n={n} h={h} w={wd} c={c} k={kh}x{kw} o={o} s={stride:?} p={pad:?}: err {err}");
        };
        // 1x1 identity kernel passes channels through
        {
            let (h, wd, c) = (5usize, 4usize, 3usize);
            let x: Vec<f32> = (0..h * wd * c).map(|i| i as f32 * 0.1).collect();
            let mut eye = vec![0.0f32; c * c];
            for i in 0..c { eye[i * c + i] = 1.0; }
            let xt = Tensor::from_vec(&ctx, &x, &[1, h, wd, c]);
            let wt = Tensor::from_vec(&ctx, &eye, &[1, 1, c, c]);
            let got = pollster::block_on(xt.conv2d(&wt, (1, 1), (0, 0)).to_vec());
            assert_eq!(got, x, "1x1 identity conv must pass through");
        }
        check(1, 8, 8, 4, 3, 3, 8, (1, 1), (1, 1)); // 3x3 same-pad
        check(2, 9, 7, 3, 3, 3, 5, (2, 2), (1, 1)); // strided + batch + rectangular
        check(1, 6, 6, 2, 5, 3, 4, (1, 1), (2, 1)); // asymmetric kernel + pads
        check(2, 16, 16, 8, 3, 3, 16, (1, 1), (1, 1)); // a real CNN-ish layer
        check(2, 9, 7, 8, 3, 3, 4, (2, 2), (1, 1)); // strided, by four
        check(1, 6, 5, 4, 5, 3, 12, (1, 2), (2, 1)); // asymmetric, by four
        check(1, 3, 2, 4, 4, 4, 4, (1, 1), (2, 3)); // a kernel wider than the picture
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod conv_grad_tests {
    use super::*;

    /// Finite-difference check of BOTH conv gradients on an asymmetric strided padded case —
    /// loss = Σ conv(x, w)², perturb every element of w and of x.
    #[test]
    fn conv2d_gradients_match_finite_differences() {
        let Ok(ctx) = pollster::block_on(Context::new()) else {
            eprintln!("no GPU — skipping");
            return;
        };
        let ctx = std::sync::Arc::new(ctx);
        let (n, h, w, c, kh, kw, o) = (2usize, 5usize, 4usize, 2usize, 3usize, 2usize, 3usize);
        let (stride, pad) = ((2usize, 1usize), (1usize, 1usize));
        let x0: Vec<f32> = (0..n * h * w * c).map(|i| ((i as f32 * 0.7 + 1.0).sin()) * 0.5).collect();
        let w0: Vec<f32> = (0..kh * kw * c * o).map(|i| ((i as f32 * 0.9 + 2.0).sin()) * 0.5).collect();

        let loss_of = |xv: &[f32], wv: &[f32]| -> f32 {
            let xt = Tensor::from_vec(&ctx, xv, &[n, h, w, c]);
            let wt = Tensor::from_vec(&ctx, wv, &[kh, kw, c, o]);
            let y = xt.conv2d(&wt, stride, pad);
            let ns = y.rank();
            pollster::block_on(y.mul(&y).sum(&(0..ns).collect::<Vec<_>>(), false).to_vec())[0]
        };

        // autograd gradients
        let xv = crate::Var::leaf(Tensor::from_vec(&ctx, &x0, &[n, h, w, c]));
        let wv = crate::Var::leaf(Tensor::from_vec(&ctx, &w0, &[kh, kw, c, o]));
        let y = xv.conv2d(&wv, stride, pad);
        let loss = y.mul(&y).sum_all();
        loss.backward();
        let gx = pollster::block_on(xv.grad().unwrap().to_vec());
        let gw = pollster::block_on(wv.grad().unwrap().to_vec());

        let eps = 1e-3;
        let fd_check = |base_x: &[f32], base_w: &[f32], grads: &[f32], which_w: bool, label: &str| {
            let mut max_rel = 0.0f32;
            let count = if which_w { base_w.len() } else { base_x.len() };
            for i in 0..count {
                let (mut xp, mut wp) = (base_x.to_vec(), base_w.to_vec());
                let (mut xm, mut wm) = (base_x.to_vec(), base_w.to_vec());
                if which_w {
                    wp[i] += eps;
                    wm[i] -= eps;
                } else {
                    xp[i] += eps;
                    xm[i] -= eps;
                }
                let num = (loss_of(&xp, &wp) - loss_of(&xm, &wm)) / (2.0 * eps);
                let rel = (num - grads[i]).abs() / num.abs().max(1.0);
                max_rel = max_rel.max(rel);
            }
            assert!(max_rel < 1e-2, "{label}: max rel err {max_rel}");
            eprintln!("{label}: max rel err {max_rel:.2e}");
        };
        fd_check(&x0, &w0, &gw, true, "dW vs finite differences");
        fd_check(&x0, &w0, &gx, false, "dX vs finite differences");
    }

    /// End to end: a conv layer actually TRAINS — fit a fixed target with Adam, loss must fall.
    #[test]
    fn conv2d_layer_trains() {
        let Ok(ctx) = pollster::block_on(Context::new()) else {
            return;
        };
        let ctx = std::sync::Arc::new(ctx);
        let (n, hw, c, o) = (2usize, 8usize, 3usize, 4usize);
        let x0: Vec<f32> = (0..n * hw * hw * c).map(|i| ((i as f32 * 0.31).sin()) * 0.5).collect();
        let tgt: Vec<f32> = (0..n * hw * hw * o).map(|i| ((i as f32 * 0.17).cos()) * 0.1).collect();
        let xt = Tensor::from_vec(&ctx, &x0, &[n, hw, hw, c]);
        let yt = Tensor::from_vec(&ctx, &tgt, &[n, hw, hw, o]);
        let mut params = vec![Tensor::from_vec(&ctx, &vec![0.05f32; 3 * 3 * c * o], &[3, 3, c, o])];
        let mut adam = crate::Adam::new(&params, 5e-3);
        let mut first = 0.0;
        let mut last = 0.0;
        for step in 0..30 {
            let xv = crate::Var::leaf(xt.clone());
            let yv = crate::Var::leaf(yt.clone());
            let wv = crate::Var::leaf(params[0].clone());
            let e = xv.conv2d(&wv, (1, 1), (1, 1)).sub(&yv);
            let loss = e.mul(&e).mean(&[0]).sum_all();
            loss.backward();
            let l = pollster::block_on(loss.value().to_vec())[0];
            if step == 0 {
                first = l;
            }
            last = l;
            let grads = vec![wv.grad().unwrap()];
            adam.step(&mut params, &grads);
        }
        assert!(last < first * 0.5, "conv training must reduce loss: {first} → {last}");
        eprintln!("conv fit: loss {first:.5} → {last:.5}");
    }
}

/// The Mamba-2 scan against a plain-Rust reference of the same recurrence.
///
/// Written before the checkpoint plumbing, and deliberately independent of it: this fixes the meaning
/// of `ssm_scan` so that when a real model produces wrong text, the scan is already excluded and the
/// remaining suspects are the conventions (split order, whether A is pre-negated) rather than the math.
#[cfg(test)]
mod ssm_scan_tests {
    use super::*;

    #[test]
    fn scan_matches_cpu_reference() {
        let Ok(ctx) = pollster::block_on(ferric_core::Context::new()) else {
            eprintln!("SKIPPED scan_matches_cpu_reference: no GPU context");
            return;
        };
        let ctx = Arc::new(ctx);
        // Nemotron 3.5 Lightning's real geometry, scaled down in T: 64 heads x 64 dim, 128 state,
        // 8 B/C groups (so 8 heads share each group).
        let (t, nh, np, ns, ng) = (7usize, 8usize, 4usize, 6usize, 2usize);
        let mut seed = 12345u32;
        let mut rnd = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); ((seed >> 9) as f32 / 4194304.0) - 1.0 };

        let xv: Vec<f32> = (0..t * nh * np).map(|_| rnd()).collect();
        // da is a decay in (0,1): exp(dt*A) with A negative. Keep it in range so the reference and the
        // kernel agree to f32 rather than diverging through a growing state.
        let dav: Vec<f32> = (0..t * nh).map(|_| 0.5 + 0.4 * (rnd().abs())).collect();
        let dtv: Vec<f32> = (0..t * nh).map(|_| 0.1 + 0.5 * (rnd().abs())).collect();
        let bv: Vec<f32> = (0..t * ng * ns).map(|_| rnd()).collect();
        let cv: Vec<f32> = (0..t * ng * ns).map(|_| rnd()).collect();
        let dv: Vec<f32> = (0..nh).map(|_| rnd()).collect();

        // Reference: the recurrence, written the obvious way.
        let hpg = nh / ng;
        let mut h = vec![0f32; nh * np * ns];
        let mut want = vec![0f32; t * nh * np];
        for ti in 0..t {
            for hd in 0..nh {
                let g = hd / hpg;
                for p in 0..np {
                    let lane = hd * np + p;
                    let x1 = xv[ti * nh * np + hd * np + p];
                    let a = dav[ti * nh + hd];
                    let dtt = dtv[ti * nh + hd];
                    let mut acc = 0f32;
                    for n in 0..ns {
                        let hv = h[lane * ns + n] * a + dtt * bv[ti * ng * ns + g * ns + n] * x1;
                        h[lane * ns + n] = hv;
                        acc += cv[ti * ng * ns + g * ns + n] * hv;
                    }
                    want[ti * nh * np + hd * np + p] = acc + dv[hd] * x1;
                }
            }
        }

        let mk = |v: &[f32], shape: &[usize]| Tensor::from_vec(&ctx, v, shape);
        let h0 = mk(&vec![0f32; nh * np * ns], &[nh * np * ns]);
        let got = pollster::block_on(
            mk(&xv, &[t, nh * np])
                .ssm_scan(&mk(&dav, &[t, nh]), &mk(&dtv, &[t, nh]), &mk(&bv, &[t, ng * ns]),
                          &mk(&cv, &[t, ng * ns]), &mk(&dv, &[nh]), &h0, nh, np, ns, ng)
                .to_vec());

        let scale = want.iter().fold(1e-6f32, |a, &v| a.max(v.abs()));
        let err = got.iter().zip(&want).fold(0f32, |a, (&g, &w)| a.max((g - w).abs())) / scale;
        eprintln!("ssm_scan vs reference: rel max|Δ| {err:.3e} over {} outputs", want.len());
        assert!(err < 1e-5, "ssm_scan differs from the reference recurrence by {err:.3e} relative");
    }
}

/// Partial rope: full-width equivalence, and that the un-rotated tail is actually copied.
#[cfg(test)]
mod rope_partial_tests {
    use super::*;

    #[test]
    fn partial_rope_rotates_the_head_and_copies_the_tail() {
        let Ok(ctx) = pollster::block_on(ferric_core::Context::new()) else {
            eprintln!("SKIPPED partial_rope: no GPU");
            return;
        };
        let ctx = Arc::new(ctx);
        let (t, nh, dh) = (3usize, 2usize, 8usize);
        let v: Vec<f32> = (0..t * nh * dh).map(|i| (i as f32 * 0.37).sin()).collect();
        let x = Tensor::from_vec(&ctx, &v, &[t, nh * dh]);

        // n_rot == head_dim must reproduce the ordinary rope exactly, or every existing model regresses.
        let full = pollster::block_on(x.rope(nh, dh, 10000.0, 0).to_vec());
        let same = pollster::block_on(x.rope_partial(nh, dh, 10000.0, 0, dh).to_vec());
        let d0 = full.iter().zip(&same).fold(0f32, |a, (&p, &q)| a.max((p - q).abs()));
        assert_eq!(d0, 0.0, "n_rot == head_dim must be bit-identical to rope()");

        // n_rot < head_dim: dims >= n_rot pass through untouched. Left uninitialised this reads as
        // whatever `empty()` had, which is the failure this asserts against.
        let n_rot = 4usize;
        let got = pollster::block_on(x.rope_partial(nh, dh, 10000.0, 5, n_rot).to_vec());
        for i in 0..t {
            for h in 0..nh {
                for c in n_rot..dh {
                    let idx = (i * nh + h) * dh + c;
                    assert_eq!(got[idx], v[idx], "tail dim {c} of head {h} row {i} was not copied");
                }
            }
        }
        // And the rotated part must have actually changed (a no-op kernel would also pass the above).
        let moved = (0..t * nh).any(|l| (0..n_rot).any(|c| got[l * dh + c] != v[l * dh + c]));
        assert!(moved, "no dim inside n_rot changed — the rotation did not run");
        eprintln!("partial rope: full-width bit-identical, tail copied, head rotated");
    }
}

/// Bilinear resize against a CPU reference, and against the properties that catch a half-pixel slip.
#[cfg(test)]
mod norm_tests {
    use super::*;

    /// Softmax and LayerNorm carried the SAME one-thread-per-row defect and had no reference test
    /// either. Both do three serial passes over `d`, so the cooperative rewrite has two reductions
    /// each (max/sum, mean/variance) — twice the chance of the `part[t] = part[t+s]` slip that the
    /// rmsnorm rewrite actually made. `d` values straddle the 64-wide workgroup on purpose.
    #[test]
    fn softmax_and_layernorm_match_cpu_reference() {
        let Ok(ctx) = pollster::block_on(ferric_core::Context::new()) else {
            eprintln!("SKIPPED softmax/layernorm: no GPU");
            return;
        };
        let ctx = Arc::new(ctx);
        for (rows, d) in [(1usize, 1024usize), (1, 4096), (1, 32), (1, 100), (4, 128), (3, 65)] {
            // A wide value range so a missing max-subtraction would overflow exp() and show.
            let xv: Vec<f32> = (0..rows * d).map(|i| ((i as f32) * 0.37).sin() * 12.0).collect();
            let x = Tensor::from_vec(&ctx, &xv, &[rows, d]);

            let got = pollster::block_on(x.softmax(1).to_vec());
            let mut want = vec![0f32; rows * d];
            for r in 0..rows {
                let b = r * d;
                let mx = xv[b..b + d].iter().cloned().fold(f32::MIN, f32::max);
                let mut sum = 0f32;
                for j in 0..d { want[b + j] = (xv[b + j] - mx).exp(); sum += want[b + j]; }
                for j in 0..d { want[b + j] /= sum; }
                // Every row must sum to 1 — the property a broken reduction destroys first.
                let gs: f32 = got[b..b + d].iter().sum();
                assert!((gs - 1.0).abs() < 1e-4, "softmax rows={rows} d={d}: row {r} sums to {gs}");
            }
            let w = got.iter().zip(&want).fold(0f32, |a, (&g, &e)| a.max((g - e).abs()));
            assert!(w < 1e-5, "softmax rows={rows} d={d}: max |Δ| {w:.3e}");

            let wv: Vec<f32> = (0..d).map(|i| 0.8 + 0.004 * i as f32).collect();
            let bv: Vec<f32> = (0..d).map(|i| -0.2 + 0.001 * i as f32).collect();
            let wt = Tensor::from_vec(&ctx, &wv, &[d]);
            let bt = Tensor::from_vec(&ctx, &bv, &[d]);
            let gl = pollster::block_on(x.layernorm(&wt, &bt, 1e-5).to_vec());
            let mut wl = vec![0f32; rows * d];
            for r in 0..rows {
                let b = r * d;
                let mean: f32 = xv[b..b + d].iter().sum::<f32>() / d as f32;
                let var: f32 = xv[b..b + d].iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
                let inv = 1.0 / (var + 1e-5).sqrt();
                for j in 0..d { wl[b + j] = (xv[b + j] - mean) * inv * wv[j] + bv[j]; }
            }
            let sc = wl.iter().fold(0f32, |a, &v| a.max(v.abs()));
            assert!(sc > 0.1, "layernorm rows={rows} d={d}: reference ~zero");
            let dl = gl.iter().zip(&wl).fold(0f32, |a, (&g, &e)| a.max((g - e).abs()));
            assert!(dl < 1e-4 * sc, "layernorm rows={rows} d={d}: max |Δ| {dl:.3e}");
        }
    }

    /// `add_rmsnorm` returns TWO tensors and must match `a+b` and `rmsnorm(a+b)·w` separately — a
    /// test that checked only the normed output would miss a broken residual entirely, and the
    /// residual is what the next layer consumes.
    #[test]
    fn add_rmsnorm_matches_cpu_reference() {
        let Ok(ctx) = pollster::block_on(ferric_core::Context::new()) else {
            eprintln!("SKIPPED add_rmsnorm: no GPU");
            return;
        };
        let ctx = Arc::new(ctx);
        let eps = 1e-6f32;
        for (rows, d) in [(1usize, 1024usize), (1, 4096), (1, 100), (3, 1024), (5, 64)] {
            let av: Vec<f32> = (0..rows * d).map(|i| ((i as f32) * 0.011).sin() * 1.9).collect();
            let bv: Vec<f32> = (0..rows * d).map(|i| ((i as f32) * 0.023).cos() * 0.8).collect();
            let wv: Vec<f32> = (0..d).map(|i| 0.9 + 0.002 * i as f32).collect();
            let a = Tensor::from_vec(&ctx, &av, &[rows, d]);
            let b = Tensor::from_vec(&ctx, &bv, &[rows, d]);
            let w = Tensor::from_vec(&ctx, &wv, &[d]);
            let (sum_t, norm_t) = a.add_rmsnorm(&b, &w, eps);
            let (gs, gn) = (pollster::block_on(sum_t.to_vec()), pollster::block_on(norm_t.to_vec()));

            let mut ws_ = vec![0f32; rows * d];
            let mut wn = vec![0f32; rows * d];
            for r in 0..rows {
                let base = r * d;
                for j in 0..d { ws_[base + j] = av[base + j] + bv[base + j]; }
                let ms: f32 = ws_[base..base + d].iter().map(|v| v * v).sum::<f32>() / d as f32;
                let inv = 1.0 / (ms + eps).sqrt();
                for j in 0..d { wn[base + j] = ws_[base + j] * inv * wv[j]; }
            }
            let sc = wn.iter().fold(0f32, |x, &v| x.max(v.abs()));
            assert!(sc > 0.1, "rows={rows} d={d}: reference ~zero");
            let ds = gs.iter().zip(&ws_).fold(0f32, |x, (&g, &e)| x.max((g - e).abs()));
            let dn = gn.iter().zip(&wn).fold(0f32, |x, (&g, &e)| x.max((g - e).abs()));
            assert!(ds < 1e-5, "rows={rows} d={d}: residual a+b differs by {ds:.3e}");
            assert!(dn < 1e-4 * sc, "rows={rows} d={d}: normed differs by {dn:.3e}");
        }
    }

    /// RMSNorm against a CPU reference. ⛔ THIS DID NOT EXIST, and its absence let a wrong
    /// workgroup reduction (`part[t] = part[t+s]` instead of `+=`) build and run clean — the kernel
    /// was rewritten from one-thread-per-row to a cooperative reduction and NOTHING in the suite
    /// could tell. `rows == 1` is the case every decode step takes and the case a row-parallel grid
    /// starves, so it is tested first and explicitly.
    #[test]
    fn rmsnorm_matches_cpu_reference() {
        let Ok(ctx) = pollster::block_on(ferric_core::Context::new()) else {
            eprintln!("SKIPPED rmsnorm: no GPU");
            return;
        };
        let ctx = Arc::new(ctx);
        let eps = 1e-6f32;
        // d values chosen to straddle the 64-wide workgroup: not a multiple (100), exactly one
        // stride (64), less than one stride (32), and the shapes real models use.
        for (rows, d) in [(1usize, 1024usize), (1, 4096), (1, 32), (1, 100), (3, 1024), (64, 128), (7, 64)] {
            let xv: Vec<f32> = (0..rows * d).map(|i| ((i as f32) * 0.013).sin() * 2.3).collect();
            let wv: Vec<f32> = (0..d).map(|i| 0.7 + 0.003 * i as f32).collect();
            let x = Tensor::from_vec(&ctx, &xv, &[rows, d]);
            let w = Tensor::from_vec(&ctx, &wv, &[d]);
            let got = pollster::block_on(x.rmsnorm(&w, eps).to_vec());

            let mut want = vec![0f32; rows * d];
            for r in 0..rows {
                let base = r * d;
                let ms: f32 = xv[base..base + d].iter().map(|v| v * v).sum::<f32>() / d as f32;
                let inv = 1.0 / (ms + eps).sqrt();
                for j in 0..d { want[base + j] = xv[base + j] * inv * wv[j]; }
            }
            let scale = want.iter().fold(0f32, |a, &v| a.max(v.abs()));
            assert!(scale > 0.1, "rows={rows} d={d}: reference is ~zero, this would pass on anything");
            let worst = got.iter().zip(&want).fold(0f32, |a, (&g, &e)| a.max((g - e).abs()));
            assert!(worst < 1e-4 * scale, "rows={rows} d={d}: max |Δ| {worst:.3e} on scale {scale:.3e}");
        }
    }
}

#[cfg(test)]
mod qk_norm_rope_tests {
    use super::*;

    /// The fused kernel must equal the COMPOSED path it replaces — rmsnorm-per-head, then rope —
    /// not merely agree with itself. Rope is the single most bug-prone thing in this repo (five
    /// silent failures in one day: wrong pairing, out-of-bounds positions, a scaled path that
    /// applied no rotation at all), and every one of them produced finite, fluent, wrong output.
    /// So this pins against the two kernels it fuses, at shapes where a mistake shows:
    /// nh != nkv (GQA, so the head-index arithmetic differs between q and k), t > 1 (so the
    /// per-token position advances), and pos != 0 (so an ignored offset cannot pass).
    #[test]
    fn qk_norm_rope_eq_composed() {
        let Ok(ctx) = pollster::block_on(ferric_core::Context::new()) else {
            eprintln!("SKIPPED qk_norm_rope: no GPU");
            return;
        };
        let ctx = Arc::new(ctx);
        let eps = 1e-6f32;
        for (t, nh, nkv, dh, base, pos) in
            [(1usize, 16usize, 8usize, 128usize, 1_000_000.0f32, 0usize),
             (1, 16, 8, 128, 1_000_000.0, 37),
             (3, 16, 8, 128, 1_000_000.0, 5),
             (2, 8, 8, 64, 10_000.0, 11),
             (5, 32, 8, 64, 500_000.0, 129)]
        {
            let qv: Vec<f32> = (0..t * nh * dh).map(|i| ((i as f32) * 0.017).sin() * 1.7).collect();
            let kv: Vec<f32> = (0..t * nkv * dh).map(|i| ((i as f32) * 0.029).cos() * 0.9).collect();
            let qwv: Vec<f32> = (0..dh).map(|i| 0.5 + 0.01 * i as f32).collect();
            let kwv: Vec<f32> = (0..dh).map(|i| 1.3 - 0.007 * i as f32).collect();
            // Build the fused QKV layout the model actually produces: [t, q_out + kv_out], with k
            // at a NON-ZERO offset — which is the case that would otherwise force a copy.
            let (q_out, kv_out) = (nh * dh, nkv * dh);
            let rs = q_out + kv_out;
            let mut cat = vec![0f32; t * rs];
            for i in 0..t {
                cat[i * rs..i * rs + q_out].copy_from_slice(&qv[i * q_out..(i + 1) * q_out]);
                cat[i * rs + q_out..(i + 1) * rs].copy_from_slice(&kv[i * kv_out..(i + 1) * kv_out]);
            }
            let src = Tensor::from_vec(&ctx, &cat, &[t, rs]);
            let q = Tensor::from_vec(&ctx, &qv, &[t, q_out]);
            let k = Tensor::from_vec(&ctx, &kv, &[t, kv_out]);
            let qw = Tensor::from_vec(&ctx, &qwv, &[dh]);
            let kw = Tensor::from_vec(&ctx, &kwv, &[dh]);

            let (qf, kf) = Tensor::qk_norm_rope(&src, 0, q_out, &qw, &kw, t, nh, nkv, dh, base, pos, eps);
            let (qf, kf) = (pollster::block_on(qf.to_vec()), pollster::block_on(kf.to_vec()));

            let qc = q.reshape(&[t, nh, dh]).rmsnorm(&qw, eps).reshape(&[t, nh * dh])
                      .rope(nh, dh, base, pos);
            let kc = k.reshape(&[t, nkv, dh]).rmsnorm(&kw, eps).reshape(&[t, nkv * dh])
                      .rope(nkv, dh, base, pos);
            let (qc, kc) = (pollster::block_on(qc.to_vec()), pollster::block_on(kc.to_vec()));

            // Guard the premise: a fixture whose composed output is ~zero would pass on anything.
            let scale = qc.iter().chain(&kc).fold(0f32, |a, &v| a.max(v.abs()));
            assert!(scale > 0.1, "t={t} nh={nh}: reference is ~zero ({scale:.3e}); this proves nothing");

            let dq = qf.iter().zip(&qc).fold(0f32, |a, (&x, &y)| a.max((x - y).abs()));
            let dk = kf.iter().zip(&kc).fold(0f32, |a, (&x, &y)| a.max((x - y).abs()));
            assert!(dq < 2e-4 * scale, "q differs by {dq:.3e} (scale {scale:.3e}) at t={t} nh={nh} pos={pos}");
            assert!(dk < 2e-4 * scale, "k differs by {dk:.3e} (scale {scale:.3e}) at t={t} nkv={nkv} pos={pos}");
        }
    }

    /// Host cos/sin tables `[t, dh/2]` for positions `pos..pos+t`, angles from the device's own formula
    /// evaluated on the host — so a table kernel must reproduce `rope()` to rounding.
    fn device_formula_table(t: usize, dh: usize, base: f32, pos: usize) -> (Vec<f32>, Vec<f32>) {
        let half = dh / 2;
        let (mut c, mut s) = (vec![0f32; t * half], vec![0f32; t * half]);
        for i in 0..t { for j in 0..half {
            let a = (pos + i) as f32 * (-2.0 * j as f32 / dh as f32 * base.ln()).exp();
            c[i * half + j] = a.cos(); s[i * half + j] = a.sin();
        } }
        (c, s)
    }

    /// `rope_with_table` is `rope`/`rope_interleaved` with the angles supplied: same pairing, same row
    /// and column indexing of the table, same in-place read of a strided window. A table indexed
    /// `[c][i]` instead of `[i][c]`, or a pairing substitution that missed, rotates by the wrong angles
    /// with finite output — so this pins it against the device-angle kernel at t > 1, pos != 0, both
    /// pairings, and a narrow view of a fused projection.
    #[test]
    fn rope_with_table_is_rope_given_its_angles() {
        let Ok(ctx) = pollster::block_on(ferric_core::Context::new()) else {
            eprintln!("SKIPPED rope_with_table: no GPU");
            return;
        };
        let ctx = Arc::new(ctx);
        for (t, nh, dh, base, pos) in [(1usize, 4usize, 64usize, 10_000.0f32, 0usize), (5, 6, 64, 1_000_000.0, 37),
                                       (3, 2, 128, 500_000.0, 129), (4, 3, 96, 10_000.0, 7)] {
            // A [t, 2*nh*dh] projection whose first half is the rotated span: a strided window.
            let w = 2 * nh * dh;
            let xv: Vec<f32> = (0..t * w).map(|i| ((i as f32) * 0.013).sin() * 1.3 + 0.1).collect();
            let full = Tensor::from_vec(&ctx, &xv, &[t, w]);
            let x = full.narrow(1, 0, nh * dh);
            let (cv, sv) = device_formula_table(t, dh, base, pos);
            let (ct, st) = (Tensor::from_vec(&ctx, &cv, &[t, dh / 2]), Tensor::from_vec(&ctx, &sv, &[t, dh / 2]));
            let x0 = pollster::block_on(x.contiguous().to_vec());
            for il in [false, true] {
                let want = if il { x.rope_interleaved(nh, dh, base, pos) } else { x.rope(nh, dh, base, pos) };
                let got = x.rope_with_table(&ct, &st, nh, dh, il);
                let (wv, g) = (pollster::block_on(want.to_vec()), pollster::block_on(got.to_vec()));
                let moved = wv.iter().zip(&x0).fold(0f32, |a, (&y, &x)| a.max((y - x).abs()));
                assert!(pos == 0 || moved > 0.1, "the rotation moved nothing (max {moved:.3e}) — this proves nothing");
                let d = wv.iter().zip(&g).fold(0f32, |a, (&p, &q)| a.max((p - q).abs()));
                assert!(d < 1e-4, "t={t} dh={dh} pos={pos} interleaved={il}: table rope differs from rope by {d:.3e}");
            }
        }
    }

    /// The fused QK-norm + table-rope kernel against its composition: rmsnorm, then `rope_with_table`.
    #[test]
    fn qk_norm_rope_table_eq_composed() {
        let Ok(ctx) = pollster::block_on(ferric_core::Context::new()) else {
            eprintln!("SKIPPED qk_norm_rope_table: no GPU");
            return;
        };
        let ctx = Arc::new(ctx);
        let eps = 1e-6f32;
        for (t, nh, nkv, dh, base, pos) in [(1usize, 16usize, 8usize, 128usize, 1_000_000.0f32, 30_000usize),
                                            (3, 16, 8, 128, 1_000_000.0, 5), (5, 32, 8, 64, 500_000.0, 129)] {
            let (q_out, kv_out) = (nh * dh, nkv * dh);
            let rs = q_out + kv_out;
            let cat: Vec<f32> = (0..t * rs).map(|i| ((i as f32) * 0.021).sin() * 1.5).collect();
            let src = Tensor::from_vec(&ctx, &cat, &[t, rs]);
            let qwv: Vec<f32> = (0..dh).map(|i| 0.5 + 0.01 * i as f32).collect();
            let kwv: Vec<f32> = (0..dh).map(|i| 1.3 - 0.007 * i as f32).collect();
            let (qw, kw) = (Tensor::from_vec(&ctx, &qwv, &[dh]), Tensor::from_vec(&ctx, &kwv, &[dh]));
            let (cv, sv) = device_formula_table(t, dh, base, pos);
            let (ct, st) = (Tensor::from_vec(&ctx, &cv, &[t, dh / 2]), Tensor::from_vec(&ctx, &sv, &[t, dh / 2]));
            let (qf, kf) = Tensor::qk_norm_rope_table(&src, 0, q_out, &qw, &kw, t, nh, nkv, dh, &ct, &st, eps);
            let q = src.narrow(1, 0, q_out).contiguous().reshape(&[t, nh, dh]).rmsnorm(&qw, eps).reshape(&[t, q_out]);
            let k = src.narrow(1, q_out, kv_out).contiguous().reshape(&[t, nkv, dh]).rmsnorm(&kw, eps).reshape(&[t, kv_out]);
            let (qc, kc) = (q.rope_with_table(&ct, &st, nh, dh, false), k.rope_with_table(&ct, &st, nkv, dh, false));
            for (f, c, what) in [(qf, qc, "q"), (kf, kc, "k")] {
                let (f, c) = (pollster::block_on(f.to_vec()), pollster::block_on(c.to_vec()));
                let scale = c.iter().fold(0f32, |a, &v| a.max(v.abs()));
                assert!(scale > 0.1, "{what}: reference is ~zero; this proves nothing");
                let d = f.iter().zip(&c).fold(0f32, |a, (&x, &y)| a.max((x - y).abs()));
                assert!(d < 2e-4 * scale, "{what} differs by {d:.3e} at t={t} pos={pos}");
            }
        }
    }
}

#[cfg(test)]
mod resize_tests {
    use super::*;

    #[test]
    fn bilinear_matches_reference_and_preserves_constants() {
        let Ok(ctx) = pollster::block_on(ferric_core::Context::new()) else {
            eprintln!("SKIPPED bilinear resize: no GPU");
            return;
        };
        let ctx = Arc::new(ctx);
        let (h, w, c) = (4usize, 5usize, 2usize);
        let v: Vec<f32> = (0..h * w * c).map(|i| (i as f32 * 0.31).sin()).collect();
        let x = Tensor::from_vec(&ctx, &v, &[h, w, c]);

        // Identity: resizing to the same size must return the input EXACTLY. With the half-pixel
        // offset this is true by construction; with align-corners it is also true, so this alone does
        // not discriminate — the off-size case below does.
        let same = pollster::block_on(x.resize_bilinear(h, w).to_vec());
        let d0 = same.iter().zip(&v).fold(0f32, |a, (&p, &q)| a.max((p - q).abs()));
        assert!(d0 < 1e-6, "identity resize differs by {d0:.3e}");

        // A constant field must stay exactly constant at any size — catches edge-clamp errors that
        // would pull in out-of-range samples.
        let konst = Tensor::from_vec(&ctx, &vec![2.5f32; h * w * c], &[h, w, c]);
        let up = pollster::block_on(konst.resize_bilinear(7, 9).to_vec());
        let dk = up.iter().fold(0f32, |a, &p| a.max((p - 2.5).abs()));
        assert!(dk < 1e-6, "constant field drifted by {dk:.3e} under resize");

        // Off-size against a CPU reference using the SAME half-pixel rule.
        let (oh, ow) = (7usize, 3usize);
        let got = pollster::block_on(x.resize_bilinear(oh, ow).to_vec());
        let at = |y: usize, xx: usize, cc: usize| v[(y * w + xx) * c + cc];
        for oy in 0..oh {
            for ox in 0..ow {
                for cc in 0..c {
                    let sx = (ox as f32 + 0.5) * w as f32 / ow as f32 - 0.5;
                    let sy = (oy as f32 + 0.5) * h as f32 / oh as f32 - 0.5;
                    let x0 = (sx.floor() as i32).max(0);
                    let y0 = (sy.floor() as i32).max(0);
                    let x1 = (x0 + 1).min(w as i32 - 1);
                    let y1 = (y0 + 1).min(h as i32 - 1);
                    let fx = (sx - x0 as f32).clamp(0.0, 1.0);
                    let fy = (sy - y0 as f32).clamp(0.0, 1.0);
                    let (x0, y0, x1, y1) = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
                    let top = at(y0, x0, cc) + (at(y0, x1, cc) - at(y0, x0, cc)) * fx;
                    let bot = at(y1, x0, cc) + (at(y1, x1, cc) - at(y1, x0, cc)) * fx;
                    let want = top + (bot - top) * fy;
                    let g = got[(oy * ow + ox) * c + cc];
                    assert!((g - want).abs() < 1e-5, "({oy},{ox},{cc}): {g} vs {want}");
                }
            }
        }
        eprintln!("resize_bilinear: identity exact, constants preserved, {oh}x{ow} matches reference");
    }
}

#[cfg(test)]
mod mrope_tests {
    use super::*;

    /// ⭐ An **independent CPU reference**, transcribed from `ggml_mrope_cache_init`
    /// (`ggml/src/ggml-cpu/ops.cpp`) rather than from the WGSL kernel, so the two share no code and a
    /// mistake in either shows up as a disagreement. f64 throughout: the GPU runs f32, and a reference
    /// that carries the same rounding cannot expose a wrong angle.
    fn mrope_ref(x: &[f32], n_heads: usize, dh: usize, base: f64, pos: &[u32], s: [u32; 4], mode: MropeMode) -> Vec<f32> {
        let t = x.len() / (n_heads * dh);
        let half = dh / 2;
        let sect_dims: u32 = s.iter().sum();
        let mut out = vec![0f32; x.len()];
        for i in 0..t {
            for hd in 0..n_heads {
                let b = (i * n_heads + hd) * dh;
                for c in 0..half {
                    let sector = (c as u32) % sect_dims;
                    let sec_w = s[0] + s[1];
                    let sec_e = sec_w + s[2];
                    // (component, where its section starts) — the start is what `indep_sects` resets to.
                    let (comp, start) = if mode == MropeMode::Interleaved {
                        if sector % 3 == 1 && sector < 3 * s[1] { (1usize, s[0]) }
                        else if sector % 3 == 2 && sector < 3 * s[2] { (2, sec_w) }
                        else if sector % 3 == 0 && sector < 3 * s[0] { (0, 0) }
                        else { (3, sec_e) }
                    } else if sector < s[0] { (0, 0) }
                    else if sector < sec_w { (1, s[0]) }
                    else if sector < sec_e { (2, sec_w) }
                    else { (3, sec_e) };
                    let p = pos[comp * t + i] as f64;
                    // VISION restarts each component's ladder at its section boundary.
                    // ⚠ `n_dims` is NOT `dh` for vision: ggml_rope_multi is called with
                    // n_dims = head_dim/2 while the cache loop covers ne0 = head_dim, and
                    // theta_scale = freq_base^(-2/n_dims). An earlier draft of this reference
                    // substituted `dh` here — the SAME slip the kernel made — so the two agreed and
                    // the test passed while both were wrong. Derived from the op's argument, not
                    // from the kernel.
                    let e = if mode == MropeMode::Vision { c as u32 - start } else { c as u32 };
                    let n_dims = if mode == MropeMode::Vision { dh / 2 } else { dh };
                    let inv = base.powf(-2.0 * e as f64 / n_dims as f64);
                    let (cs, sn) = ((p * inv).cos(), (p * inv).sin());
                    let (x1, x2) = (x[b + c] as f64, x[b + c + half] as f64);
                    out[b + c] = (x1 * cs - x2 * sn) as f32;
                    out[b + c + half] = (x2 * cs + x1 * sn) as f32;
                }
            }
        }
        out
    }

    /// ⛔⛔ **THE FINDING THIS TEST EXISTS FOR.** For a text token llama.cpp sets `t = h = w = pos`
    /// and `e = 0`, so interleaved M-RoPE collapses to ordinary NEOX RoPE — **except** where a sector
    /// matches neither arm of the rule and falls through to `e`, which is always 0 for Qwen3-VL.
    ///
    /// With `sections = [24,20,20,0]` and `head_dim = 128` those are **sectors 61 and 62, and only
    /// those**. HuggingFace's `apply_interleaved_mrope` instead defaults every sector to `t` and
    /// overwrites only H and W, so it rotates 61 and 62 where llama.cpp does not. `inv_freq[61]` is
    /// ~4.1e-7, so the divergence is ~4e-4 rad at position 1000 — small enough to hide, large enough
    /// to make "bit-exact" meaningless until a reference is named. **Ferric follows llama.cpp.**
    ///
    /// The test asserts both halves: identical to plain rope everywhere else, and *provably unrotated*
    /// at 61/62 — a one-sided check would pass on a kernel that rotated nothing at all.
    ///
    /// ⭐ The constants below are READ FROM THE REAL CHECKPOINTS, not copied from a description of
    /// them: `Qwen3-VL-8B-Instruct/config.json` and `Qwen3-VL-Embedding-2B/config.json` both carry
    /// `head_dim 128`, `rope_theta 5000000` and
    /// `rope_scaling {mrope_interleaved: true, mrope_section: [24,20,20], rope_type: "default"}`.
    /// ⚠ Note HF stores `mrope_interleaved` as CONFIG while llama.cpp derives it from the ARCH
    /// (`LLM_ARCH_QWEN3VL → LLAMA_ROPE_TYPE_IMROPE`, no KV). Ferric derives it from the arch too,
    /// which is what matches the GGUF path — a model whose HF config disagreed with its arch would
    /// be a llama.cpp divergence, not a Ferric one.
    #[test]
    fn mrope_text_positions_match_plain_rope_except_where_llama_cpp_drops_them() {
        let Ok(ctx) = pollster::block_on(Context::new()) else { eprintln!("no GPU — skipping"); return };
        let ctx = std::sync::Arc::new(ctx);
        let (dh, nh, t) = (128usize, 2usize, 5usize);
        let base = 5_000_000f32;
        let sections = [24u32, 20, 20, 0];
        let x: Vec<f32> = (0..t * nh * dh).map(|i| ((i as f32) * 0.017).sin()).collect();
        let xt = Tensor::from_vec(&ctx, &x, &[t, nh * dh]);

        // text: t = h = w = position, e = 0 — section-major, as llama.cpp fills it
        let start = 1000usize;
        let mut pos = Vec::with_capacity(t * 4);
        for _ in 0..3 { pos.extend((0..t).map(|i| (start + i) as u32)); }
        pos.extend(std::iter::repeat_n(0u32, t));

        let got = pollster::block_on(xt.rope_mrope(nh, dh, base, &pos, sections, MropeMode::Interleaved).to_vec());
        let plain = pollster::block_on(xt.rope(nh, dh, base, start).to_vec());
        let want = mrope_ref(&x, nh, dh, base as f64, &pos, sections, MropeMode::Interleaved);

        // 1) agrees with the independent CPU reference everywhere.
        // ⚠ The tolerance is set by f32 ARGUMENT REDUCTION, not by the rule. At position 1000 the
        // lowest sectors rotate by ~1000 rad, where an f32 angle's ulp is already ~6e-5, so the GPU's
        // f32 sin/cos cannot agree with an f64 reference more closely than that. Asserting 2e-5 here
        // failed at 5.5e-5 — the right response is to SHOW the cause, not to loosen the bound and move
        // on, so the same comparison is repeated at small positions below where the angle is tiny.
        let worst = got.iter().zip(&want).fold(0f32, |a, (&g, &w)| a.max((g - w).abs()));
        assert!(worst < 2e-4, "mrope vs independent CPU reference @pos~1000: max |Δ| = {worst:.3e}");

        // 1b) THE EVIDENCE that 1a's residual is angle magnitude and not a wrong sector rule: run the
        // identical comparison at positions 0..t, where every angle is < 5 rad. If the mapping were
        // wrong, the error would stay; it collapses by ~2 orders of magnitude instead.
        let mut small = Vec::with_capacity(t * 4);
        for _ in 0..3 { small.extend((0..t).map(|i| i as u32)); }
        small.extend(std::iter::repeat_n(0u32, t));
        let got_s = pollster::block_on(xt.rope_mrope(nh, dh, base, &small, sections, MropeMode::Interleaved).to_vec());
        let want_s = mrope_ref(&x, nh, dh, base as f64, &small, sections, MropeMode::Interleaved);
        let worst_s = got_s.iter().zip(&want_s).fold(0f32, |a, (&g, &w)| a.max((g - w).abs()));
        assert!(worst_s < 1e-5, "mrope vs reference @pos<5: max |Δ| = {worst_s:.3e} (~1e-7 on an M5 Max; \
                 the bound allows the per-adapter f32 floor, which CI measured at 2.2e-6 elsewhere)");
        assert!(worst_s * 10.0 < worst, "the pos~1000 residual must be dominated by angle magnitude: \
                 {worst_s:.3e} at small positions vs {worst:.3e} at ~1000");

        // 2) equals plain NEOX rope at every sector EXCEPT 61 and 62
        let half = dh / 2;
        let mut differing = std::collections::BTreeSet::new();
        for i in 0..t { for hd in 0..nh { let b = (i * nh + hd) * dh;
            for c in 0..half {
                if (got[b + c] - plain[b + c]).abs() > 1e-5
                    || (got[b + c + half] - plain[b + c + half]).abs() > 1e-5 { differing.insert(c); }
            }
        }}
        assert_eq!(differing.into_iter().collect::<Vec<_>>(), vec![61, 62],
                   "exactly sectors 61 and 62 may differ from plain rope");

        // 3) and at 61/62 the kernel leaves the input UNROTATED (angle 0), which is the actual claim.
        // Without this, a kernel that zeroed those dims would satisfy (2) just as well.
        for i in 0..t { for hd in 0..nh { let b = (i * nh + hd) * dh;
            for c in [61usize, 62] {
                assert!((got[b + c] - x[b + c]).abs() < 1e-6, "sector {c} lo must pass through");
                assert!((got[b + c + half] - x[b + c + half]).abs() < 1e-6, "sector {c} hi must pass through");
            }
        }}
    }

    /// ⛔ **THIS TEST EXISTS BECAUSE A MUTATION SURVIVED.** Swapping the H and W components inside
    /// the *interleaved* branch passed every other test here: the text test sets `t = h = w`, so an
    /// H/W swap is invisible by construction, and the chunked test never enters that branch. With
    /// `sections[1] == sections[2] == 20` the two arms even share a bound, so the swap is structurally
    /// symmetric — the only thing that separates them is a position that differs.
    ///
    /// So: interleaved rule, three genuinely distinct position components, against the independent
    /// reference. Small positions keep f32 argument reduction out of the comparison.
    #[test]
    fn interleaved_mrope_distinguishes_height_from_width() {
        let Ok(ctx) = pollster::block_on(Context::new()) else { eprintln!("no GPU — skipping"); return };
        let ctx = std::sync::Arc::new(ctx);
        let (dh, nh, t) = (128usize, 1usize, 4usize);
        let base = 5_000_000f32;
        let sections = [24u32, 20, 20, 0];
        let x: Vec<f32> = (0..t * nh * dh).map(|i| ((i as f32) * 0.023).sin()).collect();
        let xt = Tensor::from_vec(&ctx, &x, &[t, nh * dh]);
        let mut pos = Vec::new();
        pos.extend((0..t).map(|i| 3 + i as u32));       // t
        pos.extend((0..t).map(|i| 11 + i as u32));      // h  — distinct from w
        pos.extend((0..t).map(|i| 29 + i as u32));      // w
        pos.extend(std::iter::repeat_n(0u32, t));       // e
        let got = pollster::block_on(xt.rope_mrope(nh, dh, base, &pos, sections, MropeMode::Interleaved).to_vec());
        let want = mrope_ref(&x, nh, dh, base as f64, &pos, sections, MropeMode::Interleaved);
        let worst = got.iter().zip(&want).fold(0f32, |a, (&g, &w)| a.max((g - w).abs()));
        // ⚠ THE BOUND IS SET BY f32 ACROSS ADAPTERS, NOT BY THE RULE — and it was set wrong once.
        // 2e-6 passed on an Apple M5 Max and FAILED CI at **2.205e-6** on the "Apple Paravirtual
        // device" runner: same code, same f64 reference, a different f32 sin/cos. That is the
        // per-adapter boundary this project already documents, arriving in a tolerance.
        // The bound is chosen to sit between two measured quantities, not nudged until green:
        //   f32 floor across adapters   ~2.2e-6   (observed)
        //   the signal it must not mask  >1e-3    (the h/w swap, asserted below)
        // 1e-5 is ~5x the floor and ~100x below the signal, so a real h/w confusion cannot hide here.
        assert!(worst < 1e-5, "interleaved mrope with distinct h/w vs reference: max |Δ| = {worst:.3e}");

        // ⚠ And prove the positions actually reach different dimensions: swapping h with w in the
        // INPUT must change the output. If it does not, the kernel is ignoring one of them and the
        // comparison above would be satisfied by a reference making the same mistake.
        let mut swapped = pos.clone();
        for i in 0..t { swapped.swap(t + i, 2 * t + i); }
        let other = pollster::block_on(xt.rope_mrope(nh, dh, base, &swapped, sections, MropeMode::Interleaved).to_vec());
        let d = got.iter().zip(&other).fold(0f32, |a, (&g, &o)| a.max((g - o).abs()));
        assert!(d > 1e-3, "h and w must land on different dimensions (swap changed output by {d:.3e})");
    }

    /// **VISION mode** — the vision tower's 2-D rope, which `Chunked` cannot stand in for.
    ///
    /// Qwen3-VL's tower calls `ggml_rope_multi(..., d_head/2, {18,18,18,18}, GGML_ROPE_TYPE_VISION,
    /// …, freq_base 10000, …)` with `d_head = 72`. VISION sets ggml's `indep_sects`: each component's
    /// frequency ladder **restarts at its section boundary**, so sectors 0..17 carry the row position
    /// over the full 18-step ladder and sectors 18..35 carry the column over its own full ladder.
    /// Without the reset the two axes share one ladder and every patch lands at the wrong angle —
    /// a model that loads, runs, and describes the wrong part of the picture.
    ///
    /// The spec trail says this one is HF-exact (`Qwen3VLVisionRotaryEmbedding(36)` → 18 inverse
    /// frequencies over base 10000, `[h·invf ‖ w·invf]`), so unlike the text path there is no
    /// reference disagreement to choose between here.
    #[test]
    fn vision_mrope_restarts_each_sections_frequency_ladder() {
        let Ok(ctx) = pollster::block_on(Context::new()) else { eprintln!("no GPU — skipping"); return };
        let ctx = std::sync::Arc::new(ctx);
        let (dh, nh, t) = (72usize, 1usize, 6usize);   // Qwen3-VL tower: d_head 72
        let base = 10_000f32;
        let sections = [18u32, 18, 18, 18];
        let x: Vec<f32> = (0..t * nh * dh).map(|i| ((i as f32) * 0.031).sin()).collect();
        let xt = Tensor::from_vec(&ctx, &x, &[t, nh * dh]);
        // positions as clip.cpp fills them: section 0 = row, section 1 = column.
        let (rows, cols) = ([0u32, 0, 1, 1, 2, 2], [0u32, 1, 0, 1, 0, 1]);
        let mut pos = Vec::new();
        pos.extend_from_slice(&rows); pos.extend_from_slice(&cols);
        pos.extend_from_slice(&rows); pos.extend_from_slice(&cols);  // sections 2/3 duplicate, unused

        let got = pollster::block_on(
            xt.rope_mrope(nh, dh, base, &pos, sections, MropeMode::Vision).to_vec());
        let want = mrope_ref(&x, nh, dh, base as f64, &pos, sections, MropeMode::Vision);
        let worst = got.iter().zip(&want).fold(0f32, |a, (&g, &w)| a.max((g - w).abs()));
        assert!(worst < 1e-5, "vision mrope vs independent reference: max |Δ| = {worst:.3e}");

        // ⛔ THE POINT OF THE MODE, asserted: Chunked and Vision must DIFFER on the same input.
        // They pick the same component per sector — only the ladder reset separates them, so if the
        // reset were dropped this test is the only thing between that and a silently wrong tower.
        let chunked = pollster::block_on(
            xt.rope_mrope(nh, dh, base, &pos, sections, MropeMode::Chunked).to_vec());
        let d = got.iter().zip(&chunked).fold(0f32, |a, (&v, &c)| a.max((v - c).abs()));
        assert!(d > 1e-2, "Vision must not reduce to Chunked (max |Δ| = {d:.3e})");

        // ⚠ And the control that the positions actually reach the axes: swapping rows with columns
        // must change the output, or the tower would be rotating one axis twice.
        let mut swapped = Vec::new();
        swapped.extend_from_slice(&cols); swapped.extend_from_slice(&rows);
        swapped.extend_from_slice(&cols); swapped.extend_from_slice(&rows);
        let other = pollster::block_on(
            xt.rope_mrope(nh, dh, base, &swapped, sections, MropeMode::Vision).to_vec());
        let ds = got.iter().zip(&other).fold(0f32, |a, (&v, &o)| a.max((v - o).abs()));
        assert!(ds > 1e-3, "row and column must land on different sectors (swap moved {ds:.3e})");
    }

    /// Qwen2-VL's **chunked** M-RoPE (`[16,24,24]`, sums to 64 = head_dim/2) against the same
    /// independent reference, with three genuinely different position components so the section split
    /// is actually exercised — equal positions would make any section mapping look correct.
    #[test]
    fn chunked_mrope_splits_sections_the_way_qwen2vl_does() {
        let Ok(ctx) = pollster::block_on(Context::new()) else { eprintln!("no GPU — skipping"); return };
        let ctx = std::sync::Arc::new(ctx);
        let (dh, nh, t) = (128usize, 1usize, 4usize);
        let base = 1_000_000f32;
        let sections = [16u32, 24, 24, 0];
        let x: Vec<f32> = (0..t * nh * dh).map(|i| ((i as f32) * 0.011).cos()).collect();
        let xt = Tensor::from_vec(&ctx, &x, &[t, nh * dh]);
        let mut pos = Vec::new();
        pos.extend((0..t).map(|i| 7 + i as u32));        // t
        pos.extend((0..t).map(|i| 30 + 2 * i as u32));   // h
        pos.extend((0..t).map(|i| 90 + 3 * i as u32));   // w
        pos.extend(std::iter::repeat_n(0u32, t));        // e
        let got = pollster::block_on(xt.rope_mrope(nh, dh, base, &pos, sections, MropeMode::Chunked).to_vec());
        let want = mrope_ref(&x, nh, dh, base as f64, &pos, sections, MropeMode::Chunked);
        let worst = got.iter().zip(&want).fold(0f32, |a, (&g, &w)| a.max((g - w).abs()));
        // Same reasoning as the interleaved test: an f32 floor that differs per adapter, kept far
        // below the >1e-3 chunked-vs-interleaved signal asserted immediately after.
        assert!(worst < 1e-5, "chunked mrope vs reference: max |Δ| = {worst:.3e}");

        // ⚠ The control: with distinct t/h/w this must NOT equal the interleaved rule, or the
        // `imrope` flag would be decorative and both Qwen2-VL and Qwen3-VL would silently share one path.
        let inter = pollster::block_on(xt.rope_mrope(nh, dh, base, &pos, sections, MropeMode::Interleaved).to_vec());
        let d = got.iter().zip(&inter).fold(0f32, |a, (&g, &j)| a.max((g - j).abs()));
        assert!(d > 1e-3, "chunked and interleaved must differ on distinct positions (max |Δ| = {d:.3e})");
    }
}

#[cfg(test)]
mod gemm_agreement_tests {
    use super::*;

    macro_rules! ctx_or_skip {
        () => { match pollster::block_on(crate::Context::new()) { Ok(c) => Arc::new(c), Err(_) => { eprintln!("no GPU context — skipping"); return } } };
    }

    fn mk(n: usize, seed: u64) -> Vec<f32> {
        (0..n).map(|i| {
            let x = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(seed);
            ((x >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        }).collect()
    }

    /// ⛔⛔ **`matmul` PICKS ITS KERNEL BY A WALL-CLOCK RACE.** `autotune_matmul` times
    /// `matmul_naive` against `matmul_tiled` and caches the winner in `GEMM_CACHE`, which is
    /// THREAD-LOCAL — so an untuned thread runs naive while a tuned one may run tiled. If the two
    /// kernels disagreed by even one ULP, Ferric's logits would depend on who won a race on a loaded
    /// machine, and every bit-identity claim would be a claim about a coin toss.
    ///
    /// They agree — measured bit-for-bit, 0 differing elements on every shape below, including a
    /// 4096-deep reduction where any reassociation would show. But nothing asserted it: before this
    /// test, `matmul_tiled` appeared only in `lib.rs` and a benchmark. The property held by accident.
    ///
    /// ⚠ Scope: this proves the two kernels agree ON THIS ADAPTER. It does not prove cross-fabric
    /// identity, which `docs/determinism/` covers separately.
    #[test]
    fn the_two_gemm_kernels_are_bit_identical() {
        let ctx = ctx_or_skip!();
        // (m, k, n) — including a deep-k case, a GEMV-shaped case, and non-round sizes, because a
        // tile-boundary bug hides completely on shapes that are multiples of the tile.
        let shapes = [(64usize, 64usize, 64usize), (128, 256, 128), (37, 53, 71),
                      (1, 4096, 4096), (320, 4096, 320)];
        let mut checked = 0usize;
        for (m, k, n) in shapes {
            let a = Tensor::from_vec(&ctx, &mk(m * k, 1), &[m, k]);
            let b = Tensor::from_vec(&ctx, &mk(k * n, 2), &[k, n]);
            let naive = pollster::block_on(a.matmul_naive(&b).to_vec());
            let tiled = pollster::block_on(a.matmul_tiled(&b).to_vec());
            assert_eq!(naive.len(), tiled.len(), "({m},{k},{n}) shape mismatch");
            let ndiff = naive.iter().zip(&tiled).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            assert_eq!(ndiff, 0,
                "({m},{k},{n}): the GEMM kernels differ on {ndiff}/{} elements. `matmul` chooses \
                 between them by timing, so this makes the runtime's output depend on a race.",
                naive.len());
            checked += naive.len();
        }
        // ⚠ and the inputs were not degenerate: summing equal terms is order-independent, so a
        // constant or a ramp would pass this test against a genuinely reassociating kernel.
        let probe = mk(4096, 1);
        assert!(probe.iter().any(|&v| v > 0.0) && probe.iter().any(|&v| v < 0.0),
                "the generator must be two-signed or cancellation is never exercised");
        assert!(checked > 100_000, "only {checked} elements compared — the shape list shrank");
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod flash_offset_tests {
    use super::*;

    /// Causal attention for queries at positions `off..off+t` over `off+t` keys, in float64 on the host.
    fn reference(q: &[f32], k: &[f32], v: &[f32], t: usize, off: usize, nh: usize, nkv: usize, dh: usize) -> Vec<f64> {
        let (g, scale) = (nh / nkv, 1.0 / (dh as f64).sqrt());
        let mut out = vec![0f64; t * nh * dh];
        for i in 0..t {
            for h in 0..nh {
                let kh = h / g;
                let s: Vec<f64> = (0..=off + i).map(|j| (0..dh).map(|d| q[(i * nh + h) * dh + d] as f64 * k[(j * nkv + kh) * dh + d] as f64).sum::<f64>() * scale).collect();
                let m = s.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..dh { out[(i * nh + h) * dh + d] = e.iter().enumerate().map(|(j, w)| w * v[(j * nkv + kh) * dh + d] as f64).sum::<f64>() / z; }
            }
        }
        out
    }

    /// A query block continuing a cache — a prompt-cache suffix, a prefill chunk — against float64. The
    /// offsets cross the kernel's 2048-key chunk; 0 is the full-prefill case the kernel always served.
    #[test]
    fn flash_prefill_continues_a_cache_at_any_offset() {
        let Ok(ctx) = pollster::block_on(Context::new()) else { eprintln!("no GPU — skipping"); return; };
        let ctx = std::sync::Arc::new(ctx);
        let (nh, nkv, dh) = (4usize, 2usize, 64usize);
        let wave = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|i| ((i as f32 * 0.37 + s).sin()) * 0.8).collect() };
        for (t, off) in [(37usize, 0usize), (37, 100), (40, 2100), (1, 511), (300, 1900)] {
            let q = wave(t * nh * dh, 1.0);
            let (k, v) = (wave((off + t) * nkv * dh, 2.0), wave((off + t) * nkv * dh, 3.0));
            let got = pollster::block_on(Tensor::from_vec(&ctx, &q, &[t, nh * dh])
                .flash_attention_prefill_at(&Tensor::from_vec(&ctx, &k, &[off + t, nkv * dh]),
                                            &Tensor::from_vec(&ctx, &v, &[off + t, nkv * dh]), nh, nkv, dh, off).to_vec());
            let want = reference(&q, &k, &v, t, off, nh, nkv, dh);
            let err = got.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
            assert!(err < 2e-5, "T={t} off={off}: max |Δ| vs float64 {err:.2e}");
        }
    }
}

#[cfg(test)]
mod piece_tests {
    use super::*;

    #[test]
    fn the_start_of_a_piece_is_added_to_the_workgroup_id() {
        let flat = "@group(0) @binding(0) var<uniform> d: vec4<u32>;\n@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n    let i = gid.x;\n}\n";
        let s = with_base(flat, 3).unwrap();
        assert!(s.contains("fn main(@builtin(global_invocation_id) gid_in_piece: vec3<u32>) { let gid = gid_in_piece + piece_base.xyz * vec3<u32>(64, 1, 1);\n    let i = gid.x;"), "{s}");
        assert!(s.contains("@group(0) @binding(3) var<uniform> piece_base: vec4<u32>;"));
        let split = "@compute @workgroup_size(8, 4)\nfn main(@builtin(workgroup_id) wg: vec3<u32>,\n        @builtin(local_invocation_id) lid: vec3<u32>) {\n    let i = wg.x + lid.x;\n}\n";
        let s = with_base(split, 1).unwrap();
        assert!(s.contains("let wg = wg_in_piece + piece_base.xyz;") && s.contains("@builtin(local_invocation_id) lid: vec3<u32>) {"), "{s}");
        assert!(with_base("@compute @workgroup_size(1)\nfn main(@builtin(num_workgroups) n: vec3<u32>) { }", 1).is_none());
        assert!(with_base("@compute @workgroup_size(1)\nfn main(@builtin(local_invocation_index) n: u32) { }", 1).is_none());
    }

    /// Every kernel that is ever split, whole and in pieces, alone and inside a batch: the same bits.
    #[test]
    fn work_done_in_pieces_is_bit_identical() {
        let Ok(ctx) = pollster::block_on(Context::new()) else { eprintln!("no GPU context — skipping"); return };
        let ctx = Arc::new(ctx);
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut noise = |n: usize| -> Vec<f32> { (0..n).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 33) as i32 % 2001 - 1000) as f32 / 700.0 }).collect() };
        // (values per block, bytes per block) and where a block's half-float scales sit: random codes, sane scales
        let packed = |ty: u32, rows: usize, cols: usize, r: &mut dyn FnMut(usize) -> Vec<f32>| -> QMatrix {
            let (bv, bb) = QMatrix::block_bytes(ty).unwrap();
            let mut b: Vec<u8> = r(rows * cols / bv * bb).iter().map(|x| (x * 90.0) as i32 as u8).collect();
            let at: &[usize] = match ty { 12 | 13 => &[0, 2], 14 => &[208], _ => &[0] };
            for blk in b.chunks_exact_mut(bb) { for &o in at { blk[o..o + 2].copy_from_slice(&0x2800u16.to_le_bytes()); } }
            QMatrix::from_bytes(&ctx, &b, ty, rows, cols).unwrap()
        };
        // The LM head's shape class (16,384 outputs and up takes the `flat` kernels past two rows) and a small one.
        let mut mats = Vec::new();
        for ty in [2u32, 6, 8, 12, 13, 14, 23, 42] { for rows in [16384usize, 512] { mats.push((ty, packed(ty, rows, 256, &mut noise))); } }
        let half: Vec<u8> = noise(512 * 256).iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect();
        mats.push((30, QMatrix::from_bytes(&ctx, &half, 30, 512, 256).unwrap()));
        let x9 = Tensor::from_vec(&ctx, &noise(9 * 256), &[9, 256]);
        let (a, b) = (Tensor::from_vec(&ctx, &noise(3 * 40 * 24), &[3, 40, 24]), Tensor::from_vec(&ctx, &noise(3 * 24 * 50), &[3, 24, 50]));
        let w = Tensor::from_vec(&ctx, &noise(300 * 256), &[300, 256]);
        let (q, kv) = (Tensor::from_vec(&ctx, &noise(33 * 4 * 16), &[33, 64]), Tensor::from_vec(&ctx, &noise(33 * 2 * 16), &[33, 32]));
        let (gq, gk, gv, gb) = (Tensor::from_vec(&ctx, &noise(5 * 2 * 8), &[5, 2, 8]), Tensor::from_vec(&ctx, &noise(5 * 2 * 8), &[5, 2, 8]),
                                Tensor::from_vec(&ctx, &noise(5 * 2 * 80), &[5, 2, 80]), Tensor::from_vec(&ctx, &noise(5 * 4), &[5, 4]));
        let x40 = Tensor::from_vec(&ctx, &noise(40 * 256), &[40, 256]);
        type Op<'a> = Box<dyn Fn() -> Tensor + 'a>;
        let mut ops: Vec<(String, u64, Op)> = Vec::new();
        for (ty, m) in &mats {
            for t in [1usize, 2, 3, 9] {
                let x = x9.narrow(0, 0, t).contiguous();
                let macs = (t * 256 * m.rows()) as u64;
                ops.push((format!("type {ty} [{}x256], {t} rows", m.rows()), macs, Box::new(move || x.matmul_q(m))));
            }
        }
        for (ty, m) in mats.iter().filter(|(ty, m)| [12, 13, 14].contains(ty) && m.rows() == 512) {
            let x = x9.clone();
            ops.push((format!("type {ty} swiglu"), 9 * 256 * 512, Box::new(move || x.try_matmul_swiglu(m).unwrap())));
        }
        ops.push(("bmm".into(), 3 * 40 * 24 * 50, Box::new(|| a.matmul(&b))));
        ops.push(("matmul_bt".into(), 9 * 256 * 300, Box::new(|| x9.matmul_bt(&w))));
        ops.push(("flash_prefill".into(), 2 * 4 * 16 * 33 * 17, Box::new(|| q.flash_attention_prefill(&kv, &kv, 4, 2, 16))));
        ops.push(("gdn".into(), 3 * 5 * 2 * 80 * 8, Box::new(|| gq.gated_delta_rule(&gk, &gv, &gb, 2, 8, 80))));
        let run = |f: &Op, budget: f64, batched: bool| -> (Vec<u32>, u64) {
            set_submission_budget_ms(Some(budget));
            reset_op_counters();
            let y = if batched { batch(&ctx, || f().add(&f())) } else { f() };
            let n = op_counters().1;
            let v = pollster::block_on(y.to_vec()).iter().map(|x| x.to_bits()).collect();
            set_submission_budget_ms(None);
            (v, n)
        };
        // The kernels each format has to itself, then the one that takes them all where there is one (it is cut between rows only).
        let shared: Vec<(String, u64, Op)> = if !dtype::q4x::shards(&ctx) { Vec::new() } else {
            let of = |t: usize| if t > 9 { x40.clone() } else { x9.narrow(0, 0, t).contiguous() };
            let mut v: Vec<(String, u64, Op)> = mats.iter().filter(|(ty, _)| [8, 12, 13, 14, 30, 42].contains(ty)).flat_map(|(ty, m)| [2usize, 9, 40].map(|t| {
                let x = of(t);
                (format!("any: type {ty} [{}x256], {t} rows", m.rows()), (t * 256 * m.rows()) as u64, Box::new(move || x.matmul_q(m)) as Op)
            })).collect();
            v.push(("any: attention".into(), 2 * 4 * 16 * 33 * 17, Box::new(|| q.flash_attention_prefill(&kv, &kv, 4, 2, 16))));
            v
        };
        for (own, (name, macs, f)) in ops.iter().map(|o| (true, o)).chain(shared.iter().map(|o| (false, o))) {
            dtype::q4x::each_its_own(own);
            for batched in [false, true] {
                let (whole, n0) = run(f, 0.0, batched);
                assert!(whole.iter().any(|x| f32::from_bits(*x) != 0.0), "{name}: all zeros");
                // About five pieces at the fast kernels' rate, more at the slow ones'. The shared kernels time themselves where
                // the budget has room for it, and then need fewer: theirs has none, so that every step is a piece.
                let (parts, n1) = run(f, estimated_ms("", *macs) / if own { 4.5 } else { 18.0 }, batched);
                assert!(n1 > n0, "{name}: {n1} submissions in pieces, {n0} whole: it was not split");
                assert!(parts == whole, "{name}{}: in pieces, {} of {} values differ", if batched { " (batched)" } else { "" }, parts.iter().zip(&whole).filter(|(a, b)| a != b).count(), whole.len());
            }
        }
        dtype::q4x::each_its_own(false);
        eprintln!("{} kernels and shapes, the same bits in pieces", ops.len() + shared.len());
    }
}
