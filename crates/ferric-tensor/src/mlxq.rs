//! **Matrices as MLX stores them in a safetensors file**, multiplied from the file's own bytes: 8-bit affine
//! (`w = scale * q + bias`, one BF16 scale and bias for every 64 inputs of a row) and plain BF16.
//!
//! The codes, 15/16 of an 8-bit matrix, are a [`QFile`] span: on Metal the file's pages themselves, elsewhere one
//! copy of them. The scales and biases lie apart in the file and are gathered once into a small buffer of
//! `scale | bias << 16` words, a row's groups side by side, so that a kernel binds two buffers a matrix and not
//! three.
//!
//! ⚠ A safetensors tensor starts wherever the JSON header ends. In the file this was written for (Cohere
//! Transcribe 2.0, 8-bit) every tensor starts three bytes past a word, so both kernels put each word together
//! from its two halves, and every test runs at all four offsets.
//!
//! Two routes, one contract ([`Then`] says what happens to the product before it is written):
//!
//! - **WGSL**, on every device: f32 throughout. Sixteen lanes split a row of the matrix, so a workgroup streams
//!   four rows and not sixty-four (`flat` kernels are what a Radeon is slowest at), and one weight read serves up
//!   to eight rows of `x`.
//! - **Metal tensor units** (`mlxq.metal`), for [`MIN_ROWS`] rows of `x` or more where the pipeline builds. The
//!   operands enter the matrix units rounded once to fp16; the sums are fp32.
//!
//! ⚠ The second one is ON by default here, where `native_qgemm` asks for it by an environment variable. The
//! reason is what these files are published for: MLX runs such a model in BF16, eight bits of mantissa, so fp16
//! operands (eleven) are nearer to the weights than the authors' own arithmetic, not further. `FERRIC_MLX_PORTABLE`
//! switches it off; both routes are measured against the reference where they are used.

use crate::filew::{FileMap, QFile};
use crate::{empty, run, unibuf, work, Tensor};
use ferric_core::Context;
use std::fmt::Write as _;
use std::sync::Arc;
use wgpu::util::DeviceExt;

/// Rows of `x` from which the tensor units are used; under it, and so for every decoded token, WGSL.
pub const MIN_ROWS: usize = 16;
/// Inputs that share a scale.
const GROUP: usize = 64;
const NO_BIAS: u32 = u32::MAX;

pub mod stack;
pub mod step;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind { Affine8, Bf16 }
impl Kind { fn bytes(self) -> usize { match self { Kind::Affine8 => 1, Kind::Bf16 => 2 } } }

/// What is done with `x·Wᵀ + b` before it is written.
#[derive(Clone, Copy)]
enum Then<'a> {
    Nothing,
    /// `silu(self) * other`: the gate and the up half of an MLP in one dispatch.
    SwiGlu(&'a FileMat),
    /// The first half of the rows times the sigmoid of the second.
    Glu,
    /// `residual + factor * it`.
    AddTo(&'a Tensor, f32),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Mode { Plain, SwiGlu, Glu, Add }

/// How a product is computed: chosen by [`FileMat::route`] or [`FileMat::route_few`], or by a test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route { Wgsl, TensorUnits,
    /// Tensor units reading BF16 weights where they lie, for a few rows (`mlxq/thin.metal`).
    Thin }

/// A `[rows, cols]` matrix (`y = x·Wᵀ + b`) whose numbers stay in the model file.
pub struct FileMat {
    ctx: Arc<Context>,
    codes: QFile,
    /// Byte of the first weight inside `codes`.
    first: u32,
    kind: Kind,
    /// `rows * cols/64` words of `scale | bias << 16` (8-bit only), then the linear's own bias as f32.
    side: Arc<wgpu::Buffer>,
    bias_at: u32,
    pub rows: usize,
    pub cols: usize,
}

impl FileMat {
    /// 8-bit codes at byte `off` of the file, `scales` and `biases` as stored (BF16, `[rows, cols/64]`).
    #[allow(clippy::too_many_arguments)]
    pub fn affine8(ctx: &Arc<Context>, map: &Arc<FileMap>, off: u64, scales: &[u8], biases: &[u8], bias: Option<&[f32]>, rows: usize, cols: usize) -> FileMat {
        assert!(scales.len() == rows * cols / GROUP * 2 && biases.len() == scales.len(), "one BF16 scale and bias for every {GROUP} inputs");
        let pair = |b: &[u8; 2]| u16::from_le_bytes(*b) as u32;
        let words = scales.as_chunks::<2>().0.iter().zip(biases.as_chunks::<2>().0).map(|(s, b)| pair(s) | pair(b) << 16).collect();
        Self::make(ctx, map, off, Kind::Affine8, words, bias, rows, cols)
    }
    /// BF16 numbers at byte `off` of the file.
    pub fn bf16(ctx: &Arc<Context>, map: &Arc<FileMap>, off: u64, bias: Option<&[f32]>, rows: usize, cols: usize) -> FileMat {
        Self::make(ctx, map, off, Kind::Bf16, Vec::new(), bias, rows, cols)
    }
    #[allow(clippy::too_many_arguments)]
    fn make(ctx: &Arc<Context>, map: &Arc<FileMap>, off: u64, kind: Kind, mut side: Vec<u32>, bias: Option<&[f32]>, rows: usize, cols: usize) -> FileMat {
        assert!(rows > 0 && cols > 0 && cols.is_multiple_of(GROUP), "an MLX file matrix is read {GROUP} inputs at a time, and has {cols}");
        let bias_at = match bias {
            Some(b) => { assert_eq!(b.len(), rows); let at = side.len() as u32; side.extend(b.iter().map(|v| v.to_bits())); at }
            None => NO_BIAS,
        };
        if side.is_empty() { side.push(0); }
        let side = Arc::new(ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mlx.side"), contents: bytemuck::cast_slice(&side), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC }));
        // From the word the first byte is in to the word after the last: an off-grid read takes two.
        let start = off / 4 * 4;
        let end = (off + (rows * cols * kind.bytes()) as u64 + 4).min(map.len() as u64);
        FileMat { ctx: ctx.clone(), codes: QFile::bytes(ctx, map, start, (end - start) as usize), first: (off - start) as u32, kind, side, bias_at, rows, cols }
    }

    /// Bytes this matrix is charged for beside the file's pages.
    pub fn side_bytes(&self) -> u64 { self.side.size() }
    /// Bytes of the file it reads.
    pub fn file_bytes(&self) -> usize { self.rows * self.cols * self.kind.bytes() }
    /// Whether the codes are the file's own pages on this device.
    pub fn in_place(&self) -> bool { self.codes.in_place() }

    /// `x·Wᵀ + b`.
    pub fn apply(&self, x: &Tensor) -> Tensor { self.product(x, Then::Nothing, self.route(x)) }
    /// `silu(x·gateᵀ + b) * (x·upᵀ + b)`.
    pub fn swiglu(gate: &FileMat, up: &FileMat, x: &Tensor) -> Tensor { gate.product(x, Then::SwiGlu(up), gate.route(x)) }
    /// A gated linear unit over the matrix's two halves: `a * sigmoid(b)`, `[m, rows/2]`.
    pub fn glu(&self, x: &Tensor) -> Tensor { self.product(x, Then::Glu, self.route(x)) }
    /// `residual + factor * (x·Wᵀ + b)`.
    pub fn add_to(&self, x: &Tensor, residual: &Tensor, factor: f32) -> Tensor { self.product(x, Then::AddTo(residual, factor), self.route(x)) }

    fn route(&self, x: &Tensor) -> Route { if x.shape[0] >= MIN_ROWS && tensor_units(&self.ctx) { Route::TensorUnits } else { Route::Wgsl } }

    /// For [`stack`], which multiplies a few rows many times. One row is as fast without the tensor units.
    fn route_few(&self, rows: usize) -> Route { if rows > 1 && self.thin() { Route::Thin } else { Route::Wgsl } }
    fn thin(&self) -> bool {
        #[cfg(target_os = "macos")]
        { self.kind == Kind::Bf16 && self.first.is_multiple_of(2) && self.rows.is_multiple_of(32) && self.cols.is_multiple_of(256) && tensor_units(&self.ctx) && metal::pipeline(&self.ctx, "thin32_plain").is_some() }
        #[cfg(not(target_os = "macos"))]
        { false }
    }

    fn product(&self, x: &Tensor, then: Then, route: Route) -> Tensor {
        assert!(x.rank() == 2 && x.shape[1] == self.cols, "a [m, {}] input, got {:?}", self.cols, x.shape);
        let x = x.contiguous();
        let (m, k) = (x.shape[0], self.cols);
        let (mode, n, factor) = match then {
            Then::Nothing => (Mode::Plain, self.rows, 0.0),
            Then::SwiGlu(up) => { assert!(up.kind == self.kind && up.rows == self.rows && up.cols == k); (Mode::SwiGlu, self.rows, 0.0) }
            Then::Glu => { assert!(self.rows.is_multiple_of(2)); (Mode::Glu, self.rows / 2, 0.0) }
            Then::AddTo(r, f) => { assert_eq!(r.shape, [m, self.rows]); (Mode::Add, self.rows, f) }
        };
        let (ca, base_a) = self.codes.bind(m);
        let (b, row_b) = match then { Then::SwiGlu(up) => (up, 0), Then::Glu => (self, n), _ => (self, 0) };
        let (cb, base_b) = if std::ptr::eq(b, self) { (ca.clone(), base_a) } else { b.codes.bind(m) };
        let residual = match then { Then::AddTo(r, _) => Some(r.contiguous()), _ => None };
        let dims = unibuf(&self.ctx, &[m as u32, n as u32, k as u32, 0,
                                       base_a + self.first, 0, self.bias_at, 0,
                                       base_b + b.first, row_b as u32, b.bias_at, 0,
                                       factor.to_bits(), 0, 0, 0]);
        let out = empty(&self.ctx, m * n);
        #[cfg(target_os = "macos")]
        if route != Route::Wgsl {
            let (entry, groups) = metal::entry(self.kind, mode, route, m, n);
            let (pipe, layout) = metal::pipeline(&self.ctx, entry).expect("only routed here where it builds");
            crate::record_dispatch(&self.ctx, entry, &pipe, &layout,
                &[&x.buf, &ca, &self.side, &cb, &b.side, residual.as_ref().map_or(&*x.buf, |r| &*r.buf), &out, &dims], groups);
            return Tensor::from_parts(&self.ctx, out, vec![m, n]);
        }
        assert_eq!(route, Route::Wgsl);
        let tile = match m { 1 => 1, 2..=4 => 4, _ => 8 };
        let two = matches!(mode, Mode::SwiGlu | Mode::Glu);
        let mut binds: Vec<&wgpu::Buffer> = vec![&x.buf, &ca, &self.side];
        if two { binds.extend([&*cb, &*b.side]); }
        if let Some(r) = &residual { binds.push(&r.buf); }
        binds.extend([&out, &dims]);
        work(m * n * k * if two { 2 } else { 1 });
        let label = match self.kind { Kind::Affine8 => "matmul_mlx_affine8", Kind::Bf16 => "matmul_mlx_bf16" };
        run(&self.ctx, &wgsl(self.kind, mode, tile), label, &binds, (n.div_ceil(4) as u32, m.div_ceil(tile) as u32, 1));
        Tensor::from_parts(&self.ctx, out, vec![m, n])
    }
}

/// Whether products over many rows run on Metal's tensor units here.
pub fn tensor_units(ctx: &Context) -> bool {
    #[cfg(target_os = "macos")]
    {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        ctx.native_msl && !*OFF.get_or_init(|| std::env::var_os("FERRIC_MLX_PORTABLE").is_some_and(|v| v != "0")) && metal::builds(ctx)
    }
    #[cfg(not(target_os = "macos"))]
    { let _ = ctx; false }
}

/// The portable kernel's text: a workgroup makes four outputs for `tile` rows of `x`, sixteen lanes to an output,
/// each lane taking every sixteenth group of 64 inputs.
fn wgsl(kind: Kind, mode: Mode, tile: usize) -> String {
    let two = matches!(mode, Mode::SwiGlu | Mode::Glu);
    let mut names = vec!["var<storage,read> x: array<vec4<f32>>", "var<storage,read> ca: array<u32>", "var<storage,read> sa: array<u32>"];
    if two { names.extend(["var<storage,read> cb: array<u32>", "var<storage,read> sb: array<u32>"]); }
    if mode == Mode::Add { names.push("var<storage,read> res: array<f32>"); }
    names.extend(["var<storage,read_write> out: array<f32>",
                  // m, n, k, - | a: first byte, first row, bias word, - | b: the same | factor
                  "var<uniform> d: array<vec4<u32>, 4>"]);
    let mut s = String::new();
    for (i, n) in names.iter().enumerate() { let _ = writeln!(s, "@group(0) @binding({i}) {n};"); }
    for p in if two { &["a", "b"][..] } else { &["a"] } { let _ = writeln!(s, "var<workgroup> part_{p}: array<f32, {}>;", 64 * tile); }
    let _ = write!(s, "@compute @workgroup_size(64)\nfn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let m0 = wg.y * {tile}u; let o = wg.x * 4u + (li >> 4u); let lane = li & 15u;
    let used = min(o, d[0].y - 1u); let k = d[0].z; let groups = k >> 6u; let quads = k >> 2u;\n");
    for (p, at) in [("a", 1), ("b", 2)].into_iter().take(if two { 2 } else { 1 }) {
        let bytes = kind.bytes();
        let _ = write!(s, "    {{
        let row = d[{at}].y + used; let byte0 = d[{at}].x + row * k * {bytes}u;
        let down = 8u * (byte0 & 3u); let up = 31u - down;\n");
        for r in 0..tile { let _ = writeln!(s, "        let x{r} = (m0 + {r}u) * quads; var t{r} = 0.0;"); }
        s.push_str("        for (var g = lane; g < groups; g = g + 16u) {\n");
        if kind == Kind::Affine8 {
            let _ = writeln!(s, "            let e = s{p}[row * groups + g]; let scale = bitcast<f32>(e << 16u); let low = bitcast<f32>(e & 0xffff0000u);");
        }
        let _ = write!(s, "            let c0 = (byte0 >> 2u) + g * {}u; var w = c{p}[c0];\n            for (var i = 0u; i < 16u; i = i + 1u) {{\n", 16 * bytes);
        s.push_str(&match kind {
            Kind::Affine8 => format!("                let n1 = c{p}[c0 + i + 1u]; let word = (w >> down) | ((n1 << up) << 1u); w = n1;
                let v = vec4<f32>(unpack4xU8(word)) * scale + low;\n"),
            Kind::Bf16 => format!("                let n1 = c{p}[c0 + 2u * i + 1u]; let n2 = c{p}[c0 + 2u * i + 2u];
                let l = (w >> down) | ((n1 << up) << 1u); let h = (n1 >> down) | ((n2 << up) << 1u); w = n2;
                let v = bitcast<vec4<f32>>(vec4<u32>(l << 16u, l & 0xffff0000u, h << 16u, h & 0xffff0000u));\n"),
        });
        s.push_str("                let q = g * 16u + i;\n");
        for r in 0..tile { let _ = writeln!(s, "                t{r} = t{r} + dot(v, x[x{r} + q]);"); }
        s.push_str("            }\n        }\n");
        for r in 0..tile { let _ = writeln!(s, "        part_{p}[{}u + li] = t{r};", 64 * r); }
        s.push_str("    }\n");
    }
    let _ = write!(s, "    workgroupBarrier();
    if (lane != 0u || o >= d[0].y) {{ return; }}
    for (var r = 0u; r < {tile}u; r = r + 1u) {{
        let m = m0 + r; if (m >= d[0].x) {{ return; }}
        var a = 0.0; for (var l = 0u; l < 16u; l = l + 1u) {{ a = a + part_a[r * 64u + li + l]; }}
        if (d[1].z != 0xffffffffu) {{ a = a + bitcast<f32>(sa[d[1].z + d[1].y + o]); }}\n");
    if two {
        s.push_str("        var b = 0.0; for (var l = 0u; l < 16u; l = l + 1u) { b = b + part_b[r * 64u + li + l]; }
        if (d[2].z != 0xffffffffu) { b = b + bitcast<f32>(sb[d[2].z + d[2].y + o]); }\n");
    }
    s.push_str(match mode {
        Mode::Plain => "",
        Mode::SwiGlu => "        a = a / (1.0 + exp(-a)) * b;\n",
        Mode::Glu => "        a = a / (1.0 + exp(-b));\n",
        Mode::Add => "        a = res[m * d[0].y + o] + bitcast<f32>(d[3].x) * a;\n",
    });
    s.push_str("        out[m * d[0].y + o] = a;\n    }\n}\n");
    s
}

/// Attention of `[tq, heads * width]` queries over all `[tk, heads * width]` keys and values, unmasked.
/// Three dispatches on tensor units; elsewhere the composed [`crate::nn::full_attention_kv`].
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, heads: usize) -> Tensor {
    #[cfg(target_os = "macos")]
    if q.shape[0] >= MIN_ROWS && tensor_units(&q.ctx) { return metal::attention(q, k, v, heads); }
    crate::nn::full_attention_kv(q, k, v, heads, heads)
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;
    use std::borrow::Cow;

    const SRC: &str = include_str!("mlxq.metal");
    const THIN: &str = include_str!("mlxq/thin.metal");
    const THREADS: u32 = 128;
    type Built = (wgpu::ComputePipeline, wgpu::BindGroupLayout);
    thread_local! {
        // By device like every pipeline here; `None` for one that did not build, so it is tried once.
        static PIPES: std::cell::RefCell<std::collections::HashMap<(usize, &'static str), Option<Built>>> = Default::default();
    }

    /// The kernel's name, and its workgroups for `m` rows and `n` outputs.
    pub(super) fn entry(kind: Kind, mode: Mode, route: Route, m: usize, n: usize) -> (&'static str, (u32, u32, u32)) {
        if route == Route::Thin {
            let few = m <= 8;
            let name = match (mode, few) {
                (Mode::Plain, true) => "thin8_plain", (Mode::SwiGlu, true) => "thin8_swiglu", (Mode::Add, true) => "thin8_add",
                (Mode::Plain, false) => "thin32_plain", (Mode::SwiGlu, false) => "thin32_swiglu", (Mode::Add, false) => "thin32_add",
                (Mode::Glu, _) => unreachable!("no thin kernel for a GLU"),
            };
            return (name, (m.div_ceil(if few { 8 } else { 32 }) as u32, n.div_ceil(32) as u32, 1));
        }
        let cols = if matches!(mode, Mode::SwiGlu | Mode::Glu) { 32 } else { 64 };
        (match (kind, mode) {
            (Kind::Affine8, Mode::Plain) => "mlx_affine8_plain", (Kind::Affine8, Mode::SwiGlu) => "mlx_affine8_swiglu",
            (Kind::Affine8, Mode::Glu) => "mlx_affine8_glu", (Kind::Affine8, Mode::Add) => "mlx_affine8_add",
            (Kind::Bf16, Mode::Plain) => "mlx_bf16_plain", (Kind::Bf16, Mode::SwiGlu) => "mlx_bf16_swiglu",
            (Kind::Bf16, Mode::Glu) => "mlx_bf16_glu", (Kind::Bf16, Mode::Add) => "mlx_bf16_add",
        }, (n.div_ceil(cols) as u32, m.div_ceil(64) as u32, 1))
    }
    /// Whether this Mac's system and graphics unit take the kernels at all.
    pub(super) fn builds(ctx: &Context) -> bool { pipeline(ctx, "mlx_affine8_plain").is_some() }

    pub(super) fn pipeline(ctx: &Context, name: &'static str) -> Option<Built> {
        let key = (&ctx.device as *const wgpu::Device as usize, name);
        PIPES.with(|p| p.borrow_mut().entry(key).or_insert_with(|| build(ctx, name)).clone())
    }

    fn build(ctx: &Context, name: &'static str) -> Option<Built> {
        if !ctx.native_msl { return None; }
        let dev = &ctx.device;
        // A system without tensor operations must decline, not end the process.
        //
        // Metal reports `newComputePipelineState` failure as `PipelineError::Linkage`, which wgpu
        // surfaces as an Internal error. A Validation-only scope does not catch that, so the
        // default uncaptured handler panics. GitHub's macos-latest runner is a paravirtual GPU
        // whose Metal compiler rejects the cooperative-tensor `matmul2d` body with
        // `unsupported deferred-static-alloca-size`; physical Apple GPUs compile the same shader.
        let built = crate::catch_pipeline_errors(dev, || {
            let module = unsafe {
                dev.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                    label: Some("mlxq"),
                    entry_points: Cow::Owned(vec![wgpu::PassthroughShaderEntryPoint { name: name.into(), workgroup_size: (THREADS, 1, 1) }]),
                    msl: Some(Cow::Borrowed(if name.starts_with("thin") { THIN } else { SRC })),
                    ..Default::default()
                })
            };
            // Every binding but the last two is read; then the output, then the sizes.
            let n = if name == "mm_strided" { 4 } else { 8 };
            let entries: Vec<_> = (0..n).map(|i| wgpu::BindGroupLayoutEntry {
                binding: i, visibility: wgpu::ShaderStages::COMPUTE, count: None,
                ty: wgpu::BindingType::Buffer {
                    ty: if i == n - 1 { wgpu::BufferBindingType::Uniform } else { wgpu::BufferBindingType::Storage { read_only: i != n - 2 } },
                    has_dynamic_offset: false, min_binding_size: None },
            }).collect();
            let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("mlxq"), entries: &entries });
            let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("mlxq"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
            let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name), layout: Some(&layout), module: &module, entry_point: Some(name), compilation_options: Default::default(), cache: None });
            (pipe, bgl)
        });
        match built {
            Ok(pair) => Some(pair),
            Err(e) => {
                eprintln!("ferric: the tensor-unit kernels did not build here ({e}); using the portable ones");
                None
            }
        }
    }

    /// `y[h, m, n] = factor * sum_k a[h, m, k] * w[h, n, k]`; strides are `(row, k, head)` of `a`, `(n, k, head)` of `w`
    /// and `(row, head)` of the result.
    #[allow(clippy::too_many_arguments)]
    fn strided(ctx: &Arc<Context>, a: &Tensor, w: &Tensor, (m, n, k, h): (usize, usize, usize, usize), sa: [usize; 3], sw: [usize; 3], so: [usize; 2], factor: f32) -> wgpu::Buffer {
        let (pipe, layout) = pipeline(ctx, "mm_strided").expect("only routed here where it builds");
        let out = empty(ctx, m * n * h);
        let v = [m, n, k, h, sa[0], sa[1], sa[2], sw[0], sw[1], sw[2], so[0], so[1]].map(|v| v as u32);
        let mut dims = v.to_vec();
        dims.extend([factor.to_bits(), 0, 0, 0]);
        crate::record_dispatch(ctx, "mm_strided", &pipe, &layout, &[&a.buf, &w.buf, &out, &unibuf(ctx, &dims)],
                               (n.div_ceil(64) as u32, m.div_ceil(64) as u32, h as u32));
        out
    }

    pub(super) fn attention(q: &Tensor, k: &Tensor, v: &Tensor, heads: usize) -> Tensor {
        let (q, k, v) = (q.contiguous(), k.contiguous(), v.contiguous());
        let (tq, tk, width) = (q.shape[0], k.shape[0], q.shape[1]);
        let dh = width / heads;
        assert!(dh * heads == width && k.shape == [tk, width] && v.shape == [tk, width]);
        let scores = strided(&q.ctx, &q, &k, (tq, tk, dh, heads), [width, 1, dh], [width, 1, dh], [tk, tq * tk], 1.0 / (dh as f32).sqrt());
        let weights = Tensor::from_parts(&q.ctx, scores, vec![heads * tq, tk]).softmax(1);
        let out = strided(&q.ctx, &weights, &v, (tq, dh, tk, heads), [tk, 1, tq * tk], [1, width, dh], [width, dh], 1.0);
        Tensor::from_parts(&q.ctx, out, vec![tq, width])
    }
}

// ---- the other kernels a conformer needs ----

/// Per-head RMS norm, then (with a table) rotary embedding: `x [t, heads * dh]`, `w [dh]`. `table` holds
/// `(cos, sin)` pairs, `dh/2` a position ([`rotary_table`]), row 0 of `x` standing at position `at`.
pub fn norm_rotate(x: &Tensor, w: &Tensor, eps: f32, table: Option<(&Tensor, usize)>) -> Tensor {
    let x = x.contiguous();
    let (t, dh) = (x.shape[0], w.numel());
    let heads = x.shape[1] / dh;
    let Some((table, at)) = table else {
        return x.reshape(&[t * heads, dh]).rmsnorm(w, eps).reshape(&[t, heads * dh]);
    };
    assert!(table.numel() >= (at + t) * dh, "the rotary table is shorter than the sequence");
    let out = empty(&x.ctx, x.numel());
    let heads_total = t * heads;
    run(&x.ctx, NORM_ROTATE, "norm_rotate", &[&x.buf, &w.contiguous().buf, &table.contiguous().buf, &out,
        &unibuf(&x.ctx, &[heads_total as u32, heads as u32, dh as u32, at as u32, eps.to_bits(), 0, 0, 0])],
        (heads_total.div_ceil(64) as u32, 1, 1));
    Tensor::from_parts(&x.ctx, out, x.shape.clone())
}
const NORM_ROTATE: &str = "
@group(0) @binding(0) var<storage,read> x: array<f32>;
@group(0) @binding(1) var<storage,read> weight: array<f32>;
@group(0) @binding(2) var<storage,read> table: array<vec2<f32>>;
@group(0) @binding(3) var<storage,read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> d: array<vec4<u32>, 2>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x; let dh = d[0].z; let half = dh / 2u;
    if (i >= d[0].x) { return; }
    let b = i * dh; let row = (d[0].w + i / d[0].y) * half;
    var sum = 0.0;
    for (var c = 0u; c < dh; c = c + 1u) { let v = x[b + c]; sum = sum + v * v; }
    let inv = 1.0 / sqrt(sum / f32(dh) + bitcast<f32>(d[1].x));
    for (var c = 0u; c < half; c = c + 1u) {
        let p = x[b + c] * inv * weight[c]; let q = x[b + c + half] * inv * weight[c + half];
        let cs = table[row + c];
        out[b + c] = p * cs.x - q * cs.y;
        out[b + c + half] = q * cs.x + p * cs.y;
    }
}
";

/// `(cos, sin)` of `position / base^(2c/dh)` for `n` positions, as `[n, dh]`.
pub fn rotary_table(ctx: &Arc<Context>, n: usize, dh: usize, base: f64) -> Tensor {
    let inv: Vec<f64> = (0..dh / 2).map(|c| 1.0 / base.powf(2.0 * c as f64 / dh as f64)).collect();
    let v: Vec<f32> = (0..n).flat_map(|p| inv.iter().flat_map(move |f| { let (s, c) = (p as f64 * f).sin_cos(); [c as f32, s as f32] })).collect();
    Tensor::from_vec(ctx, &v, &[n, dh])
}

/// `silu(depthwise(x) + b)`: `x [t, c]`, `w [c, taps]` centred (`taps` odd, zeros past both ends), `b [c]`.
pub fn depthwise_silu(x: &Tensor, w: &Tensor, b: &Tensor) -> Tensor {
    let x = x.contiguous();
    let (t, c, taps) = (x.shape[0], x.shape[1], w.shape[1]);
    assert!(w.shape[0] == c && b.numel() == c && taps % 2 == 1);
    let out = empty(&x.ctx, t * c);
    work(t * c * taps);
    run(&x.ctx, DEPTHWISE_SILU, "depthwise_silu", &[&x.buf, &w.contiguous().buf, &b.contiguous().buf, &out,
        &unibuf(&x.ctx, &[t as u32, c as u32, taps as u32, 0])], (c.div_ceil(64) as u32, t as u32, 1));
    Tensor::from_parts(&x.ctx, out, vec![t, c])
}
const DEPTHWISE_SILU: &str = "
@group(0) @binding(0) var<storage,read> x: array<f32>;
@group(0) @binding(1) var<storage,read> w: array<f32>;
@group(0) @binding(2) var<storage,read> b: array<f32>;
@group(0) @binding(3) var<storage,read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> d: vec4<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x; let t = gid.y;
    if (c >= d.y || t >= d.x) { return; }
    var a = b[c];
    let side = d.z / 2u;
    for (var j = 0u; j < d.z; j = j + 1u) {
        let at = t + j;
        if (at >= side && at - side < d.x) { a = a + w[c * d.z + j] * x[(at - side) * d.y + c]; }
    }
    out[t * d.y + c] = a / (1.0 + exp(-a));
}
";

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) struct Rng(pub(super) u64);
    impl Rng {
        pub(super) fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
        pub(super) fn unit(&mut self) -> f32 { (self.next() % 2_000_001) as f32 / 1e6 - 1.0 }
    }
    pub(super) fn ctx() -> Option<Arc<Context>> { pollster::block_on(Context::new()).ok().map(Arc::new) }
    fn bf16(v: f32) -> u16 { (v.to_bits() >> 16) as u16 }
    fn bf16_back(v: u16) -> f64 { f32::from_bits((v as u32) << 16) as f64 }
    fn read(t: &Tensor) -> Vec<f32> { pollster::block_on(t.to_vec()) }
    fn bytes(v: &[u16]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

    /// A matrix written `off` bytes past a word in a file of its own, and its numbers in f64 as the format defines them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn matrix(ctx: &Arc<Context>, rng: &mut Rng, kind: Kind, off: usize, rows: usize, cols: usize, with_bias: bool, tag: &str) -> (FileMat, Vec<f64>, Vec<f64>) {
        let mut file = vec![0xA5u8; 4096 + off];
        let bias: Vec<f32> = (0..rows).map(|_| rng.unit()).collect();
        let (mut scales, mut lows, mut w) = (Vec::new(), Vec::new(), Vec::new());
        if kind == Kind::Affine8 {
            for _ in 0..rows * cols / GROUP {
                let (s, b) = (bf16(0.002 + 0.001 * rng.unit()), bf16(-0.25 + 0.05 * rng.unit()));
                scales.push(s); lows.push(b);
                for _ in 0..GROUP { let q = rng.next() as u8; file.push(q); w.push(bf16_back(s) * q as f64 + bf16_back(b)); }
            }
        } else {
            for _ in 0..rows * cols { let v = bf16(0.3 * rng.unit()); file.extend(v.to_le_bytes()); w.push(bf16_back(v)); }
        }
        // What follows a tensor in the file must not leak into it.
        file.extend([0x5Au8; 5]);
        let path = std::env::temp_dir().join(format!("ferric-mlxq-{}-{tag}-{off}-{rows}x{cols}-{:x}", std::process::id(), rng.next()));
        std::fs::write(&path, &file).unwrap();
        let map = FileMap::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let b = with_bias.then_some(&bias[..]);
        let at = (4096 + off) as u64;
        let m = if kind == Kind::Affine8 { FileMat::affine8(ctx, &map, at, &bytes(&scales), &bytes(&lows), b, rows, cols) } else { FileMat::bf16(ctx, &map, at, b, rows, cols) };
        (m, w, if with_bias { bias.iter().map(|&v| v as f64).collect() } else { vec![0.0; rows] })
    }
    /// `x·Wᵀ + b` in f64, and the largest sum of magnitudes behind any output.
    fn exact(x: &[f32], w: &[f64], b: &[f64], cols: usize) -> (Vec<f64>, f64) {
        let (mut out, mut most) = (Vec::new(), 0f64);
        for r in x.chunks(cols) {
            for (row, b) in w.chunks(cols).zip(b) {
                let (mut a, mut m) = (*b, b.abs());
                for (x, w) in r.iter().zip(row) { a += *x as f64 * w; m += (*x as f64 * w).abs(); }
                out.push(a); most = most.max(m);
            }
        }
        (out, most)
    }
    fn worst(got: &[f32], want: &[f64]) -> f64 {
        assert_eq!(got.len(), want.len());
        got.iter().zip(want).map(|(g, w)| if g.is_finite() { (*g as f64 - w).abs() } else { f64::INFINITY }).fold(0.0, f64::max)
    }
    fn silu(a: f64) -> f64 { a / (1.0 + (-a).exp()) }

    /// Every product, both kinds, at all four places a tensor can start against the word grid and for row counts
    /// on both sides of each tile, against the format's definition in f64. The portable route must sit at f32
    /// noise and the tensor units at the rounding of their fp16 operands.
    #[test]
    fn every_product_is_the_formats_own() {
        let Some(ctx) = ctx() else { return };
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut routes = vec![Route::Wgsl];
        if tensor_units(&ctx) { routes.push(Route::TensorUnits); } else { eprintln!("no tensor-unit kernels here: portable route only"); }
        for kind in [Kind::Affine8, Kind::Bf16] {
            for (off, m, rows, cols, bias) in [(0, 1, 70, 64, true), (1, 3, 6, 1280, false), (2, 70, 130, 192, true), (3, 9, 66, 1088, true), (3, 1, 34, 1024, false), (3, 65, 128, 320, true)] {
                let (a, wa, ba) = matrix(&ctx, &mut rng, kind, off, rows, cols, bias, "a");
                let (b, wb, bb) = matrix(&ctx, &mut rng, kind, (off + 1) % 4, rows, cols, !bias, "b");
                let x: Vec<f32> = (0..m * cols).map(|_| rng.unit()).collect();
                let res: Vec<f32> = (0..m * rows).map(|_| rng.unit()).collect();
                let (xt, rt) = (Tensor::from_vec(&ctx, &x, &[m, cols]), Tensor::from_vec(&ctx, &res, &[m, rows]));
                let ((ya, ma), (yb, mb)) = (exact(&x, &wa, &ba, cols), exact(&x, &wb, &bb, cols));
                let size = ma.max(mb);
                let half = rows / 2;
                let glu: Vec<f64> = ya.chunks(rows).flat_map(|r| (0..half).map(move |i| r[i] / (1.0 + (-r[half + i]).exp()))).collect();
                let swi: Vec<f64> = ya.iter().zip(&yb).map(|(g, u)| silu(*g) * u).collect();
                let add: Vec<f64> = ya.iter().zip(&res).map(|(y, r)| *r as f64 + 0.5 * y).collect();
                for &route in &routes {
                    let tol = if route == Route::Wgsl { 3e-6 } else { 6e-4 } * size;
                    let gate = tol * (1.0 + yb.iter().fold(0f64, |m, v| m.max(v.abs())) + ya.iter().fold(0f64, |m, v| m.max(v.abs())));
                    for (what, got, want, tol) in [
                        ("plain", a.product(&xt, Then::Nothing, route), &ya, tol), ("swiglu", a.product(&xt, Then::SwiGlu(&b), route), &swi, gate),
                        ("glu", a.product(&xt, Then::Glu, route), &glu, gate), ("add", a.product(&xt, Then::AddTo(&rt, 0.5), route), &add, tol)] {
                        let e = worst(&read(&got), want);
                        assert!(e <= tol, "{kind:?} {route:?} {what} at byte {off} of a word, {m} x [{rows}, {cols}]: off by {e:.3e}, allowed {tol:.3e}");
                    }
                    // The same test must see a matrix read one byte out of place.
                    let slipped = FileMat { first: a.first ^ 1, ..matrix_again(&a) };
                    let e = worst(&read(&slipped.product(&xt, Then::Nothing, route)), &ya);
                    assert!(e > 10.0 * tol, "{kind:?} {route:?}: a matrix read a byte out of place was not noticed ({e:.3e} against {tol:.3e})");
                }
            }
        }
    }
    fn matrix_again(a: &FileMat) -> FileMat {
        let (map, off, len) = a.codes.range();
        FileMat { ctx: a.ctx.clone(), codes: QFile::bytes(&a.ctx, map, off, len), first: a.first, kind: a.kind, side: a.side.clone(), bias_at: a.bias_at, rows: a.rows, cols: a.cols }
    }

    /// A row's result does not depend on the rows beside it.
    #[test]
    fn a_row_alone_is_the_row_in_company() {
        let Some(ctx) = ctx() else { return };
        let mut rng = Rng(77);
        let (a, ..) = matrix(&ctx, &mut rng, Kind::Affine8, 3, 40, 256, true, "row");
        let x: Vec<f32> = (0..70 * 256).map(|_| rng.unit()).collect();
        for route in [Route::Wgsl, Route::TensorUnits] {
            if route == Route::TensorUnits && !tensor_units(&ctx) { continue; }
            let all = read(&a.product(&Tensor::from_vec(&ctx, &x, &[70, 256]), Then::Nothing, route));
            let last = read(&a.product(&Tensor::from_vec(&ctx, &x[66 * 256..], &[4, 256]), Then::Nothing, route));
            assert_eq!(all[66 * 40..], last[..], "{route:?}");
        }
    }

    #[test]
    fn attention_is_the_composed_one() {
        let Some(ctx) = ctx() else { return };
        let mut rng = Rng(5);
        for (tq, tk, heads, dh) in [(70, 70, 8, 160), (17, 100, 3, 64), (130, 33, 2, 96)] {
            let t = |n: usize, rng: &mut Rng| Tensor::from_vec(&ctx, &(0..n * heads * dh).map(|_| rng.unit()).collect::<Vec<_>>(), &[n, heads * dh]);
            let (q, k, v) = (t(tq, &mut rng), t(tk, &mut rng), t(tk, &mut rng));
            let (a, b) = (read(&attention(&q, &k, &v, heads)), read(&crate::nn::full_attention_kv(&q, &k, &v, heads, heads)));
            let e = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(e < 1e-3, "{tq} x {tk}, {heads} heads of {dh}: {e:.3e}");
        }
    }

    #[test]
    fn norm_and_rotation_are_the_separate_kernels() {
        let Some(ctx) = ctx() else { return };
        let mut rng = Rng(6);
        let (t, heads, dh, at) = (21, 8, 160, 5);
        let x = Tensor::from_vec(&ctx, &(0..t * heads * dh).map(|_| rng.unit()).collect::<Vec<_>>(), &[t, heads * dh]);
        let w = Tensor::from_vec(&ctx, &(0..dh).map(|_| 1.0 + rng.unit()).collect::<Vec<_>>(), &[dh]);
        let table = rotary_table(&ctx, 64, dh, 10000.0);
        let normed = x.reshape(&[t * heads, dh]).rmsnorm(&w, 1e-6).reshape(&[t, heads * dh]);
        let far = |a: &Tensor, b: &Tensor| read(a).iter().zip(read(b)).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(far(&norm_rotate(&x, &w, 1e-6, Some((&table, at))), &normed.rope(heads, dh, 10000.0, at)) < 1e-4);
        assert!(far(&norm_rotate(&x, &w, 1e-6, None), &normed) == 0.0);
        assert!(far(&norm_rotate(&x, &w, 1e-6, Some((&table, at + 1))), &normed.rope(heads, dh, 10000.0, at)) > 1e-2, "a position out of place was not noticed");
    }

    #[test]
    fn the_depthwise_kernel_is_its_definition() {
        let Some(ctx) = ctx() else { return };
        let mut rng = Rng(8);
        for (t, c, taps) in [(3, 70, 9), (40, 130, 9), (20, 64, 5)] {
            let mut v = |n: usize| (0..n).map(|_| rng.unit()).collect::<Vec<f32>>();
            let (x, w, b) = (v(t * c), v(c * taps), v(c));
            let got = read(&depthwise_silu(&Tensor::from_vec(&ctx, &x, &[t, c]), &Tensor::from_vec(&ctx, &w, &[c, taps]), &Tensor::from_vec(&ctx, &b, &[c])));
            for i in 0..t { for ch in 0..c {
                let mut a = b[ch] as f64;
                for j in 0..taps { let at = (i + j) as isize - (taps / 2) as isize; if at >= 0 && (at as usize) < t { a += w[ch * taps + j] as f64 * x[at as usize * c + ch] as f64; } }
                assert!((got[i * c + ch] as f64 - silu(a)).abs() < 1e-5, "{t} x {c}, {taps} taps, at {i}, {ch}");
            } }
        }
    }

    /// `cargo test --release -p ferric-tensor --lib mlxq::tests::rates -- --ignored --nocapture`: G multiply-adds a
    /// second at the sizes of a speech encoder, of one decoded token, and of a flow's few rows.
    #[test]
    #[ignore]
    fn rates() {
        let Some(ctx) = ctx() else { return };
        let mut rng = Rng(9);
        for (kind, m, rows, cols) in [(Kind::Affine8, 1, 1024, 1024), (Kind::Affine8, 1, 16384, 1024), (Kind::Affine8, 6, 1024, 1024), (Kind::Affine8, 64, 1280, 1280), (Kind::Affine8, 438, 1280, 3840), (Kind::Bf16, 438, 2560, 1280), (Kind::Bf16, 28000, 256, 256),
                                      (Kind::Bf16, 1, 3072, 2048), (Kind::Bf16, 4, 3072, 2048), (Kind::Bf16, 22, 4096, 1024), (Kind::Bf16, 88, 4096, 1024)] {
            let (a, ..) = matrix(&ctx, &mut rng, kind, 3, rows, cols, true, "rate");
            let x = Tensor::from_vec(&ctx, &(0..m * cols).map(|_| rng.unit()).collect::<Vec<_>>(), &[m, cols]);
            for route in [Route::Wgsl, Route::TensorUnits] {
                if route == Route::TensorUnits && !tensor_units(&ctx) { continue; }
                let mut best = f64::INFINITY;
                for _ in 0..5 {
                    let n = if m * rows * cols > 100_000_000 { 2 } else { 20 };
                    let t = std::time::Instant::now();
                    crate::batch(&ctx, || for _ in 0..n { a.product(&x, Then::Nothing, route); });
                    crate::device_sync(&ctx);
                    best = best.min(t.elapsed().as_secs_f64() / n as f64);
                }
                eprintln!("{kind:?} {m:>5} x [{rows}, {cols}] {route:?}: {:.3} ms, {:.0} G/s", best * 1e3, (m * rows * cols) as f64 / best / 1e9);
            }
        }
    }
}
