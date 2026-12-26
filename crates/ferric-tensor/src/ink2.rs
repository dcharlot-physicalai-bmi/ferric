//! **The Inkling 2 family's own operators as device kernels**, so that a whole layer visit (and so a
//! decoded token) runs without the host: depth mixing, the loop controllers, short convolutions with
//! per-visit state, relative-position attention with a per-query sink, the biased top-k router, and
//! the routed SiTU experts over one slab per layer.
//!
//! The driver is `ferric_llama::inkling2`; this module knows shapes and arithmetic, not the model.
//! It is a child of `dtype` because the packed weights' buffers and block decoders are private there.
//!
//! Rules every kernel here keeps:
//! - **A row's result never depends on the rows beside it**, nor on how a prompt was cut: sums run in
//!   an order fixed by the position, the channel and the workgroup size, never by the row count. The
//!   gate's "decode-by-one equals prefill, bit for bit" is that property.
//! - Rows come first in every working buffer (`[row][...]`), so one set of buffers sized for
//!   [`Dims::rows`] serves every row count, and bind groups over them can be kept.
//! - `vec4` storage throughout: every width (`d`, the head width, the bias width, the gate rank) must
//!   be a multiple of 4 ([`Dims::check`]).
use super::{Q5_KWeights, Q8_0Weights, Nvfp4Weights, QMatrix, QShard,
            NVFP4_BODY, NVFP4_HELPERS, Q4_K_HELPERS, Q5_K_INNER, SITU_ROWDOT_NVFP4, SITU_ROWDOT_Q5_K};
use ferric_core::Context;
use wgpu::util::DeviceExt;
pub use wgpu::{BindGroup, Buffer};

/// "No such thing" in a uniform (`Mix::store`, `Mix::weight`).
pub const NONE: u32 = u32::MAX;

/// What the kernels are compiled for. One model has one of these.
#[derive(Clone, Debug)]
pub struct Dims {
    /// Rows a working buffer holds: the most tokens one pass may carry.
    pub rows: usize,
    pub d: usize,
    pub head_dim: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_rel: usize,
    /// Convolution taps (the history is one less).
    pub conv: usize,
    pub gate_rank: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub ff: usize,
    /// Normalized block inputs one pass keeps (every pass of the loop has its own).
    pub n_state: usize,
    /// The window of a window layer, and the distances the bias of a window / a full layer covers.
    pub n_swa: usize,
    pub extent: [usize; 2],
    pub eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_scale_floor: f32,
    pub log_scale_alpha: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub expert_weights_scale: f32,
    pub softcap: f32,
}

impl Dims {
    /// Why these kernels cannot run a model of this shape, if they cannot.
    pub fn check(&self) -> Result<(), String> {
        for (what, v) in [("embedding width", self.d), ("head width", self.head_dim), ("relative width", self.n_rel),
                          ("gate rank", self.gate_rank), ("expert count", self.n_expert)] {
            if v == 0 || !v.is_multiple_of(4) { return Err(format!("the {what} {v} is not a multiple of 4")); }
        }
        if !matches!(self.gate_rank, 16 | 32 | 64 | 128) { return Err(format!("gate rank {}", self.gate_rank)); }
        if !256usize.is_multiple_of(self.n_expert) { return Err(format!("{} experts do not divide a workgroup of 256", self.n_expert)); }
        if !(1..=8).contains(&self.n_used) || self.n_used > self.n_expert { return Err(format!("{} experts per token", self.n_used)); }
        if !matches!(self.head_dim, 16 | 32 | 64 | 128) { return Err(format!("head width {}", self.head_dim)); }
        if self.n_state > 8 { return Err(format!("{} residual blocks per pass set", self.n_state)); }
        if !(2..=16).contains(&self.conv) { return Err(format!("{} convolution taps", self.conv)); }
        Ok(())
    }
    /// K (and V) channels.
    pub fn kd(&self) -> usize { self.head_dim * self.n_head_kv }
    /// Outputs of the stacked projection `q | rel | gate | k | v`.
    pub fn proj_rows(&self) -> usize { (2 * self.head_dim + self.n_rel) * self.n_head + 2 * self.kd() }
    /// Outputs of the stacked small projection: a sink per head, then the K and V tap logits.
    pub fn small_rows(&self) -> usize { self.n_head + 2 * self.conv * self.n_head_kv }
    /// Channels of one visit's convolution history: K, V, the attention output, the expert output.
    pub fn conv_channels(&self) -> usize { 2 * self.kd() + 2 * self.d }

    /// Offsets of the per-layer vectors in one static buffer, in f32s (all multiples of 4).
    pub fn offsets(&self) -> Offsets {
        let (d, kd, nc) = (self.d, self.kd(), self.conv);
        let attn_query = 0;
        let attn_norm = attn_query + 3 * d;
        let ffn_query = attn_norm + 3 * d;
        let ffn_norm = ffn_query + d;
        let post_conv = ffn_norm + d;
        let ffn_conv = post_conv + nc * d;
        let k_conv = ffn_conv + nc * d;
        let v_conv = k_conv + nc * kd;
        let q_clip = v_conv + nc * kd;
        let rel_clip = q_clip + self.n_head * self.head_dim;
        let sel_bias = rel_clip + self.n_head * self.n_rel;
        let down_scale = sel_bias + self.n_expert;
        let rel_bias = down_scale + self.n_expert;
        Offsets { attn_query, attn_norm, ffn_query, ffn_norm, post_conv, ffn_conv, k_conv, v_conv, q_clip, rel_clip,
                  sel_bias, down_scale, rel_bias }
    }
    /// f32s of one controller in the controller buffer: `down [rank][2d]`, `gain [d][rank]`, `forget [d][rank]`.
    pub fn ctrl_len(&self) -> usize { 4 * self.d * self.gate_rank }
}

/// See [`Dims::offsets`]. Convolution taps are stored tap-major (`[conv][channel]`, tap 0 the oldest).
#[derive(Clone, Debug)]
pub struct Offsets {
    pub attn_query: usize, pub attn_norm: usize, pub ffn_query: usize, pub ffn_norm: usize, pub post_conv: usize,
    pub ffn_conv: usize, pub k_conv: usize, pub v_conv: usize, pub q_clip: usize, pub rel_clip: usize,
    pub sel_bias: usize, pub down_scale: usize, pub rel_bias: usize,
}

/// A compiled kernel. Kept by the model, so a dispatch costs neither a shader hash nor a layout.
pub struct Kernel { label: &'static str, pipe: wgpu::ComputePipeline, bgl: wgpu::BindGroupLayout }

impl Kernel {
    fn new(ctx: &Context, label: &'static str, wgsl: &str) -> Kernel {
        let desc = wgpu::ShaderModuleDescriptor {
            label: Some(label), source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(wgsl)) };
        // Two things wgpu adds to every kernel are left out of these (`FERRIC_INK2_GUARDED=1` puts them
        // back, for an A/B): a counter in every loop, against endless ones, and the zeroing of
        // workgroup memory before main. Buffer bounds checks stay.
        let guarded = std::env::var("FERRIC_INK2_GUARDED").is_ok_and(|v| v == "1");
        #[cfg(not(target_arch = "wasm32"))]
        let module = if guarded { ctx.device.create_shader_module(desc) } else {
            let mut checks = wgpu::ShaderRuntimeChecks::checked();
            checks.force_loop_bounding = false;
            // SAFETY: the one check turned off asks that no loop runs forever. Every loop in this module's
            // WGSL and in the block decoders it splices in counts an index up to a bound that is not
            // written inside the loop.
            unsafe { ctx.device.create_shader_module_trusted(desc, checks) }
        };
        #[cfg(target_arch = "wasm32")]
        let module = ctx.device.create_shader_module(desc);
        let pipe = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label), layout: None, module: &module, entry_point: Some("main"),
            // Every kernel here writes a workgroup variable before any thread reads it.
            compilation_options: wgpu::PipelineCompilationOptions { zero_initialize_workgroup_memory: guarded, ..Default::default() },
            cache: None });
        let bgl = pipe.get_bind_group_layout(0);
        Kernel { label, pipe, bgl }
    }
    pub fn label(&self) -> &'static str { self.label }
    /// Buffers as bindings 0.. of the kernel.
    pub fn bind(&self, ctx: &Context, bufs: &[&Buffer]) -> BindGroup {
        let entries: Vec<wgpu::BindGroupEntry> = bufs.iter().enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(self.label), layout: &self.bgl, entries: &entries })
    }
    /// Dispatch into the open [`crate::batch`], or as a submission of its own.
    pub fn go(&self, ctx: &Context, bg: &BindGroup, g: (usize, usize, usize)) {
        let g = (g.0 as u32, g.1 as u32, g.2 as u32);
        debug_assert!(g.0 <= 65535 && g.1 <= 65535 && g.2 <= 65535, "{}: {g:?} workgroups", self.label);
        crate::DISPATCHES.with(|c| c.set(c.get() + 1));
        let batched = crate::BATCH.with(|b| {
            let mut b = b.borrow_mut();
            let Some(segs) = b.as_mut() else { return false };
            if !matches!(segs.last_mut(), Some(crate::Seg::Wgsl(..))) {
                segs.push(crate::Seg::Wgsl(ctx.device.create_command_encoder(&Default::default()), Vec::new(), None));
            }
            #[allow(irrefutable_let_patterns)] // `Seg` has a second variant on macOS only
            let Some(crate::Seg::Wgsl(enc, keep, pass)) = segs.last_mut() else { unreachable!() };
            let pass = pass.get_or_insert_with(|| enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ink2"), timestamp_writes: None }).forget_lifetime());
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(g.0, g.1, g.2);
            keep.push(bg.clone());
            true
        });
        if batched { return; }
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(self.label), timestamp_writes: None });
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(g.0, g.1, g.2);
        }
        ctx.queue.submit([enc.finish()]);
        crate::SUBMITS.with(|c| c.set(c.get() + 1));
    }
}

// ---- buffers --------------------------------------------------------------------------------

/// An empty working buffer of `n` f32s. Zero until written.
pub fn work(ctx: &Context, n: usize) -> Buffer { crate::empty(ctx, n) }

/// Weights, or any constant f32s.
pub fn weights(ctx: &Context, data: &[f32]) -> Buffer {
    ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("ink2.w"), contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST })
}

/// A uniform block. [`set_uniform`] can rewrite it between submissions.
pub fn uniform(ctx: &Context, data: &[u32]) -> Buffer {
    ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("ink2.u"), contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST })
}
/// Takes effect before the next submission, so never between two dispatches of one batch.
pub fn set_uniform(ctx: &Context, b: &Buffer, data: &[u32]) { ctx.queue.write_buffer(b, 0, bytemuck::cast_slice(data)); }

/// Write f32s at element `at`, ordered like [`set_uniform`].
pub fn upload(ctx: &Context, b: &Buffer, at: usize, data: &[f32]) { ctx.queue.write_buffer(b, (at * 4) as u64, bytemuck::cast_slice(data)); }

/// Copy the first `n` f32s of `src` into `dst` (submits what was batched first).
pub fn copy(ctx: &Context, src: &Buffer, dst: &Buffer, n: usize) {
    submit(ctx);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(src, 0, dst, 0, (n * 4) as u64);
    ctx.queue.submit([enc.finish()]);
}

/// Hand the device what the open batch holds and keep the batch open: the device works while the host
/// encodes the rest.
pub fn submit(ctx: &Context) {
    let open = crate::BATCH.with(|b| b.borrow().is_some());
    if open {
        crate::flush_batch(ctx);
        crate::BATCH.with(|b| *b.borrow_mut() = Some(Vec::new()));
    }
}

/// The first `n` f32s of a buffer, after everything dispatched so far: one round trip.
pub fn read(ctx: &Context, b: &Buffer, n: usize) -> Vec<f32> {
    let open = crate::BATCH.with(|b| b.borrow().is_some());
    let v = pollster::block_on(crate::readback(ctx, b, n));
    if open { crate::BATCH.with(|b| *b.borrow_mut() = Some(Vec::new())); }
    v
}

/// The packed matrix as one Q8_0 pair of buffers, when that is what it is.
fn q8_of(m: &QMatrix) -> Option<&Q8_0Weights> {
    match m.shards.as_slice() { [QShard::Q8_0(w)] => Some(w), _ => None }
}
pub fn is_q8(m: &QMatrix) -> bool { q8_of(m).is_some() }

// ---- the kernels ----------------------------------------------------------------------------

/// Which layers a kernel variant serves: window layers (index 0) or full-attention layers (index 1).
pub const WINDOW: usize = 0;
pub const FULL: usize = 1;

pub struct Kernels {
    pub dims: Dims,
    /// Depth mixing (+ norm).
    pub mix: Kernel,
    /// Convolution, residual, depth mixing (+ norm).
    pub fin: Kernel,
    /// Convolution and residual.
    pub fout: Kernel,
    pub ctrl: Kernel,
    pub small: Kernel,
    pub kv: [Kernel; 2],
    pub att: [Kernel; 2],
    pub route: Kernel,
    pub situ_nvfp4: Kernel,
    pub situ_q5k: Kernel,
    pub down_nvfp4: Kernel,
    pub down_q8: Kernel,
    /// `x * W^T` for Q8_0 matrices, one pipeline per shape.
    q8: std::sync::Mutex<std::collections::HashMap<(usize, usize), std::sync::Arc<Kernel>>>,
    k_cap: Kernel,
}

fn f(v: f32) -> String {
    // Every f32 round-trips through its bits; WGSL decimal literals would need care with exponents.
    format!("bitcast<f32>({}u)", v.to_bits())
}

impl Kernels {
    /// The constants every kernel shares.
    fn header(c: &Dims) -> String {
        let o = c.offsets();
        let k = |full: bool| 1.0 / ((if full { 2 } else { 1 } * c.conv + 1) as f32).sqrt();
        format!("const D = {}u; const D4 = {}u; const HD = {}u; const HD4 = {}u; const NH = {}u; const NKV = {}u; const NR = {}u; const NR4 = {}u;\n\
                 const NC = {}u; const NC1 = {}u; const RANK = {}u; const RANK4 = {}u; const NE = {}u; const K = {}u; const FF = {}u; const NS = {}u;\n\
                 const NSWA = {}u; const KD4 = {}u; const W4 = {}u; const PR4 = {}u; const PG4 = {}u; const PK4 = {}u; const PV4 = {}u; const SM = {}u; const CH4 = {}u;\n\
                 const O_PC = {}u; const O_FC = {}u; const O_KC = {}u; const O_VC = {}u; const O_QC = {}u; const O_RC = {}u; const O_EB = {}u; const O_DS = {}u; const O_RB = {}u;\n\
                 const NONE = 0xffffffffu;\n\
                 fn c_eps() -> f32 {{ return {}; }} fn c_qk() -> f32 {{ return {}; }} fn c_rc() -> f32 {{ return {}; }}\n\
                 fn c_floor() -> f32 {{ return {}; }} fn c_alpha() -> f32 {{ return {}; }} fn c_qs() -> f32 {{ return {}; }} fn c_as() -> f32 {{ return {}; }}\n\
                 fn c_k1() -> f32 {{ return {}; }} fn c_k2() -> f32 {{ return {}; }}\n",
                c.d, c.d / 4, c.head_dim, c.head_dim / 4, c.n_head, c.n_head_kv, c.n_rel, c.n_rel / 4,
                c.conv, c.conv - 1, c.gate_rank, c.gate_rank / 4, c.n_expert, c.n_used, c.ff, c.n_state,
                c.n_swa, c.kd() / 4, c.proj_rows() / 4, c.n_head * c.head_dim / 4, (c.head_dim + c.n_rel) * c.n_head / 4,
                (2 * c.head_dim + c.n_rel) * c.n_head / 4, ((2 * c.head_dim + c.n_rel) * c.n_head + c.kd()) / 4, c.small_rows(), c.conv_channels() / 4,
                o.post_conv / 4, o.ffn_conv / 4, o.k_conv / 4, o.v_conv / 4, o.q_clip / 4, o.rel_clip / 4, o.sel_bias / 4, o.down_scale / 4, o.rel_bias / 4,
                f(c.eps), f(c.qk_clip), f(c.rel_clip), f(1.0 / c.log_scale_floor), f(c.log_scale_alpha), f(1.0 / (c.d as f32).sqrt()), f(1.0 / (c.head_dim as f32).sqrt()),
                f(k(false)), f(k(true)))
    }

    /// The WGSL of every fixed-shape kernel, by label.
    fn sources(c: &Dims) -> Vec<(&'static str, String)> {
        let h = Self::header(c);
        // Values one mixing workgroup reduces: the square sum, and a score per (query, state).
        let nv = 1 + 4 * (c.n_state + 1);
        let mix = MIX_WGSL.replace("__NV__", &nv.to_string());
        let conv = |src: &str| PAST_WGSL.replace("__SRC__", src);
        let mix_plain = format!("{h}{}", mix.replace("__CURBIND__", MIX_CUR_BIND).replace("__CONVFN__", "").replace("__CONV__", "")
            .replace("__ROW__", "wg.x"));
        let fin = format!("{h}{}", mix.replace("__CURBIND__", FIN_CUR_BIND).replace("__CONVFN__", &conv("src[row * D4 + i]"))
            .replace("__CONV__", FIN_CONV).replace("__ROW__", "step.r0 + wg.x"));
        let fout = format!("{h}{}", FOUT_WGSL.replace("__CONVFN__", &conv("src[row * D4 + i]")));
        let kv = |full: bool| format!("{h}{}", KV_WGSL.replace("__MASK__", if full { "step.mask_f" } else { "step.mask_w" })
            .replace("__KS__", if full { "c_k2()" } else { "c_k1()" }).replace("__TAPS__", if full { KV_TAPS } else { "" })
            .replace("__SMALLUSE__", if full { "" } else { "_ = small[0];" }));
        let att = |full: bool| format!("{h}{}", ATT_WGSL.replace("__MASK__", if full { "step.mask_f" } else { "step.mask_w" })
            .replace("__EXT__", &format!("{}u", c.extent[full as usize]))
            .replace("__FIRST__", if full { "step.base" } else { "max(step.base, max(pos + 1u, step.window) - step.window)" })
            .replace("__TAU__", if full { "max((f32(pos) + 1.0) * c_floor(), 1.0)" } else { "1.0" }));
        let ctrl = format!("{h}{}", CTRL_WGSL.replace("__RANKN__", &c.gate_rank.to_string()));
        let scale = c.expert_weights_scale;
        let route = format!("{h}{}", ROUTE_WGSL.replace("__NEN__", &c.n_expert.to_string()).replace("__KN__", &c.n_used.to_string())
            .replace("__SCALE__", &if scale != 0.0 && scale != 1.0 { format!(" * {}", f(scale)) } else { String::new() }));
        let situ = |x: &str, helpers: &str, rowdot: String| format!("{h}{}", SITU_WGSL.replace("__XTYPE__", x).replace("__HELPERS__", helpers)
            .replace("__ROWDOT__", &rowdot).replace("__BETA__", &f(c.situ_beta)).replace("__LB__", &f(c.situ_linear_beta)));
        let down = |x: &str, helpers: &str, rowdot: String| format!("{h}{}", DOWN_WGSL.replace("__XTYPE__", x).replace("__HELPERS__", helpers)
            .replace("__ROWDOT__", &rowdot));
        let plain = std::env::var("FERRIC_INK2_PLAIN").is_ok_and(|v| v == "1");
        let nv = |f: &dyn Fn(&str, &str, String) -> String| if plain { f("f32", NVFP4_HELPERS, SITU_ROWDOT_NVFP4.replace("__BODY__", NVFP4_BODY)) }
                                                            else { f("vec4<f32>", NVFP4_VEC, ROWDOT_NVFP4.to_string()) };
        vec![
            ("ink2.mix", mix_plain), ("ink2.fin", fin), ("ink2.fout", fout), ("ink2.ctrl", ctrl),
            ("ink2.small", format!("{h}{SMALL_WGSL}")),
            ("ink2.kv_w", kv(false)), ("ink2.kv_f", kv(true)), ("ink2.att_w", att(false)), ("ink2.att_f", att(true)),
            ("ink2.route", route),
            ("ink2.situ_nvfp4", nv(&situ)),
            ("ink2.situ_q5k", situ("vec4<f32>", Q4_K_HELPERS, SITU_ROWDOT_Q5_K.replace("__INNER__", Q5_K_INNER))),
            ("ink2.down_nvfp4", nv(&down)),
            ("ink2.down_q8", down("vec4<f32>", "", ROWDOT_Q8.to_string())),
            ("ink2.cap", CAP_WGSL.replace("__CAP__", &f(c.softcap)).replace("__INV__", &f(1.0 / c.softcap))),
        ]
    }

    pub fn new(ctx: &Context, dims: &Dims) -> Result<Kernels, String> {
        dims.check()?;
        let src = Self::sources(dims);
        let k = |label: &'static str| {
            let (l, s) = src.iter().find(|s| s.0 == label).expect("a kernel of this module");
            Kernel::new(ctx, l, s)
        };
        Ok(Kernels {
            dims: dims.clone(),
            mix: k("ink2.mix"), fin: k("ink2.fin"), fout: k("ink2.fout"), ctrl: k("ink2.ctrl"), small: k("ink2.small"),
            kv: [k("ink2.kv_w"), k("ink2.kv_f")], att: [k("ink2.att_w"), k("ink2.att_f")], route: k("ink2.route"),
            situ_nvfp4: k("ink2.situ_nvfp4"), situ_q5k: k("ink2.situ_q5k"),
            down_nvfp4: k("ink2.down_nvfp4"), down_q8: k("ink2.down_q8"),
            q8: Default::default(), k_cap: k("ink2.cap"),
        })
    }

    /// The pipeline multiplying by a Q8_0 matrix of `w`'s shape.
    fn q8_kernel(&self, ctx: &Context, w: &Q8_0Weights) -> std::sync::Arc<Kernel> {
        let mut m = self.q8.lock().expect("ink2 pipelines");
        m.entry((w.rows, w.cols)).or_insert_with(|| std::sync::Arc::new(Kernel::new(ctx, "ink2.q8", &q8_source(w.rows, w.cols)))).clone()
    }

    /// `out[t][o] = W[o] . x[t][src(o)]` for the rows `rows` (a uniform: `[row count, first row of x]`),
    /// `x` being `[T][stride][cols]`: outputs before `split[0]` read vector 0 of a row, before `split[1]`
    /// vector 1, the rest vector 2.
    #[allow(clippy::too_many_arguments)]
    pub fn q8(&self, ctx: &Context, w: &QMatrix, x: &Buffer, out: &Buffer, rows: &Buffer, stride: usize, split: [usize; 2]) -> Q8Mul {
        let w = q8_of(w).expect("a Q8_0 matrix");
        let k = self.q8_kernel(ctx, w);
        let par = uniform(ctx, &[stride as u32, split[0] as u32, split[1] as u32, 0]);
        let bg = k.bind(ctx, &[x, &w.codes, &w.scales, out, rows, &par]);
        Q8Mul { k, bg, groups: w.rows.div_ceil(Q8_OPW) }
    }

    /// Bind the logit cap over a buffer of values.
    pub fn cap(&self, ctx: &Context, v: &Buffer) -> BindGroup { self.k_cap.bind(ctx, &[v]) }
    /// Cap (at least) the first `n` values.
    pub fn cap_go(&self, ctx: &Context, bg: &BindGroup, n: usize) {
        let wg = n.div_ceil(64);
        self.k_cap.go(ctx, bg, (wg.min(CAP_ROW), wg.div_ceil(CAP_ROW), 1));
    }

    /// Bind the gate|up slab: activations of the picked experts, `[T][k][ff]`.
    pub fn situ(&self, ctx: &Context, w: SlabRef, x: &Buffer, selw: &Buffer, scale: &Buffer, out: &Buffer) -> Slab<'_> {
        let (k, a, b) = match w {
            SlabRef::Nvfp4(w) => (&self.situ_nvfp4, &w.codes, &w.aux),
            SlabRef::Q5K(w) => (&self.situ_q5k, &w.codes, &w.aux),
            SlabRef::Q8(_) => unreachable!("no gate|up kernel for Q8_0 slabs"),
        };
        Slab { k, bg: k.bind(ctx, &[x, a, b, out, selw, scale]) }
    }
    /// Bind the down slab: the weighted sum over the picked experts, `[T][d]`.
    pub fn down(&self, ctx: &Context, w: SlabRef, act: &Buffer, selw: &Buffer, out: &Buffer) -> Slab<'_> {
        let (k, a, b) = match w {
            SlabRef::Nvfp4(w) => (&self.down_nvfp4, &w.codes, &w.aux),
            SlabRef::Q8(w) => (&self.down_q8, &w.codes, &w.scales),
            SlabRef::Q5K(_) => unreachable!("no down kernel for Q5_K slabs"),
        };
        Slab { k, bg: k.bind(ctx, &[act, a, b, out, selw]) }
    }
}

/// An expert slab in one of the block formats the slab kernels read.
#[derive(Clone, Copy)]
pub enum SlabRef<'a> { Nvfp4(&'a Nvfp4Weights), Q5K(&'a Q5_KWeights), Q8(&'a Q8_0Weights) }

pub struct Slab<'a> { pub k: &'a Kernel, pub bg: BindGroup }

/// A bound Q8_0 multiply; see [`Kernels::q8`].
pub struct Q8Mul { k: std::sync::Arc<Kernel>, bg: BindGroup, groups: usize }
impl Q8Mul {
    pub fn go(&self, ctx: &Context, rows: usize) { self.k.go(ctx, &self.bg, (self.groups, rows.div_ceil(Q8_RB), 1)); }
}

/// The per-sequence uniform of a pass: see `struct Step` in the shaders.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    /// Position of the sequence's first row in this pass, its row count, and its first row in the
    /// working buffers.
    pub pos0: u32, pub n: u32, pub r0: u32,
    /// The first position the cache ever held. Row of position p in a K/V buffer: `(p - base) & mask`.
    pub base: u32,
    /// Capacity - 1 of the window layers' and the full layers' K/V buffers (powers of two).
    pub mask_w: u32, pub mask_f: u32,
    /// The window length (`u32::MAX / 2` = never drop a key: the control for the window).
    pub window: u32,
}
impl Step {
    pub fn words(&self) -> [u32; 8] { [self.pos0, self.n, self.r0, self.base, self.mask_w, self.mask_f, self.window, 0] }
}

/// The uniform of a mixing dispatch.
#[derive(Clone, Debug)]
pub struct Mix {
    /// Block slots mixed, oldest first; the running stream always comes last.
    pub blocks: Vec<u32>,
    pub n_query: usize,
    /// Offsets of the queries and of the norm weights in the static buffer, in f32s.
    pub query: usize,
    pub weight: Option<usize>,
    /// Keep the normalized stream as this block slot.
    pub store: Option<u32>,
    /// No mixing: every output is the stream itself.
    pub raw: bool,
    /// Vectors per row of the output buffer.
    pub stride: usize,
    /// (`fin` only) Add the residual stream to the convolution's output.
    pub residual: bool,
}
impl Mix {
    pub fn words(&self) -> [u32; 16] {
        let mut w = [0u32; 16];
        w[..8].copy_from_slice(&[self.blocks.len() as u32, self.n_query as u32, (self.query / 4) as u32,
            self.weight.map_or(NONE, |o| (o / 4) as u32), self.store.unwrap_or(NONE), self.raw as u32, self.stride as u32, self.residual as u32]);
        assert!(self.blocks.len() <= 8 && self.n_query <= 4, "{self:?}");
        for (i, b) in self.blocks.iter().enumerate() { w[8 + i] = *b; }
        w
    }
}

// `past(k, row, i, ofs)`: input `k - (NC - 1)` rows before this sequence's row `row` (k = NC - 1 is the row
// itself), channel vector `i`; `ofs` is the convolution's place in the history buffer `[NC - 1][CH4]`.
// `keep` writes the history the next pass starts from.
const PAST_WGSL: &str = r#"
fn source(row: u32, i: u32) -> vec4<f32> { return __SRC__; }
fn past(k: u32, row: u32, i: u32, ofs: u32) -> vec4<f32> {
    let j = row + k;
    if (j < NC1) { return old[j * CH4 + ofs + i]; }
    return source(step.r0 + j - NC1, i);
}
fn keep(i: u32, ofs: u32) {
    for (var s = 0u; s < NC1; s = s + 1u) { fresh[s * CH4 + ofs + i] = past(s, step.n, i, ofs); }
}
"#;

const MIX_CUR_BIND: &str = r#"
@group(0) @binding(4) var<storage,read> stream: array<vec4<f32>>;   // [T][D4]
fn cur(row: u32, i: u32) -> vec4<f32> { return stream[row * D4 + i]; }
"#;
const FIN_CUR_BIND: &str = r#"
struct Step { pos0: u32, n: u32, r0: u32, base: u32, mask_w: u32, mask_f: u32, window: u32, pad: u32 }
@group(0) @binding(4) var<storage,read_write> stream: array<vec4<f32>>;   // [T][D4], the new stream
@group(0) @binding(5) var<storage,read>       src: array<vec4<f32>>;      // [T][D4], the attention output
@group(0) @binding(6) var<storage,read>       resid: array<vec4<f32>>;    // [T][D4], the stream before
@group(0) @binding(7) var<storage,read>       old: array<vec4<f32>>;      // [NC1][CH4]
@group(0) @binding(8) var<storage,read_write> fresh: array<vec4<f32>>;
@group(0) @binding(9) var<uniform>            step: Step;
fn cur(row: u32, i: u32) -> vec4<f32> { return stream[row * D4 + i]; }
"#;
const FIN_CONV: &str = r#"
    for (var i = t; i < D4; i = i + 64u) {
        var s = vec4<f32>(0.0);
        for (var k = 0u; k < NC; k = k + 1u) { s = s + S[O_PC + k * D4 + i] * past(k, wg.x, i, 2u * KD4); }
        var a = (src[row * D4 + i] + s) * c_k1();
        if (P.residual != 0u) { a = resid[row * D4 + i] + a; }
        stream[row * D4 + i] = a;
        if (wg.x == 0u) { keep(i, 2u * KD4); }
    }
"#;

// Attention over the depth: scores of the normalized states against learned queries, softmax, sum. One
// workgroup per row. The stream's own normalization is folded into its score and its term, so nothing
// is written that is not needed later; `store` keeps the normalized stream as a block of its own.
const MIX_WGSL: &str = r#"
struct Par { nb: u32, nq: u32, query: u32, weight: u32, store: u32, raw: u32, stride: u32, residual: u32, sl: vec4<u32>, sl2: vec4<u32> }
@group(0) @binding(0) var<storage,read_write> states: array<vec4<f32>>; // [T][NS][D4], normalized block inputs
@group(0) @binding(1) var<storage,read>       S: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> out: array<vec4<f32>>;    // [T][stride][D4]
@group(0) @binding(3) var<uniform>            P: Par;
__CURBIND__
__CONVFN__
const NV = __NV__u;
var<workgroup> red: array<array<f32, __NV__>, 64>;
var<workgroup> tot: array<f32, __NV__>;
fn slot(s: u32) -> u32 { if (s < 4u) { return P.sl[s]; } return P.sl2[s - 4u]; }
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let row = __ROW__;
    let nb = P.nb; let nq = P.nq; let ns = nb + 1u;
__CONV__
    var part: array<f32, __NV__>;
    for (var v = 0u; v < NV; v = v + 1u) { part[v] = 0.0; }
    for (var i = t; i < D4; i = i + 64u) {
        let c = cur(row, i);
        part[0] = part[0] + dot(c, c);
        if (P.raw == 0u) {
            for (var q = 0u; q < nq; q = q + 1u) {
                let qv = S[P.query + q * D4 + i];
                for (var s = 0u; s < nb; s = s + 1u) {
                    part[1u + q * ns + s] = part[1u + q * ns + s] + dot(states[(row * NS + slot(s)) * D4 + i], qv);
                }
                part[1u + q * ns + nb] = part[1u + q * ns + nb] + dot(c, qv);
            }
        }
    }
    for (var v = 0u; v < NV; v = v + 1u) { red[t][v] = part[v]; }
    workgroupBarrier();
    if (t < 1u + nq * ns) {
        var a = 0.0;
        for (var j = 0u; j < 64u; j = j + 1u) { a = a + red[j][t]; }
        tot[t] = a;
    }
    workgroupBarrier();
    let inv = 1.0 / sqrt(tot[0] / f32(D) + 1e-6);
    var p: array<f32, __NV__>;
    if (P.raw == 0u) {
        for (var q = 0u; q < nq; q = q + 1u) {
            var m = -3.4e38;
            for (var s = 0u; s < ns; s = s + 1u) {
                var v = tot[1u + q * ns + s];
                if (s == nb) { v = v * inv; }
                v = v * c_qs();
                p[q * ns + s] = v; m = max(m, v);
            }
            var sum = 0.0;
            for (var s = 0u; s < ns; s = s + 1u) { let e = exp(p[q * ns + s] - m); p[q * ns + s] = e; sum = sum + e; }
            let k = 1.0 / sum;
            for (var s = 0u; s < ns; s = s + 1u) { p[q * ns + s] = p[q * ns + s] * k; }
        }
    }
    var ms = vec4<f32>(0.0);
    for (var i = t; i < D4; i = i + 64u) {
        let c = cur(row, i);
        let cn = c * inv;
        if (P.store != NONE) { states[(row * NS + P.store) * D4 + i] = cn; }
        for (var q = 0u; q < nq; q = q + 1u) {
            var o = c;
            if (P.raw == 0u) {
                o = vec4<f32>(0.0);
                for (var s = 0u; s < nb; s = s + 1u) { o = o + p[q * ns + s] * states[(row * NS + slot(s)) * D4 + i]; }
                o = o + p[q * ns + nb] * cn;
            }
            out[(row * P.stride + q) * D4 + i] = o;
            ms[q] = ms[q] + dot(o, o);
        }
    }
    if (P.weight != NONE) {
        for (var q = 0u; q < nq; q = q + 1u) { red[t][q] = ms[q]; }
        workgroupBarrier();
        if (t < nq) {
            var a = 0.0;
            for (var j = 0u; j < 64u; j = j + 1u) { a = a + red[j][t]; }
            tot[t] = a;
        }
        workgroupBarrier();
        for (var q = 0u; q < nq; q = q + 1u) {
            let k = 1.0 / sqrt(tot[q] / f32(D) + c_eps());
            for (var i = t; i < D4; i = i + 64u) {
                let at = (row * P.stride + q) * D4 + i;
                out[at] = out[at] * k * S[P.weight + q * D4 + i];
            }
        }
    }
}
"#;

// The expert output's convolution and the residual: the visit's output stream.
const FOUT_WGSL: &str = r#"
struct Step { pos0: u32, n: u32, r0: u32, base: u32, mask_w: u32, mask_f: u32, window: u32, pad: u32 }
@group(0) @binding(0) var<storage,read>       S: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read>       src: array<vec4<f32>>;      // [T][D4], the expert output
@group(0) @binding(2) var<storage,read>       resid: array<vec4<f32>>;    // [T][D4]
@group(0) @binding(3) var<storage,read>       old: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> fresh: array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> out: array<vec4<f32>>;      // [T][D4]
@group(0) @binding(6) var<uniform>            step: Step;
__CONVFN__
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = wg.x * 64u + lid.x;
    if (i >= D4) { return; }
    let row = step.r0 + wg.y; let ofs = 2u * KD4 + D4;
    var s = vec4<f32>(0.0);
    for (var k = 0u; k < NC; k = k + 1u) { s = s + S[O_FC + k * D4 + i] * past(k, wg.y, i, ofs); }
    out[row * D4 + i] = resid[row * D4 + i] + (src[row * D4 + i] + s) * c_k1();
    if (wg.y == 0u) { keep(i, ofs); }
}
"#;

// A loop controller, whole: down-projection of [norm(cur); norm(message)], both gates, the mix of cur
// and message, and the norm that follows. One workgroup per (row, controller).
const CTRL_WGSL: &str = r#"
struct Par { first: u32, n_in: u32, stride_in: u32, stride_out: u32, weight: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<storage,read>       x: array<vec4<f32>>;    // [T][stride_in][D4]
@group(0) @binding(1) var<storage,read>       msg: array<vec4<f32>>;  // [T][4][D4]
@group(0) @binding(2) var<storage,read>       W: array<vec4<f32>>;    // [4]{ down [RANK][2 D4], gain [D][RANK4], forget [D][RANK4] }
@group(0) @binding(3) var<storage,read>       S: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> out: array<vec4<f32>>;  // [T][stride_out][D4]
@group(0) @binding(5) var<uniform>            P: Par;
const L = 256u;
var<workgroup> red: array<vec4<f32>, 256>;
var<workgroup> r16: array<vec2<f32>, 16>;
var<workgroup> lo: array<vec2<f32>, __RANKN__>;
var<workgroup> low: array<f32, __RANKN__>;
fn sq(v: vec4<f32>) -> vec4<f32> { return clamp(v, vec4<f32>(-15.0), vec4<f32>(15.0)); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let row = wg.y; let c = P.first + wg.x;
    let xb = (row * P.stride_in + min(wg.x, P.n_in - 1u)) * D4;
    let mb = (row * 4u + c) * D4;
    let wb = c * RANK * D;                 // 4 d rank values = rank d vec4s per controller
    let gb = wb + RANK * 2u * D4; let fb = gb + D * RANK4;
    var a = vec4<f32>(0.0);
    for (var i = t; i < D4; i = i + L) { let u = x[xb + i]; let v = msg[mb + i]; a.x = a.x + dot(u, u); a.y = a.y + dot(v, v); }
    let parts = L / RANK; let dr = wb + (t % RANK) * 2u * D4;
    for (var i = t / RANK; i < D4; i = i + parts) {
        a.z = a.z + dot(W[dr + i], x[xb + i]);
        a.w = a.w + dot(W[dr + D4 + i], msg[mb + i]);
    }
    red[t] = a;
    workgroupBarrier();
    if (t < RANK) {
        var s = vec2<f32>(0.0);
        for (var j = 0u; j < parts; j = j + 1u) { s = s + red[t + j * RANK].zw; }
        lo[t] = s;
    }
    if (t < 16u) {
        var s = vec2<f32>(0.0);
        for (var j = t; j < L; j = j + 16u) { s = s + red[j].xy; }
        r16[t] = s;
    }
    workgroupBarrier();
    var ms = vec2<f32>(0.0);
    for (var j = 0u; j < 16u; j = j + 1u) { ms = ms + r16[j]; }
    let inv = 1.0 / sqrt(ms / f32(D) + vec2<f32>(1e-6));
    if (t < RANK) { low[t] = dot(lo[t], inv); }
    workgroupBarrier();
    var lv: array<vec4<f32>, RANK4>;
    for (var k = 0u; k < RANK4; k = k + 1u) { lv[k] = vec4<f32>(low[4u * k], low[4u * k + 1u], low[4u * k + 2u], low[4u * k + 3u]); }
    let ob = (row * P.stride_out + wg.x) * D4;
    var so = 0.0;
    for (var i = t; i < D4; i = i + L) {
        var g = vec4<f32>(0.0); var f = vec4<f32>(0.0);
        for (var h = 0u; h < 4u; h = h + 1u) {
            let rw = (i * 4u + h) * RANK4;
            var gs = 0.0; var fs = 0.0;
            for (var k = 0u; k < RANK4; k = k + 1u) { gs = gs + dot(W[gb + rw + k], lv[k]); fs = fs + dot(W[fb + rw + k], lv[k]); }
            g[h] = gs; f[h] = fs;
        }
        let u = x[xb + i];
        let o = (u - tanh(sq(f)) * u) + tanh(sq(g)) * msg[mb + i];
        out[ob + i] = o;
        so = so + dot(o, o);
    }
    red[t].x = so;
    workgroupBarrier();
    if (t < 16u) {
        var s = 0.0;
        for (var j = t; j < L; j = j + 16u) { s = s + red[j].x; }
        r16[t].x = s;
    }
    workgroupBarrier();
    var tot = 0.0;
    for (var j = 0u; j < 16u; j = j + 1u) { tot = tot + r16[j].x; }
    let k = 1.0 / sqrt(tot / f32(D) + c_eps());
    for (var i = t; i < D4; i = i + L) { out[ob + i] = out[ob + i] * k * S[P.weight + wg.x * D4 + i]; }
}
"#;

// The sinks (from the Q input) and, on a full-attention layer, the K and V tap logits (from the K and V
// inputs): a dense f32 matrix of a few dozen rows.
const SMALL_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>       x: array<vec4<f32>>;   // [T][stride][D4]
@group(0) @binding(1) var<storage,read>       W: array<vec4<f32>>;   // [rows][D4]
@group(0) @binding(2) var<storage,read_write> out: array<f32>;       // [T][SM]
@group(0) @binding(3) var<uniform>            P: vec4<u32>;          // rows, stride, inputs (1: every output reads input 0)
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let o = wg.x * 32u + lid.x;
    if (o >= P.x) { return; }
    var j = 0u;
    if (P.z > 1u && o >= NH) { j = select(2u, 1u, o < NH + NC * NKV); }
    let xb = (wg.y * P.y + j) * D4;
    var a = 0.0;
    for (var i = 0u; i < D4; i = i + 1u) { a = a + dot(W[o * D4 + i], x[xb + i]); }
    out[wg.y * SM + o] = a;
}
"#;

const KV_TAPS: &str = r#"
    for (var lag = 0u; lag < NC; lag = lag + 1u) {
        ks = ks + past(NC1 - lag, wg.y, PK4 + c, 0u) * small[row * SM + NH + wg.x * NC + lag];
        vs = vs + past(NC1 - lag, wg.y, PK4 + c + KD4, 0u) * small[row * SM + NH + NC * NKV + wg.x * NC + lag];
    }
"#;

// K and V of the new rows: convolution over the visit's history, then K clipped to a length and V
// normalized, per head, straight into the cache. One workgroup per (row, K/V head).
const KV_WGSL: &str = r#"
struct Step { pos0: u32, n: u32, r0: u32, base: u32, mask_w: u32, mask_f: u32, window: u32, pad: u32 }
@group(0) @binding(0) var<storage,read>       pj: array<vec4<f32>>;     // [T][W4]
@group(0) @binding(1) var<storage,read>       small: array<f32>;        // [T][SM]
@group(0) @binding(2) var<storage,read>       S: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read>       old: array<vec4<f32>>;    // [NC1][CH4]
@group(0) @binding(4) var<storage,read_write> fresh: array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> kc: array<vec4<f32>>;     // [capacity][KD4]
@group(0) @binding(6) var<storage,read_write> vc: array<vec4<f32>>;
@group(0) @binding(7) var<uniform>            step: Step;
var<workgroup> red: array<vec2<f32>, HD4>;
// `i` counts from PK4: the K channels, then the V channels, which is also their order in the history.
fn past(k: u32, row: u32, i: u32, ofs: u32) -> vec4<f32> {
    let j = row + k;
    if (j < NC1) { return old[j * CH4 + i - PK4]; }
    return pj[(step.r0 + j - NC1) * W4 + i];
}
@compute @workgroup_size(HD4)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let row = step.r0 + wg.y; let c = wg.x * HD4 + t;
    __SMALLUSE__
    var ks = vec4<f32>(0.0); var vs = vec4<f32>(0.0);
    for (var k = 0u; k < NC; k = k + 1u) {
        ks = ks + past(k, wg.y, PK4 + c, 0u) * S[O_KC + k * KD4 + c];
        vs = vs + past(k, wg.y, PK4 + c + KD4, 0u) * S[O_VC + k * KD4 + c];
    }
__TAPS__
    let kv = (pj[row * W4 + PK4 + c] + ks) * __KS__;
    let vv = (pj[row * W4 + PV4 + c] + vs) * __KS__;
    red[t] = vec2<f32>(dot(kv, kv), dot(vv, vv));
    workgroupBarrier();
    var s = vec2<f32>(0.0);
    for (var j = 0u; j < HD4; j = j + 1u) { s = s + red[j]; }
    let at = ((step.pos0 + wg.y - step.base) & __MASK__) * KD4 + c;
    kc[at] = kv * (1.0 / max(sqrt(s.x), c_qk())) * c_qk();
    vc[at] = vv * (1.0 / sqrt(s.y / f32(HD) + c_eps()));
    if (wg.y == 0u) {
        for (var h = 0u; h < NC1; h = h + 1u) {
            fresh[h * CH4 + c] = past(h, step.n, PK4 + c, 0u);
            fresh[h * CH4 + KD4 + c] = past(h, step.n, PK4 + KD4 + c, 0u);
        }
    }
}
"#;

// score(i, j) = Q_i.K_j / sqrt(head width) + R_i.bias[i - j] - sink_i, softmax over the keys AND one extra
// zero logit, V summed with the weights, times the sigmoid gate. Q and R are clipped here. One workgroup
// per (head, row): keys in chunks of 2048 through a running maximum, which starts at the zero logit (so
// its share is in the denominator and nowhere else). Key order is by position from the first key in
// reach, whatever the cache's wrap.
const ATT_WGSL: &str = r#"
struct Step { pos0: u32, n: u32, r0: u32, base: u32, mask_w: u32, mask_f: u32, window: u32, pad: u32 }
@group(0) @binding(0) var<storage,read>       pj: array<vec4<f32>>;     // [T][W4]: q | rel | gate | ..
@group(0) @binding(1) var<storage,read>       small: array<f32>;        // [T][SM]: sinks | ..
@group(0) @binding(2) var<storage,read>       S: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read>       kc: array<vec4<f32>>;     // [capacity][KD4]
@group(0) @binding(4) var<storage,read>       vc: array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> out: array<vec4<f32>>;    // [T][NH HD4]
@group(0) @binding(6) var<uniform>            step: Step;
const L = 128u; const PART = L / HD4; const EXT = __EXT__;
var<workgroup> qs: array<vec4<f32>, HD4>;
var<workgroup> rs: array<vec4<f32>, NR4>;
var<workgroup> sc: array<f32, 2048>;
var<workgroup> red: array<f32, 128>;
var<workgroup> r16: array<f32, 16>;
var<workgroup> av: array<vec4<f32>, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let h = wg.x; let row = step.r0 + wg.y; let pos = step.pos0 + wg.y;
    let kvh = h / (NH / NKV);
    if (t < HD4) { qs[t] = pj[row * W4 + h * HD4 + t] * S[O_QC + h * HD4 + t]; }
    if (t < NR4) { rs[t] = pj[row * W4 + PR4 + h * NR4 + t] * S[O_RC + h * NR4 + t]; }
    workgroupBarrier();
    var nq = 0.0; for (var i = 0u; i < HD4; i = i + 1u) { nq = nq + dot(qs[i], qs[i]); }
    var nr = 0.0; for (var i = 0u; i < NR4; i = i + 1u) { nr = nr + dot(rs[i], rs[i]); }
    let tau = log(__TAU__) * c_alpha() + 1.0;
    let kq = (1.0 / max(sqrt(nq), c_qk())) * c_qk() * tau * c_as();
    let kr = (1.0 / max(sqrt(nr), c_rc())) * c_rc() * tau;
    let sink = small[row * SM + h];
    let first = __FIRST__; let cnt = pos + 1u - first;
    let ko = kvh * HD4; let c = t % HD4; let part = t / HD4;
    var m_run = 0.0; var l_run = 1.0; var acc = vec4<f32>(0.0);
    for (var c0 = 0u; c0 < cnt; c0 = c0 + 2048u) {
        let clen = min(2048u, cnt - c0);
        let p0 = first + c0;
        var cm = -3.4e38;
        for (var i = t; i < clen; i = i + L) {
            let p = p0 + i;
            let kb = ((p - step.base) & __MASK__) * KD4 + ko;
            var s = 0.0;
            for (var e = 0u; e < HD4; e = e + 1u) { s = s + dot(kc[kb + e], qs[e]); }
            // Distances past the extent share one zero bias.
            let dist = pos - p;
            var b = 0.0;
            if (dist < EXT) { for (var e = 0u; e < NR4; e = e + 1u) { b = b + dot(S[O_RB + dist * NR4 + e], rs[e]); } }
            let v = s * kq + (b * kr - sink);
            sc[i] = v; cm = max(cm, v);
        }
        red[t] = cm;
        workgroupBarrier();
        if (t < 16u) { var m = red[t]; for (var j = t + 16u; j < L; j = j + 16u) { m = max(m, red[j]); } r16[t] = m; }
        workgroupBarrier();
        var m_new = m_run;
        for (var j = 0u; j < 16u; j = j + 1u) { m_new = max(m_new, r16[j]); }
        let corr = exp(m_run - m_new);
        var cs = 0.0;
        for (var i = t; i < clen; i = i + L) { let e = exp(sc[i] - m_new); sc[i] = e; cs = cs + e; }
        workgroupBarrier();
        red[t] = cs;
        workgroupBarrier();
        if (t < 16u) { var m = red[t]; for (var j = t + 16u; j < L; j = j + 16u) { m = m + red[j]; } r16[t] = m; }
        workgroupBarrier();
        cs = 0.0;
        for (var j = 0u; j < 16u; j = j + 1u) { cs = cs + r16[j]; }
        l_run = l_run * corr + cs;
        var a = vec4<f32>(0.0);
        for (var i = part; i < clen; i = i + PART) { a = a + sc[i] * vc[((p0 + i - step.base) & __MASK__) * KD4 + ko + c]; }
        acc = acc * corr + a;
        m_run = m_new;
        workgroupBarrier();
    }
    av[t] = acc;
    workgroupBarrier();
    if (t < HD4) {
        var o = vec4<f32>(0.0);
        for (var j = t; j < L; j = j + HD4) { o = o + av[j]; }
        let g = pj[row * W4 + PG4 + h * HD4 + t];
        out[row * NH * HD4 + h * HD4 + t] = o * (1.0 / l_run) * (1.0 / (1.0 + exp(-g)));
    }
}
"#;

// The router: sigmoid scores, the k best by biased score (ties to the lower id), weights renormalized
// from the UNBIASED scores. `selw` is `[T][w_0.. | id_0..]`; the per-expert down scale rides on the
// weight. ggml's top-k hands back its first two results swapped; the order only decides the order the
// expert outputs are summed in, and it is kept. `scores` holds the biased scores of every expert, for
// the routing record. `P.x = 1` takes the experts from `forced` instead (the weights stay ours),
// except for a row whose first entry there is negative.
const ROUTE_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>       x: array<vec4<f32>>;     // [T][D4]
@group(0) @binding(1) var<storage,read>       W: array<vec4<f32>>;     // [NE][D4]
@group(0) @binding(2) var<storage,read>       S: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> selw: array<f32>;        // [T][2 K]
@group(0) @binding(4) var<storage,read_write> scores: array<f32>;      // [T][NE]
@group(0) @binding(5) var<storage,read>       forced: array<f32>;      // [T][K]
@group(0) @binding(6) var<uniform>            P: vec4<u32>;
var<workgroup> red: array<f32, 256>;
var<workgroup> pr: array<f32, __NEN__>;
var<workgroup> sel: array<f32, __NEN__>;
var<workgroup> pick: array<u32, __KN__>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let row = wg.x; let parts = 256u / NE; let e = t % NE;
    var a = 0.0;
    for (var i = t / NE; i < D4; i = i + parts) { a = a + dot(W[e * D4 + i], x[row * D4 + i]); }
    red[t] = a;
    workgroupBarrier();
    if (t < NE) {
        var l = 0.0;
        for (var j = t; j < 256u; j = j + NE) { l = l + red[j]; }
        let p = 1.0 / (1.0 + exp(-l));
        pr[t] = p; sel[t] = p + S[O_EB + (t >> 2u)][t & 3u];
    }
    workgroupBarrier();
    if (t < NE) {
        let s = sel[t]; var rank = 0u;
        for (var o = 0u; o < NE; o = o + 1u) { if (sel[o] > s || (sel[o] == s && o < t)) { rank = rank + 1u; } }
        scores[row * NE + t] = s;
        if (rank < K) { pick[rank] = t; }
    }
    workgroupBarrier();
    if (t == 0u) {
        var ids: array<u32, K>;
        let force = P.x == 1u && forced[row * K] >= 0.0;
        var sum = 0.0;
        for (var s = 0u; s < K; s = s + 1u) {
            ids[s] = pick[s];
            if (force) { ids[s] = u32(forced[row * K + s]); }
            sum = sum + pr[ids[s]];
        }
        sum = sum + 1e-20;
        if (!force && K > 1u) { let z = ids[0]; ids[0] = ids[1]; ids[1] = z; }
        for (var s = 0u; s < K; s = s + 1u) {
            let id = ids[s];
            selw[row * 2u * K + s] = pr[id] / sum__SCALE__ * S[O_DS + (id >> 2u)][id & 3u];
            selw[row * 2u * K + K + s] = f32(id);
        }
    }
}
"#;

// gate|up of the picked experts with SiTU, `[T][K][FF]`: workgroups (ff / 64, slot, row).
const SITU_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x:      array<__XTYPE__>;
@group(0) @binding(1) var<storage,read>        codes:  array<u32>;
@group(0) @binding(2) var<storage,read>        aux:    array<u32>;
@group(0) @binding(3) var<storage,read_write>  out:    array<f32>;
@group(0) @binding(4) var<storage,read>        selw:   array<f32>; // [T][w | id]
@group(0) @binding(5) var<storage,read>        escale: array<f32>; // [NE]
__HELPERS__
__ROWDOT__
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let o = wg.x * 64u + lid.x;
    if (o >= FF) { return; }
    let e = u32(selw[wg.z * 2u * K + K + wg.y]);
    let base = e * (2u * FF); let esc = escale[e];
    let g = row_dot(base + o, wg.z, D) * esc;
    var u = row_dot(base + FF + o, wg.z, D) * esc;
    let beta = __BETA__; let lb = __LB__;
    let a = tanh(clamp(g * (1.0 / beta), -15.0, 15.0)) * beta * (1.0 / (1.0 + exp(-g)));
    if (lb > 0.0) { u = tanh(clamp(u * (1.0 / lb), -15.0, 15.0)) * lb; }
    out[(wg.z * K + wg.y) * FF + o] = a * u;
}
"#;

// down of the picked experts and their weighted sum, `[T][D]`: workgroups (d / 64, row).
const DOWN_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x:      array<__XTYPE__>;   // [T][K][FF]
@group(0) @binding(1) var<storage,read>        codes:  array<u32>;
@group(0) @binding(2) var<storage,read>        aux:    array<u32>;
@group(0) @binding(3) var<storage,read_write>  out:    array<f32>;
@group(0) @binding(4) var<storage,read>        selw:   array<f32>;
__HELPERS__
__ROWDOT__
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let o = wg.x * 64u + lid.x;
    if (o >= D) { return; }
    var total = 0.0;
    for (var s = 0u; s < K; s = s + 1u) {
        let e = u32(selw[wg.y * 2u * K + K + s]);
        total = total + selw[wg.y * 2u * K + s] * row_dot(e * D + o, wg.y * K + s, FF);
    }
    out[wg.y * D + o] = total;
}
"#;

// NVFP4, four values at a time and without a table: the eight magnitudes 0 1 2 3 4 6 8 12 are the nibbles
// of one constant, bit 3 is the sign, and the UE4M3 scale is assembled from its bits (halved, as ggml does;
// 0x7F is its NaN and reads as 0). A sub-block's 16 products are small integers times the activations,
// summed before the scale. Same weights, bit for bit, as `NVFP4_BODY`; the sum runs in another order.
const NVFP4_VEC: &str = r#"
fn ue4m3(b: u32) -> f32 {
    let e = (b >> 3u) & 15u; let m = b & 7u;
    if (b == 0x7fu) { return 0.0; }
    if (e == 0u) { return f32(m) * 0.0009765625; }
    return bitcast<f32>(((e + 119u) << 23u) | (m << 20u));
}
fn km(n: vec4<u32>) -> vec4<f32> {
    let v = (vec4<u32>(0xC8643210u) >> ((n & vec4<u32>(7u)) << vec4<u32>(2u))) & vec4<u32>(15u);
    return vec4<f32>(v) * (vec4<f32>(1.0) - 2.0 * vec4<f32>((n >> vec4<u32>(3u)) & vec4<u32>(1u)));
}
fn low4(w: u32) -> vec4<u32> { return (vec4<u32>(w) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(15u); }
fn high4(w: u32) -> vec4<u32> { return (vec4<u32>(w) >> vec4<u32>(4u, 12u, 20u, 28u)) & vec4<u32>(15u); }
"#;
const ROWDOT_NVFP4: &str = r#"
fn row_dot(row: u32, r: u32, in_dim: u32) -> f32 {
    let nblk = in_dim / 64u; let x0 = (r * in_dim) >> 2u;
    var acc = 0.0;
    for (var blk = 0u; blk < nblk; blk = blk + 1u) {
        let bi = row * nblk + blk; let sc = aux[bi];
        for (var sb = 0u; sb < 4u; sb = sb + 1u) {
            let a = codes[bi * 8u + 2u * sb]; let b = codes[bi * 8u + 2u * sb + 1u];
            let xb = x0 + blk * 16u + sb * 4u;
            let s = dot(x[xb], km(low4(a))) + dot(x[xb + 1u], km(low4(b))) + dot(x[xb + 2u], km(high4(a))) + dot(x[xb + 3u], km(high4(b)));
            acc = acc + ue4m3((sc >> (8u * sb)) & 0xffu) * s;
        }
    }
    return acc;
}
"#;

const ROWDOT_Q8: &str = r#"
fn row_dot(row: u32, r: u32, in_dim: u32) -> f32 {
    let nblk = in_dim / 32u;
    var acc = 0.0;
    for (var blk = 0u; blk < nblk; blk = blk + 1u) {
        let bi = row * nblk + blk;
        let sw = unpack2x16float(aux[bi >> 1u]);
        let d = select(sw.y, sw.x, (bi & 1u) == 0u);
        let xb = (r * in_dim + blk * 32u) >> 2u;
        var s = 0.0;
        for (var w = 0u; w < 8u; w = w + 1u) { s = s + dot(x[xb + w], vec4<f32>(unpack4xI8(codes[bi * 8u + w]))); }
        acc = acc + d * s;
    }
    return acc;
}
"#;

/// Outputs one workgroup of the Q8_0 multiply serves, and rows one thread serves: a weight is read once
/// for that many rows.
const Q8_OPW: usize = 64;
const Q8_RB: usize = 8;

fn q8_source(rows: usize, cols: usize) -> String {
    Q8_WGSL.replace("__NOUT__", &format!("{rows}u")).replace("__NBLK__", &format!("{}u", cols / 32))
}

// Q8_0 multiply: one thread per (output, 8 rows), a block at a time.
const Q8_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>       x: array<vec4<f32>>;      // [T][stride][cols / 4]
@group(0) @binding(1) var<storage,read>       codes: array<vec4<u32>>;  // 2 per block
@group(0) @binding(2) var<storage,read>       scales: array<u32>;
@group(0) @binding(3) var<storage,read_write> out: array<f32>;          // [T][NOUT]
@group(0) @binding(4) var<uniform>            G: vec4<u32>;             // rows, first row of x
@group(0) @binding(5) var<uniform>            P: vec4<u32>;             // stride, first output of vector 1, of vector 2
const NOUT = __NOUT__; const NBLK = __NBLK__; const IN4 = NBLK * 8u; const RB = 8u;
fn b4(w: u32) -> vec4<f32> { return vec4<f32>(unpack4xI8(w)); }
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let o = wg.x * 64u + lid.x;
    if (o >= NOUT) { return; }
    let r0 = wg.y * RB; let nr = min(RB, G.x - r0);
    var j = 0u;
    if (P.x > 1u) { j = select(select(2u, 1u, o < P.z), 0u, o < P.y); }
    var acc: array<f32, 8>;
    for (var i = 0u; i < RB; i = i + 1u) { acc[i] = 0.0; }
    let x0 = ((G.y + r0) * P.x + j) * IN4; let xs = P.x * IN4;
    for (var b = 0u; b < NBLK; b = b + 1u) {
        let bi = o * NBLK + b;
        let sw = unpack2x16float(scales[bi >> 1u]);
        let d = select(sw.y, sw.x, (bi & 1u) == 0u);
        let ca = codes[2u * bi]; let cb = codes[2u * bi + 1u];
        let v0 = b4(ca.x); let v1 = b4(ca.y); let v2 = b4(ca.z); let v3 = b4(ca.w);
        let v4 = b4(cb.x); let v5 = b4(cb.y); let v6 = b4(cb.z); let v7 = b4(cb.w);
        for (var i = 0u; i < nr; i = i + 1u) {
            let xb = x0 + i * xs + b * 8u;
            var s = dot(x[xb], v0); s = s + dot(x[xb + 1u], v1); s = s + dot(x[xb + 2u], v2); s = s + dot(x[xb + 3u], v3);
            s = s + dot(x[xb + 4u], v4); s = s + dot(x[xb + 5u], v5); s = s + dot(x[xb + 6u], v6); s = s + dot(x[xb + 7u], v7);
            acc[i] = acc[i] + d * s;
        }
    }
    for (var i = 0u; i < nr; i = i + 1u) { out[(r0 + i) * NOUT + o] = acc[i]; }
}
"#;

/// Workgroups per grid row of the cap kernel.
const CAP_ROW: usize = 32768;

// The logit cap, `cap * tanh(x / cap)`, in place, up to the end of the workgroup the last value is in.
const CAP_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read_write> v: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * 2097152u;
    if (i >= arrayLength(&v)) { return; }
    v[i] = tanh(clamp(v[i] * __INV__, -15.0, 15.0)) * __CAP__;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    /// Inkling-2-Mini's shape.
    fn mini() -> Dims {
        Dims { rows: 256, d: 2304, head_dim: 128, n_head: 24, n_head_kv: 8, n_rel: 16, conv: 4, gate_rank: 64, n_expert: 128, n_used: 8,
               ff: 1152, n_state: 6, n_swa: 1024, extent: [1024, 1024], eps: 1e-6, qk_clip: 22.627_417, rel_clip: 8.0, log_scale_floor: 8192.0,
               log_scale_alpha: 0.1, situ_beta: 4.0, situ_linear_beta: 25.0, expert_weights_scale: 8.0, softcap: 30.0 }
    }

    #[test]
    fn every_kernel_validates_without_a_gpu() {
        let d = mini();
        d.check().unwrap();
        let mut all = Kernels::sources(&d);
        all.push(("ink2.q8", q8_source(d.proj_rows(), d.d)));
        for (label, src) in all {
            let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
            // A binding the kernel never reads is dropped from the derived layout, and the bind group would
            // then not match it.
            let entry = info.get_entry_point(0);
            for (h, v) in module.global_variables.iter().filter(|(_, v)| v.binding.is_some()) {
                assert!(!entry[h].is_empty(), "{label}: binding {:?} is never used", v.name);
            }
        }
    }
}
