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
//! - **Short lanes.** One token gives a kernel few outputs, and a thread that walks a long row waits for
//!   memory at every step: the first version of these kernels spent 56 ms on a token whose weights take
//!   6 ms to read. So a row is split over lanes of a workgroup, a few steps each, and summed at the end.
//! - `vec4` storage throughout: every width (`d`, the head width, the bias width, the gate rank) must
//!   be a multiple of 4 ([`Dims::check`]).
use super::{Iq4NlWeights, Iq4XsWeights, Q5_KWeights, Q8_0Weights, Nvfp4Weights, QMatrix, QShard, Q4_K_HELPERS, Q5_K_INNER};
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
    /// The most (query, state) scores one mixing dispatch computes.
    pub n_score: usize,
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
        if self.n_expert > 256 { return Err(format!("{} experts, past a workgroup of 256", self.n_expert)); }
        if self.n_score > 60 { return Err(format!("{} scores in one mix", self.n_score)); }
        if !(1..=8).contains(&self.n_used) || self.n_used > self.n_expert { return Err(format!("{} experts per token", self.n_used)); }
        if !matches!(self.head_dim, 16 | 32 | 64 | 128) { return Err(format!("head width {}", self.head_dim)); }
        if !(2..=16).contains(&self.conv) { return Err(format!("{} convolution taps", self.conv)); }
        Ok(())
    }
    /// K (and V) channels.
    pub fn kd(&self) -> usize { self.head_dim * self.n_head_kv }
    /// Outputs of the stacked projection `q | rel | gate | k | v`.
    pub fn proj_rows(&self) -> usize { (2 * self.head_dim + self.n_rel) * self.n_head + 2 * self.kd() }
    /// Outputs of a full layer's tap projection: K's, then V's.
    pub fn tap_rows(&self) -> usize { 2 * self.conv * self.n_head_kv }
    /// f32s of the shares attention keeps per (row, head) before they are joined.
    pub fn att_part(&self) -> usize { ATT_CHUNKS * (self.head_dim + 4) }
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
        let sink = down_scale + self.n_expert;
        let rel_bias = sink + self.n_head * d;
        Offsets { attn_query, attn_norm, ffn_query, ffn_norm, post_conv, ffn_conv, k_conv, v_conv, q_clip, rel_clip,
                  sel_bias, down_scale, sink, rel_bias }
    }
    /// f32s of one controller in the controller buffer: `down [rank][2d]`, `gain [d][rank]`, `forget [d][rank]`.
    pub fn ctrl_len(&self) -> usize { 4 * self.d * self.gate_rank }
}

/// See [`Dims::offsets`]. Convolution taps are stored tap-major (`[conv][channel]`, tap 0 the oldest).
#[derive(Clone, Debug)]
pub struct Offsets {
    pub attn_query: usize, pub attn_norm: usize, pub ffn_query: usize, pub ffn_norm: usize, pub post_conv: usize,
    pub ffn_conv: usize, pub k_conv: usize, pub v_conv: usize, pub q_clip: usize, pub rel_clip: usize,
    pub sel_bias: usize, pub down_scale: usize, pub sink: usize, pub rel_bias: usize,
}

/// A compiled kernel. Kept by the model, so a dispatch costs neither a shader hash nor a layout.
pub struct Kernel { label: &'static str, pipe: wgpu::ComputePipeline, bgl: wgpu::BindGroupLayout }

impl Kernel {
    pub(crate) fn new(ctx: &Context, label: &'static str, wgsl: &str) -> Kernel {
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
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn pipeline(&self) -> &wgpu::ComputePipeline { &self.pipe }
    /// Buffers as bindings 0.. of the kernel.
    pub fn bind(&self, ctx: &Context, bufs: &[&Buffer]) -> BindGroup {
        let entries: Vec<wgpu::BindGroupEntry> = bufs.iter().enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(self.label), layout: &self.bgl, entries: &entries })
    }
    /// As [`Self::bind`], with the binding numbers given, and ranges of buffers.
    pub(crate) fn bind_at(&self, ctx: &Context, bufs: Vec<(u32, wgpu::BufferBinding)>) -> BindGroup {
        let entries: Vec<wgpu::BindGroupEntry> = bufs.into_iter().map(|(i, b)| wgpu::BindGroupEntry { binding: i, resource: wgpu::BindingResource::Buffer(b) }).collect();
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(self.label), layout: &self.bgl, entries: &entries })
    }
    /// Dispatch into the open [`crate::batch`], or as a submission of its own.
    pub fn go(&self, ctx: &Context, bg: &BindGroup, g: (usize, usize, usize)) {
        let g = (g.0 as u32, g.1 as u32, g.2 as u32);
        debug_assert!(g.0 <= 65535 && g.1 <= 65535 && g.2 <= 65535, "{}: {g:?} workgroups", self.label);
        crate::record_bound(ctx, self.label, &self.pipe, bg.clone(), g);
    }
}

// ---- buffers --------------------------------------------------------------------------------

/// An empty working buffer of `n` f32s. Zero until written.
pub fn work(ctx: &Context, n: usize) -> Buffer { crate::empty(ctx, n) }

/// Weights, or any constant f32s.
pub fn weights(ctx: &Context, data: &[f32]) -> Buffer {
    let data = crate::survey::first_page(data);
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

/// As [`upload`], from the start and in whole words.
pub fn upload_words(ctx: &Context, b: &Buffer, data: &[u32]) { ctx.queue.write_buffer(b, 0, bytemuck::cast_slice(data)); }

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

/// The two forms of a Q8_0 multiply: for a few rows, and for many.
type Q8Kernels = std::sync::Arc<[Kernel; 2]>;

pub struct Kernels {
    pub dims: Dims,
    /// Depth mixing (+ norm).
    pub mix: Kernel,
    /// The messages of a later pass's visits, workgroups (row, visit).
    pub msg: Kernel,
    /// Convolution, residual, depth mixing (+ norm).
    pub fin: Kernel,
    /// Convolution and residual.
    pub fout: Kernel,
    /// The loop controllers: gate inputs, the gated mix, and the norm after it.
    pub ctrl_low: Kernel,
    pub ctrl_mix: Kernel,
    pub norm: Kernel,
    /// Dense f32 rows: a full layer's tap logits, the router's logits.
    pub dense: Kernel,
    pub kv: [Kernel; 2],
    pub att: [Kernel; 2],
    /// Joins what `att` left in shares.
    pub att_join: [Kernel; 2],
    pub pick: Kernel,
    pub situ_nvfp4: Kernel,
    pub situ_q5k: Kernel,
    pub situ_q8: Kernel,
    pub down_nvfp4: Kernel,
    pub down_q8: Kernel,
    pub situ_iq4nl: Kernel,
    pub situ_iq4xs: Kernel,
    pub down_iq4nl: Kernel,
    /// The same experts for many rows at once: rows gathered by expert, a weight read once for 8 of them.
    pub group: Kernel,
    pub situ_grouped: Kernel,
    pub down_grouped: Kernel,
    pub sum: Kernel,
    /// `x * W^T` for Q8_0 matrices, one pipeline per shape.
    q8: std::sync::Mutex<std::collections::HashMap<(usize, usize), Q8Kernels>>,
    k_cap: Kernel,
}

fn f(v: f32) -> String {
    // Every f32 round-trips through its bits; WGSL decimal literals would need care with exponents.
    format!("bitcast<f32>({}u)", v.to_bits())
}

/// Lanes a row of `n` blocks is split over: the divisor of `n` nearest to `want` (ties to the larger).
fn split(n: usize, want: usize) -> usize {
    (1..=n.min(64)).filter(|p| n.is_multiple_of(*p)).min_by_key(|p| (p.abs_diff(want), n - p)).unwrap_or(1)
}
/// Lanes a gate|up and a down row are split over, before [`split`] fits them to the block count. Measured on an
/// M3 Ultra at one row: 4 to 18 lanes are within 15% of each other, one lane is three to five times slower.
const SITU_LANES: usize = 9;
const DOWN_LANES: usize = 6;

impl Kernels {
    /// The constants every kernel shares.
    fn header(c: &Dims) -> String {
        let o = c.offsets();
        let k = |full: bool| 1.0 / ((if full { 2 } else { 1 } * c.conv + 1) as f32).sqrt();
        format!("const D = {}u; const D4 = {}u; const HD = {}u; const HD4 = {}u; const NH = {}u; const NKV = {}u; const NR = {}u; const NR4 = {}u;\n\
                 const NC = {}u; const NC1 = {}u; const RANK = {}u; const RANK4 = {}u; const NE = {}u; const K = {}u; const FF = {}u; const NS = {}u;\n\
                 const NSWA = {}u; const KD4 = {}u; const W4 = {}u; const PR4 = {}u; const PG4 = {}u; const PK4 = {}u; const PV4 = {}u; const SM = {}u; const CH4 = {}u;\n\
                 const O_PC = {}u; const O_FC = {}u; const O_KC = {}u; const O_VC = {}u; const O_QC = {}u; const O_RC = {}u; const O_EB = {}u; const O_DS = {}u; const O_SK = {}u; const O_RB = {}u;\n\
                 const NONE = 0xffffffffu;\n{ACCURATE_WGSL}\
                 fn c_eps() -> f32 {{ return {}; }} fn c_qk() -> f32 {{ return {}; }} fn c_rc() -> f32 {{ return {}; }}\n\
                 fn c_floor() -> f32 {{ return {}; }} fn c_alpha() -> f32 {{ return {}; }} fn c_qs() -> f32 {{ return {}; }} fn c_as() -> f32 {{ return {}; }}\n\
                 fn c_k1() -> f32 {{ return {}; }} fn c_k2() -> f32 {{ return {}; }}\n",
                c.d, c.d / 4, c.head_dim, c.head_dim / 4, c.n_head, c.n_head_kv, c.n_rel, c.n_rel / 4,
                c.conv, c.conv - 1, c.gate_rank, c.gate_rank / 4, c.n_expert, c.n_used, c.ff, c.n_state,
                c.n_swa, c.kd() / 4, c.proj_rows() / 4, c.n_head * c.head_dim / 4, (c.head_dim + c.n_rel) * c.n_head / 4,
                (2 * c.head_dim + c.n_rel) * c.n_head / 4, ((2 * c.head_dim + c.n_rel) * c.n_head + c.kd()) / 4, c.tap_rows(), c.conv_channels() / 4,
                o.post_conv / 4, o.ffn_conv / 4, o.k_conv / 4, o.v_conv / 4, o.q_clip / 4, o.rel_clip / 4, o.sel_bias / 4, o.down_scale / 4, o.sink / 4, o.rel_bias / 4,
                f(c.eps), f(c.qk_clip), f(c.rel_clip), f(1.0 / c.log_scale_floor), f(c.log_scale_alpha), f(1.0 / (c.d as f32).sqrt()), f(1.0 / (c.head_dim as f32).sqrt()),
                f(k(false)), f(k(true)))
    }

    /// The WGSL of every fixed-shape kernel, by label.
    fn sources(c: &Dims) -> Vec<(&'static str, String)> {
        let h = Self::header(c);
        // Values one mixing workgroup reduces: the square sum, and a score per (query, state). Lanes: as many as
        // leave the reduction inside 16 KB of workgroup memory (the WebGPU baseline).
        let nv = 1 + c.n_score;
        let ml = [256usize, 192, 128, 64].into_iter().find(|l| (l * nv + l + nv) * 4 <= 16384).unwrap_or(64);
        let mix = MIX_WGSL.replace("__NV__", &nv.to_string()).replace("__ML__", &ml.to_string()).replace("__NG__", &(ml / nv).max(1).to_string());
        let conv = |src: &str| PAST_WGSL.replace("__SRC__", src);
        let mix_plain = format!("{h}{}", mix.replace("__CURBIND__", MIX_CUR_BIND).replace("__CONVFN__", "").replace("__CONV__", "")
            .replace("__ROW__", "wg.x").replace("__QUERY__", "P.query").replace("__OUTROW__", "row"));
        // The messages of visit wg.y of a pass; `residual` is the rows apart they are kept.
        let msg = format!("{h}{}", mix.replace("__CURBIND__", MIX_CUR_BIND).replace("__CONVFN__", "").replace("__CONV__", "")
            .replace("__ROW__", "wg.x").replace("__QUERY__", "P.query + wg.y * 4u * D4").replace("__OUTROW__", "wg.y * P.residual + row"));
        let fin = format!("{h}{}", mix.replace("__CURBIND__", FIN_CUR_BIND).replace("__CONVFN__", &conv("src[row * D4 + i]"))
            .replace("__CONV__", &FIN_CONV.replace("__ML__", &ml.to_string())).replace("__ROW__", "step.r0 + wg.x")
            .replace("__QUERY__", "P.query").replace("__OUTROW__", "row"));
        let fout = format!("{h}{}", FOUT_WGSL.replace("__CONVFN__", &conv("src[row * D4 + i]")));
        let kv = |full: bool| format!("{h}{}", KV_WGSL.replace("__MASK__", if full { "step.mask_f" } else { "step.mask_w" })
            .replace("__KS__", if full { "c_k2()" } else { "c_k1()" }).replace("__TAPS__", if full { KV_TAPS } else { "" })
            .replace("__SMALLUSE__", if full { "" } else { "_ = small[0];" }));
        let att = |src: &str, full: bool| format!("{h}{}", src.replace("__COUNT__", ATT_COUNT).replace("__MASK__", if full { "step.mask_f" } else { "step.mask_w" })
            .replace("__EXT__", &format!("{}u", c.extent[full as usize]))
            .replace("__FIRST__", if full { "step.base" } else { "max(step.base, max(pos + 1u, step.window) - step.window)" })
            .replace("__TAU__", if full { "max((f32(pos) + 1.0) * c_floor(), 1.0)" } else { "1.0" }));
        let scale = c.expert_weights_scale;
        let pick = format!("{h}{}", PICK_WGSL.replace("__NEN__", &c.n_expert.to_string()).replace("__KN__", &c.n_used.to_string())
            .replace("__SCALE__", &if scale != 0.0 && scale != 1.0 { format!(" * {}", f(scale)) } else { String::new() }));
        // (activation type, decoder, values per block)
        let nvfp4 = ("vec4<f32>", format!("{NVFP4_VEC}{ROWDOT_NVFP4}"), 64usize);
        let q8 = ("vec4<f32>", ROWDOT_Q8.to_string(), 32);
        let q5k = ("vec4<f32>", format!("{Q4_K_HELPERS}{}", ROWDOT_Q5_K.replace("__INNER__", Q5_K_INNER)), 256);
        let iq4nl = ("vec4<f32>", format!("{IQ4_VEC}{ROWDOT_IQ4_NL}"), 32);
        let iq4xs = ("vec4<f32>", format!("{IQ4_VEC}{ROWDOT_IQ4_XS}"), 256);
        let situ = |(x, dot, blk): &(&str, String, usize)| {
            let parts = split(c.d / blk, SITU_LANES);
            format!("{h}{}", SITU_WGSL.replace("__XTYPE__", x).replace("__ROWDOT__", dot).replace("__BETA__", &f(c.situ_beta))
                .replace("__LB__", &f(c.situ_linear_beta)).replace("__PARTS__", &parts.to_string()).replace("__OPW__", &(64 / parts).to_string())
                .replace("__LANES__", &(64 / parts * parts).to_string()))
        };
        let down = |(x, dot, blk): &(&str, String, usize)| {
            let parts = split(c.ff / blk, DOWN_LANES).min(256 / c.n_used);
            format!("{h}{}", DOWN_WGSL.replace("__XTYPE__", x).replace("__ROWDOT__", dot).replace("__PARTS__", &parts.to_string())
                .replace("__LANES__", &(parts * c.n_used).to_string()))
        };
        let tiled = |src: &str, nblk: usize, want: usize| {
            // `down` never takes more lanes a slot than its ungrouped form (see there).
            let parts = if src == DOWN_TILED_WGSL { split(nblk, want).min(256 / c.n_used) } else { split(nblk, want) };
            format!("{h}{NVFP4_VEC}{}", src.replace("__PARTS__", &parts.to_string()).replace("__BETA__", &f(c.situ_beta)).replace("__LB__", &f(c.situ_linear_beta)))
        };
        vec![
            ("ink2.mix", mix_plain), ("ink2.msg", msg), ("ink2.fin", fin), ("ink2.fout", fout),
            ("ink2.ctrl_low", format!("{h}{CTRL_LOW_WGSL}")), ("ink2.ctrl_mix", format!("{h}{CTRL_MIX_WGSL}")), ("ink2.norm", format!("{h}{NORM_WGSL}")),
            ("ink2.dense", format!("{h}{DENSE_WGSL}")),
            ("ink2.kv_w", kv(false)), ("ink2.kv_f", kv(true)), ("ink2.att_w", att(ATT_WGSL, false)), ("ink2.att_f", att(ATT_WGSL, true)),
            ("ink2.join_w", att(ATT_JOIN_WGSL, false)), ("ink2.join_f", att(ATT_JOIN_WGSL, true)),
            ("ink2.pick", pick), ("ink2.group", format!("{h}{}", GROUP_WGSL.replace("__NEN__", &c.n_expert.to_string()))),
            ("ink2.situ_grouped", tiled(SITU_TILED_WGSL, c.d / 64, SITU_LANES)), ("ink2.down_grouped", tiled(DOWN_TILED_WGSL, c.ff / 64, DOWN_LANES)),
            ("ink2.sum", format!("{h}{SUM_WGSL}")),
            ("ink2.situ_nvfp4", situ(&nvfp4)), ("ink2.situ_q5k", situ(&q5k)), ("ink2.situ_q8", situ(&q8)), ("ink2.down_nvfp4", down(&nvfp4)), ("ink2.down_q8", down(&q8)),
            ("ink2.situ_iq4nl", situ(&iq4nl)), ("ink2.situ_iq4xs", situ(&iq4xs)), ("ink2.down_iq4nl", down(&iq4nl)),
            ("ink2.cap", format!("{ACCURATE_WGSL}{CAP_WGSL}").replace("__CAP__", &f(c.softcap)).replace("__INV__", &f(1.0 / c.softcap))),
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
            mix: k("ink2.mix"), msg: k("ink2.msg"), fin: k("ink2.fin"), fout: k("ink2.fout"),
            ctrl_low: k("ink2.ctrl_low"), ctrl_mix: k("ink2.ctrl_mix"), norm: k("ink2.norm"), dense: k("ink2.dense"),
            kv: [k("ink2.kv_w"), k("ink2.kv_f")], att: [k("ink2.att_w"), k("ink2.att_f")], att_join: [k("ink2.join_w"), k("ink2.join_f")], pick: k("ink2.pick"),
            situ_nvfp4: k("ink2.situ_nvfp4"), situ_q5k: k("ink2.situ_q5k"), situ_q8: k("ink2.situ_q8"),
            down_nvfp4: k("ink2.down_nvfp4"), down_q8: k("ink2.down_q8"),
            situ_iq4nl: k("ink2.situ_iq4nl"), situ_iq4xs: k("ink2.situ_iq4xs"), down_iq4nl: k("ink2.down_iq4nl"),
            group: k("ink2.group"), situ_grouped: k("ink2.situ_grouped"), down_grouped: k("ink2.down_grouped"), sum: k("ink2.sum"),
            q8: Default::default(), k_cap: k("ink2.cap"),
        })
    }

    /// The pipelines multiplying by a Q8_0 matrix of `w`'s shape: for a few rows, and for many.
    fn q8_kernels(&self, ctx: &Context, w: &Q8_0Weights) -> Q8Kernels {
        let mut m = self.q8.lock().expect("ink2 pipelines");
        m.entry((w.rows, w.cols)).or_insert_with(|| std::sync::Arc::new([
            Kernel::new(ctx, "ink2.q8", &q8_source(w.rows, w.cols, false)), Kernel::new(ctx, "ink2.q8_flat", &q8_source(w.rows, w.cols, true))])).clone()
    }

    /// `out[t][o] = W[o] . x[t][src(o)]` for the rows `rows` (a uniform: `[row count, first row of x]`),
    /// `x` being `[T][stride][cols]`: outputs before `split[0]` read vector 0 of a row, before `split[1]`
    /// vector 1, the rest vector 2.
    #[allow(clippy::too_many_arguments)]
    pub fn q8(&self, ctx: &Context, w: &QMatrix, x: &Buffer, out: &Buffer, rows: &Buffer, stride: usize, split: [usize; 2]) -> Q8Mul {
        let w = q8_of(w).expect("a Q8_0 matrix");
        let k = self.q8_kernels(ctx, w);
        let par = uniform(ctx, &[stride as u32, split[0] as u32, split[1] as u32, 0]);
        let bg = [0, 1].map(|f| k[f].bind(ctx, &[x, &w.codes, &w.scales, out, rows, &par]));
        Q8Mul { groups: [w.rows.div_ceil(64 / q8_parts(w.rows)), w.rows.div_ceil(64)], k, bg }
    }

    /// Bind the logit cap over a buffer of values.
    pub fn cap(&self, ctx: &Context, v: &Buffer) -> BindGroup { self.k_cap.bind(ctx, &[v]) }
    /// Cap (at least) the first `n` values.
    pub fn cap_go(&self, ctx: &Context, bg: &BindGroup, n: usize) {
        let wg = n.div_ceil(64);
        self.k_cap.go(ctx, bg, (wg.min(CAP_ROW), wg.div_ceil(CAP_ROW), 1));
    }

    /// Bind the grouped form of an expert layer, if both its slabs are NVFP4: gate|up, down.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped(&self, ctx: &Context, up: SlabRef, down: SlabRef, x: &Buffer, scale: &Buffer, act: &Buffer, each: &Buffer, order: &Buffer, tiles: &Buffer)
                   -> Option<(BindGroup, BindGroup)> {
        let (SlabRef::Nvfp4(u), SlabRef::Nvfp4(d)) = (up, down) else { return None };
        Some((self.situ_grouped.bind(ctx, &[x, &u.codes, &u.aux, act, order, tiles, scale]),
              self.down_grouped.bind(ctx, &[act, &d.codes, &d.aux, each, order, tiles])))
    }
    /// The most groups of 8 rows of one expert that `t` rows can make.
    pub fn tiles(&self, t: usize) -> usize { let n = t * self.dims.n_used; n.min(n / 8 + self.dims.n_expert) }
    pub fn situ_grouped_groups(&self, t: usize) -> (usize, usize, usize) { (self.dims.ff.div_ceil(64), self.tiles(t), 1) }
    pub fn down_grouped_groups(&self, t: usize) -> (usize, usize, usize) { (self.dims.d.div_ceil(64), self.tiles(t), 1) }

    /// Bind the gate|up slab: activations of the picked experts, `[T][k][ff]`.
    pub fn situ(&self, ctx: &Context, w: SlabRef, x: &Buffer, selw: &Buffer, scale: &Buffer, out: &Buffer) -> Slab {
        let (form, a, b) = match w {
            SlabRef::Nvfp4(w) => (SlabKernel::SituNvfp4, &w.codes, &w.aux),
            SlabRef::Q5K(w) => (SlabKernel::SituQ5K, &w.codes, &w.aux),
            SlabRef::Q8(w) => (SlabKernel::SituQ8, &w.codes, &w.scales),
            SlabRef::Iq4Nl(w) => (SlabKernel::SituIq4Nl, &w.codes, &w.aux),
            SlabRef::Iq4Xs(w) => (SlabKernel::SituIq4Xs, &w.codes, &w.aux),
        };
        Slab { bg: self.slab(form).bind(ctx, &[x, a, b, out, selw, scale]), form }
    }
    /// Bind the down slab: the weighted sum over the picked experts, `[T][d]`.
    pub fn down(&self, ctx: &Context, w: SlabRef, act: &Buffer, selw: &Buffer, out: &Buffer) -> Slab {
        let (form, a, b) = match w {
            SlabRef::Nvfp4(w) => (SlabKernel::DownNvfp4, &w.codes, &w.aux),
            SlabRef::Q8(w) => (SlabKernel::DownQ8, &w.codes, &w.scales),
            SlabRef::Iq4Nl(w) => (SlabKernel::DownIq4Nl, &w.codes, &w.aux),
            SlabRef::Q5K(_) | SlabRef::Iq4Xs(_) => unreachable!("no down kernel for slabs of 256 values a block"),
        };
        Slab { bg: self.slab(form).bind(ctx, &[act, a, b, out, selw]), form }
    }
    fn slab(&self, form: SlabKernel) -> &Kernel {
        match form {
            SlabKernel::SituNvfp4 => &self.situ_nvfp4, SlabKernel::SituQ5K => &self.situ_q5k, SlabKernel::SituQ8 => &self.situ_q8,
            SlabKernel::DownNvfp4 => &self.down_nvfp4, SlabKernel::DownQ8 => &self.down_q8,
            SlabKernel::SituIq4Nl => &self.situ_iq4nl, SlabKernel::SituIq4Xs => &self.situ_iq4xs, SlabKernel::DownIq4Nl => &self.down_iq4nl,
        }
    }
    /// Run a bound slab over `t` rows.
    pub fn slab_go(&self, ctx: &Context, s: &Slab, t: usize) {
        let c = &self.dims;
        let g = match s.form {
            SlabKernel::SituNvfp4 => (c.ff.div_ceil(64 / split(c.d / 64, SITU_LANES)), c.n_used, t),
            SlabKernel::SituQ5K | SlabKernel::SituIq4Xs => (c.ff.div_ceil(64 / split(c.d / 256, SITU_LANES)), c.n_used, t),
            SlabKernel::SituQ8 | SlabKernel::SituIq4Nl => (c.ff.div_ceil(64 / split(c.d / 32, SITU_LANES)), c.n_used, t),
            SlabKernel::DownNvfp4 | SlabKernel::DownQ8 | SlabKernel::DownIq4Nl => (c.d, t, 1),
        };
        self.slab(s.form).go(ctx, &s.bg, g);
    }
}

/// An expert slab in one of the block formats the slab kernels read.
#[derive(Clone, Copy)]
pub enum SlabRef<'a> { Nvfp4(&'a Nvfp4Weights), Q5K(&'a Q5_KWeights), Q8(&'a Q8_0Weights), Iq4Nl(&'a Iq4NlWeights), Iq4Xs(&'a Iq4XsWeights) }

#[derive(Clone, Copy)]
enum SlabKernel { SituNvfp4, SituQ5K, SituQ8, SituIq4Nl, SituIq4Xs, DownNvfp4, DownQ8, DownIq4Nl }
/// A bound expert slab.
pub struct Slab { form: SlabKernel, bg: BindGroup }

// ---- experts read from the model file ---------------------------------------------------------
//
// The same experts, each a span of the mapped file (`crate::filew`) and not a row range of a packed slab: the
// kernels above with the reads of a block changed and nothing else, so every sum is formed in the same order
// and the bits are the slab's. What a slab keeps apart (`aux`, `codes`) lies together in a file's block:
//
//   NVFP4   nine words: a block's four scales in the first, its codes in the other eight
//   Q5_K    44 words: scale and offset, three of sub-block scales, eight of high bits, 32 of codes
//   Q8_0    34 bytes: a 16-bit scale, then the codes, so every other block is two bytes off the word grid
//   IQ4_NL  18 bytes, the same way
//   IQ4_XS  34 words: scale and the sub-blocks' high bits in the first, their low bits in the second, 32 of codes
//
// What it costs is that the choice has to come back to the host before the spans it names can be bound.

/// Replace, and fail where the kernel text no longer has it: a kernel edit must not leave a read behind.
fn swap(s: &str, from: &str, to: &str) -> String {
    assert!(s.contains(from), "experts from the file: `{from}` is no longer in the kernel text");
    s.replace(from, to)
}

/// `word_{i}`: the word at byte `p` of binding `w`, `p` even.
fn word_fn(w: &str, i: usize) -> String {
    format!("fn word_{i}(p: u32) -> u32 {{ let o = p >> 2u; if ((p & 3u) == 0u) {{ return {w}[o]; }} return ({w}[o] >> 16u) | ({w}[o + 1u] << 16u); }}")
}

/// `row_dot` over an expert's span: `w` is its binding, `at` where it starts (a word; for [`by_byte`] a byte), `i` a suffix.
fn row_dot_in_file(form: u32, w: &str, at: &str, i: usize) -> String {
    let s = match form {
        40 => {
            let s = swap(ROWDOT_NVFP4, "aux[bi]", &format!("{w}[{at} + bi * 9u]"));
            swap(&s, "codes[bi * 8u + ", &format!("{w}[{at} + bi * 9u + 1u + "))
        }
        13 => {
            let s = swap(ROWDOT_Q5_K, "let ab = bi * 4u; let cb40 = bi * 40u;", &format!("let ab = {at} + bi * 44u; let cb40 = ab + 12u; let qh5 = ab + 4u;"));
            let s = swap(&s, "__INNER__", &swap(Q5_K_INNER, "codes[cb40 + 32u + w]", "codes[qh5 + w]"));
            format!("{Q4_K_HELPERS}{s}").replace("aux[", &format!("{w}[")).replace("codes[", &format!("{w}["))
                .replace("scbyte(", &format!("scbyte_{i}(")).replace("scmin(", &format!("scmin_{i}("))
        }
        8 => {
            let s = swap(ROWDOT_Q8, "let sw = unpack2x16float(aux[bi >> 1u]);", &format!("let bb = {at} + bi * 34u;"));
            let s = swap(&s, "let d = select(sw.y, sw.x, (bi & 1u) == 0u);", &format!("let d = unpack2x16float(({w}[bb >> 2u] >> (8u * (bb & 3u))) & 0xffffu).x;"));
            let s = swap(&s, "codes[bi * 8u + w]", &format!("word_{i}(bb + 2u + 4u * w)"));
            format!("{}{s}", word_fn(w, i))
        }
        20 => {
            let s = swap(ROWDOT_IQ4_NL, "let d = unpack2x16float(aux[bi]).x;",
                         &format!("let bb = {at} + bi * 18u; let d = unpack2x16float(({w}[bb >> 2u] >> (8u * (bb & 3u))) & 0xffffu).x;"));
            format!("{}{}", word_fn(w, i), swap(&s, "codes[bi * 4u + w]", &format!("word_{i}(bb + 2u + 4u * w)")))
        }
        23 => {
            let s = swap(ROWDOT_IQ4_XS, "let d = unpack2x16float(aux[bi * 3u]).x; let high = aux[bi * 3u + 1u]; let low = aux[bi * 3u + 2u];",
                         &format!("let bb = {at} + bi * 34u; let d = unpack2x16float({w}[bb]).x; let high = {w}[bb] >> 16u; let low = {w}[bb + 1u];"));
            swap(&s, "codes[bi * 32u + sb * 4u + w]", &format!("{w}[bb + 2u + sb * 4u + w]"))
        }
        t => unreachable!("no expert kernel for ggml type {t}"),
    };
    swap(&s, "fn row_dot(", &format!("fn row_dot_{i}("))
}

/// The forms a layer's experts may have in the file: ggml types of gate|up and down.
pub const FILE_FORMS: [(u32, u32); 5] = [(40, 40), (13, 8), (8, 8), (20, 20), (23, 20)];
/// The values in a block of each.
const FILE_BLOCKS: [(usize, usize); FILE_FORMS.len()] = [(64, 64), (256, 32), (32, 32), (32, 32), (256, 32)];
/// Which of [`FILE_FORMS`] the experts of a layer are in, their rows whole blocks.
pub fn file_form(up: (u32, usize), down: (u32, usize)) -> Option<usize> {
    let at = FILE_FORMS.iter().position(|f| *f == (up.0, down.0))?;
    (up.1.is_multiple_of(FILE_BLOCKS[at].0) && down.1.is_multiple_of(FILE_BLOCKS[at].1)).then_some(at)
}
/// Blocks that are not whole words, so that a span is indexed by the byte.
fn by_byte(form: u32) -> bool { matches!(form, 8 | 20) }

/// The kernels for experts in the file. `row`: a row's K experts in one dispatch, as the slab kernels run
/// them, each expert's span a binding; one pair for each of [`FILE_FORMS`] in use. `tiled`: one NVFP4 expert
/// over tiles of its rows ([`GROUP_WGSL`]).
pub struct FileKernels { row: [Option<(Kernel, Kernel)>; FILE_FORMS.len()], tiled: Option<(Kernel, Kernel)> }

/// An expert's two spans, gate|up and down: the buffer, and the byte it starts at.
pub type ExpertSpans = [(std::sync::Arc<Buffer>, u32); 2];

impl FileKernels {
    /// Lanes a gate|up and a down row are split over: the slab kernels' choice, which decides the order of a sum.
    fn parts(c: &Dims, form: usize) -> (usize, usize) {
        let (up, down) = FILE_BLOCKS[form];
        (split(c.d / up, SITU_LANES), split(c.ff / down, DOWN_LANES).min(256 / c.n_used))
    }
    fn header(c: &Dims) -> String { format!("{}{NVFP4_VEC}{IQ4_VEC}", Kernels::header(c)) }
    fn finish(c: &Dims, src: &str, parts: usize) -> String {
        src.replace("__PARTS__", &parts.to_string()).replace("__BETA__", &f(c.situ_beta)).replace("__LB__", &f(c.situ_linear_beta))
    }
    fn row_sources(c: &Dims, form: usize) -> [(&'static str, String); 2] {
        let (up_ty, down_ty) = FILE_FORMS[form];
        let (situ_parts, down_parts) = Self::parts(c, form);
        // One `row_dot` per slot, each over its own binding.
        let dots = |ty: u32, from: usize| -> String {
            let each: String = (0..c.n_used).map(|i| format!("@group(0) @binding({}) var<storage,read> w{i}: array<u32>;\n{}", from + i,
                row_dot_in_file(ty, &format!("w{i}"), &format!("F[{}].{}", i / 4, ["x", "y", "z", "w"][i % 4]), i))).collect();
            let pick: String = (0..c.n_used).map(|i| format!("case {i}u: {{ return row_dot_{i}(row, r, in_dim, first, step); }} ")).collect();
            format!("{each}fn row_dot(slot: u32, row: u32, r: u32, in_dim: u32, first: u32, step: u32) -> f32 {{ switch slot {{ {pick}default: {{ return 0.0; }} }} }}\n")
        };
        let slab = "@group(0) @binding(1) var<storage,read>        codes:  array<u32>;\n@group(0) @binding(2) var<storage,read>        aux:    array<u32>;\n";
        // Where each slot's span starts, and in the last vector the row.
        let at = "@group(0) @binding(1) var<uniform> F: array<vec4<u32>, 3>;\n";
        let s = swap(&swap(SITU_WGSL, slab, at), "@binding(3)", "@binding(2)").replace("@binding(4)", "@binding(3)").replace("@binding(5)", "@binding(4)");
        let s = swap(&swap(&swap(&s, "let base = e * (2u * FF) + o;", ""), "row_dot(base, ", "row_dot(wg.y, o, "), "row_dot(base + FF, ", "row_dot(wg.y, o + FF, ");
        let situ = swap(&s, "wg.z", "F[2].x").replace("__XTYPE__", "vec4<f32>").replace("__ROWDOT__", &dots(up_ty, 5))
            .replace("__OPW__", &(64 / situ_parts).to_string()).replace("__LANES__", &(64 / situ_parts * situ_parts).to_string());
        let s = swap(&swap(DOWN_WGSL, slab, at), "@binding(3)", "@binding(2)").replace("@binding(4)", "@binding(3)");
        let s = swap(&swap(&s, "let e = u32(selw[sb + K + slot]);", ""), "row_dot(e * D + wg.x, ", "row_dot(slot, wg.x, ");
        let down = swap(&s, "wg.y", "F[2].x").replace("__XTYPE__", "vec4<f32>").replace("__ROWDOT__", &dots(down_ty, 4))
            .replace("__LANES__", &(down_parts * c.n_used).to_string());
        let h = Self::header(c);
        let labels = [["ink2.situ_file_nvfp4", "ink2.down_file_nvfp4"], ["ink2.situ_file_q5k", "ink2.down_file_q8"], ["ink2.situ_file_q8", "ink2.down_file_q8"],
                      ["ink2.situ_file_iq4nl", "ink2.down_file_iq4nl"], ["ink2.situ_file_iq4xs", "ink2.down_file_iq4nl"]][form];
        [(labels[0], Self::finish(c, &format!("{h}{situ}"), situ_parts)), (labels[1], Self::finish(c, &format!("{h}{down}"), down_parts))]
    }
    /// One NVFP4 expert: `F` is its span's first word and its first tile.
    fn tiled_sources(c: &Dims) -> [(&'static str, String); 2] {
        let tiled = |src: &str, blocks: &[&str], first: &str| {
            let s = blocks.iter().fold(src.to_string(), |s, b| swap(&swap(&s, &format!("aux[{b}]"), &format!("codes[F.x + ({b}) * 9u]")),
                                                                    &format!("codes[({b}) * 8u + "), &format!("codes[F.x + ({b}) * 9u + 1u + ")));
            let s = swap(&s, "@group(0) @binding(2) var<storage,read>        aux:    array<u32>;", "@group(0) @binding(2) var<uniform> F: vec4<u32>;");
            swap(&swap(&s, "tiles[wg.y]", "tiles[F.y + wg.y]"), first, "o * NBLK")
        };
        let (h, (situ_parts, down_parts)) = (Self::header(c), Self::parts(c, 0));
        [("ink2.situ_file_tiled", Self::finish(c, &format!("{h}{}", tiled(SITU_TILED_WGSL, &["bg + blk", "bu + blk"], "(e * (2u * FF) + o) * NBLK")), situ_parts)),
         ("ink2.down_file_tiled", Self::finish(c, &format!("{h}{}", tiled(DOWN_TILED_WGSL, &["b0 + blk"], "(tile.x * D + o) * NBLK")), down_parts))]
    }

    /// Whether this fabric binds as many buffers at once as these kernels need.
    pub fn runs_on(ctx: &Context, n_used: usize) -> bool { n_used <= 8 && ctx.device.limits().max_storage_buffers_per_shader_stage as usize >= n_used + 4 }

    /// `forms`: which of [`FILE_FORMS`] the model's layers have.
    pub fn new(ctx: &Context, c: &Dims, forms: [bool; FILE_FORMS.len()]) -> FileKernels {
        let pair = |s: [(&'static str, String); 2]| (Kernel::new(ctx, s[0].0, &s[0].1), Kernel::new(ctx, s[1].0, &s[1].1));
        FileKernels { row: std::array::from_fn(|i| forms[i].then(|| pair(Self::row_sources(c, i)))), tiled: forms[0].then(|| pair(Self::tiled_sources(c))) }
    }

    /// Row `row` through its K experts, given in the order of its slots: what the two slab kernels do for that row.
    /// `at`: two uniforms of twelve words that no other dispatch of the submission reads.
    #[allow(clippy::too_many_arguments)]
    pub fn row(&self, ctx: &Context, c: &Dims, form: usize, row: usize, experts: &[ExpertSpans], x: &Buffer, scale: &Buffer, selw: &Buffer, act: &Buffer, out: &Buffer, at: &[Buffer; 2]) {
        let (situ, down) = self.row[form].as_ref().expect("made for the forms the model has");
        for (part, u) in at.iter().enumerate() {
            let mut first = [0u32; 12];
            let bytes = by_byte([FILE_FORMS[form].0, FILE_FORMS[form].1][part]);
            for (w, e) in first.iter_mut().zip(experts) { *w = if bytes { e[part].1 } else { e[part].1 / 4 }; }
            first[8] = row as u32;
            set_uniform(ctx, u, &first);
        }
        let bind = |k: &Kernel, part: usize, head: &[&Buffer]| k.bind(ctx, &head.iter().copied().chain(experts.iter().map(|e| e[part].0.as_ref())).collect::<Vec<_>>());
        situ.go(ctx, &bind(situ, 0, &[x, &at[0], act, selw, scale]), (c.ff.div_ceil(64 / Self::parts(c, form).0), c.n_used, 1));
        down.go(ctx, &bind(down, 1, &[act, &at[1], out, selw]), (c.d, 1, 1));
    }

    /// One NVFP4 expert over its rows, tiles `first..first + n` of `tiles`; [`Kernels::sum`] weighs what `each` holds after all of them.
    #[allow(clippy::too_many_arguments)]
    pub fn expert(&self, ctx: &Context, c: &Dims, e: &ExpertSpans, (first, n): (usize, usize), x: &Buffer, scale: &Buffer, act: &Buffer, each: &Buffer, order: &Buffer, tiles: &Buffer) {
        let (situ, down) = self.tiled.as_ref().expect("made for the forms the model has");
        let at = |part: usize| uniform(ctx, &[e[part].1 / 4, first as u32, 0, 0]);
        situ.go(ctx, &situ.bind(ctx, &[x, &e[0].0, &at(0), act, order, tiles, scale]), (c.ff.div_ceil(64), n, 1));
        down.go(ctx, &down.bind(ctx, &[act, &e[1].0, &at(1), each, order, tiles]), (c.d.div_ceil(64), n, 1));
    }
}

/// What [`GROUP_WGSL`] writes, `order` and `tiles`, and per expert in order `(expert, first tile, tiles)`.
pub type Grouped = (Vec<u32>, Vec<[u32; 4]>, Vec<(usize, usize, usize)>);

/// [`GROUP_WGSL`] on the host, for picks that are here already: `ids[i]` is the expert of pick `i`.
pub fn group_picks(ids: &[u32]) -> Grouped {
    let mut order: Vec<u32> = (0..ids.len() as u32).collect();
    order.sort_by_key(|&i| (ids[i as usize], i));
    let (mut tiles, mut experts, mut at) = (Vec::new(), Vec::new(), 0u32);
    for of_one in order.chunk_by(|a, b| ids[*a as usize] == ids[*b as usize]) {
        let (e, first) = (ids[of_one[0] as usize], tiles.len());
        for t in of_one.chunks(8) { tiles.push([e, t.len() as u32, at, 0]); at += t.len() as u32; }
        experts.push((e as usize, first, tiles.len() - first));
    }
    (order, tiles, experts)
}

// exp, tanh and the sigmoid to about one unit in the last place. The built-in ones of a GPU may be off by four or
// five, and this model feeds each visit's output to the next 47: with them a visit was three times as far from the
// exact result as the host path is.
const ACCURATE_WGSL: &str = r#"
fn xexp(x: f32) -> f32 {
    let v = clamp(x, -87.0, 88.0);
    let k = round(v * 1.4426950408889634);
    let r = fma(k, -1.4286068203094172e-6, fma(k, -0.693145751953125, v));
    let q = fma(fma(fma(fma(fma(1.98412698e-4, r, 1.38888889e-3), r, 8.33333333e-3), r, 4.16666667e-2), r, 0.166666667), r, 0.5);
    return (1.0 + fma(r * r, q, r)) * bitcast<f32>(u32(i32(k) + 127) << 23u);
}
fn xtanh(x: f32) -> f32 {
    let a = min(abs(x), 15.0);
    if (a < 0.625) {
        let z = x * x;
        let p = fma(fma(fma(fma(-5.70498872745e-3, z, 2.06390887954e-2), z, -5.37397155531e-2), z, 1.33314422036e-1), z, -3.33332819422e-1);
        return fma(p * z, x, x);
    }
    let y = 1.0 - 2.0 / (xexp(2.0 * a) + 1.0);
    return select(y, -y, x < 0.0);
}
fn xsig(x: f32) -> f32 { return 1.0 / (1.0 + xexp(-x)); }
fn xsig4(v: vec4<f32>) -> vec4<f32> { return vec4<f32>(xsig(v.x), xsig(v.y), xsig(v.z), xsig(v.w)); }
"#;

/// A bound Q8_0 multiply; see [`Kernels::q8`].
pub struct Q8Mul { k: Q8Kernels, bg: [BindGroup; 2], groups: [usize; 2] }
impl Q8Mul {
    pub fn go(&self, ctx: &Context, rows: usize) {
        let f = (rows >= Q8_FLAT_FROM) as usize;
        self.k[f].go(ctx, &self.bg[f], (self.groups[f], rows.div_ceil(Q8_RB), 1));
    }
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
    /// `fin`: 1 adds the residual stream to the convolution's output. `msg`: rows from one visit's messages to
    /// the next one's.
    pub residual: u32,
}
impl Mix {
    pub fn words(&self) -> [u32; 16] {
        let mut w = [0u32; 16];
        w[..8].copy_from_slice(&[self.blocks.len() as u32, self.n_query as u32, (self.query / 4) as u32,
            self.weight.map_or(NONE, |o| (o / 4) as u32), self.store.unwrap_or(NONE), self.raw as u32, self.stride as u32, self.residual]);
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
    for (var i = t; i < D4; i = i + __ML__u) {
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
const NV = __NV__u; const NG = __NG__u;
var<workgroup> red: array<array<f32, __NV__>, __ML__>;
var<workgroup> half: array<array<f32, __NV__>, __NG__>;
var<workgroup> tot: array<f32, __NV__>;
fn slot(s: u32) -> u32 { if (s < 4u) { return P.sl[s]; } return P.sl2[s - 4u]; }
// Sums `red[lane][v]` over the lanes into `tot[v]`, in two steps: NG shares, then the shares.
fn total(t: u32, nv: u32) {
    workgroupBarrier();
    let v = t % NV; let g = t / NV;
    if (g < NG && v < nv) {
        var a = 0.0;
        for (var j = g; j < __ML__u; j = j + NG) { a = a + red[j][v]; }
        half[g][v] = a;
    }
    workgroupBarrier();
    if (t < nv) {
        var a = 0.0;
        for (var j = 0u; j < NG; j = j + 1u) { a = a + half[j][t]; }
        tot[t] = a;
    }
    workgroupBarrier();
}
@compute @workgroup_size(__ML__)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let row = __ROW__; let query = __QUERY__; let ob = (__OUTROW__) * P.stride * D4;
    let nb = P.nb; let nq = P.nq; let ns = nb + 1u;
__CONV__
    var c2 = 0.0;
    for (var i = t; i < D4; i = i + __ML__u) { let c = cur(row, i); c2 = c2 + dot(c, c); }
    red[t][0] = c2;
    if (P.raw == 0u) {
        for (var q = 0u; q < nq; q = q + 1u) {
            let qb = query + q * D4;
            for (var s = 0u; s < nb; s = s + 1u) {
                let sb = (row * NS + slot(s)) * D4;
                var a = 0.0;
                for (var i = t; i < D4; i = i + __ML__u) { a = a + dot(states[sb + i], S[qb + i]); }
                red[t][1u + q * ns + s] = a;
            }
            var a = 0.0;
            for (var i = t; i < D4; i = i + __ML__u) { a = a + dot(cur(row, i), S[qb + i]); }
            red[t][1u + q * ns + nb] = a;
        }
    }
    total(t, select(1u, 1u + nq * ns, P.raw == 0u));
    let inv = 1.0 / sqrt(tot[0] / f32(D) + 1e-6);
    workgroupBarrier();
    // Lane q turns query q's scores into its weights, in place.
    if (P.raw == 0u && t < nq) {
        let b = 1u + t * ns;
        var m = -3.4e38;
        for (var s = 0u; s < ns; s = s + 1u) {
            var v = tot[b + s];
            if (s == nb) { v = v * inv; }
            v = v * c_qs();
            tot[b + s] = v; m = max(m, v);
        }
        var sum = 0.0;
        for (var s = 0u; s < ns; s = s + 1u) { let e = xexp(tot[b + s] - m); tot[b + s] = e; sum = sum + e; }
        let k = 1.0 / sum;
        for (var s = 0u; s < ns; s = s + 1u) { tot[b + s] = tot[b + s] * k; }
    }
    workgroupBarrier();
    if (P.store != NONE) { for (var i = t; i < D4; i = i + __ML__u) { states[(row * NS + P.store) * D4 + i] = cur(row, i) * inv; } }
    for (var q = 0u; q < nq; q = q + 1u) {
        var ms = 0.0;
        for (var i = t; i < D4; i = i + __ML__u) {
            let c = cur(row, i);
            var o = c;
            if (P.raw == 0u) {
                o = vec4<f32>(0.0);
                for (var s = 0u; s < nb; s = s + 1u) { o = o + tot[1u + q * ns + s] * states[(row * NS + slot(s)) * D4 + i]; }
                o = o + tot[1u + q * ns + nb] * (c * inv);
            }
            out[ob + q * D4 + i] = o;
            ms = ms + dot(o, o);
        }
        red[t][q] = ms;
    }
    if (P.weight != NONE) {
        total(t, nq);
        for (var q = 0u; q < nq; q = q + 1u) {
            let k = 1.0 / sqrt(tot[q] / f32(D) + c_eps());
            for (var i = t; i < D4; i = i + __ML__u) { out[ob + q * D4 + i] = out[ob + q * D4 + i] * k * S[P.weight + q * D4 + i]; }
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

// A loop controller in three dispatches, `P.first + wg` naming the controller.
// 1. `low = down * [norm(cur); norm(message)]`: a workgroup per (gate input, controller, row). Each works out
//    both norms again from the values it reads anyway.
const CTRL_LOW_WGSL: &str = r#"
struct Par { first: u32, n_in: u32, stride_in: u32, stride_out: u32, weight: u32, msg0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<storage,read>       x: array<vec4<f32>>;    // [T][stride_in][D4]
@group(0) @binding(1) var<storage,read>       msg: array<vec4<f32>>;  // [T][4][D4]
@group(0) @binding(2) var<storage,read>       W: array<vec4<f32>>;    // [4]{ down [RANK][2 D4], gain [D][RANK4], forget [D][RANK4] }
@group(0) @binding(3) var<storage,read_write> low: array<f32>;        // [T][4][RANK]
@group(0) @binding(4) var<uniform>            P: Par;
var<workgroup> red: array<vec4<f32>, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let r = wg.x; let row = wg.z; let c = P.first + wg.y;
    let xb = (row * P.stride_in + min(wg.y, P.n_in - 1u)) * D4;
    let mb = ((P.msg0 + row) * 4u + c) * D4;
    let wb = c * RANK * D + r * 2u * D4;                 // a controller holds 4 d rank values = rank d vec4s
    var a = vec4<f32>(0.0);
    for (var i = t; i < D4; i = i + 64u) {
        let u = x[xb + i]; let v = msg[mb + i];
        a = a + vec4<f32>(dot(u, u), dot(v, v), dot(W[wb + i], u), dot(W[wb + D4 + i], v));
    }
    red[t] = a;
    workgroupBarrier();
    if (t == 0u) {
        var s = vec4<f32>(0.0);
        for (var j = 0u; j < 64u; j = j + 1u) { s = s + red[j]; }
        let inv = 1.0 / sqrt(s.xy / f32(D) + vec2<f32>(1e-6));
        low[(row * 4u + c) * RANK + r] = dot(s.zw, inv);
    }
}
"#;
// 2. `(1 - tanh(forget * low)) * cur + tanh(gain * low) * message`: one thread per channel.
const CTRL_MIX_WGSL: &str = r#"
struct Par { first: u32, n_in: u32, stride_in: u32, stride_out: u32, weight: u32, msg0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<storage,read>       x: array<f32>;          // [T][stride_in][D]
@group(0) @binding(1) var<storage,read>       msg: array<f32>;        // [T][4][D]
@group(0) @binding(2) var<storage,read>       W: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read>       low: array<vec4<f32>>;  // [T][4][RANK4]
@group(0) @binding(4) var<storage,read_write> out: array<f32>;        // [T][stride_out][D]
@group(0) @binding(5) var<uniform>            P: Par;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let ch = wg.x * 64u + lid.x; let row = wg.z; let c = P.first + wg.y;
    if (ch >= D) { return; }
    let gb = c * RANK * D + RANK * 2u * D4 + ch * RANK4; let fb = gb + D * RANK4;
    let lb = (row * 4u + c) * RANK4;
    var g = 0.0; var f = 0.0;
    for (var k = 0u; k < RANK4; k = k + 1u) { let l = low[lb + k]; g = g + dot(W[gb + k], l); f = f + dot(W[fb + k], l); }
    let u = x[(row * P.stride_in + min(wg.y, P.n_in - 1u)) * D + ch];
    out[(row * P.stride_out + wg.y) * D + ch] = (u - xtanh(f) * u) + xtanh(g) * msg[((P.msg0 + row) * 4u + c) * D + ch];
}
"#;
// 3. The norm that follows, in place: one workgroup per (controller, row).
const NORM_WGSL: &str = r#"
struct Par { first: u32, n_in: u32, stride_in: u32, stride_out: u32, weight: u32, msg0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<storage,read_write> v: array<vec4<f32>>;    // [T][stride_out][D4]
@group(0) @binding(1) var<storage,read>       S: array<vec4<f32>>;
@group(0) @binding(2) var<uniform>            P: Par;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let vb = (wg.y * P.stride_out + wg.x) * D4;
    var a = 0.0;
    for (var i = t; i < D4; i = i + 256u) { let u = v[vb + i]; a = a + dot(u, u); }
    red[t] = a;
    workgroupBarrier();
    if (t < 16u) { var m = red[t]; for (var j = t + 16u; j < 256u; j = j + 16u) { m = m + red[j]; } red[t] = m; }
    workgroupBarrier();
    var s = 0.0;
    for (var j = 0u; j < 16u; j = j + 1u) { s = s + red[j]; }
    let k = 1.0 / sqrt(s / f32(D) + c_eps());
    for (var i = t; i < D4; i = i + 256u) { v[vb + i] = v[vb + i] * k * S[P.weight + wg.x * D4 + i]; }
}
"#;

// A dense f32 matrix of a few dozen rows: a workgroup per (matrix row, row of x). A full-attention layer's K and
// V tap logits (from its K and V inputs), and the router.
const DENSE_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>       x: array<vec4<f32>>;   // [T][stride][D4]
@group(0) @binding(1) var<storage,read>       W: array<vec4<f32>>;   // [rows][D4]
@group(0) @binding(2) var<storage,read_write> out: array<f32>;       // [T][P.x]
@group(0) @binding(3) var<uniform>            P: vec4<u32>;          // values per output row, stride, inputs (1: input 0; else the taps')
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let o = wg.x;
    var j = 0u;
    if (P.z > 1u) { j = select(2u, 1u, o < NC * NKV); }
    let xb = (wg.y * P.y + j) * D4;
    var a = 0.0;
    for (var i = t; i < D4; i = i + 64u) { a = a + dot(W[o * D4 + i], x[xb + i]); }
    red[t] = a;
    workgroupBarrier();
    if (t == 0u) {
        var s = 0.0;
        for (var k = 0u; k < 64u; k = k + 1u) { s = s + red[k]; }
        out[wg.y * P.x + o] = s;
    }
}
"#;

const KV_TAPS: &str = r#"
    for (var lag = 0u; lag < NC; lag = lag + 1u) {
        ks = ks + past(NC1 - lag, wg.y, PK4 + c, 0u) * small[row * SM + wg.x * NC + lag];
        vs = vs + past(NC1 - lag, wg.y, PK4 + c + KD4, 0u) * small[row * SM + NC * NKV + wg.x * NC + lag];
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

/// The most shares a query's keys are cut into. See [`att_chunks`].
const ATT_CHUNKS: usize = 16;
/// The third dimension of an attention dispatch whose longest query reaches `keys` keys: shares are 128 keys, and
/// twice as many for every doubling past `128 * ATT_CHUNKS`, so a query's own key count decides how it is cut.
pub fn att_chunks(keys: usize) -> usize { keys.div_ceil(128).clamp(1, ATT_CHUNKS) }

// How many keys the query at `pos` reaches, from `first` on, and the size and number of its shares.
const ATT_COUNT: &str = r#"
    let first = __FIRST__; let cnt = pos + 1u - first;
    var size = 128u;
    for (var k = 0u; k < 24u; k = k + 1u) { if (size * 16u < cnt) { size = size * 2u; } }
    let shares = (cnt + size - 1u) / size;
"#;

// score(i, j) = Q_i.K_j / sqrt(head width) + R_i.bias[i - j] - sink_i, softmax over the keys AND one extra
// zero logit, V summed with the weights, times the sigmoid gate. Q and R are clipped here and the sink worked out
// here. One workgroup per (head, row, share of the keys): a share's softmax is taken against its own maximum and
// left in `part` as (maximum, sum, weighted V), which `ATT_JOIN_WGSL` joins with the zero logit; a query of one
// share is finished here. Shares are cut by position from the first key in reach, whatever the cache's wrap.
const ATT_WGSL: &str = r#"
struct Step { pos0: u32, n: u32, r0: u32, base: u32, mask_w: u32, mask_f: u32, window: u32, pad: u32 }
@group(0) @binding(0) var<storage,read>       pj: array<vec4<f32>>;     // [T][W4]: q | rel | gate | ..
@group(0) @binding(1) var<storage,read>       x: array<vec4<f32>>;      // [T][3][D4], the attention inputs
@group(0) @binding(2) var<storage,read>       S: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read>       kc: array<vec4<f32>>;     // [capacity][KD4]
@group(0) @binding(4) var<storage,read>       vc: array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> out: array<vec4<f32>>;    // [T][NH HD4]
@group(0) @binding(6) var<storage,read_write> part: array<vec4<f32>>;   // [T][NH][16][1 + HD4]
@group(0) @binding(7) var<uniform>            step: Step;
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
__COUNT__
    if (wg.z >= shares) { return; }
    let kvh = h / (NH / NKV);
    if (t < HD4) { qs[t] = pj[row * W4 + h * HD4 + t] * S[O_QC + h * HD4 + t]; }
    if (t < NR4) { rs[t] = pj[row * W4 + PR4 + h * NR4 + t] * S[O_RC + h * NR4 + t]; }
    var si = 0.0;
    for (var i = t; i < D4; i = i + L) { si = si + dot(S[O_SK + h * D4 + i], x[row * 3u * D4 + i]); }
    red[t] = si;
    workgroupBarrier();
    if (t < 16u) { var m = red[t]; for (var j = t + 16u; j < L; j = j + 16u) { m = m + red[j]; } r16[t] = m; }
    workgroupBarrier();
    var sink = 0.0; for (var j = 0u; j < 16u; j = j + 1u) { sink = sink + r16[j]; }
    var nq = 0.0; for (var i = 0u; i < HD4; i = i + 1u) { nq = nq + dot(qs[i], qs[i]); }
    var nr = 0.0; for (var i = 0u; i < NR4; i = i + 1u) { nr = nr + dot(rs[i], rs[i]); }
    let tau = log(__TAU__) * c_alpha() + 1.0;
    let kq = (1.0 / max(sqrt(nq), c_qk())) * c_qk() * tau * c_as();
    let kr = (1.0 / max(sqrt(nr), c_rc())) * c_rc() * tau;
    let ko = kvh * HD4; let c = t % HD4; let sh = t / HD4;
    let k1 = min(cnt, (wg.z + 1u) * size);
    workgroupBarrier();
    var m_run = -3.4e38; var l_run = 0.0; var acc = vec4<f32>(0.0);
    for (var c0 = wg.z * size; c0 < k1; c0 = c0 + 2048u) {
        let clen = min(2048u, k1 - c0);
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
        let corr = xexp(m_run - m_new);
        var cs = 0.0;
        for (var i = t; i < clen; i = i + L) { let e = xexp(sc[i] - m_new); sc[i] = e; cs = cs + e; }
        workgroupBarrier();
        red[t] = cs;
        workgroupBarrier();
        if (t < 16u) { var m = red[t]; for (var j = t + 16u; j < L; j = j + 16u) { m = m + red[j]; } r16[t] = m; }
        workgroupBarrier();
        cs = 0.0;
        for (var j = 0u; j < 16u; j = j + 1u) { cs = cs + r16[j]; }
        l_run = l_run * corr + cs;
        var a = vec4<f32>(0.0);
        for (var i = sh; i < clen; i = i + PART) { a = a + sc[i] * vc[((p0 + i - step.base) & __MASK__) * KD4 + ko + c]; }
        acc = acc * corr + a;
        m_run = m_new;
        workgroupBarrier();
    }
    av[t] = acc;
    workgroupBarrier();
    if (t < HD4) {
        var o = vec4<f32>(0.0);
        for (var j = t; j < L; j = j + HD4) { o = o + av[j]; }
        if (shares == 1u) {
            let m = max(0.0, m_run); let k = xexp(m_run - m);
            let g = pj[row * W4 + PG4 + h * HD4 + t];
            out[row * NH * HD4 + h * HD4 + t] = o * k * (1.0 / (xexp(-m) + l_run * k)) * xsig4(g);
        } else {
            let at = ((row * NH + h) * 16u + wg.z) * (1u + HD4);
            part[at + 1u + t] = o;
            if (t == 0u) { part[at] = vec4<f32>(m_run, l_run, 0.0, 0.0); }
        }
    }
}
"#;

// The shares of a query and the zero logit: one workgroup per (head, row). Its share of the denominator is in
// `l` from the start, and nowhere else.
const ATT_JOIN_WGSL: &str = r#"
struct Step { pos0: u32, n: u32, r0: u32, base: u32, mask_w: u32, mask_f: u32, window: u32, pad: u32 }
@group(0) @binding(0) var<storage,read>       pj: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read>       part: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> out: array<vec4<f32>>;
@group(0) @binding(3) var<uniform>            step: Step;
@compute @workgroup_size(HD4)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let h = wg.x; let row = step.r0 + wg.y; let pos = step.pos0 + wg.y;
__COUNT__
    if (shares == 1u) { return; }
    let at = (row * NH + h) * 16u * (1u + HD4);
    var m = 0.0;
    for (var s = 0u; s < shares; s = s + 1u) { m = max(m, part[at + s * (1u + HD4)].x); }
    var l = xexp(-m); var o = vec4<f32>(0.0);
    for (var s = 0u; s < shares; s = s + 1u) {
        let ml = part[at + s * (1u + HD4)];
        let k = xexp(ml.x - m);
        l = l + ml.y * k;
        o = o + part[at + s * (1u + HD4) + 1u + t] * k;
    }
    let g = pj[row * W4 + PG4 + h * HD4 + t];
    out[row * NH * HD4 + h * HD4 + t] = o * (1.0 / l) * xsig4(g);
}
"#;

// The router: sigmoid scores, the k best by biased score (ties to the lower id), weights renormalized
// from the UNBIASED scores. `selw` is `[T][w_0.. | id_0..]`; the per-expert down scale rides on the
// weight. ggml's top-k hands back its first two results swapped; the order only decides the order the
// expert outputs are summed in, and it is kept. `scores` holds the biased scores of every expert, for
// the routing record. `P.x = 1` takes the experts from `forced` instead (the weights stay ours),
// except for a row whose first entry there is negative. Only a choice is imposed: when the given experts are the
// ones this router takes, its own order stands and the row comes out as it would have, bit for bit.
const PICK_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>       logits: array<f32>;      // [T][NE]
@group(0) @binding(1) var<storage,read>       S: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> selw: array<f32>;        // [T][2 K]
@group(0) @binding(3) var<storage,read_write> scores: array<f32>;      // [T][NE]
@group(0) @binding(4) var<storage,read>       forced: array<f32>;      // [T][K]
@group(0) @binding(5) var<uniform>            P: vec4<u32>;
var<workgroup> pr: array<f32, __NEN__>;
var<workgroup> sel: array<f32, __NEN__>;
var<workgroup> pick: array<u32, __KN__>;
@compute @workgroup_size(__NEN__)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let row = wg.x;
    let p = xsig(logits[row * NE + t]);
    pr[t] = p; sel[t] = p + S[O_EB + (t >> 2u)][t & 3u];
    workgroupBarrier();
    let s = sel[t]; var rank = 0u;
    for (var o = 0u; o < NE; o = o + 1u) { if (sel[o] > s || (sel[o] == s && o < t)) { rank = rank + 1u; } }
    scores[row * NE + t] = s;
    if (rank < K) { pick[rank] = t; }
    workgroupBarrier();
    if (t == 0u) {
        var ids: array<u32, K>;
        var force = P.x == 1u && forced[row * K] >= 0.0;
        if (force) {
            var same = 0u;
            for (var s = 0u; s < K; s = s + 1u) { for (var o = 0u; o < K; o = o + 1u) { if (pick[s] == u32(forced[row * K + o])) { same = same + 1u; } } }
            force = same < K;
        }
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

// gate|up of the picked experts with SiTU, `[T][K][FF]`: workgroups (outputs, slot, row), an output's two
// weight rows split over PARTS lanes.
const SITU_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x:      array<__XTYPE__>;
@group(0) @binding(1) var<storage,read>        codes:  array<u32>;
@group(0) @binding(2) var<storage,read>        aux:    array<u32>;
@group(0) @binding(3) var<storage,read_write>  out:    array<f32>;
@group(0) @binding(4) var<storage,read>        selw:   array<f32>; // [T][w | id]
@group(0) @binding(5) var<storage,read>        escale: array<f32>; // [NE]
const PARTS = __PARTS__u; const OPW = __OPW__u;
var<workgroup> red: array<vec2<f32>, __LANES__>;
__ROWDOT__
@compute @workgroup_size(__LANES__)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let part = t % PARTS; let o = wg.x * OPW + t / PARTS;
    let e = u32(selw[wg.z * 2u * K + K + wg.y]);
    if (o < FF) {
        let base = e * (2u * FF) + o;
        red[t] = vec2<f32>(row_dot(base, wg.z, D, part, PARTS), row_dot(base + FF, wg.z, D, part, PARTS));
    }
    workgroupBarrier();
    if (part == 0u && o < FF) {
        var s = vec2<f32>(0.0);
        for (var j = 0u; j < PARTS; j = j + 1u) { s = s + red[t + j]; }
        s = s * escale[e];
        let g = s.x; var u = s.y;
        let beta = __BETA__; let lb = __LB__;
        let a = xtanh(g * (1.0 / beta)) * beta * xsig(g);
        if (lb > 0.0) { u = xtanh(u * (1.0 / lb)) * lb; }
        out[(wg.z * K + wg.y) * FF + o] = a * u;
    }
}
"#;

// down of the picked experts and their weighted sum, `[T][D]`: a workgroup per (output, row), its lanes the
// K experts by PARTS shares of a weight row; slots are added in order.
const DOWN_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x:      array<__XTYPE__>;   // [T][K][FF]
@group(0) @binding(1) var<storage,read>        codes:  array<u32>;
@group(0) @binding(2) var<storage,read>        aux:    array<u32>;
@group(0) @binding(3) var<storage,read_write>  out:    array<f32>;
@group(0) @binding(4) var<storage,read>        selw:   array<f32>;
const PARTS = __PARTS__u;
var<workgroup> red: array<f32, __LANES__>;
__ROWDOT__
@compute @workgroup_size(__LANES__)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let slot = t / PARTS; let sb = wg.y * 2u * K;
    let e = u32(selw[sb + K + slot]);
    red[t] = row_dot(e * D + wg.x, wg.y * K + slot, FF, t % PARTS, PARTS);
    workgroupBarrier();
    if (t == 0u) {
        var total = 0.0;
        for (var s = 0u; s < K; s = s + 1u) {
            var a = 0.0;
            for (var j = 0u; j < PARTS; j = j + 1u) { a = a + red[s * PARTS + j]; }
            total = total + selw[sb + s] * a;
        }
        out[wg.y * D + wg.x] = total;
    }
}
"#;

// The picks of a pass gathered by expert: `order` holds pick numbers (row * K + slot) sorted by expert, `tiles`
// (expert, how many picks, the first one's place in `order`) for up to 8 picks each, padded with empty ones.
// One workgroup, a lane per expert.
const GROUP_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>       selw: array<f32>;            // [T][w | id]
@group(0) @binding(1) var<storage,read_write> order: array<u32>;           // [T K]
@group(0) @binding(2) var<storage,read_write> tiles: array<vec4<u32>>;
@group(0) @binding(3) var<uniform>            G: vec4<u32>;                // rows
var<workgroup> cnt: array<u32, __NEN__>;
fn id(i: u32) -> u32 { return u32(selw[(i / K) * 2u * K + K + i % K]); }
@compute @workgroup_size(__NEN__)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let e = lid.x; let n = G.x * K;
    var c = 0u;
    for (var i = 0u; i < n; i = i + 1u) { if (id(i) == e) { c = c + 1u; } }
    cnt[e] = c;
    workgroupBarrier();
    var first = 0u; var tile = 0u; var all = 0u;
    for (var o = 0u; o < NE; o = o + 1u) {
        if (o < e) { first = first + cnt[o]; tile = tile + (cnt[o] + 7u) / 8u; }
        all = all + (cnt[o] + 7u) / 8u;
    }
    var j = first;
    for (var i = 0u; i < n; i = i + 1u) { if (id(i) == e) { order[j] = i; j = j + 1u; } }
    for (var k = 0u; k * 8u < c; k = k + 1u) { tiles[tile + k] = vec4<u32>(e, min(8u, c - k * 8u), first + k * 8u, 0u); }
    for (var i = all + e; i < min(n, n / 8u + NE); i = i + NE) { tiles[i] = vec4<u32>(0u); }
}
"#;

// `SITU_WGSL` for the rows of a tile. With 8 rows there is work enough for one thread per output: it adds up the
// same shares of a weight row one after the other, so a row's result is the same bits as when it is computed
// alone. NVFP4 only.
const SITU_TILED_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x:      array<vec4<f32>>;   // [T][D4]
@group(0) @binding(1) var<storage,read>        codes:  array<u32>;
@group(0) @binding(2) var<storage,read>        aux:    array<u32>;
@group(0) @binding(3) var<storage,read_write>  out:    array<f32>;         // [T K][FF]
@group(0) @binding(4) var<storage,read>        order:  array<u32>;
@group(0) @binding(5) var<storage,read>        tiles:  array<vec4<u32>>;
@group(0) @binding(6) var<storage,read>        escale: array<f32>;
const PARTS = __PARTS__u; const NBLK = D / 64u;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let o = wg.x * 64u + lid.x;
    let tile = tiles[wg.y]; let e = tile.x; let n = tile.y;
    if (n == 0u || o >= FF) { return; }
    var xr: array<u32, 8>; var acc: array<vec2<f32>, 8>; var tot: array<vec2<f32>, 8>;
    for (var i = 0u; i < n; i = i + 1u) { xr[i] = (order[tile.z + i] / K) * D4; tot[i] = vec2<f32>(0.0); }
    let bg = (e * (2u * FF) + o) * NBLK; let bu = bg + FF * NBLK;
    for (var part = 0u; part < PARTS; part = part + 1u) {
        for (var i = 0u; i < n; i = i + 1u) { acc[i] = vec2<f32>(0.0); }
        for (var blk = part; blk < NBLK; blk = blk + PARTS) {
            let sg = aux[bg + blk]; let su = aux[bu + blk];
            for (var sb = 0u; sb < 4u; sb = sb + 1u) {
                let ga = codes[(bg + blk) * 8u + 2u * sb]; let gb = codes[(bg + blk) * 8u + 2u * sb + 1u];
                let ua = codes[(bu + blk) * 8u + 2u * sb]; let ub = codes[(bu + blk) * 8u + 2u * sb + 1u];
                let g0 = km(low4(ga)); let g1 = km(low4(gb)); let g2 = km(high4(ga)); let g3 = km(high4(gb));
                let u0 = km(low4(ua)); let u1 = km(low4(ub)); let u2 = km(high4(ua)); let u3 = km(high4(ub));
                let dg = ue4m3((sg >> (8u * sb)) & 0xffu); let du = ue4m3((su >> (8u * sb)) & 0xffu);
                for (var i = 0u; i < n; i = i + 1u) {
                    let xb = xr[i] + blk * 16u + sb * 4u;
                    let x0 = x[xb]; let x1 = x[xb + 1u]; let x2 = x[xb + 2u]; let x3 = x[xb + 3u];
                    let a = dot(x0, g0) + dot(x1, g1) + dot(x2, g2) + dot(x3, g3);
                    let b = dot(x0, u0) + dot(x1, u1) + dot(x2, u2) + dot(x3, u3);
                    acc[i].x = acc[i].x + dg * a;
                    acc[i].y = acc[i].y + du * b;
                }
            }
        }
        for (var i = 0u; i < n; i = i + 1u) { tot[i] = tot[i] + acc[i]; }
    }
    for (var i = 0u; i < n; i = i + 1u) {
        let s = tot[i] * escale[e];
        let g = s.x; var u = s.y;
        let beta = __BETA__; let lb = __LB__;
        let a = xtanh(g * (1.0 / beta)) * beta * xsig(g);
        if (lb > 0.0) { u = xtanh(u * (1.0 / lb)) * lb; }
        out[order[tile.z + i] * FF + o] = a * u;
    }
}
"#;

// `DOWN_WGSL` for the rows of a tile, one output vector per pick; `SUM_WGSL` then weighs and adds a row's picks.
const DOWN_TILED_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>        x:      array<vec4<f32>>;   // [T K][FF / 4]
@group(0) @binding(1) var<storage,read>        codes:  array<u32>;
@group(0) @binding(2) var<storage,read>        aux:    array<u32>;
@group(0) @binding(3) var<storage,read_write>  out:    array<f32>;         // [T K][D]
@group(0) @binding(4) var<storage,read>        order:  array<u32>;
@group(0) @binding(5) var<storage,read>        tiles:  array<vec4<u32>>;
const PARTS = __PARTS__u; const NBLK = FF / 64u;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let o = wg.x * 64u + lid.x;
    let tile = tiles[wg.y]; let n = tile.y;
    if (n == 0u || o >= D) { return; }
    var xr: array<u32, 8>; var acc: array<f32, 8>; var tot: array<f32, 8>;
    for (var i = 0u; i < n; i = i + 1u) { xr[i] = (order[tile.z + i] * FF) >> 2u; tot[i] = 0.0; }
    let b0 = (tile.x * D + o) * NBLK;
    for (var part = 0u; part < PARTS; part = part + 1u) {
        for (var i = 0u; i < n; i = i + 1u) { acc[i] = 0.0; }
        for (var blk = part; blk < NBLK; blk = blk + PARTS) {
            let sc = aux[b0 + blk];
            for (var sb = 0u; sb < 4u; sb = sb + 1u) {
                let a = codes[(b0 + blk) * 8u + 2u * sb]; let b = codes[(b0 + blk) * 8u + 2u * sb + 1u];
                let k0 = km(low4(a)); let k1 = km(low4(b)); let k2 = km(high4(a)); let k3 = km(high4(b));
                let d = ue4m3((sc >> (8u * sb)) & 0xffu);
                for (var i = 0u; i < n; i = i + 1u) {
                    let xb = xr[i] + blk * 16u + sb * 4u;
                    let s = dot(x[xb], k0) + dot(x[xb + 1u], k1) + dot(x[xb + 2u], k2) + dot(x[xb + 3u], k3);
                    acc[i] = acc[i] + d * s;
                }
            }
        }
        for (var i = 0u; i < n; i = i + 1u) { tot[i] = tot[i] + acc[i]; }
    }
    for (var i = 0u; i < n; i = i + 1u) { out[order[tile.z + i] * D + o] = tot[i]; }
}
"#;
const SUM_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>       each: array<f32>;   // [T K][D]
@group(0) @binding(1) var<storage,read>       selw: array<f32>;
@group(0) @binding(2) var<storage,read_write> out: array<f32>;    // [T][D]
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let o = wg.x * 64u + lid.x;
    if (o >= D) { return; }
    var total = 0.0;
    for (var s = 0u; s < K; s = s + 1u) { let a = each[(wg.y * K + s) * D + o]; total = total + selw[wg.y * 2u * K + s] * a; }
    out[wg.y * D + o] = total;
}
"#;

// `row_dot(row, r, in_dim, first, step)`: weight row `row` of the slab times activation row `r`, over blocks
// first, first + step, .. of the row. One per block format.

// NVFP4, four codes at a time in the bytes of one word. A code's magnitude (0 1 2 3 4 6 8 12 for its low three
// bits b2 b1 b0) is their value, plus b0 b2, plus twice (b0 b1 b2 + b1 b2); bit 3 is the sign, applied as two's
// complement per byte with a guard bit, so that nothing carries into the byte above. The UE4M3 scale is assembled
// from its bits (halved, as ggml does; 0x7F is its NaN and reads as 0). A sub-block's 16 products are small
// integers times the activations, summed before the scale. Same weights, bit for bit, as the parent module's
// `NVFP4_BODY`.
const NVFP4_VEC: &str = r#"
fn ue4m3(b: u32) -> f32 {
    let e = (b >> 3u) & 15u; let m = b & 7u;
    if (b == 0x7fu) { return 0.0; }
    if (e == 0u) { return f32(m) * 0.0009765625; }
    return bitcast<f32>(((e + 119u) << 23u) | (m << 20u));
}
fn km(n: u32) -> vec4<f32> {
    let b2 = (n >> 2u) & 0x01010101u; let b1 = (n >> 1u) & 0x01010101u;
    let b02 = n & b2;
    let mag = (n & 0x07070707u) + b02 + (((b02 & b1) + (b1 & b2)) << 1u);
    let neg = mag & (((n >> 3u) & 0x01010101u) * 255u);
    return vec4<f32>(unpack4xI8((mag ^ neg) | ((0x80808080u - neg) ^ 0x80808080u)));
}
fn low4(w: u32) -> u32 { return w & 0x0f0f0f0fu; }
fn high4(w: u32) -> u32 { return (w >> 4u) & 0x0f0f0f0fu; }
"#;
const ROWDOT_NVFP4: &str = r#"
fn row_dot(row: u32, r: u32, in_dim: u32, first: u32, step: u32) -> f32 {
    let nblk = in_dim / 64u; let x0 = (r * in_dim) >> 2u;
    var acc = 0.0;
    for (var blk = first; blk < nblk; blk = blk + step) {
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

// The loops of `MATMUL_Q5_K_FLAT_WGSL` around `Q5_K_INNER`.
const ROWDOT_Q5_K: &str = r#"
fn row_dot(row: u32, r: u32, in_dim: u32, first: u32, step: u32) -> f32 {
    let nblk = in_dim / 256u;
    var acc = 0.0;
    for (var blk = first; blk < nblk; blk = blk + step) {
        let bi = row * nblk + blk; let ab = bi * 4u; let cb40 = bi * 40u;
        let dd = unpack2x16float(aux[ab]); let d = dd.x; let dmin = dd.y;
        let xbb = r * in_dim + blk * 256u;
        for (var s: u32 = 0u; s < 8u; s = s + 1u) {
__INNER__
        }
    }
    return acc;
}
"#;

const ROWDOT_Q8: &str = r#"
fn row_dot(row: u32, r: u32, in_dim: u32, first: u32, step: u32) -> f32 {
    let nblk = in_dim / 32u;
    var acc = 0.0;
    for (var blk = first; blk < nblk; blk = blk + step) {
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

/// The sixteen values a code of IQ4_NL and IQ4_XS may stand for, looked up for the four codes in the low halves of a
/// word's bytes.
const IQ4_VEC: &str = r#"
const KV4 = array<f32, 16>(-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);
fn kv4(n: u32) -> vec4<f32> { return vec4<f32>(KV4[n & 15u], KV4[(n >> 8u) & 15u], KV4[(n >> 16u) & 15u], KV4[(n >> 24u) & 15u]); }
"#;
const ROWDOT_IQ4_NL: &str = r#"
fn row_dot(row: u32, r: u32, in_dim: u32, first: u32, step: u32) -> f32 {
    let nblk = in_dim / 32u;
    var acc = 0.0;
    for (var blk = first; blk < nblk; blk = blk + step) {
        let bi = row * nblk + blk;
        let d = unpack2x16float(aux[bi]).x;
        let xb = (r * in_dim + blk * 32u) >> 2u;
        var s = 0.0;
        for (var w = 0u; w < 4u; w = w + 1u) { let c = codes[bi * 4u + w]; s = s + dot(x[xb + w], kv4(c)) + dot(x[xb + w + 4u], kv4(c >> 4u)); }
        acc = acc + d * s;
    }
    return acc;
}
"#;
const ROWDOT_IQ4_XS: &str = r#"
fn row_dot(row: u32, r: u32, in_dim: u32, first: u32, step: u32) -> f32 {
    let nblk = in_dim / 256u;
    var acc = 0.0;
    for (var blk = first; blk < nblk; blk = blk + step) {
        let bi = row * nblk + blk;
        let d = unpack2x16float(aux[bi * 3u]).x; let high = aux[bi * 3u + 1u]; let low = aux[bi * 3u + 2u];
        for (var sb = 0u; sb < 8u; sb = sb + 1u) {
            let xb = ((r * in_dim + blk * 256u) >> 2u) + sb * 8u;
            var s = 0.0;
            for (var w = 0u; w < 4u; w = w + 1u) { let c = codes[bi * 32u + sb * 4u + w]; s = s + dot(x[xb + w], kv4(c)) + dot(x[xb + w + 4u], kv4(c >> 4u)); }
            acc = acc + d * f32(i32(((low >> (4u * sb)) & 15u) | (((high >> (2u * sb)) & 3u) << 4u)) - 32) * s;
        }
    }
    return acc;
}
"#;

/// Rows of x one thread of the Q8_0 multiply serves: a weight is read once for that many.
const Q8_RB: usize = 8;

/// Lanes an output's row is split over for a few rows of x: a matrix with few outputs needs them to fill the
/// device; one with many (the vocabulary head) does not. Fixed by the matrix alone, so that a row's sum is the same
/// however many rows are computed: for many rows one thread adds up the same shares one after the other.
fn q8_parts(rows: usize) -> usize {
    (32768 / rows.max(1)).clamp(1, 16).next_power_of_two().min(16)
}
/// Rows of x from which the flat form is used.
const Q8_FLAT_FROM: usize = 16;
fn q8_source(rows: usize, cols: usize, flat: bool) -> String {
    let parts = q8_parts(rows);
    Q8_WGSL.replace("__NOUT__", &format!("{rows}u")).replace("__NBLK__", &format!("{}u", cols / 32)).replace("__PARTS__", &format!("{parts}u"))
        .replace("__LANE__", if flat { "let o = wg.x * 64u + t;" } else { "let part = t % PARTS; let o = wg.x * (64u / PARTS) + t / PARTS;" })
        .replace("__OPEN__", if flat { "for (var part = 0u; part < PARTS; part = part + 1u) {" } else { "{ " })
        .replace("__CLOSE__", if flat { "for (var i = 0u; i < nr; i = i + 1u) { tot[i] = tot[i] + acc[i]; acc[i] = 0.0; }" }
                              else { "for (var i = 0u; i < nr; i = i + 1u) { red[t][i] = acc[i]; }" })
        .replace("__OUT__", if flat { Q8_OUT_FLAT } else { Q8_OUT_SPLIT })
        .replace("__RED__", if flat { "" } else { "var<workgroup> red: array<array<f32, 8>, 64>;" })
        .replace("__TOT__", if flat { "var tot: array<f32, 8>; for (var i = 0u; i < RB; i = i + 1u) { tot[i] = 0.0; }" } else { "" })
}
const Q8_OUT_FLAT: &str = "    if (o < NOUT) { for (var i = 0u; i < nr; i = i + 1u) { out[(r0 + i) * NOUT + o] = tot[i]; } }";
const Q8_OUT_SPLIT: &str = r#"
    workgroupBarrier();
    if (part == 0u && o < NOUT) {
        for (var i = 0u; i < nr; i = i + 1u) {
            var s = 0.0;
            for (var j = 0u; j < PARTS; j = j + 1u) { s = s + red[t + j][i]; }
            out[(r0 + i) * NOUT + o] = s;
        }
    }"#;

// Q8_0 multiply: a thread per (output, share of its row, 8 rows of x), a block at a time.
const Q8_WGSL: &str = r#"
@group(0) @binding(0) var<storage,read>       x: array<vec4<f32>>;      // [T][stride][cols / 4]
@group(0) @binding(1) var<storage,read>       codes: array<vec4<u32>>;  // 2 per block
@group(0) @binding(2) var<storage,read>       scales: array<u32>;
@group(0) @binding(3) var<storage,read_write> out: array<f32>;          // [T][NOUT]
@group(0) @binding(4) var<uniform>            G: vec4<u32>;             // rows, first row of x
@group(0) @binding(5) var<uniform>            P: vec4<u32>;             // stride, first output of vector 1, of vector 2
const NOUT = __NOUT__; const NBLK = __NBLK__; const IN4 = NBLK * 8u; const RB = 8u; const PARTS = __PARTS__;
__RED__
fn b4(w: u32) -> vec4<f32> { return vec4<f32>(unpack4xI8(w)); }
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; __LANE__
    let r0 = wg.y * RB; let nr = min(RB, G.x - r0);
    var j = 0u;
    if (P.x > 1u) { j = select(select(2u, 1u, o < P.z), 0u, o < P.y); }
    var acc: array<f32, 8>;
    for (var i = 0u; i < RB; i = i + 1u) { acc[i] = 0.0; }
    __TOT__
    let x0 = ((G.y + r0) * P.x + j) * IN4; let xs = P.x * IN4;
    __OPEN__
    for (var b = part; b < NBLK && o < NOUT; b = b + PARTS) {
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
    __CLOSE__
    }
__OUT__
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
    v[i] = xtanh(v[i] * __INV__) * __CAP__;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    /// Inkling-2-Mini's shape.
    fn mini() -> Dims {
        Dims { rows: 256, d: 2304, head_dim: 128, n_head: 24, n_head_kv: 8, n_rel: 16, conv: 4, gate_rank: 64, n_expert: 128, n_used: 8,
               ff: 1152, n_state: 6, n_score: 15, n_swa: 1024, extent: [1024, 1024], eps: 1e-6, qk_clip: 22.627_417, rel_clip: 8.0, log_scale_floor: 8192.0,
               log_scale_alpha: 0.1, situ_beta: 4.0, situ_linear_beta: 25.0, expert_weights_scale: 8.0, softcap: 30.0 }
    }

    /// The functions every kernel uses instead of the built-in ones, against f64, with the built-in ones beside
    /// them for comparison.
    #[test]
    fn the_accurate_functions_are_accurate() {
        let Ok(ctx) = pollster::block_on(Context::new()) else {
            eprintln!("SKIPPED the_accurate_functions_are_accurate: no GPU. NOTHING was checked.");
            return;
        };
        let n = 1 << 18;
        let src = format!("{ACCURATE_WGSL}
            @group(0) @binding(0) var<storage,read> x: array<f32>;
            @group(0) @binding(1) var<storage,read_write> out: array<f32>;
            @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
                let i = g.x; let v = x[i]; let b = i * 6u;
                out[b] = xexp(v); out[b + 1u] = xtanh(v * 0.2); out[b + 2u] = xsig(v);
                out[b + 3u] = exp(v); out[b + 4u] = tanh(v * 0.2); out[b + 5u] = 1.0 / (1.0 + exp(-v));
            }}");
        let k = Kernel::new(&ctx, "ink2.test", &src);
        // Most values near zero, where softmax and the gates live, and out to where a weight still counts.
        let x: Vec<f32> = (0..n).map(|i| { let u = i as f64 / n as f64 * 2.0 - 1.0; (u * u * u * 60.0) as f32 }).collect();
        let (xb, out) = (weights(&ctx, &x), work(&ctx, 6 * n));
        k.go(&ctx, &k.bind(&ctx, &[&xb, &out]), (n / 64, 1, 1));
        let y = read(&ctx, &out, 6 * n);
        let mut worst = [0f64; 6]; let mut mean = [0f64; 6];
        for (i, v) in x.iter().enumerate() {
            let (v, t) = (*v as f64, (*v * 0.2f32) as f64);
            for (j, want) in [v.exp(), t.tanh(), 1.0 / (1.0 + (-v).exp())].into_iter().cycle().take(6).enumerate() {
                if want.abs() < 1e-30 { continue; }
                let ulp = f32::from_bits((want.abs() as f32).to_bits() + 1) as f64 - want.abs() as f32 as f64;
                let e = (y[6 * i + j] as f64 - want).abs() / ulp;
                worst[j] = worst[j].max(e); mean[j] += e / n as f64;
            }
        }
        println!("units in the last place, exp / tanh / sigmoid: worst {:.2?}, mean {:.2?}; built in: worst {:.2?}, mean {:.2?}", &worst[..3], &mean[..3], &worst[3..], &mean[3..]);
        assert!(worst[0] <= 1.5 && worst[1] <= 2.5 && worst[2] <= 2.5, "{worst:?}");
    }

    /// Experts in IQ4_NL and IQ4_XS against their weights multiplied out here, from slabs and from a file's bytes, which
    /// must give the slabs' bits.
    #[test]
    fn iq4_experts_are_the_weights_they_say() {
        let Ok(ctx) = pollster::block_on(Context::new()) else {
            eprintln!("SKIPPED iq4_experts_are_the_weights_they_say: no GPU. NOTHING was checked.");
            return;
        };
        let ctx = std::sync::Arc::new(ctx);
        let (d, ff, ne, k) = (256usize, 64usize, 4usize, 2usize);
        let c = Dims { d, ff, n_expert: ne, n_used: k, ..mini() };
        let kv: Vec<f64> = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113].map(f64::from).to_vec();
        let mut seed = 0x9E37_79B9u32;
        let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed };
        // Blocks and what they stand for: `n` weights, a scale of 2^-10 or 2^-11, and in IQ4_XS eight of six bits below it.
        let mut nl = |n: usize| {
            let (mut raw, mut w) = (Vec::new(), vec![0f64; n]);
            for b in w.chunks_exact_mut(32) {
                let e = 10 + (rnd() & 1) as i32;
                raw.extend((((15 - e) as u16) << 10).to_le_bytes());
                for j in 0..16 { let q = (rnd() >> 11) as u8; raw.push(q); b[j] = 2f64.powi(-e) * kv[(q & 15) as usize]; b[j + 16] = 2f64.powi(-e) * kv[(q >> 4) as usize]; }
            }
            (raw, w)
        };
        let (up_nl, up_nl_w) = nl(ne * 2 * ff * d);
        let (down, down_w) = nl(ne * d * ff);
        let (mut up_xs, mut up_xs_w) = (Vec::new(), vec![0f64; ne * 2 * ff * d]);
        for b in up_xs_w.chunks_exact_mut(256) {
            let six: Vec<u32> = (0..8).map(|_| (rnd() >> 9) & 63).collect();
            up_xs.extend((3u16 << 10).to_le_bytes()); // 2^-12
            up_xs.extend((six.iter().enumerate().fold(0u32, |a, (i, s)| a | (s >> 4) << (2 * i)) as u16).to_le_bytes());
            up_xs.extend(six.iter().enumerate().fold(0u32, |a, (i, s)| a | (s & 15) << (4 * i)).to_le_bytes());
            for (sub, s) in b.chunks_exact_mut(32).zip(&six) {
                let dl = 2f64.powi(-12) * (f64::from(*s) - 32.0);
                for j in 0..16 { let q = (rnd() >> 11) as u8; up_xs.push(q); sub[j] = dl * kv[(q & 15) as usize]; sub[j + 16] = dl * kv[(q >> 4) as usize]; }
            }
        }
        let x: Vec<f32> = (0..d).map(|i| (i as f32 * 0.7).sin() * 3.0).collect();
        let (sel, scale) = ([0.75f32, 0.25, 3.0, 1.0], [1.0f32, 0.5, 2.0, 1.5]);
        let (beta, lb) = (f64::from(c.situ_beta), f64::from(c.situ_linear_beta));
        let kernels = Kernels::new(&ctx, &c).unwrap();
        let (xb, selw, sc) = (weights(&ctx, &x), weights(&ctx, &sel), weights(&ctx, &scale));
        let down_slab = Iq4NlWeights::from_bytes(&ctx, &down, ne * d, ff);
        let (nl_slab, xs_slab) = (Iq4NlWeights::from_bytes(&ctx, &up_nl, ne * 2 * ff, d), Iq4XsWeights::from_bytes(&ctx, &up_xs, ne * 2 * ff, d));
        for (up, raw, w, form) in [(SlabRef::Iq4Nl(&nl_slab), &up_nl, &up_nl_w, 3), (SlabRef::Iq4Xs(&xs_slab), &up_xs, &up_xs_w, 4)] {
            let mut want = vec![0f64; d];
            for s in 0..k {
                let e = sel[k + s] as usize;
                let dot = |row: usize| (0..d).map(|i| w[(e * 2 * ff + row) * d + i] * f64::from(x[i])).sum::<f64>() * f64::from(scale[e]);
                let act: Vec<f64> = (0..ff).map(|o| { let (g, u) = (dot(o), dot(ff + o)); (g / beta).tanh() * beta / (1.0 + (-g).exp()) * (u / lb).tanh() * lb }).collect();
                for (o, t) in want.iter_mut().enumerate() { *t += f64::from(sel[s]) * (0..ff).map(|i| down_w[(e * d + o) * ff + i] * act[i]).sum::<f64>(); }
            }
            let (act, out) = (work(&ctx, k * ff), work(&ctx, d));
            kernels.slab_go(&ctx, &kernels.situ(&ctx, up, &xb, &selw, &sc, &act), 1);
            kernels.slab_go(&ctx, &kernels.down(&ctx, SlabRef::Iq4Nl(&down_slab), &act, &selw, &out), 1);
            let got = read(&ctx, &out, d);
            let most = want.iter().fold(0f64, |m, v| m.max(v.abs()));
            let worst = got.iter().zip(&want).fold(0f64, |m, (a, b)| m.max((f64::from(*a) - b).abs()));
            println!("form {form}: largest {most:.3}, worst difference {worst:.1e}");
            assert!(most > 0.1 && worst < 3e-6 * most, "form {form}: {worst:e} of {most}");

            // The same from the file: each expert a span that starts one word in.
            let mut forms = [false; FILE_FORMS.len()]; forms[form] = true;
            let fk = FileKernels::new(&ctx, &c, forms);
            let span = |raw: &[u8], e: usize| {
                let one = raw.len() / ne;
                let mut b = vec![0xA5u8; 4]; b.extend(&raw[e * one..(e + 1) * one]);
                let words: Vec<f32> = b.chunks_exact(4).map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
                (std::sync::Arc::new(weights(&ctx, &words)), 4u32)
            };
            let spans: Vec<ExpertSpans> = (0..k).map(|s| { let e = sel[k + s] as usize; [span(raw, e), span(&down, e)] }).collect();
            let (act, out) = (work(&ctx, k * ff), work(&ctx, d));
            fk.row(&ctx, &c, form, 0, &spans, &xb, &sc, &selw, &act, &out, &[uniform(&ctx, &[0; 12]), uniform(&ctx, &[0; 12])]);
            assert!(read(&ctx, &out, d).iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "form {form}: from the file it is another sum");
        }
    }

    /// The kernels for experts in the file have no slab to read (that they read the file right is
    /// `scripts/inkling2_file_check.sh`'s to say).
    #[test]
    fn the_file_kernels_have_no_slab() {
        let d = mini();
        for (label, src) in (0..FILE_FORMS.len()).flat_map(|i| FileKernels::row_sources(&d, i)).chain(FileKernels::tiled_sources(&d)) {
            assert!(!src.contains("aux[") && !src.contains(" aux:"), "{label} still reads a slab's scales");
            assert!(!src.contains("* 8u +") && !src.contains("* 40u") && !src.contains("codes[bi"), "{label} still reads a slab's codes");
        }
    }

    #[test]
    fn picks_are_grouped_as_the_kernel_groups_them() {
        let ids = [5, 2, 5, 9, 2, 5, 5, 5, 5, 5, 5, 5, 5];
        let (order, tiles, experts) = group_picks(&ids);
        assert_eq!(order, [1, 4, 0, 2, 5, 6, 7, 8, 9, 10, 11, 12, 3]);
        assert_eq!(tiles, [[2, 2, 0, 0], [5, 8, 2, 0], [5, 2, 10, 0], [9, 1, 12, 0]]);
        assert_eq!(experts, [(2, 0, 1), (5, 1, 2), (9, 3, 1)]);
    }

    #[test]
    fn every_kernel_validates_without_a_gpu() {
        let d = mini();
        d.check().unwrap();
        let mut all = Kernels::sources(&d);
        for form in 0..FILE_FORMS.len() { all.extend(FileKernels::row_sources(&d, form)); }
        all.extend(FileKernels::tiled_sources(&d));
        for (rows, cols) in [(d.proj_rows(), d.d), (d.d, d.n_head * d.head_dim), (200_058, d.d)] {
            for flat in [false, true] { all.push(("ink2.q8", q8_source(rows, cols, flat))); }
        }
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
