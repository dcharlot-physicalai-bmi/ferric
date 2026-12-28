//! **Inkling 2's forward pass on the device**: every layer visit as a dozen dispatches of
//! `ferric_tensor::dtype::ink2`, nothing read back but what the caller asked for. A child of
//! `inkling2`, whose host path is the reference this was checked against.
//!
//! One pass carries at most [`ROWS`] rows; a longer prompt goes through in pieces, which changes no
//! bit of the result (the kernels' sums do not depend on how rows are grouped). The working buffers
//! belong to the model and are shared by every sequence, so passes are serialized by a lock; the K/V
//! rows and the convolution histories belong to the [`super::Cache`].
//!
//! ```text
//! per visit:  mix-in  [ctrl q,k,v]  proj  (taps)  kv  att  wo  fin  [ctrl ffn]  router  pick  situ  down  fout
//!             ([..]: only on the loop's later passes, whose messages are all mixed when the pass begins;
//!             (..): only on full-attention layers)
//! ```
use super::file::FileExperts;
use super::{prof_add, Cache, Cfg, Inkling2, Layer, LoopLayer, Routes, P_ENCODE, P_HOST_EXPERTS, P_WAIT};
use ferric_core::Context;
use ferric_tensor::dtype::ink2::{self, BindGroup, Buffer, Dims, Kernels, Mix, Q8Mul, SlabRef, Step, FULL, NONE, WINDOW};
use ferric_tensor::dtype::Nvfp4Weights;
use ferric_tensor::{Iq4NlWeights, Iq4XsWeights, Q5_KWeights, Q8_0Weights, QMatrix, Tensor};
use std::sync::{Arc, Mutex};

/// The most rows one pass carries. The window layers' K/V rows must hold a window and one pass.
const ROWS: usize = 256;
/// Rows from which the experts are computed for rows gathered by expert: below it hardly any two rows share one.
const GROUP_FROM: usize = 16;
/// Rows apart the messages of a pass's visits are kept when all are mixed at once: the most rows for which they are.
const MSG_ROWS: usize = 16;
/// Runs of a stage per measurement (`FERRIC_INKLING2_PROF=2`), for a step of a few rows and for a long one.
const PROF_REPEAT: [usize; 2] = [64, 4];
/// Rows of logits computed and read at a time (a row is 0.8 MB).
const HEAD_ROWS: usize = 32;

/// All experts of one layer as two slabs, expert-major, in the block formats the file uses for them.
struct Experts {
    gate_up: Slab,
    down: Slab,
    /// `[n_expert]`, the gate|up scale. The down scale is folded into the routing weights.
    scale: Buffer,
}
enum Slab { Nvfp4(Nvfp4Weights), Q5K(Q5_KWeights), Q8(Q8_0Weights), Iq4Nl(Iq4NlWeights), Iq4Xs(Iq4XsWeights) }
impl Slab {
    fn as_ref(&self) -> SlabRef<'_> {
        match self {
            Slab::Nvfp4(w) => SlabRef::Nvfp4(w), Slab::Q5K(w) => SlabRef::Q5K(w), Slab::Q8(w) => SlabRef::Q8(w),
            Slab::Iq4Nl(w) => SlabRef::Iq4Nl(w), Slab::Iq4Xs(w) => SlabRef::Iq4Xs(w),
        }
    }
}

impl Experts {
    /// The slabs for raw expert blocks of these ggml types, or `None` when a type has no slab kernel
    /// or a slab's largest buffer does not fit one binding (the kernels bind one buffer per slab).
    #[allow(clippy::too_many_arguments)]
    fn build(ctx: &Arc<Context>, gate_up: &[u8], gate_up_ty: u32, down: &[u8], down_ty: u32, scale: &[f32],
             (n_expert, ff, d): (usize, usize, usize)) -> Option<Experts> {
        // (bytes per block, bytes of it in the largest device buffer)
        let codes = |ty: u32| match ty { 40 => Some((36, 32)), 13 => Some((176, 160)), 8 => Some((34, 32)), 20 => Some((18, 16)), 23 => Some((136, 128)), _ => None };
        let fits = |raw: &[u8], ty: u32| codes(ty).is_some_and(|(blk, big)| ((raw.len() / blk * big) as u64) < ctx.max_binding);
        if !fits(gate_up, gate_up_ty) || !fits(down, down_ty) { return None; }
        let gate_up = match gate_up_ty {
            40 => Slab::Nvfp4(Nvfp4Weights::from_bytes(ctx, gate_up, n_expert * 2 * ff, d)),
            13 if d.is_multiple_of(256) => Slab::Q5K(Q5_KWeights::from_bytes(ctx, gate_up, n_expert * 2 * ff, d)),
            8 => Slab::Q8(Q8_0Weights::from_bytes(ctx, gate_up, n_expert * 2 * ff, d)),
            20 => Slab::Iq4Nl(Iq4NlWeights::from_bytes(ctx, gate_up, n_expert * 2 * ff, d)),
            23 if d.is_multiple_of(256) => Slab::Iq4Xs(Iq4XsWeights::from_bytes(ctx, gate_up, n_expert * 2 * ff, d)),
            _ => return None,
        };
        let down = match down_ty {
            40 => Slab::Nvfp4(Nvfp4Weights::from_bytes(ctx, down, n_expert * d, ff)),
            8 => Slab::Q8(Q8_0Weights::from_bytes(ctx, down, n_expert * d, ff)),
            20 => Slab::Iq4Nl(Iq4NlWeights::from_bytes(ctx, down, n_expert * d, ff)),
            _ => return None,
        };
        Some(Experts { gate_up, down, scale: ink2::weights(ctx, scale) })
    }
}

/// One physical layer's weights.
pub(super) struct DevLayer {
    /// `q | rel | gate | k | v` stacked on the output side when the five are Q8_0, else the five apart
    /// (then multiplied by the generic packed kernels).
    proj: Vec<QMatrix>,
    wo: QMatrix,
    /// `None`: this layer's experts are in the file, or run on the host.
    experts: Option<Experts>,
    filed: Option<FileExperts>,
}

impl DevLayer {
    /// `stay`: the experts are left in the file, and `gate_up` and `down` hold no bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn load(ctx: &Arc<Context>, g: &impl super::GgufSource, il: usize, stay: bool, generic: bool, gate_up: (&[u8], u32, &[f32]), down: (&[u8], u32),
                shape: (usize, usize, usize)) -> Result<DevLayer, String> {
        let filed = if stay { Some(FileExperts::open(ctx, g, il, gate_up.2, shape)?) } else { None };
        use crate::qwen35::{qm, qm_cat};
        let b = |s: &str| format!("blk.{il}.{s}");
        let names = [b("attn_q.weight"), b("attn_rel.weight"), b("attn_gate.weight"), b("attn_k.weight"), b("attn_v.weight")];
        let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
        let proj = match qm_cat(ctx, g, &refs) {
            Ok(m) if ink2::is_q8(&m) && !generic => vec![m],
            _ => names.iter().map(|n| qm(ctx, g, n)).collect::<Result<_, _>>()?,
        };
        Ok(DevLayer {
            proj, wo: if generic { qm(ctx, g, &b("attn_output.weight"))? } else { qm_cat(ctx, g, &[&b("attn_output.weight")])? },
            experts: if filed.is_some() { None } else { Experts::build(ctx, gate_up.0, gate_up.1, down.0, down.1, gate_up.2, shape) },
            filed,
        })
    }
    pub fn has_experts(&self) -> bool { self.experts.is_some() || self.filed.is_some() }
}

/// A multiply by a packed matrix: this module's Q8_0 kernel, or the generic one into the same buffer.
enum Mul { Q8(Q8Mul), Generic }

/// One layer visit's dispatches over the model's own buffers. What touches a sequence's state is bound
/// in its cache ([`DevSlot`]).
struct Visit {
    /// The physical layer, the cache slot, and the visit's place in the order visits run.
    ip: usize, il: usize, kind: usize,
    /// The visit's messages: of the whole pass at once (on its first visit, with how many visits), or this one's.
    msg: Option<(Option<(BindGroup, usize)>, BindGroup)>,
    mix_in: BindGroup,
    /// Reading its messages from the whole pass's, or from its own.
    ctrl_in: Option<[Ctrl; 2]>,
    /// Inputs the projections read: one for all of them, or one each for Q, K and V.
    n_in: usize,
    proj: Mul,
    taps: Option<BindGroup>,
    wo: Mul,
    fin_par: Buffer,
    ctrl_ffn: Option<[Ctrl; 2]>,
    router: BindGroup, pick: BindGroup,
    experts: Option<(ink2::Slab, ink2::Slab)>,
    /// The same for rows gathered by expert.
    grouped: Option<(BindGroup, BindGroup)>,
    /// The stream this visit reads and the one it writes.
    from: Stream, to: Stream,
}

/// The three dispatches of a set of loop controllers.
struct Ctrl { low: BindGroup, mix: BindGroup, norm: BindGroup, n: usize }
impl Ctrl {
    fn go(&self, ctx: &Context, k: &Kernels, t: usize) {
        k.ctrl_low.go(ctx, &self.low, (k.dims.gate_rank, self.n, t));
        k.ctrl_mix.go(ctx, &self.mix, (k.dims.d.div_ceil(64), self.n, t));
        k.norm.go(ctx, &self.norm, (self.n, t, 1));
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stream { A, B, Prelude, Bank0, Bank1 }

/// The buffers a pass works in, sized for [`ROWS`] rows.
pub(super) struct Work {
    streams: [Buffer; 5],
    /// Normalized block inputs, `[T][n_state][d]`.
    states: Buffer,
    msg: Buffer,
    /// Mixed inputs before the controllers; attention inputs `[T][3][d]`.
    mixed: Buffer, ain: Buffer,
    pj: Buffer, taps: Buffer, part: Buffer, att: Buffer, ao: Buffer,
    /// The stream after attention; the expert input before and after the controller.
    finp: Buffer, fmix: Buffer, pub fx: Buffer,
    low: Buffer, router: Buffer, pub selw: Buffer, scores: Buffer, forced: Buffer, route_par: Buffer,
    pub act: Buffer, pub moe: Buffer,
    /// Picks gathered by expert, and the expert outputs before they are weighed: `[T][k][d]`.
    pub order: Buffer, pub tiles: Buffer, pub each: Buffer,
    hidden: Buffer, logits: Buffer,
    /// `[rows, first row]` for the multiplies: of the pass, and of the head.
    rows: Buffer, head_rows: Buffer,
}

impl Work {
    fn new(ctx: &Context, c: &Dims, n_vocab: usize) -> Work {
        let w = |per_row: usize| ink2::work(ctx, ROWS * per_row);
        Work {
            streams: [w(c.d), w(c.d), w(c.d), w(c.d), w(c.d)],
            states: w(c.n_state * c.d), msg: w(4 * c.d), mixed: w(3 * c.d), ain: w(3 * c.d),
            pj: w(c.proj_rows()), taps: w(c.tap_rows()), part: w(c.n_head * c.att_part()), att: w(c.n_head * c.head_dim), ao: w(c.d),
            finp: w(c.d), fmix: w(c.d), fx: w(c.d),
            low: w(4 * c.gate_rank), router: w(c.n_expert), selw: w(2 * c.n_used), scores: w(c.n_expert), forced: w(c.n_used), route_par: ink2::uniform(ctx, &[0; 4]),
            act: w(c.n_used * c.ff), moe: w(c.d),
            order: w(c.n_used), tiles: w(4 * c.n_used), each: w(c.n_used * c.d), hidden: w(c.d), logits: ink2::work(ctx, HEAD_ROWS * n_vocab),
            rows: ink2::uniform(ctx, &[0; 4]), head_rows: ink2::uniform(ctx, &[0; 4]),
        }
    }
    fn stream(&self, s: Stream) -> &Buffer { &self.streams[s as usize] }
}

/// One cache slot: a layer visit's K/V rows and its convolutions' histories (the one a pass reads and
/// the one it writes, swapped after every pass), with the dispatches that touch them.
struct DevSlot { k: Buffer, v: Buffer, hist: [Buffer; 2], bound: [Option<SlotBound>; 2] }
struct SlotBound { kv: BindGroup, att: BindGroup, join: BindGroup, fin: BindGroup, fout: BindGroup }

/// The device half of a sequence's cache.
pub(super) struct DevCache {
    model: u64,
    /// The first position fed. Row of position p in a K/V buffer: `(p - base) % capacity`.
    base: usize,
    /// Rows of the window layers' and the full layers' K/V buffers.
    cap: [usize; 2],
    flip: usize,
    step: Buffer,
    slots: Vec<DevSlot>,
    kd: usize,
}
impl DevCache {
    pub fn kv_bytes(&self, kinds: impl Fn(usize) -> usize) -> usize {
        (0..self.slots.len()).map(|il| self.cap[kinds(il)] * self.kd * 8).sum()
    }
}

/// What a caller wants of the rows it fed.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Want { Hidden, Logits, LastLogits }

/// The device half of the model.
pub(super) struct Dev {
    ctx: Arc<Context>,
    id: u64,
    k: Kernels,
    /// For the layers whose experts are in the file.
    fk: Option<ink2::FileKernels>,
    layers: Vec<DevLayer>,
    /// Per physical layer: every vector of it (see `Dims::offsets`).
    statics: Vec<Buffer>,
    visits: Vec<Visit>,
    /// Gathering a pass's picks by expert, and weighing what the experts then give.
    group: BindGroup, sum: BindGroup,
    /// The final mix over (blocks, stream) into `hidden`.
    out_mix: BindGroup,
    head: QMatrix,
    head_mul: Option<Q8Mul>,
    cap: Option<BindGroup>,
    n_vocab: usize,
    /// The window length the attention uses (`FERRIC_INKLING2_KEEP_ALL=1` keeps more rows, not more reach).
    keep_all: bool,
    w: Mutex<Work>,
    /// Device time by stage, under `FERRIC_INKLING2_PROF=2`.
    stages: Option<Mutex<std::collections::BTreeMap<&'static str, (u64, f64)>>>,
    /// The pass being measured has many rows.
    long: std::sync::atomic::AtomicBool,
}

fn pow2(n: usize) -> usize { n.next_power_of_two() }

impl Dev {
    #[allow(clippy::too_many_arguments)]
    pub fn build(ctx: &Arc<Context>, cfg: &Cfg, layers: &[Layer], loops: &[LoopLayer], dev_layers: Vec<DevLayer>, head: QMatrix,
                 out_query: &[f32], out_norm: &[f32], keep_all: bool) -> Result<Dev, String> {
        let c = cfg;
        let (nh, nkv) = (layers[0].n_head, layers[0].n_head_kv);
        if layers.iter().any(|l| l.n_head != nh || l.n_head_kv != nkv) {
            return Err("head counts differ between layers".into());
        }
        let pushes = |a: usize, b: usize| (a..b).filter(|ip| ip % c.block_size == 0).count();
        let (n_pre, n_core, n_coda) = (pushes(0, c.loop_start), pushes(c.loop_start, c.loop_end), pushes(c.loop_end, c.n_layer));
        let dims = Dims {
            rows: ROWS, d: c.d, head_dim: c.head_dim, n_head: nh, n_head_kv: nkv, n_rel: c.n_rel, conv: c.conv_l,
            gate_rank: c.gate_rank, n_expert: c.n_expert, n_used: c.n_expert_used, ff: c.expert_ff,
            n_state: n_pre + 2 * n_core + n_coda,
            // Three queries of a full layer (or one of a window layer) over the blocks before it and the stream;
            // four message queries over the bank and the last pass's output.
            n_score: (0..c.n_layer).map(|ip| {
                let blocks = if ip < c.loop_end { pushes(0, ip) } else { n_pre + n_core + pushes(c.loop_end, ip) };
                if layers[ip].swa { blocks + 2 } else { (3 * (blocks + 1)).max(blocks + 2) }
            }).max().unwrap_or(1).max(4 * n_core),
            n_swa: c.n_swa, extent: [c.n_swa, c.rel_extent], eps: c.eps, qk_clip: c.qk_clip,
            rel_clip: c.rel_clip, log_scale_floor: c.log_scale_floor, log_scale_alpha: c.log_scale_alpha, situ_beta: c.situ_beta,
            situ_linear_beta: c.situ_linear_beta, expert_weights_scale: c.expert_weights_scale, softcap: c.softcap,
        };
        let k = Kernels::new(ctx, &dims)?;
        let forms = std::array::from_fn(|f| dev_layers.iter().any(|l| l.filed.as_ref().is_some_and(|e| e.form == f)));
        let fk = forms.contains(&true).then(|| ink2::FileKernels::new(ctx, &dims, forms));
        let o = dims.offsets();
        let w = Work::new(ctx, &dims, c.n_vocab);

        let tap_major = |v: &[f32]| -> Vec<f32> {
            let ch = v.len() / c.conv_l;
            (0..c.conv_l).flat_map(|t| (0..ch).map(move |i| v[i * c.conv_l + t])).collect()
        };
        let statics: Vec<Buffer> = layers.iter().zip(&dev_layers).map(|(l, dl)| {
            let mut s = vec![0f32; o.rel_bias + l.extent * c.n_rel];
            let mut put = |at: usize, v: &[f32]| s[at..at + v.len()].copy_from_slice(v);
            if let Some(q) = &l.attn_res_query { put(o.attn_query, q); }
            for j in 0..3 {
                let n = match (&l.attn_norm, &l.qkv_norm) { (Some(n), _) => n, (None, Some(ns)) => &ns[j], _ => unreachable!("a layer has input norms") };
                put(o.attn_norm + j * c.d, n);
            }
            put(o.ffn_query, &l.ffn_res_query);
            put(o.ffn_norm, &l.ffn_norm);
            put(o.post_conv, &tap_major(&l.post_conv));
            put(o.ffn_conv, &tap_major(&l.ffn_conv));
            put(o.k_conv, &tap_major(&l.k_conv));
            put(o.v_conv, &tap_major(&l.v_conv));
            put(o.q_clip, &l.q_clip);
            put(o.rel_clip, &l.rel_clip);
            if let Some(b) = &l.sel_bias { put(o.sel_bias, b); }
            // The host applies its own down scale, so its routing weights must come without it.
            if dl.has_experts() { put(o.down_scale, &l.experts.down_scale); } else { put(o.down_scale, &vec![1.0; c.n_expert]); }
            put(o.sink, &l.sink.w);
            put(o.rel_bias, &l.rel_bias);
            ink2::weights(ctx, &s)
        }).collect();

        let tap_w: Vec<Option<Buffer>> = layers.iter().map(|l| l.conv_proj.as_ref().map(|(k, v)| ink2::weights(ctx, &[&k.w[..], &v.w[..]].concat()))).collect();
        let router_w: Vec<Buffer> = layers.iter().map(|l| ink2::weights(ctx, &l.router.w)).collect();
        let loop_w: Vec<Buffer> = loops.iter().map(|l| {
            let mut v = Vec::with_capacity(4 * dims.ctrl_len());
            for j in 0..4 { v.extend_from_slice(&l.down[j].w); v.extend_from_slice(&l.gain[j].w); v.extend_from_slice(&l.forget[j].w); }
            ink2::weights(ctx, &v)
        }).collect();
        let msg_q = ink2::weights(ctx, &loops.iter().flat_map(|l| l.msg_query.iter().copied()).collect::<Vec<_>>());
        ctx.flush();

        // The visits in the order they run, with the block slots each one mixes.
        let mut order: Vec<(usize, usize, Option<usize>)> = (0..c.loop_start).map(|il| (il, il, None)).collect();
        let core = c.loop_end - c.loop_start;
        for pass in 0..c.n_pass {
            for j in 0..core {
                let il = if pass == 0 { c.loop_start + j } else { c.n_layer + (pass - 1) * core + j };
                order.push((c.loop_start + j, il, Some(pass)));
            }
        }
        order.extend((c.loop_end..c.n_layer).map(|il| (il, il, None)));

        let bank_of = |pass: usize| if pass.is_multiple_of(2) { Stream::Bank0 } else { Stream::Bank1 };
        let core_slot = |pass: usize, j: usize| (n_pre + (pass % 2) * n_core + j) as u32;
        let mut visits = Vec::with_capacity(order.len());
        let mut blocks: Vec<u32> = Vec::new();
        let mut at = Stream::A;
        for (vi, &(ip, il, pass)) in order.iter().enumerate() {
            let l = &layers[ip];
            let dl = &dev_layers[ip];
            let later = pass.filter(|p| *p > 0);
            if later.is_some() && ip == c.loop_start { blocks.truncate(n_pre); at = Stream::Prelude; }
            let from = at;
            let next_pass_or_coda = pass.is_some() && ip + 1 == c.loop_end;
            let to = if ip + 1 == c.loop_start && pass.is_none() { Stream::Prelude }
                     else if next_pass_or_coda { bank_of(pass.expect("a core visit")) }
                     else if from == Stream::A { Stream::B } else { Stream::A };
            let kind = if l.swa { WINDOW } else { FULL };
            let s = &statics[ip];
            let n_in = if l.swa { 1 } else { 3 };
            let push = ip.is_multiple_of(c.block_size).then(|| match pass {
                None if ip < c.loop_start => (ip / c.block_size) as u32,
                None => (n_pre + 2 * n_core + (ip - c.loop_end) / c.block_size) as u32,
                Some(p) => core_slot(p, (ip - c.loop_start) / c.block_size),
            });
            let lw = later.map(|_| &loop_w[ip - c.loop_start]);

            let msg = later.map(|p| {
                let bank: Vec<u32> = (1..n_core).map(|j| core_slot(p - 1, j)).collect();
                let par = Mix { blocks: bank, n_query: 4, query: 0, weight: None, store: None, raw: false, stride: 4, residual: MSG_ROWS as u32 };
                let bind = |par: &Mix| k.msg.bind(ctx, &[&w.states, &msg_q, &w.msg, &ink2::uniform(ctx, &par.words()), w.stream(bank_of(p - 1))]);
                (((ip == c.loop_start) && core * MSG_ROWS <= ROWS).then(|| (bind(&par), core)), bind(&Mix { query: (ip - c.loop_start) * 4 * c.d, ..par.clone() }))
            });
            let raw = l.attn_res_query.is_none();
            let par = Mix { blocks: if raw { Vec::new() } else { blocks.clone() }, n_query: n_in, query: o.attn_query,
                            weight: if later.is_some() { None } else { Some(o.attn_norm) }, store: push, raw, stride: 3, residual: 0 };
            let mix_in = k.mix.bind(ctx, &[&w.states, s, if later.is_some() { &w.mixed } else { &w.ain }, &ink2::uniform(ctx, &par.words()), w.stream(from)]);
            let ctrl = |lw: &Buffer, x: &Buffer, out: &Buffer, n: usize, par: [u32; 5]| [(ip - c.loop_start) * MSG_ROWS, 0].map(|msg0| {
                let par = ink2::uniform(ctx, &[par[0], par[1], par[2], par[3], par[4], msg0 as u32, 0, 0]);
                Ctrl { low: k.ctrl_low.bind(ctx, &[x, &w.msg, lw, &w.low, &par]), mix: k.ctrl_mix.bind(ctx, &[x, &w.msg, lw, &w.low, out, &par]),
                       norm: k.norm.bind(ctx, &[out, s, &par]), n }
            });
            let ctrl_in = lw.map(|lw| ctrl(lw, &w.mixed, &w.ain, 3, [0, n_in as u32, 3, 3, (o.attn_norm / 4) as u32]));
            let n_in = if later.is_some() { 3 } else { n_in };

            let kd = dims.kd();
            let qrg = dims.proj_rows() - 2 * kd;
            let split = if n_in == 1 { [NONE as usize, NONE as usize] } else { [qrg, qrg + kd] };
            let proj = match dl.proj.as_slice() {
                [m] => Mul::Q8(k.q8(ctx, m, &w.ain, &w.pj, &w.rows, 3, split)),
                _ => Mul::Generic,
            };
            let taps = tap_w[ip].as_ref().map(|tw| k.dense.bind(ctx, &[&w.ain, tw, &w.taps, &ink2::uniform(ctx, &[dims.tap_rows() as u32, 3, n_in as u32, 0])]));
            let wo = if dl.proj.len() == 1 && ink2::is_q8(&dl.wo) { Mul::Q8(k.q8(ctx, &dl.wo, &w.att, &w.ao, &w.rows, 1, [NONE as usize, NONE as usize])) } else { Mul::Generic };

            if let Some(b) = push { blocks.push(b); }
            let fin = Mix { blocks: blocks.clone(), n_query: 1, query: o.ffn_query, weight: if later.is_some() { None } else { Some(o.ffn_norm) },
                            store: None, raw: false, stride: 1, residual: push.is_none() as u32 };
            let ctrl_ffn = lw.map(|lw| ctrl(lw, &w.fmix, &w.fx, 1, [3, 1, 1, 1, (o.ffn_norm / 4) as u32]));
            let router = k.dense.bind(ctx, &[&w.fx, &router_w[ip], &w.router, &ink2::uniform(ctx, &[c.n_expert as u32, 1, 1, 0])]);
            let pick = k.pick.bind(ctx, &[&w.router, s, &w.selw, &w.scores, &w.forced, &w.route_par]);
            let experts = dl.experts.as_ref().map(|e| (k.situ(ctx, e.gate_up.as_ref(), &w.fx, &w.selw, &e.scale, &w.act),
                                                       k.down(ctx, e.down.as_ref(), &w.act, &w.selw, &w.moe)));
            let grouped = dl.experts.as_ref().and_then(|e| k.grouped(ctx, e.gate_up.as_ref(), e.down.as_ref(), &w.fx, &e.scale, &w.act, &w.each, &w.order, &w.tiles));
            debug_assert_eq!(vi, visits.len());
            visits.push(Visit { ip, il, kind, msg, mix_in, ctrl_in, n_in, proj, taps, wo,
                                fin_par: ink2::uniform(ctx, &fin.words()), ctrl_ffn, router, pick, experts, grouped, from, to });
            at = to;
        }
        let out_static = ink2::weights(ctx, &[out_query, out_norm].concat());
        let par = Mix { blocks: blocks.clone(), n_query: 1, query: 0, weight: Some(c.d), store: None, raw: false, stride: 1, residual: 0 };
        let out_mix = k.mix.bind(ctx, &[&w.states, &out_static, &w.hidden, &ink2::uniform(ctx, &par.words()), w.stream(at)]);
        let head_mul = ink2::is_q8(&head).then(|| k.q8(ctx, &head, &w.hidden, &w.logits, &w.head_rows, 1, [NONE as usize, NONE as usize]));
        let cap = (c.softcap != 0.0).then(|| k.cap(ctx, &w.logits));
        let group = k.group.bind(ctx, &[&w.selw, &w.order, &w.tiles, &w.rows]);
        let sum = k.sum.bind(ctx, &[&w.each, &w.selw, &w.moe]);
        static IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Ok(Dev {
            ctx: ctx.clone(), id: IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed), k, fk, layers: dev_layers, statics, visits, group, sum, out_mix,
            head, head_mul, cap, n_vocab: c.n_vocab, keep_all, w: Mutex::new(w),
            stages: std::env::var("FERRIC_INKLING2_PROF").is_ok_and(|v| v == "2").then(Default::default),
            long: false.into(),
        })
    }

    // ---- caches ------------------------------------------------------------------------------

    /// Make `cache` ready for `n` more rows: buffers, room in the K/V rows, bind groups for this pass.
    fn prepare(&self, c: &Cfg, w: &Work, cache: &mut Cache, n: usize) {
        let dims = &self.k.dims;
        let kd = dims.kd();
        let kinds: Vec<usize> = { let mut v = vec![WINDOW; self.visits.len()]; for x in &self.visits { v[x.il] = x.kind; } v };
        if cache.dev.as_ref().is_none_or(|d| d.model != self.id) {
            let hist = || ink2::work(&self.ctx, (dims.conv - 1) * dims.conv_channels());
            cache.dev = Some(DevCache {
                model: self.id, base: cache.pos, cap: [0, 0], flip: 0, step: ink2::uniform(&self.ctx, &[0; 8]), kd,
                slots: (0..c.n_slot).map(|_| DevSlot { k: ink2::work(&self.ctx, 0), v: ink2::work(&self.ctx, 0),
                                                       hist: [hist(), hist()], bound: [None, None] }).collect(),
            });
        }
        let d = cache.dev.as_mut().expect("just made");
        let live = cache.pos - d.base;
        let reach = pow2(c.n_swa + ROWS - 1);
        let want = [pow2((live + n).max(ROWS)), pow2((live + n).max(ROWS))];
        let want = [if self.keep_all { want[0] } else { want[0].min(reach) }, want[1]];
        for kind in [WINDOW, FULL] {
            if want[kind] <= d.cap[kind] { continue; }
            // A buffer only grows while nothing has wrapped yet, so its rows keep their places.
            let keep = live.min(d.cap[kind]);
            for (slot, _) in d.slots.iter_mut().zip(&kinds).filter(|(_, k)| **k == kind) {
                let (k, v) = (ink2::work(&self.ctx, want[kind] * kd), ink2::work(&self.ctx, want[kind] * kd));
                if keep > 0 {
                    ink2::copy(&self.ctx, &slot.k, &k, keep * kd);
                    ink2::copy(&self.ctx, &slot.v, &v, keep * kd);
                }
                (slot.k, slot.v) = (k, v);
                #[cfg(not(target_arch = "wasm32"))]
                ferric_tensor::bound::moved(d.cap[kind] * kd * 8, want[kind] * kd * 8);
                slot.bound = [None, None];
            }
            d.cap[kind] = want[kind];
        }
        let flip = d.flip;
        for v in &self.visits {
            let slot = &mut d.slots[v.il];
            if slot.bound[flip].is_some() { continue; }
            let (old, fresh, s) = (&slot.hist[flip], &slot.hist[1 - flip], &self.statics[v.ip]);
            let fx = if v.ctrl_ffn.is_some() { &w.fmix } else { &w.fx };
            let k = &self.k;
            slot.bound[flip] = Some(SlotBound {
                kv: k.kv[v.kind].bind(&self.ctx, &[&w.pj, &w.taps, s, old, fresh, &slot.k, &slot.v, &d.step]),
                att: k.att[v.kind].bind(&self.ctx, &[&w.pj, &w.ain, s, &slot.k, &slot.v, &w.att, &w.part, &d.step]),
                join: k.att_join[v.kind].bind(&self.ctx, &[&w.pj, &w.part, &w.att, &d.step]),
                fin: k.fin.bind(&self.ctx, &[&w.states, s, fx, &v.fin_par, &w.finp, &w.ao, w.stream(v.from), old, fresh, &d.step]),
                fout: k.fout.bind(&self.ctx, &[s, &w.moe, &w.finp, old, fresh, w.stream(v.to), &d.step]),
            });
        }
    }

    // ---- the pass ----------------------------------------------------------------------------

    /// Run one stage. With `FERRIC_INKLING2_PROF=2`: alone and waited for, [`PROF_REPEAT`] times over in one
    /// submission, so that the round trip is a small part of what is measured. A stage reads nothing it
    /// writes, so running it again writes the same.
    fn stage(&self, name: &'static str, f: impl Fn()) {
        let Some(st) = &self.stages else { return f() };
        ink2::submit(&self.ctx);
        ferric_tensor::device_sync(&self.ctx);
        let t = std::time::Instant::now();
        let n = PROF_REPEAT[self.long.load(std::sync::atomic::Ordering::Relaxed) as usize];
        for _ in 0..n { f(); }
        ink2::submit(&self.ctx);
        ferric_tensor::device_sync(&self.ctx);
        let mut m = st.lock().expect("stages");
        let e = m.entry(name).or_insert((0, 0.0));
        *e = (e.0 + 1, e.1 + t.elapsed().as_secs_f64() / n as f64);
    }

    /// The stage times since the last call: (name, runs, seconds), under `FERRIC_INKLING2_PROF=2`.
    pub fn take_stages(&self) -> Vec<(&'static str, u64, f64)> {
        self.stages.as_ref().map_or_else(Vec::new, |s| std::mem::take(&mut *s.lock().expect("stages")).into_iter().map(|(k, v)| (k, v.0, v.1)).collect())
    }

    /// `x [T][stride][in] -> out [T][sum of rows]` with the generic packed kernels: the way of a file
    /// whose projections are not all Q8_0. Matrix j reads vector `which[j]` of a row.
    fn generic(&self, ms: &[QMatrix], which: &[usize], x: &Buffer, stride: usize, out: &Buffer, t: usize) {
        let (ctx, inn) = (&self.ctx, ms[0].cols());
        let xt = Tensor::from_arc(ctx, Arc::new(x.clone()), &[t, stride, inn]);
        let mut acc: Option<Tensor> = None;
        for (m, j) in ms.iter().zip(which) {
            let y = xt.narrow(1, *j, 1).contiguous().reshape(&[t, inn]).matmul_q(m);
            acc = Some(match acc { None => y, Some(p) => p.cat(&y, 1) });
        }
        let y = acc.expect("at least one matrix");
        ink2::copy(ctx, y.buffer(), out, y.numel());
    }

    /// One pass over the rows already in stream A: `lens[j]` consecutive rows through `caches[j]`.
    fn pass(&self, m: &Inkling2, w: &Work, lens: &[usize], caches: &mut [&mut Cache]) {
        let (c, ctx, k) = (&m.cfg, &self.ctx, &self.k);
        let dims = &k.dims;
        let t: usize = lens.iter().sum();
        debug_assert!(t <= ROWS && lens.len() == caches.len());
        let t_enc = std::time::Instant::now();
        let mut r0 = 0;
        for (n, cache) in lens.iter().zip(caches.iter_mut()) {
            self.prepare(c, w, cache, *n);
            let d = cache.dev.as_ref().expect("prepared");
            let step = Step { pos0: cache.pos as u32, n: *n as u32, r0: r0 as u32, base: d.base as u32,
                              mask_w: (d.cap[WINDOW] - 1) as u32, mask_f: (d.cap[FULL] - 1) as u32, window: c.n_swa as u32 };
            ink2::set_uniform(ctx, &d.step, &step.words());
            r0 += n;
        }
        ink2::set_uniform(ctx, &w.rows, &[t as u32, 0, 0, 0]);
        // Routing is recorded and imposed by position, which only names a row while one sequence runs.
        let routes = m.routes.as_ref().filter(|_| caches.len() == 1);
        ink2::set_uniform(ctx, &w.route_par, &[routes.is_some_and(|r| r.imposing()) as u32, 0, 0, 0]);
        // Submissions: often enough that the device is never waiting for the host to finish encoding.
        let every = if t > 32 { 1 } else { 6 };
        // Shares the longest-reaching query's keys are cut into, per sequence and layer kind.
        let shares: Vec<[usize; 2]> = lens.iter().zip(caches.iter()).map(|(n, ch)| {
            let keys = ch.pos + n - ch.dev.as_ref().expect("prepared").base;
            [ink2::att_chunks(keys.min(c.n_swa)), ink2::att_chunks(keys)]
        }).collect();
        // Few rows: the messages of a whole pass fit side by side.
        let own = t > MSG_ROWS || self.visits.iter().all(|v| v.msg.as_ref().is_none_or(|m| m.0.is_none()));
        let mut waited = 0f64;
        self.long.store(t > 8, std::sync::atomic::Ordering::Relaxed);
        for (vi, v) in self.visits.iter().enumerate() {
            match &v.msg {
                Some((_, b)) if own => self.stage("msg", || k.msg.go(ctx, b, (t, 1, 1))),
                Some((Some((b, n)), _)) => self.stage("msg", || k.msg.go(ctx, b, (t, *n, 1))),
                _ => {}
            }
            self.stage("mix_in", || k.mix.go(ctx, &v.mix_in, (t, 1, 1)));
            if let Some(b) = &v.ctrl_in { self.stage("ctrl_in", || b[own as usize].go(ctx, k, t)); }
            self.stage("proj", || match &v.proj {
                Mul::Q8(q) => q.go(ctx, t),
                Mul::Generic => self.generic(&self.layers[v.ip].proj, if v.n_in == 1 { &[0; 5] } else { &[0, 0, 0, 1, 2] }, &w.ain, 3, &w.pj, t),
            });
            if let Some(b) = &v.taps { self.stage("taps", || k.dense.go(ctx, b, (dims.tap_rows(), t, 1))); }
            let bound: Vec<&SlotBound> = caches.iter().map(|ch| {
                let d = ch.dev.as_ref().expect("prepared");
                d.slots[v.il].bound[d.flip].as_ref().expect("prepared")
            }).collect();
            self.stage("kv", || for (b, n) in bound.iter().zip(lens) { k.kv[v.kind].go(ctx, &b.kv, (dims.n_head_kv, *n, 1)); });
            self.stage("att", || for ((b, n), s) in bound.iter().zip(lens).zip(&shares) { k.att[v.kind].go(ctx, &b.att, (dims.n_head, *n, s[v.kind])); });
            if shares.iter().any(|s| s[v.kind] > 1) {
                self.stage("join", || for ((b, n), s) in bound.iter().zip(lens).zip(&shares) { if s[v.kind] > 1 { k.att_join[v.kind].go(ctx, &b.join, (dims.n_head, *n, 1)); } });
            }
            self.stage("wo", || match &v.wo {
                Mul::Q8(q) => q.go(ctx, t),
                Mul::Generic => self.generic(std::slice::from_ref(&self.layers[v.ip].wo), &[0], &w.att, 1, &w.ao, t),
            });
            self.stage("fin", || for (b, n) in bound.iter().zip(lens) { k.fin.go(ctx, &b.fin, (*n, 1, 1)); });
            if let Some(b) = &v.ctrl_ffn { self.stage("ctrl_ffn", || b[own as usize].go(ctx, k, t)); }
            if let Some(r) = routes.filter(|r| r.imposing()) { self.impose(r, w, vi, caches[0].pos, t, dims); }
            self.stage("router", || k.dense.go(ctx, &v.router, (c.n_expert, t, 1)));
            self.stage("pick", || k.pick.go(ctx, &v.pick, (t, 1, 1)));
            match (&v.experts, &v.grouped) {
                (None, _) if self.layers[v.ip].filed.is_some() => {
                    let (Some(fe), Some(fk)) = (&self.layers[v.ip].filed, &self.fk) else { unreachable!("made together") };
                    let tw = std::time::Instant::now();
                    let sel = self.wait(&w.selw, t * 2 * c.n_expert_used);
                    waited += tw.elapsed().as_secs_f64();
                    fe.run(ctx, k, fk, w, &self.sum, &sel, t);
                }
                (_, Some((a, b))) if t >= GROUP_FROM => {
                    self.stage("group", || k.group.go(ctx, &self.group, (1, 1, 1)));
                    self.stage("situ/8", || k.situ_grouped.go(ctx, a, k.situ_grouped_groups(t)));
                    self.stage("down/8", || k.down_grouped.go(ctx, b, k.down_grouped_groups(t)));
                    self.stage("sum", || k.sum.go(ctx, &self.sum, (dims.d.div_ceil(64), t, 1)));
                }
                (Some((a, b)), _) => {
                    self.stage("situ", || k.slab_go(ctx, a, t));
                    self.stage("down", || k.slab_go(ctx, b, t));
                }
                (None, _) => {
                    // No slab for this layer's blocks: the experts run on the host, two round trips.
                    let tw = std::time::Instant::now();
                    let (x, sel) = (ink2::read(ctx, &w.fx, t * c.d), ink2::read(ctx, &w.selw, t * 2 * c.n_expert_used));
                    waited += tw.elapsed().as_secs_f64();
                    let nu = c.n_expert_used;
                    let picks: Vec<(usize, f32)> = sel.chunks_exact(2 * nu).flat_map(|r| (0..nu).map(|s| (r[nu + s] as usize, r[s]))).collect();
                    let th = std::time::Instant::now();
                    let y = m.experts_host(&m.layers[v.ip], &x, &picks);
                    prof_add(P_HOST_EXPERTS, th.elapsed());
                    ink2::upload(ctx, &w.moe, 0, &y);
                }
            }
            if let Some(r) = routes.filter(|r| r.recording()) {
                r.record(vi, caches[0].pos, &ink2::read(ctx, &w.scores, t * c.n_expert), c.n_expert, c.n_expert_used);
            }
            self.stage("fout", || for (b, n) in bound.iter().zip(lens) { k.fout.go(ctx, &b.fout, (dims.d.div_ceil(256), *n, 1)); });
            if m.trace { self.trace(m, w, v, t); }
            if super::resync_on() {
                let mut x = ink2::read(ctx, w.stream(v.to), t * c.d);
                m.resync(v.il, caches[0].pos, &mut x);
                ink2::upload(ctx, w.stream(v.to), 0, &x);
            }
            if (vi + 1) % every == 0 { ink2::submit(ctx); }
        }
        self.stage("out_mix", || k.mix.go(ctx, &self.out_mix, (t, 1, 1)));
        #[cfg(not(target_arch = "wasm32"))]
        ferric_tensor::filew::tick(t);
        for (n, cache) in lens.iter().zip(caches.iter_mut()) {
            cache.pos += n;
            cache.dev.as_mut().expect("prepared").flip ^= 1;
        }
        prof_add(P_ENCODE, t_enc.elapsed().saturating_sub(std::time::Duration::from_secs_f64(waited)));
    }

    /// Give this visit the recorded experts of its rows, if there are any.
    fn impose(&self, r: &Routes, w: &Work, visit: usize, pos0: usize, t: usize, dims: &Dims) {
        let mut f = Vec::with_capacity(t * dims.n_used);
        for i in 0..t {
            match r.forced(visit, pos0 + i) {
                Some(ids) => f.extend(ids.iter().map(|e| *e as f32)),
                None => f.extend(std::iter::repeat_n(-1.0, dims.n_used)),
            }
        }
        ink2::submit(&self.ctx); // what was dispatched reads the rows of the visit before
        ink2::upload(&self.ctx, &w.forced, 0, &f);
    }

    /// The host path's trace lines and dumps, for the values both paths have.
    fn trace(&self, m: &Inkling2, w: &Work, v: &Visit, t: usize) {
        let (c, ctx, il) = (&m.cfg, &self.ctx, v.il);
        let d = c.d;
        let ain = ink2::read(ctx, &w.ain, t * 3 * d);
        let q: Vec<f32> = ain.chunks_exact(3 * d).flat_map(|r| r[..d].to_vec()).collect();
        m.tr("norm_q", il, &q, d);
        m.tr("ffn_inp", il, &ink2::read(ctx, &w.finp, t * d), d);
        m.tr("l_in", il, &ink2::read(ctx, w.stream(v.from), t * d), d);
        m.tr("ffn_norm", il, &ink2::read(ctx, &w.fx, t * d), d);
        m.tr("ffn_moe_out", il, &ink2::read(ctx, &w.moe, t * d), d);
        m.trace_pick(il, &ink2::read(ctx, &w.scores, t * c.n_expert)[(t - 1) * c.n_expert..]);
        m.trace_row("l_out", il, &ink2::read(ctx, w.stream(v.to), t * d));
    }

    /// Feed `rows` (embedded, `[sum of lens][d]`) and return what `want` says: hidden rows `[T][d]`,
    /// logits of every row `[T][n_vocab]`, or of each sequence's last row `[sequences][n_vocab]`.
    pub fn run(&self, m: &Inkling2, rows: &[f32], lens: &[usize], caches: &mut [&mut Cache], want: Want) -> Vec<f32> {
        let d = m.cfg.d;
        let w = self.w.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        let total: usize = lens.iter().sum();
        if total <= ROWS {
            // The last row of each sequence.
            let last: Vec<usize> = lens.iter().scan(0, |a, n| { *a += n; Some(*a - 1) }).collect();
            self.piece(m, &w, rows, lens, caches, want, &last, &mut out);
            return out;
        }
        // Too many rows for one pass: each sequence by itself, in pieces.
        let mut r0 = 0;
        for (n, cache) in lens.iter().zip(caches.iter_mut()) {
            let mut i = 0;
            while i < *n {
                let len = ROWS.min(n - i);
                let last: &[usize] = if i + len == *n { &[len - 1] } else { &[] };
                self.piece(m, &w, &rows[(r0 + i) * d..(r0 + i + len) * d], &[len], &mut [&mut **cache], want, last, &mut out);
                i += len;
            }
            r0 += n;
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn piece(&self, m: &Inkling2, w: &Work, rows: &[f32], lens: &[usize], caches: &mut [&mut Cache], want: Want, last: &[usize], out: &mut Vec<f32>) {
        let ctx = &self.ctx;
        let t: usize = lens.iter().sum();
        ink2::upload(ctx, w.stream(Stream::A), 0, rows);
        ferric_tensor::batch(ctx, || {
            self.pass(m, w, lens, caches);
            match want {
                Want::Hidden => out.extend(self.wait(&w.hidden, t * m.cfg.d)),
                Want::Logits => self.logits(w, 0, t, out),
                // Consecutive last rows (a decode step of several sequences) go through the head together.
                Want::LastLogits => for run in last.chunk_by(|a, b| a + 1 == *b) { self.logits(w, run[0], run.len(), out); },
            }
        });
    }

    fn wait(&self, b: &Buffer, n: usize) -> Vec<f32> {
        let t = std::time::Instant::now();
        let v = ink2::read(&self.ctx, b, n);
        prof_add(P_WAIT, t.elapsed());
        v
    }

    /// Logits of `n` rows of `hidden` from row `r0`, appended to `out`: one round trip per [`HEAD_ROWS`].
    fn logits(&self, w: &Work, r0: usize, n: usize, out: &mut Vec<f32>) {
        let ctx = &self.ctx;
        for a in (0..n).step_by(HEAD_ROWS) {
            let k = HEAD_ROWS.min(n - a);
            match &self.head_mul {
                Some(h) => {
                    ink2::submit(ctx); // the row range is a uniform
                    ink2::set_uniform(ctx, &w.head_rows, &[k as u32, (r0 + a) as u32, 0, 0]);
                    self.stage("head", || h.go(ctx, k));
                }
                None => {
                    // The packed multiply picks its kernel from the row count, and for a matrix as tall as the
                    // vocabulary one or two rows take another kernel than three and more, which adds in another
                    // order. Always sending three or more keeps a decode step's logits the prefill's.
                    let d = self.head.cols();
                    let x = Tensor::from_arc(ctx, Arc::new(w.hidden.clone()), &[ROWS, d]);
                    let idx: Vec<u32> = (0..k.max(3)).map(|i| (r0 + a + i.min(k - 1)) as u32).collect();
                    let y = x.gather_rows(&idx).matmul_q(&self.head);
                    ink2::copy(ctx, y.buffer(), &w.logits, k * self.n_vocab);
                }
            }
            if let Some(b) = &self.cap { self.k.cap_go(ctx, b, k * self.n_vocab); }
            out.extend(self.wait(&w.logits, k * self.n_vocab));
        }
    }

    /// Logits for hidden rows that are on the host.
    pub fn head(&self, hidden: &[f32]) -> Vec<f32> {
        let d = self.head.cols();
        let w = self.w.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        for h in hidden.chunks(ROWS * d) {
            ink2::upload(&self.ctx, &w.hidden, 0, h);
            ferric_tensor::batch(&self.ctx, || self.logits(&w, 0, h.len() / d, &mut out));
        }
        out
    }
}
