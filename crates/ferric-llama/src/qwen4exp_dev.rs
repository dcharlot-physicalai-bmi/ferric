//! **Qwen4's forward pass on the device**: some twenty dispatches a block (`ferric_tensor::dtype::q4x`), nothing read
//! back but what the caller asked for. A child of `qwen4exp`, whose host path is what this was first checked against.
//!
//! One pass carries at most [`ROWS`] rows; a longer prompt goes through in pieces, which changes no bit of the result
//! (the kernels' sums do not depend on how rows are grouped). The working buffers belong to the model and are shared by
//! every sequence, so passes are serialized by a lock; the delta net's states, the convolutions' histories, the K/V rows
//! and the selector's keys belong to the [`super::Cache`].
//!
//! ```text
//! block:  low up | proj in delta out          | add+norm | low up | router pick glu down  glu down | add+norm
//!                | proj kv (keys pool select) att (join) out      |        experts        shared
//! ```
use super::{Cache, Cfg};
use ferric_core::Context;
use ferric_gguf::GgufSource;
use ferric_tensor::dtype::q4x::{self, Add, BindGroup, Buffer, Dims, ExpertBufs, Experts, Fmt, Kernels, Mat, Mul, Step};
use ferric_tensor::{QMatrix, Tensor};
use std::sync::{Arc, Mutex};

/// The most rows one pass carries.
pub(super) const ROWS: usize = 512;
/// Rows of logits computed at a time (a row is 1 MB).
const HEAD_ROWS: usize = 32;
/// Cells a new sequence has room for; the room doubles as it fills.
const CELLS: usize = 1024;

/// One hyper-connection mixer: `[low rows; stream weights]`, the way up, and the norm of what goes in.
struct Side { low: Mat, up: Mat, norm: Buffer }
enum MixW {
    /// `[q k v | z | beta alpha]`, the way out, the convolution (tap-major), `[time-step bias | decay | norm]`.
    Gdn { proj: Mat, out: Mat, taps: Buffer, statics: Buffer },
    /// `[[q | gate] per head | k | v]`, the way out, the norms of q and k, the block selector.
    Attn { proj: Mat, out: Mat, norms: Buffer, sel: Option<SelW> },
}
struct SelW { q: Mat, k: Mat, norms: Buffer }
struct PleW { kv: Mat, norms: Buffer, taps: Buffer }
/// One block's weights.
pub(super) struct DevLayer { attn: Side, ffn: Side, mixer: MixW, /** Its rows, then the shared expert's gate. */ router: Vec<f32>, /** Not here: they are copied as they are picked. */ experts: Option<[Mat; 3]>, shared: [Mat; 2], ple: Option<PleW> }

/// The matrices of a block, in the merged form or apart.
const BLOCK_MATS: [&str; 26] = ["hc_attn_down_inject", "hc_attn_down", "hc_attn_inject", "hc_attn_up", "hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject", "hc_ffn_up",
    "attn_qkv_gate", "attn_qkv", "attn_gate", "ssm_beta_alpha", "ssm_beta", "ssm_alpha", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_output",
    "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ple_key"];
/// Where the weights come from: the file, read past the source where it says where a tensor lies.
pub(super) struct From<'a, G: GgufSource> { ctx: &'a Arc<Context>, g: &'a G, /** The experts stay in the file. */ picked: bool, #[cfg(not(target_arch = "wasm32"))] files: q4x::Loader<'a> }
impl<'a, G: GgufSource> From<'a, G> {
    /// `expected`: about how many bytes of weights are to come.
    fn new(ctx: &'a Arc<Context>, g: &'a G, expected: u64, picked: bool) -> Self {
        #[cfg(target_arch = "wasm32")]
        let _ = expected;
        From { ctx, g, picked, #[cfg(not(target_arch = "wasm32"))] files: q4x::Loader::new(ctx, expected) }
    }
    /// Tensors of one format and width stacked on the output side.
    fn mat(&self, names: &[&str]) -> Result<Mat, String> {
        let (ctx, g) = (self.ctx, self.g);
        let ts = names.iter().map(|n| g.tensor(n).ok_or_else(|| format!("no tensor '{n}'"))).collect::<Result<Vec<_>, _>>()?;
        let (ty, cols) = (ts[0].ggml_type, ts[0].dims[0] as usize);
        if ts.iter().any(|t| t.ggml_type != ty || t.dims[0] as usize != cols) { return Err(format!("{names:?} differ in format or width")); }
        let rows = ts.iter().map(|t| t.dims[1..].iter().product::<u64>() as usize).sum();
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(parts) = names.iter().map(|n| g.tensor_file_range(n)).collect::<Option<Vec<_>>>() && let Some(m) = self.files.mat(&parts, ty, rows, cols)? { return Ok(m); }
        let mut raw = g.raw(names[0])?;
        for n in &names[1..] { raw.extend(g.raw(n)?); }
        let m = match Fmt::of_file(ty) {
            Some(_) => Mat::from_file_bytes(ctx, &raw, ty, rows, cols),
            None => Mat::of(&QMatrix::from_bytes(ctx, &raw, ty, rows, cols)?),
        };
        m.ok_or_else(|| format!("{names:?}: no device kernel for format {ty} at {rows} x {cols}"))
    }
    /// The one merged tensor, or the separate ones stacked the same way.
    fn merged(&self, one: &str, parts: [&str; 2]) -> Result<Mat, String> { if self.g.tensor(one).is_some() { self.mat(&[one]) } else { self.mat(&parts) } }
}
fn vecs(ctx: &Arc<Context>, g: &impl GgufSource, names: &[String], each: usize) -> Result<Buffer, String> {
    let mut v = Vec::new();
    for n in names {
        let x = g.dequant(n)?;
        if x.len() != each { return Err(format!("{n} has {} values, expected {each}", x.len())); }
        v.extend(x);
    }
    Ok(q4x::weights(ctx, &v))
}
/// `[channels][taps]`, taps fastest, as `[taps][channels]`.
fn tap_major(w: &[f32], taps: usize) -> Vec<f32> {
    let ch = w.len() / taps;
    (0..taps).flat_map(|t| (0..ch).map(move |c| w[c * taps + t])).collect()
}

/// What the kernels are compiled for.
pub(super) fn dims(c: &Cfg) -> Result<Dims, String> {
    let kpool = c.compress.iter().copied().find(|k| *k > 0).unwrap_or(0);
    let d = Dims {
        rows: ROWS, d: c.d, hc: c.hc, rank: c.hc_rank, n_head: c.n_head, n_head_kv: c.n_head_kv, head_dim: c.head_dim, n_rot: c.n_rot,
        nk: c.n_k_heads, nv: c.n_v_heads, dh: c.head_k_dim, conv: c.conv_kernel, n_expert: c.n_expert, n_used: c.n_expert_used, ff: c.expert_ff, shared_ff: c.shared_ff,
        idx_heads: c.idx_heads, idx_dim: c.idx_dim, kpool, keep: c.idx_top_k.checked_div(kpool).unwrap_or(0),
        ple_taps: c.ple.as_ref().map_or(0, |p| p.conv_kernel), ple_dil: c.ple.as_ref().map_or(0, |p| p.ngram), eps: c.eps,
    };
    if c.head_v_dim() != c.head_k_dim { return Err(format!("delta net heads of {} and {}", c.head_k_dim, c.head_v_dim())); }
    d.check()?;
    Ok(d)
}

impl DevLayer {
    pub(super) fn load(src: &From<impl GgufSource>, c: &Cfg, il: usize) -> Result<DevLayer, String> {
        let (ctx, g) = (src.ctx, src.g);
        let b = |s: &str| format!("blk.{il}.{s}");
        let hcd = c.hc * c.d;
        let expect = |m: Mat, what: &str, rows: usize, cols: usize| if m.rows == rows && m.cols == cols { Ok(m) } else { Err(format!("blk.{il} {what} is {}x{}, expected {rows}x{cols}", m.rows, m.cols)) };
        let side = |kind: &str| -> Result<Side, String> {
            let low = src.merged(&b(&format!("hc_{kind}_down_inject.weight")), [&b(&format!("hc_{kind}_down.weight")), &b(&format!("hc_{kind}_inject.weight"))])?;
            Ok(Side { low: expect(low, "mixer down", c.hc_rank + c.hc, hcd)?, up: expect(src.mat(&[&b(&format!("hc_{kind}_up.weight"))])?, "mixer up", hcd, c.hc_rank)?,
                      norm: vecs(ctx, g, &[b(&format!("hc_{kind}_norm.weight"))], hcd)? })
        };
        let mixer = if c.recurrent[il] {
            let two = |a: &str, x: &str, y: &str| if g.tensor(&b(a)).is_some() { vec![b(a)] } else { vec![b(x), b(y)] };
            let names = [two("attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight"), two("ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight")].concat();
            let qkv = 2 * c.key_dim() + c.d_inner;
            let mut st = g.dequant(&b("ssm_dt.bias"))?;
            st.extend(g.dequant(&b("ssm_a"))?);
            st.extend(g.dequant(&b("ssm_norm.weight"))?);
            if st.len() != 2 * c.n_v_heads + c.head_v_dim() { return Err(format!("blk.{il}: delta net vectors have {} values", st.len())); }
            let conv = g.dequant(&b("ssm_conv1d.weight"))?;
            if conv.len() != qkv * c.conv_kernel { return Err(format!("blk.{il} ssm_conv1d has {} values", conv.len())); }
            MixW::Gdn { proj: expect(src.mat(&names.iter().map(|s| s.as_str()).collect::<Vec<_>>())?, "delta net projection", qkv + c.d_inner + 2 * c.n_v_heads, c.d)?,
                        out: expect(src.mat(&[&b("ssm_out.weight")])?, "ssm_out", c.d, c.d_inner)?,
                        taps: q4x::weights(ctx, &tap_major(&conv, c.conv_kernel)), statics: q4x::weights(ctx, &st) }
        } else {
            let sel = if c.compress[il] > 0 {
                Some(SelW { q: expect(src.mat(&[&b("indexer.q_proj.weight")])?, "indexer q", c.idx_heads * c.idx_dim, c.d)?, k: expect(src.mat(&[&b("indexer.k_proj.weight")])?, "indexer k", c.idx_dim, c.d)?,
                            norms: vecs(ctx, g, &[b("indexer.q_norm.weight"), b("indexer.k_norm.weight")], c.idx_dim)? })
            } else { None };
            MixW::Attn { proj: expect(src.mat(&[&b("attn_q.weight"), &b("attn_k.weight"), &b("attn_v.weight")])?, "attention projection", 2 * (c.n_head + c.n_head_kv) * c.head_dim, c.d)?,
                         out: expect(src.mat(&[&b("attn_output.weight")])?, "attn_output", c.d, c.n_head * c.head_dim)?,
                         norms: vecs(ctx, g, &[b("attn_q_norm.weight"), b("attn_k_norm.weight")], c.head_dim)?, sel }
        };
        let ple = match &c.ple {
            Some(p) if p.layer == il => {
                let w = g.dequant(&b("ple_conv1d.weight"))?;
                if w.len() != p.conv_kernel * hcd { return Err(format!("blk.{il} ple_conv1d has {} values", w.len())); }
                Some(PleW { kv: expect(src.mat(&[&b("ple_key.weight"), &b("ple_value.weight")])?, "n-gram projection", hcd + c.d, p.n_heads() * p.dim)?,
                            norms: vecs(ctx, g, &["ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"].map(b), hcd)?, taps: q4x::weights(ctx, &tap_major(&w, p.conv_kernel)) })
            }
            _ => None,
        };
        let mut router = g.dequant(&b("ffn_gate_inp.weight"))?;
        router.extend(g.dequant(&b("ffn_gate_inp_shexp.weight"))?);
        if router.len() != (c.n_expert + 1) * c.d { return Err(format!("blk.{il}: the router has {} values", router.len())); }
        let (ne, ff, d) = (c.n_expert, c.expert_ff, c.d);
        let slab = |n: &str, rows: usize, cols: usize| expect(src.mat(&[&b(n)])?, n, ne * rows, cols);
        Ok(DevLayer {
            attn: side("attn")?, ffn: side("ffn")?, mixer, ple, router,
            experts: if src.picked { None } else { Some([slab("ffn_gate_exps.weight", ff, d)?, slab("ffn_up_exps.weight", ff, d)?, slab("ffn_down_exps.weight", d, ff)?]) },
            shared: [expect(src.mat(&[&b("ffn_gate_shexp.weight"), &b("ffn_up_shexp.weight")])?, "shared expert", 2 * c.shared_ff, d)?,
                     expect(src.mat(&[&b("ffn_down_shexp.weight")])?, "shared expert down", d, c.shared_ff)?],
        })
    }
}

/// The buffers a pass works in, sized for [`ROWS`] rows.
struct Work {
    /// The embedding, the residual streams, and the streams normed for the block that reads them next.
    emb: Buffer, x: Buffer, xn: Buffer,
    /// A mixer's low rows and stream weights; the stream a block reads (after the last one: the hidden row).
    low: Buffer, h: Buffer,
    /// The delta net's or attention's projections; q, k, v after the convolution; what goes into the way out; the output.
    pj: Buffer, qkv: Buffer, ao: Buffer, y: Buffer, part: Buffer,
    /// Rotary cosines and sines of the rows, and of the first cells of the blocks they complete; selector rows.
    cs: Buffer, bcs: Buffer, ik: Buffer, iq: Buffer, ties: Buffer,
    /// Router rows, picks, expert activations and outputs, picks gathered by expert.
    rt: Buffer, selw: Buffer, forced: Buffer, act: Buffer, moe: Buffer, each: Buffer, order: Buffer, tiles: Buffer,
    /// The shared expert.
    sact: Buffer, sh: Buffer,
    /// The n-gram rows, their projections, the gates, the normed value.
    pemb: Buffer, pk: Buffer, pg: Buffer, pn: Buffer,
    logits: Buffer,
    /// `[rows, first row, 0, 0]` for the multiplies: of the pass, and of the head; and whether experts are imposed.
    rows: Buffer, head_rows: Buffer, route: Buffer,
}
impl Work {
    fn new(ctx: &Context, c: &Dims, n_vocab: usize, pemb: usize) -> Work {
        let w = |per_row: usize| q4x::work(ctx, ROWS * per_row);
        let ple = |per_row: usize| q4x::work(ctx, if c.ple_taps > 0 { ROWS * per_row } else { 4 });
        Work {
            emb: w(c.d), x: w(c.wide()), xn: w(c.wide()), low: w(c.low()), h: w(c.d),
            pj: w(c.proj()), qkv: w(c.qkv()), ao: w(c.inner().max(c.n_head * c.head_dim)), y: w(c.d), part: w(c.n_head * c.att_part()),
            cs: w(c.n_rot), bcs: w(c.n_rot), ik: w(c.idx_dim), iq: w(c.idx_heads * c.idx_dim), ties: q4x::work(ctx, 4),
            rt: w(c.routed()), selw: w(2 * c.n_used), forced: w(c.n_used), act: w(c.n_used * c.ff), moe: w(c.d), each: w(c.n_used * c.d), order: w(c.n_used), tiles: w(4 * c.n_used),
            sact: w(c.shared_ff), sh: w(c.d),
            pemb: ple(pemb), pk: ple(c.wide() + c.d), pg: ple(c.hc), pn: ple(c.wide()),
            logits: q4x::work(ctx, HEAD_ROWS * n_vocab), rows: q4x::uniform(ctx, &[0; 4]), head_rows: q4x::uniform(ctx, &[0; 4]), route: q4x::uniform(ctx, &[0; 4]),
        }
    }
}

/// One block's dispatches over the model's own buffers. What touches a sequence's state is bound in its cache.
struct Block { ple: Option<(Mul, BindGroup)>, attn: [Mul; 2], mixer: MixB, mixed: BindGroup, ffn: [Mul; 2], router: Mul, experts: Option<Experts>, shared: [Mul; 2], fed: BindGroup }
enum MixB { Gdn([Mul; 2]), Attn { proj: Mul, out: Mul, sel: Option<[Mul; 2]> } }

/// The device half of a sequence's cache. Copies of a cache share it until one of them is fed.
pub(super) struct Seq {
    ctx: Arc<Context>,
    model: u64,
    /// Cells there is room for.
    cap: usize,
    /// Which of the two histories a pass reads.
    flip: usize,
    step: Buffer,
    slots: Vec<Slot>,
    ple: Option<Ple>,
    /// Scores and kept blocks of the rows of a pass, once the selector drops any: for how many rows.
    kept: [Buffer; 2], kept_rows: usize,
}
struct Ple { hist: [Buffer; 2], bound: [Option<BindGroup>; 2] }
enum Slot {
    Gdn { state: Buffer, hist: [Buffer; 2], bound: [Option<[BindGroup; 2]>; 2] },
    /// K and V rows, the selector's raw keys and pooled block keys.
    Attn { k: Buffer, v: Buffer, raw: Buffer, pooled: Buffer, bound: Option<AttnBound> },
}
struct AttnBound { kv: BindGroup, att: BindGroup, join: BindGroup, sel: Option<[BindGroup; 3]> }

fn copied(ctx: &Context, src: &Buffer) -> Buffer {
    let dst = q4x::work(ctx, (src.size() / 4) as usize);
    ferric_tensor::dtype::ink2::copy(ctx, src, &dst, (src.size() / 4) as usize);
    dst
}
impl Seq {
    fn copy(&self) -> Seq {
        let c = |b: &Buffer| copied(&self.ctx, b);
        Seq { ctx: self.ctx.clone(), model: self.model, cap: self.cap, flip: self.flip, step: q4x::uniform(&self.ctx, &[0; 8]),
              slots: self.slots.iter().map(|s| match s {
                  Slot::Gdn { state, hist, .. } => Slot::Gdn { state: c(state), hist: [c(&hist[0]), c(&hist[1])], bound: [None, None] },
                  Slot::Attn { k, v, raw, pooled, .. } => Slot::Attn { k: c(k), v: c(v), raw: c(raw), pooled: c(pooled), bound: None },
              }).collect(),
              ple: self.ple.as_ref().map(|p| Ple { hist: [c(&p.hist[0]), c(&p.hist[1])], bound: [None, None] }),
              kept: [q4x::work(&self.ctx, 1), q4x::work(&self.ctx, 1)], kept_rows: 0 }
    }
}

/// Rows to feed: on the host, or already on the device (`[T][d]`).
pub(super) enum Emb<'a> { Host(&'a [f32]), Dev(&'a Tensor) }

/// The device half of the model.
pub(super) struct Dev {
    ctx: Arc<Context>,
    id: u64,
    k: Kernels,
    layers: Vec<DevLayer>,
    blocks: Vec<Block>,
    start: BindGroup, pick: BindGroup, group: BindGroup, sum: BindGroup,
    /// The output mixer over the last block's streams, and over streams given to [`Dev::head`].
    head_mix: [Mul; 2], renorm: BindGroup,
    lm_head: Mul,
    n_vocab: usize,
    /// Rotary frequencies, as the reference's kernels compute them.
    freq: Vec<f32>,
    w: Mutex<Work>,
    /// The experts' places, where they are copied as they are picked.
    #[cfg(not(target_arch = "wasm32"))]
    slots: Option<Mutex<Slots>>,
}
#[cfg(not(target_arch = "wasm32"))]
use q4x::slots::Slots;
/// The buffers an expert's kernels work on.
fn expert_bufs(w: &Work) -> ExpertBufs<'_> { ExpertBufs { x: &w.h, selw: &w.selw, act: &w.act, out: &w.moe, each: &w.each, order: &w.order, tiles: &w.tiles, rows: &w.rows } }
/// Where each block's gate, up and down experts lie in the file.
#[cfg(not(target_arch = "wasm32"))]
fn expert_files(g: &impl GgufSource, c: &Cfg) -> Result<Vec<q4x::slots::BlockFiles>, String> {
    let at = |il: usize, what: &str, rows: usize, cols: usize| {
        let name = format!("blk.{il}.{what}.weight");
        let t = g.tensor(&name).ok_or_else(|| format!("no tensor '{name}'"))?;
        if t.dims != [cols as u64, rows as u64, c.n_expert as u64] { return Err(format!("{name} is {:?}, expected [{cols}, {rows}, {}]", t.dims, c.n_expert)); }
        Ok((g.tensor_file_range(&name).ok_or_else(|| format!("{name}: this source cannot say where it lies on disk"))?, t.ggml_type, rows, cols))
    };
    (0..c.n_layer).map(|il| Ok([at(il, "ffn_gate_exps", c.expert_ff, c.d)?, at(il, "ffn_up_exps", c.expert_ff, c.d)?, at(il, "ffn_down_exps", c.d, c.expert_ff)?])).collect()
}

impl Dev {
    pub fn load(ctx: &Arc<Context>, g: &impl GgufSource, c: &Cfg, head: &str, picked: bool) -> Result<Dev, String> {
        let dims = dims(c)?;
        let k = Kernels::new(ctx, &dims)?; // first: if the device cannot run them, nothing has been read yet
        // Metal charges a buffer when it is first used, and its driver takes this beside what these kernels and buffers add up
        // to: measured on an M3 Ultra, 22.95 GB with everything in memory and 4.28 with the experts as picked, theirs aside.
        #[cfg(not(target_arch = "wasm32"))]
        if cfg!(target_os = "macos") { ferric_tensor::survey::driver_takes(if picked { 680 << 20 } else { 340 << 20 }); }
        let mut layers = Vec::with_capacity(c.n_layer);
        // Every matrix of the blocks and the head (their vectors are too small to matter).
        let expected = (0..c.n_layer).flat_map(|il| BLOCK_MATS.iter().filter(|n| !(picked && n.ends_with("_exps"))).map(move |n| format!("blk.{il}.{n}.weight"))).chain([head.to_string()])
            .filter_map(|n| g.tensor(&n).and_then(|t| ferric_gguf::type_size(t.ggml_type, t.dims.iter().product::<u64>() as usize).ok())).sum::<usize>() as u64;
        let src = From::new(ctx, g, expected, picked);
        for il in 0..c.n_layer { layers.push(DevLayer::load(&src, c, il)?); ctx.flush(); }
        let w = Work::new(ctx, &dims, c.n_vocab, c.ple.as_ref().map_or(0, |p| p.n_heads() * p.dim));
        let head_side = Side { low: src.mat(&["output_hc_down.weight"])?, up: src.mat(&["output_hc_up.weight"])?, norm: vecs(ctx, g, &["output_hc_norm.weight".into()], dims.wide())? };
        let lm = src.mat(&[head])?;
        if lm.rows != c.n_vocab || lm.cols != c.d { return Err(format!("the output head is {}x{}", lm.rows, lm.cols)); }
        let side = |s: &Side| [k.low(ctx, &s.low, &w.xn, &w.low, &w.rows), k.up(ctx, &s.up, &w.low, &w.xn, &w.h, &w.rows)];
        let mut blocks = Vec::with_capacity(c.n_layer);
        for (il, l) in layers.iter().enumerate() {
            let next = layers.get(il + 1).map_or(&head_side.norm, |n| &n.attn.norm);
            let mixer = match &l.mixer {
                MixW::Gdn { proj, out, .. } => MixB::Gdn([k.mul(ctx, "q4x.gdn_proj", proj, &w.h, dims.d, &w.pj, dims.proj(), &w.rows), k.mul(ctx, "q4x.gdn_out", out, &w.ao, dims.inner(), &w.y, dims.d, &w.rows)]),
                MixW::Attn { proj, out, sel, .. } => MixB::Attn {
                    proj: k.mul(ctx, "q4x.attn_proj", proj, &w.h, dims.d, &w.pj, dims.proj(), &w.rows), out: k.mul(ctx, "q4x.attn_out", out, &w.ao, dims.n_head * dims.head_dim, &w.y, dims.d, &w.rows),
                    sel: sel.as_ref().map(|s| [k.mul(ctx, "q4x.sel_k", &s.k, &w.h, dims.d, &w.ik, dims.idx_dim, &w.rows), k.mul(ctx, "q4x.sel_q", &s.q, &w.h, dims.d, &w.iq, dims.idx_heads * dims.idx_dim, &w.rows)]) },
            };
            blocks.push(Block {
                ple: l.ple.as_ref().map(|p| (k.mul(ctx, "q4x.ple_kv", &p.kv, &w.pemb, p.kv.cols, &w.pk, dims.wide() + dims.d, &w.rows),
                                             k.ple_gate.as_ref().expect("a model with an n-gram block").bind(ctx, &[&w.pk, &w.x, &p.norms, &w.pg, &w.pn]))),
                attn: side(&l.attn), mixer, mixed: k.comb(ctx, Add::Mixer, &w.x, &w.xn, &l.ffn.norm, &w.low, &w.y, [&w.sh, &w.rt]), ffn: side(&l.ffn),
                router: k.router(ctx, &k.router_mat(ctx, l.router.clone()), &w.h, &w.rt, &w.rows), experts: match &l.experts { Some([gate, up, down]) => Some(k.experts(ctx, gate, up, down, &expert_bufs(&w))?), None => None },
                shared: [k.glu(ctx, &l.shared[0], &w.h, &w.sact, &w.rows), k.mul(ctx, "q4x.shared_down", &l.shared[1], &w.sact, dims.shared_ff, &w.sh, dims.d, &w.rows)],
                fed: k.comb(ctx, Add::Experts, &w.x, &w.xn, next, &w.low, &w.moe, [&w.sh, &w.rt]),
            });
        }
        static IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let theta = -2.0 / c.n_rot as f32;
        Ok(Dev {
            start: k.comb(ctx, Add::Start, &w.x, &w.xn, &layers[0].attn.norm, &w.low, &w.emb, [&w.sh, &w.rt]),
            renorm: k.comb(ctx, Add::Nothing, &w.x, &w.xn, &head_side.norm, &w.low, &w.y, [&w.sh, &w.rt]),
            pick: k.pick.bind(ctx, &[&w.rt, &w.selw, &w.forced, &w.route]), group: k.group.bind(ctx, &[&w.selw, &w.order, &w.tiles, &w.rows]), sum: k.sum.bind(ctx, &[&w.each, &w.selw, &w.moe]),
            head_mix: side(&head_side), lm_head: k.mul(ctx, "q4x.head", &lm, &w.h, dims.d, &w.logits, c.n_vocab, &w.head_rows),
            freq: (0..c.n_rot / 2).map(|i| c.rope_base.powf(theta * i as f32)).collect(),
            ctx: ctx.clone(), id: IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed), blocks, layers, n_vocab: c.n_vocab, w: Mutex::new(w), k,
            #[cfg(not(target_arch = "wasm32"))]
            slots: if picked { Some(Mutex::new(Slots::new(ctx, &expert_files(g, c)?, c.n_expert, c.n_expert_used, ROWS)?)) } else { None },
        })
    }

    /// Bytes one sequence takes once it has been fed `n` tokens ([`Dev::prepare`]): room for a power of two of cells, and
    /// beside it the half as large it grew out of, which the device lets go of only once the rows are copied.
    pub fn state_bytes(&self, n: usize) -> u64 {
        let c = &self.k.dims;
        let cap = n.next_power_of_two().max(CELLS);
        let cells = cap + if cap > CELLS { cap / 2 } else { 0 };
        // Scores of the selector, and a bit a block, for the rows of the widest pass.
        let kept = cap.checked_div(c.kpool).map_or(0, |b| ROWS * (b + b.div_ceil(32)));
        self.fixed_state() + self.cells_state(cells) + (kept * 4) as u64
    }
    /// Bytes of a sequence that do not grow with it.
    fn fixed_state(&self) -> u64 {
        let c = &self.k.dims;
        let gdn = self.layers.iter().filter(|l| matches!(l.mixer, MixW::Gdn { .. })).count();
        ((gdn * (c.inner() * c.dh + 2 * (c.conv - 1) * c.qkv()) + 2 * c.ple_hist() * c.wide()) * 4) as u64
    }
    /// Bytes of room for `cells` of them: K and V rows, the selector's keys and its pooled ones.
    fn cells_state(&self, cells: usize) -> u64 {
        let c = &self.k.dims;
        let attn = self.layers.iter().filter(|l| matches!(l.mixer, MixW::Attn { .. })).count();
        (attn * (cells * (2 * c.n_head_kv * c.head_dim + if c.kpool > 0 { c.idx_dim } else { 0 }) + cells.checked_div(c.kpool).map_or(0, |b| b * c.idx_dim)) * 4) as u64
    }

    // ---- experts copied as they are picked ---------------------------------------------------

    /// Before a pass of `lens[j]` rows of `caches[j]`: no more of the experts are held than there is room for beside
    /// what [`Dev::prepare`] is about to allocate.
    #[cfg(not(target_arch = "wasm32"))]
    fn make_room(&self, w: &Work, lens: &[usize], caches: &[&mut Cache]) {
        let Some(slots) = &self.slots else { return };
        let mut slots = slots.lock().unwrap_or_else(|e| e.into_inner());
        let grows = |n: usize, cache: &Cache| {
            let mine = cache.dev.as_ref().filter(|d| d.model == self.id);
            let cap = mine.map_or(0, |d| d.cap);
            let copied = if mine.is_some_and(|d| Arc::strong_count(d) == 1) { 0 } else { self.fixed_state() + self.cells_state(cap) };
            copied + if cache.pos + n > cap { self.cells_state((cache.pos + n).next_power_of_two().max(CELLS)) } else { 0 }
        };
        let mut takes: u64 = lens.iter().zip(caches).map(|(n, c)| grows(*n, c)).sum();
        // A conversation that begins will go on for a while: places made now need not go at its next step.
        let begins = caches.iter().all(|c| c.pos == 0);
        if begins { takes = takes.max(self.state_bytes(2 * CELLS)); }
        // With no bound, what the machine has left when a conversation begins.
        let room = ferric_tensor::filew::room_beside(takes).or_else(|| if begins { ferric_tensor::bound::may_take(&self.ctx).map(|m| (m + slots.bytes()).saturating_sub(takes)) } else { None });
        slots.fit(&self.ctx, &self.k, &expert_bufs(w), room, begins).unwrap_or_else(|e| panic!("qwen4exp: {e}"));
    }

    /// The routed experts of block `il` for `t` rows whose picks have been made: they come back to the host, what is
    /// not there is read from the file, and the kernels are told where it is. The same kernels as for experts that
    /// are all there, over the same bytes; for many rows the picks are gathered by expert here instead of on the device.
    #[cfg(not(target_arch = "wasm32"))]
    fn experts_as_picked(&self, slots: &mut Slots, w: &Work, il: usize, t: usize) {
        let (ctx, k, n) = (&self.ctx, &self.k, self.k.dims.n_used);
        let fail = |e: String| -> () { panic!("qwen4exp: block {il}'s experts: {e}") };
        let mut selw = slots.picks(ctx, &w.selw, t);
        let ids: Vec<u32> = selw.chunks_exact(2 * n).flat_map(|r| r[n..].iter().map(|e| *e as u32)).collect();
        assert!(ids.iter().all(|e| (*e as usize) < k.dims.n_expert), "qwen4exp: block {il} picked {ids:?}: a job was lost");
        let turns = slots.turns(il, &ids);
        if t < Kernels::GROUP_FROM && let [all] = turns.as_slice() {
            slots.load(ctx, il, all).unwrap_or_else(fail);
            for (r, ids) in selw.chunks_exact_mut(2 * n).zip(ids.chunks_exact(n)) { for (to, e) in r[n..].iter_mut().zip(ids) { *to = slots.place(il, *e) as f32; } }
            q4x::upload(ctx, &w.selw, 0, &selw);
            k.experts_few(ctx, slots.bound(il), t);
            return;
        }
        let mut picks = vec![Vec::new(); k.dims.n_expert];
        for (i, e) in ids.iter().enumerate() { picks[*e as usize].push(i as u32); }
        for turn in &turns {
            slots.load(ctx, il, turn).unwrap_or_else(fail);
            let (mut order, mut tiles) = (Vec::with_capacity(ids.len()), Vec::new());
            for e in turn {
                let at = slots.place(il, *e as u32);
                for g in picks[*e as usize].chunks(8) { tiles.extend([at, g.len() as u32, order.len() as u32, 0]); order.extend_from_slice(g); }
            }
            q4x::submit(ctx); // the turn before reads the lists it was given
            ferric_tensor::dtype::ink2::upload_words(ctx, &w.order, &order);
            ferric_tensor::dtype::ink2::upload_words(ctx, &w.tiles, &tiles);
            k.experts_tiled(ctx, slots.bound(il), tiles.len() / 4);
        }
        k.sum.go(ctx, &self.sum, (k.dims.d.div_ceil(256), t, 1));
    }

    /// Selections in which the score of the last block kept equalled that of one left out.
    pub fn ties(&self) -> u64 {
        let w = self.w.lock().unwrap_or_else(|e| e.into_inner());
        q4x::read(&self.ctx, &w.ties, 1)[0].to_bits() as u64
    }

    // ---- caches ------------------------------------------------------------------------------

    /// Make `cache` ready for `n` more rows: its own buffers, room for the cells, bind groups for this pass.
    fn prepare<'a>(&self, w: &Work, cache: &'a mut Cache, n: usize, selecting: bool) -> &'a mut Seq {
        let (c, ctx, k) = (&self.k.dims, &self.ctx, &self.k);
        let kd = c.n_head_kv * c.head_dim;
        let cells = |cap: usize| [cap * kd, cap * kd, if c.kpool > 0 { cap * c.idx_dim } else { 4 }, cap.checked_div(c.kpool).map_or(4, |blocks| blocks * c.idx_dim)];
        if cache.dev.as_ref().is_none_or(|d| d.model != self.id) {
            assert_eq!(cache.pos, 0, "qwen4exp: this cache was filled by another model");
            let work = |n: usize| q4x::work(ctx, n);
            cache.dev = Some(Arc::new(Seq {
                ctx: ctx.clone(), model: self.id, cap: 0, flip: 0, step: q4x::uniform(ctx, &[0; 8]),
                slots: self.layers.iter().map(|l| match l.mixer {
                    MixW::Gdn { .. } => Slot::Gdn { state: work(c.inner() * c.dh), hist: [0, 1].map(|_| work((c.conv - 1) * c.qkv())), bound: [None, None] },
                    MixW::Attn { .. } => Slot::Attn { k: work(1), v: work(1), raw: work(1), pooled: work(1), bound: None },
                }).collect(),
                ple: (c.ple_taps > 0).then(|| Ple { hist: [0, 1].map(|_| work(c.ple_hist() * c.wide())), bound: [None, None] }),
                kept: [work(1), work(1)], kept_rows: 0,
            }));
        }
        let arc = cache.dev.as_mut().expect("just made");
        if Arc::get_mut(arc).is_none() { *arc = Arc::new(arc.copy()); }
        let s = Arc::get_mut(arc).expect("the only one");
        let need = cache.pos + n;
        if need > s.cap {
            let cap = need.next_power_of_two().max(CELLS);
            let (new, live) = (cells(cap), cells(cache.pos));
            for slot in &mut s.slots {
                let Slot::Attn { k, v, raw, pooled, bound } = slot else { continue };
                for (i, b) in [k, v, raw, pooled].into_iter().enumerate() {
                    let grown = q4x::work(ctx, new[i]);
                    if cache.pos > 0 && live[i] > 0 { ferric_tensor::dtype::ink2::copy(ctx, b, &grown, live[i]); }
                    *b = grown;
                }
                *bound = None;
            }
            s.cap = cap;
            s.kept_rows = 0;
        }
        if selecting && s.kept_rows < n {
            let rows = n.next_power_of_two();
            s.kept = [q4x::work(ctx, rows * s.cap / c.kpool), q4x::work(ctx, rows * (s.cap / c.kpool).div_ceil(32))];
            s.kept_rows = rows;
            for slot in &mut s.slots { if let Slot::Attn { bound, .. } = slot { *bound = None; } }
        }
        let f = s.flip;
        for (slot, l) in s.slots.iter_mut().zip(&self.layers) {
            match (slot, &l.mixer) {
                (Slot::Gdn { state, hist, bound }, MixW::Gdn { taps, statics, .. }) => if bound[f].is_none() {
                    bound[f] = Some([k.gdn_in.bind(ctx, &[&w.pj, taps, &hist[f], &hist[1 - f], &w.qkv, &s.step]), k.delta.bind(ctx, &[&w.pj, &w.qkv, statics, state, &w.ao, &s.step])]);
                },
                (Slot::Attn { k: kc, v: vc, raw, pooled, bound }, MixW::Attn { norms, sel, .. }) => if bound.is_none() {
                    *bound = Some(AttnBound {
                        kv: k.kv.bind(ctx, &[&w.pj, norms, &w.cs, kc, vc, &s.step]), att: k.att.bind(ctx, &[&w.pj, norms, &w.cs, kc, vc, &w.ao, &w.part, &s.kept[1], &s.step]),
                        join: k.join.bind(ctx, &[&w.pj, &w.part, &w.ao, &s.step]),
                        sel: sel.as_ref().map(|x| [k.keys.bind(ctx, &[&w.ik, raw, &s.step]), k.pool.bind(ctx, &[raw, pooled, &x.norms, &w.bcs, &s.step]),
                                                   k.select.bind(ctx, &[&w.iq, &x.norms, &w.cs, pooled, &s.kept[0], &s.kept[1], &w.ties, &s.step])]),
                    });
                },
                _ => unreachable!("a cache of this model"),
            }
        }
        if let (Some(p), Some(pw)) = (&mut s.ple, self.layers.iter().find_map(|l| l.ple.as_ref())) && p.bound[f].is_none() {
            let norm = &self.layers.iter().find(|l| l.ple.is_some()).expect("found above").attn.norm;
            p.bound[f] = Some(k.ple_add.as_ref().expect("a model with an n-gram block").bind(ctx, &[&w.x, &w.xn, norm, &w.pk, &w.pg, &w.pn, &pw.taps, &p.hist[f], &p.hist[1 - f], &s.step]));
        }
        s
    }

    // ---- the pass ----------------------------------------------------------------------------

    /// The rotary cosines, then sines, of one position (time, row, column): pair `i` turns by component `i % 3`.
    fn turn(&self, pos: [u32; 3], out: &mut Vec<f32>) {
        let at = |i: usize| pos[i % 3] as f32 * self.freq[i];
        out.extend((0..self.freq.len()).map(|i| at(i).cos()));
        out.extend((0..self.freq.len()).map(|i| at(i).sin()));
    }

    /// One pass over `lens[j]` consecutive rows of `caches[j]`: `emb` holds the rows' embeddings, `ple` their n-gram rows.
    /// Leaves the streams in `x` and, with `head`, the hidden rows in `h`.
    #[allow(clippy::too_many_arguments)]
    fn pass(&self, w: &Work, emb: Emb, ple: Option<&[f32]>, lens: &[usize], caches: &mut [&mut Cache], stats: &Mutex<super::SelectorStats>, head: bool) {
        let (c, ctx, k) = (&self.k.dims, &self.ctx, &self.k);
        let t: usize = lens.iter().sum();
        assert!(t > 0 && t <= ROWS && lens.len() == caches.len(), "qwen4exp: a pass of {t} rows");
        q4x::submit(ctx); // the uniforms and uploads below take effect before the next submission
        #[cfg(not(target_arch = "wasm32"))]
        let mut slots = { self.make_room(w, lens, caches); self.slots.as_ref().map(|s| s.lock().unwrap_or_else(|e| e.into_inner())) };
        // Per sequence: how it stands before the pass.
        struct At { n: usize, shares: usize, blocks: usize, select: bool }
        let (mut at, mut r0, mut cs, mut bcs) = (Vec::with_capacity(lens.len()), 0, Vec::with_capacity(t * c.n_rot), vec![0f32; t * c.n_rot]);
        let n_sel = self.layers.iter().filter(|l| matches!(&l.mixer, MixW::Attn { sel: Some(_), .. })).count() as u64;
        for (n, cache) in lens.iter().zip(caches.iter_mut()) {
            let (n, pos0) = (*n, cache.pos);
            // Nothing is dropped until a query sees more complete blocks than are kept.
            let select = c.kpool > 0 && pos0 + n >= (c.keep + 1) * c.kpool;
            let done = |cells: usize| cells.checked_div(c.kpool).unwrap_or(0);
            let (block0, block1) = (done(pos0), done(pos0 + n));
            for i in 0..n { self.turn(cache.rope_pos(pos0 + i), &mut cs); }
            for (j, p) in (block0..block1).enumerate() {
                let mut v = Vec::with_capacity(c.n_rot);
                self.turn(cache.rope_pos(p * c.kpool), &mut v);
                bcs[(r0 + j) * c.n_rot..(r0 + j + 1) * c.n_rot].copy_from_slice(&v);
            }
            if select && let Ok(mut st) = stats.lock() {
                for i in 0..n {
                    let nv = (pos0 + i + 1) / c.kpool;
                    if nv > c.keep { st.queries += n_sel; st.scored += n_sel * nv as u64; st.dropped += n_sel * (nv - c.keep) as u64; }
                }
            }
            let s = self.prepare(w, cache, n, select);
            let blocks = s.cap.checked_div(c.kpool).unwrap_or(0);
            let step = Step { pos0: pos0 as u32, n: n as u32, r0: r0 as u32, select: select as u32, words: blocks.div_ceil(32) as u32, scores: blocks as u32, block0: block0 as u32 };
            q4x::set_uniform(ctx, &s.step, &step.words());
            at.push(At { n, shares: q4x::att_shares(pos0 + n), blocks: block1 - block0, select });
            r0 += n;
        }
        q4x::set_uniform(ctx, &w.rows, &[t as u32, 0, 0, 0]);
        q4x::upload(ctx, &w.cs, 0, &cs);
        if at.iter().any(|a| a.blocks > 0) { q4x::upload(ctx, &w.bcs, 0, &bcs); }
        match emb {
            Emb::Host(v) => { assert_eq!(v.len(), t * c.d); q4x::upload(ctx, &w.emb, 0, v) }
            Emb::Dev(x) => { let x = x.contiguous(); assert_eq!(x.numel(), t * c.d); ferric_tensor::dtype::ink2::copy(ctx, x.buffer(), &w.emb, t * c.d) }
        }
        if let Some(p) = ple { q4x::upload(ctx, &w.pemb, 0, p); }
        // Routing is recorded and imposed by position, which only names a row while one sequence runs.
        let one = (caches.len() == 1).then(|| caches[0].pos);
        let imposing = one.filter(|_| super::routes_given());
        q4x::set_uniform(ctx, &w.route, &[imposing.is_some() as u32, 0, 0, 0]);
        // How much one submission holds: a driver ends one that runs too long, and the device should not wait for the
        // host to finish encoding. A block is some 70 M multiply-adds a row.
        let every = if t > 64 { 1 } else { 6 };
        let split = t > 256;

        let seqs: Vec<&Seq> = caches.iter().map(|ch| &**ch.dev.as_ref().expect("prepared")).collect();
        ferric_tensor::batch_through(ctx, || {
            k.comb_go(ctx, Add::Start, &self.start, t);
            for (il, b) in self.blocks.iter().enumerate() {
                if let Some((kv, gate)) = &b.ple {
                    kv.go(ctx, t);
                    k.ple_gate.as_ref().expect("bound").go(ctx, gate, (c.hc, t, 1));
                    for (s, a) in seqs.iter().zip(&at) { k.ple_add.as_ref().expect("bound").go(ctx, s.ple.as_ref().expect("prepared").bound[s.flip].as_ref().expect("prepared"), (c.hc, a.n, 1)); }
                    self.trace("ple_out", il, &w.x, &[t, c.wide()]);
                }
                self.trace("hc_norm", il, &w.xn, &[t, c.wide()]);
                for m in &b.attn { m.go(ctx, t); }
                self.trace("hc_mixed", il, &w.h, &[t, c.d]);
                match &b.mixer {
                    MixB::Gdn([proj, out]) => {
                        proj.go(ctx, t);
                        let bound = |s: &Seq, i: usize| { let Slot::Gdn { bound, .. } = &s.slots[il] else { unreachable!() }; bound[s.flip].as_ref().expect("prepared")[i].clone() };
                        for (s, a) in seqs.iter().zip(&at) { k.gdn_in.go(ctx, &bound(s, 0), (c.qkv() / 128, a.n, 1)); }
                        for s in &seqs { k.delta.go(ctx, &bound(s, 1), (c.nv, 1, 1)); }
                        out.go(ctx, t);
                        self.trace("linear_attn_out", il, &w.y, &[t, c.d]);
                    }
                    MixB::Attn { proj, out, sel } => {
                        proj.go(ctx, t);
                        let bound: Vec<&AttnBound> = seqs.iter().map(|s| { let Slot::Attn { bound, .. } = &s.slots[il] else { unreachable!() }; bound.as_ref().expect("prepared") }).collect();
                        for (b, a) in bound.iter().zip(&at) { k.kv.go(ctx, &b.kv, (c.n_head_kv, a.n, 1)); }
                        if let Some([key, query]) = sel {
                            key.go(ctx, t);
                            let s = |b: &AttnBound, i: usize| b.sel.as_ref().expect("a block with a selector")[i].clone();
                            for (b, a) in bound.iter().zip(&at) { k.keys.go(ctx, &s(b, 0), (a.n, 1, 1)); }
                            for (b, a) in bound.iter().zip(&at).filter(|(_, a)| a.blocks > 0) { k.pool.go(ctx, &s(b, 1), (a.blocks, 1, 1)); }
                            if at.iter().any(|a| a.select) { query.go(ctx, t); }
                            for (b, a) in bound.iter().zip(&at).filter(|(_, a)| a.select) { k.select.go(ctx, &s(b, 2), (a.n, 1, 1)); }
                        }
                        for (b, a) in bound.iter().zip(&at) { k.att.go(ctx, &b.att, (c.n_head, a.n, a.shares)); }
                        for (b, a) in bound.iter().zip(&at).filter(|(_, a)| a.shares > 1) { k.join.go(ctx, &b.join, (c.n_head, a.n, 1)); }
                        out.go(ctx, t);
                        self.trace("attn_output", il, &w.y, &[t, c.d]);
                    }
                }
                k.comb_go(ctx, Add::Mixer, &b.mixed, t);
                self.trace("hc_combine", il, &w.x, &[t, c.wide()]);
                if split { q4x::submit(ctx); }
                for m in &b.ffn { m.go(ctx, t); }
                if let Some(pos) = imposing { self.impose(w, il, pos, t); }
                b.router.go(ctx, t);
                k.pick.go(ctx, &self.pick, (t, 1, 1));
                if let Some(pos) = one && super::routes_logged() { self.record(w, il, pos, t); }
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(s) = &mut slots { self.experts_as_picked(s, w, il, t); }
                if let Some(e) = &b.experts {
                    if t >= Kernels::GROUP_FROM {
                        k.group.go(ctx, &self.group, (1, 1, 1));
                        k.experts_many(ctx, e, t);
                        k.sum.go(ctx, &self.sum, (c.d.div_ceil(256), t, 1));
                    } else { k.experts_few(ctx, e, t); }
                }
                for m in &b.shared { m.go(ctx, t); }
                self.trace("ffn_moe", il, &w.moe, &[t, c.d]);
                k.comb_go(ctx, Add::Experts, &b.fed, t);
                self.trace("l_last", il, &w.x, &[t, c.wide()]);
                if (il + 1) % every == 0 { q4x::submit(ctx); }
            }
            if head { for m in &self.head_mix { m.go(ctx, t); } }
        });
        #[cfg(not(target_arch = "wasm32"))]
        ferric_tensor::filew::tick(t);
        for (n, cache) in lens.iter().zip(caches.iter_mut()) {
            cache.pos += n;
            Arc::get_mut(cache.dev.as_mut().expect("prepared")).expect("the only one").flip ^= 1;
        }
    }

    fn trace(&self, name: &str, il: usize, b: &Buffer, shape: &[usize]) {
        if super::tracing() { super::trace(name, il, &Tensor::from_arc(&self.ctx, Arc::new(b.clone()), shape)); }
    }

    /// Give this block the recorded experts of its rows, where there are any.
    fn impose(&self, w: &Work, il: usize, pos: usize, t: usize) {
        let k = self.k.dims.n_used;
        let mut f = Vec::with_capacity(t * k);
        for i in 0..t {
            match super::forced_route(il, pos + i) {
                Some(ids) => { assert!(ids.len() == k && ids.iter().all(|e| *e < self.k.dims.n_expert), "block {il} row {i}: the routing file gives {ids:?}"); f.extend(ids.iter().map(|e| *e as f32)) }
                None => f.extend(std::iter::repeat_n(-1.0, k)),
            }
        }
        q4x::submit(&self.ctx); // what was dispatched reads the rows of the block before
        q4x::upload(&self.ctx, &w.forced, 0, &f);
    }

    /// Write this block's routing decisions to the files that were asked for.
    fn record(&self, w: &Work, il: usize, pos: usize, t: usize) {
        let c = &self.k.dims;
        let (rt, selw) = (q4x::read(&self.ctx, &w.rt, t * c.routed()), q4x::read(&self.ctx, &w.selw, t * 2 * c.n_used));
        for (i, (lg, sel)) in rt.chunks_exact(c.routed()).zip(selw.chunks_exact(2 * c.n_used)).enumerate() {
            let lg = &lg[..c.n_expert];
            let picked: Vec<usize> = sel[c.n_used..].iter().map(|e| *e as usize).collect();
            super::log_decision(il, pos + i, &picked, lg, c.n_used);
        }
    }

    // ---- what a caller asks for --------------------------------------------------------------

    fn lock(&self) -> std::sync::MutexGuard<'_, Work> { self.w.lock().unwrap_or_else(|e| e.into_inner()) }

    /// Feed one piece and return its rows: the hidden rows `[T][d]`, or the four streams `[T][hc d]`.
    pub fn rows(&self, emb: Emb, ple: Option<&[f32]>, cache: &mut Cache, t: usize, wide: bool, stats: &Mutex<super::SelectorStats>) -> Tensor {
        let w = self.lock();
        self.pass(&w, emb, ple, &[t], &mut [cache], stats, !wide);
        let per = if wide { self.k.dims.wide() } else { self.k.dims.d };
        self.taken(if wide { &w.x } else { &w.h }, &[t, per])
    }
    /// Feed one piece whose rows nobody asks for.
    pub fn skip(&self, emb: Emb, ple: Option<&[f32]>, cache: &mut Cache, t: usize, stats: &Mutex<super::SelectorStats>) {
        self.pass(&self.lock(), emb, ple, &[t], &mut [cache], stats, false);
    }
    /// Feed one piece and return the logits of its last row, `[1][n_vocab]`.
    pub fn last(&self, emb: Emb, ple: Option<&[f32]>, cache: &mut Cache, t: usize, stats: &Mutex<super::SelectorStats>) -> Tensor {
        let w = self.lock();
        self.pass(&w, emb, ple, &[t], &mut [cache], stats, true);
        self.logits_of(&w, t - 1, 1)
    }
    /// One token for each of several sequences: logits `[N][n_vocab]`.
    pub fn step(&self, emb: &[f32], ple: Option<&[f32]>, caches: &mut [&mut Cache], stats: &Mutex<super::SelectorStats>) -> Tensor {
        let w = self.lock();
        self.pass(&w, Emb::Host(emb), ple, &vec![1; caches.len()], caches, stats, true);
        self.logits_of(&w, 0, caches.len())
    }
    /// The output mixer on rows of streams.
    pub fn head(&self, wide: &Tensor) -> Tensor {
        let (w, d, wd) = (self.lock(), self.k.dims.d, self.k.dims.wide());
        let (t, x) = (wide.shape[0], wide.contiguous());
        assert!(t <= ROWS, "qwen4exp: the output mixer takes {ROWS} rows at a time, not {t}");
        ferric_tensor::dtype::ink2::copy(&self.ctx, x.buffer(), &w.x, t * wd);
        q4x::set_uniform(&self.ctx, &w.rows, &[t as u32, 0, 0, 0]);
        ferric_tensor::batch(&self.ctx, || { self.k.comb_go(&self.ctx, Add::Nothing, &self.renorm, t); for m in &self.head_mix { m.go(&self.ctx, t); } });
        self.taken(&w.h, &[t, d])
    }
    /// The output head on hidden rows.
    pub fn logits(&self, hidden: &Tensor) -> Tensor {
        let (w, d) = (self.lock(), self.k.dims.d);
        let parts: Vec<Tensor> = (0..hidden.shape[0]).step_by(ROWS).map(|a| {
            let n = ROWS.min(hidden.shape[0] - a);
            let x = hidden.narrow(0, a, n).contiguous();
            ferric_tensor::dtype::ink2::copy(&self.ctx, x.buffer(), &w.h, n * d);
            self.logits_of(&w, 0, n)
        }).collect();
        super::Qwen4Exp::stack_rows(parts)
    }
    /// Logits of `n` rows of `h` from row `r0`.
    fn logits_of(&self, w: &Work, r0: usize, n: usize) -> Tensor {
        let ctx = &self.ctx;
        let out = q4x::work(ctx, n * self.n_vocab);
        for a in (0..n).step_by(HEAD_ROWS) {
            let m = HEAD_ROWS.min(n - a);
            q4x::submit(ctx); // the row range is a uniform
            q4x::set_uniform(ctx, &w.head_rows, &[m as u32, (r0 + a) as u32, 0, 0]);
            ferric_tensor::batch(ctx, || self.lm_head.go(ctx, m));
            q4x::copy_to(ctx, &w.logits, &out, a * self.n_vocab, m * self.n_vocab);
        }
        Tensor::from_arc(ctx, Arc::new(out), &[n, self.n_vocab])
    }
    /// The first rows of a working buffer, as a tensor of their own.
    fn taken(&self, b: &Buffer, shape: &[usize]) -> Tensor {
        let n = shape.iter().product();
        let out = q4x::work(&self.ctx, n);
        q4x::copy_to(&self.ctx, b, &out, 0, n);
        Tensor::from_arc(&self.ctx, Arc::new(out), shape)
    }
}
