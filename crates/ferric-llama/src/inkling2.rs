//! **Inkling 2 (`inkling2_loop`)**: a looped MoE transformer with relative-position attention.
//!
//! Written from llama.cpp snapshot `4530d1c836d8` (`src/models/inkling2.cpp`, `inkling2-loop.cpp` and
//! what they call in `llama-graph.cpp` and ggml's kernels). That snapshot is the only reference
//! this was checked against; it is not the model authors' own code. Against its GPU kernels at
//! small micro-batches (which keep activations in f32, as this does) every logit of four prompts
//! and their greedy continuations agrees to 4e-4 or better and every argmax is the same; against
//! its host kernels, which round activations to 8 bits before each quantized matmul, nothing can
//! agree that closely, the reference with itself included. `scripts/inkling2_vs_reference.sh` has
//! the numbers and the block-by-block check that separates the two cases.
//!
//! **Two paths.** [`Inkling2::load`] computes everything on the host (threads): the path first matched
//! against llama.cpp, kept as it was, in this file. [`Inkling2::load_on`] computes everything on a device
//! (`inkling2_dev.rs`, kernels in `ferric_tensor::dtype::ink2`): a decoded token is one submission chain
//! and one readback, its logits. `FERRIC_INKLING2_HOST=1` makes `load_on` take the host path.
//!
//! **Expert choices and arithmetic are checked apart.** Every layer visit sends every position to the 8
//! best of 128 experts, so two runs whose scores agree to seven digits part wherever two scores are closer
//! than that. [`Routes`] records the choices and can impose another run's; the gate
//! (`scripts/inkling2_vs_reference.sh`, numbers in its header) holds the arithmetic to 1e-3 with the
//! reference's choices imposed, holds every choice that would have differed to being a near-tie, and
//! reports the free-running comparison next to it.
//!
//! ```text
//! x0 = rms(embed(tok)) * token_embd_norm
//! layers 0..start                              (the prelude)
//! pass 0:      layers start..end, each with its own KV and conv state (cache slot = layer)
//! pass p > 0:  the SAME weights again from the prelude output, in fresh cache slots, each layer input
//!              steered by a message mixed from the previous pass (`loop_msg_query`, `loop_*_ctrl_*`)
//! layers end..n                                (the coda, after the last pass)
//! logits = cap * tanh(output * rms(mix(blocks, x)) / cap), cut to the unpadded vocabulary
//!
//! layer(x):
//!   q/k/v inputs = mix(blocks, x; attn_res_query)   one mix on a window layer, three on a full one
//!                  then the loop controllers (passes > 0), then RMS norm(s)
//!   Q = clip(attn_q * in_q, attn_q_clip, qk_clip)            [* tau(pos) on a full layer]
//!   K = clip(conv(attn_k * in_k))      V = rms(conv(attn_v * in_v))      (conv state per slot)
//!   R = clip(attn_rel * in_q, attn_rel_clip, relative_clip)  [* tau(pos) on a full layer]
//!   score(i, j) = Q_i.K_j / sqrt(head_dim) + R_i . rel_bias[:, i - j] - sink_i   (bias 0 past the extent)
//!   attention = softmax over {j} and ONE extra zero logit (the sink takes weight, contributes nothing)
//!   a = conv(attn_output * (attention * sigmoid(attn_gate * in_q)))
//!   first layer of a block (ip % block_size == 0): blocks += x, x = a        (a NEW residual stream)
//!   otherwise:                                     x = x + a
//!   f = conv(moe(rms(control(mix(blocks, x; ffn_res_query)))))
//!   x = x + f
//! ```
//!
//! Ready-made input rows (a picture's) enter through [`Inkling2::forward_hidden_spliced`]. Left out, and
//! refused or ignored on purpose: the vision projector (a separate file), the DSpark draft heads, `loop.varying = true` (refused at load) and LoRA adapters.
use ferric_core::Context;
use ferric_gguf::{GgufSource, Meta};
use ferric_tensor::QMatrix;
use std::collections::HashMap;
use std::sync::Arc;

#[path = "inkling2_dev.rs"]
mod dev;
#[cfg(not(target_arch = "wasm32"))]
#[path = "inkling2_file.rs"]
mod file;
/// No file to map in a browser.
#[cfg(target_arch = "wasm32")]
mod file {
    use ferric_tensor::dtype::ink2;
    pub(super) struct FileExperts { never: std::convert::Infallible, pub form: usize }
    impl FileExperts {
        pub fn can_open(_: &ferric_core::Context, _: &impl super::GgufSource, _: usize, _: usize, _: (usize, usize, usize)) -> bool { false }
        pub fn open(_: &std::sync::Arc<ferric_core::Context>, _: &impl super::GgufSource, _: usize, _: &[f32], _: (usize, usize, usize)) -> Result<Self, String> {
            Err("no model file to read experts from here".into())
        }
        pub fn run(&self, _: &ferric_core::Context, _: &ink2::Kernels, _: &ink2::FileKernels, _: &super::dev::Work, _: &ink2::BindGroup, _: &[f32], _: usize) { match self.never {} }
    }
}
use dev::Want;

/// How ggml's CPU backend sees the activation going into a matmul with this weight: it converts the
/// input to the weight type's `vec_dot_type` first. Only used by [`Inkling2::ref_emulation`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum WKind { F32, Q8, Q8K, Bf16 }

fn kind_of(ty: u32) -> WKind {
    match ty { 0 => WKind::F32, 30 => WKind::Bf16, 10..=15 => WKind::Q8K, _ => WKind::Q8 }
}

/// Round an activation the way ggml's CPU kernels would before a matmul with a weight of `kind`.
fn act_roundtrip(kind: WKind, x: &mut [f32]) {
    match kind {
        WKind::F32 => {}
        WKind::Q8 => q8_roundtrip(x),
        WKind::Q8K => q8k_roundtrip(x),
        WKind::Bf16 => bf16_roundtrip(x),
    }
}

/// A dense weight, dequantized to f32, row-major `[rows, cols]` (GGUF dims are `(cols, rows)`).
/// `w` is empty for a weight that lives on the device instead (see [`dev`]).
struct Mat { w: Vec<f32>, rows: usize, cols: usize, kind: WKind }

/// All experts of one layer, kept as the file's quantized blocks and decoded per use. In the file
/// this was written for, layers 0..20 are NVFP4 with a per-expert scale and the last four are Q5_K
/// (gate|up) and Q8_0 (down) with none.
struct Experts {
    /// `[n_expert][2*ff rows][d cols]`: rows `0..ff` are the gate, `ff..2ff` the up projection.
    gate_up: Vec<u8>,
    gate_up_ty: u32,
    /// `[n_expert][d rows][ff cols]`.
    down: Vec<u8>,
    down_ty: u32,
    /// Per-expert output scale (`*.scale`), 1.0 where the file has none.
    gate_up_scale: Vec<f32>,
    down_scale: Vec<f32>,
}

struct Layer {
    swa: bool,
    n_head: usize,
    n_head_kv: usize,
    wq: Mat, wk: Mat, wv: Mat, wo: Mat, gate: Mat, rel: Mat, sink: Mat,
    /// `[head_dim, n_head]`, `[n_rel, n_head]`.
    q_clip: Vec<f32>, rel_clip: Vec<f32>,
    /// `[n_rel, extent]`: column `d` is the bias direction for distance `d`.
    rel_bias: Vec<f32>, extent: usize,
    /// `[n_conv, channels]` each: tap `n_conv - 1` multiplies the current token.
    k_conv: Vec<f32>, v_conv: Vec<f32>, post_conv: Vec<f32>, ffn_conv: Vec<f32>,
    /// Window layers: one norm. Full layers: three, and input-dependent conv taps.
    attn_norm: Option<Vec<f32>>,
    qkv_norm: Option<[Vec<f32>; 3]>,
    conv_proj: Option<(Mat, Mat)>,
    /// `[n_queries, d]`; absent on layer 0.
    attn_res_query: Option<Vec<f32>>,
    ffn_res_query: Vec<f32>,
    ffn_norm: Vec<f32>,
    router: Mat,
    sel_bias: Option<Vec<f32>>,
    experts: Experts,
}

/// The loop controllers of one core layer, indexed Q, K, V, FFN.
struct LoopLayer {
    /// `[4, d]`.
    msg_query: Vec<f32>,
    down: [Mat; 4], gain: [Mat; 4], forget: [Mat; 4],
}

pub struct Cfg {
    /// Physical layers (what the file holds).
    pub n_layer: usize,
    /// Cache slots: `n_layer + (n_pass - 1) * (loop_end - loop_start)`.
    pub n_slot: usize,
    pub d: usize,
    /// The UNPADDED vocabulary: what the tokenizer has and what a logits row holds.
    pub n_vocab: usize,
    pub n_vocab_padded: usize,
    pub eps: f32,
    pub head_dim: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_ff: usize,
    pub expert_weights_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub n_swa: usize,
    pub conv_l: usize,
    pub n_rel: usize,
    pub rel_extent: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_scale_floor: f32,
    pub log_scale_alpha: f32,
    pub softcap: f32,
    pub block_size: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub n_pass: usize,
    pub gate_rank: usize,
    /// Per cache slot: whether its layer attends a window.
    window: Vec<bool>,
}

impl Cfg {
    /// The place of cache slot `il` in the order the layer visits run: the prelude and the first pass
    /// own the slots of their layers, the later passes the slots past the physical layers, and the
    /// coda, whose slots come before those, runs last.
    fn visit_of(&self, il: usize) -> usize {
        let extra = self.n_slot - self.n_layer;
        if il < self.loop_end { il } else if il < self.n_layer { il + extra } else { il - (self.n_layer - self.loop_end) }
    }
}

/// One cache slot: a layer visit's KV rows and the last `conv_l - 1` inputs of its four convolutions.
struct Slot {
    k: Vec<f32>, v: Vec<f32>,
    /// Position of row 0 of `k`/`v` (window layers drop rows that can never be attended again).
    base: usize,
    conv: [Vec<f32>; 4],
}

/// One sequence's share of a pass: its cache slot for this layer visit, the position of its first
/// row, and how many consecutive rows are its own. A pass over one sequence has one of these; a
/// batched decode step has one per sequence, each with one row.
struct Seq<'a> { slot: &'a mut Slot, pos0: usize, n: usize }

/// Per-sequence state.
pub struct Cache {
    pub pos: usize,
    /// The host path's state.
    slots: Vec<Slot>,
    /// The device path's, made by the first pass over a model on a device.
    dev: Option<dev::DevCache>,
    /// Which slots are window layers' (for [`Cache::kv_bytes`]).
    window: Vec<bool>,
}

impl Cache {
    pub fn new(cfg: &Cfg) -> Cache {
        Cache { pos: 0, dev: None, window: cfg.window.clone(), slots: (0..cfg.n_slot).map(|_| Slot {
            k: Vec::new(), v: Vec::new(), base: 0,
            conv: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        }).collect() }
    }
    /// Bytes held for the K/V rows (on the device: the buffers, which grow by doubling).
    pub fn kv_bytes(&self) -> usize {
        self.slots.iter().map(|s| (s.k.len() + s.v.len()) * 4).sum::<usize>()
            + self.dev.as_ref().map_or(0, |d| d.kv_bytes(|il| if self.window[il] { 0 } else { 1 }))
    }
}

pub struct Inkling2 {
    pub cfg: Cfg,
    layers: Vec<Layer>,
    loops: Vec<LoopLayer>,
    tok_norm: Vec<f32>,
    out_norm: Vec<f32>,
    out_res_query: Vec<f32>,
    /// Only the first `n_vocab` (unpadded) rows: the padded rows are cut from the logits anyway.
    head: Mat,
    embd_ty: u32,
    embd_raw: crate::toktable::TokTable,
    /// The device path, or `None` on the host path.
    dev: Option<Box<dev::Dev>>,
    /// Routing decisions recorded or imposed (see [`Routes`]).
    routes: Option<Routes>,
    /// Imitate what ggml's CPU backend does to activations before a matmul (Q8_0 blocks for Q8_0 and
    /// NVFP4 weights, BF16 for BF16 weights). OFF by default: it only adds rounding. It exists to
    /// show that what separates this runtime from the reference's CPU numbers is that rounding and
    /// nothing else. Set by `FERRIC_INKLING2_REF_EMU=1` at load, or directly.
    pub ref_emulation: bool,
    /// With `ref_emulation`: also round Q, K and V to f16 for attention, as the reference's flash
    /// attention kernel does (`FERRIC_INKLING2_REF_EMU=2`). Its f16 dot product also ACCUMULATES in
    /// half precision on ARM, which is not imitated, so this only gets closer, not equal.
    pub ref_emulation_f16: bool,
    /// Never drop window-layer rows (`FERRIC_INKLING2_KEEP_ALL=1`): the control for the check that
    /// dropping rows a window can no longer reach changes nothing.
    keep_all: bool,
    /// Optional per-layer-visit trace on stderr (`FERRIC_INKLING2_TRACE=1`): sums of the last row.
    trace: bool,
}

static IN_FILE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Whether models loaded from now on leave their experts in the model file, when weights stay there at all
/// (`qwen35::file_weights`): 13.8 of Inkling-2-Mini's 15 GB, for less than half its speed. Off by default, unless
/// `FERRIC_INKLING2_FILE=1`: with all of them in memory a decoded token is one readback, and this takes one
/// for each of its 48 layer visits, since a span can only be bound once its expert is known.
pub fn leave_experts_in_file(on: bool) { IN_FILE.store(on, std::sync::atomic::Ordering::Relaxed); }
fn experts_in_file() -> bool {
    IN_FILE.load(std::sync::atomic::Ordering::Relaxed) || std::env::var("FERRIC_INKLING2_FILE").is_ok_and(|v| v == "1")
}

// ---------------------------------------------------------------------------------------------
// where the time goes

/// Seconds spent, and how many times, since the last [`prof_take`]: encoding the device's work, waiting
/// for it (each a round trip), experts on the host, and the whole forward. Read by
/// `examples/inkling2_logits.rs` under `FERRIC_INKLING2_PROF=1`.
static PROF: [[std::sync::atomic::AtomicU64; 2]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 4];
pub const PROF_NAMES: [&str; 4] = ["encode", "wait for the device", "experts (host)", "forward"];
const P_ENCODE: usize = 0;
const P_WAIT: usize = 1;
const P_HOST_EXPERTS: usize = 2;
const P_FORWARD: usize = 3;

fn prof_add(slot: usize, d: std::time::Duration) {
    PROF[slot][0].fetch_add(d.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    PROF[slot][1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The counters of [`PROF_NAMES`] as (seconds, times), reset to zero.
pub fn prof_take() -> [(f64, u64); 4] {
    std::array::from_fn(|i| {
        let take = |j: usize| PROF[i][j].swap(0, std::sync::atomic::Ordering::Relaxed);
        (take(0) as f64 * 1e-9, take(1))
    })
}

// ---------------------------------------------------------------------------------------------
// routing decisions, recorded and imposed

/// The 8 best of 128 experts is a discontinuity: two runs that agree to seven digits take different
/// experts wherever two scores are closer than that, and differ in the second digit on that row and,
/// through the convolutions and the cache, on later ones. To compare the arithmetic of two runs and
/// their choices separately, a run can
/// - write every decision (`FERRIC_INKLING2_ROUTER=<file>`): per layer visit and position the visit
///   (u32, in the order visits run), the position (u32), the experts its own router takes (u32 each, in
///   the order of [`taken`]) and the selection score of every expert (f32 each: sigmoid + bias), all
///   little-endian; with another run's routing imposed this is still what this run WOULD have taken;
/// - take the experts from such a file (`FERRIC_INKLING2_ROUTES_FROM=<file>`), its weights still being
///   this run's own scores. A position the file does not cover is routed normally, and one where both
///   agree is untouched: the order in which this run adds up its experts stays its own, so imposing what
///   it would have chosen anyway changes no bit.
///
/// The reference writes the same layout (`refgen/inkling2_trace --router`), and
/// `scripts/qwen4exp_router.py` compares two files. One sequence at a time: a pass over several
/// records and imposes nothing.
struct Routes {
    record: Option<std::sync::Mutex<Box<dyn std::io::Write + Send>>>,
    force: Option<HashMap<(u32, u32), Vec<u32>>>,
}

impl Routes {
    fn from_env(n_used: usize, n_expert: usize) -> Result<Option<Routes>, String> {
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        Routes::open(var("FERRIC_INKLING2_ROUTER"), var("FERRIC_INKLING2_ROUTES_FROM"), n_used, n_expert)
    }
    fn open(record: Option<String>, impose: Option<String>, n_used: usize, n_expert: usize) -> Result<Option<Routes>, String> {
        let record = match record {
            Some(p) => {
                let f = std::fs::File::create(&p).map_err(|e| format!("inkling2: {p}: {e}"))?;
                Some(std::sync::Mutex::new(Box::new(std::io::BufWriter::new(f)) as Box<dyn std::io::Write + Send>))
            }
            None => None,
        };
        let force = match impose {
            Some(p) => {
                let b = std::fs::read(&p).map_err(|e| format!("inkling2: {p}: {e}"))?;
                Some(Routes::parse(&b, n_used, n_expert).map_err(|e| format!("inkling2: {p} {e}"))?)
            }
            None => None,
        };
        Ok((record.is_some() || force.is_some()).then_some(Routes { record, force }))
    }
    /// The experts of every record, by (visit, position).
    fn parse(b: &[u8], n_used: usize, n_expert: usize) -> Result<HashMap<(u32, u32), Vec<u32>>, String> {
        let rec = 4 * (2 + n_used + n_expert);
        if b.is_empty() || !b.len().is_multiple_of(rec) { return Err(format!("holds {} bytes, not records of {rec}", b.len())); }
        b.chunks_exact(rec).map(|r| {
            let u = |i: usize| u32::from_le_bytes([r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]]);
            let ids: Vec<u32> = (0..n_used).map(|s| u(2 + s)).collect();
            if ids.iter().any(|e| *e as usize >= n_expert) { return Err(format!("names an expert past {n_expert}")); }
            Ok(((u(0), u(1)), ids))
        }).collect()
    }
    fn recording(&self) -> bool { self.record.is_some() }
    fn imposing(&self) -> bool { self.force.is_some() }
    fn forced(&self, visit: usize, pos: usize) -> Option<&[u32]> {
        self.force.as_ref()?.get(&(visit as u32, pos as u32)).map(|v| v.as_slice())
    }
    /// `scores` is `[rows][n_expert]` for consecutive positions from `pos0`.
    fn record(&self, visit: usize, pos0: usize, scores: &[f32], n_expert: usize, n_used: usize) {
        let Some(w) = &self.record else { return };
        let mut w = w.lock().unwrap_or_else(|e| e.into_inner());
        for (i, s) in scores.chunks_exact(n_expert).enumerate() {
            let head = [visit as u32, (pos0 + i) as u32].into_iter().chain(taken(s, n_used).into_iter().map(|e| e as u32));
            let bytes: Vec<u8> = head.flat_map(|v| v.to_le_bytes()).chain(s.iter().flat_map(|v| v.to_le_bytes())).collect();
            w.write_all(&bytes).expect("FERRIC_INKLING2_ROUTER: write");
        }
    }
}

/// Experts by selection score, best first, ties to the lower id.
fn ranked(scores: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    order
}

/// The `n` experts a router takes, in the order their outputs are summed: ggml's top-k hands back its first
/// two results swapped ("the order is not important"), and this keeps that.
fn taken(scores: &[f32], n: usize) -> Vec<usize> {
    let mut o = ranked(scores);
    o.truncate(n);
    if n > 1 { o.swap(0, 1); }
    o
}

/// Whether `FERRIC_INKLING2_RESYNC` is set (see `Inkling2::resync`).
fn resync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FERRIC_INKLING2_RESYNC").is_ok())
}

// ---------------------------------------------------------------------------------------------
// threads

fn n_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        if cfg!(target_arch = "wasm32") { return 1; }
        let avail = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        std::env::var("FERRIC_INKLING2_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(avail.min(24)).max(1)
    })
}

/// `f(0..n)` on a few threads, results in index order.
fn par_map<R: Send, F: Fn(usize) -> R + Sync>(n: usize, f: F) -> Vec<R> {
    let nt = n_threads().min(n);
    if nt <= 1 { return (0..n).map(f).collect(); }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: std::sync::Mutex<Vec<Option<R>>> = std::sync::Mutex::new((0..n).map(|_| None).collect());
    std::thread::scope(|s| {
        for _ in 0..nt {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n { break; }
                let r = f(i);
                out.lock().unwrap()[i] = Some(r);
            });
        }
    });
    out.into_inner().unwrap().into_iter().map(|o| o.expect("par_map job")).collect()
}

// ---------------------------------------------------------------------------------------------
// kernels

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0f32; 16];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..16 { acc[i] += x[i] * y[i]; }
    }
    let mut s = 0f32;
    for v in acc { s += v; }
    for (x, y) in ra.iter().zip(rb) { s += x * y; }
    s
}

/// `out[t][r] = W[r] . x[t]`, `x` is `[t, cols]`, result `[t, rows]`.
fn matmul(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let t = x.len() / cols;
    debug_assert_eq!(x.len(), t * cols);
    debug_assert_eq!(w.len(), rows * cols);
    let nt = n_threads();
    if nt <= 1 || (t * rows * cols) < (1 << 22) {
        let mut out = vec![0f32; t * rows];
        for r in 0..rows {
            let wr = &w[r * cols..(r + 1) * cols];
            for i in 0..t { out[i * rows + r] = dot(wr, &x[i * cols..(i + 1) * cols]); }
        }
        return out;
    }
    if t >= nt {
        // Token blocks: a block's inputs stay in cache while every weight row passes once.
        const TB: usize = 8;
        let jobs = t.div_ceil(TB);
        let parts = par_map(jobs, |j| {
            let (t0, t1) = (j * TB, ((j + 1) * TB).min(t));
            let mut o = vec![0f32; (t1 - t0) * rows];
            for r in 0..rows {
                let wr = &w[r * cols..(r + 1) * cols];
                for i in t0..t1 { o[(i - t0) * rows + r] = dot(wr, &x[i * cols..(i + 1) * cols]); }
            }
            o
        });
        return parts.concat();
    }
    // Few tokens: split the rows.
    let rc = rows.div_ceil(nt * 2).max(1);
    let jobs = rows.div_ceil(rc);
    let parts = par_map(jobs, |j| {
        let (r0, r1) = (j * rc, ((j + 1) * rc).min(rows));
        let mut o = vec![0f32; (r1 - r0) * t];
        for r in r0..r1 {
            let wr = &w[r * cols..(r + 1) * cols];
            for i in 0..t { o[(r - r0) * t + i] = dot(wr, &x[i * cols..(i + 1) * cols]); }
        }
        o
    });
    let mut out = vec![0f32; t * rows];
    for (j, p) in parts.iter().enumerate() {
        let r0 = j * rc;
        for (k, v) in p.iter().enumerate() { out[(k % t) * rows + r0 + k / t] = *v; }
    }
    out
}

/// ggml `quantize_row_q8_0` followed by its decode: per 32 values, `d = f16(amax / 127)`, codes
/// rounded to nearest-even from `x * (127 / amax)`.
fn q8_roundtrip(x: &mut [f32]) {
    for b in x.chunks_mut(32) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let dq = half_round(d);
        for v in b.iter_mut() { *v = (*v * id).round_ties_even() * dq; }
    }
}

/// f32 -> IEEE half -> f32, round to nearest even (what `GGML_CPU_FP32_TO_FP16` does on ARM).
pub(crate) fn half_round(x: f32) -> f32 {
    let b = x.to_bits();
    let sign = b & 0x8000_0000;
    let a = f32::from_bits(b & 0x7fff_ffff);
    if a == 0.0 || !a.is_finite() { return x; }
    if a >= 65520.0 { return f32::from_bits(sign | 0x7f80_0000); }
    // Spacing of halves near `a`: 2^(e-10) for normal halves, 2^-24 below 2^-14.
    let e = ((a.to_bits() >> 23) as i32 - 127).max(-14);
    let ulp = f32::from_bits(((e - 10 + 127) as u32) << 23);
    let r = (a / ulp).round_ties_even() * ulp;
    f32::from_bits(r.to_bits() | sign)
}

/// `ggml_compute_fp32_to_bf16` and back.
fn bf16_roundtrip(x: &mut [f32]) {
    for v in x.iter_mut() {
        let u = v.to_bits();
        if (u & 0x7fff_ffff) > 0x7f80_0000 { continue; }
        *v = f32::from_bits((u.wrapping_add(0x7fff + ((u >> 16) & 1)) >> 16) << 16);
    }
}

/// E2M1 doubled, ggml's `kvalues_mxfp4`.
const KV: [f32; 16] = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0];

/// ggml `quantize_row_q8_K_ref` followed by its decode: per 256 values, `iscale = -127 / max` where
/// `max` is the (signed) value of largest magnitude, codes `min(127, round(iscale * x))`.
fn q8k_roundtrip(x: &mut [f32]) {
    for b in x.chunks_mut(256) {
        let (mut max, mut amax) = (0f32, 0f32);
        for &v in b.iter() { if v.abs() > amax { amax = v.abs(); max = v; } }
        if amax == 0.0 { continue; }
        let iscale = -127.0 / max;
        let d = 1.0 / iscale;
        for v in b.iter_mut() { *v = d * (iscale * *v).round_ties_even().min(127.0); }
    }
}

/// Decode one expert's blocks of ggml type `ty` into `out`.
fn deq_expert(raw: &[u8], ty: u32, out: &mut [f32]) {
    if ty == 40 { return deq_nvfp4_into(raw, out); }
    out.copy_from_slice(&ferric_gguf::deq_raw(raw, out.len(), ty).expect("expert decode"));
}

/// Decode NVFP4 blocks (36 bytes per 64 values) into `out`.
fn deq_nvfp4_into(raw: &[u8], out: &mut [f32]) {
    debug_assert_eq!(raw.len() / 36 * 64, out.len());
    for (blk, o) in raw.as_chunks::<36>().0.iter().zip(out.as_chunks_mut::<64>().0.iter_mut()) {
        for s in 0..4 {
            let d = ferric_gguf::more_quants::ue4m3_to_f32(blk[s]);
            let qs = &blk[4 + s * 8..12 + s * 8];
            let y = &mut o[s * 16..s * 16 + 16];
            for j in 0..8 {
                y[j] = KV[(qs[j] & 0x0F) as usize] * d;
                y[j + 8] = KV[(qs[j] >> 4) as usize] * d;
            }
        }
    }
}

/// ggml `rms_norm` (+ the fused weight): the sum of squares is accumulated in f64 from f32 squares.
fn rms_rows(x: &[f32], n: usize, w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (xi, oi) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        let mut sum = 0f64;
        for &v in xi { sum += (v * v) as f64; }
        let mean = (sum / n as f64) as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        match w {
            Some(w) => for i in 0..n { oi[i] = xi[i] * scale * w[i]; },
            None => for i in 0..n { oi[i] = xi[i] * scale; },
        }
    }
    out
}

/// The reference's `clip`: rows of `n` scaled down to an L2 norm of at most `thr`, after an optional
/// per-channel scale. `x * thr / max(|x|, thr)` as `l2_norm(x, thr) * thr`.
fn clip_rows(x: &mut [f32], n: usize, scale: Option<&[f32]>, thr: f32) {
    for (ri, row) in x.chunks_exact_mut(n).enumerate() {
        if let Some(s) = scale {
            let s = &s[(ri * n) % s.len()..];
            for i in 0..n { row[i] *= s[i]; }
        }
        let mut sum = 0f64;
        for &v in row.iter() { sum += (v * v) as f64; }
        let k = 1.0 / (sum.sqrt() as f32).max(thr);
        for v in row.iter_mut() { *v = *v * k * thr; }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

impl Mat {
    fn load(g: &impl GgufSource, name: &str, rows: usize, cols: usize) -> Result<Mat, String> {
        Mat::load_as(g, name, rows, cols, true)
    }
    /// `keep = false` checks the shape and leaves the values to the device carrier.
    fn load_as(g: &impl GgufSource, name: &str, rows: usize, cols: usize, keep: bool) -> Result<Mat, String> {
        let t = g.tensor(name).ok_or_else(|| format!("inkling2: missing tensor {name}"))?;
        let dims: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
        let (c, r) = (dims[0], dims.get(1).copied().unwrap_or(1));
        if c != cols || r != rows || dims.len() > 2 {
            return Err(format!("inkling2: {name} is {dims:?}, expected ({cols}, {rows})"));
        }
        Ok(Mat { w: if keep { g.dequant(name)? } else { Vec::new() }, rows, cols, kind: kind_of(t.ggml_type) })
    }
}

fn vec_of(g: &impl GgufSource, name: &str, dims: &[usize]) -> Result<Vec<f32>, String> {
    let t = g.tensor(name).ok_or_else(|| format!("inkling2: missing tensor {name}"))?;
    let got: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
    if got != dims { return Err(format!("inkling2: {name} is {got:?}, expected {dims:?}")); }
    g.dequant(name)
}

impl Inkling2 {
    /// Bytes one sequence's state may take once it has been fed `n` tokens, at f32 (`FERRIC_KVQ` takes
    /// less). `examples/fit_state.rs` holds this against what a real sequence is charged.
    pub fn state_bytes(&self, n: usize) -> u64 {
        let c = &self.cfg;
        let kv = c.head_dim * self.layers[0].n_head_kv * 2;
        let conv = 2 * (c.conv_l - 1) * (kv + 2 * c.d);
        // The device's buffers are powers of two; a window layer's stops at its window and one pass.
        let (full, near) = (n.next_power_of_two().max(256), (c.n_swa + 256).next_power_of_two());
        (c.window.iter().map(|w| kv * if *w { full.min(near) } else { full } + conv).sum::<usize>() * 4) as u64
    }

    /// Load for the host: every multiply on threads. The reference path.
    pub fn load(g: &impl GgufSource) -> Result<Inkling2, String> { Self::load_impl(g, None) }

    /// Load with the forward pass on `ctx`'s device (see the module docs). Takes the host path
    /// instead when `FERRIC_INKLING2_HOST=1`, off Metal unless that is `0`, or when `FERRIC_INKLING2_REF_EMU` asks for the
    /// reference's host rounding, which only the host kernels imitate.
    pub fn load_on(ctx: &Arc<Context>, g: &impl GgufSource) -> Result<Inkling2, String> {
        // The device kernels make their own submissions, outside the limit `ferric_tensor` keeps for drivers
        // that end long ones (2 s on amdgpu), and have been timed on Metal only. Elsewhere the host path
        // is taken until they are; `FERRIC_INKLING2_HOST=0` asks for the device anyway.
        let timed = matches!(format!("{:?}", ctx.backend).as_str(), "Metal" | "BrowserWebGpu");
        let host = std::env::var("FERRIC_INKLING2_HOST").map_or(!timed, |v| v == "1")
            || std::env::var("FERRIC_INKLING2_REF_EMU").is_ok_and(|v| v == "1" || v == "2");
        let generic = std::env::var("FERRIC_INKLING2_GENERIC").is_ok_and(|v| v == "1");
        Self::load_impl(g, if host { None } else { Some((ctx, generic)) })
    }

    /// Whether the forward pass runs on a device.
    pub fn on_device(&self) -> bool { self.dev.is_some() }

    /// Record routing decisions into a file and / or take the experts from one, from here on: what
    /// `FERRIC_INKLING2_ROUTER` and `FERRIC_INKLING2_ROUTES_FROM` do at load (see [`Routes`]). Both `None` turns
    /// it off. A file being recorded is complete once this is called again or the model is dropped.
    pub fn set_routes(&mut self, record: Option<&str>, impose: Option<&str>) -> Result<(), String> {
        self.routes = None;
        self.routes = Routes::open(record.map(String::from), impose.map(String::from), self.cfg.n_expert_used, self.cfg.n_expert)?;
        Ok(())
    }

    /// Device time by stage since the last call, as (stage, runs, seconds). Empty unless
    /// `FERRIC_INKLING2_PROF=2`, which runs every stage as a submission of its own and waits for it: a
    /// stage's share is then visible, and the sum is far more than a normal pass takes.
    pub fn take_stages(&self) -> Vec<(&'static str, u64, f64)> { self.dev.as_ref().map_or_else(Vec::new, |d| d.take_stages()) }

    /// `dev`: the device, and whether to multiply by the projections with the generic packed kernels even when
    /// they are all Q8_0 (what a file with other types gets; `FERRIC_INKLING2_GENERIC=1`).
    fn load_impl(g: &impl GgufSource, dev: Option<(&Arc<Context>, bool)>) -> Result<Inkling2, String> {
        let keep = dev.is_none();
        let md = g.metadata();
        let arch = match md.get("general.architecture") { Some(Meta::Str(s)) => s.clone(), _ => String::new() };
        if arch != "inkling2_loop" {
            return Err(format!("inkling2: general.architecture is {arch:?}; this runtime reads inkling2_loop \
                                (the loop-free inkling2 has had no file to check against)"));
        }
        let key = |k: &str| format!("{arch}.{k}");
        let u = |k: &str| match md.get(&key(k)) {
            Some(Meta::U(v)) => Ok(*v as usize), Some(Meta::I(v)) => Ok(*v as usize),
            _ => Err(format!("inkling2: missing {arch}.{k}")) };
        let f = |k: &str| match md.get(&key(k)) {
            Some(Meta::F(v)) => Ok(*v as f32), _ => Err(format!("inkling2: missing {arch}.{k}")) };
        let per_layer = |k: &str, n: usize| -> Result<Vec<usize>, String> {
            match md.get(&key(k)) {
                Some(Meta::Arr(v)) if v.len() == n => Ok(v.iter().map(|m| match m {
                    Meta::U(x) => *x as usize, Meta::I(x) => *x as usize, _ => 0 }).collect()),
                Some(Meta::U(v)) => Ok(vec![*v as usize; n]),
                _ => Err(format!("inkling2: {arch}.{k} is missing or does not cover {n} layers")),
            }
        };
        let n_layer = u("block_count")?;
        let d = u("embedding_length")?;
        let eps = f("attention.layer_norm_rms_epsilon")?;
        let n_head = per_layer("attention.head_count", n_layer)?;
        let n_head_kv = per_layer("attention.head_count_kv", n_layer)?;
        let head_dim = u("attention.key_length")?;
        if u("attention.value_length")? != head_dim {
            return Err("inkling2: key and value head widths differ".into());
        }
        let n_expert = u("expert_count")?;
        let n_used = per_layer("expert_used_count", n_layer)?;
        let ffs = per_layer("expert_feed_forward_length", n_layer)?;
        let (n_expert_used, expert_ff) = (n_used[0], ffs[0]);
        if n_used.iter().any(|&x| x != n_expert_used) || ffs.iter().any(|&x| x != expert_ff) {
            return Err("inkling2: per-layer expert counts or widths differ; not supported".into());
        }
        if n_expert_used == 0 || n_expert_used > n_expert || expert_ff == 0 {
            return Err("inkling2: invalid expert dimensions".into());
        }
        let n_swa = u("attention.sliding_window")?;
        let swa: Vec<bool> = match md.get(&key("attention.sliding_window_pattern")) {
            Some(Meta::Arr(v)) if v.len() == n_layer => v.iter().map(|m| match m {
                Meta::Bool(b) => *b, Meta::U(x) => *x != 0, Meta::I(x) => *x != 0, _ => false }).collect(),
            _ => return Err(format!("inkling2: attention.sliding_window_pattern must cover {n_layer} layers")),
        };
        let conv_l = u("shortconv.l_cache")?;
        let n_rel = u("attention.relative_length")?;
        let rel_extent = u("attention.relative_extent")?;
        let qk_clip = f("attention.qk_clip")?;
        let rel_clip = f("attention.relative_clip")?;
        let log_scale_floor = u("attention.log_scale_floor")? as f32;
        let log_scale_alpha = f("attention.log_scale_alpha")?;
        let block_size = u("attn_res.block_size")?;
        let n_vocab_padded = u("vocab_size")?;
        let n_vocab = u("vocab_size_unpadded")?;
        let situ_beta = f("activation.situ_beta")?;
        let situ_linear_beta = f("activation.situ_linear_beta")?;
        let expert_weights_scale = f("expert_weights_scale").unwrap_or(0.0);
        let softcap = f("final_logit_softcapping").unwrap_or(0.0);
        let loop_start = u("loop.start")?;
        let loop_end = u("loop.end")?;
        let n_pass = u("loop.count")?;
        let gate_rank = u("loop.gate_rank")?;
        if matches!(md.get(&key("loop.varying")), Some(Meta::Bool(true))) {
            return Err("inkling2: loop.varying = true (a pass count chosen at run time) is not implemented".into());
        }
        if n_rel == 0 || rel_extent == 0 || n_swa == 0 || block_size == 0 || !(2..=64).contains(&conv_l)
            || n_vocab == 0 || n_vocab > n_vocab_padded {
            return Err("inkling2: invalid dimensions, vocabulary, or layer pattern".into());
        }
        for v in [eps, qk_clip, rel_clip, situ_beta, situ_linear_beta] {
            if !v.is_finite() || v <= 0.0 {
                return Err("inkling2: normalization, clipping and scaling parameters must be finite and positive".into());
            }
        }
        if !log_scale_alpha.is_finite() || log_scale_alpha < 0.0 { return Err("inkling2: invalid logarithmic scale".into()); }
        if n_pass < 2 || gate_rank == 0 || loop_start == 0 || loop_start >= loop_end || loop_end > n_layer
            || !loop_start.is_multiple_of(block_size) || !loop_end.is_multiple_of(block_size) {
            return Err(format!("inkling2_loop: invalid loop core [{loop_start}, {loop_end}) with block size \
                                {block_size}, {n_pass} passes or gate rank {gate_rank} for {n_layer} layers"));
        }
        match md.get("tokenizer.ggml.tokens") {
            Some(Meta::Arr(v)) if v.len() == n_vocab => {}
            Some(Meta::Arr(v)) => return Err(format!("inkling2: the tokenizer has {} tokens, the unpadded \
                                                      vocabulary {n_vocab}", v.len())),
            _ => {}
        }
        let n_slot = n_layer + (n_pass - 1) * (loop_end - loop_start);

        if dev.is_some() && n_expert_used > 8 {
            return Err(format!("inkling2: {n_expert_used} experts per token; the device kernels take at most 8 \
                                (FERRIC_INKLING2_HOST=1 runs it on the host)"));
        }
        let mut layers = Vec::with_capacity(n_layer);
        let mut dev_layers: Vec<dev::DevLayer> = Vec::new();
        let mut host_experts: Vec<(usize, u32, u32)> = Vec::new();
        for il in 0..n_layer {
            let b = |s: &str| format!("blk.{il}.{s}");
            let (nh, nkv) = (n_head[il], n_head_kv[il]);
            if nkv == 0 || nh % nkv != 0 { return Err("inkling2: invalid attention dimensions".into()); }
            let kd = head_dim * nkv;
            let extent = if swa[il] { n_swa } else { rel_extent };
            let conv = |s: &str, ch: usize| vec_of(g, &b(s), &[conv_l, ch]);
            let (attn_norm, qkv_norm, conv_proj) = if swa[il] {
                (Some(vec_of(g, &b("attn_norm.weight"), &[d])?), None, None)
            } else {
                (None,
                 Some([vec_of(g, &b("attn_q_inp_norm.weight"), &[d])?,
                       vec_of(g, &b("attn_k_inp_norm.weight"), &[d])?,
                       vec_of(g, &b("attn_v_inp_norm.weight"), &[d])?]),
                 Some((Mat::load(g, &b("attn_k_conv_proj.weight"), conv_l * nkv, d)?,
                       Mat::load(g, &b("attn_v_conv_proj.weight"), conv_l * nkv, d)?)))
            };
            let attn_res_query = if il > 0 {
                Some(vec_of(g, &b("attn_res_query.weight"), &if swa[il] { vec![d] } else { vec![d, 3] })?)
            } else { None };
            // Left in the file where that was asked for and the device can read them there.
            let stay = dev.is_some_and(|(ctx, _)| file::FileExperts::can_open(ctx, g, il, n_expert_used, (n_expert, expert_ff, d)));
            let ex = |name: &str, rows: usize, cols: usize| -> Result<(Vec<u8>, u32, Vec<f32>), String> {
                let wn = b(&format!("{name}.weight"));
                let t = g.tensor(&wn).ok_or_else(|| format!("inkling2: missing tensor {wn}"))?;
                let dims: Vec<usize> = t.dims.iter().map(|&x| x as usize).collect();
                if dims != [cols, rows, n_expert] {
                    return Err(format!("inkling2: {wn} is {dims:?}, expected ({cols}, {rows}, {n_expert})"));
                }
                // A row must be whole blocks, or one expert's rows could not be addressed by offset.
                let row = ferric_gguf::type_size(t.ggml_type, cols)
                    .map_err(|e| format!("inkling2: {wn} (ggml type {}): {e}", t.ggml_type))?;
                let ty = t.ggml_type;
                let raw = if stay { Vec::new() } else { g.raw(&wn)? };
                if !stay && raw.len() != n_expert * rows * row {
                    return Err(format!("inkling2: {wn} holds {} bytes, its shape says {}", raw.len(),
                                       n_expert * rows * row));
                }
                let sn = b(&format!("{name}.scale"));
                let scale = match g.tensor(&sn) {
                    Some(st) => {
                        if st.ggml_type != 0 { return Err(format!("inkling2: scale tensor {sn} must be F32")); }
                        vec_of(g, &sn, &[n_expert])?
                    }
                    None => vec![1.0; n_expert],
                };
                Ok((raw, ty, scale))
            };
            let (mut gate_up, gate_up_ty, gate_up_scale) = ex("ffn_gate_up_exps", 2 * expert_ff, d)?;
            let (mut down, down_ty, down_scale) = ex("ffn_down_exps", d, expert_ff)?;
            if let Some((ctx, generic)) = dev {
                let dl = dev::DevLayer::load(ctx, g, il, stay, generic, (&gate_up, gate_up_ty, &gate_up_scale), (&down, down_ty), (n_expert, expert_ff, d))?;
                if dl.has_experts() { (gate_up, down) = (Vec::new(), Vec::new()); } else { host_experts.push((il, gate_up_ty, down_ty)); }
                dev_layers.push(dl);
                // A long burst of buffer creation can lose contents on Metal (`Context::flush`).
                ctx.flush();
            }
            layers.push(Layer {
                swa: swa[il], n_head: nh, n_head_kv: nkv,
                wq: Mat::load_as(g, &b("attn_q.weight"), head_dim * nh, d, keep)?,
                wk: Mat::load_as(g, &b("attn_k.weight"), kd, d, keep)?,
                wv: Mat::load_as(g, &b("attn_v.weight"), kd, d, keep)?,
                wo: Mat::load_as(g, &b("attn_output.weight"), d, head_dim * nh, keep)?,
                gate: Mat::load_as(g, &b("attn_gate.weight"), head_dim * nh, d, keep)?,
                rel: Mat::load_as(g, &b("attn_rel.weight"), n_rel * nh, d, keep)?,
                sink: Mat::load(g, &b("attn_sink_proj.weight"), nh, d)?,
                q_clip: vec_of(g, &b("attn_q_clip.weight"), &[head_dim, nh])?,
                rel_clip: vec_of(g, &b("attn_rel_clip.weight"), &[n_rel, nh])?,
                rel_bias: vec_of(g, &b("attn_rel_bias.weight"), &[n_rel, extent])?, extent,
                k_conv: conv("attn_k_conv.weight", kd)?, v_conv: conv("attn_v_conv.weight", kd)?,
                post_conv: conv("attn_post_conv.weight", d)?, ffn_conv: conv("ffn_post_conv.weight", d)?,
                attn_norm, qkv_norm, conv_proj, attn_res_query,
                ffn_res_query: vec_of(g, &b("ffn_res_query.weight"), &[d])?,
                ffn_norm: vec_of(g, &b("ffn_norm.weight"), &[d])?,
                router: Mat::load(g, &b("ffn_gate_inp.weight"), n_expert, d)?,
                sel_bias: match g.tensor(&b("exp_probs_b.bias")) {
                    Some(_) => Some(vec_of(g, &b("exp_probs_b.bias"), &[n_expert])?), None => None },
                experts: Experts { gate_up, gate_up_ty, down, down_ty, gate_up_scale, down_scale },
            });
        }
        let mut loops = Vec::with_capacity(loop_end - loop_start);
        for il in loop_start..loop_end {
            let m = |c: &str, kind: &str, rows: usize, cols: usize|
                Mat::load(g, &format!("blk.{il}.loop_{c}_ctrl_{kind}.weight"), rows, cols);
            let set = |kind: &str, rows: usize, cols: usize| -> Result<[Mat; 4], String> {
                Ok([m("q", kind, rows, cols)?, m("k", kind, rows, cols)?, m("v", kind, rows, cols)?, m("ffn", kind, rows, cols)?])
            };
            loops.push(LoopLayer {
                msg_query: vec_of(g, &format!("blk.{il}.loop_msg_query.weight"), &[d, 4])?,
                down: set("down", gate_rank, 2 * d)?,
                gain: set("gain", d, gate_rank)?,
                forget: set("forget", d, gate_rank)?,
            });
        }
        // The head: only the rows a logits row keeps.
        let ht = g.tensor("output.weight").ok_or("inkling2: missing output.weight")?;
        if ht.dims != [d as u64, n_vocab_padded as u64] { return Err("inkling2: output.weight has the wrong shape".into()); }
        let mut hw = if keep { g.dequant("output.weight")? } else { Vec::new() };
        hw.truncate(n_vocab * d);
        hw.shrink_to_fit();
        let window: Vec<bool> = (0..n_slot).map(|il| swa[if il < n_layer { il } else { loop_start + (il - n_layer) % (loop_end - loop_start) }]).collect();
        let cfg = Cfg { n_layer, n_slot, d, n_vocab, n_vocab_padded, eps, head_dim, n_expert, n_expert_used, expert_ff,
                        expert_weights_scale, situ_beta, situ_linear_beta, n_swa, conv_l, n_rel, rel_extent, qk_clip,
                        rel_clip, log_scale_floor, log_scale_alpha, softcap, block_size, loop_start, loop_end, n_pass,
                        gate_rank, window };
        let (out_norm, out_res_query) = (vec_of(g, "output_norm.weight", &[d])?, vec_of(g, "output_res_query.weight", &[d])?);
        let keep_all = std::env::var("FERRIC_INKLING2_KEEP_ALL").is_ok_and(|v| v == "1");
        let on_device = match dev {
            Some((ctx, _)) => {
                if !host_experts.is_empty() {
                    eprintln!("inkling2: the experts of {} of {n_layer} layers run on the host: no slab kernel for their \
                               block types, or a slab past the {} MiB one binding holds (layer, gate|up type, down type): \
                               {host_experts:?}", host_experts.len(), ctx.max_binding >> 20);
                }
                let head = if QMatrix::block_bytes(ht.ggml_type).is_some() {
                    let row = ferric_gguf::type_size(ht.ggml_type, d)?;
                    QMatrix::from_bytes(ctx, &g.raw("output.weight")?[..n_vocab * row], ht.ggml_type, n_vocab, d)?
                } else {
                    let mut w = g.dequant("output.weight")?;
                    w.truncate(n_vocab * d);
                    QMatrix::from_dense(ctx, &w, n_vocab, d)
                };
                ctx.flush();
                let dv = dev::Dev::build(ctx, &cfg, &layers, &loops, dev_layers, head, &out_res_query, &out_norm, keep_all)
                    .map_err(|e| format!("inkling2: the device kernels cannot run this model ({e}); FERRIC_INKLING2_HOST=1 runs it on the host"))?;
                ctx.flush();
                // What the device now holds.
                loops = Vec::new();
                for l in &mut layers {
                    l.router.w = Vec::new();
                    if let Some((k, v)) = &mut l.conv_proj { (k.w, v.w) = (Vec::new(), Vec::new()); }
                }
                Some(Box::new(dv))
            }
            None => None,
        };
        let et = g.tensor("token_embd.weight").ok_or("inkling2: missing token_embd.weight")?;
        if et.dims != [d as u64, n_vocab_padded as u64] { return Err("inkling2: token_embd.weight has the wrong shape".into()); }
        Ok(Inkling2 {
            routes: Routes::from_env(cfg.n_expert_used, cfg.n_expert)?,
            cfg, layers, loops,
            tok_norm: vec_of(g, "token_embd_norm.weight", &[d])?,
            out_norm, out_res_query,
            head: Mat { w: hw, rows: n_vocab, cols: d, kind: kind_of(ht.ggml_type) },
            embd_ty: et.ggml_type,
            embd_raw: crate::toktable::TokTable::load(g, "token_embd.weight")?,
            dev: on_device,
            ref_emulation: keep && std::env::var("FERRIC_INKLING2_REF_EMU").is_ok_and(|v| v == "1" || v == "2"),
            ref_emulation_f16: keep && std::env::var("FERRIC_INKLING2_REF_EMU").is_ok_and(|v| v == "2"),
            keep_all,
            trace: std::env::var("FERRIC_INKLING2_TRACE").is_ok_and(|v| v == "1"),
        })
    }

    /// `W x`, with the activation rounded the way ggml's CPU kernels round it when asked to imitate them.
    fn mm(&self, m: &Mat, x: &[f32]) -> Vec<f32> {
        // ggml hands a matmul to its BLAS backend (f32 activations, no rounding) when the batch, the
        // output width and the input width are all at least 32; seen for the BF16 tap projections.
        let blas = m.kind == WKind::Bf16 && m.rows >= 32 && m.cols >= 32 && x.len() / m.cols >= 32;
        if self.ref_emulation && m.kind != WKind::F32 && !blas {
            let mut xq = x.to_vec();
            act_roundtrip(m.kind, &mut xq);
            return matmul(&m.w, m.rows, m.cols, &xq);
        }
        matmul(&m.w, m.rows, m.cols, x)
    }

    fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let d = self.cfg.d;
        let row = ferric_gguf::type_size(self.embd_ty, d)?;
        let mut v = Vec::with_capacity(tokens.len() * d);
        for &t in tokens {
            if t as usize >= self.cfg.n_vocab {
                return Err(format!("inkling2: token id {t} is outside the vocabulary of {}", self.cfg.n_vocab));
            }
            let o = t as usize * row;
            v.extend(ferric_gguf::deq_raw(&self.embd_raw[o..o + row], d, self.embd_ty)?);
        }
        Ok(rms_rows(&v, d, Some(&self.tok_norm), self.cfg.eps))
    }

    /// Attention over the depth. `blocks` are already normalized block inputs (`[t, d]` each), `cur`
    /// is `[t, d]`, `query` is `[nq, d]`. Returns `[t, nq, d]`.
    fn mix(&self, blocks: &[Vec<f32>], cur: &[f32], query: &[f32]) -> Vec<f32> {
        let d = self.cfg.d;
        let (t, nq, ns) = (cur.len() / d, query.len() / d, blocks.len() + 1);
        let cur_n = rms_rows(cur, d, None, 1e-6);
        let scale = 1.0 / (d as f32).sqrt();
        let mut out = vec![0f32; t * nq * d];
        let mut sc = vec![0f32; ns];
        for i in 0..t {
            let state = |s: usize| -> &[f32] {
                if s + 1 == ns { &cur_n[i * d..(i + 1) * d] } else { &blocks[s][i * d..(i + 1) * d] }
            };
            for q in 0..nq {
                let qv = &query[q * d..(q + 1) * d];
                let mut max = f32::NEG_INFINITY;
                for (s, v) in sc.iter_mut().enumerate() { *v = dot(state(s), qv) * scale; max = max.max(*v); }
                let mut sum = 0f64;
                for v in sc.iter_mut() { *v = (*v - max).exp(); sum += *v as f64; }
                let inv = (1.0 / sum) as f32;
                let o = &mut out[(i * nq + q) * d..(i * nq + q + 1) * d];
                for (s, &p) in sc.iter().enumerate() {
                    let p = p * inv;
                    for (a, b) in o.iter_mut().zip(state(s)) { *a += p * b; }
                }
            }
        }
        out
    }

    /// The loop controller: `(1 - forget) * cur + gain * message`, both gated on `[norm(cur); norm(message)]`.
    fn control(&self, cur: &[f32], message: &[f32], lp: &LoopLayer, c: usize) -> Vec<f32> {
        let d = self.cfg.d;
        let t = cur.len() / d;
        let (cn, mn) = (rms_rows(cur, d, None, 1e-6), rms_rows(message, d, None, 1e-6));
        let mut gate = Vec::with_capacity(t * 2 * d);
        for i in 0..t {
            gate.extend_from_slice(&cn[i * d..(i + 1) * d]);
            gate.extend_from_slice(&mn[i * d..(i + 1) * d]);
        }
        let low = self.mm(&lp.down[c], &gate);
        let gain = self.mm(&lp.gain[c], &low);
        let forget = self.mm(&lp.forget[c], &low);
        (0..cur.len()).map(|i| (cur[i] - forget[i].tanh() * cur[i]) + gain[i].tanh() * message[i]).collect()
    }

    /// Causal short convolution with a residual. `cur` is `[t, ch]`, `weight` is `[ch][n_conv]`,
    /// `dynamic` (full layers) is `[t][head][n_conv]` taps where tap 0 multiplies the current token.
    /// `state` holds the last `n_conv - 1` inputs and is advanced.
    fn convolve(&self, cur: &[f32], ch: usize, weight: &[f32], dynamic: Option<&[f32]>, state: &mut Vec<f32>) -> Vec<f32> {
        let nc = self.cfg.conv_l;
        let t = cur.len() / ch;
        if state.is_empty() { state.resize((nc - 1) * ch, 0.0); }
        let mut x = Vec::with_capacity(state.len() + cur.len());
        x.extend_from_slice(state);
        x.extend_from_slice(cur);
        let mut out = vec![0f32; cur.len()];
        for i in 0..t {
            let o = &mut out[i * ch..(i + 1) * ch];
            for (c, ov) in o.iter_mut().enumerate() {
                let mut s = 0f32;
                for k in 0..nc { s += x[(i + k) * ch + c] * weight[c * nc + k]; }
                *ov = s;
            }
            if let Some(dy) = dynamic {
                let heads = dy.len() / t / nc;
                let per = ch / heads;
                for lag in 0..nc {
                    let win = &x[(i + nc - 1 - lag) * ch..(i + nc - lag) * ch];
                    for (c, ov) in o.iter_mut().enumerate() {
                        *ov += win[c] * dy[(i * heads + c / per) * nc + lag];
                    }
                }
            }
        }
        let k = 1.0 / ((if dynamic.is_some() { 2 } else { 1 } * nc + 1) as f32).sqrt();
        for (o, c) in out.iter_mut().zip(cur) { *o = (*c + *o) * k; }
        let keep = (nc - 1) * ch;
        *state = x[x.len() - keep..].to_vec();
        out
    }

    /// The routed FFN: sigmoid router, top-k by biased score, SiTU experts, weights renormalized. `pos0` is
    /// the position of the first row when the rows are one sequence's (what [`Routes`] goes by).
    fn moe(&self, l: &Layer, x: &[f32], il: usize, pos0: Option<usize>) -> Vec<f32> {
        let c = &self.cfg;
        let (d, ne, nu) = (c.d, c.n_expert, c.n_expert_used);
        let t = x.len() / d;
        let logits = self.mm(&l.router, x);
        self.tr("ffn_moe_logits", il, &logits, ne);
        let visit = c.visit_of(il);
        let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
        let scores: Vec<f32> = match &l.sel_bias {
            Some(b) => probs.chunks_exact(ne).flat_map(|p| p.iter().zip(b).map(|(p, b)| p + b)).collect(),
            None => probs.clone(),
        };
        let routes = self.routes.as_ref().zip(pos0);
        if let Some((r, p)) = routes { r.record(visit, p, &scores, ne, nu); }
        // (token, slot) -> (expert, weight)
        let mut picks = vec![(0usize, 0f32); t * nu];
        for i in 0..t {
            let p = &probs[i * ne..(i + 1) * ne];
            let own = taken(&scores[i * ne..(i + 1) * ne], nu);
            let order: Vec<usize> = match routes.and_then(|(r, p0)| r.forced(visit, p0 + i)) {
                Some(ids) if !own.iter().all(|e| ids.contains(&(*e as u32))) => ids.iter().map(|e| *e as usize).collect(),
                _ => own,
            };
            let mut sum = 0f32;
            for &e in &order { sum += p[e]; }
            let sum = sum + 1e-20;
            for (s, &e) in order.iter().enumerate() {
                let mut w = p[e] / sum;
                if c.expert_weights_scale != 0.0 && c.expert_weights_scale != 1.0 { w *= c.expert_weights_scale; }
                picks[i * nu + s] = (e, w);
            }
        }
        self.trace_pick(il, &scores[(t - 1) * ne..]);
        self.experts_host(l, x, &picks)
    }

    /// Trace one row's routing: the experts taken, and how close the last expert taken was to the first
    /// one left out. A gap of a few 1e-7 is one that another order of additions upstream can turn around.
    fn trace_pick(&self, il: usize, scores: &[f32]) {
        let nu = self.cfg.n_expert_used;
        if !self.trace { return; }
        let o = ranked(scores);
        if nu < o.len() { eprintln!("TRACE ffn_moe_gap slot {il} gap {:.3e}", scores[o[nu - 1]] - scores[o[nu]]); }
        eprintln!("TRACE ffn_moe_topk slot {il} ids {:?} scores {:?}", &o[..nu], o[..nu].iter().map(|e| scores[*e]).collect::<Vec<_>>());
    }

    /// The picked experts on the host: `picks[t * slots + s]` is (expert, weight) of row t's slot s.
    fn experts_host(&self, l: &Layer, x: &[f32], picks: &[(usize, f32)]) -> Vec<f32> {
        let c = &self.cfg;
        let (d, ff, nu) = (c.d, c.expert_ff, c.n_expert_used);
        let t = x.len() / d;
        // Group by expert: one decode of an expert serves every token that picked it.
        let mut by_expert: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
        for (k, &(e, _)) in picks.iter().enumerate() { by_expert.entry(e).or_default().push((k / nu, k % nu)); }
        let mut jobs: Vec<(usize, Vec<(usize, usize)>)> = by_expert.into_iter().collect();
        jobs.sort_by_key(|j| j.0);
        let ex = &l.experts;
        let (gu_kind, dn_kind) = (kind_of(ex.gate_up_ty), kind_of(ex.down_ty));
        let xq: Option<Vec<f32>> = self.ref_emulation.then(|| { let mut v = x.to_vec(); act_roundtrip(gu_kind, &mut v); v });
        let xin: &[f32] = xq.as_deref().unwrap_or(x);
        let gu_row = ferric_gguf::type_size(ex.gate_up_ty, d).expect("checked at load");
        let dn_row = ferric_gguf::type_size(ex.down_ty, ff).expect("checked at load");
        let (beta, lb) = (c.situ_beta, c.situ_linear_beta);
        let emu = self.ref_emulation;
        let results = par_map(jobs.len(), |j| {
            let (e, toks) = &jobs[j];
            let mut wgu = vec![0f32; 2 * ff * d];
            deq_expert(&ex.gate_up[e * 2 * ff * gu_row..(e + 1) * 2 * ff * gu_row], ex.gate_up_ty, &mut wgu);
            let mut wdn = vec![0f32; d * ff];
            deq_expert(&ex.down[e * d * dn_row..(e + 1) * d * dn_row], ex.down_ty, &mut wdn);
            let (sg, sd) = (ex.gate_up_scale[*e], ex.down_scale[*e]);
            let mut outs = Vec::with_capacity(toks.len());
            let mut act = vec![0f32; ff];
            for &(i, _) in toks {
                let xi = &xin[i * d..(i + 1) * d];
                for r in 0..ff {
                    let gate = dot(&wgu[r * d..(r + 1) * d], xi) * sg;
                    let mut up = dot(&wgu[(ff + r) * d..(ff + r + 1) * d], xi) * sg;
                    // situ(gate, up) = beta * tanh(gate / beta) * sigmoid(gate) * lb * tanh(up / lb)
                    let a = (gate * (1.0 / beta)).tanh() * beta * sigmoid(gate);
                    if lb > 0.0 { up = (up * (1.0 / lb)).tanh() * lb; }
                    act[r] = a * up;
                }
                if emu { act_roundtrip(dn_kind, &mut act); }
                let o: Vec<f32> = (0..d).map(|r| dot(&wdn[r * ff..(r + 1) * ff], &act) * sd).collect();
                outs.push(o);
            }
            outs
        });
        let mut slots: Vec<Option<Vec<f32>>> = (0..t * nu).map(|_| None).collect();
        for ((_, toks), outs) in jobs.iter().zip(results) {
            for (&(i, s), o) in toks.iter().zip(outs) { slots[i * nu + s] = Some(o); }
        }
        let mut out = vec![0f32; t * d];
        for i in 0..t {
            let o = &mut out[i * d..(i + 1) * d];
            for s in 0..nu {
                let (e, w) = (slots[i * nu + s].as_ref().expect("expert output"), picks[i * nu + s].1);
                if s == 0 { for (a, b) in o.iter_mut().zip(e) { *a = b * w; } }
                else { for (a, b) in o.iter_mut().zip(e) { *a += b * w; } }
            }
        }
        out
    }

    /// A short convolution over every sequence's rows, each with its own history (`which` picks it).
    fn convolve_seqs(&self, cur: &[f32], ch: usize, weight: &[f32], dynamic: Option<&[f32]>, seqs: &mut [Seq],
                     which: usize) -> Vec<f32> {
        let t: usize = seqs.iter().map(|s| s.n).sum();
        let per = dynamic.map_or(0, |dy| dy.len() / t);
        let mut out = Vec::with_capacity(cur.len());
        let mut r0 = 0;
        for s in seqs.iter_mut() {
            let dy = dynamic.map(|dy| &dy[r0 * per..(r0 + s.n) * per]);
            out.extend(self.convolve(&cur[r0 * ch..(r0 + s.n) * ch], ch, weight, dy, &mut s.slot.conv[which]));
            r0 += s.n;
        }
        out
    }

    /// One layer visit. `seqs` are the sequences whose rows `cur` holds, in order, each with its
    /// cache slot for this visit; `il` is that slot's index, `ip` the physical layer. `blocks` holds
    /// the NORMALIZED inputs of the blocks so far. `messages` is `[t, 4, d]` on passes after the first.
    /// Everything but the convolutions, the stored K/V and the positions is per row, so rows of
    /// different sequences never meet.
    fn layer(&self, seqs: &mut [Seq], il: usize, ip: usize, cur: Vec<f32>, blocks: &mut Vec<Vec<f32>>,
             messages: Option<&[f32]>) -> Vec<f32> {
        let c = &self.cfg;
        let l = &self.layers[ip];
        let (d, hd, nh, nkv) = (c.d, c.head_dim, l.n_head, l.n_head_kv);
        let t = cur.len() / d;
        let kd = hd * nkv;
        debug_assert_eq!(seqs.iter().map(|s| s.n).sum::<usize>(), t);
        // Row -> (its sequence, its position).
        let mut row_seq = Vec::with_capacity(t);
        let mut row_pos = Vec::with_capacity(t);
        for (si, s) in seqs.iter().enumerate() {
            for i in 0..s.n { row_seq.push(si); row_pos.push(s.pos0 + i); }
        }
        let lp = messages.map(|_| &self.loops[ip - c.loop_start]);
        let message = |ctrl: usize| -> Vec<f32> {
            let m = messages.expect("messages");
            let mut v = Vec::with_capacity(t * d);
            for i in 0..t { v.extend_from_slice(&m[(i * 4 + ctrl) * d..(i * 4 + ctrl + 1) * d]); }
            v
        };

        // Attention inputs: window layers mix one, full layers one each for Q, K and V.
        let mut inputs: Vec<Vec<f32>> = match &l.attn_res_query {
            Some(q) => {
                let nq = q.len() / d;
                let mixed = self.mix(blocks, &cur, q);
                let pick = |j: usize| -> Vec<f32> {
                    let mut v = Vec::with_capacity(t * d);
                    for i in 0..t { v.extend_from_slice(&mixed[(i * nq + j) * d..(i * nq + j + 1) * d]); }
                    v
                };
                if nq == 1 { vec![pick(0)] } else { vec![pick(0), pick(1), pick(2)] }
            }
            None => vec![cur.clone()],
        };
        if let Some(lp) = lp {
            // The messages make the Q, K and V inputs of a window layer differ.
            inputs = (0..3).map(|j| self.control(&inputs[j.min(inputs.len() - 1)], &message(j), lp, j)).collect();
        }
        let inputs: Vec<Vec<f32>> = match (&l.attn_norm, &l.qkv_norm) {
            (Some(w), _) => inputs.iter().map(|x| rms_rows(x, d, Some(w), c.eps)).collect(),
            (None, Some(ws)) => (0..3).map(|j| rms_rows(&inputs[j.min(inputs.len() - 1)], d, Some(&ws[j]), c.eps)).collect(),
            (None, None) => unreachable!("a layer has a window norm or three input norms"),
        };
        let (in_q, in_k, in_v) = (&inputs[0], &inputs[1.min(inputs.len() - 1)], &inputs[2.min(inputs.len() - 1)]);

        let (mut q, mut r, g) = (self.mm(&l.wq, in_q), self.mm(&l.rel, in_q), self.mm(&l.gate, in_q));
        let (kp, vp) = (self.mm(&l.wk, in_k), self.mm(&l.wv, in_v));
        let dyn_k = l.conv_proj.as_ref().map(|(pk, _)| self.mm(pk, in_k));
        let mut k = self.convolve_seqs(&kp, kd, &l.k_conv, dyn_k.as_deref(), seqs, 0);
        let dyn_v = l.conv_proj.as_ref().map(|(_, pv)| self.mm(pv, in_v));
        let v = self.convolve_seqs(&vp, kd, &l.v_conv, dyn_v.as_deref(), seqs, 1);
        clip_rows(&mut q, hd, Some(&l.q_clip), c.qk_clip);
        clip_rows(&mut k, hd, None, c.qk_clip);
        let v = rms_rows(&v, hd, None, c.eps);
        clip_rows(&mut r, c.n_rel, Some(&l.rel_clip), c.rel_clip);
        if !l.swa {
            // Log-scaled positions: 1 + alpha * ln(max(1, (pos + 1) / floor)).
            for i in 0..t {
                let p = (row_pos[i] as f32 + 1.0) * (1.0 / c.log_scale_floor);
                let tau = p.max(1.0).ln() * c.log_scale_alpha + 1.0;
                if tau != 1.0 {
                    for x in &mut q[i * hd * nh..(i + 1) * hd * nh] { *x *= tau; }
                    for x in &mut r[i * c.n_rel * nh..(i + 1) * c.n_rel * nh] { *x *= tau; }
                }
            }
        }
        let sinks = self.mm(&l.sink, in_q);
        self.tr("norm_q", il, in_q, d);
        self.tr("Qcur", il, &q, hd * nh);
        self.tr("Kcur", il, &k, kd);
        self.tr("Vcur", il, &v, kd);
        self.tr("Rcur", il, &r, c.n_rel * nh);
        self.tr("sinks", il, &sinks, nh);

        // Store K and V, then attend. Row j of a slot is position `slot.base + j`.
        let mut r0 = 0;
        for s in seqs.iter_mut() {
            if s.slot.k.is_empty() { s.slot.base = s.pos0; }
            debug_assert_eq!(s.slot.base + s.slot.k.len() / kd, s.pos0, "cache slot out of step");
            s.slot.k.extend_from_slice(&k[r0 * kd..(r0 + s.n) * kd]);
            s.slot.v.extend_from_slice(&v[r0 * kd..(r0 + s.n) * kd]);
            r0 += s.n;
        }
        // ggml's CPU flash attention casts an f32 K/V cache to f16 and converts each query to f16.
        let emu16 = |x: &[f32]| -> Vec<f32> { x.iter().map(|&v| half_round(v)).collect() };
        let emu = self.ref_emulation && self.ref_emulation_f16;
        let emu_kv: Vec<(Vec<f32>, Vec<f32>)> =
            if emu { seqs.iter().map(|s| (emu16(&s.slot.k), emu16(&s.slot.v))).collect() } else { Vec::new() };
        let emu_q: Option<Vec<f32>> = emu.then(|| emu16(&q));
        let mut att: Vec<f32> = {
        let q = emu_q.as_ref().unwrap_or(&q);
        let seqs_ro: &[Seq] = seqs;
        let kq_scale = 1.0 / (hd as f32).sqrt();
        let (n_rel, extent, n_swa, swa) = (c.n_rel, l.extent, c.n_swa, l.swa);
        let rk = nh / nkv;
        // One job per (token, head): a decode step still spreads its 24 heads over the threads.
        let attend = |job: usize| -> Vec<f32> {
            let (i, h) = (job / nh, job % nh);
            let pos = row_pos[i];
            let sq = &seqs_ro[row_seq[i]];
            let base = sq.slot.base;
            let (kc, vc): (&[f32], &[f32]) = match emu_kv.get(row_seq[i]) { Some((k, v)) => (k, v), None => (&sq.slot.k, &sq.slot.v) };
            let first = if swa { (pos + 1).saturating_sub(n_swa).max(base) } else { base };
            let n = pos + 1 - first;
            let qh = &q[(i * nh + h) * hd..(i * nh + h + 1) * hd];
            let rh = &r[(i * nh + h) * n_rel..(i * nh + h + 1) * n_rel];
            let sink = sinks[i * nh + h];
            let kh = h / rk;
            let mut s = vec![0f32; n];
            let mut max = 0f32; // the zero sink logit
            for (jj, sv) in s.iter_mut().enumerate() {
                let j = first + jj;
                let dist = pos - j;
                // Distances past the extent share one zero bias (the reference pads one column).
                let bias = if dist < extent { dot(&l.rel_bias[dist * n_rel..(dist + 1) * n_rel], rh) } else { 0.0 } - sink;
                let kr = &kc[((j - base) * nkv + kh) * hd..((j - base) * nkv + kh + 1) * hd];
                *sv = dot(kr, qh) * kq_scale + bias;
                if *sv > max { max = *sv; }
            }
            let mut oh = vec![0f32; hd];
            let mut sum = 0f32;
            for (jj, &sv) in s.iter().enumerate() {
                let w = (sv - max).exp();
                sum += w;
                let j = first + jj;
                let vr = &vc[((j - base) * nkv + kh) * hd..((j - base) * nkv + kh + 1) * hd];
                for (a, b) in oh.iter_mut().zip(vr) { *a += w * b; }
            }
            sum += (0.0 - max).exp();
            let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
            for a in oh.iter_mut() { *a *= inv; }
            oh
        };
        let rows = seqs_ro.iter().map(|s| s.slot.k.len() / kd).max().unwrap_or(0);
        if t * nh * rows >= 4096 { par_map(t * nh, attend).concat() } else { (0..t * nh).flat_map(attend).collect() }
        };
        for s in seqs.iter_mut() {
            if l.swa && s.slot.k.len() / kd > 2 * c.n_swa && !self.keep_all {
                // Rows a window layer can never attend again.
                let drop = s.slot.k.len() / kd - c.n_swa;
                s.slot.k.drain(..drop * kd);
                s.slot.v.drain(..drop * kd);
                s.slot.base += drop;
            }
        }
        self.tr("kqv_out", il, &att, hd * nh);
        for (a, b) in att.iter_mut().zip(&g) { *a *= sigmoid(*b); }
        let ao = self.mm(&l.wo, &att);
        let a = self.convolve_seqs(&ao, d, &l.post_conv, None, seqs, 2);

        // The first layer of each block starts a new residual stream; the earlier one joins the mixed blocks.
        let a_dbg: Vec<f32> = if self.trace { a.clone() } else { Vec::new() };
        let ffn_inp: Vec<f32> = if ip.is_multiple_of(c.block_size) {
            blocks.push(rms_rows(&cur, d, None, 1e-6));
            a
        } else {
            cur.iter().zip(&a).map(|(x, y)| x + y).collect()
        };

        self.tr("attn_out", il, &a_dbg, d);
        self.tr("ffn_inp", il, &ffn_inp, d);
        self.tr("l_in", il, &cur, d);
        let mut x = self.mix(blocks, &ffn_inp, &l.ffn_res_query);
        if let Some(lp) = lp { x = self.control(&x, &message(3), lp, 3); }
        let x = rms_rows(&x, d, Some(&l.ffn_norm), c.eps);
        self.tr("ffn_norm", il, &x, d);
        let m = self.moe(l, &x, il, if seqs.len() == 1 { Some(seqs[0].pos0) } else { None });
        self.tr("ffn_moe_out", il, &m, d);
        let f = self.convolve_seqs(&m, d, &l.ffn_conv, None, seqs, 3);
        self.tr("ffn_out", il, &f, d);
        ffn_inp.iter().zip(&f).map(|(x, y)| x + y).collect()
    }

    /// Trace the last `n` values of `x` (the last token's row).
    fn tr(&self, what: &str, slot: usize, x: &[f32], n: usize) {
        if !self.trace { return; }
        let last = &x[x.len() - n..];
        let (s, a): (f64, f64) = last.iter().fold((0.0, 0.0), |(s, a), &v| (s + v as f64, a + (v as f64).abs()));
        eprintln!("TRACE {what} slot {slot} sum {s:.6} abs {a:.6}");
        let only = std::env::var("FERRIC_INKLING2_DUMP_ONLY").ok();
        if only.as_deref().is_some_and(|o| !o.split(',').any(|w| w == what)) { return; }
        if let Ok(dir) = std::env::var("FERRIC_INKLING2_DUMP") {
            let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let _ = std::fs::write(format!("{dir}/{what}-{slot}.f32"), bytes);
        }
    }

    /// Block-by-block check against a reference trace (`FERRIC_INKLING2_RESYNC=<dir>` holding
    /// `l_out-<slot>.f32` as raw f32 for the SAME tokens from position 0; `pos0` is where `cur` starts): report how far this layer
    /// visit's output is from the reference's, then continue FROM THE REFERENCE'S, so every visit is
    /// measured on the reference's own inputs and one visit's rounding cannot leak into the next.
    fn resync(&self, slot: usize, pos0: usize, cur: &mut [f32]) {
        if !resync_on() { return; }
        let Ok(dir) = std::env::var("FERRIC_INKLING2_RESYNC") else { return };
        let Ok(bytes) = std::fs::read(format!("{dir}/l_out-{slot}.f32")) else { return };
        let Some(bytes) = bytes.get(pos0 * self.cfg.d * 4..).and_then(|b| b.get(..cur.len() * 4)) else { return };
        let (mut num, mut den, mut max) = (0f64, 0f64, 0f32);
        for (c, b) in cur.iter_mut().zip(bytes.as_chunks::<4>().0) {
            let r = f32::from_le_bytes(*b);
            num += ((*c - r) as f64).powi(2);
            den += (r as f64).powi(2);
            max = max.max((*c - r).abs());
            *c = r;
        }
        eprintln!("RESYNC slot {slot} rel {:.3e} max {max:.3e}", (num / den.max(1e-30)).sqrt());
    }

    fn trace_row(&self, what: &str, slot: usize, x: &[f32]) {
        if !self.trace { return; }
        if what == "l_out" { self.tr("l_out_d", slot, x, self.cfg.d); }
        let d = self.cfg.d;
        let last = &x[x.len() - d..];
        let (s, a): (f64, f64) = last.iter().fold((0.0, 0.0), |(s, a), &v| (s + v as f64, a + (v as f64).abs()));
        eprintln!("TRACE {what} slot {slot} sum {s:.6} abs {a:.6}");
    }

    /// The final hidden state `[t, d]` (after the output mix and norm), advancing `cache`.
    pub fn forward_hidden(&self, tokens: &[u32], cache: &mut Cache) -> Result<Vec<f32>, String> {
        self.run(&[tokens], &mut [cache], &[], Want::Hidden)
    }

    /// [`Inkling2::forward_hidden`] with some positions fed ready-made input rows instead of their
    /// token's embedding: each `(at, rows)` replaces positions `at .. at + rows.len() / d` of
    /// `tokens` (a picture's rows). They enter as they are: the token-embedding norm is for token
    /// embeddings only, as in the reference. Positions, caches and everything after the input are the
    /// same as for text.
    pub fn forward_hidden_spliced(&self, tokens: &[u32], rows: &[(usize, &[f32])], cache: &mut Cache) -> Result<Vec<f32>, String> {
        let d = self.cfg.d;
        if let Some((at, r)) = rows.iter().find(|(at, r)| !r.len().is_multiple_of(d) || at + r.len() / d > tokens.len()) {
            return Err(format!("inkling2: {} values at position {at} are not rows of {d} inside a prompt of {}", r.len(), tokens.len()));
        }
        self.run(&[tokens], &mut [cache], rows, Want::Hidden)
    }

    /// Embed `tokens[j]` for `caches[j]` and run the forward pass over all of them, on the device or the host.
    /// `splice` as in [`Inkling2::forward_hidden_spliced`], counted over all sequences' tokens in order.
    fn run(&self, tokens: &[&[u32]], caches: &mut [&mut Cache], splice: &[(usize, &[f32])], want: Want) -> Result<Vec<f32>, String> {
        let c = &self.cfg;
        if tokens.len() != caches.len() { return Err("inkling2: one cache per sequence".into()); }
        if tokens.is_empty() || tokens.iter().any(|t| t.is_empty()) { return Err("inkling2: no tokens".into()); }
        if caches.iter().any(|ch| ch.slots.len() != c.n_slot) { return Err("inkling2: the cache was built for another model".into()); }
        let t0 = std::time::Instant::now();
        let all: Vec<u32> = tokens.iter().flat_map(|t| t.iter().copied()).collect();
        let mut rows = self.embed(&all)?;
        for (at, r) in splice { rows[at * c.d..][..r.len()].copy_from_slice(r); }
        let lens: Vec<usize> = tokens.iter().map(|t| t.len()).collect();
        let out = match &self.dev {
            Some(d) => d.run(self, &rows, &lens, caches, want),
            None => {
                let h = self.hidden_host(rows, &lens, caches);
                match want {
                    Want::Hidden => h,
                    Want::Logits => self.head(&h),
                    Want::LastLogits => {
                        let last: Vec<f32> = lens.iter().scan(0, |a, n| { *a += n; Some(*a - 1) }).flat_map(|r| h[r * c.d..(r + 1) * c.d].to_vec()).collect();
                        self.head(&last)
                    }
                }
            }
        };
        prof_add(P_FORWARD, t0.elapsed());
        Ok(out)
    }

    /// The host path: `cur` holds the embedded rows of several sequences in one pass, `lens[j]` rows for
    /// `caches[j]`. The rows come back in sequence order. One sequence's rows never read another's state:
    /// its K/V rows, its convolution histories and its positions are its own, and every other step is per
    /// row.
    fn hidden_host(&self, mut cur: Vec<f32>, lens: &[usize], caches: &mut [&mut Cache]) -> Vec<f32> {
        let c = &self.cfg;
        self.trace_row("embd", 0, &cur);
        let pos0 = caches[0].pos;
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        fn seqs_at<'a>(caches: &'a mut [&mut Cache], lens: &[usize], il: usize) -> Vec<Seq<'a>> {
            caches.iter_mut().zip(lens).map(|(ch, n)| { let pos0 = ch.pos; Seq { slot: &mut ch.slots[il], pos0, n: *n } }).collect()
        }
        for il in 0..c.loop_start {
            cur = self.layer(&mut seqs_at(caches, lens, il), il, il, cur, &mut blocks, None);
            self.trace_row("l_out", il, &cur);
            self.resync(il, pos0, &mut cur);
        }
        // Every pass starts from the prelude output.
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        let core = c.loop_end - c.loop_start;
        for pass in 0..c.n_pass {
            // The bank of the previous pass: its blocks after the first core block, and its output.
            let mut bank: Vec<Vec<f32>> = Vec::new();
            let mut bank_out: Vec<f32> = Vec::new();
            if pass > 0 {
                bank = blocks[prelude_blocks.len() + 1..].to_vec();
                bank_out = std::mem::replace(&mut cur, prelude.clone());
                blocks = prelude_blocks.clone();
            }
            for ip in c.loop_start..c.loop_end {
                let il = if pass == 0 { ip } else { c.n_layer + (pass - 1) * core + (ip - c.loop_start) };
                if pass == 0 {
                    cur = self.layer(&mut seqs_at(caches, lens, il), il, ip, cur, &mut blocks, None);
                } else {
                    let msg = self.mix(&bank, &bank_out, &self.loops[ip - c.loop_start].msg_query);
                    cur = self.layer(&mut seqs_at(caches, lens, il), il, ip, cur, &mut blocks, Some(&msg));
                }
                self.trace_row("l_out", il, &cur);
                self.resync(il, pos0, &mut cur);
            }
        }
        for il in c.loop_end..c.n_layer {
            cur = self.layer(&mut seqs_at(caches, lens, il), il, il, cur, &mut blocks, None);
            self.trace_row("l_out", il, &cur);
            self.resync(il, pos0, &mut cur);
        }
        for (ch, n) in caches.iter_mut().zip(lens) { ch.pos += n; }
        let x = self.mix(&blocks, &cur, &self.out_res_query);
        let x = rms_rows(&x, c.d, Some(&self.out_norm), c.eps);
        self.trace_row("result_norm", 0, &x);
        x
    }

    /// One decode step for several sequences at once: `tokens[j]` goes through `caches[j]`, and the
    /// result is `[n, n_vocab]`, row `j` the logits of sequence `j`. The weights are read once for all
    /// rows. See [`Inkling2::hidden_host`] for why the sequences stay apart;
    /// `examples/inkling2_batched_decode.rs` checks it against each sequence decoded alone.
    pub fn forward_batch(&self, tokens: &[u32], caches: &mut [&mut Cache]) -> Result<Vec<f32>, String> {
        let rows: Vec<&[u32]> = tokens.chunks(1).collect();
        self.run(&rows, caches, &[], Want::Logits)
    }

    /// Logits for hidden rows `[n, d]`: `[n, n_vocab]`.
    pub fn head(&self, hidden: &[f32]) -> Vec<f32> {
        if let Some(d) = &self.dev { return d.head(hidden); }
        let mut lg = self.mm(&self.head, hidden);
        let cap = self.cfg.softcap;
        if cap != 0.0 {
            for v in lg.iter_mut() { *v = (*v * (1.0 / cap)).tanh() * cap; }
        }
        lg
    }

    /// Feed `tokens` and return logits for every one of them, `[t, n_vocab]`.
    pub fn forward(&self, tokens: &[u32], cache: &mut Cache) -> Result<Vec<f32>, String> {
        self.run(&[tokens], &mut [cache], &[], Want::Logits)
    }

    /// Feed `tokens` and return the logits of the last one only, `[n_vocab]`: all a generation step needs.
    pub fn forward_last(&self, tokens: &[u32], cache: &mut Cache) -> Result<Vec<f32>, String> {
        self.run(&[tokens], &mut [cache], &[], Want::LastLogits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_round_matches_the_half_crate_semantics_on_known_values() {
        // Exactly representable halves survive; 1 + 2^-11 is a tie and rounds to even (1.0).
        for v in [0.0f32, 1.0, -2.5, 0.000_061_035_156, 65504.0, 1.0e-7] {
            let r = half_round(v);
            assert!((r - v).abs() <= v.abs() * 1.0e-3 + 6.0e-8, "{v} -> {r}");
        }
        assert_eq!(half_round(1.0 + 2f32.powi(-11)), 1.0);
        assert_eq!(half_round(1.0 + 3.0 * 2f32.powi(-11)), 1.0 + 2f32.powi(-9));
        assert_eq!(half_round(-(1.0 + 2f32.powi(-10))), -(1.0 + 2f32.powi(-10)));
    }

    #[test]
    fn half_round_is_bit_identical_to_the_half_crate() {
        let mut x = 0x9E37_79B9u32;
        for i in 0..2_000_000u32 {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            // Spread over magnitudes from subnormal halves to overflow.
            let v = f32::from_bits(x) ;
            let v = if v.is_finite() { v } else { i as f32 * 1.0e-3 };
            let v = v.clamp(-1.0e6, 1.0e6) * if i % 3 == 0 { 1.0e-6 } else { 1.0 };
            let want = half::f16::from_f32(v).to_f32();
            assert_eq!(half_round(v).to_bits(), want.to_bits(), "{v:e}");
        }
        for e in -30..18 {
            for m in [1.0f32, 1.000_244, 1.000_488_3, 1.5, 1.999_9] {
                let v = m * 2f32.powi(e);
                assert_eq!(half_round(v).to_bits(), half::f16::from_f32(v).to_f32().to_bits(), "{v:e}");
                assert_eq!(half_round(-v).to_bits(), half::f16::from_f32(-v).to_f32().to_bits(), "-{v:e}");
            }
        }
    }

    #[test]
    fn q8_roundtrip_keeps_the_block_maximum_and_zero() {
        let mut x: Vec<f32> = (0..64).map(|i| (i as f32 - 20.0) * 0.37).collect();
        let orig = x.clone();
        q8_roundtrip(&mut x);
        for b in 0..2 {
            let amax = orig[b * 32..(b + 1) * 32].iter().fold(0f32, |m, v| m.max(v.abs()));
            for i in b * 32..(b + 1) * 32 {
                assert!((x[i] - orig[i]).abs() <= amax / 127.0 * 0.51 + amax * 1e-3, "{} vs {}", x[i], orig[i]);
            }
        }
        let mut z = vec![0f32; 32];
        q8_roundtrip(&mut z);
        assert!(z.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn matmul_paths_agree() {
        let (rows, cols) = (70usize, 48usize);
        let w: Vec<f32> = (0..rows * cols).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01).collect();
        let x: Vec<f32> = (0..3 * cols).map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.1).collect();
        let got = matmul(&w, rows, cols, &x);
        for t in 0..3 {
            for r in 0..rows {
                let want: f32 = (0..cols).map(|c| w[r * cols + c] * x[t * cols + c]).sum();
                assert!((got[t * rows + r] - want).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn nvfp4_scratch_decode_equals_the_gguf_decoder() {
        let raw: Vec<u8> = (0..36 * 5).map(|i| (i * 53 % 251) as u8).collect();
        let want = ferric_gguf::deq_raw(&raw, 320, 40).unwrap();
        let mut got = vec![0f32; 320];
        deq_nvfp4_into(&raw, &mut got);
        assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    // ---- a small model of this family, made up here ------------------------------------------------

    /// A GGUF source held in memory.
    struct Mem { md: HashMap<String, Meta>, t: HashMap<String, (ferric_gguf::TensorInfo, Vec<u8>)> }
    impl GgufSource for Mem {
        fn metadata(&self) -> &HashMap<String, Meta> { &self.md }
        fn tensor(&self, name: &str) -> Option<&ferric_gguf::TensorInfo> { self.t.get(name).map(|t| &t.0) }
        fn raw(&self, name: &str) -> Result<Vec<u8>, String> { self.t.get(name).map(|t| t.1.clone()).ok_or_else(|| format!("no {name}")) }
        fn dequant(&self, name: &str) -> Result<Vec<f32>, String> {
            let (i, b) = self.t.get(name).ok_or_else(|| format!("no {name}"))?;
            ferric_gguf::deq_raw(b, i.dims.iter().product::<u64>() as usize, i.ggml_type)
        }
    }

    const N_VOCAB: usize = 96;
    /// 8 layers in blocks of 2, layers 2..6 run three times, a window of 24, every third layer full,
    /// log-scaled positions from 100 on; experts in NVFP4, except layer 3's in Q8_0,
    /// layer 4's gate|up in BF16 (no slab kernel: the host computes them on both paths), layer 5's down in Q8_0 and layer 7's in IQ4_NL.
    fn small_model() -> Mem {
        let (d, hd, nh, nkv, n_rel, nc, n_layer, ne, ff, rank) = (64usize, 16usize, 4usize, 2usize, 4usize, 4usize, 8usize, 16usize, 64usize, 16usize);
        let (n_swa, extent, start, end) = (24usize, 40usize, 2usize, 6usize);
        let mut seed = 0x9E37_79B9u32;
        let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed };
        let mut md = HashMap::new();
        let a = "inkling2_loop";
        md.insert("general.architecture".to_string(), Meta::Str(a.into()));
        let mut put = |k: &str, m: Meta| { md.insert(format!("{a}.{k}"), m); };
        for (k, v) in [("block_count", n_layer), ("embedding_length", d), ("attention.head_count", nh), ("attention.head_count_kv", nkv),
                       ("attention.key_length", hd), ("attention.value_length", hd), ("expert_count", ne), ("expert_used_count", 4),
                       ("expert_feed_forward_length", ff), ("attention.sliding_window", n_swa), ("shortconv.l_cache", nc),
                       ("attention.relative_length", n_rel), ("attention.relative_extent", extent), ("attention.log_scale_floor", 100),
                       ("attn_res.block_size", 2), ("vocab_size", 128), ("vocab_size_unpadded", N_VOCAB), ("loop.start", start), ("loop.end", end),
                       ("loop.count", 3), ("loop.gate_rank", rank)] { put(k, Meta::U(v as u64)); }
        for (k, v) in [("attention.layer_norm_rms_epsilon", 1e-6), ("attention.qk_clip", 8.0), ("attention.relative_clip", 4.0),
                       ("attention.log_scale_alpha", 0.1), ("activation.situ_beta", 4.0), ("activation.situ_linear_beta", 25.0),
                       ("expert_weights_scale", 4.0), ("final_logit_softcapping", 30.0)] { put(k, Meta::F(v)); }
        let full = |il: usize| il % 3 == 2;
        put("attention.sliding_window_pattern", Meta::Arr((0..n_layer).map(|il| Meta::Bool(!full(il))).collect()));

        let mut t = HashMap::new();
        let mut add = |name: String, dims: &[usize], ty: u32, amp: f32| {
            let n: usize = dims.iter().product();
            let mut v = || ((rnd() >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0) * amp;
            let bytes: Vec<u8> = match ty {
                0 => (0..n).flat_map(|_| v().to_le_bytes()).collect(),
                30 => (0..n).flat_map(|_| ((v().to_bits() >> 16) as u16).to_le_bytes()).collect(),
                8 => (0..n / 32).flat_map(|_| {
                    let s = half::f16::from_f32(amp / 127.0).to_le_bytes();
                    s.into_iter().chain((0..32).map(|_| (v() / amp * 127.0) as i8 as u8).collect::<Vec<_>>()).collect::<Vec<u8>>()
                }).collect(),
                20 => (0..n / 32).flat_map(|_| {
                    let s = half::f16::from_f32(amp / 127.0).to_le_bytes();
                    s.into_iter().chain((0..16).map(|_| (v() / amp * 127.0) as i8 as u8).collect::<Vec<_>>()).collect::<Vec<u8>>()
                }).collect(),
                // Four scales near 0.02, then 64 four-bit codes.
                40 => (0..n / 64).flat_map(|_| (0..36).map(|j| {
                    let r = (v() / amp * 127.0) as i8 as u8;
                    if j < 4 { (2 << 3) | (r & 7) } else { r }
                }).collect::<Vec<u8>>()).collect(),
                _ => unreachable!(),
            };
            let info = ferric_gguf::TensorInfo { name: name.clone(), dims: dims.iter().map(|x| *x as u64).collect(), ggml_type: ty, offset: 0 };
            t.insert(name, (info, bytes));
        };
        let w = 1.5 / (d as f32).sqrt();
        add("token_embd.weight".into(), &[d, 128], 8, 1.0);
        add("token_embd_norm.weight".into(), &[d], 0, 1.5);
        add("output.weight".into(), &[d, 128], 8, 1.0);
        add("output_norm.weight".into(), &[d], 0, 1.5);
        add("output_res_query.weight".into(), &[d], 0, 1.0);
        for il in 0..n_layer {
            let mut b = |k: &str, dims: &[usize], ty: u32, amp: f32| add(format!("blk.{il}.{k}"), dims, ty, amp);
            for (k, r) in [("attn_q", hd * nh), ("attn_gate", hd * nh), ("attn_rel", n_rel * nh), ("attn_k", hd * nkv), ("attn_v", hd * nkv)] { b(&format!("{k}.weight"), &[d, r], 8, w * 2.0); }
            b("attn_output.weight", &[hd * nh, d], 8, w);
            b("attn_q_clip.weight", &[hd, nh], 0, 1.5);
            b("attn_rel_clip.weight", &[n_rel, nh], 0, 1.5);
            b("attn_sink_proj.weight", &[d, nh], 30, w);
            b("attn_rel_bias.weight", &[n_rel, if full(il) { extent } else { n_swa }], 0, 0.5);
            b("attn_k_conv.weight", &[nc, hd * nkv], 0, 0.5);
            b("attn_v_conv.weight", &[nc, hd * nkv], 0, 0.5);
            b("attn_post_conv.weight", &[nc, d], 0, 0.5);
            b("ffn_post_conv.weight", &[nc, d], 0, 0.5);
            if full(il) {
                for k in ["q", "k", "v"] { b(&format!("attn_{k}_inp_norm.weight"), &[d], 0, 1.5); }
                for k in ["k", "v"] { b(&format!("attn_{k}_conv_proj.weight"), &[d, nc * nkv], 30, w); }
            } else { b("attn_norm.weight", &[d], 0, 1.5); }
            if il > 0 { if full(il) { b("attn_res_query.weight", &[d, 3], 0, 1.0); } else { b("attn_res_query.weight", &[d], 0, 1.0); } }
            b("ffn_res_query.weight", &[d], 0, 1.0);
            b("ffn_norm.weight", &[d], 0, 1.5);
            b("ffn_gate_inp.weight", &[d, ne], 0, w);
            b("exp_probs_b.bias", &[ne], 0, 0.05);
            b("ffn_gate_up_exps.weight", &[d, 2 * ff, ne], match il { 3 => 8, 4 => 30, 7 => 20, _ => 40 }, w);
            b("ffn_down_exps.weight", &[ff, d, ne], match il { 3 | 5 => 8, 7 => 20, _ => 40 }, w);
            if il != 6 { b("ffn_gate_up_exps.scale", &[ne], 0, 1.5); b("ffn_down_exps.scale", &[ne], 0, 1.5); }
            if (start..end).contains(&il) {
                b("loop_msg_query.weight", &[d, 4], 0, 1.0);
                for c in ["q", "k", "v", "ffn"] {
                    b(&format!("loop_{c}_ctrl_down.weight"), &[2 * d, rank], 0, 0.2);
                    b(&format!("loop_{c}_ctrl_gain.weight"), &[rank, d], 0, 0.2);
                    b(&format!("loop_{c}_ctrl_forget.weight"), &[rank, d], 0, 0.2);
                }
            }
        }
        Mem { md, t }
    }

    #[derive(Clone, Default)]
    struct Sink(Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for Sink {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> { self.0.lock().unwrap().extend_from_slice(b); Ok(b.len()) }
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
    }

    fn feed(m: &Inkling2, ids: &[u32], chunk: usize) -> Vec<f32> {
        let mut c = Cache::new(&m.cfg);
        ids.chunks(chunk).flat_map(|p| m.forward(p, &mut c).unwrap()).collect()
    }

    fn worst(a: &[f32], b: &[f32]) -> (f32, usize) {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).enumerate().fold((0.0, 0), |m, (i, (x, y))| if (x - y).abs() > m.0 { ((x - y).abs(), i / N_VOCAB) } else { m })
    }

    /// The device path against the host path on a model small enough to make up: every operator of the
    /// family, both layer kinds, all three passes, a full layer's K/V rows growing and its keys cut into
    /// shares of two sizes (2300 positions), a window layer's rows wrapping, positions past the log-scale floor. Expert choices are the host's on both sides
    /// (a tie between two scores is no difference of arithmetic; see [`Routes`]), and the device's
    /// scores must have made nearly every one of them by itself.
    ///
    /// Then the device against itself, routing for itself: a row's logits must be the same BITS whether
    /// it came alone, in pieces of any size, or beside other sequences.
    #[test]
    fn the_device_path_is_the_host_path_and_rows_never_meet() {
        let Ok(ctx) = pollster::block_on(Context::new()) else {
            eprintln!("SKIPPED the_device_path_is_the_host_path_and_rows_never_meet: no GPU. NOTHING was checked.");
            return;
        };
        let ctx = Arc::new(ctx);
        let src = small_model();
        let mut host = Inkling2::load(&src).unwrap();
        let mut dev = Inkling2::load_on(&ctx, &src).unwrap();
        if !dev.on_device() && std::env::var_os("FERRIC_INKLING2_HOST").is_none() {
            eprintln!("SKIPPED the_device_path_is_the_host_path_and_rows_never_meet: this platform takes the host path unless FERRIC_INKLING2_HOST=0. NOTHING was checked.");
            return;
        }
        assert!(dev.on_device(), "FERRIC_INKLING2_HOST is set");
        let (nu, ne) = (host.cfg.n_expert_used, host.cfg.n_expert);
        let mut x = 0x1234_5678u32;
        let ids: Vec<u32> = (0..2300).map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x % N_VOCAB as u32 }).collect();

        let rec = Sink::default();
        host.routes = Some(Routes { record: Some(std::sync::Mutex::new(Box::new(rec.clone()))), force: None });
        let want = feed(&host, &ids, ids.len());
        assert!(want.iter().fold(0f32, |m, v| m.max(v.abs())) > 1.0, "the small model says nothing; this would pass on anything");
        let theirs = Routes::parse(&rec.0.lock().unwrap(), nu, ne).unwrap();
        assert_eq!(theirs.len(), host.cfg.n_slot * ids.len(), "one decision per visit and position");

        let own = Sink::default();
        // Given in another order than either router's: only which experts they are may matter.
        let shuffled: HashMap<(u32, u32), Vec<u32>> = theirs.iter().map(|(k, v)| (*k, v.iter().rev().copied().collect())).collect();
        dev.routes = Some(Routes { record: Some(std::sync::Mutex::new(Box::new(own.clone()))), force: Some(shuffled) });
        let got = feed(&dev, &ids, ids.len());
        let (d, row) = worst(&got, &want);
        let mine = Routes::parse(&own.0.lock().unwrap(), nu, ne).unwrap();
        let set = |v: &[u32]| { let mut v = v.to_vec(); v.sort(); v };
        let flips = theirs.iter().filter(|(k, v)| set(v) != set(&mine[k])).count();
        println!("device vs host over {} rows: max |logit difference| {d:.2e} (row {row}); {flips} of {} decisions would have differed", ids.len(), theirs.len());
        assert!(d <= 2e-3, "device vs host: {d:e} at row {row}");
        assert!(flips * 1000 <= theirs.len(), "{flips} decisions differ");

        // The control: a comparison that could not see a wrong window or a wrong history shows nothing.
        dev.routes = None;
        let free = feed(&dev, &ids, ids.len());
        let before_a_flip = theirs.iter().filter(|(k, v)| set(v) != set(&mine[k])).map(|(k, _)| k.1 as usize).min().unwrap_or(ids.len());
        assert!(free[..before_a_flip * N_VOCAB].iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()),
                "imposing the experts the router takes anyway changed a row before position {before_a_flip}");
        for (chunk, n) in [(1usize, 300usize), (5, 300), (37, 1000), (256, 2300)] {
            let y = feed(&dev, &ids[..n], chunk);
            assert!(y.iter().zip(&free).all(|(a, b)| a.to_bits() == b.to_bits()), "pieces of {chunk}: {:?} differs from one prefill", worst(&y, &free[..y.len()]));
        }
        // One at a time across the place where a full layer's keys go into larger shares (2048).
        let mut c = Cache::new(&dev.cfg);
        dev.forward_last(&ids[..2030], &mut c).unwrap();
        for i in 2030..2070 {
            let y = dev.forward_last(&ids[i..i + 1], &mut c).unwrap();
            let z = &free[i * N_VOCAB..(i + 1) * N_VOCAB];
            assert!(y.iter().zip(z).all(|(a, b)| a.to_bits() == b.to_bits()), "position {i} alone: {:?}", worst(&y, z));
        }
        // A file whose projections are not all Q8_0 goes through the generic packed multiplies instead.
        let mut other = Inkling2::load_impl(&src, Some((&ctx, true))).unwrap();
        other.routes = Some(Routes { record: None, force: Some(theirs.clone()) });
        let y = feed(&other, &ids[..700], 256);
        let (d, row) = worst(&y, &want[..y.len()]);
        println!("generic multiplies vs host over 700 rows: {d:.2e} (row {row})");
        assert!(d > 0.0 && d <= 2e-3, "generic multiplies vs host: {d:e} at row {row}");
        // Three sequences at different positions, stepped together and alone.
        let starts = [(0usize, 5usize), (40, 31), (100, 280)];
        let solo: Vec<Vec<f32>> = starts.iter().map(|(a, n)| feed(&dev, &ids[*a..a + n + 6], *n)).collect();
        let mut caches: Vec<Cache> = starts.iter().map(|(a, n)| { let mut c = Cache::new(&dev.cfg); dev.forward_last(&ids[*a..a + n], &mut c).unwrap(); c }).collect();
        for s in 0..6 {
            let toks: Vec<u32> = starts.iter().map(|(a, n)| ids[a + n + s]).collect();
            let y = dev.forward_batch(&toks, &mut caches.iter_mut().collect::<Vec<_>>()).unwrap();
            for (j, (_, n)) in starts.iter().enumerate() {
                let (a, b) = (&y[j * N_VOCAB..(j + 1) * N_VOCAB], &solo[j][(n + s) * N_VOCAB..(n + s + 1) * N_VOCAB]);
                assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()), "sequence {j}, step {s}: {:?}", worst(a, b));
            }
        }
        // Hidden rows through the public head are the logits.
        let h = dev.forward_hidden(&ids[..40], &mut Cache::new(&dev.cfg)).unwrap();
        assert_eq!(h.len(), 40 * dev.cfg.d);
        assert!(dev.head(&h).iter().zip(&free).all(|(a, b)| a.to_bits() == b.to_bits()));
        // Rows fed ready-made in place of tokens 10..14 are what those tokens' embeddings would have been.
        let mut other = ids[..40].to_vec();
        other[10..14].fill(0);
        let given = dev.embed(&ids[10..14]).unwrap();
        assert!(h != dev.forward_hidden(&other, &mut Cache::new(&dev.cfg)).unwrap());
        assert_eq!(h, dev.forward_hidden_spliced(&other, &[(10, &given)], &mut Cache::new(&dev.cfg)).unwrap());
        assert!(dev.forward_hidden_spliced(&other, &[(38, &given)], &mut Cache::new(&dev.cfg)).is_err());
    }

    #[test]
    fn visits_are_numbered_in_the_order_they_run() {
        let m = Inkling2::load(&small_model()).unwrap();
        // Prelude 0 1, core 2..6 three times (slots 2..6, 8..12, 12..16), coda 6 7.
        let run = [0usize, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15, 6, 7];
        assert_eq!(m.cfg.n_slot, run.len());
        for (v, il) in run.iter().enumerate() { assert_eq!(m.cfg.visit_of(*il), v, "slot {il}"); }
        assert_eq!(m.cfg.window, [true, true, false, true, true, false, true, true, false, true, true, false, false, true, true, false]);
    }

    #[test]
    fn a_routing_file_is_read_back_as_written() {
        let s = Sink::default();
        let r = Routes { record: Some(std::sync::Mutex::new(Box::new(s.clone()))), force: None };
        r.record(3, 7, &[0.1, 0.9, 0.5, 0.7, 0.2, 0.2, 0.3, 0.25], 4, 2);
        let b = s.0.lock().unwrap().clone();
        let m = Routes::parse(&b, 2, 4).unwrap();
        // Best first with the first two swapped; a tie goes to the lower id.
        assert_eq!(m[&(3, 7)], [3, 1]);
        assert_eq!(m[&(3, 8)], [3, 2]);
        assert!(Routes::parse(&b[1..], 2, 4).is_err());
        assert!(Routes::parse(&b, 2, 5).is_err());
    }
}
