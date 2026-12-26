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
//! **This runtime computes on the host (threads), not on the GPU.** Nothing else in ferric has this
//! family's operators (attention biased by a learned function of distance, a per-query sink, short
//! convolutions with input-dependent taps, depth mixing, loop controllers, NVFP4 experts with a
//! per-expert scale), so the first goal was numbers that match the reference. GPU kernels are the
//! follow-up; nothing here blocks them.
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
//! Left out, and refused or ignored on purpose: the vision projector (a separate file), raw
//! embedding input, the DSpark draft heads, `loop.varying = true` (refused at load), LoRA adapters,
//! and batched decode of several sequences in one pass.
use ferric_gguf::{GgufSource, Meta};
use std::collections::HashMap;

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
}

/// One cache slot: a layer visit's KV rows and the last `conv_l - 1` inputs of its four convolutions.
struct Slot {
    k: Vec<f32>, v: Vec<f32>,
    /// Position of row 0 of `k`/`v` (window layers drop rows that can never be attended again).
    base: usize,
    conv: [Vec<f32>; 4],
}

/// Per-sequence state.
pub struct Cache {
    pub pos: usize,
    slots: Vec<Slot>,
}

impl Cache {
    pub fn new(cfg: &Cfg) -> Cache {
        Cache { pos: 0, slots: (0..cfg.n_slot).map(|_| Slot {
            k: Vec::new(), v: Vec::new(), base: 0,
            conv: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        }).collect() }
    }
    /// Bytes held by the K/V rows.
    pub fn kv_bytes(&self) -> usize { self.slots.iter().map(|s| (s.k.len() + s.v.len()) * 4).sum() }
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
    embd_raw: Vec<u8>,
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
fn half_round(x: f32) -> f32 {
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
        let t = g.tensor(name).ok_or_else(|| format!("inkling2: missing tensor {name}"))?;
        let dims: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
        let (c, r) = (dims[0], dims.get(1).copied().unwrap_or(1));
        if c != cols || r != rows || dims.len() > 2 {
            return Err(format!("inkling2: {name} is {dims:?}, expected ({cols}, {rows})"));
        }
        Ok(Mat { w: g.dequant(name)?, rows, cols, kind: kind_of(t.ggml_type) })
    }
}

fn vec_of(g: &impl GgufSource, name: &str, dims: &[usize]) -> Result<Vec<f32>, String> {
    let t = g.tensor(name).ok_or_else(|| format!("inkling2: missing tensor {name}"))?;
    let got: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
    if got != dims { return Err(format!("inkling2: {name} is {got:?}, expected {dims:?}")); }
    g.dequant(name)
}

impl Inkling2 {
    pub fn load(g: &impl GgufSource) -> Result<Inkling2, String> {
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

        let mut layers = Vec::with_capacity(n_layer);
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
                let raw = g.raw(&wn)?;
                if raw.len() != n_expert * rows * row {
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
            let (gate_up, gate_up_ty, gate_up_scale) = ex("ffn_gate_up_exps", 2 * expert_ff, d)?;
            let (down, down_ty, down_scale) = ex("ffn_down_exps", d, expert_ff)?;
            layers.push(Layer {
                swa: swa[il], n_head: nh, n_head_kv: nkv,
                wq: Mat::load(g, &b("attn_q.weight"), head_dim * nh, d)?,
                wk: Mat::load(g, &b("attn_k.weight"), kd, d)?,
                wv: Mat::load(g, &b("attn_v.weight"), kd, d)?,
                wo: Mat::load(g, &b("attn_output.weight"), d, head_dim * nh)?,
                gate: Mat::load(g, &b("attn_gate.weight"), head_dim * nh, d)?,
                rel: Mat::load(g, &b("attn_rel.weight"), n_rel * nh, d)?,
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
        let mut hw = g.dequant("output.weight")?;
        hw.truncate(n_vocab * d);
        hw.shrink_to_fit();
        let et = g.tensor("token_embd.weight").ok_or("inkling2: missing token_embd.weight")?;
        if et.dims != [d as u64, n_vocab_padded as u64] { return Err("inkling2: token_embd.weight has the wrong shape".into()); }
        Ok(Inkling2 {
            cfg: Cfg { n_layer, n_slot, d, n_vocab, n_vocab_padded, eps, head_dim, n_expert, n_expert_used, expert_ff,
                       expert_weights_scale, situ_beta, situ_linear_beta, n_swa, conv_l, n_rel, rel_extent, qk_clip,
                       rel_clip, log_scale_floor, log_scale_alpha, softcap, block_size, loop_start, loop_end, n_pass,
                       gate_rank },
            layers, loops,
            tok_norm: vec_of(g, "token_embd_norm.weight", &[d])?,
            out_norm: vec_of(g, "output_norm.weight", &[d])?,
            out_res_query: vec_of(g, "output_res_query.weight", &[d])?,
            head: Mat { w: hw, rows: n_vocab, cols: d, kind: kind_of(ht.ggml_type) },
            embd_ty: et.ggml_type,
            embd_raw: g.raw("token_embd.weight")?,
            ref_emulation: std::env::var("FERRIC_INKLING2_REF_EMU").is_ok_and(|v| v == "1" || v == "2"),
            ref_emulation_f16: std::env::var("FERRIC_INKLING2_REF_EMU").is_ok_and(|v| v == "2"),
            keep_all: std::env::var("FERRIC_INKLING2_KEEP_ALL").is_ok_and(|v| v == "1"),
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

    /// The routed FFN: sigmoid router, top-k by biased score, SiTU experts, weights renormalized.
    fn moe(&self, l: &Layer, x: &[f32], il: usize) -> Vec<f32> {
        let c = &self.cfg;
        let (d, ff, ne, nu) = (c.d, c.expert_ff, c.n_expert, c.n_expert_used);
        let t = x.len() / d;
        let logits = self.mm(&l.router, x);
        self.tr("ffn_moe_logits", il, &logits, ne);
        // (token, slot) -> (expert, weight)
        let mut picks = vec![(0usize, 0f32); t * nu];
        for i in 0..t {
            let p: Vec<f32> = logits[i * ne..(i + 1) * ne].iter().map(|&v| sigmoid(v)).collect();
            let mut order: Vec<usize> = (0..ne).collect();
            let sel = |e: usize| p[e] + l.sel_bias.as_ref().map_or(0.0, |b| b[e]);
            order.sort_by(|&a, &b| sel(b).partial_cmp(&sel(a)).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
            let mut sum = 0f32;
            for &e in &order[..nu] { sum += p[e]; }
            let sum = sum + 1e-20;
            // ggml's top-k swaps its first two results ("the order is not important"); the order only
            // decides the order the expert outputs are summed in, and this keeps that order too.
            if nu > 1 { order.swap(0, 1); }
            for (s, &e) in order[..nu].iter().enumerate() {
                let mut w = p[e] / sum;
                if c.expert_weights_scale != 0.0 && c.expert_weights_scale != 1.0 { w *= c.expert_weights_scale; }
                picks[i * nu + s] = (e, w);
            }
        }
        if self.trace {
            let last = &picks[(t - 1) * nu..];
            eprintln!("TRACE ffn_moe_topk slot {il} ids {:?} w {:?}", last.iter().map(|p| p.0).collect::<Vec<_>>(),
                      last.iter().map(|p| p.1).collect::<Vec<_>>());
        }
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

    /// One layer visit. `slot` is the cache slot, `ip` the physical layer. `blocks` holds the
    /// NORMALIZED inputs of the blocks so far. `messages` is `[t, 4, d]` on passes after the first.
    #[allow(clippy::too_many_arguments)]
    fn layer(&self, slot: &mut Slot, il: usize, ip: usize, cur: Vec<f32>, blocks: &mut Vec<Vec<f32>>,
             messages: Option<&[f32]>, pos0: usize) -> Vec<f32> {
        let c = &self.cfg;
        let l = &self.layers[ip];
        let (d, hd, nh, nkv) = (c.d, c.head_dim, l.n_head, l.n_head_kv);
        let t = cur.len() / d;
        let kd = hd * nkv;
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

        let mut q = self.mm(&l.wq, in_q);
        let dyn_k = l.conv_proj.as_ref().map(|(pk, _)| self.mm(pk, in_k));
        let mut k = self.convolve(&self.mm(&l.wk, in_k), kd, &l.k_conv, dyn_k.as_deref(), &mut slot.conv[0]);
        let dyn_v = l.conv_proj.as_ref().map(|(_, pv)| self.mm(pv, in_v));
        let v = self.convolve(&self.mm(&l.wv, in_v), kd, &l.v_conv, dyn_v.as_deref(), &mut slot.conv[1]);
        let mut r = self.mm(&l.rel, in_q);
        clip_rows(&mut q, hd, Some(&l.q_clip), c.qk_clip);
        clip_rows(&mut k, hd, None, c.qk_clip);
        let v = rms_rows(&v, hd, None, c.eps);
        clip_rows(&mut r, c.n_rel, Some(&l.rel_clip), c.rel_clip);
        if !l.swa {
            // Log-scaled positions: 1 + alpha * ln(max(1, (pos + 1) / floor)).
            for i in 0..t {
                let p = ((pos0 + i) as f32 + 1.0) * (1.0 / c.log_scale_floor);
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

        // Store K and V, then attend. Row j of the slot is position `slot.base + j`.
        if slot.k.is_empty() { slot.base = pos0; }
        debug_assert_eq!(slot.base + slot.k.len() / kd, pos0, "cache slot out of step");
        slot.k.extend_from_slice(&k);
        slot.v.extend_from_slice(&v);
        // ggml's CPU flash attention casts an f32 K/V cache to f16 and converts each query to f16.
        let emu16 = |x: &[f32]| -> Vec<f32> { x.iter().map(|&v| half_round(v)).collect() };
        let emu_kv: Option<(Vec<f32>, Vec<f32>, Vec<f32>)> =
            (self.ref_emulation && self.ref_emulation_f16).then(|| (emu16(&slot.k), emu16(&slot.v), emu16(&q)));
        let mut att: Vec<f32> = {
        let (base, kc, vc) = (slot.base, &slot.k, &slot.v);
        let (kc, vc, q) = match &emu_kv { Some((k, v, q)) => (k, v, q), None => (kc, vc, &q) };
        let kq_scale = 1.0 / (hd as f32).sqrt();
        let (n_rel, extent, n_swa, swa) = (c.n_rel, l.extent, c.n_swa, l.swa);
        let rk = nh / nkv;
        // One job per (token, head): a decode step still spreads its 24 heads over the threads.
        let attend = |job: usize| -> Vec<f32> {
            let (i, h) = (job / nh, job % nh);
            let pos = pos0 + i;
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
        let rows = pos0 + t - base;
        if t * nh * rows >= 4096 { par_map(t * nh, attend).concat() } else { (0..t * nh).flat_map(attend).collect() }
        };
        if l.swa && slot.k.len() / kd > 2 * c.n_swa && !self.keep_all {
            // Rows a window layer can never attend again.
            let drop = slot.k.len() / kd - c.n_swa;
            slot.k.drain(..drop * kd);
            slot.v.drain(..drop * kd);
            slot.base += drop;
        }
        self.tr("kqv_out", il, &att, hd * nh);
        let g = self.mm(&l.gate, in_q);
        for (a, b) in att.iter_mut().zip(&g) { *a *= sigmoid(*b); }
        let a = self.convolve(&self.mm(&l.wo, &att), d, &l.post_conv, None, &mut slot.conv[2]);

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
        let m = self.moe(l, &x, il);
        self.tr("ffn_moe_out", il, &m, d);
        let f = self.convolve(&m, d, &l.ffn_conv, None, &mut slot.conv[3]);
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
    /// `l_out-<slot>.f32` as raw f32 for the SAME tokens in one pass): report how far this layer
    /// visit's output is from the reference's, then continue FROM THE REFERENCE'S, so every visit is
    /// measured on the reference's own inputs and one visit's rounding cannot leak into the next.
    fn resync(&self, slot: usize, cur: &mut [f32]) {
        let Ok(dir) = std::env::var("FERRIC_INKLING2_RESYNC") else { return };
        let Ok(bytes) = std::fs::read(format!("{dir}/l_out-{slot}.f32")) else { return };
        if bytes.len() != cur.len() * 4 { return; }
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
        let c = &self.cfg;
        if tokens.is_empty() { return Err("inkling2: no tokens".into()); }
        if cache.slots.len() != c.n_slot { return Err("inkling2: the cache was built for another model".into()); }
        let pos0 = cache.pos;
        let mut cur = self.embed(tokens)?;
        self.trace_row("embd", 0, &cur);
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        for (il, slot) in cache.slots.iter_mut().enumerate().take(c.loop_start) {
            cur = self.layer(slot, il, il, cur, &mut blocks, None, pos0);
            self.trace_row("l_out", il, &cur);
            self.resync(il, &mut cur);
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
                    cur = self.layer(&mut cache.slots[il], il, ip, cur, &mut blocks, None, pos0);
                } else {
                    let msg = self.mix(&bank, &bank_out, &self.loops[ip - c.loop_start].msg_query);
                    cur = self.layer(&mut cache.slots[il], il, ip, cur, &mut blocks, Some(&msg), pos0);
                }
                self.trace_row("l_out", il, &cur);
                self.resync(il, &mut cur);
            }
        }
        for (il, slot) in cache.slots.iter_mut().enumerate().take(c.n_layer).skip(c.loop_end) {
            cur = self.layer(slot, il, il, cur, &mut blocks, None, pos0);
            self.trace_row("l_out", il, &cur);
            self.resync(il, &mut cur);
        }
        cache.pos += tokens.len();
        let x = self.mix(&blocks, &cur, &self.out_res_query);
        let x = rms_rows(&x, c.d, Some(&self.out_norm), c.eps);
        self.trace_row("result_norm", 0, &x);
        Ok(x)
    }

    /// Logits for hidden rows `[n, d]`: `[n, n_vocab]`.
    pub fn head(&self, hidden: &[f32]) -> Vec<f32> {
        let mut lg = self.mm(&self.head, hidden);
        let cap = self.cfg.softcap;
        if cap != 0.0 {
            for v in lg.iter_mut() { *v = (*v * (1.0 / cap)).tanh() * cap; }
        }
        lg
    }

    /// Feed `tokens` and return logits for every one of them, `[t, n_vocab]`.
    pub fn forward(&self, tokens: &[u32], cache: &mut Cache) -> Result<Vec<f32>, String> {
        Ok(self.head(&self.forward_hidden(tokens, cache)?))
    }

    /// Feed `tokens` and return the logits of the last one only, `[n_vocab]`: all a generation step needs.
    pub fn forward_last(&self, tokens: &[u32], cache: &mut Cache) -> Result<Vec<f32>, String> {
        let h = self.forward_hidden(tokens, cache)?;
        Ok(self.head(&h[h.len() - self.cfg.d..]))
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
}
