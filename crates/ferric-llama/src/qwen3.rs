//! **Dense Qwen-family transformer** — PrismML's Ternary Bonsai (1.7B/4B, arch `qwen3`) *and* standard
//! `qwen3` **and `qwen2`** GGUFs off Hugging Face. GQA every layer, SwiGLU, RoPE, RMSNorm; the arch
//! differences are handled by feature-detection: QK-norm (Qwen3 only) and QKV bias (Qwen2 only) are
//! read from tensor presence, and all metadata keys are architecture-prefixed. **Format-agnostic**: each weight
//! loads in whatever quant the GGUF stored it (`QMatrix` over Q2_0/Q4_0/Q4_K/Q6_K/Q8_0 natively, plus a
//! dequant-to-f32 dense fallback for IQ4_XS/IQ4_NL and other kernel-less types), so this runs
//! a PrismML ternary model *and* a genuine `Q4_K_M` model off Hugging Face — which mixes Q4_K and
//! Q6_K, even within one qkv (see `Proj`). The ternary 1.7B is ~450 MB packed, so it fits WebGPU's
//! memory limits and this same code compiles to wasm32 to drive a browser tab.
//!
//! Projection-fusion + KV-cache tricks proven on the 27B: q/k/v fuse into one matmul (when they share
//! a format), gate/up into another, attention resumes from cached K/V so decode is one step per token.
use crate::qwen35::{f32t, qm, qm_cat};
use ferric_core::Context;
use ferric_gguf::{deq_raw, GgufSource, Meta};
use ferric_tensor::kvquant::{KvStore, KvqFmt};
use ferric_tensor::{nn, KvBuf, QMatrix, Tensor};
use crate::lora::{Active, DeviceLora, Slot};
use std::sync::Arc;


/// Env-gated dump matching `llama-eval-callback`'s tensor names, for bisecting a divergence against
/// the reference one tensor at a time. `FERRIC_DUMP=<block index>`.
/// Whether a dump for layer `il` is wanted. Cheap: an env lookup and a parse, no GPU work.
pub(crate) fn dump_on(il: usize) -> bool {
    std::env::var("FERRIC_DUMP").ok().and_then(|w| w.parse::<usize>().ok()) == Some(il)
}

/// ⛔ FOR A TENSOR THAT MUST BE **COMPUTED** IN ORDER TO BE DUMPED. Rust evaluates arguments before
/// the callee runs, so `dump("attn_norm", il, &x.rmsnorm(..))` performs a full RMSNorm **GPU
/// dispatch on every layer of every token in production** and then throws the result away when the
/// env var is unset. That is exactly what happened here: it put decode at 314 dispatches/token
/// against the 290 recorded after the K/V-append fusion — 1 extra per layer, 24 per token on a
/// 24-layer model — and `examples/dispatch_budget.rs` caught it, in an example nothing runs.
///
/// A diagnostic that costs a dispatch when disabled is not disabled. Pass the work as a closure.
pub(crate) fn dump_with(tag: &str, il: usize, f: impl FnOnce() -> Tensor) {
    if !dump_on(il) { return }
    dump(tag, il, &f());
}

pub(crate) fn dump(tag: &str, il: usize, t: &Tensor) {
    if !dump_on(il) { return }
    let v = pollster::block_on(t.to_vec());
    let sum: f64 = v.iter().map(|&x| x as f64).sum();
    println!("  [{il}] {tag:<12} {:?} n={} sum {sum:+.6}", t.shape, v.len());
}


/// Whether `arch` uses NORM (interleaved, partners `2c`/`2c+1`) rather than NEOX (split-half) rope.
///
/// This loader defaults to NEOX because it was written around the Qwen family, so every NORM
/// architecture it picks up rotates the wrong partners until it is named here. That is how `llama`
/// held a `verified` badge while answering "The capital of France is located in the United States" —
/// beating " Paris" by 0.04 logits, near enough to read as working.
///
/// Audited against llama.cpp's `llama_model_rope_type` switch, 2026-08-15.
pub(crate) fn rope_is_interleaved(arch: &str) -> bool {
    matches!(arch, "muse-glimmer" | "llama")
}

/// A plain Qwen3-shaped `Cfg` for tests that need one without a checkpoint. Shared so the two
/// modules that build one cannot drift apart while claiming to test the same thing.
#[cfg(test)]
pub(crate) fn qwen3_test_cfg() -> Cfg {
    Cfg {
        n_embd: 896, n_layer: 4, n_head: 14, n_head_kv: 2, head_dim: 64, n_ff: 4864,
        n_vocab: 151936, eps: 1e-6, rope_base: 1e6, has_qk_norm: true, qkv_bias: false,
        is_gemma: false, embd_scale: 1.0, sliding_window: 0, sliding_pattern: 0,
        gemma2: false, attn_softcap: 0.0, final_softcap: 0.0,
        swa: vec![false; 4], logit_scale: 1.0, post_norms: false, nope_global: false,
        rope_interleaved: false, post_norm_eps: 1e-6, embd_rmsnorm: false,
        yarn_factor: 1.0, linear_factor: 1.0, yarn_orig_ctx: 0,
        mrope_sections: None, mrope_interleaved: false,
    }
}

/// **Which rotation a layer will actually apply**, decided from configuration alone.
///
/// ⛔ Extracted because two wiring mutations SURVIVED a full test run: re-enabling the fused QK
/// kernel under multimodal rope, and making `rope_inner` ignore `mrope_sections` entirely. Both
/// produce a model that loads, emits finite logits and writes fluent, wrong text — and neither was
/// reachable from a test, because `rope_inner` needs a loaded model and no test has weights. A
/// decision that cannot be tested without a checkpoint will not be tested.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum RopePlan {
    /// NEOX split-half pairing, one position per token.
    Neox,
    /// NORM interleaved pairing (`llama`, `muse-glimmer`).
    Norm,
    /// Llama-3 per-frequency scaling, NEOX pairing.
    ScaledNeox,
    /// Llama-3 per-frequency scaling, NORM pairing.
    ScaledNorm,
    /// Multimodal: four positions per token, sections decide which one each sector rotates by.
    /// The bool is `true` for the interleaved rule (`qwen3vl`), `false` for chunked (`qwen2vl`).
    Mrope([u32; 4], bool),
}

/// ⚠ Order matters and is the whole content of this function: multimodal rope SUPERSEDES the scaling
/// and pairing arms, because its sections already encode the pairing and its positions replace the
/// single sequence position. Checking it second would let a vision model silently take plain rope.
pub(crate) fn rope_plan(cfg: &Cfg, has_freqs: bool, neox_override: bool) -> RopePlan {
    if let Some(sections) = cfg.mrope_sections {
        return RopePlan::Mrope(sections, cfg.mrope_interleaved);
    }
    let norm = cfg.rope_interleaved && !neox_override;
    match (has_freqs, norm) {
        (true, true) => RopePlan::ScaledNorm,
        (true, false) => RopePlan::ScaledNeox,
        (false, true) => RopePlan::Norm,
        (false, false) => RopePlan::Neox,
    }
}

/// Whether the fused QK-norm+RoPE kernel may serve this layer. Every `false` is a rotation the fused
/// kernel does not implement.
///
/// ⛔ `mrope` must force `false`: the fused kernel applies ORDINARY rope, but under multimodal rope
/// two sectors fall to the always-zero 4th component and must not rotate at all. Fusing there rotates
/// them — no error, finite logits, fluent wrong text.
pub(crate) fn qk_fusable(
    cfg: &Cfg, has_qk_norm: bool, layer_ropes: bool, has_freqs: bool, neox_override: bool, disabled: bool,
) -> bool {
    has_qk_norm
        && layer_ropes
        && !has_freqs
        && cfg.yarn_factor <= 1.0
        && !(cfg.rope_interleaved && !neox_override)
        && cfg.mrope_sections.is_none()
        && !disabled
}

/// Whether `arch` uses the **interleaved** multimodal-RoPE rule/// Whether `arch` uses the **interleaved** multimodal-RoPE rule (`IMROPE`) rather than the chunked
/// one (`MROPE`). Audited against `llama_model_rope_type` (`src/llama-model.cpp`): `QWEN2VL` and
/// `PADDLEOCR` are MROPE; `QWEN3VL`, `QWEN3VLMOE`, `QWEN35`, `QWEN35MOE` are IMROPE.
///
/// ⚠ This is the SHIPPED predicate the `Cfg` builder consults — kept here so the registry test can
/// call it rather than keep a copy that would pass while the real one drifted.
pub(crate) fn mrope_is_interleaved_arch(arch: &str) -> bool {
    arch == "qwen3vl" || arch == "qwen3vlmoe" || arch.starts_with("qwen35")
}

/// **Phi-3 / Phi-3.5 LongRoPE** — two per-dimension frequency tables and a cos/sin scale, read from
/// `rope_factors_short.weight`, `rope_factors_long.weight` and `{arch}.rope.scaling.attn_factor`.
///
/// ⛔⛔ THIS WAS NOT APPLIED AT ALL, AT ANY LENGTH. The Phi GGUF converter declares no
/// `rope.scaling.type`, so [`crate::arch::rope_scaling`] saw "none" and let the file through, and the
/// loader keyed scaling off `rope_freqs.weight` alone. Phi-3.5-mini (F32 from the authors' weights) on a
/// 155-token prompt: max |logit diff| 6.26 against the authors (transformers 5.7.0), median 2.05,
/// argmax agreeing at 118 of 155 positions — 89,397x their own float32-vs-float64 distance. Short
/// prompts are NOT safe: `short_factor` runs 1.0 -> 2.07, and the attention factor scales every q.k.
///
/// The authors' rule (transformers `_compute_longrope_parameters` + `dynamic_rope_update`, and the
/// same lines in `modeling_phi3.py` in their repo):
///   inv_freq[i] = 1 / (ext[i] * base^(2i/d)),  ext = long_factor if seq_len > original_max_position
///   _embeddings else short_factor, where seq_len = max(position_ids) + 1 OF THIS FORWARD — the absolute
///   position, so a decode step at position 4096 (seq_len 4097) is long even though it feeds one token;
///   cos and sin are both multiplied by attn_factor = sqrt(1 + ln(max/orig) / ln(orig)) — 1.1902 for
///   131072 / 4096 — ALWAYS, whichever table is in force (it is fixed at construction).
///
/// ⚠ The cache at the crossing. The table is chosen per forward, so a conversation that grows past
/// 4096 holds K/V rotated by the SHORT table and would attend to it with LONG-table queries. The
/// authors' answer (their `prepare_inputs_for_generation`: "enforce re-compute cache") is to drop the
/// cache once and recompute the whole sequence with the long table — and every row changes, not just
/// the keys, because each layer's input depends on the attention below it. Ferric does that: see
/// [`Qwen3::longrope_refill`]. Measured on a tiny random Phi3 (orig 16) in transformers 5.7.0, the
/// three behaviours after the crossing: a full re-prefill (this); a stale cache (`model.forward` with
/// the cache kept) 0.34 away from it; and 5.7.0's own `generate()`, which drops the cache but then
/// feeds ONLY THE LAST TOKEN — it matches "that token alone, no context" to 1e-8 at every step after
/// the crossing. That is a transformers regression against the authors' stated intent, not a
/// behaviour to reproduce.
pub(crate) struct LongRope {
    /// Per-dimension multipliers on the inverse frequency, `1/short_factor` and `1/long_factor` —
    /// multiplier form, which is what `rope_scaled` takes (the factors are DIVISORS, as `rope_freqs`).
    short: Tensor,
    long: Tensor,
    /// The factors themselves, host side, for `rope_inv_freq`'s `1 / (ext * base^(2i/d))`.
    short_ext: Vec<f32>,
    long_ext: Vec<f32>,
    /// `original_max_position_embeddings` (4096 on Phi-3.5-mini).
    orig_ctx: usize,
    attn_factor: f32,
}

/// The authors' table switch: `seq_len > original_max_position_embeddings`, with seq_len the last
/// position of THIS forward plus one. Pinned against their rotary module, which at `position_ids`
/// 0..4095 (seq_len 4096) uses the short table and at 0..4096 (4097) the long one.
pub(crate) fn longrope_uses_long(first_pos: usize, t: usize, orig_ctx: usize) -> bool {
    first_pos + t > orig_ctx
}

/// A per-dimension rope scaling, on the host, in the form its authors apply it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum RopeScale {
    None,
    /// `inv / d[c]` — Llama-3's `rope_freqs.weight` (ggml `freq_factors`, divisors) and linear scaling.
    Div(Vec<f32>),
    /// `1 / (ext[c] * base^(2c/d))` — LongRoPE's `short_factor` / `long_factor`, product first.
    Ext(Vec<f32>),
    /// `inv * m[c]` — the dense loader's YaRN, built in multiplier form (`qwen35::yarn_freq_scale`).
    Mul(Vec<f32>),
}

/// **The authors' float32 inverse frequencies** — transformers' `1.0 / (base ** (arange(0, d, 2).float() / d))`
/// with the scaling applied as their code applies it.
///
/// ⛔ Three formulas that look the same are not, and the position multiplies the difference:
///   - the device's `exp(-2c/d * ln base)` (every WGSL rope kernel): Qwen2.5-0.5B at position 30,000
///     sat 18x the authors' float32-vs-float64 distance, Llama-3.2-1B 46x;
///   - the system `powf(base, e)`: for base 500000 it misses the authors' value by an ulp at dims 3 and
///     16 — dim 3 alone is 9e-4 rad at 30k, and it kept Llama at 46x;
///   - `base^e` correctly rounded, with `e` rounded to float32 FIRST (`arange(...).float() / d`) — what
///     torch produces here for bases 1e6 and 500000 at every dim, and within 1 ulp at one dim of 48 for
///     base 10000 / d 96 (torch's `pow` is not itself correctly rounded; 9e-6 rad at position 5000).
///     With it, at position 30,000: Qwen2.5-0.5B worst 1.59x the floor, Llama-3.2-1B 2.21x, Qwen3-0.6B
///     2.31x (device angles: 18x, 46x, 109x). Gate: scripts/lm_floor_conformance.sh.
/// The exponent must be the float32 quotient: for d = 96 (Phi-3) `2c/96` is inexact, and an f64
/// exponent is a different number.
pub(crate) fn rope_inv_freq(base: f32, head_dim: usize, scale: &RopeScale) -> Vec<f32> {
    (0..head_dim / 2).map(|c| {
        let e = (2 * c) as f32 / head_dim as f32;
        let p = (base as f64).powf(e as f64) as f32;
        match scale {
            RopeScale::None => 1.0 / p,
            RopeScale::Div(d) => (1.0 / p) / d[c],
            RopeScale::Ext(x) => 1.0 / (x[c] * p),
            RopeScale::Mul(m) => (1.0 / p) * m[c],
        }
    }).collect()
}

/// `FERRIC_ROPE_DEVICE=1` derives the rope angles on the device, as every kernel did before host tables:
/// the precision gates' can-fail demonstration, not a mode.
pub(crate) fn rope_on_device() -> bool { std::env::var("FERRIC_ROPE_DEVICE").is_ok() }

/// The NVIDIA tier derives its angles on the device (its formula before host tables) — under
/// `FERRIC_ROPE_DEVICE`, like every path, or under `FERRIC_CUDA_ROPE_DEVICE`, which moves ONLY the native
/// tier: `scripts/cuda_rope_conformance.sh`'s negative control, native-with-old-angles against a WGSL
/// path that keeps the exact ones.
#[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
fn native_rope_on_device() -> bool { rope_on_device() || std::env::var("FERRIC_CUDA_ROPE_DEVICE").is_ok() }

/// **One position's rope cos and sin, the authors' way** — angle = the float32 product
/// `f32(position) · inv` (their `inv_freq[None, :] * position_ids[:, :, None]` in float32), its cos and
/// sin taken in f64 and rounded, then times `af` (LongRoPE's attention factor; 1 elsewhere). The ONE
/// place the angles are made: the WGSL rope table and the NVIDIA tier's rope rows both call it, so the
/// two paths rotate by the same float32 numbers and differ only in their kernels' arithmetic.
pub(crate) fn rope_cos_sin(inv: &[f32], position: f32, af: f32, cv: &mut Vec<f32>, sv: &mut Vec<f32>) {
    for &f in inv {
        let a = (position * f) as f64;
        cv.push(a.cos() as f32 * af);
        sv.push(a.sin() as f32 * af);
    }
}

/// The NVIDIA tier's rope rows for positions `first..first + t`: per row `[cos half | sin half]`.
#[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
fn native_rope_rows(inv: &[f32], first: usize, t: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(t * 2 * inv.len());
    let (mut c, mut s) = (Vec::with_capacity(inv.len()), Vec::with_capacity(inv.len()));
    for r in 0..t {
        c.clear(); s.clear();
        rope_cos_sin(inv, (first + r) as f32, 1.0, &mut c, &mut s);
        out.extend_from_slice(&c); out.extend_from_slice(&s);
    }
    out
}

/// Which rows a rope table covers: a run `start..start+t` (one sequence), or explicit per-row positions
/// (batched decode, one row per sequence).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RopeRows {
    Run(usize, usize),
    At(Vec<u32>),
}

pub struct Cfg {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub n_vocab: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub has_qk_norm: bool, // Qwen3 has it, Qwen2/Llama don't
    pub qkv_bias: bool,    // Qwen2 has q/k/v biases; Qwen3/Llama don't
    pub is_gemma: bool,    // Gemma: (1+w) norms, √d embed scale, post-attn/post-ffn norms, gelu, per-layer rope
    pub embd_scale: f32,   // Gemma scales token embeddings by √n_embd; 1.0 otherwise
    pub sliding_window: usize, // Gemma local layers attend to the last `sliding_window` tokens (0 = full)
    pub sliding_pattern: usize, // 1 global layer every `pattern` (Gemma-3=6, Gemma-2=2); 0 = non-Gemma
    pub gemma2: bool,      // Gemma-2 only: logit softcapping + uniform rope (Gemma-3 dropped both)
    pub attn_softcap: f32, // Gemma-2 attention-score softcap (50); 0 = none
    pub final_softcap: f32, // Gemma-2 final-logit softcap (30); 0 = none
    /// **Per-layer** sliding-window flag, length `n_layer`. `true` = local (windowed) attention.
    ///
    /// A scalar `sliding_pattern` cannot express every schedule, and reading one where the file stores
    /// an array is not a graceful degradation — `u()` returns `Err`, the fallback yields 0, and the
    /// model silently runs every layer global. Muse Glimmer ships the schedule as an
    /// `attention.sliding_window_pattern` array of 52 flags (1,1,1,0 repeating), so it is read directly
    /// and the modular Gemma rule is used only to synthesise this vector when a scalar is what's there.
    pub swa: Vec<bool>,
    /// Multiplies the final logits, after the LM head and **before** `final_softcap`.
    ///
    /// Verified against llama.cpp's `muse-glimmer.cpp` rather than the model card: Meta's write-up
    /// describes "extra query scaling to set the target logit scale", which reads as an *attention*
    /// scale, but the graph applies `ggml_scale(cur, f_logit_scale)` after `lm_head` and keeps
    /// `kq_scale = 1/sqrt(head_dim)`. Putting it on the queries would have produced fluent, wrong text.
    pub logit_scale: f32,
    /// Post-attention / post-FFN norms exist (Gemma, Muse Glimmer). Detected from the tensors present,
    /// not from the architecture name, because two unrelated families use them.
    pub post_norms: bool,
    /// **NoPE on global layers**: RoPE is applied only to sliding-window layers, and the full-attention
    /// layers carry no positional encoding at all. Muse Glimmer's design — local layers keep relative
    /// order via RoPE while the global layers stay position-free. `hparams.is_swa(il)` gates the rope
    /// call in llama.cpp's graph; this mirrors that.
    pub nope_global: bool,
    /// RoPE pairs consecutive dims (`2c`, `2c+1`) rather than split-half (`c`, `c+half`).
    ///
    /// llama.cpp calls these NORM and NEOX and resolves one per architecture. Muse Glimmer is NORM,
    /// and its GGUF converter runs `_unpermute_for_rope` so the stored Q/K rows are already in that
    /// order. Rotating the wrong pairs is invisible: it loads, the logits stay finite, and the text is
    /// fluent nonsense.
    pub rope_interleaved: bool,
    /// Epsilon for the POST-attention / POST-FFN norms, which on Muse Glimmer is 1e-8 — not the
    /// `attention.layer_norm_rms_epsilon` every other norm uses. llama.cpp hardcodes it with the
    /// comment "Different to f_norm_rms_eps for post-attn / post-FFN norms".
    pub post_norm_eps: f32,
    /// Normalise the token embeddings to unit RMS with NO learned weight before layer 0.
    ///
    /// `muse-glimmer.cpp` does `build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1)`. Measured on this
    /// checkpoint the table is *already* row-normalised (per-row RMS 0.062409..0.062552, ratio 1.0023),
    /// so the op is within 0.3% of a uniform x16 — but it lands on the RESIDUAL, which the scale-
    /// invariant RMSNorms downstream cannot recover.
    pub embd_rmsnorm: bool,
    /// `rope.scaling.type == "linear"` factor (positions divided by it); 1.0 means none.
    pub linear_factor: f32,
    /// YaRN context-extension factor from `rope.scaling.type == "yarn"`; 1.0 means none.
    ///
    /// This is a SEPARATE mechanism from the Llama-3 `rope_freqs.weight` tensor, and this loader used
    /// to implement only that one — so any qwen3-arch checkpoint declaring YaRN (PrismML's Ternary
    /// Bonsai declares factor 4) silently got no rope scaling at all.
    pub yarn_factor: f32,
    pub yarn_orig_ctx: usize,
    /// **Multimodal RoPE sections** (`{arch}.rope.dimension_sections`) — `Some` only for the
    /// `qwen2vl`/`qwen3vl` family. `[24,20,20,0]` for Qwen3-VL, `[16,24,24,0]` for Qwen2-VL.
    /// `None` means ordinary RoPE and nothing below changes.
    pub mrope_sections: Option<[u32; 4]>,
    /// `true` for the **interleaved** rule (`qwen3vl`, `qwen35`), `false` for chunked (`qwen2vl`).
    pub mrope_interleaved: bool,
}

/// Does this architecture pass `dense_first = true` to `set_swa_pattern`?
///
/// Per-architecture in the reference, so it is a list here too rather than a heuristic. Transcribed
/// from the `set_swa_pattern(` call sites in `.reference/llama.cpp/src/models/`: `modern-bert.cpp:10`,
/// `laguna.cpp:41`, `smallthinker.cpp:11` and `cohere2moe.cpp:33` pass `true`; every other call site
/// (gemma2/3/3n, gemma-embedding, cohere2, olmo2, phi3, llama4, afmoe, exaone4, exaone-moe, mellum,
/// plamo3, openai-moe, deepseek4) takes the `false` default.
///
/// ⚠ Adding an architecture here CHANGES ITS SCHEDULE. Check the reference's own call site before
/// adding one — the two arms differ only in phase and both look reasonable at a glance.
pub(crate) fn dense_first_swa(arch: &str) -> bool {
    matches!(arch, "modern-bert" | "laguna" | "smallthinker" | "cohere2moe")
}

impl Cfg {
    pub fn from_gguf(g: &impl GgufSource) -> Result<Cfg, String> {
        // The metadata keys are prefixed by the architecture (qwen2.*, qwen3.*, llama.*, …). Read it
        // once so one loader serves the whole dense Qwen/Llama family.
        let arch = match g.metadata().get("general.architecture") { Some(Meta::Str(s)) => s.clone(), _ => "qwen3".into() };
        let u = |k: &str| match g.metadata().get(&format!("{arch}.{k}")) { Some(Meta::U(v)) => Ok(*v as usize), _ => Err(format!("missing {arch}.{k}")) };
        let f = |k: &str| match g.metadata().get(&format!("{arch}.{k}")) { Some(Meta::F(v)) => Ok(*v as f32), _ => Err(format!("missing {arch}.{k}")) };
        let n_vocab = match g.metadata().get("tokenizer.ggml.tokens") { Some(Meta::Arr(a)) => a.len(), _ => return Err("no tokens".into()) };
        let n_head = u("attention.head_count")?;
        // Some arches (qwen2) omit key_length; then head_dim = embedding_length / head_count.
        let head_dim = u("attention.key_length").unwrap_or_else(|_| u("embedding_length").unwrap_or(0) / n_head.max(1));
        let is_gemma = arch.starts_with("gemma");
        let gemma2 = arch == "gemma2";
        let n_embd = u("embedding_length")?;
        Ok(Cfg {
            n_embd,
            n_layer: u("block_count")?,
            n_head,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim,
            n_ff: u("feed_forward_length")?,
            n_vocab,
            eps: f("attention.layer_norm_rms_epsilon")?,
            // Gemma-2 omits rope.freq_base (uniform 10000 default); other arches require it.
            rope_base: f("rope.freq_base").unwrap_or(10000.0),
            has_qk_norm: g.tensor("blk.0.attn_q_norm.weight").is_some(),
            // `FERRIC_NO_QKV_BIAS` drops Qwen2's q/k/v biases on EVERY path — a negative control only:
            // `scripts/cuda_conformance.sh` must see it move the native tier's logits, or that gate has
            // not shown it can see the bias at all.
            qkv_bias: g.tensor("blk.0.attn_q.bias").is_some() && std::env::var("FERRIC_NO_QKV_BIAS").is_err(),
            is_gemma,
            embd_scale: if is_gemma { (n_embd as f32).sqrt() } else { 1.0 },
            sliding_window: u("attention.sliding_window").unwrap_or(0),
            // Global-attention layer every `pattern` layers: Gemma-2 alternates (2), Gemma-3 is 1-in-6.
            sliding_pattern: u("attention.sliding_window_pattern").unwrap_or(if gemma2 { 2 } else if is_gemma { 6 } else { 0 }),
            gemma2,
            attn_softcap: f("attn_logit_softcapping").unwrap_or(0.0),
            final_softcap: f("final_logit_softcapping").unwrap_or(0.0),
            swa: {
                // Prefer the explicit per-layer array; fall back to the modular rule only when the
                // file stores a scalar. Order matters: `u()` on an Arr returns Err, so checking the
                // array FIRST is what stops a hybrid schedule from collapsing to all-global.
                let n = u("block_count").unwrap_or(0);
                match g.metadata().get(&format!("{arch}.attention.sliding_window_pattern")) {
                    Some(Meta::Arr(a)) => a.iter().map(|m| match m {
                        Meta::U(v) => *v != 0,
                        Meta::I(v) => *v != 0,
                        Meta::Bool(v) => *v,
                        _ => false,
                    }).collect(),
                    _ => {
                        // ⛔⛔ THIS WAS WRONG IN TWO WAYS AND BOTH FAILED SILENTLY.
                        //
                        // (1) It was gated on `is_gemma`, so ANY other architecture carrying a scalar
                        //     sliding-window pattern collapsed to all-global. A model that should run
                        //     2-in-3 local layers ran 0 — plausible output, degraded long range.
                        // (2) It implemented only llama.cpp's `dense_first = false` arm. ModernBERT
                        //     (`modern-bert.cpp:10`) and Laguna (`laguna.cpp:41`) pass `true`, which
                        //     makes the FIRST layer of each group global rather than the last. At
                        //     p = 3 that is layer 0 vs layer 2 — the same NUMBER of global layers in
                        //     a different phase, which no count-based check can catch.
                        //
                        // `Option` rather than an integer because `None` (no pattern declared) and
                        // `Some(0)` are OPPOSITES in the reference: it says "no SWA" by never calling
                        // `set_swa_pattern`, while `set_swa_pattern(0)` short-circuits every layer to
                        // windowed. The old `p > 0 &&` conflated them.
                        //
                        // ⚠ Provably inert on every checkpoint on this machine: no local GGUF declares
                        // a SCALAR pattern. Gemma-2/3 and Phi-3.5 declare only `sliding_window`, and
                        // Gemma-4 and Muse-Glimmer take the array arm above. The Gemma defaults below
                        // reproduce the old schedule exactly (`il % p != p-1` == `il % p < p-1`).
                        let declared = u("attention.sliding_window_pattern").ok();
                        let p = declared.or(if gemma2 { Some(2) } else if is_gemma { Some(6) } else { None });
                        ferric_tensor::nn::swa_schedule(n, p, dense_first_swa(&arch))
                    }
                }
            },
            logit_scale: f("logit_scale").unwrap_or(1.0),
            post_norms: g.tensor("blk.0.post_attention_norm.weight").is_some(),
            nope_global: arch == "muse-glimmer",
            // llama.cpp resolves NORM vs NEOX per architecture. `llama` is listed under "normal RoPE,
            // operating on pairs of consecutive head values" — NORM — while the Qwen family this
            // loader was written around is NEOX. One loader serves both, so this must be per-arch.
            //
            // Getting it wrong cost a `verified` badge: Llama-3.2-1B answered "The capital of France
            // is located in the United States" with NEOX and "Paris. The Eiffel Tower is a famous"
            // with NORM. Ġlocated beat ĠParis by 0.04 logits — near-miss, not noise, which is exactly
            // why it read as working.
            rope_interleaved: rope_is_interleaved(&arch) || std::env::var("FERRIC_ROPE_NORM").is_ok(),
            post_norm_eps: if arch == "muse-glimmer" { 1e-8 } else { f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) },
            embd_rmsnorm: arch == "muse-glimmer",
            yarn_factor: match crate::arch::rope_scaling(g.metadata(), &arch, &["yarn", "linear"])? {
                (t, f) if t == "yarn" => f, _ => 1.0 },
            // Linear scaling divides every position by the factor — every inverse frequency x 1/factor.
            linear_factor: match crate::arch::rope_scaling(g.metadata(), &arch, &["yarn", "linear"])? {
                (t, f) if t == "linear" => f, _ => 1.0 },
            yarn_orig_ctx: u("rope.scaling.original_context_length").unwrap_or(0),
            // ⚠ Absent means ordinary RoPE, not "assume zeros" — an empty sections array would make
            // every sector fall to the 4th component and rotate nothing at all.
            mrope_sections: match g.metadata().get(&format!("{arch}.rope.dimension_sections")) {
                Some(Meta::Arr(a)) if !a.is_empty() => {
                    let mut v = [0u32; 4];
                    for (i, m) in a.iter().take(4).enumerate() {
                        v[i] = match m { Meta::U(x) => *x as u32, Meta::I(x) => *x as u32, _ => 0 };
                    }
                    (v.iter().sum::<u32>() > 0).then_some(v)
                }
                _ => None,
            },
            mrope_interleaved: mrope_is_interleaved_arch(&arch),
        })
    }
}

/// Consecutive runs of equal quant format, as index ranges over `types`, in order.
///
/// ⚠ ORDER IS THE INVARIANT, not the grouping. `Proj::Split` concatenates its parts along dim 1 and
/// every consumer addresses the result positionally (`qkv.narrow(1, 0, q_out)` is q, the next
/// `kv_out` columns are k, and so on). Runs must therefore be contiguous and emitted left to right:
/// grouping by format *value* — collecting all the Q5_K tensors together — would silently permute
/// the columns and mis-slice every head. The ranges below tile `0..types.len()` exactly.
fn same_format_runs(types: &[u32]) -> Vec<std::ops::Range<usize>> {
    let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
    for i in 0..types.len() {
        match runs.last_mut() {
            Some(r) if types[i] == types[i - 1] => r.end = i + 1,
            _ => runs.push(i..i + 1),
        }
    }
    runs
}

/// A projection that is *logically* one matmul emitting several stacked outputs (q|k|v, gate|up).
/// If every part shares a quant format it's byte-fused into one QMatrix (the fast path); real Q4_K_M
/// and Q5_K_M models mix formats even within qkv (V is often bumped a level above Q/K), so mixed
/// projections fuse the *consecutive same-format runs* and concatenate those — same result, one
/// dispatch per run rather than one per tensor.
pub(crate) enum Proj {
    Fused(QMatrix),
    Split(Vec<QMatrix>),
}
impl Proj {
    pub(crate) fn load(ctx: &Arc<Context>, g: &impl GgufSource, names: &[&str]) -> Result<Proj, String> {
        let types: Vec<u32> = names.iter().map(|n| g.tensor(n).map(|t| t.ggml_type).unwrap_or(0)).collect();
        if names.len() == 1 { return Ok(Proj::Fused(qm(ctx, g, names[0])?)); }
        // File-backed weights stay where the file put them, so separate tensors cannot be stacked
        // into one matrix: one multiply per tensor, joined. Same values as the fused form.
        if names.iter().all(|n| crate::qwen35::file_backed(g, n)) {
            return Ok(Proj::Split(names.iter().map(|n| qm(ctx, g, n)).collect::<Result<_, _>>()?));
        }
        if types.windows(2).all(|w| w[0] == w[1]) { return Ok(Proj::Fused(qm_cat(ctx, g, names)?)); }
        // FERRIC_NO_PROJ_GROUP forces one matmul per tensor — for a controlled A/B of the grouping in
        // the SAME binary, the way FERRIC_NOFUSE does for the SwiGLU fusion below.
        // ⚠ `is_err()` is FALSE for a set-but-EMPTY var, so `FERRIC_NO_PROJ_GROUP= ` still takes the
        // un-grouped arm. Clear it with `env -u`, never by setting it empty, or the A/B is vacuous.
        if std::env::var("FERRIC_NO_PROJ_GROUP").is_ok() {
            return Ok(Proj::Split(names.iter().map(|n| qm(ctx, g, n)).collect::<Result<_, _>>()?));
        }
        // ⭐ GROUP CONSECUTIVE SAME-FORMAT TENSORS instead of giving up on the whole projection.
        //
        // The all-or-nothing test above is right that one matmul cannot span two quant formats, but
        // it was throwing away the partial fusion. Q5_K_M is the common case and it stores
        // attn_q and attn_k as Q5_K while bumping attn_v to Q6_K — so a mixed qkv fell all the way
        // back to THREE matmuls and TWO `cat`s per layer, where two matmuls and one cat suffice.
        let parts = same_format_runs(&types).iter()
            .map(|r| if r.len() == 1 { qm(ctx, g, names[r.start]) } else { qm_cat(ctx, g, &names[r.clone()]) })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Proj::Split(parts))
    }
    pub(crate) fn matmul(&self, x: &Tensor) -> Tensor {
        match self {
            Proj::Fused(w) => x.matmul_q(w),
            Proj::Split(ws) => {
                let mut out = x.matmul_q(&ws[0]);
                for w in &ws[1..] { out = out.cat(&x.matmul_q(w), 1); }
                out
            }
        }
    }
    /// gate_up projection + SwiGLU. When gate|up is one fused Q4_K/Q5_K/Q6_K weight, one fused kernel
    /// does both (no [t, 2·n_ff] intermediate); otherwise the plain matmul + SwiGLU. Same result either way.
    pub(crate) fn gate_up_swiglu(&self, x: &Tensor, n_ff: usize) -> Tensor {
        // FERRIC_NOFUSE forces the un-fused path — for controlled A/B of the fusion, same binary.
        if std::env::var("FERRIC_NOFUSE").is_err() {
            if let Proj::Fused(w) = self {
                if let Some(o) = x.try_matmul_swiglu(w) { return o; }
            }
        }
        self.matmul(x).swiglu(n_ff)
    }
}

pub struct Layer {
    attn_norm: Tensor,
    ffn_norm: Tensor,
    q_norm: Option<Tensor>, // QK-norm: Qwen3 only
    k_norm: Option<Tensor>,
    wqkv: Proj, // q | k | v stacked (fused if same format, else separate matmuls concatenated)
    qkv_bias: Option<Tensor>, // Qwen2: concatenated q|k|v bias, added after the projection
    q_out: usize,
    kv_out: usize,
    wo: QMatrix,
    ffn_gate_up: Proj,
    ffn_gate_out: usize,
    ffn_down: QMatrix,
    /// **Gated GQA** (Muse Glimmer): a sigmoid gate computed from the layer's *normed input* — not
    /// from the attention output — and multiplied into the attention result BEFORE `wo`. Matches
    /// llama.cpp: `gate = sigmoid(wqkv_gate · attn_inp); cur = cur * gate`.
    attn_gate: Option<QMatrix>,
    /// Whether this layer applies RoPE at all. False on Muse Glimmer's global layers (NoPE).
    rope: bool,
    post_attn_norm: Option<Tensor>, // Gemma: normalizes the attn output before the residual add
    post_ffn_norm: Option<Tensor>,  // Gemma: normalizes the ffn output before the residual add
    rope_base: f32,                 // per-layer RoPE θ (Gemma alternates local 1e4 / global 1e6)
    window: usize,                  // sliding-window size for this layer (0 = full attention)
}

/// Per-layer attention K/V history. One step per token: append the new K/V into a grow-in-place
/// `KvBuf` (no O(len) re-concatenate), then attend over the [len, width] view of all of it.
#[derive(Default)]
pub struct Cache {
    pub pos: usize,
    kv: Vec<(KvBuf, KvBuf)>,
    /// Block-quantized twin of `kv`. **Empty unless KV quantization is on**, and when it is on `kv`
    /// is the empty one — the two are never both populated, because holding the f32 rows as well
    /// would spend the memory the quantization exists to save.
    q: Vec<(KvStore, KvStore)>,
    fmt: Option<KvqFmt>,
    /// The LoRA adapters this sequence runs with, and each one's multiplier. Empty = the base model.
    /// Per SEQUENCE rather than per model, so a batched decode can give every row its own adapter.
    lora: Vec<(Arc<DeviceLora>, f32)>,
    /// NVIDIA tier: THIS sequence's K/V on the device. `None` until a native step runs on it.
    ///
    /// Rows `[0, min(device, wgsl))` are identical in both stores; the longer one holds the rest and
    /// is brought over lazily — device → `kv` in [`Cache::layer_kv`] / [`Cache::kv_mut`] before any
    /// WGSL forward reads it, `kv` → device at the start of a native step. So either path can run
    /// next, in any order, and neither ever reads a stale row.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
    native: Option<NativeKv>,
    /// Token ids of the cached rows, while every row has one (`ids.len() == pos`). A LongRoPE model
    /// needs them to recompute the cache when the table changes — see `Qwen3::longrope_refill`.
    ids: Vec<u32>,
    /// Which LongRoPE table the cached rows were rotated with (`Some(true)` = long); `None` on a model
    /// without LongRoPE, or for rows installed from outside (`set_layers`).
    rope_long: Option<bool>,
}
/// The device half of a [`Cache`] (see its `native` field) and the context its rows are pulled with.
#[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
struct NativeKv { kv: ferric_tensor::cuda::DevKv, ctx: Arc<Context> }
impl Cache {
    /// Forget every position from `n` on — a speculative step's rejected drafts. f32 caches only (a
    /// quantized store packs rows in blocks); `false` = not done, and the caller must not speculate.
    pub fn truncate(&mut self, n: usize) -> bool {
        if self.fmt.is_some() || !self.q.is_empty() || n > self.pos { return false; }
        for (k, v) in &mut self.kv { let m = n.min(k.len()); k.truncate(m); v.truncate(m.min(v.len())); }
        // The recorded ids are always rows [0, ids.len()), so cutting them at `n` keeps them true: a
        // LongRoPE recompute must never replay a rejected draft.
        let keep = n.min(self.ids.len());
        self.ids.truncate(keep);
        self.pos = n;
        true
    }

    /// Default (f32) cache, unless `FERRIC_KVQ` asks otherwise. See [`Cache::with_kvq`].
    pub fn new(cfg: &Cfg) -> Cache { Cache::with_kvq(cfg, kvq_from_env()) }

    /// A cache whose K/V rows are stored as `fmt` quantization blocks — `None` for today's f32.
    ///
    /// **Opt-in, and it must stay opt-in**: this trades accuracy for memory, so it is the caller's
    /// choice and never a silent change to an existing run. `Cache::new` reads `FERRIC_KVQ`
    /// (`q8_0` | `q4_0` | `q4_1`; unset or `off`/`f32` = off) once, here, rather than per layer per
    /// step — the format cannot change mid-sequence, so re-reading it in the decode loop would be
    /// both slower and a way for a half-quantized cache to exist.
    /// Explicit KV cache configuration — **the constructor a browser must use.**
    ///
    /// [`Cache::new`] and [`Cache::with_kvq`] read `FERRIC_KVQ` / `FERRIC_KVQ_K_AXIS` through
    /// `std::env::var`, and on `wasm32-unknown-unknown` there IS no environment: `var` always errs, so
    /// those paths silently pin the browser to an f32 cache. That is precisely backwards — memory is
    /// the binding constraint in a tab, not on a workstation — so the knob has to be passable as an
    /// argument, not only as an env var.
    ///
    /// `grouped_k` picks the token-grouped layout for K. See §M of `docs/sota-feature-matrix.md`: on
    /// qwen2.5-0.5b it takes q4_0 from perplexity 106.6 to 32.2 against an f32 cache's 31.2, at 7.11x
    /// the context per GB.
    pub fn with_kv_config(cfg: &Cfg, fmt: Option<KvqFmt>, grouped_k: bool) -> Cache {
        match fmt {
            None => Cache::with_kvq(cfg, None),
            Some(f) => Cache {
                pos: 0,
                kv: Vec::new(),
                q: (0..cfg.n_layer)
                    .map(|_| (if grouped_k { KvStore::grouped(f) } else { KvStore::block(f) }, KvStore::block(f)))
                    .collect(),
                fmt: Some(f),
                ..Cache::default()
            },
        }
    }

    pub fn with_kvq(cfg: &Cfg, fmt: Option<KvqFmt>) -> Cache {
        match fmt {
            None => Cache { pos: 0, kv: (0..cfg.n_layer).map(|_| (KvBuf::default(), KvBuf::default())).collect(), q: Vec::new(), fmt: None, ..Cache::default() },
            Some(f) => Cache {
                pos: 0,
                kv: Vec::new(),
                // K and V are configured SEPARATELY, because the measurement is asymmetric: at 4
                // bits on real captured K/V, grouping along tokens takes K from 0.09591 to 0.03495
                // relative RMSE and V from 0.08660 to only 0.07010. K has outlier channels; V does
                // not. Grouping V would buy ~nothing and cost it a staging tail and a permute per read.
                //
                // Default is block/block — today's behaviour, byte for byte. `FERRIC_KVQ_K_AXIS=grouped`
                // opts K into the token-grouped layout. Opt-in rather than inferred from the bit width,
                // because a flag that silently changes layout below some threshold is the kind of magic
                // that makes a regression impossible to attribute.
                q: (0..cfg.n_layer).map(|_| (k_store(f), KvStore::block(f))).collect(),
                fmt: Some(f),
                ..Cache::default()
            },
        }
    }

    /// Rows the NVIDIA tier holds that the WGSL store does not yet — `0` off-tier.
    pub fn native_ahead(&self) -> usize {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
        if let Some(n) = &self.native { return n.kv.len.min(self.pos.saturating_sub(n.kv.base)).saturating_sub(self.kv.first().map_or(0, |p| p.0.len())); }
        0
    }
    /// Bring every row that exists only on the NVIDIA device into the WGSL store, so the cache can be
    /// read or copied as a whole. A no-op off-tier or when nothing is pending. Forward passes do this
    /// themselves; call it before [`Cache::layers`] (e.g. a prefix-cache snapshot).
    pub fn sync_native(&mut self) {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
        {
            let Some(n) = &mut self.native else { return };
            // ⚠ Rows past `pos` are DEAD — a caller that rewinds (a speculative step dropping rejected
            // drafts, `pos` set back by hand) leaves them on the device. Pulling them would hand the WGSL
            // path history the sequence never kept.
            let rows = self.pos.saturating_sub(n.kv.base);
            if n.kv.len > rows { n.kv.len = rows; }
            let n = &*n;
            if self.fmt.is_some() { return; }
            let have = self.kv.first().map_or(0, |p| p.0.len());
            let dev = n.kv.len;
            if dev <= have { return; }
            let (cnt, w) = (dev - have, n.kv.width());
            for il in 0..self.kv.len() {
                // ⛔ A failed readback cannot be papered over: the WGSL store would be missing rows the
                // sequence has already attended to. Panic with the reason rather than continue on a hole.
                let (k, v) = n.kv.read_rows(il, have, cnt)
                    .unwrap_or_else(|| panic!("native tier: could not read back K/V rows {have}..{dev} of layer {il}"));
                let (kb, vb) = &mut self.kv[il];
                kb.append(&n.ctx, &Tensor::from_vec(&n.ctx, &k, &[cnt, w]));
                vb.append(&n.ctx, &Tensor::from_vec(&n.ctx, &v, &[cnt, w]));
            }
        }
    }

    /// The KV-cache quantization format in force, or `None` for f32.
    pub fn kvq_fmt(&self) -> Option<KvqFmt> { self.fmt }

    /// **Choose this sequence's LoRA adapters** — the per-request selection. Each entry is an adapter
    /// uploaded with [`Qwen3::upload_lora`] and a multiplier (1.0 = as trained; PEFT's own `scaling` is
    /// already inside the adapter). Several entries SUM, as PEFT does with several active adapters.
    /// An empty selection is the base model.
    ///
    /// ⛔ Only before the first token. The K/V rows already in this cache were computed through the
    /// adapted k/v projections of whatever was selected then; switching mid-sequence would attend over
    /// history the new adapter never produced — fluent, and wrong. Refused, not ignored.
    pub fn set_adapters(&mut self, sel: Vec<(Arc<DeviceLora>, f32)>) -> Result<(), String> {
        if self.pos > 0 {
            return Err(format!("set_adapters on a cache already {} tokens in: its K/V were computed under \
                                the previous selection", self.pos));
        }
        self.lora = sel;
        Ok(())
    }

    /// The adapters this sequence runs with.
    pub fn adapters(&self) -> &[(Arc<DeviceLora>, f32)] { &self.lora }

    /// A key naming the selection — `""` for the base model. ⛔ A prefix/prompt cache MUST include it:
    /// K/V computed under one adapter are not the K/V of the same tokens under another (or none), and
    /// seeding across selections serves a request with another request's fine-tune.
    pub fn adapter_key(&self) -> String {
        self.lora.iter().map(|(d, s)| format!("{}@{s}", d.id)).collect::<Vec<_>>().join("+")
    }

    /// Which LongRoPE table the cached rows were rotated with (`Some(true)` = long). `None` on a model
    /// without LongRoPE, and for rows installed with `set_layers` until `set_history` says.
    pub fn rope_long(&self) -> Option<bool> { self.rope_long }

    /// Declare the ids of the rows just installed with `set_layers`/`set_layers_q`, and the LongRoPE
    /// table they were rotated with — what a prefix cache knows about the rows it seeds.
    pub fn set_history(&mut self, ids: &[u32], rope_long: Option<bool>) {
        assert_eq!(ids.len(), self.pos, "set_history: {} ids for {} cached rows", ids.len(), self.pos);
        self.ids = ids.to_vec();
        self.rope_long = rope_long;
    }

    /// Record `t` rows just appended: their ids when known, the LongRoPE table they were rotated with
    /// (`None` without LongRoPE), and the position.
    ///
    /// History stays complete only while EVERY row has an id: one row without (an embeddings forward,
    /// a manually positioned cache) leaves `ids` short of `pos` for good — both then grow by the same
    /// count — and that is what makes a later refill refuse instead of recomputing from a partial
    /// sequence. (So the `len == pos` test below is not what keeps it honest; it only stops an
    /// incomplete history from growing for nothing.)
    fn note_rows(&mut self, ids: Option<&[u32]>, t: usize, rope_long: Option<bool>) {
        if let Some(ids) = ids {
            debug_assert_eq!(ids.len(), t);
            if self.ids.len() == self.pos { self.ids.extend_from_slice(ids); }
        }
        self.rope_long = rope_long;
        self.pos += t;
    }

    /// The LongRoPE crossing, cache side: `None` when rows rotated with the table `want_long` may
    /// simply be appended; otherwise the cache is CLEARED and the whole sequence (history + `tokens`)
    /// is returned for one prefill. Panics when the history is unknown — see `Qwen3::longrope_refill`.
    fn take_for_refill(&mut self, want_long: bool, tokens: &[u32]) -> Option<Vec<u32>> {
        if self.pos == 0 || self.rope_long == Some(want_long) { return None; }
        assert!(self.ids.len() == self.pos,
                "LongRoPE: this forward needs the {} table but the {} cached rows were rotated with the other \
                 one, and their token ids are unknown ({} recorded) — cannot recompute them",
                if want_long { "long" } else { "short" }, self.pos, self.ids.len());
        let mut all = std::mem::take(&mut self.ids);
        all.extend_from_slice(tokens);
        self.clear();
        Some(all)
    }

    /// Empty every layer's K/V (same format and layout), the ids and the position.
    fn clear(&mut self) {
        for kv in &mut self.kv { *kv = (KvBuf::default(), KvBuf::default()); }
        let empty = |s: &KvStore| if s.is_grouped() { KvStore::grouped(s.fmt()) } else { KvStore::block(s.fmt()) };
        for (k, v) in &mut self.q { *k = empty(k); *v = empty(v); }
        self.pos = 0;
        self.ids.clear();
        self.rope_long = None;
    }

    /// **Device bytes the K/V caches actually occupy right now**, summed over layers.
    ///
    /// This is the number the memory claim is made on. For a quantized cache it is `QKvCache::bytes()`
    /// — allocated code+scale words, so it counts the slack from capacity doubling. For an f32 cache
    /// `KvBuf` exposes no capacity, so this reports `len × width × 4`, which **under**counts the same
    /// slack. Both errors push the ratio down, so the reported saving is a floor, not a best case.
    pub fn kv_bytes(&self) -> usize {
        match self.fmt {
            None => self.kv.iter().map(|(k, v)| (k.len() * k.width() + v.len() * v.width()) * 4).sum(),
            Some(_) => self.q.iter().map(|(k, v)| k.bytes() + v.bytes()).sum(),
        }
    }

    /// Live K/V bytes, ignoring allocated slack — what the FORMAT buys, as opposed to what the device
    /// is holding. `kv_bytes()` counts allocated capacity and both stores grow by doubling, so
    /// `kv_bytes() / kv_f32_bytes()` understates the format ratio by up to 2x. See
    /// [`ferric_tensor::kvquant::QKvCache::live_bytes`].
    pub fn kv_live_bytes(&self) -> usize {
        match self.fmt {
            None => self.kv_bytes(),
            Some(_) => self.q.iter().map(|(k, v)| k.live_bytes() + v.live_bytes()).sum(),
        }
    }

    /// What the same live rows would cost as f32 — `kv_bytes()`'s denominator, on either kind of cache.
    pub fn kv_f32_bytes(&self) -> usize {
        match self.fmt {
            None => self.kv_bytes(),
            Some(_) => self.q.iter().map(|(k, v)| k.f32_bytes() + v.f32_bytes()).sum(),
        }
    }

    /// Per-layer (K, V) buffers — for a prefix cache that copies them.
    ///
    /// **Refuses on a quantized cache** rather than returning the empty `kv` vec. Silently handing back
    /// zero-row buffers would make `PrefixCache::insert` store an empty prefix and `seed` install one,
    /// i.e. a cache that is quietly not a cache — the class of failure this file already carries two
    /// panics for. Quantized prefix reuse needs `QKvCache::clone_prefix`, which does not exist.
    pub fn layers(&self) -> &[(KvBuf, KvBuf)] {
        assert!(self.fmt.is_none(), "Cache::layers() on a KV-quantized cache: the f32 buffers are empty. \
                                     Use Cache::layers_q().");
        // ⛔ With the NVIDIA tier on, the newest rows can live only on the device. `KvBuf::clone_prefix`
        // CLAMPS to what it holds, so a prefix-cache snapshot taken here would store a silently SHORTER
        // prefix than it is indexed under, and every later hit would attend to a hole. Refuse instead.
        assert!(self.native_ahead() == 0,
                "Cache::layers(): {} rows live only on the NVIDIA device — call Cache::sync_native() first",
                self.native_ahead());
        &self.kv
    }
    /// Mutable access to layer `il`'s (K, V) — used by batched decode, which walks N caches per layer.
    pub fn kv_mut(&mut self, il: usize) -> &mut (KvBuf, KvBuf) {
        assert!(self.fmt.is_none(), "Cache::kv_mut() on a KV-quantized cache; use Cache::layer_kv()");
        self.sync_native();
        &mut self.kv[il]
    }
    /// Layer `il`'s K/V store, whichever kind this cache holds. The one place the two differ.
    fn layer_kv(&mut self, il: usize) -> LayerKv<'_> {
        self.sync_native();
        match self.fmt {
            None => LayerKv::F32(&mut self.kv[il]),
            Some(_) => LayerKv::Quant(&mut self.q[il]),
        }
    }
    /// Per-layer quantized (K, V) — the quantized twin of [`Cache::layers`], for a prefix cache that
    /// copies them with [`ferric_tensor::kvquant::QKvCache::clone_prefix`].
    ///
    /// Refuses on an f32 cache for the same reason `layers` refuses on a quantized one: the vector is
    /// EMPTY there, and a prefix cache that stored zero rows would be a cache that is quietly not a
    /// cache.
    pub fn layers_q(&self) -> &[(KvStore, KvStore)] {
        assert!(self.fmt.is_some(), "Cache::layers_q() on an f32 cache: the quantized vector is empty. \
                                     Use Cache::layers().");
        &self.q
    }

    /// Install pre-computed quantized KV. The caller must set [`Cache::pos`] to match.
    ///
    /// The format must be the one this cache was built with. Seeding q4_0 rows into a cache that will
    /// append q8_0 blocks would put two layouts in one buffer, and the reconstruction of the older
    /// rows would be wrong in a way that reads as fluent drift.
    pub fn set_layers_q(&mut self, kv: Vec<(KvStore, KvStore)>) {
        let Some(f) = self.fmt else {
            panic!("Cache::set_layers_q() on an f32 cache would install rows the attention path will \
                    not read. Use Cache::set_layers().");
        };
        assert!(kv.iter().all(|(k, v)| k.fmt() == f && v.fmt() == f),
                "seeding {:?} rows into a {:?} cache: one buffer cannot hold two block layouts, and \
                 the older rows would reconstruct wrong with no error",
                kv.first().map(|(k, _)| k.fmt()), f);
        self.q = kv;
        self.ids.clear();
        self.rope_long = None;
    }

    /// Install pre-computed KV, e.g. a prefix copied from an earlier request.
    ///
    /// The caller must set [`Cache::pos`] to match; `crate::prefix::PrefixCache::seed` does both, and
    /// getting them out of step means the model ropes the next token at the wrong position.
    pub fn set_layers(&mut self, kv: Vec<(KvBuf, KvBuf)>) {
        assert!(self.fmt.is_none(), "Cache::set_layers() on a KV-quantized cache would install f32 rows \
                                     the attention path will not read. Use Cache::set_layers_q().");
        self.kv = kv;
        // The device rows described the OLD history. Keep the allocation, forget the rows: the next
        // native step pushes the new ones over.
        #[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
        if let Some(n) = &mut self.native { n.kv.len = 0; }
        self.ids.clear();
        self.rope_long = None;
    }
}

/// Where a layer's K/V history lives. `F32` is today's `KvBuf` pair and is what a default `Cache` holds.
enum LayerKv<'a> {
    F32(&'a mut (KvBuf, KvBuf)),
    Quant(&'a mut (KvStore, KvStore)),
}

/// `FERRIC_KVQ` → a KV block format. Unset, empty, `off`, `0`, `f32` and `none` all mean f32.
///
/// An unrecognised value **panics** instead of falling back to f32: `FERRIC_KVQ=q8` (a real typo — the
/// ggml name is `q8_0`) would otherwise run the full-precision path while the operator believed the
/// cache was a quarter the size, and the only symptom would be memory that failed to drop.
/// The K side's layout. `FERRIC_KVQ_K_AXIS=grouped` picks per-channel-across-32-tokens; anything else,
/// including unset, keeps the shipped per-block layout.
///
/// Unrecognised values PANIC rather than falling back, for the same reason `kvq_from_env` does: a
/// typo would quietly run the layout the operator thought they had replaced, and the only symptom
/// would be an accuracy number that failed to improve.
pub fn k_axis_grouped() -> bool {
    match std::env::var("FERRIC_KVQ_K_AXIS").unwrap_or_default().trim().to_ascii_lowercase().as_str() {
        "" | "block" | "per_block" => false,
        "grouped" | "group" | "token" => true,
        other => panic!("FERRIC_KVQ_K_AXIS={other:?} is not a KV axis. Use \"grouped\" or \"block\"."),
    }
}

/// The K-side store for `fmt` under the current axis choice — shared by every runtime that wires
/// grouped K, so the env var means one thing everywhere.
pub fn k_store_from_env(f: KvqFmt) -> KvStore { k_store(f) }

fn k_store(f: KvqFmt) -> KvStore {
    if k_axis_grouped() { KvStore::grouped(f) } else { KvStore::block(f) }
}

pub fn kvq_from_env() -> Option<KvqFmt> {
    let raw = std::env::var("FERRIC_KVQ").unwrap_or_default();
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "" | "off" | "0" | "f32" | "none" => None,
        "q8_0" => Some(KvqFmt::Q8_0),
        "q4_0" => Some(KvqFmt::Q4_0),
        "q4_1" => Some(KvqFmt::Q4_1),
        other => panic!("FERRIC_KVQ={other:?} is not a KV cache format. Use one of {:?}, or unset it for f32.",
                        KvqFmt::ALL.map(|f| f.name())),
    }
}

/// Where the token-embedding rows come from.
///
/// `embed` already gathers only the prompt's rows — it never needs the whole table — so on a large
/// vocabulary the table is pure resident weight for no benefit. On Qwen2.5-0.5B `token_embd` is 144.6 MB
/// against 380 MB of layers, and a prompt touches a few kilobytes of it.
enum EmbdTable {
    Resident(crate::toktable::TokTable),
    /// Rows fetched per lookup. The caller must have them available — in a browser that means staged, and
    /// the tokens are known before the forward, so it is exact rather than speculative.
    Streamed { backing: Arc<dyn ferric_tier::Backing + Send + Sync>, base: u64 },
}

pub struct Qwen3 {
    pub cfg: Cfg,
    /// Set when layer weights are streamed rather than resident. `None` is the ordinary path and costs
    /// nothing — the branch in `run_layers` is one `Option` check per layer.
    pub stream: Option<crate::stream::LayerStream>,
    ctx: Arc<Context>,
    tok_embd: EmbdTable,
    layers: Vec<Layer>,
    out_norm: Tensor,
    lm_head: QMatrix,
    embd_type: u32,
    rope_freqs: Option<Tensor>, // Llama-3 rope-scaling factors [head_dim/2]; None for Qwen
    /// Phi-3 LongRoPE: two tables switched per forward, plus a cos/sin scale. See [`LongRope`].
    longrope: Option<LongRope>,
    /// The per-dimension rope scaling, host side, in its authors' form — what `rope_table` builds from.
    rope_scale: RopeScale,
    /// Host-built cos/sin tables for the forward in flight, keyed by rows, base and LongRoPE table:
    /// built once and read by every layer (Gemma 3 alternates two bases, so there can be two).
    rope_tabs: std::cell::RefCell<Vec<((RopeRows, u32, Option<bool>), Tensor, Tensor)>>,
    /// GPTQ calibration hook: when Some, each linear's input activation is captured (name → tensor) during
    /// the forward, for building per-layer input Hessians. None (default) = zero overhead.
    pub cap: std::cell::RefCell<Option<Vec<(String, Tensor)>>>,
    /// NVIDIA tier 2: the resident decode graph, built lazily on the first eligible decode step.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
    native: std::cell::RefCell<NativeSlot>,
    /// `general.architecture` — decides the q/k row order a LoRA adapter must be bound to.
    arch: String,
    /// Phi-3 stores q|k|v as one `attn_qkv` weight and gate|up as one `ffn_up`; a LoRA pair can only
    /// target the weights as stored.
    fused_qkv: bool,
    fused_gate_up: bool,
}
/// The NVIDIA decode graph's lifecycle on one model: built on the first eligible step, or refused
/// ONCE with the reason printed — a refusal used to retry (and re-read every norm from the GPU) on
/// every token.
#[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
#[derive(Default)]
enum NativeSlot { #[default] Untried, Refused, Ready(ferric_tensor::cuda::DecodeGraph, Option<Vec<f32>>) }
/// Build one transformer layer from a weight source.
///
/// Extracted from `Qwen3::load` unchanged, so a layer can also be built **on demand** from bytes a tier
/// has just fetched — which is what [`Qwen3::load_streaming`] needs. Every weight here goes through
/// `GgufSource`, and that is the property which makes streaming a matter of swapping the source rather
/// than rewriting the model.
pub fn build_layer(
    ctx: &Arc<Context>,
    g: &impl GgufSource,
    cfg: &Cfg,
    il: usize,
) -> Result<Layer, String> {
    let nrm = |name: &str, n: usize| -> Result<Tensor, String> {
        Ok(Tensor::from_vec(ctx, &g.dequant(name)?, &[n]))
    };
            let b = |s: &str| format!("blk.{il}.{s}");
            let qkv_bias = if cfg.qkv_bias {
                let mut bias = g.dequant(&b("attn_q.bias"))?;
                bias.extend(g.dequant(&b("attn_k.bias"))?);
                bias.extend(g.dequant(&b("attn_v.bias"))?);
                Some(Tensor::from_vec(ctx, &bias, &[1, bias.len()]))
            } else { None };
            // Q/K/V: Qwen/Llama store three separate weights (we fuse them); Phi-3 stores ONE pre-fused
            // `attn_qkv` (q|k|v stacked) — load it directly and take the split widths from the config.
            let (wqkv, q_out, kv_out) = if g.tensor(&b("attn_qkv.weight")).is_some() {
                (Proj::load(ctx, g, &[&b("attn_qkv.weight")])?, cfg.n_head * cfg.head_dim, cfg.n_head_kv * cfg.head_dim)
            } else {
                (Proj::load(ctx, g, &[&b("attn_q.weight"), &b("attn_k.weight"), &b("attn_v.weight")])?,
                 g.tensor(&b("attn_q.weight")).ok_or("no attn_q")?.dims[1] as usize,
                 g.tensor(&b("attn_k.weight")).ok_or("no attn_k")?.dims[1] as usize)
            };
            // FFN gate|up: Qwen/Llama store separate `ffn_gate`+`ffn_up`; Phi-3 pre-fuses them into
            // `ffn_up` ([2·n_ff, n_embd], gate first) — same layout our SwiGLU fast-path already expects.
            let (ffn_gate_up, ffn_gate_out) = if g.tensor(&b("ffn_gate.weight")).is_some() {
                (Proj::load(ctx, g, &[&b("ffn_gate.weight"), &b("ffn_up.weight")])?,
                 g.tensor(&b("ffn_gate.weight")).unwrap().dims[1] as usize)
            } else {
                (Proj::load(ctx, g, &[&b("ffn_up.weight")])?, cfg.n_ff)
            };
            // Gemma alternates attention: 1 global layer every 6 (full attn, θ=rope_base=1e6), the rest
            // local (sliding-window, θ=1e4). Non-Gemma layers are always full causal (window 0).
            // Local (sliding-window) layer unless it's the global one every `sliding_pattern` layers.
            let is_local = cfg.swa.get(il).copied().unwrap_or(false);
            // Gemma-3 alternates rope θ (local 1e4 / global rope_base=1e6); Gemma-2 is uniform (rope_base=1e4).
            // Gemma-3 alone uses a DUAL theta: local layers rotate at 1e4 while global layers use
            // rope_base (1e6). Gemma-2 is uniform. This rule must stay keyed on `is_gemma` — it was
            // keyed on `is_local` alone, and the moment `is_local` stopped meaning "Gemma local layer"
            // every other windowed architecture silently had its theta replaced by 10000. Muse Glimmer
            // rotates its local layers at rope_base = 500000; at 1e4 the model loads, produces finite
            // logits, and emits newlines forever.
            //
            // The local θ is DECLARED by current converters as `rope.freq_base_swa` (from the authors'
            // `rope_local_base_freq`, 10000 on every released Gemma 3) and is read from there; a file
            // without the key gets the authors' 10000. ModernBERT is the reason not to hardcode it: two
            // bases that happen to match on one checkpoint make a one-base port exact there and wrong
            // on the next.
            //
            // Negative controls for `scripts/lm_conformance.sh`: `FERRIC_ONE_ROPE` rotates the local
            // layers at the global base, `FERRIC_NO_SWA` lets them see the whole sequence. Each must
            // move the logits, or the gate has not shown it can see that mechanism.
            let local_base = || -> f32 {
                let arch = match g.metadata().get("general.architecture") { Some(Meta::Str(a)) => a.clone(), _ => String::new() };
                match g.metadata().get(&format!("{arch}.rope.freq_base_swa")) { Some(Meta::F(v)) => *v as f32, _ => 10000.0 }
            };
            let one_rope = std::env::var("FERRIC_ONE_ROPE").is_ok();
            let rope_base = if cfg.is_gemma && !cfg.gemma2 && is_local && !one_rope { local_base() } else { cfg.rope_base };
            let window = if is_local && std::env::var("FERRIC_NO_SWA").is_err() { cfg.sliding_window } else { 0 };
            Ok(Layer {
                attn_norm: nrm(&b("attn_norm.weight"), cfg.n_embd)?,
                ffn_norm: nrm(&b("ffn_norm.weight"), cfg.n_embd)?,
                q_norm: if cfg.has_qk_norm { Some(nrm(&b("attn_q_norm.weight"), cfg.head_dim)?) } else { None },
                k_norm: if cfg.has_qk_norm { Some(nrm(&b("attn_k_norm.weight"), cfg.head_dim)?) } else { None },
                wqkv,
                qkv_bias,
                q_out,
                kv_out,
                wo: qm(ctx, g, &b("attn_output.weight"))?,
                ffn_gate_up,
                ffn_gate_out,
                ffn_down: qm(ctx, g, &b("ffn_down.weight"))?,
                attn_gate: match g.tensor(&b("attn_gate.weight")) {
                    Some(_) => Some(qm(ctx, g, &b("attn_gate.weight"))?),
                    None => None,
                },
                // NoPE on the global layers; every other architecture ropes every layer.
                rope: !cfg.nope_global || is_local,
                post_attn_norm: if cfg.post_norms { Some(nrm(&b("post_attention_norm.weight"), cfg.n_embd)?) } else { None },
                post_ffn_norm: if cfg.post_norms { Some(nrm(&b("post_ffw_norm.weight"), cfg.n_embd)?) } else { None },
                rope_base,
                window,
            })
}

/// A forward pass paused between layers.
///
/// Exists for callers that must **await** something mid-pass — a browser fetching the next layer's
/// weights. A loop that runs to completion cannot do that, and on wasm there is no thread to block on a
/// read, so without this the entire layer set must be resident before a step begins. That is precisely
/// what capped the browser path's peak memory at the whole model regardless of its budget.
pub struct Step {
    x: Tensor,
    pos: usize,
    il: usize,
    n_layer: usize,
    n_tokens: usize,
    /// The step's token ids, recorded into the cache's history at `step_finish`.
    ids: Vec<u32>,
}

impl Step {
    /// The layer [`Qwen3::step_layer`] will apply next, or `None` when the layers are done.
    ///
    /// A caller stages *this* layer's weights before calling `step_layer`, and may release the previous
    /// one afterwards — which is what bounds peak residency to the pinned set plus one layer.
    pub fn next_layer(&self) -> Option<usize> { (self.il < self.n_layer).then_some(self.il) }
    pub fn layers_done(&self) -> usize { self.il }
}

impl Qwen3 {
    /// Bytes one sequence's state may take once it has been fed `n` tokens, at f32 (`FERRIC_KVQ` takes
    /// less). `examples/fit_state.rs` holds this against what a real sequence is charged.
    pub fn state_bytes(&self, n: usize) -> u64 {
        let c = &self.cfg;
        (c.n_layer * c.n_head_kv * c.head_dim * 2 * KvBuf::rows_for(n) * 4) as u64
    }

    /// **Upload a LoRA adapter for UNMERGED application** — the adapter stays separate from the base
    /// weights (which may be quantized), and any number of adapters can be resident at once. Select it
    /// per sequence with [`Cache::set_adapters`]; a batched decode honours each row's selection.
    ///
    /// Binds the adapter to this model's q/k row order (a PEFT adapter on a `llama` GGUF has its q/k
    /// `lora_B` rows permuted as the converter permuted the base) and refuses any pair whose layer,
    /// projection or shape this model does not have. For the adapter MERGED into the weights instead,
    /// load through `ferric_load::lora::LoraMerged`.
    pub fn upload_lora(&self, adapter: &ferric_load::lora::LoraAdapter) -> Result<Arc<DeviceLora>, String> {
        let c = &self.cfg;
        let bound = adapter.bind(&self.arch, c.n_head, c.n_head_kv, ferric_load::lora::RowOrder::Gguf)?;
        let geo = crate::lora::Geometry {
            n_layer: c.n_layer, n_embd: c.n_embd, q_out: c.n_head * c.head_dim, kv_out: c.n_head_kv * c.head_dim,
            n_ff: c.n_ff, fused_qkv: self.fused_qkv, fused_gate_up: self.fused_gate_up,
        };
        Ok(Arc::new(DeviceLora::build(&self.ctx, &bound, &geo)?))
    }

    /// Start/stop capturing linear-input activations for GPTQ calibration.
    pub fn set_capture(&self, on: bool) { *self.cap.borrow_mut() = if on { Some(Vec::new()) } else { None }; }
    /// Take the captured (name, activation) pairs, leaving capture off.
    pub fn take_capture(&self) -> Vec<(String, Tensor)> { self.cap.borrow_mut().take().unwrap_or_default() }
    fn grab(&self, name: String, t: &Tensor) { if let Some(v) = self.cap.borrow_mut().as_mut() { v.push((name, t.clone())); } }
}

impl Qwen3 {
    pub fn load(ctx: &Arc<Context>, g: &impl GgufSource) -> Result<Qwen3, String> {
        Self::load_inner(ctx, g, true)
    }

    /// Load with layer weights **streamed** from `path` under a byte budget.
    ///
    /// Only the layer weights stream; embeddings, norms and the LM head stay resident, which mirrors
    /// every production streaming engine — they are a small share of the parameters and are touched on
    /// every token regardless. Slower than resident by design: the saving is memory, the cost is
    /// re-uploading each layer per visit.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_streaming(ctx: &Arc<Context>, path: &str, budget_bytes: u64) -> Result<Qwen3, String> {
        Self::load_streaming_with(ctx, path, budget_bytes, None, true)
    }

    /// Streamed load with an explicit backing and overlap setting — the seam a benchmark needs in order
    /// to measure the tier against a device slower than a warm page cache.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_streaming_with(
        ctx: &Arc<Context>,
        path: &str,
        budget_bytes: u64,
        backing: Option<Arc<dyn ferric_tier::Backing + Send + Sync>>,
        overlap: bool,
    ) -> Result<Qwen3, String> {
        let file = ferric_gguf::GgufFile::open(path)?;
        let cfg = Cfg::from_gguf(&file)?;
        // Build everything EXCEPT the layers, so peak memory never includes the full weight set — a
        // load path that materialised them first and then dropped them would defeat the purpose.
        let mut m = Self::load_inner(ctx, &file, false)?;
        let b = match backing {
            Some(b) => b,
            None => Arc::new(ferric_tier::FileBacking::open(path).map_err(|e| e.to_string())?),
        };
        m.stream = Some(crate::stream::open_with(ctx, path, b, budget_bytes, cfg, overlap)?);
        Ok(m)
    }

    /// Load everything EXCEPT the layers, then attach a stream that materialises them on demand.
    ///
    /// The constructor a browser uses: no path, no filesystem, and peak memory never includes the full
    /// weight set — a load path that built the layers and then dropped them would defeat the purpose.
    pub fn from_stream(
        ctx: &Arc<Context>,
        g: &impl GgufSource,
        stream: crate::stream::LayerStream,
        embd: Option<(Arc<dyn ferric_tier::Backing + Send + Sync>, u64)>,
    ) -> Result<Qwen3, String> {
        let mut m = Self::load_inner_embd(ctx, g, false, embd)?;
        m.stream = Some(stream);
        Ok(m)
    }

    fn load_inner(ctx: &Arc<Context>, g: &impl GgufSource, resident: bool) -> Result<Qwen3, String> {
        Self::load_inner_embd(ctx, g, resident, None)
    }

    /// `embd = Some((backing, base))` streams the token-embedding table instead of loading it.
    ///
    /// Skipping the load matters rather than loading-then-freeing: on this model the table is 144.6 MB,
    /// and a path that materialised it first would put that in the peak — which is the number a memory
    /// budget is judged on.
    fn load_inner_embd(
        ctx: &Arc<Context>,
        g: &impl GgufSource,
        resident: bool,
        embd: Option<(Arc<dyn ferric_tier::Backing + Send + Sync>, u64)>,
    ) -> Result<Qwen3, String> {
        let cfg = Cfg::from_gguf(g)?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        // Gemma's `(1+w)` RMSNorm is folded into the weight at GGUF-conversion time (llama.cpp adds 1 to
        // every `*_norm` weight), so at runtime it's a plain rmsnorm·weight — no offset here. `nrm` just
        // loads a norm tensor (kept as one helper so the Gemma post-norms load the same way).
        let nrm = |name: &str, n: usize| -> Result<Tensor, String> {
            Ok(Tensor::from_vec(ctx, &g.dequant(name)?, &[n]))
        };
        if resident {
            for il in 0..cfg.n_layer {
                layers.push(build_layer(ctx, g, &cfg, il)?);
            }
        }
        let head = if g.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
        // ⚠ RECIPROCAL. `rope_freqs.weight` holds ggml's `freq_factors`, which ggml applies as
        // `theta / ff` (ops.cpp: `rope_yarn(theta/ff, …)`) — DIVISORS. Llama-3.2-1B ships values running
        // 1.0 → 32.0 (1.0 on the high-frequency dims); passed through as multipliers they once shortened
        // the low-frequency wavelengths by 32x instead of stretching them — the exact inverse of the
        // context extension they encode. Nothing errors and short prompts look fine.
        //
        // YaRN and Llama-3 rope scaling are different mechanisms that both end up as a per-dim factor on
        // the inverse frequency. Llama-3 ships an explicit tensor of divisors; YaRN is computed from
        // metadata, already in multiplier form (`yarn_freq_scale` builds `(1/factor)·(1−ramp) + ramp`).
        // Only one is ever present. Recorded here in the form each is applied (`rope_inv_freq`).
        let half = cfg.head_dim / 2;
        let rope_scale = if std::env::var("FERRIC_NO_ROPE_FREQS").is_ok() { RopeScale::None }
            else if let Some(t) = g.tensor("rope_freqs.weight") {
                let n = t.dims[0] as usize;
                if n != half { return Err(format!("rope_freqs.weight has {n} factors for head_dim {}", cfg.head_dim)); }
                let f = g.dequant("rope_freqs.weight")?;
                RopeScale::Div(f[..n].iter().map(|&x| if x != 0.0 { x } else { 1.0 }).collect())
            } else if cfg.linear_factor > 1.0 {
                RopeScale::Div(vec![cfg.linear_factor; half])
            } else if cfg.yarn_factor > 1.0 {
                RopeScale::Mul(crate::qwen35::yarn_freq_scale(cfg.head_dim, cfg.rope_base, cfg.yarn_factor,
                                                             cfg.yarn_orig_ctx, 32.0, 1.0))
            } else { RopeScale::None };
        Ok(Qwen3 {
            cap: std::cell::RefCell::new(None),
            #[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
            native: std::cell::RefCell::new(NativeSlot::Untried),
            tok_embd: match &embd {
                Some((b, base)) => EmbdTable::Streamed { backing: Arc::clone(b), base: *base },
                None => EmbdTable::Resident(crate::toktable::TokTable::load(g, "token_embd.weight")?),
            },
            out_norm: nrm("output_norm.weight", cfg.n_embd)?,
            lm_head: qm(ctx, g, head)?,
            embd_type: g.tensor("token_embd.weight").ok_or("no token_embd")?.ggml_type,
            // The device path's multiplier table (`FERRIC_ROPE_DEVICE`, and the `rope_freqs.is_some()` guards
            // on the fused and native paths), derived from the host record above: DIVISORS inverted.
            rope_freqs: match &rope_scale {
                RopeScale::None | RopeScale::Ext(_) => None,
                RopeScale::Div(d) => Some(Tensor::from_vec(ctx, &d.iter().map(|&x| 1.0 / x).collect::<Vec<f32>>(), &[d.len()])),
                RopeScale::Mul(m) => Some(Tensor::from_vec(ctx, m, &[m.len()])),
            },
            rope_scale,
            rope_tabs: std::cell::RefCell::new(Vec::new()),
            longrope: Self::load_longrope(ctx, g, &cfg)?,
            arch: match g.metadata().get("general.architecture") { Some(Meta::Str(a)) => a.clone(), _ => "qwen3".into() },
            fused_qkv: g.tensor("blk.0.attn_qkv.weight").is_some(),
            fused_gate_up: g.tensor("blk.0.ffn_gate.weight").is_none(),
            cfg, ctx: ctx.clone(), layers, stream: None,
        })
    }

    /// The LongRoPE tables, when the file carries them — keyed on the TENSORS, because the converter
    /// declares no `rope.scaling.type` for them (which is how they went unapplied).
    fn load_longrope(ctx: &Arc<Context>, g: &impl GgufSource, cfg: &Cfg) -> Result<Option<LongRope>, String> {
        let (s, l) = ("rope_factors_short.weight", "rope_factors_long.weight");
        match (g.tensor(s).is_some(), g.tensor(l).is_some()) {
            (false, false) => return Ok(None),
            (true, true) => {}
            _ => return Err(format!("the file carries only one of {s} and {l} — LongRoPE needs both")),
        }
        if g.tensor("rope_freqs.weight").is_some() {
            return Err("the file carries rope_freqs.weight AND LongRoPE factors — two scalings, refused".into());
        }
        let arch = match g.metadata().get("general.architecture") { Some(Meta::Str(a)) => a.clone(), _ => String::new() };
        let md_u = |k: &str| match g.metadata().get(&format!("{arch}.{k}")) { Some(Meta::U(v)) => Some(*v as usize), _ => None };
        let orig_ctx = md_u("rope.scaling.original_context_length")
            .ok_or("LongRoPE factors without rope.scaling.original_context_length — the switch point is unknown")?;
        // The converter writes the authors' value; a file without it gets the authors' formula (the
        // same one transformers applies when `attention_factor` is absent).
        let attn_factor = match g.metadata().get(&format!("{arch}.rope.scaling.attn_factor")) {
            Some(Meta::F(v)) => *v as f32,
            _ => {
                let ctx_len = md_u("context_length").unwrap_or(orig_ctx);
                let scale = ctx_len as f64 / orig_ctx as f64;
                if scale <= 1.0 { 1.0 } else { (1.0 + scale.ln() / (orig_ctx as f64).ln()).sqrt() as f32 }
            }
        };
        let half = cfg.head_dim / 2;
        let factors = |name: &str| -> Result<Vec<f32>, String> {
            let f = g.dequant(name)?;
            if f.len() != half {
                return Err(format!("{name} has {} factors for head_dim {} ({half} expected)", f.len(), cfg.head_dim));
            }
            Ok(f)
        };
        let (short_ext, long_ext) = (factors(s)?, factors(l)?);
        // DIVISORS in the file (the authors' `1 / (ext * base^(2i/d))`); multipliers for `rope_scaled`.
        let mult = |f: &[f32]| Tensor::from_vec(ctx, &f.iter().map(|&x| 1.0 / x).collect::<Vec<f32>>(), &[half]);
        Ok(Some(LongRope { short: mult(&short_ext), long: mult(&long_ext), short_ext, long_ext, orig_ctx, attn_factor }))
    }

    /// **The rope cos/sin tables `[rows, head_dim/2]`, built on the host the authors' way**: inverse
    /// frequencies from [`rope_inv_freq`], angle = `f32(position) * inv` (their float32 product), cos and
    /// sin of that angle, and — LongRoPE — both times the attention factor in float32, where their
    /// `emb.cos() * attention_scaling` rounds it. Cached for the forward in flight: every layer reads
    /// the same table, so it is built and uploaded once per forward, not once per layer.
    fn rope_table(&self, rows: &RopeRows, base: f32) -> (Tensor, Tensor) {
        let (first, t) = match rows { RopeRows::Run(s, t) => (*s, *t), RopeRows::At(p) => (0, p.len()) };
        let long = match rows {
            RopeRows::Run(..) => self.longrope_long(first, t),
            // Batching is refused on a LongRoPE model (`batching_supported`), so rows never mix tables.
            RopeRows::At(_) => { assert!(self.longrope.is_none(), "LongRoPE rows cannot be batched"); None }
        };
        let key = (rows.clone(), base.to_bits(), long);
        let mut cache = self.rope_tabs.borrow_mut();
        if let Some((_, c, sn)) = cache.iter().find(|(k, _, _)| *k == key) { return (c.clone(), sn.clone()); }
        // A new forward (other rows) retires the previous one's tables.
        cache.retain(|((r, _, _), _, _)| *r == key.0);
        let inv = match (&self.longrope, long) {
            (Some(lr), Some(l)) => rope_inv_freq(base, self.cfg.head_dim, &RopeScale::Ext(if l { lr.long_ext.clone() } else { lr.short_ext.clone() })),
            _ => rope_inv_freq(base, self.cfg.head_dim, &self.rope_scale),
        };
        let af = match &self.longrope {
            Some(lr) if std::env::var("FERRIC_LONGROPE_NO_ATTN_FACTOR").is_err() => lr.attn_factor,
            _ => 1.0,
        };
        let half = inv.len();
        let (mut cv, mut sv) = (Vec::with_capacity(t * half), Vec::with_capacity(t * half));
        for r in 0..t {
            let p = match rows { RopeRows::Run(s, _) => (s + r) as f32, RopeRows::At(ps) => ps[r] as f32 };
            rope_cos_sin(&inv, p, af, &mut cv, &mut sv);
        }
        let (c, sn) = (Tensor::from_vec(&self.ctx, &cv, &[t, half]), Tensor::from_vec(&self.ctx, &sv, &[t, half]));
        cache.push((key, c.clone(), sn.clone()));
        (c, sn)
    }

    /// Which LongRoPE table a forward of `t` rows starting at position `first_pos` uses: `None` on a
    /// model without LongRoPE. `FERRIC_LONGROPE=short|long` forces one — the negative controls of
    /// `scripts/phi3_longrope_conformance.sh`.
    fn longrope_long(&self, first_pos: usize, t: usize) -> Option<bool> {
        let lr = self.longrope.as_ref()?;
        Some(match std::env::var("FERRIC_LONGROPE").as_deref() {
            Ok("short") => false,
            Ok("long") => true,
            _ => longrope_uses_long(first_pos, t, lr.orig_ctx),
        })
    }

    /// Account for `t` rows just appended to `cache`. Every path that appends K/V ends here.
    fn advance(&self, cache: &mut Cache, ids: Option<&[u32]>, t: usize) {
        let long = self.longrope_long(cache.pos, t);
        cache.note_rows(ids, t, long);
    }

    /// **The crossing.** When this forward needs a different LongRoPE table from the one the cached
    /// rows were rotated with — a conversation growing past `original_max_position_embeddings`, or a
    /// prefix seeded from a request on the other side of it — clear the cache and return the WHOLE
    /// sequence to prefill again, as the authors' `generate` intends ("enforce re-compute cache").
    /// `None` when the cache can simply be extended. See [`LongRope`] for what the alternatives do.
    ///
    /// ⛔ Refuses (panics) when the cached rows' ids are unknown: extending would attend with one
    /// table to keys rotated by the other — fluent, finite, and not the model.
    ///
    /// `FERRIC_LONGROPE_NO_REFILL=1` keeps the stale cache instead — what the authors' bare
    /// `model.forward` does with a cache across the crossing. A negative control, not a mode.
    fn longrope_refill(&self, tokens: &[u32], cache: &mut Cache) -> Option<Vec<u32>> {
        let want = self.longrope_long(cache.pos, tokens.len())?;
        if std::env::var("FERRIC_LONGROPE_NO_REFILL").is_ok() { return None; }
        cache.take_for_refill(want, tokens)
    }

    /// The paths with no token ids (embeddings in, the stepping forward) cannot refill: refuse a
    /// forward that would mix tables rather than run it. See [`Self::longrope_refill`].
    fn longrope_guard(&self, cache: &Cache, t: usize) {
        if let Some(want) = self.longrope_long(cache.pos, t) {
            assert!(cache.pos == 0 || cache.rope_long == Some(want),
                    "LongRoPE: {} cached rows use the other table from the one this forward needs, and this \
                     path has no token ids to recompute them — use forward_cached", cache.pos);
        }
    }

    /// `embed` without the weightless embedding norm — the row gather only.
    ///
    /// The token path normalises immediately; the multimodal path must not, because the norm has to
    /// see the image rows too. Both call this.
    pub fn embed_raw(&self, tokens: &[u32]) -> Tensor { self.embed_inner(tokens, false) }

    pub fn embed(&self, tokens: &[u32]) -> Tensor { self.embed_inner(tokens, true) }

    fn embed_inner(&self, tokens: &[u32], norm: bool) -> Tensor {
        let v = self.embed_rows(tokens, norm);
        Tensor::from_vec(&self.ctx, &v, &[tokens.len(), self.cfg.n_embd])
    }
    /// The dequantised (and, if the arch wants it, scaled/normed) embedding rows on the HOST — the
    /// native tier copies one of these to the device per token instead of round-tripping a Tensor.
    fn embed_rows(&self, tokens: &[u32], norm: bool) -> Vec<f32> {
        let d = self.cfg.n_embd;
        // Gather + dequantize just the prompt's rows on the CPU, in whatever format the embedding
        // table is stored (Q2_0/Q4_K/…) — beats parking the whole table on the GPU for a gather.
        let row_bytes = ferric_gguf::type_size(self.embd_type, d).expect("embd type");
        let mut v = Vec::with_capacity(tokens.len() * d);
        let mut scratch = vec![0u8; row_bytes];
        for &t in tokens {
            let off = t as usize * row_bytes;
            let row: &[u8] = match &self.tok_embd {
                EmbdTable::Resident(tbl) => &tbl[off..off + row_bytes],
                EmbdTable::Streamed { backing, base } => {
                    backing.read_at(base + off as u64, &mut scratch).expect("embedding row not available");
                    &scratch
                }
            };
            v.extend(deq_raw(row, d, self.embd_type).expect("embed row"));
        }
        // Gemma scales the token embeddings by √n_embd (identity elsewhere, embd_scale == 1.0).
        if self.cfg.embd_scale != 1.0 { for x in &mut v { *x *= self.cfg.embd_scale; } }
        // Muse Glimmer normalises the embedding rows to unit RMS with NO learned weight before the
        // first layer. Done on the CPU here because the rows were just dequantised here anyway.
        if norm && self.cfg.embd_rmsnorm && std::env::var("FERRIC_NO_EMBDNORM").is_err() {
            let eps = self.cfg.eps;
            for row in v.chunks_mut(d) {
                let ms = row.iter().map(|x| x * x).sum::<f32>() / d as f32;
                let inv = 1.0 / (ms + eps).sqrt();
                for x in row.iter_mut() { *x *= inv; }
            }
        }
        v
    }

    /// Full RoPE over head_dim (Qwen rotates the whole head). Llama-3 applies its per-frequency
    /// `rope_freqs` scaling; Qwen has none, so it's plain RoPE.
    /// Whether this layer can take the fused QK-norm+RoPE kernel. Every clause is a rotation the
    /// fused kernel does NOT implement, and getting one wrong is silent: the model loads, the logits
    /// are finite, and the text is fluent and wrong. `FERRIC_NO_QK_FUSE` forces the composed path for
    /// a controlled A/B in the same binary.
    fn qk_rope_fusable(&self, l: &Layer) -> bool {
        qk_fusable(&self.cfg, l.q_norm.is_some() && l.k_norm.is_some(), l.rope,
                   self.rope_freqs.is_some() || self.longrope.is_some(), std::env::var("FERRIC_NEOX").is_ok(),
                   std::env::var("FERRIC_NO_QK_FUSE").is_ok())
    }

    fn rope(&self, x: &Tensor, n_heads: usize, offset: usize, base: f32,
            mrope: Option<&[u32]>) -> Tensor {
        let r = self.rope_inner(x, n_heads, offset, base, mrope);
        // YaRN scales cos/sin by (1 + 0.1·ln factor). Derivation from llama-context.cpp: the two
        // adjustments there cancel to yarn_attn_factor = 1.0 for a non-DeepSeek model, and ggml's
        // `rope_yarn` then re-multiplies by exactly this term inside the kernel. (The same arithmetic
        // yields 1.0 for deepseek2, which is why that model wants no extra scale.)
        //
        // Llama-3 `rope_freqs` scaling carries NO such factor, so this is gated on YaRN specifically.
        if self.cfg.yarn_factor > 1.0 {
            let m = 1.0 + 0.1 * self.cfg.yarn_factor.ln();
            return r.mul(&r.scalar(m));
        }
        // LongRoPE multiplies cos AND sin by its attention factor (1.1902 on Phi-3.5-mini), on q and on
        // k — so every q.k is 1.4167x — at every length, whichever table is in force. The host table
        // carries it (`rope_table`, rounded where the authors round it); the device path applies it here.
        if let Some(lr) = &self.longrope {
            if rope_on_device() && lr.attn_factor != 1.0 && std::env::var("FERRIC_LONGROPE_NO_ATTN_FACTOR").is_err() {
                return r.mul(&r.scalar(lr.attn_factor));
            }
        }
        r
    }

    fn rope_inner(&self, x: &Tensor, n_heads: usize, offset: usize, base: f32,
                  mrope: Option<&[u32]>) -> Tensor {
        // The choice lives in `rope_plan`, which is a pure function of the config so it can be tested
        // without a checkpoint. This body only carries it out.
        // **Multimodal RoPE**, first because it supersedes every arm below.
        //
        // For a TEXT token llama.cpp sets the three spatial components to the sequence position and
        // the 4th to 0 (`llm_graph_input_pos::set_input`), which is what makes text-only inference on
        // a vision model exactly correct with no vision tower. ⚠ It does NOT reduce to ordinary RoPE:
        // with `[24,20,20,0]` two sectors match neither arm of the rule, fall to the always-zero 4th
        // component, and stay unrotated. See `Tensor::rope_mrope` for why that differs from HF.
        if let RopePlan::Mrope(sections, interleaved) =
            rope_plan(&self.cfg, self.rope_freqs.is_some(), std::env::var("FERRIC_NEOX").is_ok())
        {
            let t = x.numel() / (n_heads * self.cfg.head_dim);
            // ⛔ MULTIMODAL positions are SUPPLIED, not derived. An image's rows carry grid
            // coordinates, the three components stop agreeing with each other, and the sequence
            // position is not `offset + i` across them — see `qwen3vl_rope::rope_index`. Deriving
            // them here would rotate every image row by a text position: fluent, position-scaled,
            // and invisible to every shape check.
            let pos = match mrope {
                Some(p) => {
                    assert_eq!(p.len(), 4 * t,
                               "mrope positions must be 4 components x {t} tokens, got {}", p.len());
                    p.to_vec()
                }
                None => {
                    let mut pos = Vec::with_capacity(t * 4);
                    for _ in 0..3 { pos.extend((0..t).map(|i| (offset + i) as u32)); }
                    pos.extend(std::iter::repeat_n(0u32, t));
                    pos
                }
            };
            // FERRIC_DEBUG_MROPE prints the positions actually handed to the kernel. Added while
            // chasing a multimodal mismatch whose per-row signature was ambiguous between "positions
            // ignored" and "components in the wrong order" — printing the vector settles it in one run.
            if std::env::var("FERRIC_DEBUG_MROPE").is_ok() {
                let n = t.min(10);
                eprintln!("mrope supplied={} t={t} sections={sections:?} interleaved={interleaved}\n                             c0={:?}\n  c1={:?}\n  c2={:?}\n  c3={:?}",
                          mrope.is_some(), &pos[..n], &pos[t..t + n], &pos[2 * t..2 * t + n],
                          &pos[3 * t..3 * t + n]);
            }
            let mode = if interleaved { ferric_tensor::MropeMode::Interleaved } else { ferric_tensor::MropeMode::Chunked };
            return x.rope_mrope(n_heads, self.cfg.head_dim, base, &pos, sections, mode);
        }
        let t = x.numel() / (n_heads * self.cfg.head_dim);
        let interleaved = self.cfg.rope_interleaved && std::env::var("FERRIC_NEOX").is_err();
        // ⭐ The angles are built on the HOST, the authors' way — see `rope_inv_freq` and
        // `Tensor::rope_with_table` for the measured reason.
        if !rope_on_device() {
            let (c, sn) = self.rope_table(&RopeRows::Run(offset, t), base);
            return x.rope_with_table(&c, &sn, n_heads, self.cfg.head_dim, interleaved);
        }
        // `FERRIC_ROPE_DEVICE=1`: the angles derived on the device, as before — kept as the gate's
        // can-fail demonstration. LongRoPE picks its table from THIS forward's last position.
        let fs = match (&self.longrope, self.longrope_long(offset, t)) {
            (Some(lr), Some(long)) => Some(if long { &lr.long } else { &lr.short }),
            _ => self.rope_freqs.as_ref(),
        };
        match fs {
            // The scaled path must honour the pairing too. It did not: `rope_interleaved` was
            // consulted only in the `None` arm, so any model with rope_freqs (every Llama-3.1+)
            // silently got NEOX regardless — and an A/B on the flag appeared to "rule out" pairing
            // while never actually changing anything.
            Some(fs) if self.cfg.rope_interleaved && std::env::var("FERRIC_NEOX").is_err() =>
                x.rope_scaled_interleaved(fs, n_heads, self.cfg.head_dim, base, offset),
            Some(fs) => x.rope_scaled(fs, n_heads, self.cfg.head_dim, base, offset),
            None if self.cfg.rope_interleaved && std::env::var("FERRIC_NEOX").is_err() => x.rope_interleaved(n_heads, self.cfg.head_dim, base, offset),
            None => x.rope(n_heads, self.cfg.head_dim, base, offset),
        }
    }

    /// LM head → `logit_scale` → `final_softcap`, in that order.
    ///
    /// One helper because three call sites (decode, stepped decode, profiled decode) applied the
    /// softcap independently, and a fourth thing now has to happen between the matmul and the cap.
    /// llama.cpp's order is `ggml_scale(cur, f_logit_scale)` and then the tanh cap, so scaling after
    /// the cap — the easy mistake when bolting it on — would saturate against the wrong bound.
    fn head(&self, x: &Tensor) -> Tensor {
        self.logits_from_normed(&x.rmsnorm(&self.out_norm, self.cfg.eps))
    }

    fn attn(&self, h: &Tensor, l: &Layer, cache: LayerKv<'_>, offset: usize, il: usize,
            mrope: Option<&[u32]>, lr: &Active) -> Tensor {
        let (t, hd, nh, nkv) = (h.shape[0], self.cfg.head_dim, self.cfg.n_head, self.cfg.n_head_kv);
        self.grab(format!("l{il}.qkv"), h); // GPTQ calibration: capture wqkv input
        // One fused matmul emits [q | k | v]; (+ LoRA delta, + bias for Qwen2); split, optional QK-norm, RoPE.
        let qkv = lr.add_to(l.wqkv.matmul(h), h, il, Slot::Qkv);
        let qkv = match &l.qkv_bias { Some(bias) => qkv.add(bias), None => qkv };
        // QK-norm (Qwen3) normalizes each head; without it (Qwen2/Llama) q/k pass through unchanged.
        let qn = |x: Tensor, n: usize, norm: &Option<Tensor>| match norm {
            Some(w) => x.reshape(&[t, n, hd]).rmsnorm(w, self.cfg.eps).reshape(&[t, n * hd]),
            None => x,
        };
        // No `.contiguous()` on these windows either, and it is correct on BOTH branches of `qn`:
        //   - QK-norm present (Qwen3): `reshape` materialises internally, exactly as before.
        //   - QK-norm absent (Qwen2/Llama): the view flows into `rope`, which reads a row-major window in
        //     place — so the packing dispatch disappears rather than moving.
        // During prefill these narrows are genuinely strided, so this removes a real copy there too, not
        // just the decode-time one the size-1 stride rule already handled.
        // No `.contiguous()`: `KvBuf::append` reads a strided view in place, so the window onto the fused
        // QKV output goes straight into the cache. That removes one `gather` dispatch per layer per token
        // whose only job was moving bytes — in decode AND in prefill, where the view is genuinely strided.
        let v = qkv.narrow(1, l.q_out + l.kv_out, l.kv_out);

        // RoPE q and k in ONE dispatch instead of two.
        //
        // The rotation angle is `f32(i + pos) * exp(-2c/dh * ln base)` — a function of the token position
        // and the dimension WITHIN a head. It does not depend on which head. So roping the contiguous
        // `[q|k]` span as a single tensor with `nh + nkv` heads is not an approximation of roping them
        // separately, it is the identical computation: head `h < nh` lands at `(i*(nh+nkv) + h)*dh`, which
        // is exactly where q's head `h` already lives in the fused QKV row. Verified bit-identical
        // (max|Δ| 0.000e0) across t ∈ {1,5,37} × pos ∈ {0,7,129}.
        //
        // Only valid when q and k are still ADJACENT at rope time, which rules out QK-norm (Qwen3),
        // where each is normalised separately and they stop being one span.
        //
        // Rope-scaling USED to be excluded too, on the grounds that it "goes through a different
        // kernel that has not been shown equivalent". That was the right call at the time and is no
        // longer: `rope_scaled` was applying no rotation at all (its per-row positions were read out
        // of bounds), and the fixed kernel is now verified tensor-exact against llama-eval-callback
        // — post-rope Q 369.233694 vs the reference's 369.233734. The scale is per-DIMENSION, not
        // per-head, so it factors out of the head axis exactly as the base rotation does and the
        // fused span is the identical computation. Worth one dispatch per layer on every Llama-3.1+
        // and every YaRN model, which is 16/token on a 1B and scales with depth.
        let fuse_rope = (l.rope || std::env::var("FERRIC_NONOPE").is_ok())
            && l.q_norm.is_none() && l.k_norm.is_none()
            && std::env::var("FERRIC_NO_FUSE_ROPE").is_err();
        let nope = !l.rope && std::env::var("FERRIC_NONOPE").is_err();
        let (q, k) = if nope {
            // NoPE layer (Muse Glimmer's global attention): QK-norm still applies, RoPE does not.
            // Skipping the rotation is the whole difference — position enters this layer only through
            // which keys exist in the cache, which is what "preserve information globally" means here.
            (qn(qkv.narrow(1, 0, l.q_out), nh, &l.q_norm),
             qn(qkv.narrow(1, l.q_out, l.kv_out), nkv, &l.k_norm))
        } else if fuse_rope {
            // Go through `self.rope` so the fused span picks up rope_freqs/YaRN and the NORM/NEOX
            // pairing exactly as the split path does; `head_dim` is shared, only the head count differs.
            let qk = self.rope(&qkv.narrow(1, 0, l.q_out + l.kv_out).contiguous(), nh + nkv, offset, l.rope_base, mrope);
            // q's window has offset 0 (free during decode via the size-1 stride rule); k's carries an
            // offset and flows into `KvBuf::append`, which reads views in place.
            (qk.narrow(1, 0, l.q_out), qk.narrow(1, l.q_out, l.kv_out))
        } else if self.qk_rope_fusable(l) {
            // ⭐ FOUR DISPATCHES INTO ONE. QK-norm is exactly what disables `fuse_rope` above (it
            // normalises q and k with different weights, so they stop being one adjacent span), which
            // left this architecture paying rmsnorm(q), rmsnorm(k), rope(q), rope(k) — plus a `gather`
            // to materialise k's offset view — every layer, every token. Ablation puts the attention
            // SUBLAYER at 50% of a decode step while the attention kernel in it is 5.5%, so this
            // group of small ops is the cost, not the arithmetic.
            //
            // `Tensor::qk_norm_rope` reads q and k IN PLACE out of the QKV buffer and is pinned to the
            // composed path by `qk_norm_rope_eq_composed` at five shapes including GQA, t > 1 and a
            // non-zero position. Guarded to NEOX + full rotation + no rope-scaling + no YaRN, because
            // a model built for one pairing and run with the other emits fluent garbage.
            let (qr, kr) = if rope_on_device() {
                Tensor::qk_norm_rope(
                    &qkv, 0, l.q_out,
                    l.q_norm.as_ref().unwrap(), l.k_norm.as_ref().unwrap(),
                    t, nh, nkv, hd, l.rope_base, offset, self.cfg.eps)
            } else {
                let (c, sn) = self.rope_table(&RopeRows::Run(offset, t), l.rope_base);
                Tensor::qk_norm_rope_table(
                    &qkv, 0, l.q_out,
                    l.q_norm.as_ref().unwrap(), l.k_norm.as_ref().unwrap(),
                    t, nh, nkv, hd, &c, &sn, self.cfg.eps)
            };
            dump("Qcur_rope", il, &qr);
            dump("Kcur_rope", il, &kr);
            (qr, kr)
        } else {
            let q = qn(qkv.narrow(1, 0, l.q_out), nh, &l.q_norm);
            let k = qn(qkv.narrow(1, l.q_out, l.kv_out), nkv, &l.k_norm);
            {
                let (qr, kr) = (self.rope(&q, nh, offset, l.rope_base, mrope),
                            self.rope(&k, nkv, offset, l.rope_base, mrope));
                dump("Qcur_rope", il, &qr);
                dump("Kcur_rope", il, &kr);
                (qr, kr)
            }
        };

        // Append the new K/V rows into the grow-in-place cache and read a view over all rows so far.
        // Byte-identical to the old `pk.cat(&k, 0)`, but without re-copying the history each step —
        // and in ONE dispatch rather than two, since K and V land at the same point in every layer.
        // Verified byte-identical to two separate appends across GQA widths, strided source windows and
        // cache growth in `ferric-tensor/examples/kv_append2.rs`.
        //
        // The quantized arm is the same contract with a different store, and the shape of it is forced
        // by decode: `QKvCache::append` quantizes **exactly the rows handed to it** and writes them at
        // their flat block offset, so a one-token step touches `width/32` blocks and re-reads nothing.
        // A scheme with a per-tensor or per-channel scale could not do that — a new token that moves a
        // max invalidates every code already stored, which is an O(len·width) requantize per token.
        // (`kvquant::append_cost` states that mechanically; §L of docs/sota-feature-matrix.md has the
        // measured error of each granularity on captured K/V.)
        //
        // Then it **materialises the window**: `dequantize()` expands the whole history back to a
        // transient `[len, width]` f32 tensor for attention to read, and that tensor is dropped at the
        // end of the layer. The alternative — dequantizing inside the attention kernel, which the
        // block layout was deliberately chosen to allow — needs new kernels in `ferric-tensor`, which
        // this change does not own. So the persistent cost drops by the format's ratio while the
        // transient cost is ONE layer's K and V rather than all `n_layer` of them, and the extra
        // bandwidth is a dequantize pass over the same bytes attention was about to read anyway.
        let (kc, vc) = match cache {
            LayerKv::F32(e) => ferric_tensor::append2(&self.ctx, &mut e.0, &k, &mut e.1, &v),
            LayerKv::Quant(e) => {
                e.0.append(&self.ctx, &k);
                e.1.append(&self.ctx, &v);
                (e.0.dequantize(&self.ctx), e.1.dequantize(&self.ctx))
            }
        };
        // decode: fused single-query; prefill: flash (O(T) memory, no [nh,T,T] matrix) up to its
        // shared-memory limit, else the composed causal path. All three are the same math.
        let s = kc.shape[0];
        // FERRIC_NOWINDOW disables the sliding window (attends to all keys) — for A/B-ing its effect.
        let win = if std::env::var("FERRIC_NOWINDOW").is_ok() { 0 } else { l.window };
        let sc = self.cfg.attn_softcap; // Gemma-2 attention-score softcap (0 elsewhere)
        let o = if win > 0 {
            // Sliding-window (Gemma local layer): the query attends only to the last `window` keys.
            if t == 1 { nn::decode_attention_win(&q, &kc, &vc, nh, nkv, win, sc) }
            else { nn::causal_attention_win(&q, &kc, &vc, nh, nkv, win, sc) }
        } else if t == 1 {
            nn::decode_attention(&q, &kc, &vc, nh, nkv, sc)
        } else if t <= s && t <= 65535 && hd <= 128 && sc == 0.0 {
            // A block continuing the cache (prefix-cache suffix, prefill chunk) too: its queries start at
            // position s - t.
            q.flash_attention_prefill_at(&kc, &vc, nh, nkv, hd, s - t)
        } else {
            // chunked_attention delegates to causal_attention when q covers the whole history, so
            // this one call serves full prefill, prefix-cached suffixes and chunked prefill alike.
            nn::chunked_attention(&q, &kc, &vc, nh, nkv, sc)
        };
        // Gated GQA: the gate is a projection of the layer's NORMED INPUT `h`, not of the attention
        // output, so it cannot be folded into `wo`. Sigmoid, then elementwise into the attention result
        // before the output projection.
        // FERRIC_NOGATE / FERRIC_NONOPE / FERRIC_NOLOGITSCALE exist so a new architecture's pieces can
        // be ablated one at a time against the same binary and the same weights. A 30B model gives no
        // useful signal from reading the code once it is structurally plausible; it gives a lot from
        // turning one thing off.
        let o = match &l.attn_gate {
            Some(wg) if std::env::var("FERRIC_NOGATE").is_err() => o.mul(&h.matmul_q(wg).sigmoid()),
            _ => o,
        };
        self.grab(format!("l{il}.wo"), &o); // GPTQ calibration: capture wo input
        lr.add_to(o.matmul_q(&l.wo), &o, il, Slot::O)
    }

    fn ffn(&self, h: &Tensor, l: &Layer, il: usize, lr: &Active) -> Tensor {
        self.grab(format!("l{il}.ffn_gu"), h); // GPTQ calibration: capture ffn_gate_up input
        // Gemma uses GEGLU (gelu gate) not SwiGLU (silu), so it can't use the silu-fused fast paths:
        // project gate|up, gelu the gate half, multiply by the up half, then the down projection.
        if self.cfg.is_gemma {
            let gu = lr.add_to(l.ffn_gate_up.matmul(h), h, il, Slot::GateUp);
            let n = l.ffn_gate_out;
            let gate = gu.narrow(1, 0, n).contiguous().gelu_tanh();
            let up = gu.narrow(1, n, n).contiguous();
            let act = gate.mul(&up);
            return lr.add_to(act.matmul_q(&l.ffn_down), &act, il, Slot::Down);
        }
        // ⚠ LoRA on gate|up adds to the PRE-activation, which the fused SwiGLU kernel and the FFN
        // megakernel never materialise — so an adapted layer takes the plain matmul + SwiGLU, and an
        // adapted down projection needs SwiGLU's output as its LoRA input. Taking a fused path here
        // would drop the delta with no error.
        if lr.touches(il, Slot::GateUp) || lr.touches(il, Slot::Down) {
            let sw = if lr.touches(il, Slot::GateUp) {
                lr.add_to(l.ffn_gate_up.matmul(h), h, il, Slot::GateUp).swiglu(l.ffn_gate_out)
            } else {
                l.ffn_gate_up.gate_up_swiglu(h, l.ffn_gate_out)
            };
            self.grab(format!("l{il}.ffn_down"), &sw);
            return lr.add_to(sw.matmul_q(&l.ffn_down), &sw, il, Slot::Down);
        }
        // Whole-FFN megakernel (gate_up Q4_K + SwiGLU + down Q6_K in one dispatch), OPT-IN via
        // FERRIC_MEGA — correct but ~2× slower at decode (occupancy-bound); off by default.
        if let Proj::Fused(gu) = &l.ffn_gate_up {
            if let Some(o) = h.try_ffn_mega(gu, &l.ffn_down, l.ffn_gate_out) { return o; }
        }
        // staged: gate_up + SwiGLU (one fused kernel when gate|up is a k-quant) → down projection.
        let sw = l.ffn_gate_up.gate_up_swiglu(h, l.ffn_gate_out);
        self.grab(format!("l{il}.ffn_down"), &sw); // GPTQ calibration: capture ffn_down input
        sw.matmul_q(&l.ffn_down)
    }

    /// Prefill (stateless): logits [T, n_vocab].
    pub fn forward(&self, tokens: &[u32]) -> Tensor {
        let mut cache = Cache::new(&self.cfg);
        self.forward_cached(tokens, &mut cache)
    }

    /// Run embed + all transformer layers, carrying K/V in `cache`. Returns the last layer's hidden
    /// state `x` (BEFORE the final norm / lm_head) — shared by decode (→ logits) and embedding (→ pooled).
    /// One transformer layer, applied to `x`. Extracted from `run_layers` unchanged.
    ///
    /// Pulling it out is what makes a **stepping** forward possible: a caller that must await something
    /// between layers — a browser fetching the next layer's weights — cannot use a loop that runs to
    /// completion. See [`Qwen3::step_layer`].
    fn apply_layer(&self, x: &Tensor, l: &Layer, lc: LayerKv<'_>, pos: usize, il: usize,
                   mrope: Option<&[u32]>, lr: &Active) -> Tensor {
        use ferric_tensor::{batch, prof};
        dump("inpL", il, x);
        dump_with("attn_norm", il, || x.rmsnorm(&l.attn_norm, self.cfg.eps));
        let profiling = std::env::var("FERRIC_PROFILE").is_ok();
        let mut out;
        let xin = x;
        if profiling {
            // Eager per-category so the sync'd timer attributes attn vs ffn (see qwen35).
            let y = batch(&self.ctx, || self.attn(&xin.rmsnorm(&l.attn_norm, self.cfg.eps), l, lc, pos, il, mrope, lr));
            prof(&self.ctx, "attn");
            out = batch(&self.ctx, || { let (xy, xy_n) = xin.add_rmsnorm(&y, &l.ffn_norm, self.cfg.eps); self.ffn(&xy_n, l, il, lr).add(&xy) });
            prof(&self.ctx, "ffn");
        } else if self.cfg.post_norms {
            // Gemma and Muse Glimmer normalize the attn AND ffn *outputs* (post-norms) before each add:
            //   x = x + post_attn_norm(attn(input_norm(x))); x = x + post_ffn_norm(ffn(pre_ffn_norm(x)))
            let eps = self.cfg.eps;
            // FERRIC_POSTNORM=off|sum ablates this. `off` drops the post-norms entirely (plain
            // pre-norm residual); `sum` normalises the RESIDUAL SUM rather than the branch output,
            // which is the other reading of "post-norm ... then residual added" and produces a
            // different model from the same weights.
            let mode = std::env::var("FERRIC_POSTNORM").unwrap_or_default();
            out = batch(&self.ctx, || {
                let a = self.attn(&xin.rmsnorm(&l.attn_norm, eps), l, lc, pos, il, mrope, lr);
                match mode.as_str() {
                    "off" => {
                        let x1 = xin.add(&a);
                        let f = self.ffn(&x1.rmsnorm(&l.ffn_norm, eps), l, il, lr);
                        x1.add(&f)
                    }
                    "sum" => {
                        let x1 = xin.add(&a).rmsnorm(l.post_attn_norm.as_ref().unwrap(), eps);
                        let f = self.ffn(&x1.rmsnorm(&l.ffn_norm, eps), l, il, lr);
                        x1.add(&f).rmsnorm(l.post_ffn_norm.as_ref().unwrap(), eps)
                    }
                    _ => {
                        // POST norms use their own epsilon (1e-8 on Muse Glimmer); the PRE norms use
                        // the model's rms eps. Same tensor op, different constant.
                        let pe = if std::env::var("FERRIC_POSTEPS").is_ok() { eps } else { self.cfg.post_norm_eps };
                        let x1 = xin.add(&a.rmsnorm(l.post_attn_norm.as_ref().unwrap(), pe));
                        let f = self.ffn(&x1.rmsnorm(&l.ffn_norm, eps), l, il, lr);
                        x1.add(&f.rmsnorm(l.post_ffn_norm.as_ref().unwrap(), pe))
                    }
                }
            });
        } else {
            // ⭐ FERRIC_SKIP=attn|ffn ABLATES A SUBLAYER, for ATTRIBUTION BY SUBTRACTION.
            //
            // Every attribution instrument tried before this one failed the same way: the category
            // profiler syncs at each boundary (which inflated the smaller category enough to produce
            // a retracted "attention is 52%" claim), and kernel microbenchmarks measure shapes and
            // cache states the model does not have. Subtraction has neither problem — both arms run
            // the ordinary batched path at full speed, and the DIFFERENCE in wall time is that
            // sublayer's real end-to-end cost, gaps and all.
            //
            // ⚠ The output is WRONG under ablation, deliberately. This is a stopwatch, not a run.
            let skip = std::env::var("FERRIC_SKIP").unwrap_or_default();
            let (no_attn, no_ffn) = (skip.contains("attn"), skip.contains("ffn"));
            out = batch(&self.ctx, || {
                let y = if no_attn { xin.clone() }
                        else { self.attn(&xin.rmsnorm(&l.attn_norm, self.cfg.eps), l, lc, pos, il, mrope, lr) };
                // fused: xy = xin + y (next residual), xy_n = rmsnorm(xy) — one kernel, not two.
                let (xy, xy_n) = xin.add_rmsnorm(&y, &l.ffn_norm, self.cfg.eps);
                if no_ffn { xy } else { self.ffn(&xy_n, l, il, lr).add(&xy) }
            });
        }

        out
    }

    /// Attention for **N independent sequences**, one token each.
    ///
    /// The whole point is the first line: `wqkv.matmul` runs once over `[N, d]` instead of N times over
    /// `[1, d]`, so the 525 MB of weights are read **once for N tokens** rather than N times. That is the
    /// entire source of the win — decode is a weight-streaming problem, and batching is what amortises it.
    ///
    /// What cannot be batched is attention itself: sequence `i` attends *its own* KV history, at *its own*
    /// position, and those histories have different lengths. So the per-sequence work stays a loop, and
    /// only the projections are shared. (Paged attention is what would collapse that loop too.)
    fn attn_batch(&self, h: &Tensor, l: &Layer, caches: &mut [&mut Cache], il: usize, lr: &Active) -> Tensor {
        let (n, hd, nh, nkv) = (h.shape[0], self.cfg.head_dim, self.cfg.n_head, self.cfg.n_head_kv);
        debug_assert_eq!(n, caches.len(), "one row per sequence");

        let qkv = lr.add_to(l.wqkv.matmul(h), h, il, Slot::Qkv);    // <-- batched: the win
        let qkv = match &l.qkv_bias { Some(bias) => qkv.add(bias), None => qkv };
        let qn = |x: Tensor, hn: usize, norm: &Option<Tensor>| match norm {
            Some(w) => x.reshape(&[n, hn, hd]).rmsnorm(w, self.cfg.eps).reshape(&[n, hn * hd]),
            None => x,
        };

        // Each row sits at a different absolute position, which is exactly what `rope_at` exists for.
        let positions: Vec<u32> = caches.iter().map(|c| c.pos as u32).collect();
        // The batched rope must use the SAME convention as the solo path — pairing and per-dimension
        // scale both — or the two silently disagree. They did: `rope_at` was NEOX-only and unscaled,
        // so Llama-3.2 diverged from `forward_cached` at token 2 with no error.
        let il_pair = self.cfg.rope_interleaved && std::env::var("FERRIC_NEOX").is_err();
        let fs = self.rope_freqs.as_ref();
        // The same host table as the solo path, built for each row's own position — so a batched row
        // and the solo decode of that sequence read identical angles.
        let tab = (!rope_on_device()).then(|| self.rope_table(&RopeRows::At(positions.clone()), l.rope_base));
        let rope_rows = |x: Tensor, heads: usize| match &tab {
            Some((c, sn)) => x.rope_with_table(c, sn, heads, hd, il_pair),
            None => x.rope_at_ex(heads, hd, l.rope_base, &positions, fs, il_pair),
        };
        let fuse = l.q_norm.is_none() && l.k_norm.is_none();
        let (q, k) = if fuse {
            let qk = rope_rows(qkv.narrow(1, 0, l.q_out + l.kv_out).contiguous(), nh + nkv);
            (qk.narrow(1, 0, l.q_out), qk.narrow(1, l.q_out, l.kv_out))
        } else {
            let q = qn(qkv.narrow(1, 0, l.q_out), nh, &l.q_norm);
            let k = qn(qkv.narrow(1, l.q_out, l.kv_out), nkv, &l.k_norm);
            (rope_rows(q, nh), rope_rows(k, nkv))
        };
        let v = qkv.narrow(1, l.q_out + l.kv_out, l.kv_out);

        let sc = self.cfg.attn_softcap;
        let win = if std::env::var("FERRIC_NOWINDOW").is_ok() { 0 } else { l.window };
        let mut outs: Vec<Tensor> = Vec::with_capacity(n);
        for (i, c) in caches.iter_mut().enumerate() {
            let (ki, vi) = (k.narrow(0, i, 1), v.narrow(0, i, 1));
            // Same two arms as the solo path, for the same reason; see `attn`.
            let (kc, vc) = match c.layer_kv(il) {
                LayerKv::F32(e) => ferric_tensor::append2(&self.ctx, &mut e.0, &ki, &mut e.1, &vi),
                LayerKv::Quant(e) => {
                    e.0.append(&self.ctx, &ki);
                    e.1.append(&self.ctx, &vi);
                    (e.0.dequantize(&self.ctx), e.1.dequantize(&self.ctx))
                }
            };
            let qi = q.narrow(0, i, 1).contiguous();
            outs.push(if win > 0 { nn::decode_attention_win(&qi, &kc, &vc, nh, nkv, win, sc) }
                      else { nn::decode_attention(&qi, &kc, &vc, nh, nkv, sc) });
        }
        let o = outs.iter().skip(1).fold(outs[0].clone(), |acc, t| acc.cat(t, 0));
        lr.add_to(o.matmul_q(&l.wo), &o, il, Slot::O)               // <-- batched again
    }

    /// One layer for N sequences. Identical structure to `apply_layer`; only attention differs.
    fn apply_layer_batch(&self, x: &Tensor, l: &Layer, caches: &mut [&mut Cache], il: usize, lr: &Active) -> Tensor {
        use ferric_tensor::batch;
        let xin = x;
        if self.cfg.is_gemma {
            let eps = self.cfg.eps;
            batch(&self.ctx, || {
                let a = self.attn_batch(&xin.rmsnorm(&l.attn_norm, eps), l, caches, il, lr);
                let x1 = xin.add(&a.rmsnorm(l.post_attn_norm.as_ref().unwrap(), eps));
                let f = self.ffn(&x1.rmsnorm(&l.ffn_norm, eps), l, il, lr);
                x1.add(&f.rmsnorm(l.post_ffn_norm.as_ref().unwrap(), eps))
            })
        } else {
            batch(&self.ctx, || {
                let y = self.attn_batch(&xin.rmsnorm(&l.attn_norm, self.cfg.eps), l, caches, il, lr);
                let (xy, xy_n) = xin.add_rmsnorm(&y, &l.ffn_norm, self.cfg.eps);
                self.ffn(&xy_n, l, il, lr).add(&xy)
            })
        }
    }

    /// Whether [`Self::forward_batch`] is solo-equivalent for this model.
    ///
    /// True for every checkpoint this runtime loads. It was **not** always: the batched path used
    /// `rope_at`, which implemented neither scaled (`rope_freqs`/YaRN) nor NORM-interleaved RoPE, so
    /// batching such a model diverged from solo decode with no error and fluent output. It now routes
    /// through `rope_at_ex`, which takes both the frequency table and the pairing convention, so the
    /// batched and solo paths reach the same kernel with the same arguments.
    ///
    /// Kept as an explicit predicate rather than deleted, because this exact question was once
    /// answered "obviously yes" and was wrong — a scheduler should ask rather than assume.
    ///
    /// ⚠ NOT with LongRoPE: the table is a per-sequence choice by position, and a sequence crossing
    /// `original_max_position_embeddings` must recompute its whole cache (`longrope_refill`), which a
    /// one-token batched step cannot do. Such a model decodes serially — correct, and slower.
    pub fn batching_supported(&self) -> bool { self.longrope.is_none() }

    /// **Batched decode**: advance N independent sequences by one token each, in one forward pass.
    ///
    /// `tokens[i]` is the next token for `caches[i]`. Returns `[N, n_vocab]` logits — row `i` belongs to
    /// sequence `i`.
    ///
    /// Every sequence's logits are **identical** to calling `forward_cached` on it alone; batching changes
    /// only how the work is scheduled. That is asserted in `examples/batched_decode.rs`, because a batched
    /// path that crossed sequences would still emit fluent text.
    pub fn forward_batch(&self, tokens: &[u32], caches: &mut [&mut Cache]) -> Tensor {
        // ⚠ REFUSE rather than silently diverge. `attn_batch` ropes via `rope_at`, which applies
        // per-row positions but has NO scaled and NO interleaved variant — so on a model with
        // `rope_freqs` (every Llama-3.1+) or NORM pairing, the batched path drops the frequency
        // scaling and rotates the wrong partners while `forward_cached` does neither.
        //
        // Demonstrated on Llama-3.2-1B: sequence 0 diverged from solo decode at token 2. It went
        // unnoticed because `examples/batched_decode` hardcoded a Qwen path and ignored argv, and
        // Qwen has no rope_freqs — so the equivalence claim never covered this branch.
        //
        // A panic is right here: the alternative is fluent, wrong text with no error. Lifting this
        // needs `rope_at_scaled` / `rope_at_interleaved`, which is the same gap found in
        // `rope_scaled` one layer along. See `Self::batching_supported`.
        assert!(self.batching_supported(),
                "forward_batch is not solo-equivalent on this model: longrope={} (a per-sequence table \
                 that can force a whole-cache refill). Use forward_cached per sequence.",
                self.longrope.is_some());
        assert_eq!(tokens.len(), caches.len(), "one token per sequence");
        assert!(!tokens.is_empty(), "forward_batch needs at least one sequence");
        self.pass(|| self.batch_pass(tokens, caches))
    }
    fn batch_pass(&self, tokens: &[u32], caches: &mut [&mut Cache]) -> Tensor {
        use ferric_tensor::batch;
        let mut x = self.embed(tokens);
        // Each row's adapters come from ITS cache — the per-request selection. Resolved once here,
        // before the layers borrow the caches mutably.
        let lr = {
            let sels: Vec<&[(Arc<DeviceLora>, f32)]> = caches.iter().map(|c| c.lora.as_slice()).collect();
            Active::per_row(&self.ctx, &sels)
        };
        for il in 0..self.cfg.n_layer {
            let l = self.layer_ref(il);
            x = self.apply_layer_batch(&x, &l, caches, il, &lr);
        }
        for (c, &tk) in caches.iter_mut().zip(tokens) { self.advance(c, Some(&[tk]), 1); }
        batch(&self.ctx, || self.head(&x))
    }

    /// The layer at `il`: resident, or materialised from the tier.
    fn layer_ref(&self, il: usize) -> crate::stream::LayerRef<'_> {
        match &self.stream {
            Some(s) => s.layer(il).expect("streamed layer"),
            None => crate::stream::LayerRef::Borrowed(&self.layers[il]),
        }
    }

    /// A forward pass in a few submissions ([`ferric_tensor::pass`]), unless its layers are let go as it proceeds.
    fn pass<R>(&self, f: impl FnOnce() -> R) -> R { if self.stream.is_some() { f() } else { ferric_tensor::pass(&self.ctx, f) } }

    /// Begin a forward pass that can be advanced one layer at a time.
    pub fn step_begin(&self, tokens: &[u32], cache: &Cache) -> Step {
        self.longrope_guard(cache, tokens.len());
        Step {
            x: self.embed(tokens),
            pos: cache.pos,
            il: 0,
            n_layer: self.cfg.n_layer,
            n_tokens: tokens.len(),
            ids: tokens.to_vec(),
        }
    }

    /// Apply the next layer. Returns `true` when all layers are done.
    ///
    /// The caller owns what happens between calls, which is the entire point: stage the weights for
    /// `step.next_layer()`, call this, release the layer before it.
    pub fn step_layer(&self, step: &mut Step, cache: &mut Cache) -> bool {
        let Some(il) = step.next_layer() else { return true };
        let l = self.layer_ref(il);
        let lr = Active::uniform(&cache.lora);
        step.x = self.apply_layer(&step.x, &l, cache.layer_kv(il), step.pos, il, None, &lr);
        step.il += 1;
        step.il >= step.n_layer
    }

    /// Final norm + LM head, and advance the cache. Consumes the step.
    pub fn step_finish(&self, step: Step, cache: &mut Cache) -> Tensor {
        use ferric_tensor::batch;
        debug_assert!(step.next_layer().is_none(), "step_finish called before every layer ran");
        self.advance(cache, Some(&step.ids), step.n_tokens);
        batch(&self.ctx, || self.head(&step.x))
    }

    fn run_layers(&self, tokens: &[u32], cache: &mut Cache) -> Tensor {
        use ferric_tensor::prof;
        let mut x = self.embed(tokens);
        prof(&self.ctx, "embed");
        let pos = cache.pos;
        let lr = Active::uniform(&cache.lora);
        for il in 0..self.cfg.n_layer {
            // A streamed layer is dropped at the end of the iteration — that drop IS the eviction.
            let l = self.layer_ref(il);
            x = self.apply_layer(&x, &l, cache.layer_kv(il), pos, il, None, &lr);
        }
        self.advance(cache, Some(tokens), tokens.len());
        x
    }

    /// Feed **precomputed embeddings** instead of token ids — the multimodal entry point.
    ///
    /// A vision tower produces embedding rows, not tokens, so the image cannot go in through
    /// `forward_cached`. `x` is `[T, n_embd]` and takes the place of the embedding gather; everything
    /// downstream (position, cache, layers, head) is identical, which is the point — an image is a run
    /// of rows in the same sequence, not a separate code path.
    pub fn forward_embeds(&self, x: &Tensor, cache: &mut Cache) -> Tensor {
        use ferric_tensor::batch;
        assert_eq!(x.shape[1], self.cfg.n_embd, "embeddings must be [T, n_embd]");
        let t = x.shape[0];
        self.longrope_guard(cache, t);
        let pos = cache.pos;
        // The weightless embedding RMS norm applies to the WHOLE input row block, image rows
        // included: llama.cpp normalises the OUTPUT of build_inp_embd, and build_inp_embd is exactly
        // where multimodal embeddings are substituted for token ids. Skipping it here mixes unit-RMS
        // text rows with a vision adapter's raw output (measured -44..86 on this model) and yields
        // fluent text about the wrong subject — which is why `embed_tokens` returns RAW rows and the
        // normalisation happens once, here, after the splice.
        let mut h = if self.cfg.embd_rmsnorm { x.rmsnorm_weightless(self.cfg.eps) } else { x.clone() };
        let lr = Active::uniform(&cache.lora);
        for il in 0..self.cfg.n_layer {
            let l = self.layer_ref(il);
            h = self.apply_layer(&h, &l, cache.layer_kv(il), pos, il, None, &lr);
        }
        self.advance(cache, None, t);
        batch(&self.ctx, || self.head(&h))
    }

    /// [`Self::forward_embeds`], returning the logits of the LAST row only: `[1, n_vocab]`.
    ///
    /// A prompt only ever needs its last row's logits to start decoding, and the head is the widest
    /// matmul in the model (151,680 outputs on a Qwen vocabulary) — applying it to every prompt row
    /// multiplies the single largest weight read by the prompt length for rows nobody reads.
    pub fn forward_embeds_last(&self, x: &Tensor, cache: &mut Cache) -> Tensor {
        use ferric_tensor::batch;
        assert_eq!(x.shape[1], self.cfg.n_embd, "embeddings must be [T, n_embd]");
        let t = x.shape[0];
        self.longrope_guard(cache, t);
        let pos = cache.pos;
        let mut h = if self.cfg.embd_rmsnorm { x.rmsnorm_weightless(self.cfg.eps) } else { x.clone() };
        let lr = Active::uniform(&cache.lora);
        for il in 0..self.cfg.n_layer {
            let l = self.layer_ref(il);
            h = self.apply_layer(&h, &l, cache.layer_kv(il), pos, il, None, &lr);
        }
        self.advance(cache, None, t);
        let last = h.narrow(0, t - 1, 1).contiguous();
        batch(&self.ctx, || self.head(&last))
    }

    /// Replace or add a CONTIGUOUS block of rows at `start`, without a scatter kernel.
    ///
    /// Qwen3-VL's image tokens are one unbroken run per image (the placeholder is repeated), so
    /// narrow+cat expresses both the embedding splice and the deepstack add natively. A general
    /// scatter would be needed only for interleaved positions, which this model does not produce.
    fn splice_rows(h: &Tensor, start: usize, rows: &Tensor, add: bool) -> Tensor {
        let (t, n) = (h.shape[0], rows.shape[0]);
        assert!(start + n <= t, "rows [{start}, {}) do not fit in {t}", start + n);
        let mid = if add { h.narrow(0, start, n).add(rows) } else { rows.clone() };
        let head = if start > 0 { Some(h.narrow(0, 0, start).contiguous()) } else { None };
        let tail = if start + n < t { Some(h.narrow(0, start + n, t - start - n).contiguous()) } else { None };
        match (head, tail) {
            (None, None) => mid,
            (Some(a), None) => a.cat(&mid, 0),
            (None, Some(b)) => mid.cat(&b, 0),
            (Some(a), Some(b)) => a.cat(&mid, 0).cat(&b, 0),
        }
    }

    /// Put a vision tower's projected rows in place of the image placeholder tokens' embeddings.
    ///
    /// `embeds` must be RAW rows from [`Self::embed_tokens`] — the weightless embedding norm runs
    /// once, after this splice, on text and image rows together, because that is where the reference
    /// applies it.
    pub fn splice_image_embeds(&self, embeds: &Tensor, start: usize, rows: &Tensor) -> Tensor {
        assert_eq!(rows.shape[1], self.cfg.n_embd,
                   "image rows are {} wide, the text model is {}", rows.shape[1], self.cfg.n_embd);
        Self::splice_rows(embeds, start, rows, false)
    }

    /// **The multimodal forward.** Precomputed embeddings, explicit per-token mRoPE positions, and
    /// deepstack features folded in as the first layers run. Returns the post-norm hidden state,
    /// which is what the reference calls `last_hidden_state`.
    ///
    /// ⛔ `deepstack[k]` is added after LM LAYER `k` — layers 0, 1, 2 — even though the features were
    /// produced by VISION blocks `[5, 11, 17]`. The two index spaces are different and pairing them
    /// by value injects at layers 5/11/17, which still produces fluent output about the right image.
    /// The addition lands on the IMAGE ROWS ONLY; text rows are untouched.
    ///
    /// ⚠ The order is: run the layer, THEN add. The reference applies `_deepstack_process` to the
    /// value the layer returned, so adding before the layer is one step early and looks plausible.
    ///
    /// `taps` receives the state after each injection, so a caller can localise a mismatch to a
    /// layer instead of only seeing the final tensor.
    pub fn forward_embeds_mm(&self, x: &Tensor, cache: &mut Cache, mrope: &[u32],
                             deepstack: &[Tensor], img_start: usize,
                             taps: &mut Vec<Tensor>) -> Tensor {
        use ferric_tensor::batch;
        assert_eq!(x.shape[1], self.cfg.n_embd, "embeddings must be [T, n_embd]");
        let t = x.shape[0];
        assert_eq!(mrope.len(), 4 * t,
                   "mrope needs 4 components x {t} tokens, got {}", mrope.len());
        assert!(deepstack.len() <= self.cfg.n_layer,
                "{} deepstack features for {} layers", deepstack.len(), self.cfg.n_layer);
        self.longrope_guard(cache, t);
        let pos = cache.pos;
        let mut h = if self.cfg.embd_rmsnorm { x.rmsnorm_weightless(self.cfg.eps) } else { x.clone() };
        let lr = Active::uniform(&cache.lora);
        for il in 0..self.cfg.n_layer {
            let l = self.layer_ref(il);
            h = self.apply_layer(&h, &l, cache.layer_kv(il), pos, il, Some(mrope), &lr);
            if let Some(d) = deepstack.get(il) {
                h = Self::splice_rows(&h, img_start, d, true);
                taps.push(h.clone());
            }
        }
        self.advance(cache, None, t);
        batch(&self.ctx, || h.rmsnorm(&self.out_norm, self.cfg.eps))
    }

    /// Logits from the POST-norm hidden state [`Self::forward_embeds_mm`] returns — the LM head and
    /// whatever this architecture applies after it (logit scale, final softcap), without the final
    /// norm, which that hidden state already carries.
    pub fn logits_from_normed(&self, normed: &Tensor) -> Tensor {
        let lg = normed.matmul_q(&self.lm_head);
        let lg = if self.cfg.logit_scale != 1.0 && std::env::var("FERRIC_NOLOGITSCALE").is_err() {
            lg.mul(&lg.scalar(self.cfg.logit_scale))
        } else { lg };
        if self.cfg.final_softcap > 0.0 { lg.softcap(self.cfg.final_softcap) } else { lg }
    }

    /// **Raw** embedding rows for `tokens` — deliberately WITHOUT the weightless embedding norm.
    ///
    /// The norm belongs after the splice, applied once to text and image rows together, because that
    /// is where the reference applies it. Normalising here would normalise the text twice and the
    /// image never.
    pub fn embed_tokens(&self, tokens: &[u32]) -> Tensor { self.embed_raw(tokens) }

    /// Feed `tokens`, carrying K/V in `cache`. Prompt once, then one token per step. Returns logits.
    pub fn forward_cached(&self, tokens: &[u32], cache: &mut Cache) -> Tensor {
        use ferric_tensor::{batch, prof};
        // NVIDIA tier 2 (opt-in, FERRIC_CUDA): one resident decode step per token after a WGSL prefill.
        #[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
        {
            let native = if tokens.len() == 1 { self.native_step(tokens[0], cache) } else { self.native_prefill(tokens, cache, true) };
            if let Some(lg) = native { return Tensor::from_vec(&self.ctx, &lg, &[tokens.len(), self.cfg.n_vocab]); }
        }
        if let Some(all) = self.longrope_refill(tokens, cache) {
            let x = self.run_layers(&all, cache);
            let rows = x.narrow(0, all.len() - tokens.len(), tokens.len()).contiguous();
            return batch(&self.ctx, || self.head(&rows));
        }
        self.pass(|| {
            let x = self.run_layers(tokens, cache);
            let out = batch(&self.ctx, || self.head(&x));
            prof(&self.ctx, "lm_head");
            out
        })
    }

    /// [`Qwen3::forward_cached`] with the LM head applied to the LAST row only — what generation needs.
    ///
    /// A prefill of N tokens used to project all N rows through the vocabulary head and read the whole
    /// [N, vocab] matrix back to keep one row: on Qwen2.5-0.5B at N=1780 that is 242 GFLOP and a 1.08 GB
    /// readback, 16% of the prefill's GPU time on its own. Returns `[1, vocab]`.
    pub fn forward_cached_last(&self, tokens: &[u32], cache: &mut Cache) -> Tensor {
        use ferric_tensor::{batch, prof};
        if tokens.len() == 1 { return self.forward_cached(tokens, cache); }
        let refill;
        let tokens = match self.longrope_refill(tokens, cache) { Some(all) => { refill = all; &refill[..] } None => tokens };
        #[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
        if let Some(lg) = self.native_prefill(tokens, cache, false) { return Tensor::from_vec(&self.ctx, &lg, &[1, self.cfg.n_vocab]); }
        self.pass(|| {
            let x = self.run_layers(tokens, cache);
            let last = x.narrow(0, tokens.len() - 1, 1).contiguous();
            let out = batch(&self.ctx, || self.head(&last));
            prof(&self.ctx, "lm_head");
            out
        })
    }

    /// **[`Qwen3::forward_cached`] with the logits delivered to the HOST** — `[tokens.len(), n_vocab]`,
    /// what a sampler reads. On the NVIDIA tier the device's logits land in host memory directly; on
    /// the portable path this is `forward_cached(..).to_vec()`.
    ///
    /// ⛔ Every generate loop used to call `forward_cached(..).to_vec()`, and on the native tier that
    /// meant: logits copied device → host, uploaded into a FRESH wgpu buffer (`Tensor::from_vec`), then
    /// read straight back through a wgpu staging buffer and a map — two extra 0.5-0.6 MB transfers and a
    /// queue round trip per token, for a row that was already on the host. Measured on the RTX 4050 in
    /// the commit that added this.
    pub fn forward_cached_host(&self, tokens: &[u32], cache: &mut Cache) -> Vec<f32> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
        {
            let native = if tokens.len() == 1 { self.native_step(tokens[0], cache) } else { self.native_prefill(tokens, cache, true) };
            if let Some(lg) = native { return lg; }
        }
        pollster::block_on(self.forward_cached(tokens, cache).to_vec())
    }

    /// [`Qwen3::forward_cached_last`] with the logits on the HOST (`[n_vocab]`) — see
    /// [`Qwen3::forward_cached_host`].
    pub fn forward_cached_last_host(&self, tokens: &[u32], cache: &mut Cache) -> Vec<f32> {
        if tokens.len() == 1 { return self.forward_cached_host(tokens, cache); }
        // (A LongRoPE model is refused by `native_run`; `forward_cached_last` does its refill first.)
        #[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
        if let Some(lg) = self.native_prefill(tokens, cache, false) { return lg; }
        let v = pollster::block_on(self.forward_cached_last(tokens, cache).to_vec());
        v[v.len() - self.cfg.n_vocab..].to_vec()
    }

    /// **Tier 2 decode step on the NVIDIA native path.** Builds the resident graph on first use from
    /// the WGSL-side weights (their CUDA mirrors were uploaded at load), brings this sequence's device
    /// K/V up to `cache.pos` (pushing only the rows the WGSL path wrote since), then runs the whole step
    /// on the device: one step block in, one `[n_vocab]` row out — returned as it landed, on the host.
    ///
    /// `None` = not eligible or not available; the caller falls back to WGSL, which is always correct —
    /// and is now always SAFE: a failed step leaves the device K/V untouched, and the WGSL path pulls
    /// any device-only rows before it reads the cache (`Cache::sync_native`). This used to panic
    /// ("the WGSL cache is stale") once a native step had run.
    ///
    /// Eligibility is exactly what the kernels implement, and each refusal names what it lacks:
    /// dense layers, full RoPE in NEOX or NORM pairing, optionally scaled per frequency (Llama-3
    /// `rope_freqs`, linear), optional q/k/v bias (Qwen2) and QK-norm (Qwen3), f32 KV, resident
    /// single-shard Q4_K / Q5_K / Q6_K / Q8_0 / Q5_0 weights, head_dim a multiple of 32 up to 128.
    /// Everything else (YaRN's attention factor, softcaps, windows, logit scale, Gemma's norms,
    /// multimodal rope) stays on the portable path rather than being approximated.
    ///
    /// ⭐ The rope angles are the WGSL path's own: this step's cos|sin row is built on the host by
    /// [`rope_cos_sin`] from [`rope_inv_freq`] — the device formula the tier used before sat, on the
    /// WGSL path that had the same one, 18-109x the authors' float32 floor at position 30,000.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
    fn native_step(&self, token: u32, cache: &mut Cache) -> Option<Vec<f32>> {
        ferric_tensor::cuda::driver()?;
        let row = self.embed_rows(&[token], true);
        let logits = self.native_run(cache, |g, kv, inv| {
            let rope = inv.map(|inv| native_rope_rows(inv, kv.base + kv.len, 1));
            g.step(kv, &row, rope.as_deref())
        })?;
        cache.pos += 1;
        Some(logits)
    }

    /// **A multi-token forward on the NVIDIA tier** — the prompt's matmuls on the tensor cores
    /// (`DecodeGraph::prefill`). `all` = logits for every row (`[T, n_vocab]`), else the last row only.
    /// `FERRIC_CUDA_NO_PREFILL` keeps prefill on WGSL (native decode only) — the A/B switch.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
    fn native_prefill(&self, tokens: &[u32], cache: &mut Cache, all: bool) -> Option<Vec<f32>> {
        ferric_tensor::cuda::driver()?;
        if std::env::var("FERRIC_CUDA_NO_PREFILL").is_ok() { return None; }
        let rows = self.embed_rows(tokens, true);
        let logits = self.native_run(cache, |g, kv, inv| {
            let rope = inv.map(|inv| native_rope_rows(inv, kv.base + kv.len, tokens.len()));
            g.prefill(kv, &rows, rope.as_deref(), all)
        })?;
        cache.pos += tokens.len();
        Some(logits)
    }

    /// Build (or refuse, once) the graph, attach this cache's device K/V, bring it up to `cache.pos`,
    /// then run `f` with the graph, the K/V and the host inverse frequencies (`None` = device angles).
    /// The caller advances `cache.pos` on `Some`.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
    fn native_run<R>(&self, cache: &mut Cache,
                     f: impl FnOnce(&mut ferric_tensor::cuda::DecodeGraph, &mut ferric_tensor::cuda::DevKv, Option<&[f32]>) -> Option<R>) -> Option<R> {
        use ferric_tensor::cuda::DecodeGraph;
        // The resident graph has no LoRA: an adapted sequence stays on the portable path (decode AND prefill).
        // Nor LongRoPE: its table switch at original_max_position_embeddings recomputes the cache on the
        // portable path (`longrope_refill`), and the native rope rows are the base table's.
        if cache.fmt.is_some() || !cache.lora.is_empty() || self.longrope.is_some() { return None; }
        let mut slot = self.native.borrow_mut();
        if let NativeSlot::Untried = *slot {
            *slot = match self.native_graph_spec() {
                Err(why) => { eprintln!("cuda: native decode NOT used for this model — {why}"); NativeSlot::Refused }
                Ok(spec) => match DecodeGraph::build(&spec) {
                    None => { eprintln!("cuda: native decode graph could not be built (a shape the kernels do not cover, \
                                         or no PTX/memory) — WGSL runs"); NativeSlot::Refused }
                    Some(g) => {
                        eprintln!("cuda: tier-2 resident decode graph built on {} ({} layers, KV grows on demand, rope angles {})",
                                  ferric_tensor::cuda::device_name().unwrap_or_default(), self.layers.len(),
                                  if g.rope_host() { "from the host table" } else { "derived on the device (FERRIC_ROPE_DEVICE / FERRIC_CUDA_ROPE_DEVICE)" });
                        // The same inverse frequencies `rope_table` uses; LongRoPE was refused above.
                        let inv = g.rope_host().then(|| rope_inv_freq(self.cfg.rope_base, self.cfg.head_dim, &self.rope_scale));
                        NativeSlot::Ready(g, inv)
                    }
                },
            };
        }
        let NativeSlot::Ready(g, inv) = &mut *slot else { return None };
        if cache.native.is_none() {
            cache.native = Some(NativeKv { kv: g.new_kv()?, ctx: self.ctx.clone() });
        }
        let n = cache.native.as_mut().unwrap();
        let pos = cache.pos;
        // Rows the WGSL store holds. With no rows on the device, re-derive where row 0 sits: a cache that
        // starts at position P with no history (`lm_logits`' position offset — the floor fixtures) has
        // pos − have = P; every conversation has 0.
        let have = cache.kv.first().map_or(0, |p| p.0.len());
        if n.kv.len == 0 {
            if have > pos { return None; }
            n.kv.base = pos - have;
        }
        if pos < n.kv.base { return None; }            // rewound past the device cache's first row
        let rows = pos - n.kv.base;
        if n.kv.len > rows { n.kv.len = rows; }        // the caller rewound `pos`: rows past it are dead
        if n.kv.len < rows {
            // Rows the WGSL path wrote since the device last saw this sequence (a WGSL prefill, a
            // prefix-cache seed, a batched step). They must ALL be there, or the push has nothing to copy.
            if have < rows || !n.kv.reserve(rows + 1) { return None; }
            let (from, cnt) = (n.kv.len, rows - n.kv.len);
            for il in 0..self.cfg.n_layer {
                let (kb, vb) = &cache.kv[il];
                let rows = |b: &KvBuf| pollster::block_on(b.view(&self.ctx).narrow(0, from, cnt).contiguous().to_vec());
                if !n.kv.write_rows(il, from, &rows(kb), &rows(vb)) { return None; }
            }
            n.kv.len = rows;
        }
        f(g, &mut n.kv, inv.as_deref())
    }

    /// The host-side description of this model for [`ferric_tensor::cuda::DecodeGraph::build`], or the
    /// reason it cannot have one. The rotation is taken from the SAME `rope_plan` the WGSL path uses,
    /// with the same `FERRIC_NEOX` override, so a negative control that flips the pairing flips it on
    /// both paths and a conformance gate can see the native one move.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), not(target_arch = "wasm32")))]
    fn native_graph_spec(&self) -> Result<ferric_tensor::cuda::GraphSpec<'_>, String> {
        use ferric_tensor::cuda::{GraphSpec, LayerSpec};
        let c = &self.cfg;
        if self.stream.is_some() { return Err("layers are streamed".into()); }
        let norm_pairs = match rope_plan(c, self.rope_freqs.is_some(), std::env::var("FERRIC_NEOX").is_ok()) {
            RopePlan::Neox | RopePlan::ScaledNeox => false,
            RopePlan::Norm | RopePlan::ScaledNorm => true,
            RopePlan::Mrope(..) => return Err("multimodal rope".into()),
        };
        for (bad, why) in [(c.is_gemma, "Gemma norms/scaling"), (c.yarn_factor > 1.0, "YaRN attention factor"),
                           (c.logit_scale != 1.0, "logit scale"), (c.final_softcap > 0.0, "final softcap"),
                           (c.attn_softcap > 0.0, "attention softcap"), (c.sliding_window > 0, "sliding window")] {
            if bad { return Err(why.into()); }
        }
        let tv = |t: &Tensor| pollster::block_on(t.to_vec());
        fn nw<'a>(w: &'a QMatrix, what: &str) -> Result<ferric_tensor::cuda::NativeWeight<'a>, String> {
            w.native_weight().ok_or_else(|| format!("{what} is not a single-shard Q4_K/Q5_K/Q6_K/Q8_0/Q5_0 weight"))
        }
        let qk_norm = self.layers[0].q_norm.is_some();
        let mut layers = Vec::with_capacity(self.layers.len());
        for (il, l) in self.layers.iter().enumerate() {
            if l.attn_gate.is_some() || l.post_attn_norm.is_some() || l.post_ffn_norm.is_some() { return Err(format!("layer {il}: gated attention / post-norms")); }
            if l.window != 0 || !l.rope || l.rope_base != c.rope_base { return Err(format!("layer {il}: window / NoPE / its own rope base")); }
            if l.q_norm.is_some() != qk_norm || l.k_norm.is_some() != qk_norm { return Err(format!("layer {il}: QK-norm differs from layer 0")); }
            let parts: Vec<&QMatrix> = match &l.wqkv { Proj::Fused(w) => vec![w], Proj::Split(ws) => ws.iter().collect() };
            let qkv_parts = parts.iter().map(|w| nw(w, "qkv")).collect::<Result<Vec<_>, _>>()?;
            let gate_up = match &l.ffn_gate_up { Proj::Fused(w) => nw(w, "gate|up")?, Proj::Split(_) => return Err(format!("layer {il}: gate and up differ in format")) };
            layers.push(LayerSpec {
                attn_norm: tv(&l.attn_norm), ffn_norm: tv(&l.ffn_norm),
                q_norm: l.q_norm.as_ref().map(tv), k_norm: l.k_norm.as_ref().map(tv),
                qkv_bias: l.qkv_bias.as_ref().map(tv),
                qkv_parts, wo: nw(&l.wo, "attn_output")?, gate_up, down: nw(&l.ffn_down, "ffn_down")?,
            });
        }
        Ok(GraphSpec {
            d: c.n_embd, nh: c.n_head, nkv: c.n_head_kv, dh: c.head_dim, n_ff: c.n_ff, n_vocab: c.n_vocab,
            eps: c.eps, rope_base: c.rope_base, has_qk_norm: qk_norm,
            rope_ff: self.rope_freqs.as_ref().map(tv), norm_pairs, rope_host: !native_rope_on_device(),
            layers, out_norm: tv(&self.out_norm), lm_head: nw(&self.lm_head, "the LM head")?,
        })
    }
    /// Fetch embedding rows on demand instead of holding the whole table.
    ///
    /// `base` is the table's absolute byte offset. Frees the resident copy, so peak drops by the table's
    /// full size — 144.6 MB on Qwen2.5-0.5B, where it is 21% of the checkpoint and is touched a few
    /// kilobytes at a time.
    ///
    /// The caller owns availability: with a `StagedBacking` the rows for the current tokens must be
    /// staged first, and a miss is `NotStaged` naming the range rather than a wrong embedding.
    pub fn stream_embeddings(&mut self, backing: Arc<dyn ferric_tier::Backing + Send + Sync>, base: u64) {
        self.tok_embd = EmbdTable::Streamed { backing, base };
    }

    /// Byte range of one embedding row, for a caller that must stage it.
    pub fn embd_row_extent(&self, token: u32, base: u64) -> (u64, usize) {
        let rb = ferric_gguf::type_size(self.embd_type, self.cfg.n_embd).expect("embd type");
        (base + token as u64 * rb as u64, rb)
    }

    /// The frozen quantized LM head [n_vocab, n_embd] — for `Var::matmul_qf` (LoRA around it without
    /// dequantizing to fp).
    pub fn lm_head(&self) -> &ferric_tensor::QMatrix { &self.lm_head }

    /// The hidden state ENTERING block `first` (output of block `first−1`, before its attn_norm) — the
    /// frozen input a multi-block fine-tuner reconstructs the last `n_layer−first` blocks on top of.
    pub fn hidden_before_block(&self, tokens: &[u32], first: usize) -> Tensor {
        use ferric_tensor::batch;
        let mut cache = Cache::new(&self.cfg);
        let mut x = self.embed(tokens);
        let pos = cache.pos;
        for (il, l) in self.layers.iter().enumerate().take(first) {
            let lc = cache.layer_kv(il);
            let xin = &x;
            x = batch(&self.ctx, || {
                let y = self.attn(&xin.rmsnorm(&l.attn_norm, self.cfg.eps), l, lc, pos, il, None, &Active::none());
                let (xy, xy_n) = xin.add_rmsnorm(&y, &l.ffn_norm, self.cfg.eps);
                self.ffn(&xy_n, l, il, &Active::none()).add(&xy)
            });
        }
        x
    }

    /// The hidden state ENTERING the last transformer block — `hidden_before_block(tokens, n_layer−1)`.
    pub fn block_input_last(&self, tokens: &[u32]) -> Tensor {
        self.hidden_before_block(tokens, self.layers.len() - 1)
    }

    /// The post-attention residual entering the LAST block's FFN (`x + attn(rmsnorm(x))` of the final
    /// layer) — the frozen intermediate a fine-tuner reconstructs the last FFN on top of. Every earlier
    /// block runs normally; the last block computes only attention + residual and stops before its FFN.
    /// (Non-Gemma path; Qwen3 is non-Gemma.)
    pub fn ffn_input_last(&self, tokens: &[u32]) -> Tensor {
        use ferric_tensor::batch;
        let mut cache = Cache::new(&self.cfg);
        let mut x = self.embed(tokens);
        let pos = cache.pos;
        let last = self.layers.len() - 1;
        for (il, l) in self.layers.iter().enumerate() {
            let lc = cache.layer_kv(il);
            let xin = &x;
            if il == last {
                return batch(&self.ctx, || {
                    let y = self.attn(&xin.rmsnorm(&l.attn_norm, self.cfg.eps), l, lc, pos, il, None, &Active::none());
                    xin.add(&y) // post-attention residual, BEFORE the FFN
                });
            }
            x = batch(&self.ctx, || {
                let y = self.attn(&xin.rmsnorm(&l.attn_norm, self.cfg.eps), l, lc, pos, il, None, &Active::none());
                let (xy, xy_n) = xin.add_rmsnorm(&y, &l.ffn_norm, self.cfg.eps);
                self.ffn(&xy_n, l, il, &Active::none()).add(&xy)
            });
        }
        unreachable!()
    }

    /// The final hidden state `out_norm(x)` — shape [T, n_embd] — for embedding models. No lm_head; the
    /// caller pools (last-token / mean) and L2-normalizes. A full stateless forward over `tokens`.
    pub fn forward_hidden(&self, tokens: &[u32]) -> Tensor {
        use ferric_tensor::batch;
        let mut cache = Cache::new(&self.cfg);
        let x = self.run_layers(tokens, &mut cache);
        batch(&self.ctx, || x.rmsnorm(&self.out_norm, self.cfg.eps))
    }
}

#[cfg(test)]
mod rope_type_tests {
    use super::{mrope_is_interleaved_arch, qk_fusable, rope_is_interleaved, rope_plan, RopePlan};

    /// Architectures served by this loader, with the rope type llama.cpp resolves for each.
    /// Audited against its `llama_model_rope_type` switch on 2026-08-15.
    const NORM_ARCHES: &[&str] = &["llama", "muse-glimmer"];
    // ⚠ `qwen3vl`/`qwen3vlmoe` are NEOX *pairing* — llama.cpp applies MROPE and IMROPE through the
    // same `rotate_pairs<T>(n_dims, n_dims/2, …)` split-half path as NEOX (`ops.cpp`: the NEOX, MROPE
    // and IMROPE cases share one arm). What differs is which POSITION each sector rotates by, not
    // which partner it pairs with — so they belong here, and the multimodal rule is carried by
    // `Cfg::mrope_sections` instead.
    const NEOX_ARCHES: &[&str] = &["qwen2", "qwen3", "phi3", "gemma", "gemma2", "gemma3", "gemma4",
                                   "lfm2", "qwen3vl", "qwen3vlmoe", "qwen2vl"];

    #[test]
    fn every_norm_arch_is_interleaved_and_every_neox_arch_is_not() {
        // Calls the SHIPPED predicate, not a copy of it. An earlier version of this test kept its own
        // copy and passed happily when the real one was mutated — a check that cannot fail is worse
        // than no check, because it also stops anyone else from writing a real one.
        for a in NORM_ARCHES {
            assert!(rope_is_interleaved(a), "{a} is NORM in llama.cpp; this loader would rotate NEOX pairs");
        }
        for a in NEOX_ARCHES {
            assert!(!rope_is_interleaved(a), "{a} is NEOX in llama.cpp; this loader would rotate NORM pairs");
        }
    }

    /// ⛔ A vision arch added to NEOX_ARCHES is still WRONG without `mrope_sections`: pairing and
    /// position rule are independent, and the registry's note is the only place that says so. This
    /// asserts the two stay in step — that every arch whose note claims multimodal rope is one the
    /// loader would actually give multimodal rope to, by NAME, using the shipped predicate.
    ///
    /// ⚠ There are TWO multimodal rules, so a note must say which: "interleaved" (qwen3vl) or "CHUNKED"
    /// (qwen2vl). The first version of this test read any claim as interleaved, and would have failed
    /// the moment a chunked arch was registered — or, worse, been "fixed" by making qwen2vl interleaved.
    #[test]
    fn every_arch_claiming_multimodal_rope_is_one_the_loader_treats_that_way() {
        let claims: Vec<(&str, &str)> = crate::arch::REGISTRY.iter()
            .filter(|e| e.note.contains("multimodal rope")).map(|e| (e.name, e.note)).collect();
        assert!(claims.iter().any(|(_, n)| n.contains("interleaved multimodal rope")),
                "no arch claims the interleaved rule — half of this test would check nothing");
        assert!(claims.iter().any(|(_, n)| n.contains("CHUNKED multimodal rope")),
                "no arch claims the chunked rule — half of this test would check nothing");
        for (name, note) in claims {
            let interleaved = note.contains("interleaved multimodal rope");
            let chunked = note.contains("CHUNKED multimodal rope");
            assert!(interleaved != chunked, "{name}'s note must name exactly one multimodal rule");
            assert_eq!(mrope_is_interleaved_arch(name), interleaved,
                       "{name}'s note claims the {} rule but the loader applies the other",
                       if interleaved { "interleaved" } else { "chunked" });
        }
        // The control: an ordinary arch must NOT be treated as multimodal.
        assert!(!mrope_is_interleaved_arch("qwen3"), "plain qwen3 must not take the multimodal path");
    }

    /// ⛔⛔ **THESE TWO TESTS EXIST BECAUSE MUTATIONS SURVIVED.** With the kernel fully unit-tested,
    /// a full `cargo test` still passed when (a) the fused QK kernel was re-enabled under multimodal
    /// rope and (b) `rope_inner` ignored `mrope_sections` outright. Both ship a model that loads,
    /// produces finite logits and writes fluent, wrong text. Neither was reachable from a test,
    /// because the decisions lived inside methods needing loaded weights — so they are now pure
    /// functions of the config and these tests call them.
    #[test]
    fn a_multimodal_config_plans_multimodal_rope_and_never_the_fused_kernel() {
        let mut c = super::qwen3_test_cfg();
        // plain text config: ordinary NEOX, and the fusion is allowed
        assert_eq!(rope_plan(&c, false, false), RopePlan::Neox);
        assert!(qk_fusable(&c, true, true, false, false, false), "plain qwen3 should fuse");

        // the same config with Qwen3-VL's sections
        c.mrope_sections = Some([24, 20, 20, 0]);
        c.mrope_interleaved = true;
        assert_eq!(rope_plan(&c, false, false), RopePlan::Mrope([24, 20, 20, 0], true),
                   "a config with sections must plan multimodal rope");
        assert!(!qk_fusable(&c, true, true, false, false, false),
                "the fused kernel applies ORDINARY rope and must be refused under multimodal rope");

        // ⚠ and it must SUPERSEDE the other arms, not lose to them: with rope_freqs present and NORM
        // pairing set, a vision model must still take the multimodal path.
        c.rope_interleaved = true;
        assert_eq!(rope_plan(&c, true, false), RopePlan::Mrope([24, 20, 20, 0], true),
                   "multimodal rope outranks both scaling and pairing");
    }

    /// Qwen2-VL's chunked rule must not be reported as interleaved — one flag separates two models.
    #[test]
    fn the_chunked_and_interleaved_rules_are_not_interchangeable() {
        let mut c = super::qwen3_test_cfg();
        c.mrope_sections = Some([16, 24, 24, 0]);
        c.mrope_interleaved = false;                       // qwen2vl
        assert_eq!(rope_plan(&c, false, false), RopePlan::Mrope([16, 24, 24, 0], false));
        assert_ne!(rope_plan(&c, false, false), RopePlan::Mrope([16, 24, 24, 0], true));
    }

    #[test]
    fn every_dense_arch_in_the_registry_has_an_audited_rope_type() {
        for a in NORM_ARCHES { assert!(!NEOX_ARCHES.contains(a), "{a} is in both lists"); }
        for e in crate::arch::REGISTRY {
            if e.runtime == crate::arch::Runtime::Dense {
                assert!(NORM_ARCHES.contains(&e.name) || NEOX_ARCHES.contains(&e.name),
                        "{} is served by the dense loader but its rope type was never audited", e.name);
            }
        }
    }
}

#[cfg(test)]
mod kvq_cache_tests {
    use super::*;

    /// Minimal Cfg — only the fields `Cache::with_kvq` reads matter here.
    fn cfg(n_layer: usize) -> Cfg {
        Cfg {
            n_embd: 896, n_layer, n_head: 14, n_head_kv: 2, head_dim: 64, n_ff: 4864,
            n_vocab: 151936, eps: 1e-6, rope_base: 1e6, has_qk_norm: true, qkv_bias: false,
            is_gemma: false, embd_scale: 1.0, sliding_window: 0, sliding_pattern: 0,
            gemma2: false, attn_softcap: 0.0, final_softcap: 0.0,
            swa: vec![false; n_layer], logit_scale: 1.0, post_norms: false, nope_global: false,
            rope_interleaved: false, post_norm_eps: 1e-6, embd_rmsnorm: false,
            yarn_factor: 1.0, linear_factor: 1.0, yarn_orig_ctx: 0,
            mrope_sections: None, mrope_interleaved: false,
        }
    }

    /// The two stores are never both populated, in either direction.
    ///
    /// There is no CI test that runs the quantized path end to end — that needs a checkpoint on argv —
    /// so these are the invariants checkable without weights, and they are the ones separating
    /// "refuses" from "silently wrong": an empty cache yields finite attention and fluent text.
    #[test]
    fn a_quantized_cache_holds_no_f32_rows_and_an_f32_cache_holds_no_quantized_ones() {
        let c = cfg(24);
        let f = Cache::with_kvq(&c, None);
        assert!(f.kvq_fmt().is_none());
        assert_eq!(f.kv.len(), c.n_layer);
        assert!(f.q.is_empty(), "an f32 cache must not allocate the quantized twin");
        for fmt in KvqFmt::ALL {
            let q = Cache::with_kvq(&c, Some(fmt));
            assert_eq!(q.kvq_fmt(), Some(fmt));
            assert!(q.kv.is_empty(), "{}: the f32 vector must be EMPTY, not merely unused", fmt.name());
            assert_eq!(q.q.len(), c.n_layer, "{}: one quantized slot per layer", fmt.name());
        }
    }

    /// Everything `FERRIC_KVQ` parsing owes us, in ONE test on purpose.
    ///
    /// `kvq_from_env` reads a process-global, and `cargo test` runs tests as parallel THREADS of one
    /// process. Two tests each setting `FERRIC_KVQ` would race and fail intermittently — the kind of
    /// flake that gets "fixed" by rerunning. Keeping every mutation of that variable inside a single
    /// test body makes the ordering total. No other test here calls `kvq_from_env`; they build caches
    /// through `with_kvq` directly, which takes the format as an argument.
    #[test]
    fn kvq_from_env_parses_every_spelling_and_refuses_typos() {
        let restore = std::env::var("FERRIC_KVQ").ok();

        for v in ["", "off", "0", "f32", "none", "  OFF  "] {
            // FIXME: Audit that the environment access only happens in single-threaded code.
            unsafe { std::env::set_var("FERRIC_KVQ", v) };
            assert!(kvq_from_env().is_none(), "FERRIC_KVQ={v:?} must mean f32");
        }
        for (v, want) in [("q8_0", KvqFmt::Q8_0), ("q4_0", KvqFmt::Q4_0), ("q4_1", KvqFmt::Q4_1)] {
            // FIXME: Audit that the environment access only happens in single-threaded code.
            unsafe { std::env::set_var("FERRIC_KVQ", v) };
            assert_eq!(kvq_from_env(), Some(want), "FERRIC_KVQ={v:?}");
        }

        // A typo must be LOUD. `q8` is a real one — the ggml name is `q8_0` — and falling back to f32
        // would run full precision while the operator believed the cache was a quarter the size, with
        // no symptom but memory that failed to drop.
        // FIXME: Audit that the environment access only happens in single-threaded code.
        unsafe { std::env::set_var("FERRIC_KVQ", "q8") };
        let e = std::panic::catch_unwind(kvq_from_env)
            .expect_err("FERRIC_KVQ=q8 must panic, not silently mean f32");
        let msg = e.downcast_ref::<String>().map(String::as_str).unwrap_or("");
        assert!(msg.contains("is not a KV cache format"), "unexpected panic message: {msg:?}");

        // Edition 2024 makes both env mutators unsafe: writing the environment races with any
        // other thread reading it. This is a #[test] restoring the variable it saved at the top
        // of the same test, and cargo's test harness runs each test on its own thread with no
        // other reader of FERRIC_KVQ, so the pair is sound here. Both arms are marked; cargo fix
        // caught only the remove_var and left its sibling on the same line.
        match restore {
            Some(v) => unsafe { std::env::set_var("FERRIC_KVQ", v) },
            None => unsafe { std::env::remove_var("FERRIC_KVQ") },
        }
    }

    /// Using the wrong accessor would store an empty prefix and seed one — a cache that is quietly not
    /// a cache. Both representations are supported now (`QKvCache::clone_prefix` shipped 2026-08-16);
    /// what is refused is reaching for the store this cache does not have.
    #[test]
    #[should_panic(expected = "Use Cache::layers_q()")]
    fn layers_refuses_on_a_quantized_cache_instead_of_returning_the_empty_vec() {
        let _ = Cache::with_kvq(&cfg(4), Some(KvqFmt::Q8_0)).layers();
    }

    #[test]
    #[should_panic(expected = "use Cache::layer_kv")]
    fn kv_mut_refuses_on_a_quantized_cache() {
        let _ = Cache::with_kvq(&cfg(4), Some(KvqFmt::Q8_0)).kv_mut(0);
    }

    #[test]
    #[should_panic(expected = "would install f32 rows")]
    fn set_layers_refuses_on_a_quantized_cache() {
        Cache::with_kvq(&cfg(4), Some(KvqFmt::Q8_0)).set_layers(Vec::new());
    }
}

#[cfg(test)]
mod proj_grouping_tests {
    use super::same_format_runs;

    /// The whole point of the grouping: a Q5_K_M qkv (q,k are Q5_K=13; v is Q6_K=14) becomes two
    /// matmuls, not three. And a uniform projection becomes one — the caller short-circuits that
    /// case, but the helper must agree with it or the two paths would disagree about column order.
    #[test]
    fn runs_are_contiguous_ordered_and_tile_the_input() {
        assert_eq!(same_format_runs(&[13, 13, 14]), vec![0..2, 2..3]); // Q5_K_M qkv
        assert_eq!(same_format_runs(&[12, 12, 14]), vec![0..2, 2..3]); // Q4_K_M qkv
        assert_eq!(same_format_runs(&[14, 13, 13]), vec![0..1, 1..3]); // run at the END
        assert_eq!(same_format_runs(&[13, 14, 13]), vec![0..1, 1..2, 2..3]); // no fusion possible
        assert_eq!(same_format_runs(&[13, 13, 13]), vec![0..3]); // uniform
        assert_eq!(same_format_runs(&[13]), vec![0..1]);
        assert_eq!(same_format_runs(&[]), vec![]);
    }

    /// ⚠ The failure this guards is silent: group by format *value* rather than by adjacency and
    /// `[13,14,13]` collapses to {13:[0,2], 14:[1]}, so the concatenation emits q|v|k and every
    /// `narrow` downstream reads the wrong columns with no error raised anywhere. Assert the
    /// property directly — the ranges, flattened, must be exactly 0,1,2,… in order.
    #[test]
    fn runs_never_permute_columns() {
        for types in [
            vec![13u32, 14, 13], vec![14, 14, 13, 13, 14], vec![13, 13, 14],
            vec![0, 1, 0, 1, 0, 1], vec![8, 8, 8, 8],
        ] {
            let flat: Vec<usize> = same_format_runs(&types).into_iter().flatten().collect();
            assert_eq!(flat, (0..types.len()).collect::<Vec<_>>(), "permuted for {types:?}");
        }
    }

    /// Every emitted run must actually be uniform — a run spanning two formats would reach
    /// `qm_cat`, which concatenates raw quant bytes and would produce garbage weights.
    #[test]
    fn every_run_is_single_format() {
        for types in [vec![13u32, 14, 13], vec![14, 14, 13, 13, 14], vec![12, 12, 14], vec![5, 5, 5]] {
            for r in same_format_runs(&types) {
                assert!(types[r.clone()].iter().all(|t| *t == types[r.start]), "mixed run {r:?} in {types:?}");
            }
        }
    }
}

#[cfg(test)]
mod rope_table_tests {
    use super::{longrope_uses_long, qwen3_test_cfg, rope_inv_freq, Cache, RopeScale};

    fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }

    // The authors' float32 inverse frequencies, read back from their rotary module after their forward
    // (refgen/lm_floor_ref.py, transformers 5.7.0 / torch 2.11.0).
    /// Qwen/Qwen2.5-0.5B-Instruct: base 1e6, head_dim 64.
    const QWEN25: [u32; 32] = [
        0x3f800000, 0x3f263de0, 0x3ed7e89b, 0x3e8c3504, 0x3e361887, 0x3dec7fd6, 0x3d99940d, 0x3d47763f,
        0x3d0186e3, 0x3ca8398b, 0x3c5a7bf2, 0x3c0de12d, 0x3bb8449c, 0x3b6f520e, 0x3b1b690d, 0x3ac9d75c,
        0x3a83126f, 0x3a2a3b44, 0x39dd1725, 0x398f9272, 0x393a7753, 0x38f22ce2, 0x389d43a4, 0x384c3fbe,
        0x3804a2b2, 0x37ac431d, 0x375fba4f, 0x371148e3, 0x36bcb0c1, 0x36751070, 0x361f23e4, 0x35ceaf79];
    /// Their default formula at base 500000, head_dim 64 (Llama-3.2-1B before its Llama-3 scaling).
    /// ⚠ The system `powf` misses this at dims 3 and 16 (macOS libm, 2026-09) — dim 3 alone is 9e-4 rad
    /// at position 30,000, and it held Llama-3.2-1B at 46x its float32 floor there.
    const BASE_500K: [u32; 32] = [
        0x3f800000, 0x3f29e1c6, 0x3ee177bc, 0x3e959ee3, 0x3e4693b0, 0x3e03c6a0, 0x3daee4ad, 0x3d681e67,
        0x3d1a08c8, 0x3ccc6f49, 0x3c87a9c3, 0x3c340d6d, 0x3beef74f, 0x3b9e9402, 0x3b527720, 0x3b0baa41,
        0x3ab95d21, 0x3a7603ea, 0x3a23418d, 0x39d8ac81, 0x398fc8f8, 0x393ed4f4, 0x38fd45c3, 0x38a8126b,
        0x385f10c4, 0x381406cb, 0x37c47610, 0x37825f34, 0x372d07a7, 0x36e5a54d, 0x369864a7, 0x364a41b0];
    /// microsoft/Phi-3.5-mini-instruct rope_scaling.short_factor / long_factor (float32).
    const PHI_SHORT: [f32; 48] = [
        1.0, 1.02, 1.03, 1.03, 1.05, 1.05, 1.05, 1.05, 1.05, 1.0699999, 1.0999999, 1.1099999, 1.1599998,
        1.1599998, 1.1699998, 1.2899998, 1.3399998, 1.6799998, 1.7899998, 1.8199998, 1.8499998, 1.8799998,
        1.9099997, 1.9399997, 1.9899997, 2.0199997, 2.0199997, 2.0199997, 2.0199997, 2.0199997, 2.0199997,
        2.0299997, 2.0299997, 2.0299997, 2.0299997, 2.0299997, 2.0299997, 2.0299997, 2.0299997, 2.0299997,
        2.0799997, 2.0899997, 2.1899996, 2.2199996, 2.5899994, 2.7299995, 2.7499995, 2.8399994];
    const PHI_LONG: [f32; 48] = [
        1.08, 1.11, 1.14, 1.34, 1.5899999, 1.6, 1.62, 2.6200001, 3.23, 3.23, 4.79, 7.4, 7.7000003, 9.09, 12.2,
        17.67, 24.460001, 28.570002, 30.420002, 30.840002, 32.590004, 32.930004, 42.320004, 44.960003,
        50.340004, 50.450005, 57.550003, 57.930004, 58.210003, 60.140003, 62.610004, 62.620003, 62.710003,
        63.140003, 63.140003, 63.770004, 63.930004, 63.960003, 63.97, 64.03, 64.07, 64.08, 64.12, 64.41,
        64.48, 64.51, 64.53, 64.84];
    /// Their LongRoPE tables as used: `1 / (ext * 10000^(2i/96))`, short (155 tokens) and long (4,650).
    const PHI_SHORT_INV: [u32; 48] = [
        0x3f800000, 0x3f4f2907, 0x3f2954b3, 0x3f0bc432, 0x3ee2552e, 0x3ebad0e4, 0x3e9a32dd, 0x3e7e8d6f,
        0x3e521bd3, 0x3e2a2eda, 0x3e08a387, 0x3ddf8846, 0x3db08d3f, 0x3d91b9ff, 0x3d6e82b2, 0x3d328de6,
        0x3d0de155, 0x3cbad0e6, 0x3c90b90a, 0x3c6af8b5, 0x3c3ecd2c, 0x3c1af9a5, 0x3bfbd0e4, 0x3bcca2c5,
        0x3ba4a9d1, 0x3b85e533, 0x3b5d0912, 0x3b36718f, 0x3b1696f9, 0x3af8983d, 0x3acd30f0, 0x3aa88806,
        0x3a8b1b3f, 0x3a65a35a, 0x3a3d8b56, 0x3a1c7359, 0x3a01228f, 0x39d52d5b, 0x39aff50e, 0x39913c63,
        0x3969fe48, 0x39403700, 0x39176914, 0x38f6926f, 0x38ae726e, 0x38889af1, 0x385fde79, 0x3832ed36];
    const PHI_LONG_INV: [u32; 48] = [
        0x3f6d097b, 0x3f3e5d0c, 0x3f18fded, 0x3ed6dd5f, 0x3e95770b, 0x3e753229, 0x3e47e31e, 0x3dcc07d5,
        0x3d889a68, 0x3d618173, 0x3cfb0703, 0x3c861e8f, 0x3c54c77b, 0x3c14c5c4, 0x3bb6fd06, 0x3b5090e1,
        0x3af8b9b2, 0x3aafc3e7, 0x3a884124, 0x3a5ddde1, 0x3a2d4bd1, 0x3a0d8ffe, 0x39b5d731, 0x398d475f,
        0x39504c7b, 0x392b8e4a, 0x38f8442e, 0x38cb936e, 0x38a73963, 0x38859912, 0x3853d811, 0x382ed43c,
        0x381018f3, 0x37ec41e2, 0x37c30202, 0x379f5ebb, 0x3783372c, 0x37588296, 0x3732ae2b, 0x37135868,
        0x36f3164c, 0x36c89d1d, 0x36a57bf0, 0x3687f9f1, 0x36603a23, 0x3638fdf1, 0x3618a556, 0x35fac8c1];

    /// Ulp distance per dimension, and the dimensions that differ at all.
    fn ulps(got: &[f32], want: &[u32]) -> Vec<(usize, i64)> {
        bits(got).iter().zip(want).enumerate()
            .filter(|(_, (a, b))| a != b).map(|(i, (a, b))| (i, *a as i64 - *b as i64)).collect()
    }

    /// The whole reason host tables exist: an ulp in `inv_freq` is a milliradian at position 30,000.
    #[test]
    fn inverse_frequencies_are_the_authors_bit_for_bit() {
        assert_eq!(bits(&rope_inv_freq(1e6, 64, &RopeScale::None)), QWEN25, "Qwen2.5: base 1e6, d 64");
        assert_eq!(bits(&rope_inv_freq(500_000.0, 64, &RopeScale::None)), BASE_500K, "base 500000, d 64");
        // d = 96 makes the exponent 2i/96 inexact: it must be rounded to float32 before the power, as
        // `arange(...).float() / dim` rounds it. torch's own `pow` is within an ulp of the correctly
        // rounded power, not always on it: at base 10000 / d 96 it differs at dim 20 alone.
        let s = ulps(&rope_inv_freq(10_000.0, 96, &RopeScale::Ext(PHI_SHORT.to_vec())), &PHI_SHORT_INV);
        let l = ulps(&rope_inv_freq(10_000.0, 96, &RopeScale::Ext(PHI_LONG.to_vec())), &PHI_LONG_INV);
        for (name, d) in [("short", &s), ("long", &l)] {
            assert!(d.len() <= 1 && d.iter().all(|&(i, u)| i == 20 && u.abs() == 1),
                    "Phi-3.5 {name} table: dims off the authors' {d:?} — only dim 20, by one ulp, is expected");
        }
    }

    /// Pinned against their rotary module: `position_ids` 0..4095 (seq_len 4096) take the short
    /// table and 0..4096 (4097) the long one — and a decode step is judged by its absolute position.
    #[test]
    fn longrope_switches_where_the_authors_do() {
        assert!(!longrope_uses_long(0, 4096, 4096));
        assert!(longrope_uses_long(0, 4097, 4096));
        assert!(!longrope_uses_long(4095, 1, 4096), "one token at position 4095 is seq_len 4096: short");
        assert!(longrope_uses_long(4096, 1, 4096), "one token at position 4096 is seq_len 4097: long");
    }

    /// The crossing, cache side: rows rotated by one table are never extended with the other. With the
    /// ids known, the cache empties and hands back the whole sequence to prefill again; without them
    /// it refuses rather than attend across tables.
    #[test]
    fn a_table_change_refills_from_history_or_refuses() {
        let cfg = qwen3_test_cfg();
        let mut c = Cache::with_kvq(&cfg, None);
        c.note_rows(Some(&[1, 2, 3]), 3, Some(false));
        assert_eq!(c.take_for_refill(false, &[4]), None, "same table: extend");
        c.note_rows(Some(&[4]), 1, Some(false));
        assert_eq!(c.take_for_refill(true, &[5]), Some(vec![1, 2, 3, 4, 5]), "table changed: refill everything");
        assert_eq!((c.pos, c.rope_long()), (0, None), "the refill starts from an empty cache");
        assert_eq!(c.take_for_refill(true, &[1]), None, "an empty cache has nothing to refill");

        // Rows appended without ids (an embeddings forward) leave the history short for good.
        let mut d = Cache::with_kvq(&cfg, None);
        d.note_rows(None, 2, Some(false));
        d.note_rows(Some(&[9]), 1, Some(false));
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| d.take_for_refill(true, &[1])));
        assert!(refused.is_err(), "a refill with unknown ids must refuse, not recompute a partial sequence");

        // Rows installed from outside carry no history until the installer declares it.
        let mut e = Cache::with_kvq(&cfg, None);
        e.set_layers((0..cfg.n_layer).map(|_| Default::default()).collect());
        e.pos = 2;
        assert_eq!(e.rope_long(), None);
        e.set_history(&[7, 8], Some(false));
        assert_eq!(e.take_for_refill(true, &[9]), Some(vec![7, 8, 9]));
    }
}
