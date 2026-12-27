//! **Qwen3.5 hybrid** — the architecture behind PrismML's *Ternary Bonsai* (27B).
//!
//! 64 blocks, 3 of every 4 using **gated delta net** linear attention and the 4th using full
//! gated GQA attention. Every projection is PrismML **Q2_0 ternary** ({−1,0,+1}·scale, group-128,
//! 2.125 bpw) and stays packed on the GPU — dequantized per-block inside the matmul — which is why
//! 27B parameters occupy ~7 GB instead of the ~108 GB f32 would need.
//!
//! Conventions are taken from PrismML's llama.cpp fork (`src/models/qwen35.cpp`) and its converter
//! (`conversion/qwen.py`), because the GGUF is written to match them and they differ from the HF
//! reference in two ways that silently produce wrong numbers if assumed:
//!
//!  1. **`ssm_a` is stored already negated-and-exponentiated** (`-exp(A_log)`), so the decay gate is
//!     a plain multiply: `g = ssm_a · softplus(alpha + dt_bias)`, not `-exp(A_log)·softplus(…)`.
//!  2. **V/Z/beta/alpha/conv-V/out_proj heads are pre-permuted to *tiled* order** by the converter,
//!     because ggml broadcasts q/k across v heads with `head % n_k_heads`. HF instead keeps grouped
//!     order and uses `repeat_interleave`. Loading GGUF weights therefore requires the *tiled*
//!     broadcast — interleaving here would mismatch the on-disk permutation.
//!
//! Text-only inference is exact under standard partial RoPE: the checkpoint uses interleaved MRoPE
//! with sections [11,11,10,0], but for text every position component is equal, so all sections
//! rotate by the same angle and MRoPE collapses to ordinary RoPE over the first `n_rot` dims.

use ferric_core::Context;
use ferric_gguf::{GgufSource, Meta};
#[allow(unused_imports)] use ferric_gguf::GgufFile;
use ferric_tensor::dtype::{Q2_0Weights, Q4_KWeights, Q6_KWeights, Q8_0Weights};
use ferric_tensor::QMatrix;
// PrismML Bonsai 2: folded weights carry their activation transform; see prism_rot.rs.
use crate::prism_rot::{rproj, rq, RProj, Rotations, RQ};
use ferric_tensor::kvquant::{KvqFmt, QKvCache};
use ferric_tensor::{nn, Tensor};
use std::sync::Arc;

#[derive(Debug, Clone)]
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
    pub n_rot: usize,
    pub full_attention_interval: usize,
    // gated delta net
    pub conv_kernel: usize,
    pub n_k_heads: usize,  // ssm.group_count
    pub n_v_heads: usize,  // ssm.time_step_rank
    pub head_k_dim: usize, // ssm.state_size
    pub d_inner: usize,    // ssm.inner_size
    // mixture-of-experts (qwen35moe / laguna) — all 0 for the dense `qwen35`
    pub n_expert: usize,      // routed expert count (0 = dense FFN)
    pub n_expert_used: usize, // top-k experts per token
    pub expert_ff: usize,     // each routed expert's intermediate width
    pub shared_ff: usize,     // always-on shared expert's intermediate width
    // laguna (Poolside): sliding-window/full interleave with per-layer head counts, YaRN long-rope on
    // the full-attention layers, sigmoid router with a selection bias, softplus per-head attn gating.
    pub arch: String,
    pub n_head_arr: Vec<usize>,   // per-layer head count (constant for qwen35*)
    pub sliding_window: usize,    // 0 = no SWA layers
    pub freq_base_swa: f32,       // rope θ for sliding layers (laguna: 1e4 vs 5e5 full)
    pub n_rot_swa: usize,         // rotary dims on sliding layers (laguna: 128 vs 64 full)
    pub yarn_factor: f32,         // 0 = no YaRN; else the context-extension factor
    pub yarn_orig: usize,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_attn_factor: f32,
    pub gating_sigmoid: bool,     // expert_gating_func == 2 (sigmoid router scores)
    pub expert_scale: f32,        // multiplier on the renormalized expert weights (laguna: 2.5)
    pub n_dense_lead: usize,      // leading_dense_block_count — first N layers use a dense FFN
    pub n_nextn: usize,           // MTP draft blocks stored after the main layers (speculative decoding)
}

impl Cfg {
    pub fn from_gguf(g: &impl GgufSource) -> Result<Cfg, String> {
        // Both `qwen35` (dense) and `qwen35moe` (mixture-of-experts) share the hybrid attention/GDN; the
        // only difference is the FFN. Key prefix follows general.architecture.
        let p = match g.metadata().get("general.architecture") { Some(Meta::Str(s)) => s.clone(), _ => "qwen35".into() };
        let key = |k: &str| format!("{p}.{k}");
        let u = |k: &str| -> Result<usize, String> {
            match g.metadata().get(&key(k)) { Some(Meta::U(v)) => Ok(*v as usize), _ => Err(format!("missing metadata {}", key(k))) }
        };
        let uo = |k: &str| -> usize { match g.metadata().get(&key(k)) { Some(Meta::U(v)) => *v as usize, _ => 0 } };
        let f = |k: &str| -> Result<f32, String> {
            match g.metadata().get(&key(k)) { Some(Meta::F(v)) => Ok(*v as f32), _ => Err(format!("missing metadata {}", key(k))) }
        };
        let fo = |k: &str, d: f32| -> f32 { match g.metadata().get(&key(k)) { Some(Meta::F(v)) => *v as f32, _ => d } };
        crate::arch::rope_scaling(g.metadata(), &p, &["yarn"])?;
        let n_vocab = match g.metadata().get("tokenizer.ggml.tokens") { Some(Meta::Arr(a)) => a.len(), _ => return Err("missing tokenizer.ggml.tokens".into()) };
        // Multi-token-prediction (MTP/"nextn") draft blocks are stored as the LAST `nextn_predict_layers`
        // blocks and are NOT part of the main decode graph (llama.cpp: l_out-(N-1) → output head). Running
        // them as main layers silently corrupts the final hidden state — exclude them. (Speculative
        // decoding with the draft block is a possible future use.)
        let n_nextn = uo("nextn_predict_layers");
        let n_layer = u("block_count")? - n_nextn;
        // head_count is a SCALAR for qwen35*, a PER-LAYER ARRAY for laguna (64 heads on the cheap
        // sliding layers, 48 on the full-attention ones).
        let n_head_arr: Vec<usize> = match g.metadata().get(&key("attention.head_count")) {
            Some(Meta::U(v)) => vec![*v as usize; n_layer],
            Some(Meta::Arr(a)) => a.iter().map(|m| match m { Meta::U(v) => *v as usize, Meta::I(v) => *v as usize, _ => 0 }).collect(),
            _ => return Err(format!("missing metadata {}", key("attention.head_count"))),
        };
        Ok(Cfg {
            n_embd: u("embedding_length")?,
            n_layer,
            n_head: n_head_arr[0],
            n_head_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            n_ff: uo("feed_forward_length"), // MoE models have no single dense FFN width
            n_vocab,
            eps: f("attention.layer_norm_rms_epsilon")?,
            rope_base: f("rope.freq_base")?,
            // ⚠ OPTIONAL, not required. qwen3moe omits `rope.dimension_count` entirely; llama.cpp
            // falls back to the head dimension, and requiring it here refused the single
            // most-downloaded GGUF on the platform for a key it never had.
            n_rot: match uo("rope.dimension_count") { 0 => u("attention.key_length")?, v => v },
            full_attention_interval: g.metadata().get(&key("full_attention_interval")).and_then(|m| if let Meta::U(v) = m { Some(*v as usize) } else { None }).unwrap_or(4),
            conv_kernel: uo("ssm.conv_kernel"),
            n_k_heads: uo("ssm.group_count"),
            n_v_heads: uo("ssm.time_step_rank"),
            head_k_dim: uo("ssm.state_size"),
            d_inner: uo("ssm.inner_size"),
            n_expert: uo("expert_count"),
            n_expert_used: uo("expert_used_count"),
            expert_ff: uo("expert_feed_forward_length"),
            shared_ff: uo("expert_shared_feed_forward_length"),
            arch: p.clone(),
            n_head_arr,
            sliding_window: uo("attention.sliding_window"),
            freq_base_swa: fo("rope.freq_base_swa", 0.0),
            n_rot_swa: uo("rope.dimension_count_swa"),
            yarn_factor: if matches!(g.metadata().get(&key("rope.scaling.type")), Some(Meta::Str(s)) if s == "yarn") { fo("rope.scaling.factor", 0.0) } else { 0.0 },
            yarn_orig: uo("rope.scaling.original_context_length"),
            yarn_beta_fast: fo("rope.scaling.yarn_beta_fast", 32.0),
            yarn_beta_slow: fo("rope.scaling.yarn_beta_slow", 1.0),
            yarn_attn_factor: fo("rope.scaling.yarn_attn_factor", 1.0),
            gating_sigmoid: uo("expert_gating_func") == 2,
            expert_scale: fo("expert_weights_scale", 1.0),
            n_dense_lead: uo("leading_dense_block_count"),
            n_nextn,
        })
    }
    pub fn is_moe(&self) -> bool { self.n_expert > 0 }
    pub fn head_v_dim(&self) -> usize { if self.n_v_heads == 0 { 0 } else { self.d_inner / self.n_v_heads } }
    pub fn key_dim(&self) -> usize { self.head_k_dim * self.n_k_heads }
    /// The delta rule's query scale: 1/√d_KEY. The authors (`transformers`' `torch_chunk_gated_delta_rule`,
    /// `1 / query.shape[-1] ** 0.5`) and llama.cpp (`delta-net-base.cpp`, `1.0f / sqrtf(S_k)`) agree.
    /// ⛔ This runtime used 1/√d_VALUE at both call sites. Every shipped Qwen3.5 checkpoint has
    /// d_k = d_v = 128, so no comparison against any real file could see it; a checkpoint with
    /// d_k != d_v would have run with the wrong temperature on every recurrent layer and no error.
    pub fn q_scale(&self) -> f32 { 1.0 / (self.head_k_dim as f32).sqrt() }
    /// llama.cpp: layer is recurrent (linear attention) unless it's every `interval`-th one.
    pub fn is_recurrent(&self, il: usize) -> bool { (il + 1) % self.full_attention_interval != 0 }
}

pub struct AttnW {
    pub wqkv: RProj, // wq | wk | wv stacked: one matmul, then split by q_out/k_out
    pub q_out: usize,      // n_head·head_dim·2 (query and gate, interleaved per head)
    pub kv_out: usize,     // n_head_kv·head_dim (each of k and v)
    pub wo: RQ,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
}

pub struct GdnW {
    // in_proj = qkv | z | alpha | beta stacked: the four projections all read the same h, so one
    // fused matmul replaces four (48 GDN layers × 4 → 1).
    pub in_proj: RProj,
    /// alpha | beta, when they must read a DIFFERENT activation from in_proj: under a PrismML Hadamard
    /// contract qkv|z are folded (they read `H(s ⊙ h)`) and alpha/beta are not (the fork cannot fold
    /// them — `is_foldable_weight`), so the fused four split in two. `None` = all four in `in_proj`.
    pub ab: Option<RProj>,
    pub qkv_out: usize, // 2·key_dim + d_inner
    pub z_out: usize,   // d_inner
    pub ba_out: usize,  // n_v_heads (each of alpha, beta)
    pub conv1d: Tensor,  // [conv_dim, L]
    pub dt_bias: Tensor, // [n_v_heads]
    pub a: Tensor,       // [n_v_heads] — already -exp(A_log)
    pub norm: Tensor,    // [head_v_dim]
    pub out: RQ,
}

impl GdnW {
    /// `[qkv | z | alpha | beta]` for `h` — one fused matmul, or two when a Hadamard contract splits it.
    fn project(&self, h: &Tensor) -> Tensor {
        match &self.ab { None => self.in_proj.matmul(h), Some(ab) => self.in_proj.matmul(h).cat(&ab.matmul(h), 1) }
    }
}

/// Laguna (Poolside) attention: separate q/k/v (+ per-head softplus output gate `g_proj`), QK-norm,
/// per-layer head count, and per-layer rope — plain θ_swa on sliding-window layers, YaRN-scaled θ on
/// the full-attention ones.
pub struct LagAttnW {
    pub q: QMatrix, pub k: QMatrix, pub v: QMatrix, pub o: QMatrix,
    pub gate: QMatrix,     // [n_head, n_embd] → softplus per-head gate on the attention output
    pub q_norm: Tensor, pub k_norm: Tensor,
    pub n_head: usize,     // per-layer (laguna: 48 full / 64 sliding)
    pub window: usize,     // 0 = full attention, else sliding window size
    pub base: f32,         // rope θ for this layer
    pub n_rot: usize,      // rotary dims for this layer
    /// YaRN long-rope (full-attention layers): per-dim inverse-frequency scale + the cos/sin
    /// magnitude factor `mscale = attn_factor·(1 + 0.1·ln(factor))`.
    pub yarn: Option<(Tensor, f32)>,
}

pub enum Mixer { Attn(AttnW), Gdn(GdnW), Lag(LagAttnW) }

/// Per-layer carried state. Attention layers keep the usual K/V history; gated-delta-net layers keep
/// the recurrent state plus the last `conv_kernel-1` conv inputs (the short conv's receptive field).
/// With both, generating token N costs one step instead of re-running the whole prefix.
#[derive(Clone)]
pub(crate) enum LayerCache {
    Attn { k: Tensor, v: Tensor },   // [S, n_kv·head_dim]
    /// Block-quantized attention history, when `FERRIC_KVQ` is on. A separate variant rather than a
    /// field on `Attn` because the two are never both present, and a `match` arm is harder to forget
    /// than an `Option` — reading the wrong one yields an empty history, which is finite and fluent.
    AttnQ { k: QKvCache, v: QKvCache },
    Gdn { state: Tensor, conv: Tensor }, // state [n_v_heads, dv, dk]; conv [conv_kernel-1, conv_dim]
}

#[derive(Default, Clone)]
pub struct Cache {
    pub pos: usize,
    layers: Vec<Option<LayerCache>>,
    /// KV block format for the ATTENTION layers, or `None` for f32. The GDN layers are unaffected:
    /// their state is `[n_v_heads, dv, dk]`, fixed by the architecture rather than growing with
    /// context, so quantizing it would trade accuracy for nothing.
    fmt: Option<KvqFmt>,
}

impl Cache {
    /// Default (f32) cache, unless `FERRIC_KVQ` asks otherwise.
    pub fn new(cfg: &Cfg) -> Cache { Cache::with_kvq(cfg, crate::qwen3::kvq_from_env()) }

    /// A cache whose attention K/V rows are stored as `fmt` quantization blocks.
    ///
    /// `Clone` stays derivable — and `snapshot` stays correct — because `QKvCache`'s own `Clone` is a
    /// real device copy, not a handle share. That was not true until `deep_clone` shipped, and a
    /// derived clone of an in-place-append store is exactly the aliasing bug this file already carried
    /// once in the gated-delta-net state.
    pub fn with_kvq(cfg: &Cfg, fmt: Option<KvqFmt>) -> Cache {
        Cache { pos: 0, layers: (0..cfg.n_layer).map(|_| None).collect(), fmt }
    }

    /// The KV-cache quantization format in force, or `None` for f32.
    pub fn kvq_fmt(&self) -> Option<KvqFmt> { self.fmt }
    /// O(1) snapshot for speculative-decoding rollback: tensors are immutable Arc-shared buffers, so
    /// cloning the cache clones handles, never GPU data. Restoring = assigning the snapshot back.
    pub fn snapshot(&self) -> Cache { self.clone() }
}

/// The MTP draft block's own running state: one layer's cache plus its stream position.
/// Clone is O(1) handle copies (immutable Arc-shared tensors) — used for prompt-prefix reuse.
#[derive(Default, Clone)]
pub struct MtpCache {
    pub pos: usize,
    layer: Option<LayerCache>,
}

/// One routed/shared expert (a SwiGLU FFN): `down(swiglu(gate_up(x)))`. gate|up are byte-fused into ONE
/// QMatrix — halves the buffer count (55k+ separate expert buffers silently broke the Metal device) and
/// the per-expert dispatches.
pub struct Expert { pub gate_up: QMatrix, pub down: QMatrix }

/// The down-projection slab's quant format: Q4_K_M GGUFs alternate Q6_K and Q4_K on `down_exps`
/// per layer, so BOTH need slab kernels — a Q4_K-down layer falling back to per-expert routing
/// costs ~50 eager dispatches + a readback sync per token per layer.
/// `down_exps` quant varies PER LAYER inside one Q4_K_M file — DeepSeek-Coder-V2-Lite mixes Q8_0 and
/// Q5_0 across its 26 MoE blocks, Nemotron-H does the same. A missing arm is a hard load error rather
/// than a wrong answer, but it means one real checkpoint refuses on block 3 after loading blocks 0-2.
pub enum DownSlab { Q6(Q6_KWeights), Q4(Q4_KWeights), Q8(ferric_tensor::Q8_0Weights), Q5(ferric_tensor::Q5_0Weights) }

impl DownSlab {
    pub fn nbytes(&self) -> usize {
        match self {
            DownSlab::Q6(w) => w.nbytes(), DownSlab::Q4(w) => w.nbytes(),
            DownSlab::Q8(w) => w.nbytes(), DownSlab::Q5(w) => w.nbytes(),
        }
    }
    pub(crate) fn wsum(&self, mid: &Tensor, selw: &Tensor, d: usize) -> Tensor {
        match self {
            DownSlab::Q6(w) => mid.matmul_q6_k_id_wsum(w, selw, d),
            DownSlab::Q4(w) => mid.matmul_q4_k_id_wsum(w, selw, d),
            // DeepSeek-V2 Q4_K_M stores down_exps as Q8_0. The kernel already existed; this enum
            // simply had no arm for it, so a real checkpoint hit a load error rather than running.
            DownSlab::Q8(w) => mid.matmul_q8_0_id_wsum(w, selw, d),
            DownSlab::Q5(w) => mid.matmul_q5_0_id_wsum(w, selw, d),
        }
    }
}

/// The routed experts' weights, in one of two layouts:
pub enum MoeExperts {
    /// ALL experts packed expert-major into ONE slab per projection — the batched-kernel fast path
    /// (one `matmul_q4_k_swiglu_id` + one down+weighted-sum dispatch for ALL tokens instead of ~2k
    /// per token). Also collapses the buffer count from ~500/layer to 4/layer. Q4_K gate|up with a
    /// Q6_K or Q4_K down (the two formats real Q4_K_M GGUFs use).
    Slab { gate_up: Q4_KWeights, down: DownSlab },
    /// All-Q8_0 slab — the MTP draft block's expert format.
    Slab8 { gate_up: Q8_0Weights, down: Q8_0Weights },
    /// **A slab holding only C experts, filled on demand.** Runs a MoE whose routed experts do not
    /// fit: the kernel derives its row base as `e * 2*eff` from whatever id `selw` carries, so a
    /// C-expert slab with ids remapped to `[0, C)` runs the SAME kernel unchanged.
    Streamed(StreamedExperts),
    /// **Every expert a span of the model file** ([`file_experts`]), for the formats that otherwise
    /// take a slab: nothing is packed, and only the experts a token uses are touched. The choice has
    /// to come back to the host before they can be bound, so this costs one readback per block that
    /// the slab does not; the numbers are the slab's, bit for bit.
    #[cfg(not(target_arch = "wasm32"))]
    File(Vec<Expert>),
    /// One QMatrix pair per expert — the general fallback for other quant combinations.
    /// ⚠️ Routes on the CPU via a mid-forward readback: correct but slow, and the readback lands
    /// inside the caller's `batch()` — avoid for anything on the hot path.
    PerExpert(Vec<Expert>),
}

impl MoeExperts {
    /// Bytes this layer's routed experts occupy ON THE DEVICE.
    ///
    /// Reported instead of a rate because it is **exact and load-independent**: it says the same
    /// thing on a busy box as on an idle one, and it is the quantity streaming exists to reduce.
    pub fn device_bytes(&self) -> u64 {
        (match self {
            MoeExperts::Slab { gate_up, down } => gate_up.nbytes() + down.nbytes(),
            MoeExperts::Slab8 { gate_up, down } => gate_up.nbytes() + down.nbytes(),
            MoeExperts::Streamed(st) => return st.slab_bytes(),
            // Not held by this process at all; what is adopted right now is `filew::held`.
            #[cfg(not(target_arch = "wasm32"))]
            MoeExperts::File(_) => 0,
            MoeExperts::PerExpert(es) => es.iter().map(|e| e.gate_up.nbytes() + e.down.nbytes()).sum(),
        }) as u64
    }
}

/// A byte range of a file served as if it began at zero.
///
/// `GgufSource::raw_range` is lazy but borrows the source; a streaming cache outlives the loader
/// that built it, so it needs its own handle. `tensor_file_range` hands over the path and the
/// absolute offset, and this owns a `FileBacking` on it.
#[cfg(not(target_arch = "wasm32"))]
struct RangeBacking { f: ferric_tier::FileBacking, base: u64, len: u64 }

#[cfg(not(target_arch = "wasm32"))]
impl ferric_tier::Backing for RangeBacking {
    fn read_at(&self, off: u64, dst: &mut [u8]) -> Result<(), ferric_tier::TierError> {
        let end = off + dst.len() as u64;
        if end > self.len {
            return Err(ferric_tier::TierError::Io(format!("range read {off}..{end} past {}", self.len)));
        }
        self.f.read_at(self.base + off, dst)
    }
}

/// One expert's gate bytes immediately followed by its up bytes.
///
/// ⚠ The gate|up slab is INTERLEAVED per expert — it matches `swiglu_id`'s `base + o` / `base + eff
/// + o` addressing — and that interleaving exists nowhere on disk: gate and up are two separate
/// tensors. So a per-expert read is two reads, and this is the only place that knows it. Reads must
/// be whole experts; a partial one would silently straddle the seam between the two tensors.
#[cfg(not(target_arch = "wasm32"))]
struct PairBacking { g: RangeBacking, u: RangeBacking, g_per: usize, u_per: usize }

#[cfg(not(target_arch = "wasm32"))]
impl ferric_tier::Backing for PairBacking {
    fn read_at(&self, off: u64, dst: &mut [u8]) -> Result<(), ferric_tier::TierError> {
        let per = (self.g_per + self.u_per) as u64;
        if off % per != 0 || dst.len() as u64 != per {
            return Err(ferric_tier::TierError::Io(format!(
                "paired backing serves whole experts only ({per} bytes, aligned); got {} at {off}",
                dst.len())));
        }
        let e = off / per;
        self.g.read_at(e * self.g_per as u64, &mut dst[..self.g_per])?;
        self.u.read_at(e * self.u_per as u64, &mut dst[self.g_per..])
    }
}

/// Routed experts held in a fixed number of GPU slots and fetched on miss.
///
/// This is what `ferric_tier::ExpertCache` was written for and never had a consumer for. The three
/// pieces it needs all landed separately: `ExpertCache::place` says WHICH slot, `write_rows` puts
/// bytes THERE, and the id kernel already reads its row base from `selw` so nothing about the
/// arithmetic changes.
///
/// ⚠ **The win is VRAM, not host RAM.** The backing holds every expert's quantised bytes; only `C`
/// of them are resident on the device. On a discrete GPU that is the whole point. On unified memory
/// it is neutral until the backing is a FILE — which is a one-line swap (`SliceBacking` →
/// `FileBacking`) precisely because this is written against `Backing` rather than a `Vec<u8>`.
///
/// ⚠ `slot_bytes` is passed as 1 deliberately. `ExpertCache` allocates a HOST buffer per slot for
/// its own `get` path, which this type never calls — at a real expert size that would be hundreds of
/// megabytes of untouched memory. The cost is that `ExpertStats::bytes_read` undercounts, so bytes
/// are tallied here instead. Decoupling the cache's index from its buffers is the proper fix.
pub struct StreamedExperts {
    gate_up: Q4_KWeights,
    down: DownSlab,
    cache: std::sync::Mutex<ferric_tier::ExpertCache>,
    gu_src: Box<dyn ferric_tier::Backing + Send + Sync>,
    dn_src: Box<dyn ferric_tier::Backing + Send + Sync>,
    gu_bytes: usize,
    dn_bytes: usize,
    layer: u32,
    pub capacity: usize,
    /// Experts fetched from the backing, and slot hits. Tallied here — see the `slot_bytes` note.
    pub fetched: std::sync::atomic::AtomicU64,
    pub hits: std::sync::atomic::AtomicU64,
}

impl StreamedExperts {
    /// Resolve one token's `k` expert ids to slab slots, fetching any that are absent.
    ///
    /// ⚠ `note_selected` FIRST, for the whole group, before any `place`. It protects this step's
    /// experts from eviction, so a miss on the first cannot evict the third. Placing one at a time
    /// without it is the failure `ExpertCache` documents at its capacity floor.
    fn resolve(&self, ids: &[u32]) -> Result<Vec<u32>, String> {
        use std::sync::atomic::Ordering::Relaxed;
        let mut c = self.cache.lock().map_err(|_| "expert cache poisoned")?;
        c.note_selected(self.layer, ids);
        let mut slots = Vec::with_capacity(ids.len());
        for &e in ids {
            let (slot, miss) = c.place(self.layer, e).map_err(|x| format!("place({e}): {x}"))?;
            if miss {
                let mut gu = vec![0u8; self.gu_bytes];
                let mut dn = vec![0u8; self.dn_bytes];
                // On ANY read failure the slot must go back, or a failed fetch strands it forever:
                // Loading is never a hit and never a victim, so the cache would shrink by one.
                let r = self.gu_src.read_at(e as u64 * self.gu_bytes as u64, &mut gu)
                    .and_then(|_| self.dn_src.read_at(e as u64 * self.dn_bytes as u64, &mut dn));
                if let Err(x) = r {
                    let _ = c.abort(slot, self.layer, e);
                    return Err(format!("fetch expert {e}: {x}"));
                }
                // ⚠ Plainly `rows / capacity`. The first version wrote
                // `2 * (rows / (2 * capacity))`, which is arithmetically the same and fragile for no
                // reason: two integer divisions where one will do, and it silently disagrees with
                // `down_rows_per_expert` the moment either is edited. Both slabs are built
                // expert-major with exactly `capacity` experts, so both derive the stride the same
                // way or the two halves of an expert land at different offsets.
                let gr = self.rows_per_expert(self.gate_up.rows);
                let dr = self.down_rows_per_expert();
                if let Err(x) = self.gate_up.write_rows(slot * gr, &gu, gr)
                    .and_then(|_| self.write_down(slot * dr, &dn, dr)) {
                    let _ = c.abort(slot, self.layer, e);
                    return Err(format!("write expert {e}: {x}"));
                }
                c.commit(slot, self.layer, e).map_err(|x| format!("commit({e}): {x}"))?;
                self.fetched.fetch_add(1, Relaxed);
            } else {
                self.hits.fetch_add(1, Relaxed);
            }
            slots.push(slot as u32);
        }
        Ok(slots)
    }

    /// Rows one expert occupies in a slab built expert-major over `capacity` experts.
    ///
    /// ⚠ Asserts divisibility rather than truncating. A slab whose rows are not a multiple of
    /// `capacity` means the geometry is wrong, and silently flooring would place every expert past
    /// the first at a drifting offset — plausible weights, wrong ones.
    fn rows_per_expert(&self, rows: usize) -> usize {
        assert!(self.capacity > 0 && rows % self.capacity == 0,
                "slab has {rows} rows for {} experts — not expert-major", self.capacity);
        rows / self.capacity
    }

    /// Bytes the C-expert slabs occupy ON THE DEVICE — the slabs, not the file-backed remainder.
    pub fn slab_bytes(&self) -> u64 { (self.gate_up.nbytes() + self.down.nbytes()) as u64 }

    /// What these same slabs WOULD occupy holding all `n_expert` experts.
    ///
    /// ⚠ DERIVED, not measured — the resident slab is never built in a streamed run. Rows scale
    /// exactly with expert count at a fixed row size, so this is arithmetic rather than an
    /// estimate; `moe_slots` still checks it against a real resident load, because "exact given my
    /// assumptions" is how a wrong assumption gets published as a measurement.
    pub fn all_resident_bytes(&self, n_expert: usize) -> u64 {
        self.slab_bytes() / self.capacity as u64 * n_expert as u64
    }

    fn down_rows_per_expert(&self) -> usize {
        let rows = match &self.down {
            DownSlab::Q6(w) => w.rows, DownSlab::Q4(w) => w.rows,
            DownSlab::Q8(w) => w.rows, DownSlab::Q5(w) => w.rows,
        };
        self.rows_per_expert(rows)
    }

    fn write_down(&self, row0: usize, bytes: &[u8], n: usize) -> Result<(), String> {
        match &self.down {
            DownSlab::Q6(w) => w.write_rows(row0, bytes, n),
            DownSlab::Q4(w) => w.write_rows(row0, bytes, n),
            DownSlab::Q8(w) => w.write_rows(row0, bytes, n),
            DownSlab::Q5(w) => w.write_rows(row0, bytes, n),
        }
    }
}

/// Mixture-of-experts FFN (qwen35moe): a softmax router picks the top-k of `experts`, each a SwiGLU FFN,
/// summed by router weight; plus an always-on `shared` expert scaled by a sigmoid gate (`sh_gate`).
pub struct MoeFfn {
    pub router: Tensor,        // [n_expert, n_embd] f32 — routed-expert gate
    pub experts: MoeExperts,   // n_expert routed experts (each [n_embd→expert_ff→n_embd])
    /// The always-on shared expert — **`None` for the MoE families that have none**.
    ///
    /// qwen35moe and laguna both carry one, so this was a plain `Expert` and every new MoE family
    /// without one needed its own parallel FFN path instead of this runtime. `lfm2moe` got exactly
    /// that treatment this morning; `qwen3moe` (`expert_shared_feed_forward_length = 0`, 12.5M
    /// downloads) would have been the second. Presence-detected from the tensors, so a family that
    /// has one keeps it and a family that does not is no longer a fork.
    pub shared: Option<Expert>,
    pub sh_gate: Option<Tensor>, // [n_embd] f32 — sigmoid(x·sh_gate) scales the shared expert (qwen35moe); laguna's shared expert is ungated
    pub n_used: usize,         // top-k
    pub sigmoid: bool,         // router scores via sigmoid (laguna/DeepSeek-style) instead of softmax
    pub sel_bias: Option<Vec<f32>>, // exp_probs_b — added to scores for SELECTION only, never weights
    pub gpu_bias: Option<Tensor>,   // the same bias resident on-GPU for the sync-free slab path
    pub scale: f32,            // multiplier on the renormalized weights (laguna: 2.5)
}

pub enum Ffn {
    Dense { gate_up: RProj, gate_out: usize, down: RQ }, // gate|up fused, then down
    Moe(MoeFfn),
}

pub struct Layer {
    pub attn_norm: Tensor,
    pub post_norm: Tensor,
    pub ffn: Ffn,
    pub mixer: Mixer,
}

/// The MTP ("nextn") draft block: `eh_proj(cat[enorm(embed(tokenᵢ₊₁)), hnorm(hiddenᵢ)])` feeds one
/// standard transformer block, whose output (through `head_norm`) reuses the main LM head. Drafts
/// tokenᵢ₊₂ — the self-drafter for speculative decoding.
pub struct Mtp {
    pub eh_proj: QMatrix,   // [2d → d]
    pub enorm: Tensor,      // RMSNorm weight on the token embedding
    pub hnorm: Tensor,      // RMSNorm weight on the main model's last-layer hidden
    pub head_norm: Tensor,  // pre-LM-head norm (replaces the main output_norm for drafts)
    pub layer: Layer,
}

pub struct Qwen35 {
    pub cfg: Cfg,
    ctx: Arc<Context>,
    /// Token embeddings stay packed in *host* RAM: only the prompt's rows are ever needed, so
    /// dequantizing those few rows on the CPU beats parking 338 MB on the GPU for a gather.
    tok_embd: crate::toktable::TokTable,
    emb_type: u32,       // ggml type id of token_embd (for per-row dequant — any quant, not just Q2_0)
    emb_row_bytes: usize, // packed bytes per embedding row
    pub layers: Vec<Layer>,
    pub out_norm: Tensor,
    pub lm_head: RQ,
    pub mtp: Option<Mtp>,
    /// PrismML's Hadamard contract (Bonsai 2), or `None` for an ordinary file.
    pub rot: Option<Arc<Rotations>>,
}

/// GGUF stores dims fastest-varying first, so a listed `[in, out]` is a row-major `[out, in]`
/// weight — the HF linear convention, which is what `matmul_q2_0` wants.
pub(crate) fn q2(ctx: &Arc<Context>, g: &impl GgufSource, name: &str) -> Result<Q2_0Weights, String> {
    let t = g.tensor(name).ok_or_else(|| format!("no tensor '{name}'"))?;
    if t.ggml_type != 42 { return Err(format!("{name}: expected Q2_0 (42), got {}", t.ggml_type)); }
    let (inn, out) = (t.dims[0] as usize, t.dims[1] as usize);
    Ok(Q2_0Weights::from_bytes(ctx, &g.raw(name)?, out, inn))
}

/// Stack several same-input `[out, in]` weights along the output dim into one `[Σout, in]`.
/// Q2_0 is row-major (each output row is a contiguous run of 34-byte blocks), so stacking outputs
/// is literally concatenating the raw byte streams — no repacking. One fused matmul over the group
/// beats the separate ones at decode width (1.79× measured on gate+up), because a lone-token GEMV
/// is occupancy-starved and merging the output counts fills the machine.
pub(crate) fn q2_cat(ctx: &Arc<Context>, g: &impl GgufSource, names: &[&str]) -> Result<Q2_0Weights, String> {
    let mut inn = None;
    let mut out = 0usize;
    let mut raw = Vec::new();
    for &name in names {
        let t = g.tensor(name).ok_or_else(|| format!("no tensor '{name}'"))?;
        if t.ggml_type != 42 { return Err(format!("{name}: expected Q2_0 (42), got {}", t.ggml_type)); }
        let i = t.dims[0] as usize;
        if *inn.get_or_insert(i) != i { return Err(format!("{name}: input dim differs")); }
        out += t.dims[1] as usize;
        raw.extend(g.raw(name)?);
    }
    Ok(Q2_0Weights::from_bytes(ctx, &raw, out, inn.unwrap()))
}

pub(crate) fn f32t(ctx: &Arc<Context>, g: &impl GgufSource, name: &str, shape: &[usize]) -> Result<Tensor, String> {
    Ok(Tensor::from_vec(ctx, &g.dequant(name)?, shape))
}

/// **File-backed weights**: weights are spans of the mapped model file, not copies of it
/// (`ferric_tensor::filew`). Set by [`set_file_weights`] or by `FERRIC_FILE_WEIGHTS`:
/// `1`/`on` everywhere, `auto` only where the fabric adopts the file's pages in place (today:
/// Metal), anything else or unset: off. On a fabric that cannot adopt, `on` still works and takes
/// one copy; `auto` leaves such a fabric on the packed path, which is faster there.
///
/// `experts` leaves only a mixture's routed experts in the file and copies or packs everything else as if the
/// mode were off. It is for a fabric that cannot adopt: a weight every token uses is better packed there, and an
/// expert can still be copied when it is picked ([`experts_in_file`]).
pub fn file_weights() -> bool { file_mode() == 2 }
/// Whether a mixture's routed experts stay in the file: with everything else, or by themselves.
pub fn experts_in_file() -> bool { file_mode() >= 2 }
/// Whether it is the experts alone that are to stay there.
pub(crate) fn only_experts_in_file() -> bool { file_mode() == 3 }
/// 1: off, 2: on, 3: experts only.
fn file_mode() -> u8 {
    if let Some(m) = LOADING.get() { return m; }
    let m = FILE_MODE.load(std::sync::atomic::Ordering::Relaxed);
    if m != 0 { return m; }
    let m = mode_of(&std::env::var("FERRIC_FILE_WEIGHTS").unwrap_or_default());
    FILE_MODE.store(m, std::sync::atomic::Ordering::Relaxed);
    m
}
fn mode_of(mode: &str) -> u8 {
    match mode { "auto" if cfg!(target_os = "macos") => 2, "auto" | "" | "0" | "off" => 1, "experts" => 3, _ => 2 }
}
static FILE_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
thread_local! { static LOADING: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) }; }
/// Run a loader with this mode whatever the process's is: for a family that decides by itself where its weights lie.
/// `None` leaves the mode as it is.
pub(crate) fn loading_as<R>(mode: Option<&str>, load: impl FnOnce() -> R) -> R {
    struct Back(Option<u8>);
    impl Drop for Back { fn drop(&mut self) { LOADING.set(self.0); } }
    let _back = Back(LOADING.get());
    if let Some(m) = mode { LOADING.set(Some(mode_of(m))); }
    load()
}

/// Turn file-backed weights on or off for models loaded from now on (see [`file_weights`]).
/// `"auto"` means on only where pages are adopted in place, `"experts"` a mixture's experts alone.
pub fn set_file_weights(mode: &str) { FILE_MODE.store(mode_of(mode), std::sync::atomic::Ordering::Relaxed); }

/// Whether this fabric reads the pages of this source's file where they lie. Elsewhere a weight that stays in the file is
/// copied when it is used.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn reads_in_place(ctx: &Arc<Context>, g: &impl GgufSource) -> bool {
    g.tensor_file_range("token_embd.weight").and_then(|(p, _, _)| file_map(p)).is_some_and(|m| ferric_tensor::filew::adopts(ctx, &m))
}

/// Whether `name` can be served from the file itself: the mode is on, the source knows where the
/// tensor lies on disk, and its format has a file-backed kernel.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn file_backed(g: &impl GgufSource, name: &str) -> bool {
    file_weights()
        && g.tensor(name).is_some_and(|t| t.dims.len() == 2 && ferric_tensor::filew::QFile::supports(t.ggml_type))
        && g.tensor_file_range(name).is_some()
}
#[cfg(target_arch = "wasm32")]
pub(crate) fn file_backed(_g: &impl GgufSource, _name: &str) -> bool { false }

/// One mapping per file for the life of the process: every weight of a model shares it.
#[cfg(not(target_arch = "wasm32"))]
static FILE_MAPS: std::sync::Mutex<Vec<(std::path::PathBuf, Arc<ferric_tensor::filew::FileMap>)>> = std::sync::Mutex::new(Vec::new());

/// `(bytes in memory right now, bytes mapped)` over every model file serving weights. Reporting only.
#[cfg(not(target_arch = "wasm32"))]
pub fn file_weights_resident() -> (usize, usize) {
    let maps = FILE_MAPS.lock().unwrap();
    maps.iter().fold((0, 0), |(r, t), (_, m)| (r + m.resident(0, m.len()), t + m.len()))
}

/// Ask the system to push every file-backed weight out of memory. They stay usable: the next
/// multiply reads what it touches back from the drive. Returns whether every request was taken.
#[cfg(not(target_arch = "wasm32"))]
pub fn file_weights_page_out() -> bool {
    let maps = FILE_MAPS.lock().unwrap();
    maps.iter().all(|(_, m)| m.page_out(0, m.len()))
}

/// The tensor as a span of its file, or `None` to take the copying path.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn file_qm(ctx: &Arc<Context>, g: &impl GgufSource, name: &str) -> Option<ferric_tensor::QMatrix> {
    use ferric_tensor::filew::QFile;
    if !file_backed(g, name) { return None; }
    let t = g.tensor(name)?;
    let (ty, rows, cols) = (t.ggml_type, t.dims[1] as usize, t.dims[0] as usize);
    let (path, off, _) = g.tensor_file_range(name)?;
    QFile::new(ctx, &file_map(path)?, off, ty, rows, cols).map(ferric_tensor::QMatrix::from_file)
}

/// The mapping of one model file, shared by every weight read from it.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn file_map(path: std::path::PathBuf) -> Option<Arc<ferric_tensor::filew::FileMap>> {
    let mut maps = FILE_MAPS.lock().ok()?;
    if let Some((_, m)) = maps.iter().find(|(p, _)| *p == path) { return Some(m.clone()); }
    let m = ferric_tensor::filew::FileMap::open(&path).ok()?;
    maps.push((path, m.clone()));
    Some(m)
}

/// Two weights that read the same input, as one: their rows stacked. From the file when both can be
/// (nothing is fused: the multiply reads two spans), otherwise [`qm_cat`].
pub(crate) fn qm_pair(ctx: &Arc<Context>, g: &impl GgufSource, a: &str, b: &str) -> Result<ferric_tensor::QMatrix, String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let same = g.tensor(a).zip(g.tensor(b)).is_some_and(|(x, y)| x.ggml_type == y.ggml_type && x.dims[0] == y.dims[0]);
        if same && file_backed(g, a) && file_backed(g, b) {
            let span = |n: &str| -> Option<ferric_tensor::filew::QFile> {
                let t = g.tensor(n)?;
                let (path, off, _) = g.tensor_file_range(n)?;
                ferric_tensor::filew::QFile::new(ctx, &file_map(path)?, off, t.ggml_type, t.dims[1] as usize, t.dims[0] as usize)
            };
            if let Some(m) = span(a).zip(span(b)).and_then(|(x, y)| ferric_tensor::QMatrix::from_file_parts(vec![x, y])) { return Ok(m); }
        }
    }
    qm_cat(ctx, g, &[a, b])
}

/// **A mixture's routed experts as spans of the model file**, one [`Expert`] each, or `None` to take
/// the packed path. `[eff, d]` gate and up rows and `[d, eff]` down rows per expert.
///
/// An expert is the slowest dimension of its tensor, so its weights are one run of the file's bytes
/// and get their own span: adopting a span holds its pages, and a span over the whole tensor would
/// hold all `ne` experts for the few a token uses. Gate and up lie in two tensors and stay there; the
/// multiply reads both spans.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn file_experts(ctx: &Arc<Context>, g: &impl GgufSource, il: usize, ne: usize, eff: usize, d: usize) -> Option<Vec<Expert>> {
    use ferric_tensor::filew::QFile;
    if !experts_in_file() { return None; }
    let part = |name: &str, rows: usize, cols: usize| -> Option<Vec<QFile>> {
        let name = format!("blk.{il}.{name}.weight");
        let t = g.tensor(&name)?;
        if t.dims != [cols as u64, rows as u64, ne as u64] || !QFile::supports(t.ggml_type) { return None; }
        let (path, off, len) = g.tensor_file_range(&name)?;
        let per = ferric_gguf::type_size(t.ggml_type, rows * cols).ok()? as u64;
        // The kernels index a span from a word boundary.
        if len != per * ne as u64 || !per.is_multiple_of(4) { return None; }
        let map = file_map(path)?;
        (0..ne as u64).map(|e| QFile::new(ctx, &map, off + e * per, t.ggml_type, rows, cols).map(QFile::chosen)).collect()
    };
    let (gate, up, down) = (part("ffn_gate_exps", eff, d)?, part("ffn_up_exps", eff, d)?, part("ffn_down_exps", d, eff)?);
    gate.into_iter().zip(up).zip(down).map(|((g, u), dn)| Some(Expert {
        gate_up: QMatrix::from_file_parts(vec![g, u])?, down: QMatrix::from_file(dn),
    })).collect()
}

/// Load a weight in **whatever packed format** the GGUF stored it (Q2_0/Q4_0/Q4_K/Q8_0) as a QMatrix.
pub(crate) fn qm(ctx: &Arc<Context>, g: &impl GgufSource, name: &str) -> Result<ferric_tensor::QMatrix, String> {
    let t = g.tensor(name).ok_or_else(|| format!("no tensor '{name}'"))?;
    let (ty, rows, cols) = (t.ggml_type, t.dims[1] as usize, t.dims[0] as usize);
    // PTQ1_0 and mainline group-64 Q2_0 ride the group-128 Q2_0 kernels through a LOSSLESS transcode
    // (`ferric_gguf::prism::as_q2_0_g128`) — never the f32 fallback below, which for a 27B model is
    // ~108 GB. Decode is bit-identical to the file's own format; the device footprint is Q2_0's.
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(m) = file_qm(ctx, g, name) { return Ok(m); }
    if let Some(b) = ferric_gguf::prism::as_q2_0_g128(ty, &g.raw(name)?, cols)? {
        return ferric_tensor::QMatrix::from_bytes(ctx, &b, 42, rows, cols);
    }
    // Native packed kernel if we have one; otherwise dequantize to f32 and run the dense fallback
    // (e.g. IQ4_XS/IQ4_NL — the quant is decoded, just not matmul'd in packed form).
    if ferric_tensor::QMatrix::block_bytes(ty).is_some() {
        ferric_tensor::QMatrix::from_bytes(ctx, &g.raw(name)?, ty, rows, cols)
    } else {
        Ok(ferric_tensor::QMatrix::from_dense(ctx, &g.dequant(name)?, rows, cols))
    }
}

/// Concatenate several same-format weights along the output dim into one QMatrix (fused qkv, gate_up).
/// In a real GGUF every projection in a layer shares one quant format, so this just stacks their bytes.
pub(crate) fn qm_cat(ctx: &Arc<Context>, g: &impl GgufSource, names: &[&str]) -> Result<ferric_tensor::QMatrix, String> {
    let (mut inn, mut out, mut ty) = (None, 0usize, None);
    for &name in names {
        let t = g.tensor(name).ok_or_else(|| format!("no tensor '{name}'"))?;
        let this = *ty.get_or_insert(t.ggml_type);
        if t.ggml_type != this { return Err(format!("{name}: mixed quant formats in one fused matmul")); }
        let i = t.dims[0] as usize;
        if *inn.get_or_insert(i) != i { return Err(format!("{name}: input dim differs")); }
        out += t.dims[1] as usize;
    }
    let (ty, inn) = (ty.unwrap(), inn.unwrap());
    // Transcoded ternary formats (see `qm`): transcode each part, then stack the group-128 bytes.
    if matches!(ty, ferric_gguf::prism::PTQ1_0 | ferric_gguf::prism::Q2_0_G64) {
        let mut raw = Vec::new();
        for &name in names {
            raw.extend(ferric_gguf::prism::as_q2_0_g128(ty, &g.raw(name)?, inn)?.expect("transcodable type"));
        }
        return ferric_tensor::QMatrix::from_bytes(ctx, &raw, 42, out, inn);
    }
    // Concatenate along the output dim: for the packed path stack raw block bytes; for the dense
    // fallback stack the dequantized row-major [out_i, inn] blocks — both yield the fused [out, inn].
    if ferric_tensor::QMatrix::block_bytes(ty).is_some() {
        let mut raw = Vec::new();
        for &name in names { raw.extend(g.raw(name)?); }
        ferric_tensor::QMatrix::from_bytes(ctx, &raw, ty, out, inn)
    } else {
        let mut f = Vec::new();
        for &name in names { f.extend(g.dequant(name)?); }
        Ok(ferric_tensor::QMatrix::from_dense(ctx, &f, out, inn))
    }
}

/// YaRN long-rope per-dim inverse-frequency scale (llama.cpp/ggml formulation): for pair-dim i, the
/// final θᵢ interpolates between the extrapolated (original) frequency and the /factor-compressed one,
/// ramped between the correction dims derived from β_fast/β_slow. Returned as the multiplier the
/// `rope_scaled` kernel applies to each standard inverse frequency.
pub(crate) fn yarn_freq_scale(n_rot: usize, base: f32, factor: f32, orig_ctx: usize, beta_fast: f32, beta_slow: f32) -> Vec<f32> {
    let corr_dim = |beta: f32| -> f32 {
        (n_rot as f32) * ((orig_ctx as f32) / (beta * 2.0 * std::f32::consts::PI)).ln() / (2.0 * base.ln())
    };
    let low = corr_dim(beta_fast).floor().max(0.0);
    let high = corr_dim(beta_slow).ceil().min(n_rot as f32 - 1.0);
    (0..n_rot / 2).map(|i| {
        // ggml rope_yarn_ramp on the pair index: 1 at low (high-frequency) dims, 0 at high dims.
        let y = (i as f32 - low) / (high - low).max(0.001);
        let ramp_mix = 1.0 - y.clamp(0.0, 1.0);
        // θ = θ_interp·(1−ramp) + θ_extrap·ramp  ⇒  scale = (1/factor)·(1−ramp) + ramp
        (1.0 / factor) * (1.0 - ramp_mix) + ramp_mix
    }).collect()
}

/// Load a layer's FFN — a dense SwiGLU (qwen35), or a mixture-of-experts (qwen35moe): softmax router +
/// `n_expert` routed SwiGLU experts + an always-on sigmoid-gated shared expert. The stacked 3D `*_exps`
/// tensors slice cleanly per expert (each expert is whole rows, so quant-block boundaries are respected).
/// Build streamed experts for one layer, materialising **no expert tensor**.
///
/// Returns `Ok(None)` when the source cannot say where its tensors live on disk — an in-memory or
/// converted source, for instance — so the caller falls back to the resident path rather than
/// silently reading everything into a "streaming" cache, which is what the first version did.
/// In the browser there is no file to range-read — a model arrives as bytes already in memory — so
/// this takes the SAME `Ok(None)` path an in-memory source takes natively, and the caller loads
/// experts resident. Gated rather than deleted: expert streaming is what lets native run a model
/// larger than VRAM, and wasm32's 4 GB address space makes that moot, not merely unimplemented.
#[cfg(target_arch = "wasm32")]
fn try_streamed(_ctx: &Arc<Context>, _g: &impl GgufSource, _il: usize, _cfg: &Cfg, _c: usize, _dt: u32)
    -> Result<Option<StreamedExperts>, String> { Ok(None) }

#[cfg(not(target_arch = "wasm32"))]
fn try_streamed(ctx: &Arc<Context>, g: &impl GgufSource, il: usize, cfg: &Cfg, c: usize, dt: u32)
    -> Result<Option<StreamedExperts>, String>
{
    use ferric_tier::{Backing, FileBacking};
    let b = |s: &str| format!("blk.{il}.{s}");
    let (ne, eff, d) = (cfg.n_expert, cfg.expert_ff, cfg.n_embd);

    let (Some(gr), Some(ur), Some(dr)) = (g.tensor_file_range(&b("ffn_gate_exps.weight")),
                                          g.tensor_file_range(&b("ffn_up_exps.weight")),
                                          g.tensor_file_range(&b("ffn_down_exps.weight")))
    else { return Ok(None) };

    let rb = |(path, base, len): (std::path::PathBuf, u64, u64)| -> Result<RangeBacking, String> {
        Ok(RangeBacking { f: FileBacking::open(&path).map_err(|e| format!("{}: {e:?}", path.display()))?,
                          base, len })
    };
    let (g_per, u_per, d_per) = ((gr.2 / ne as u64) as usize, (ur.2 / ne as u64) as usize,
                                 (dr.2 / ne as u64) as usize);
    let gu_src = PairBacking { g: rb(gr)?, u: rb(ur)?, g_per, u_per };
    let dn_src = rb(dr)?;
    let (gu_per, dn_per) = (g_per + u_per, d_per);

    // Seed the slabs by reading the first C experts THROUGH the backings — C reads, not ne. The
    // contents are irrelevant (every slot is overwritten before use) but the allocation must be the
    // right shape, and reading them the same way the cache will proves the backings work before any
    // forward depends on them.
    let mut gu_seed = vec![0u8; c * gu_per];
    let mut dn_seed = vec![0u8; c * dn_per];
    for e in 0..c {
        gu_src.read_at((e * gu_per) as u64, &mut gu_seed[e * gu_per..(e + 1) * gu_per])
            .map_err(|x| format!("blk.{il} seed gate|up expert {e}: {x:?}"))?;
        dn_src.read_at((e * dn_per) as u64, &mut dn_seed[e * dn_per..(e + 1) * dn_per])
            .map_err(|x| format!("blk.{il} seed down expert {e}: {x:?}"))?;
    }

    let gate_up = Q4_KWeights::from_bytes(ctx, &gu_seed, c * 2 * eff, d);
    let down = if dt == 14 { DownSlab::Q6(Q6_KWeights::from_bytes(ctx, &dn_seed, c * d, eff)) }
               else { DownSlab::Q4(Q4_KWeights::from_bytes(ctx, &dn_seed, c * d, eff)) };
    // One cache per layer, so n_layers = 1 and every key uses layer 0.
    let cache = ferric_tier::ExpertCache::new(1, ne as u32, 1, c, cfg.n_expert_used)
        .map_err(|e| format!("blk.{il} streamed experts: {e:?}"))?;
    Ok(Some(StreamedExperts {
        gate_up, down,
        cache: std::sync::Mutex::new(cache),
        gu_src: Box::new(gu_src), dn_src: Box::new(dn_src),
        gu_bytes: gu_per, dn_bytes: dn_per, layer: 0, capacity: c,
        fetched: std::sync::atomic::AtomicU64::new(0),
        hits: std::sync::atomic::AtomicU64::new(0),
    }))
}

fn load_ffn(ctx: &Arc<Context>, g: &impl GgufSource, il: usize, cfg: &Cfg, rot: Option<&Rotations>) -> Result<Ffn, String> {
    let b = |s: &str| format!("blk.{il}.{s}");
    // Dense FFN: non-MoE models, and a MoE model's leading dense blocks (laguna: layer 0).
    if !cfg.is_moe() || il < cfg.n_dense_lead {
        return Ok(Ffn::Dense {
            gate_up: rproj(ctx, g, rot, &[&b("ffn_gate.weight"), &b("ffn_up.weight")])?,
            gate_out: g.tensor(&b("ffn_gate.weight")).ok_or("no ffn_gate")?.dims[1] as usize,
            down: rq(ctx, g, rot, &b("ffn_down.weight"), None)?,
        });
    }
    let (ne, eff, d) = (cfg.n_expert, cfg.expert_ff, cfg.n_embd);
    // Slice a stacked [inn, out, n_expert] tensor into one QMatrix per expert (expert = slowest dim →
    // each expert's [out, inn] plane is a contiguous byte range of len total/n_expert).
    let experts_of = |name: &str, out: usize, inn: usize| -> Result<Vec<QMatrix>, String> {
        let ty = g.tensor(name).ok_or_else(|| format!("no {name}"))?.ggml_type;
        let full = g.raw(name)?;
        let per = full.len() / ne;
        (0..ne).map(|e| {
            let s = &full[e * per..(e + 1) * per];
            if QMatrix::block_bytes(ty).is_some() { QMatrix::from_bytes(ctx, s, ty, out, inn) }
            else { Ok(QMatrix::from_dense(ctx, &ferric_gguf::deq_raw(s, out * inn, ty)?, out, inn)) }
        }).collect()
    };
    // Fuse each expert's gate|up slabs into one QMatrix [2·eff, d] (they share the input and, in every
    // real GGUF, the quant format); `swiglu(eff)` splits the fused output. Down stays per-expert.
    let (gt, ut) = (g.tensor(&b("ffn_gate_exps.weight")).ok_or("no gate_exps")?.ggml_type,
                    g.tensor(&b("ffn_up_exps.weight")).ok_or("no up_exps")?.ggml_type);
    if gt != ut { return Err(format!("blk.{il}: gate/up expert quants differ ({gt} vs {ut})")); }
    let dt = g.tensor(&b("ffn_down_exps.weight")).ok_or("no down_exps")?.ggml_type;

    // ⭐ STREAMED PATH IS CHOSEN BEFORE THE EAGER READS. `g.raw()` on an expert tensor materialises
    // every expert — the bulk of the checkpoint — so deciding to stream AFTER those calls would have
    // relocated the memory rather than saved it. That was the shape of the first version and it is
    // the difference between "runs a model larger than memory" and "holds it twice".
    // ⚠ `c` must exceed top_k (ExpertCache's own floor) and be under the expert count, or streaming
    // is impossible or pointless. Unset, 0, or out of range means fully resident.
    let streamed = match std::env::var("FERRIC_MOE_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(c) if c > cfg.n_expert_used && c < ne && gt == 12 && (dt == 14 || dt == 12) =>
            try_streamed(ctx, g, il, cfg, c, dt)?,
        _ => None,
    };
    // Fast path: pack ALL experts into one slab per projection for the batched selected-expert
    // kernels. gate|up interleaved per expert (matching swiglu_id's `base + o` / `base + eff + o`
    // addressing); the down tensor is already expert-major on disk — its raw bytes ARE the slab.
    #[cfg(not(target_arch = "wasm32"))]
    let filed = if streamed.is_none() { file_experts(ctx, g, il, ne, eff, d) } else { None };
    #[cfg(target_arch = "wasm32")]
    let filed: Option<Vec<Expert>> = None;
    let experts = match (streamed, filed) {
      (Some(st), _) => MoeExperts::Streamed(st),
      // The formats a slab would carry run as the slab does; the others as the per-expert path does.
      #[cfg(not(target_arch = "wasm32"))]
      (None, Some(es)) if (gt == 12 && (dt == 14 || dt == 12)) || (gt == 8 && dt == 8) => MoeExperts::File(es),
      (None, Some(es)) => MoeExperts::PerExpert(es),
      (None, None) => {
        // Eager reads live HERE and nowhere earlier: `raw()` on an expert tensor materialises every
        // expert, which is the bulk of the checkpoint.
        let g_full = g.raw(&b("ffn_gate_exps.weight"))?;
        let u_full = g.raw(&b("ffn_up_exps.weight"))?;
        let (g_per, u_per) = (g_full.len() / ne, u_full.len() / ne);
        if gt == 12 && (dt == 14 || dt == 12) {
        // Q4_K gate|up + Q6_K or Q4_K down (Q4_K_M alternates the down format per layer)
        let mut gu = Vec::with_capacity(g_full.len() + u_full.len());
        for e in 0..ne {
            gu.extend_from_slice(&g_full[e * g_per..(e + 1) * g_per]);
            gu.extend_from_slice(&u_full[e * u_per..(e + 1) * u_per]);
        }
        let d_full = g.raw(&b("ffn_down_exps.weight"))?;
        MoeExperts::Slab {
            gate_up: Q4_KWeights::from_bytes(ctx, &gu, ne * 2 * eff, d),
            down: if dt == 14 { DownSlab::Q6(Q6_KWeights::from_bytes(ctx, &d_full, ne * d, eff)) }
                  else { DownSlab::Q4(Q4_KWeights::from_bytes(ctx, &d_full, ne * d, eff)) },
        }
    } else if gt == 8 && dt == 8 {
        // All-Q8_0 experts (the MTP draft block): same slab layout, Q8_0 kernels.
        let mut gu = Vec::with_capacity(g_full.len() + u_full.len());
        for e in 0..ne {
            gu.extend_from_slice(&g_full[e * g_per..(e + 1) * g_per]);
            gu.extend_from_slice(&u_full[e * u_per..(e + 1) * u_per]);
        }
        let d_full = g.raw(&b("ffn_down_exps.weight"))?;
        MoeExperts::Slab8 {
            gate_up: Q8_0Weights::from_bytes(ctx, &gu, ne * 2 * eff, d),
            down: Q8_0Weights::from_bytes(ctx, &d_full, ne * d, eff),
        }
    } else {
        let down = experts_of(&b("ffn_down_exps.weight"), d, eff)?;
        MoeExperts::PerExpert(down.into_iter().enumerate().map(|(e, down)| {
            let mut bytes = Vec::with_capacity(g_per + u_per);
            bytes.extend_from_slice(&g_full[e * g_per..(e + 1) * g_per]);
            bytes.extend_from_slice(&u_full[e * u_per..(e + 1) * u_per]);
            let gate_up = if QMatrix::block_bytes(gt).is_some() { QMatrix::from_bytes(ctx, &bytes, gt, 2 * eff, d)? }
                else { QMatrix::from_dense(ctx, &ferric_gguf::deq_raw(&bytes, 2 * eff * d, gt)?, 2 * eff, d) };
            Ok(Expert { gate_up, down })
        }).collect::<Result<Vec<_>, String>>()?)
        }
      }
    };
    // Shared-expert gate (qwen35moe) and expert-selection bias (laguna) are arch-dependent extras —
    // presence-detected, like everything else.
    let sh_gate = if g.tensor(&b("ffn_gate_inp_shexp.weight")).is_some() {
        Some(f32t(ctx, g, &b("ffn_gate_inp_shexp.weight"), &[d])?)
    } else { None };
    let sel_bias = if g.tensor(&b("exp_probs_b.bias")).is_some() {
        Some(g.dequant(&b("exp_probs_b.bias"))?)
    } else { None };
    let gpu_bias = sel_bias.as_ref().map(|v| Tensor::from_vec(ctx, v, &[v.len()]));
    Ok(Ffn::Moe(MoeFfn {
        router: f32t(ctx, g, &b("ffn_gate_inp.weight"), &[ne, d])?,
        experts,
        // Presence, not the metadata width: `expert_shared_feed_forward_length` and the tensors
        // must agree, and the tensors are what the forward pass will actually read.
        shared: if g.tensor(&b("ffn_gate_shexp.weight")).is_some() {
            Some(Expert {
                gate_up: qm_cat(ctx, g, &[&b("ffn_gate_shexp.weight"), &b("ffn_up_shexp.weight")])?,
                down: qm(ctx, g, &b("ffn_down_shexp.weight"))?,
            })
        } else if cfg.shared_ff != 0 {
            return Err(format!("blk.{il}: expert_shared_feed_forward_length is {} but there are no \
                                ffn_*_shexp tensors", cfg.shared_ff));
        } else { None },
        sh_gate,
        n_used: cfg.n_expert_used,
        sigmoid: cfg.gating_sigmoid,
        sel_bias,
        gpu_bias,
        scale: cfg.expert_scale,
    }))
}


/// **Routing observability** — an opt-in tap on the MoE router's top-k selection.
///
/// Colibri and FreeToken both build their expert-streaming policies on routing statistics, and
/// neither exposes the routing itself. Without it "routing is N% predictable" is a number you can
/// only quote; with it, it is a number you can check on your own checkpoint. That is the whole
/// reason this exists.
///
/// ⚠ **It records the TENSOR, not its contents — for COST, not correctness.**
///
/// ⛔ This comment first said a `to_vec()` here "would read a buffer whose writes have not been
/// submitted". **That is wrong**, and it was committed. `readback` flushes any open batch as its
/// first act (`lib.rs`: "A read must see all prior compute, so flush any open batch first"), so a
/// mid-batch readback is CORRECT. What it costs is the batching: `flush_batch` `take()`s the
/// pending segments, so the enclosing closure runs unbatched for its remainder — forfeiting the
/// per-layer batching that removed ~38 ms/token.
///
/// The design is unchanged and still right; only the reason is. `Tensor` is `Clone` over an
/// `Arc<wgpu::Buffer>`, so recording costs a refcount bump, and the caller reads back after the
/// forward where the sync is off the hot path. `FERRIC_LAYER_SUMS` sits outside the batch for the
/// same reason.
///
/// ⭐ The correction matters beyond this hook: it means expert STREAMING can read routing from
/// inside `moe_ffn` and pay a flush, rather than needing `forward_cached` restructured around it.
/// A wrongly-asserted correctness hazard was about to buy an invasive rewrite.
///
/// Layout of each recorded row is `moe_topk`'s: `[w_0..w_{k-1} | idx_0..idx_{k-1}]`, `[T, 2k]`,
/// indices stored as f32 and exact for `n_expert <= 2^24`. So the ids are the SECOND half of a row.
///
/// ⚠ Entries are appended in call order, one per MoE-layer invocation. Not every layer is MoE, so
/// position is NOT the layer index — the caller reconstructs it from its own list of MoE layers.
pub mod route_trace {
    use ferric_tensor::Tensor;
    #[cfg(not(target_arch = "wasm32"))]
    use std::sync::{Mutex, OnceLock};

    // ⚠ Native only. A wgpu `Buffer` on the web backend is `Rc<RefCell<..>>`-based and therefore
    // neither Send nor Sync, so a `static Mutex<Vec<Tensor>>` cannot exist there. The browser has no
    // env var to enable this with either — `enabled()` is false — so the trace is a native
    // diagnostic by construction, not a feature the browser is missing.
    #[cfg(not(target_arch = "wasm32"))]
    static SINK: OnceLock<Mutex<Vec<Tensor>>> = OnceLock::new();
    #[cfg(not(target_arch = "wasm32"))]
    fn sink() -> &'static Mutex<Vec<Tensor>> { SINK.get_or_init(|| Mutex::new(Vec::new())) }

    /// Gated on `FERRIC_ROUTE_TRACE`, so the traced and untraced paths differ by one env read.
    pub fn enabled() -> bool { std::env::var("FERRIC_ROUTE_TRACE").is_ok() }

    /// Record one MoE layer's `[T, 2k]` selection tensor. Cheap: an `Arc` clone.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn record(t: Tensor) { if let Ok(mut g) = sink().lock() { g.push(t) } }
    #[cfg(target_arch = "wasm32")]
    pub fn record(_t: Tensor) {}

    /// Drain everything recorded so far, in call order.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn take() -> Vec<Tensor> {
        sink().lock().map(|mut g| std::mem::take(&mut *g)).unwrap_or_default()
    }
    #[cfg(target_arch = "wasm32")]
    pub fn take() -> Vec<Tensor> { Vec::new() }
}

impl Qwen35 {
    /// Bytes one sequence's state may take once it has been fed `n` tokens, at f32 (`FERRIC_KVQ` takes
    /// less). `examples/fit_state.rs` holds this against what a real sequence is charged.
    pub fn state_bytes(&self, n: usize) -> u64 {
        let c = &self.cfg;
        let kv = c.n_head_kv * c.head_dim * 2 * n;
        let layers: usize = self.layers.iter().map(|l| match &l.mixer {
            Mixer::Gdn(w) => c.n_v_heads * c.head_v_dim() * c.head_k_dim + (c.conv_kernel - 1) * w.qkv_out,
            Mixer::Attn(_) | Mixer::Lag(_) => kv,
        }).sum();
        ((layers + if self.mtp.is_some() { kv } else { 0 }) * 4) as u64
    }

    pub fn load(ctx: &Arc<Context>, g: &impl GgufSource) -> Result<Qwen35, String> {
        let mut cfg = Cfg::from_gguf(g)?;
        // Debug aid: FERRIC_MAX_LAYERS=N truncates the model (e.g. to isolate GPU-resource-limit issues).
        if let Ok(n) = std::env::var("FERRIC_MAX_LAYERS") { if let Ok(n) = n.parse::<usize>() { cfg.n_layer = cfg.n_layer.min(n); } }
        let conv_dim = cfg.key_dim() * 2 + cfg.d_inner;

        // PrismML Bonsai 2: validate the Hadamard contract and refuse what this runtime does not
        // transform BEFORE unlocking the reader (`ferric_gguf::prism::PrismLock`).
        let rot = Rotations::from_gguf(ctx, g)?;
        if let Some(r) = &rot {
            if cfg.is_moe() || cfg.arch == "laguna" || cfg.arch != "qwen35" {
                return Err(format!("{}: PrismML Hadamard-folded weights are implemented for the dense qwen35 \
                                    runtime only (not MoE experts, not laguna); refusing", cfg.arch));
            }
            if !g.unlock_prism_hadamard() {
                return Err("this GGUF source cannot unlock PrismML Hadamard-folded tensors".into());
            }
            eprintln!("prism.hadamard v{}: {} folded weight(s) + {} latent table(s), block {}, {} sign width(s){}",
                      r.contract.version, r.contract.folded.len(), r.contract.inverse.len(), r.contract.block_size,
                      r.contract.signs.len(), if r.contract.gdn_v_grouped { ", GDN out in grouped V order" } else { "" });
        }
        let rref = rot.as_ref();

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            layers.push(Self::load_layer(ctx, g, il, &cfg, conv_dim, rref)?);
            // MoE layers allocate ~500 buffers (~300 MB) each; flush per layer so pending buffer
            // initializations commit — past ~10 GB un-flushed, Metal silently zeroes later buffers.
            // A dense model needs it too: until then every upload copy stays in memory beside its weight.
            ctx.flush();
        }

        // The MTP ("nextn") draft block: a standard attn+FFN layer stored after the main layers, plus
        // the eh_proj/enorm/hnorm glue and its own pre-head norm. Loaded for speculative decoding;
        // it shares the main embedding and LM head.
        let mtp = if cfg.n_nextn > 0 {
            let il = cfg.n_layer + cfg.n_nextn - 1; // draft block index (40 for qwen35moe)
            let b = |s: &str| format!("blk.{il}.{s}");
            if g.tensor(&b("nextn.eh_proj.weight")).is_some() {
                let m = Mtp {
                    eh_proj: qm(ctx, g, &b("nextn.eh_proj.weight"))?,
                    enorm: f32t(ctx, g, &b("nextn.enorm.weight"), &[cfg.n_embd])?,
                    hnorm: f32t(ctx, g, &b("nextn.hnorm.weight"), &[cfg.n_embd])?,
                    head_norm: f32t(ctx, g, &b("nextn.shared_head_norm.weight"), &[cfg.n_embd])?,
                    layer: Self::load_layer(ctx, g, il, &cfg, conv_dim, rref)?,
                };
                if cfg.is_moe() { ctx.flush(); }
                Some(m)
            } else { None }
        } else { None };

        // Tied head: if `output.weight` is absent the embeddings double as the LM head.
        let head = if g.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
        let emb = g.tensor("token_embd.weight").ok_or("no token_embd")?;
        let emb_type = emb.ggml_type;
        let tok_embd = crate::toktable::TokTable::load(g, "token_embd.weight")?;
        let emb_row_bytes = tok_embd.len() / cfg.n_vocab;
        let lm_head = rq(ctx, g, rref, head, None)?;
        // The fork's graph check, at load: every folded weight went through a transform-applying site.
        if let Some(r) = &rot { r.verify_all_claimed()?; }
        Ok(Qwen35 {
            tok_embd, emb_type, emb_row_bytes,
            out_norm: f32t(ctx, g, "output_norm.weight", &[cfg.n_embd])?,
            lm_head,
            cfg, ctx: ctx.clone(), layers, mtp, rot: rot.map(Arc::new),
        })
    }

    /// One transformer block's weights (mixer feature-detected from tensor presence) — shared by the
    /// main-layer loop and the MTP draft block, which is a standard block plus glue tensors.
    fn load_layer(ctx: &Arc<Context>, g: &impl GgufSource, il: usize, cfg: &Cfg, conv_dim: usize,
                  rot: Option<&Rotations>) -> Result<Layer, String> {
        {
            let b = |s: &str| format!("blk.{il}.{s}");
            // Feature-detect the mixer from tensor presence, not the interval formula: qwen35moe makes
            // the FINAL layer full-attention regardless of `full_attention_interval` (41 layers ⇒ blk.40
            // is ATTN even though (40+1)%4≠0), and presence is always ground truth.
            let mixer = if cfg.arch == "laguna" {
                // laguna: full attention (48 heads, YaRN θ) at il%4==0, sliding-512 (64 heads, plain
                // θ_swa) elsewhere — the per-layer head_count array encodes the same pattern.
                let full = il % cfg.full_attention_interval == 0;
                let (base, n_rot) = if full { (cfg.rope_base, cfg.n_rot) } else { (cfg.freq_base_swa, cfg.n_rot_swa) };
                let yarn = if full && cfg.yarn_factor > 0.0 {
                    let scale = yarn_freq_scale(n_rot, base, cfg.yarn_factor, cfg.yarn_orig, cfg.yarn_beta_fast, cfg.yarn_beta_slow);
                    let mscale = cfg.yarn_attn_factor * (1.0 + 0.1 * cfg.yarn_factor.ln());
                    Some((Tensor::from_vec(ctx, &scale, &[n_rot / 2]), mscale))
                } else { None };
                Mixer::Lag(LagAttnW {
                    q: qm(ctx, g, &b("attn_q.weight"))?,
                    k: qm(ctx, g, &b("attn_k.weight"))?,
                    v: qm(ctx, g, &b("attn_v.weight"))?,
                    o: qm(ctx, g, &b("attn_output.weight"))?,
                    gate: qm(ctx, g, &b("attn_gate.weight"))?,
                    q_norm: f32t(ctx, g, &b("attn_q_norm.weight"), &[cfg.head_dim])?,
                    k_norm: f32t(ctx, g, &b("attn_k_norm.weight"), &[cfg.head_dim])?,
                    n_head: cfg.n_head_arr[il],
                    window: if full { 0 } else { cfg.sliding_window },
                    base, n_rot, yarn,
                })
            } else if g.tensor(&b("ssm_out.weight")).is_some() {
                let (qkvz, ab) = (&[b("attn_qkv.weight"), b("attn_gate.weight")], &[b("ssm_alpha.weight"), b("ssm_beta.weight")]);
                let all4: Vec<&str> = qkvz.iter().chain(ab.iter()).map(|s| s.as_str()).collect();
                // One fused matmul unless a Hadamard contract makes qkv|z and alpha|beta read different
                // activations (see `GdnW::ab`).
                let split = rot.is_some_and(|r| all4.iter().any(|n| r.contract.is_folded(n)));
                let (in_proj, ab) = if split {
                    (rproj(ctx, g, rot, &all4[..2])?, Some(rproj(ctx, g, rot, &all4[2..])?))
                } else {
                    (rproj(ctx, g, rot, &all4)?, None)
                };
                // ssm_out under `gdn_v_grouped`: the fold was computed in the training (GROUPED) V-head
                // order while this runtime's activation is TILED (the converter permuted everything
                // else), so the transform gathers tiled→grouped first — the fork's perm_hd/nk/rep.
                let out_perm = rot.filter(|r| r.contract.gdn_v_grouped && r.contract.is_folded(&b("ssm_out.weight")))
                    .map(|_| (cfg.head_v_dim(), cfg.n_k_heads, cfg.n_v_heads / cfg.n_k_heads.max(1)));
                if let Some((hd, nk, rep)) = out_perm {
                    if nk == 0 || cfg.n_v_heads % nk != 0 || hd * nk * rep != cfg.d_inner {
                        return Err(format!("prism.hadamard: bad GDN head geometry for blk.{il}.ssm_out"));
                    }
                }
                Mixer::Gdn(GdnW {
                    in_proj, ab,
                    qkv_out: g.tensor(&b("attn_qkv.weight")).ok_or("no attn_qkv")?.dims[1] as usize,
                    z_out: g.tensor(&b("attn_gate.weight")).ok_or("no attn_gate")?.dims[1] as usize,
                    ba_out: g.tensor(&b("ssm_alpha.weight")).ok_or("no ssm_alpha")?.dims[1] as usize,
                    conv1d: f32t(ctx, g, &b("ssm_conv1d.weight"), &[conv_dim, cfg.conv_kernel])?,
                    dt_bias: f32t(ctx, g, &b("ssm_dt.bias"), &[cfg.n_v_heads])?,
                    a: f32t(ctx, g, &b("ssm_a"), &[cfg.n_v_heads])?,
                    norm: f32t(ctx, g, &b("ssm_norm.weight"), &[cfg.head_v_dim()])?,
                    out: rq(ctx, g, rot, &b("ssm_out.weight"), out_perm)?,
                })
            } else {
                Mixer::Attn(AttnW {
                    wqkv: rproj(ctx, g, rot, &[&b("attn_q.weight"), &b("attn_k.weight"), &b("attn_v.weight")])?,
                    q_out: g.tensor(&b("attn_q.weight")).ok_or("no attn_q")?.dims[1] as usize,
                    kv_out: g.tensor(&b("attn_k.weight")).ok_or("no attn_k")?.dims[1] as usize,
                    wo: rq(ctx, g, rot, &b("attn_output.weight"), None)?,
                    q_norm: f32t(ctx, g, &b("attn_q_norm.weight"), &[cfg.head_dim])?,
                    k_norm: f32t(ctx, g, &b("attn_k_norm.weight"), &[cfg.head_dim])?,
                })
            };
            // The pre-FFN norm on the residual: qwen35 names it `post_attention_norm`, laguna `ffn_norm`
            // — same role, same placement.
            let pn = if g.tensor(&b("post_attention_norm.weight")).is_some() { b("post_attention_norm.weight") } else { b("ffn_norm.weight") };
            Ok(Layer {
                attn_norm: f32t(ctx, g, &b("attn_norm.weight"), &[cfg.n_embd])?,
                post_norm: f32t(ctx, g, &pn, &[cfg.n_embd])?,
                ffn: load_ffn(ctx, g, il, cfg, rot)?,
                mixer,
            })
        }
    }

    /// Dequantize just the rows the prompt touches, straight out of the packed blocks — for whatever
    /// quant the token-embedding tensor is stored in (Q2_0 for Bonsai, Q4_K for Qwen3.6-27B, …).
    pub fn embed(&self, tokens: &[u32]) -> Tensor {
        let d = self.cfg.n_embd;
        let rb = self.emb_row_bytes;
        if std::env::var("FERRIC_EMB_DEBUG").is_ok() {
            eprintln!("embed dbg: d={d} rb={rb} emb_type={} tok_embd_len={} n_vocab={} len/nv={}",
                self.emb_type, self.tok_embd.len(), self.cfg.n_vocab, self.tok_embd.len() / self.cfg.n_vocab);
        }
        let mut v = Vec::with_capacity(tokens.len() * d);
        for &t in tokens {
            let off = t as usize * rb;
            v.extend(ferric_gguf::deq_raw(&self.tok_embd[off..off + rb], d, self.emb_type).expect("embed row"));
        }
        // A Hadamard-latent table stores rotated rows: restore the primal basis, h = s ⊙ (H z).
        if let Some(r) = &self.rot { r.inverse_rows("token_embd.weight", &mut v, d).expect("embedding inverse"); }
        if std::env::var("FERRIC_EMB_DEBUG").is_ok() {
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            eprintln!("embed dbg: cpu-side v norm={norm:.4} first3={:?}", &v[..3.min(v.len())]);
        }
        Tensor::from_vec(&self.ctx, &v, &[tokens.len(), d])
    }

    /// Rotate only the first `n_rot` of each head's dims, passing the rest through untouched.
    fn rope_partial(&self, x: &Tensor, n_heads: usize, offset: usize) -> Tensor {
        let (t, hd, n_rot) = (x.shape[0], self.cfg.head_dim, self.cfg.n_rot);
        let x3 = x.reshape(&[t, n_heads, hd]);
        let r_in = x3.narrow(2, 0, n_rot).contiguous().reshape(&[t, n_heads * n_rot]);
        // `FERRIC_ROPE_NORM` forces the WRONG (interleaved) pairing, exactly as it does in the dense
        // runtime — the negative control `scripts/lm_conformance.sh` needs. Without it this runtime
        // ignored the flag, the control measured 1x, and the gate could not show it would see a
        // rotary error on the one architecture whose rotary is partial.
        let rot = if std::env::var("FERRIC_ROPE_NORM").is_ok() {
            let pos: Vec<u32> = (offset as u32..(offset + t) as u32).collect();
            r_in.rope_at_ex(n_heads, n_rot, self.cfg.rope_base, &pos, None, true)
        } else {
            r_in.rope(n_heads, n_rot, self.cfg.rope_base, offset)
        }.reshape(&[t, n_heads, n_rot]);
        rot.cat(&x3.narrow(2, n_rot, hd - n_rot), 2).reshape(&[t, n_heads * hd])
    }

    fn attn(&self, h: &Tensor, w: &AttnW, cache: &mut Option<LayerCache>, offset: usize, fmt: Option<KvqFmt>) -> Tensor {
        let (t, hd, nh) = (h.shape[0], self.cfg.head_dim, self.cfg.n_head);
        let nkv = self.cfg.n_head_kv;
        // One fused matmul emits [q_and_gate | k | v]; split it back out.
        // ⚠ THE GATE IS NOT UNIVERSAL. qwen35 and laguna pack a per-head sigmoid gate alongside q, so
        // `attn_q` is `nh · 2·hd` wide; qwen3moe ships plain GQA at `nh · hd`. This reshape was
        // unconditionally `hd * 2` and refused Qwen3-Coder-30B-A3B — the most-downloaded GGUF on the
        // platform — with "reshape changes numel: 40960 vs 20480", a factor of exactly two.
        //
        // Detected from the tensor WIDTH, not the arch name, like every other optional feature in
        // this loader (`ssm_out` → GDN, `ffn_gate_exps` → MoE, `ffn_gate_shexp` → shared expert).
        let gated = w.q_out == nh * hd * 2;
        debug_assert!(gated || w.q_out == nh * hd,
                      "attn_q is {} wide: neither nh·hd ({}) nor nh·2hd ({})", w.q_out, nh * hd, nh * hd * 2);
        let qkv = w.wqkv.matmul(h);
        let qf = qkv.narrow(1, 0, w.q_out).reshape(&[t, nh, if gated { hd * 2 } else { hd }]);
        let q = qf.narrow(2, 0, hd).rmsnorm(&w.q_norm, self.cfg.eps).reshape(&[t, nh * hd]);
        let gate = if gated { Some(qf.narrow(2, hd, hd).contiguous().reshape(&[t, nh * hd])) } else { None };

        let k = qkv.narrow(1, w.q_out, w.kv_out).reshape(&[t, nkv, hd]).rmsnorm(&w.k_norm, self.cfg.eps).reshape(&[t, nkv * hd]);
        let v = qkv.narrow(1, w.q_out + w.kv_out, w.kv_out).contiguous();

        let q = self.rope_partial(&q, nh, offset);
        let k = self.rope_partial(&k, nkv, offset);

        // Append this step's K/V to the history, then attend over all of it.
        // `store_q` carries the quantized caches back out of the match so they can be put back below;
        // the f32 arm keeps the old behaviour of storing the concatenated tensors.
        let mut store_q: Option<(QKvCache, QKvCache)> = None;
        let (kc, vc) = match cache.take() {
            Some(LayerCache::Attn { k: pk, v: pv }) => (pk.cat(&k, 0), pv.cat(&v, 0)),
            Some(LayerCache::AttnQ { k: mut qk, v: mut qv }) => {
                qk.append(&self.ctx, &k);
                qv.append(&self.ctx, &v);
                let d = (qk.dequantize(&self.ctx), qv.dequantize(&self.ctx));
                store_q = Some((qk, qv));
                d
            }
            // First token of a quantized run: build the store, then take the same path.
            None if fmt.is_some() => {
                let f = fmt.expect("checked");
                let (mut qk, mut qv) = (QKvCache::new(f), QKvCache::new(f));
                qk.append(&self.ctx, &k);
                qv.append(&self.ctx, &v);
                let d = (qk.dequantize(&self.ctx), qv.dequantize(&self.ctx));
                store_q = Some((qk, qv));
                d
            }
            _ => (k, v),
        };
        let s = kc.shape[0];
        let noflash = std::env::var("FERRIC_NOFLASH").is_ok();
        let o = if t == 1 {
            nn::decode_attention(&q, &kc, &vc, nh, nkv, 0.0)
        } else if t == s && s <= 65535 && hd <= 128 && !noflash {
            // Prefill: q and the history are the same span. Flash streams keys in chunks with
            // online softmax — O(hd) memory, any T, same math as the composed causal path.
            q.flash_attention_prefill(&kc, &vc, nh, nkv, hd)
        } else if t == s {
            nn::causal_attention(&q, &kc, &vc, nh, nkv, 0.0)
        } else {
            // t new queries against a longer cache — the speculative-verify shape.
            nn::causal_attention_kv(&q, &kc, &vc, nh, nkv, 0.0)
        };
        *cache = match store_q {
            Some((qk, qv)) => Some(LayerCache::AttnQ { k: qk, v: qv }),
            None => Some(LayerCache::Attn { k: kc, v: vc }),
        };
        // Ungated (qwen3moe): straight to wo. A ones-multiply would cost a dispatch to do nothing.
        w.wo.mm(&match &gate { Some(g) => o.mul(&g.sigmoid()), None => o })
    }

    fn gdn(&self, h: &Tensor, w: &GdnW, cache: &mut Option<LayerCache>) -> Tensor {
        let c = &self.cfg;
        let (t, nk, nv) = (h.shape[0], c.n_k_heads, c.n_v_heads);
        let (dk, dv, kd) = (c.head_k_dim, c.head_v_dim(), c.key_dim());

        // One fused matmul emits [qkv | z | alpha | beta]; the three fused prep kernels read their
        // slices straight out of it — no narrows/copies. The conv is causal and depthwise over the
        // fused q|k|v block, looking back conv_kernel-1 steps: the carried tail (zeros at the start
        // of a sequence — exactly the standalone conv's causal zero-padding) is prepended virtually
        // inside the kernel, which also emits the next tail and the (conv'd, silu'd) V block.
        let proj = w.project(h);
        let (qo, zo) = (w.qkv_out, w.z_out);
        let pad = c.conv_kernel - 1;
        let (prev_conv, prev_state) = match cache.take() {
            Some(LayerCache::Gdn { state, conv }) => (conv, Some(state)),
            _ => (Tensor::zeros(&self.ctx, &[pad, qo]), None),
        };
        // 3 dispatches replace the ~15 small ops (cat/conv/narrow/silu/l2norm/tile/softplus/
        // sigmoid/cat) that dominated hybrid decode:
        //   gdn_conv — silu(depthwise conv) + carried tail + V slice
        //   gdn_gate — g = ssm_a·softplus(alpha+dt_bias), β = sigmoid(beta), packed [T, nv, 2]
        //   gdn_qk   — per-head l2norm, 1/√dk folded into q (Cfg::q_scale), tiled across v heads (head % nk)
        let (conv, conv_tail, v) = nn::gdn_conv(&proj, &prev_conv, &w.conv1d, qo, c.conv_kernel, c.d_inner, 2 * kd);
        let gb = nn::gdn_gate(&proj, &w.dt_bias, &w.a, nv, qo + zo);
        let (q, k) = nn::gdn_qk(&conv, nk, dk, nv / nk, qo, c.q_scale(), c.eps);
        // `FERRIC_Q35_HEADMAP=grouped` is the negative control for the head mapping: value head h reads
        // key head h / r (GROUPED, the HF weights' order) instead of h % nk (TILED — what the converter
        // reorders the V heads into, and what `gdn_qk` builds). Only a checkpoint with more value heads
        // than key heads can tell the two apart; Qwen3.5-0.8B (nv = nk) never could.
        let (q, k) = if nv != nk && std::env::var("FERRIC_Q35_HEADMAP").as_deref() == Ok("grouped") {
            let r = nv / nk;
            let regroup = |x: &Tensor| {
                let x = x.reshape(&[t, nv, dk]);
                (1..nv).fold(x.narrow(1, 0, 1).contiguous(), |acc, h| acc.cat(&x.narrow(1, h / r, 1).contiguous(), 1))
            };
            (regroup(&q), regroup(&k))
        } else { (q, k) };
        let v = v.reshape(&[t, nv, dv]);

        let (o, state) = q.gated_delta_rule_stateful(&k, &v, &gb, nv, dk, dv, prev_state.as_ref());
        *cache = Some(LayerCache::Gdn { state, conv: conv_tail });

        // gated RMSNorm over head_v_dim gated by silu(z) — fused, z read in place from the in_proj
        w.out.mm(&nn::gdn_post(&o, &proj, &w.norm, qo, c.eps))
    }

    /// Laguna attention: GQA with QK-norm, per-layer rope (plain or YaRN-scaled, partial rotary), a
    /// sliding-window mask on 3 of every 4 layers, and a per-head softplus gate on the output.
    fn lag_attn(&self, h: &Tensor, w: &LagAttnW, cache: &mut Option<LayerCache>, offset: usize, fmt: Option<KvqFmt>) -> Tensor {
        let (t, hd) = (h.shape[0], self.cfg.head_dim);
        let (nh, nkv) = (w.n_head, self.cfg.n_head_kv);
        let q = h.matmul_q(&w.q).reshape(&[t, nh, hd]).rmsnorm(&w.q_norm, self.cfg.eps).reshape(&[t, nh * hd]);
        let k = h.matmul_q(&w.k).reshape(&[t, nkv, hd]).rmsnorm(&w.k_norm, self.cfg.eps).reshape(&[t, nkv * hd]);
        let v = h.matmul_q(&w.v).contiguous();
        let q = self.lag_rope(&q, nh, offset, w);
        let k = self.lag_rope(&k, nkv, offset, w);
        // `store_q` carries the quantized caches back out of the match so they can be put back below;
        // the f32 arm keeps the old behaviour of storing the concatenated tensors.
        let mut store_q: Option<(QKvCache, QKvCache)> = None;
        let (kc, vc) = match cache.take() {
            Some(LayerCache::Attn { k: pk, v: pv }) => (pk.cat(&k, 0), pv.cat(&v, 0)),
            Some(LayerCache::AttnQ { k: mut qk, v: mut qv }) => {
                qk.append(&self.ctx, &k);
                qv.append(&self.ctx, &v);
                let d = (qk.dequantize(&self.ctx), qv.dequantize(&self.ctx));
                store_q = Some((qk, qv));
                d
            }
            // First token of a quantized run: build the store, then take the same path.
            None if fmt.is_some() => {
                let f = fmt.expect("checked");
                let (mut qk, mut qv) = (QKvCache::new(f), QKvCache::new(f));
                qk.append(&self.ctx, &k);
                qv.append(&self.ctx, &v);
                let d = (qk.dequantize(&self.ctx), qv.dequantize(&self.ctx));
                store_q = Some((qk, qv));
                d
            }
            _ => (k, v),
        };
        let s = kc.shape[0];
        let o = if w.window > 0 {
            if t == 1 { nn::decode_attention_win(&q, &kc, &vc, nh, nkv, w.window, 0.0) }
            else { nn::causal_attention_win(&q, &kc, &vc, nh, nkv, w.window, 0.0) }
        } else if t == 1 {
            nn::decode_attention(&q, &kc, &vc, nh, nkv, 0.0)
        } else if t == s && s <= 65535 && hd <= 128 {
            q.flash_attention_prefill(&kc, &vc, nh, nkv, hd)
        } else {
            nn::causal_attention(&q, &kc, &vc, nh, nkv, 0.0)
        };
        *cache = match store_q {
            Some((qk, qv)) => Some(LayerCache::AttnQ { k: qk, v: qv }),
            None => Some(LayerCache::Attn { k: kc, v: vc }),
        };
        // per-head softplus output gate, broadcast over head_dim
        let gate = h.matmul_q(&w.gate).softplus();  // [t, nh]
        let o = o.reshape(&[t, nh, hd]).mul(&gate.reshape(&[t, nh, 1]).broadcast_to(&[t, nh, hd])).reshape(&[t, nh * hd]);
        o.matmul_q(&w.o)
    }

    /// Per-layer partial rope with optional YaRN: rotate the first `n_rot` dims of each head with this
    /// layer's θ (frequency-scaled + mscale'd when YaRN is on), pass the rest through.
    fn lag_rope(&self, x: &Tensor, n_heads: usize, offset: usize, w: &LagAttnW) -> Tensor {
        let (t, hd, n_rot) = (x.shape[0], self.cfg.head_dim, w.n_rot);
        let rope1 = |r: &Tensor| -> Tensor {
            match &w.yarn {
                Some((fs, ms)) => {
                    let rot = r.rope_scaled(fs, n_heads, n_rot, w.base, offset);
                    rot.mul(&Tensor::from_vec(&self.ctx, &[*ms], &[1, 1]).broadcast_to(&[t, n_heads * n_rot]))
                }
                None => r.rope(n_heads, n_rot, w.base, offset),
            }
        };
        if n_rot == hd { return rope1(x); }
        let x3 = x.reshape(&[t, n_heads, hd]);
        let rot = rope1(&x3.narrow(2, 0, n_rot).contiguous().reshape(&[t, n_heads * n_rot])).reshape(&[t, n_heads, n_rot]);
        rot.cat(&x3.narrow(2, n_rot, hd - n_rot), 2).reshape(&[t, n_heads * hd])
    }

    fn ffn(&self, h: &Tensor, l: &Layer) -> Tensor {
        match &l.ffn {
            // gate_up matmul → fused SwiGLU (silu(gate)·up in one kernel) → down projection.
            Ffn::Dense { gate_up, gate_out, down } => down.mm(&gate_up.gate_up_swiglu(h, *gate_out)),
            Ffn::Moe(m) => self.moe_ffn(h, m),
        }
    }

    /// One SwiGLU expert: `down(swiglu(gate_up(x)))` — `ff` is the split point of the fused gate|up output.
    fn expert(&self, h: &Tensor, e: &Expert, ff: usize) -> Tensor {
        h.matmul_q(&e.gate_up).swiglu(ff).matmul_q(&e.down)
    }

    /// Mixture-of-experts FFN (each token routes independently): softmax the router logits over all
    /// experts, take the top-k, renormalize their weights (Qwen's norm_topk_prob), run only those k
    /// experts, and add the always-on shared expert scaled by `sigmoid(x·sh_gate)`.
    fn moe_ffn(&self, h: &Tensor, m: &MoeFfn) -> Tensor {
        m.forward(&self.ctx, h, MoeDims { d: self.cfg.n_embd,
                                          expert_ff: self.cfg.expert_ff,
                                          shared_ff: self.cfg.shared_ff })
    }

    /// Prefill forward over `tokens` → logits [T, n_vocab]. Stateless (allocates a throwaway cache).
    pub fn forward(&self, tokens: &[u32]) -> Tensor {
        self.forward_upto(tokens, self.cfg.n_layer)
    }

    /// Forward through the first `n` layers (then final norm + head) — `n < n_layer` is how the
    /// per-layer comparison against llama.cpp is done.
    pub fn forward_upto(&self, tokens: &[u32], n: usize) -> Tensor {
        let mut cache = Cache::new(&self.cfg);
        self.forward_cached(tokens, &mut cache, n)
    }

    /// Feed `tokens` through the model, carrying every layer's state in `cache`. Call it once with
    /// the prompt, then once per generated token — the incremental result is identical to
    /// re-running the whole prefix, because both the attention K/V and the gated-delta-net
    /// recurrence resume exactly where they left off.
    pub fn forward_cached(&self, tokens: &[u32], cache: &mut Cache, n: usize) -> Tensor {
        ferric_tensor::pass(&self.ctx, || self.forward_cached_in_pass(tokens, cache, n))
    }
    /// Logits `[1, n_vocab]` of the last of `tokens`, the only row a generation step reads. On Metal every row goes through the
    /// head as it always did there: how many rows a multiply has chooses its kernel, and so its last bits.
    pub fn forward_cached_last(&self, tokens: &[u32], cache: &mut Cache, n: usize) -> Tensor {
        if tokens.len() > 1 && !ferric_tensor::as_measured_on_metal(&self.ctx) { return self.forward_spec_k(tokens, cache, n, 1).0; }
        self.forward_cached(tokens, cache, n).narrow(0, tokens.len() - 1, 1).contiguous()
    }
    fn forward_cached_in_pass(&self, tokens: &[u32], cache: &mut Cache, n: usize) -> Tensor {
        // Batch each layer's ~10 dispatches into one submission — cutting ~640 submits/token to
        // ~70 and removing most of the per-op encoder+submit overhead (measured ~38 ms/token).
        // Batching is *per layer*, not whole-forward: one command buffer must retain every bind
        // group it records until submit, and holding all 640 across 64 layers exhausts the driver's
        // per-submission resource budget. Ops still run in issue order, so the result is identical.
        use ferric_tensor::{batch, prof};
        let mut x = self.embed(tokens);
        prof(&self.ctx, "embed");
        let pos = cache.pos;
        // FERRIC_PROFILE splits each layer into per-category submissions so the sync'd timer can
        // attribute time (mixer vs ffn); otherwise the whole layer is one batch (fewer submits).
        let profiling = std::env::var("FERRIC_PROFILE").is_ok();
        for (il, l) in self.layers.iter().enumerate().take(n) {
            // Read the format BEFORE borrowing the layer slot mutably: `fmt` is Copy, `lc` is not.
            let fmt = cache.fmt;
            let lc = &mut cache.layers[il];
            let xin = &x;
            if profiling {
                // One submit per category (mixer, then ffn) so the sync'd timer attributes GPU work,
                // not op count. Eager-per-op would over-charge whichever region has the most small
                // dispatches; per-category batching keeps the split honest.
                let is_attn = matches!(l.mixer, Mixer::Attn(_));
                let y = batch(&self.ctx, || {
                    let h = xin.rmsnorm(&l.attn_norm, self.cfg.eps);
                    match &l.mixer { Mixer::Attn(w) => self.attn(&h, w, lc, pos, fmt), Mixer::Gdn(w) => self.gdn(&h, w, lc), Mixer::Lag(w) => self.lag_attn(&h, w, lc, pos, fmt) }
                });
                prof(&self.ctx, if is_attn { "attn" } else { "gdn" });
                let xy = xin.add(&y);
                x = batch(&self.ctx, || self.ffn(&xy.rmsnorm(&l.post_norm, self.cfg.eps), l).add(&xy));
                prof(&self.ctx, "ffn");
            } else {
                x = batch(&self.ctx, || {
                    let h = xin.rmsnorm(&l.attn_norm, self.cfg.eps);
                    let y = match &l.mixer {
                        Mixer::Attn(w) => self.attn(&h, w, lc, pos, fmt),
                        Mixer::Gdn(w) => self.gdn(&h, w, lc),
                        Mixer::Lag(w) => self.lag_attn(&h, w, lc, pos, fmt),
                    };
                    // Fuse the post-mixer residual add with the pre-FFN norm (one dispatch, two
                    // outputs: the residual `xy` and its norm) — saves a dispatch every layer.
                    let (xy, ffn_in) = xin.add_rmsnorm(&y, &l.post_norm, self.cfg.eps);
                    self.ffn(&ffn_in, l).add(&xy)
                });
            }
            if std::env::var("FERRIC_LAYER_SUMS").is_ok() {
                let v = pollster::block_on(x.to_vec());
                let d = self.cfg.n_embd;
                let lr = &v[(v.len() / d - 1) * d..];
                eprintln!("l_out-{il} sum={:.6} lastrow3=[{:.4}, {:.4}, {:.4}]", v.iter().sum::<f32>(), lr[0], lr[1], lr[2]);
            }
        }
        cache.pos += tokens.len();
        #[cfg(not(target_arch = "wasm32"))]
        ferric_tensor::filew::tick(tokens.len());
        let out = batch(&self.ctx, || self.lm_head.mm(&x.rmsnorm(&self.out_norm, self.cfg.eps)));
        prof(&self.ctx, "lm_head");
        if std::env::var("FERRIC_LAYER_SUMS").is_ok() {
            let rn: f32 = pollster::block_on(x.rmsnorm(&self.out_norm, self.cfg.eps).to_vec()).iter().sum();
            let ro: f32 = pollster::block_on(out.to_vec()).iter().sum();
            eprintln!("result_norm {rn:.6}\nresult_output {ro:.3}");
        }
        out
    }

    /// The pre-lm-head hidden state `x` [T, n_embd] (before the final norm) — for head-stage debugging
    /// and, later, embedding-style pooling. Same layer loop as `forward_cached`, no head.
    pub fn forward_hidden_cached(&self, tokens: &[u32], cache: &mut Cache, n: usize) -> Tensor {
        ferric_tensor::pass(&self.ctx, || self.forward_hidden_in_pass(tokens, cache, n))
    }
    fn forward_hidden_in_pass(&self, tokens: &[u32], cache: &mut Cache, n: usize) -> Tensor {
        use ferric_tensor::batch;
        let mut x = self.embed(tokens);
        let pos = cache.pos;
        for (il, l) in self.layers.iter().enumerate().take(n) {
            // Read the format BEFORE borrowing the layer slot mutably: `fmt` is Copy, `lc` is not.
            let fmt = cache.fmt;
            let lc = &mut cache.layers[il];
            let xin = &x;
            x = batch(&self.ctx, || {
                let h = xin.rmsnorm(&l.attn_norm, self.cfg.eps);
                let y = match &l.mixer {
                    Mixer::Attn(w) => self.attn(&h, w, lc, pos, fmt),
                    Mixer::Gdn(w) => self.gdn(&h, w, lc),
                    Mixer::Lag(w) => self.lag_attn(&h, w, lc, pos, fmt),
                };
                let (xy, ffn_in) = xin.add_rmsnorm(&y, &l.post_norm, self.cfg.eps);
                self.ffn(&ffn_in, l).add(&xy)
            });
        }
        cache.pos += tokens.len();
        #[cfg(not(target_arch = "wasm32"))]
        ferric_tensor::filew::tick(tokens.len());
        x
    }

    /// Forward returning BOTH the logits of the last min(T, 2) positions [≤2, n_vocab] and the
    /// pre-final-norm hidden [T, n_embd] (all rows — they feed the MTP draft block during
    /// speculative decoding; the logits rows are the only ones a speculative loop reads).
    pub fn forward_spec(&self, tokens: &[u32], cache: &mut Cache, n: usize) -> (Tensor, Tensor) {
        self.forward_spec_k(tokens, cache, n, 2)
    }

    /// As `forward_spec` but heads the last `keep` positions — a k-token speculative verify reads the
    /// last k+1 rows (one truth-check per draft + the trailing continuation). Rows are the LAST `keep`,
    /// so row 0 of the returned logits is absolute position `T - min(T, keep)`.
    pub fn forward_spec_k(&self, tokens: &[u32], cache: &mut Cache, n: usize, keep: usize) -> (Tensor, Tensor) {
        ferric_tensor::pass(&self.ctx, || self.forward_spec_k_in_pass(tokens, cache, n, keep))
    }
    fn forward_spec_k_in_pass(&self, tokens: &[u32], cache: &mut Cache, n: usize, keep: usize) -> (Tensor, Tensor) {
        use ferric_tensor::{batch, prof};
        let mut x = self.embed(tokens);
        prof(&self.ctx, "embed");
        let pos = cache.pos;
        let profiling = std::env::var("FERRIC_PROFILE").is_ok();
        for (il, l) in self.layers.iter().enumerate().take(n) {
            // Read the format BEFORE borrowing the layer slot mutably: `fmt` is Copy, `lc` is not.
            let fmt = cache.fmt;
            let lc = &mut cache.layers[il];
            let xin = &x;
            if profiling {
                let is_attn = matches!(l.mixer, Mixer::Attn(_));
                let y = batch(&self.ctx, || {
                    let h = xin.rmsnorm(&l.attn_norm, self.cfg.eps);
                    match &l.mixer { Mixer::Attn(w) => self.attn(&h, w, lc, pos, fmt), Mixer::Gdn(w) => self.gdn(&h, w, lc), Mixer::Lag(w) => self.lag_attn(&h, w, lc, pos, fmt) }
                });
                prof(&self.ctx, if is_attn { "attn" } else { "gdn" });
                let xy = xin.add(&y);
                x = batch(&self.ctx, || self.ffn(&xy.rmsnorm(&l.post_norm, self.cfg.eps), l).add(&xy));
                prof(&self.ctx, "ffn");
            } else {
                x = batch(&self.ctx, || {
                    let h = xin.rmsnorm(&l.attn_norm, self.cfg.eps);
                    let y = match &l.mixer {
                        Mixer::Attn(w) => self.attn(&h, w, lc, pos, fmt),
                        Mixer::Gdn(w) => self.gdn(&h, w, lc),
                        Mixer::Lag(w) => self.lag_attn(&h, w, lc, pos, fmt),
                    };
                    // Fuse the post-mixer residual add with the pre-FFN norm (one dispatch, two
                    // outputs: the residual `xy` and its norm) — saves a dispatch every layer.
                    let (xy, ffn_in) = xin.add_rmsnorm(&y, &l.post_norm, self.cfg.eps);
                    self.ffn(&ffn_in, l).add(&xy)
                });
            }
        }
        cache.pos += tokens.len();
        #[cfg(not(target_arch = "wasm32"))]
        ferric_tensor::filew::tick(tokens.len());
        // Head only the LAST `keep` rows — all a speculative loop ever reads (per-draft truth-checks +
        // the trailing continuation at verify, the last row at prefill). Heading a whole long prompt
        // would build a [T, n_vocab] logits tensor (1.3 GB at T≈1300) for rows nobody looks at.
        let t = tokens.len();
        let keep = t.min(keep);
        let xl = if t > keep { x.narrow(0, t - keep, keep).contiguous() } else { x.clone() };
        let logits = batch(&self.ctx, || self.lm_head.mm(&xl.rmsnorm(&self.out_norm, self.cfg.eps)));
        prof(&self.ctx, "lm_head");
        (logits, x)
    }

    /// Debug: time one layer's FFN at batch size `t` (median of `iters`, synced) — isolates the
    /// slab MoE path's t-scaling from everything else in a forward.
    pub fn bench_ffn(&self, il: usize, t: usize, iters: usize) -> f64 {
        let l = &self.layers[il];
        let h = Tensor::from_vec(&self.ctx, &vec![0.01f32; t * self.cfg.n_embd], &[t, self.cfg.n_embd]);
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            let o = ferric_tensor::batch(&self.ctx, || self.ffn(&h, l));
            pollster::block_on(o.to_vec());
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        times[iters / 2]
    }

    /// MTP draft forward: each input pair is (tokenᵢ₊₁, main-model hiddenᵢ) at tokenᵢ₊₁'s position;
    /// output logits draft tokenᵢ₊₂ at the LAST pair. `hiddens` is [T, n_embd] pre-final-norm rows
    /// aligned with `tokens`. The draft layer keeps its own cache — feed it every committed token's
    /// pair, in order, exactly once.
    pub fn mtp_forward(&self, tokens: &[u32], hiddens: &Tensor, mc: &mut MtpCache) -> Tensor {
        self.mtp_forward_h(tokens, hiddens, mc).0
    }

    /// As `mtp_forward`, but also returns the draft layer's LAST pre-head hidden [1, n_embd]. Feeding
    /// that hidden back in (paired with the just-drafted token) drafts the NEXT token — recursive MTP
    /// for multi-token speculation. The chained hidden is the block's own output (an approximation of
    /// the main model's hidden the pair would normally use), so deeper drafts accept progressively less.
    pub fn mtp_forward_h(&self, tokens: &[u32], hiddens: &Tensor, mc: &mut MtpCache) -> (Tensor, Tensor) {
        use ferric_tensor::batch;
        let m = self.mtp.as_ref().expect("model has no MTP draft block");
        let l = &m.layer;
        let eps = self.cfg.eps;
        let pos = mc.pos;
        let lc = &mut mc.layer;
        let emb = self.embed(tokens);
        let (logits, hid) = batch(&self.ctx, || {
            let x = emb.rmsnorm(&m.enorm, eps).cat(&hiddens.rmsnorm(&m.hnorm, eps), 1).matmul_q(&m.eh_proj);
            let h = x.rmsnorm(&l.attn_norm, eps);
            // The MTP draft block keeps an f32 cache regardless of `FERRIC_KVQ`. It is ONE layer whose
            // history is discarded every verify round, so quantizing it would add a lossy step to the
            // path whose whole job is proposing tokens the main model then checks — spending accuracy
            // where there is almost no memory to save.
            let y = match &l.mixer {
                Mixer::Attn(w) => self.attn(&h, w, lc, pos, None),
                Mixer::Gdn(w) => self.gdn(&h, w, lc),
                Mixer::Lag(w) => self.lag_attn(&h, w, lc, pos, None),
            };
            let xy = x.add(&y);
            let x = self.ffn(&xy.rmsnorm(&l.post_norm, eps), l).add(&xy);
            // Only the last position drafts — don't head (or read back) the whole pair stream.
            let t = x.shape[0];
            let xl = if t > 1 { x.narrow(0, t - 1, 1).contiguous() } else { x };
            (self.lm_head.mm(&xl.rmsnorm(&m.head_norm, eps)), xl)
        });
        mc.pos += tokens.len();
        (logits, hid)
    }

    // ---------------------------------------------------------------------------------------------
    // Batched decode: N independent sequences, one token each, one forward pass.
    //
    // Decode is weight-streaming-bound: one token drags the whole layer stack through memory. Running
    // N sequences as N forwards reads those weights N times. Stacking the N rows into `[N, d]` reads
    // them ONCE — that is the entire win, and it lives in the projections (in_proj/qkv/q/k/v/o/ffn/
    // lm_head), which are plain `[N, d] × [d, out]` matmuls.
    //
    // What does NOT batch is every part that carries per-sequence state, and on this hybrid that is
    // three separate things, not one:
    //   • the KV cache on the full-attention layers  — each sequence's history is a different length;
    //   • the gated-delta-net RECURRENT STATE `[nv, dv, dk]` — one per sequence, per layer;
    //   • the GDN short conv's carried tail `[K-1, cd]` — likewise per sequence.
    // Those stay per-row loops. Sharing any of them across rows is the failure this file is written
    // to prevent: it produces fluent, plausible text with finite logits and no error at all.
    // ---------------------------------------------------------------------------------------------

    /// [`Self::rope_partial`] with each row at its **own** absolute position.
    ///
    /// Identical to the solo path in every other respect — same NORM/ggml-NEOX pairing (`interleaved:
    /// false`, matching `Tensor::rope`), same `n_rot`, same θ, same untouched tail. Only where the
    /// angle's position comes from differs: `rope` walks `offset + i` down the rows, which is right for
    /// one sequence and wrong for N, because row `i` here is a *different stream* at whatever position
    /// its own history reached. Getting that wrong is invisible — every row still rotates by *a* valid
    /// angle, so the output stays fluent and only the sequence identity is scrambled.
    fn rope_partial_at(&self, x: &Tensor, n_heads: usize, positions: &[u32]) -> Tensor {
        let (t, hd, n_rot) = (x.shape[0], self.cfg.head_dim, self.cfg.n_rot);
        let x3 = x.reshape(&[t, n_heads, hd]);
        let rot = x3.narrow(2, 0, n_rot).contiguous().reshape(&[t, n_heads * n_rot])
            .rope_at_ex(n_heads, n_rot, self.cfg.rope_base, positions, None, false)
            .reshape(&[t, n_heads, n_rot]);
        rot.cat(&x3.narrow(2, n_rot, hd - n_rot), 2).reshape(&[t, n_heads * hd])
    }

    /// [`Self::lag_rope`] with each row at its own absolute position.
    ///
    /// ⚠ The YaRN branch must stay: laguna's full-attention layers carry a per-dimension inverse-frequency
    /// scale AND an `mscale` on cos/sin, and the sliding layers carry neither. Dropping the scale here
    /// while `lag_rope` keeps it is precisely how the dense runtime's batched path diverged — an unscaled
    /// rope against a scaled one, no error, fluent output. `rope_at_ex` takes `freq_scale` for exactly
    /// this reason and runs the same `rope_scaled` kernel `rope_scaled` does, so the two agree by
    /// construction rather than by hope.
    fn lag_rope_at(&self, x: &Tensor, n_heads: usize, positions: &[u32], w: &LagAttnW) -> Tensor {
        let (t, hd, n_rot) = (x.shape[0], self.cfg.head_dim, w.n_rot);
        let rope1 = |r: &Tensor| -> Tensor {
            match &w.yarn {
                Some((fs, ms)) => {
                    let rot = r.rope_at_ex(n_heads, n_rot, w.base, positions, Some(fs), false);
                    rot.mul(&Tensor::from_vec(&self.ctx, &[*ms], &[1, 1]).broadcast_to(&[t, n_heads * n_rot]))
                }
                None => r.rope_at_ex(n_heads, n_rot, w.base, positions, None, false),
            }
        };
        if n_rot == hd { return rope1(x); }
        let x3 = x.reshape(&[t, n_heads, hd]);
        let rot = rope1(&x3.narrow(2, 0, n_rot).contiguous().reshape(&[t, n_heads * n_rot])).reshape(&[t, n_heads, n_rot]);
        rot.cat(&x3.narrow(2, n_rot, hd - n_rot), 2).reshape(&[t, n_heads * hd])
    }

    /// Stack N single-row `[1, w]` tensors into one `[N, w]`. Rank-2 only, so a rank-3 result is
    /// flattened by the caller and reshaped back — `cat` on the row axis is the only join needed.
    fn stack_rows(rows: Vec<Tensor>) -> Tensor {
        let mut it = rows.into_iter();
        let first = it.next().expect("stack_rows: at least one sequence");
        it.fold(first, |acc, r| acc.cat(&r, 0))
    }

    /// Full gated GQA attention (the 1-in-4 non-recurrent qwen35 layer) for N sequences, one token each.
    ///
    /// `wqkv` and `wo` run once over `[N, d]` — that is the win. The attention between them is a loop
    /// because sequence `i` attends *its own* K/V history at *its own* position and those histories have
    /// different lengths; nothing about that is expressible as one dense op without paged attention.
    fn attn_batch(&self, h: &Tensor, w: &AttnW, caches: &mut [&mut Cache], il: usize) -> Tensor {
        let (n, hd, nh) = (h.shape[0], self.cfg.head_dim, self.cfg.n_head);
        let nkv = self.cfg.n_head_kv;
        debug_assert_eq!(n, caches.len(), "one row per sequence");

        let qkv = w.wqkv.matmul(h);                                   // <-- batched: the win
        // Same shape-detection as the solo path; see `attn`.
        let gated = w.q_out == nh * hd * 2;
        let qf = qkv.narrow(1, 0, w.q_out).reshape(&[n, nh, if gated { hd * 2 } else { hd }]);
        let q = qf.narrow(2, 0, hd).rmsnorm(&w.q_norm, self.cfg.eps).reshape(&[n, nh * hd]);
        let gate = if gated { Some(qf.narrow(2, hd, hd).contiguous().reshape(&[n, nh * hd])) } else { None };
        let k = qkv.narrow(1, w.q_out, w.kv_out).reshape(&[n, nkv, hd]).rmsnorm(&w.k_norm, self.cfg.eps).reshape(&[n, nkv * hd]);
        let v = qkv.narrow(1, w.q_out + w.kv_out, w.kv_out).contiguous();

        // `caches[i].pos` is sequence i's own stream position — read it BEFORE the caller bumps it.
        let positions: Vec<u32> = caches.iter().map(|c| c.pos as u32).collect();
        let q = self.rope_partial_at(&q, nh, &positions);
        let k = self.rope_partial_at(&k, nkv, &positions);

        let mut outs: Vec<Tensor> = Vec::with_capacity(n);
        for (i, c) in caches.iter_mut().enumerate() {
            // Row i's K/V goes into cache i and NOWHERE else. `.contiguous()` because these rows are
            // views into the batched projection and the cache outlives this call.
            let (ki, vi) = (k.narrow(0, i, 1).contiguous(), v.narrow(0, i, 1).contiguous());
            let fmt = c.fmt;
            let lc = &mut c.layers[il];
            // ⚠ The quantized arm MUST be here as well as in the solo path. Without it a cache
            // holding `AttnQ` falls to `_ => (ki, vi)` — i.e. this token attends to ITSELF ALONE, as
            // if the sequence had no history — and the output stays finite and fluent. That is not
            // hypothetical: it is what this file did on its first pass, and the batched-vs-solo
            // equivalence example is what caught it.
            let mut store_q: Option<(QKvCache, QKvCache)> = None;
            let (kc, vc) = match lc.take() {
                Some(LayerCache::Attn { k: pk, v: pv }) => (pk.cat(&ki, 0), pv.cat(&vi, 0)),
                Some(LayerCache::AttnQ { k: mut qk, v: mut qv }) => {
                    qk.append(&self.ctx, &ki);
                    qv.append(&self.ctx, &vi);
                    let d = (qk.dequantize(&self.ctx), qv.dequantize(&self.ctx));
                    store_q = Some((qk, qv));
                    d
                }
                None if fmt.is_some() => {
                    let f = fmt.expect("checked");
                    let (mut qk, mut qv) = (QKvCache::new(f), QKvCache::new(f));
                    qk.append(&self.ctx, &ki);
                    qv.append(&self.ctx, &vi);
                    let d = (qk.dequantize(&self.ctx), qv.dequantize(&self.ctx));
                    store_q = Some((qk, qv));
                    d
                }
                _ => (ki, vi),
            };
            let qi = q.narrow(0, i, 1).contiguous();
            // t == 1 per row, so this is the same `decode_attention` branch the solo path takes.
            outs.push(nn::decode_attention(&qi, &kc, &vc, nh, nkv, 0.0));
            *lc = match store_q {
                Some((qk, qv)) => Some(LayerCache::AttnQ { k: qk, v: qv }),
                None => Some(LayerCache::Attn { k: kc, v: vc }),
            };
        }
        let o = Self::stack_rows(outs);
        w.wo.mm(&match &gate { Some(g) => o.mul(&g.sigmoid()), None => o })   // <-- batched again
    }

    /// Laguna attention (sliding-window or YaRN full) for N sequences, one token each.
    fn lag_attn_batch(&self, h: &Tensor, w: &LagAttnW, caches: &mut [&mut Cache], il: usize) -> Tensor {
        let (n, hd) = (h.shape[0], self.cfg.head_dim);
        let (nh, nkv) = (w.n_head, self.cfg.n_head_kv);
        debug_assert_eq!(n, caches.len(), "one row per sequence");

        let q = h.matmul_q(&w.q).reshape(&[n, nh, hd]).rmsnorm(&w.q_norm, self.cfg.eps).reshape(&[n, nh * hd]);
        let k = h.matmul_q(&w.k).reshape(&[n, nkv, hd]).rmsnorm(&w.k_norm, self.cfg.eps).reshape(&[n, nkv * hd]);
        let v = h.matmul_q(&w.v).contiguous();                        // <-- all three batched: the win
        let positions: Vec<u32> = caches.iter().map(|c| c.pos as u32).collect();
        let q = self.lag_rope_at(&q, nh, &positions, w);
        let k = self.lag_rope_at(&k, nkv, &positions, w);

        let mut outs: Vec<Tensor> = Vec::with_capacity(n);
        for (i, c) in caches.iter_mut().enumerate() {
            let (ki, vi) = (k.narrow(0, i, 1).contiguous(), v.narrow(0, i, 1).contiguous());
            let fmt = c.fmt;
            let lc = &mut c.layers[il];
            // ⚠ The quantized arm MUST be here as well as in the solo path. Without it a cache
            // holding `AttnQ` falls to `_ => (ki, vi)` — i.e. this token attends to ITSELF ALONE, as
            // if the sequence had no history — and the output stays finite and fluent. That is not
            // hypothetical: it is what this file did on its first pass, and the batched-vs-solo
            // equivalence example is what caught it.
            let mut store_q: Option<(QKvCache, QKvCache)> = None;
            let (kc, vc) = match lc.take() {
                Some(LayerCache::Attn { k: pk, v: pv }) => (pk.cat(&ki, 0), pv.cat(&vi, 0)),
                Some(LayerCache::AttnQ { k: mut qk, v: mut qv }) => {
                    qk.append(&self.ctx, &ki);
                    qv.append(&self.ctx, &vi);
                    let d = (qk.dequantize(&self.ctx), qv.dequantize(&self.ctx));
                    store_q = Some((qk, qv));
                    d
                }
                None if fmt.is_some() => {
                    let f = fmt.expect("checked");
                    let (mut qk, mut qv) = (QKvCache::new(f), QKvCache::new(f));
                    qk.append(&self.ctx, &ki);
                    qv.append(&self.ctx, &vi);
                    let d = (qk.dequantize(&self.ctx), qv.dequantize(&self.ctx));
                    store_q = Some((qk, qv));
                    d
                }
                _ => (ki, vi),
            };
            let qi = q.narrow(0, i, 1).contiguous();
            // The window is measured against THIS sequence's own cache length, which is why the
            // window branch has to be inside the loop too — rows at different positions keep
            // different key spans alive.
            outs.push(if w.window > 0 { nn::decode_attention_win(&qi, &kc, &vc, nh, nkv, w.window, 0.0) }
                      else { nn::decode_attention(&qi, &kc, &vc, nh, nkv, 0.0) });
            *lc = match store_q {
                Some((qk, qv)) => Some(LayerCache::AttnQ { k: qk, v: qv }),
                None => Some(LayerCache::Attn { k: kc, v: vc }),
            };
        }
        let o = Self::stack_rows(outs);
        let gate = h.matmul_q(&w.gate).softplus();                    // [N, nh] — batched
        let o = o.reshape(&[n, nh, hd]).mul(&gate.reshape(&[n, nh, 1]).broadcast_to(&[n, nh, hd])).reshape(&[n, nh * hd]);
        o.matmul_q(&w.o)                                              // <-- batched again
    }

    /// Gated delta net (the 3-in-4 recurrent qwen35 layer) for N sequences, one token each.
    ///
    /// The hard one. `in_proj` and `ssm_out` batch — those are the weight-bound ends and the whole
    /// reason to be here. Between them sit TWO pieces of per-sequence carried state:
    ///
    ///   • the short conv's tail `[K-1, cd]` — the last `conv_kernel-1` inputs of *that stream*;
    ///   • the delta-rule state `S [nv, dv, dk]` — that stream's entire compressed history.
    ///
    /// Both are looped per row and read/written only through `caches[i]`. Handing `gdn_conv` or
    /// `gated_delta_rule_stateful` a stacked `[N, …]` input would make them treat the N rows as N
    /// CONSECUTIVE TIMESTEPS of one sequence: the conv would convolve row 0 into row 1 and the
    /// recurrence would thread one state through all of them. Nothing would fault — the shapes are
    /// identical and the output is finite and fluent. It would simply be a different model.
    ///
    /// Everything with no carried state is per-row arithmetic and does batch, exactly:
    /// `gdn_gate` (row-major `proj[row·pw + …]`), `gdn_qk` (per-row, per-head L2 norm) and `gdn_post`
    /// (per-row gated RMSNorm, reading z at `(r/nv)·pw`). Those are folded back to one dispatch each.
    fn gdn_batch(&self, h: &Tensor, w: &GdnW, caches: &mut [&mut Cache], il: usize) -> Tensor {
        let c = &self.cfg;
        let (n, nk, nv) = (h.shape[0], c.n_k_heads, c.n_v_heads);
        let (dk, dv, kd) = (c.head_k_dim, c.head_v_dim(), c.key_dim());
        debug_assert_eq!(n, caches.len(), "one row per sequence");

        let proj = w.project(h);                                      // <-- batched: the win
        let (qo, zo) = (w.qkv_out, w.z_out);
        let pad = c.conv_kernel - 1;

        // Stateless: pure per-(row, v-head) arithmetic on the projection's alpha/beta columns.
        let gb = nn::gdn_gate(&proj, &w.dt_bias, &w.a, nv, qo + zo);   // [N, nv, 2]

        // Per-sequence: each row's conv sees only its OWN carried tail (zeros at the start of a
        // sequence — the standalone conv's causal zero-padding), never the neighbouring row.
        let mut conv_rows: Vec<Tensor> = Vec::with_capacity(n);
        let mut v_rows: Vec<Tensor> = Vec::with_capacity(n);
        let mut tails: Vec<Tensor> = Vec::with_capacity(n);
        let mut prev_states: Vec<Option<Tensor>> = Vec::with_capacity(n);
        for (i, cc) in caches.iter_mut().enumerate() {
            let (prev_conv, prev_state) = match cc.layers[il].take() {
                Some(LayerCache::Gdn { state, conv }) => (conv, Some(state)),
                _ => (Tensor::zeros(&self.ctx, &[pad, qo]), None),
            };
            let pi = proj.narrow(0, i, 1); // [1, pw] — gdn_conv packs it and keeps `pw` from shape[1]
            let (cv, tail, vv) = nn::gdn_conv(&pi, &prev_conv, &w.conv1d, qo, c.conv_kernel, c.d_inner, 2 * kd);
            conv_rows.push(cv);
            v_rows.push(vv);
            tails.push(tail);
            prev_states.push(prev_state);
        }

        // Back to one dispatch: gdn_qk is per-row (`base = r·cd + …`), so stacking is exact.
        let conv = Self::stack_rows(conv_rows);                        // [N, qo]
        let (q, k) = nn::gdn_qk(&conv, nk, dk, nv / nk, qo, c.q_scale(), c.eps);
        let v = Self::stack_rows(v_rows).reshape(&[n, nv, dv]);        // [N, nv, dv]

        // Per-sequence again: one recurrent state per row, advanced by exactly one step.
        let mut outs: Vec<Tensor> = Vec::with_capacity(n);
        let mut states: Vec<Tensor> = Vec::with_capacity(n);
        for i in 0..n {
            let (qi, ki, vi) = (q.narrow(0, i, 1), k.narrow(0, i, 1), v.narrow(0, i, 1));
            let gbi = gb.narrow(0, i, 1);
            let (o, st) = qi.gated_delta_rule_stateful(&ki, &vi, &gbi, nv, dk, dv, prev_states[i].as_ref());
            outs.push(o.reshape(&[1, nv * dv])); // flatten so the join is a rank-2 row cat
            states.push(st);
        }
        for (i, cc) in caches.iter_mut().enumerate() {
            cc.layers[il] = Some(LayerCache::Gdn { state: states[i].clone(), conv: tails[i].clone() });
        }

        let o = Self::stack_rows(outs).reshape(&[n, nv, dv]);
        // gdn_post reads each row's z gate at `(r/nv)·pw + z_off`, so the batched proj lines up row-wise.
        w.out.mm(&nn::gdn_post(&o, &proj, &w.norm, qo, c.eps))   // <-- batched again
    }

    /// One block for N sequences. Same structure as the non-profiling arm of `forward_cached`; only
    /// the mixer differs, and the FFN (dense or MoE) is reused unchanged because every one of its
    /// kernels already routes and computes per token.
    fn apply_layer_batch(&self, x: &Tensor, l: &Layer, caches: &mut [&mut Cache], il: usize) -> Tensor {
        use ferric_tensor::batch;
        let xin = x;
        batch(&self.ctx, || {
            let h = xin.rmsnorm(&l.attn_norm, self.cfg.eps);
            let y = match &l.mixer {
                Mixer::Attn(w) => self.attn_batch(&h, w, caches, il),
                Mixer::Gdn(w) => self.gdn_batch(&h, w, caches, il),
                Mixer::Lag(w) => self.lag_attn_batch(&h, w, caches, il),
            };
            let (xy, ffn_in) = xin.add_rmsnorm(&y, &l.post_norm, self.cfg.eps);
            self.ffn(&ffn_in, l).add(&xy)
        })
    }

    /// Whether [`Self::forward_batch`] is solo-equivalent for this model.
    ///
    /// True for every checkpoint this runtime loads: the batched rope goes through `rope_at_ex`, which
    /// covers both conventions qwen35/laguna use (NORM-paired partial rope, with or without YaRN's
    /// per-dimension scale), so there is no branch the batched path silently drops. Kept as an explicit
    /// predicate anyway, because the dense runtime's version of this question was answered "obviously
    /// yes" and was wrong for every rope-scaled model — a scheduler should ask rather than assume.
    pub fn batching_supported(&self) -> bool { true }

    /// **Batched decode**: advance N independent sequences by one token each, in one forward pass.
    ///
    /// `tokens[i]` is the next token for `caches[i]`. Returns `[N, n_vocab]` logits — row `i` belongs to
    /// sequence `i`. Every sequence must have been prefilled (via `forward_cached`) into its own cache.
    ///
    /// Every sequence's logits are **identical** to advancing it alone with `forward_cached`; batching
    /// changes only how the work is scheduled. `examples/batched_decode_qwen35.rs` asserts that on token
    /// ids, because a batched path that crossed sequences — a shared RoPE position, a delta-rule state
    /// threaded through the wrong row — would still emit fluent text with finite logits and no error.
    pub fn forward_batch(&self, tokens: &[u32], caches: &mut [&mut Cache]) -> Tensor {
        use ferric_tensor::batch;
        assert!(self.batching_supported(), "forward_batch is not solo-equivalent on this model");
        assert_eq!(tokens.len(), caches.len(), "one token per sequence");
        assert!(!tokens.is_empty(), "forward_batch needs at least one sequence");
        ferric_tensor::pass(&self.ctx, || {
            let mut x = self.embed(tokens);
            for (il, l) in self.layers.iter().enumerate() {
                x = self.apply_layer_batch(&x, l, caches, il);
            }
            // AFTER the layers: `attn_batch`/`lag_attn_batch` read `c.pos` as this token's own absolute
            // position. Bumping first would rope every row one step into the future.
            for c in caches.iter_mut() { c.pos += 1; }
            #[cfg(not(target_arch = "wasm32"))]
            ferric_tensor::filew::tick(tokens.len());
            batch(&self.ctx, || self.lm_head.mm(&x.rmsnorm(&self.out_norm, self.cfg.eps)))
        })
    }
}

#[cfg(test)]
mod kvq_tests {
    use super::*;

    /// The delta-rule query scale follows the KEY head width, as the authors' code does. Built with
    /// d_k != d_v on purpose: on every shipped checkpoint the two are equal (128), which is exactly
    /// why the 1/√d_v this runtime used was invisible to every real-weights comparison.
    #[test]
    fn the_delta_rule_query_scale_is_one_over_root_d_key_not_d_value() {
        let c = Cfg {
            n_embd: 1024, n_layer: 4, n_head: 8, n_head_kv: 2, head_dim: 256, n_ff: 3584, n_vocab: 16,
            eps: 1e-6, rope_base: 1e7, n_rot: 64, full_attention_interval: 4,
            conv_kernel: 4, n_k_heads: 16, n_v_heads: 16, head_k_dim: 64, d_inner: 16 * 256,
            n_expert: 0, n_expert_used: 0, expert_ff: 0, shared_ff: 0, arch: "qwen35".into(),
            n_head_arr: vec![8; 4], sliding_window: 0, freq_base_swa: 0.0, n_rot_swa: 0,
            yarn_factor: 0.0, yarn_orig: 0, yarn_beta_fast: 32.0, yarn_beta_slow: 1.0,
            yarn_attn_factor: 1.0, gating_sigmoid: false, expert_scale: 1.0, n_dense_lead: 0, n_nextn: 0,
        };
        assert_eq!((c.head_k_dim, c.head_v_dim()), (64, 256), "the fixture must separate d_k from d_v");
        assert_eq!(c.q_scale(), 1.0 / 8.0, "1/√d_k = 1/8; 1/√d_v would be 1/16");
    }

    /// A quantized qwen35 cache must still be `Clone`, and that clone must be a real copy.
    ///
    /// This runtime is the one where the aliasing hazard is not hypothetical: `Cache::snapshot` is
    /// `self.clone()` and `ferric-serve`'s speculative-decode rollback restores it. The GDN state was
    /// already caught doing exactly this — a snapshot that moved with the thing it was taken from —
    /// so a KV store that appends IN PLACE inside a `#[derive(Clone)]` struct is the same bug waiting
    /// to happen. It is safe only because `QKvCache::clone` routes through `deep_clone`.
    ///
    /// No GPU needed: an untouched cache has no device and no buffers, which is exactly the state
    /// this asserts is clonable.
    #[test]
    fn a_quantized_cache_is_still_clonable_for_speculative_rollback() {
        let mut c = Cache::default();
        c.fmt = Some(KvqFmt::Q8_0);
        c.layers = vec![None, None];
        c.pos = 7;

        let snap = c.snapshot();
        assert_eq!(snap.pos, 7, "snapshot carries the position");
        assert_eq!(snap.kvq_fmt(), Some(KvqFmt::Q8_0), "and the format, or the restored cache would \
                                                        append a different layout than it holds");

        // Advancing the original must not move the snapshot. `pos` is the cheap half of that; the
        // buffer half is proven in ferric-tensor's `the_clone_impl_is_the_deep_copy_and_not_a_handle_share`.
        c.pos = 99;
        assert_eq!(snap.pos, 7, "the snapshot tracked the live cache's position");
    }

    /// The MTP draft block is f32 whatever `FERRIC_KVQ` says.
    ///
    /// Pinned because it is a deliberate asymmetry that looks like an oversight: one layer, history
    /// discarded every verify round, so quantizing it spends accuracy on the path whose job is
    /// proposing tokens the main model checks, for almost no memory.
    #[test]
    fn the_mtp_draft_cache_has_no_quantized_variant() {
        let mc = MtpCache::default();
        assert!(mc.layer.is_none(), "a fresh draft cache is empty");
        // The MTP call sites pass `None` literally; if that ever becomes `mc.fmt` this test should be
        // replaced by one that exercises it rather than deleted.
        let src = include_str!("qwen35.rs");
        assert!(src.contains("self.attn(&h, w, lc, pos, None)"),
                "the MTP draft path stopped passing None — it now quantizes a cache whose history is \
                 thrown away every round; that needs its own justification and its own test");
    }
}


/// The three widths a mixture-of-experts FFN needs, named once so every runtime can map its own
/// config onto them instead of the MoE path reaching into one particular `Cfg`.
#[derive(Clone, Copy)]
pub struct MoeDims { pub d: usize, pub expert_ff: usize, pub shared_ff: usize }

impl Expert {
    /// One expert: fused gate|up, SwiGLU at `ff`, then down. It never used `self` on the model,
    /// which is why it could move without touching a kernel.
    pub fn forward(&self, h: &Tensor, ff: usize) -> Tensor {
        h.matmul_q(&self.gate_up).swiglu(ff).matmul_q(&self.down)
    }
    /// The spans of the model file this expert is read from (none when it is packed).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn file_spans(&self) -> impl Iterator<Item = &ferric_tensor::filew::QFile> {
        self.gate_up.file_spans().chain(self.down.file_spans())
    }
}

impl MoeFfn {
    /// The routed sum plus the always-on shared expert, where the family has one, scaled by its
    /// sigmoid gate where it has that. All rows at once.
    fn with_shared(&self, h: &Tensor, routed: Tensor, dims: MoeDims) -> Tensor {
        let (t, d) = (h.shape[0], dims.d);
        let Some(shared) = &self.shared else { return routed };
        let sh = shared.forward(h, dims.shared_ff);
        routed.add(&match &self.sh_gate {
            Some(sg) => sh.mul(&h.matmul_bt(&sg.reshape(&[1, d])).sigmoid().broadcast_to(&[t, d])), // [T,1]→[T,d]
            None => sh,
        })
    }

    /// **The MoE forward, independent of any one runtime.**
    ///
    /// This was a method on `Qwen35` reading three widths off its `Cfg`, so every other family
    /// wanting a mixture had to write its own: `lfm2moe` got a hand-rolled copy, `gemma4` refuses
    /// MoE checkpoints outright, and `nemotron_h_moe` is unregistered. The only dependencies were
    /// ever `n_embd`, `expert_ff`, `shared_ff` and the context — so they are parameters now, and a
    /// runtime supplies them under whatever names its own config uses.
    pub fn forward(&self, ctx: &Arc<Context>, h: &Tensor, dims: MoeDims) -> Tensor {
        let m = self;
        let (t, d) = (h.shape[0], dims.d);
        // Slab fast path: ALL tokens in 4 dispatches, fully on-GPU. router [ne,d]·hᵀ → per-token
        // top-k rows [T,2k] (scores+selection+renormed weights, no CPU readback) → ONE batched
        // gate|up+swiglu dispatch [T,k,eff] → ONE down+weighted-sum dispatch [T,d]. The shared
        // expert and its sigmoid gate are plain matmuls that batch over rows already. Zero syncs,
        // and the dispatch count is independent of T — a multi-token speculative-verify forward
        // costs the same FFN dispatches as single-token decode.
        // Streamed experts: resolve ids to slots, fetching absent ones, then run the SAME kernels
        // on a C-expert slab. The kernel derives its row base from whatever id `selw` carries
        // (`dtype.rs`: `let e = u32(selw[...]); let base = e * (2u * eff);`), so remapping ids to
        // slots is the entire difference.
        if let MoeExperts::Streamed(st) = &m.experts {
            let k = m.n_used;
            let selw = h.matmul_bt(&m.router).moe_topk(m.gpu_bias.as_ref(), k, m.sigmoid, m.scale);
            // ⚠ This readback is CORRECT inside `batch` — `readback` flushes any open batch as its
            // first act. What it costs is the batching for the remainder of the enclosing closure,
            // which is the price of streaming and is not avoidable: you cannot fetch an expert
            // without first learning, on the CPU, which experts were chosen.
            let sel = pollster::block_on(selw.to_vec());
            // ⛔ RESOLVING EVERY TOKEN AND THEN RUNNING ONE KERNEL IS WRONG, and the invariance check
            // caught it on its first run: three slot counts, three different logit vectors. A
            // prompt's expert UNION is up to `t * k` — far more than `capacity` — so by the time the
            // kernel ran, early tokens' slots had been evicted and refilled and their remapped
            // indices pointed at whatever expert landed there. Nothing errors; the weights are real,
            // just the wrong ones.
            //
            // So tokens are grouped into chunks whose union fits, and each chunk is resolved and
            // executed before the next one is allowed to evict anything. Within a chunk the whole
            // union is passed to `note_selected`, which is what makes it un-evictable — protecting
            // one token's group at a time protects only the group being placed, not the ones already
            // placed and still needed.
            let ids_of = |ti: usize| -> Vec<u32> {
                (0..k).map(|j| sel[ti * 2 * k + k + j] as u32).collect()
            };
            let mut parts: Vec<Tensor> = Vec::new();
            let mut ti = 0usize;
            while ti < t {
                // Grow the chunk while the running union still fits in the slabs.
                let mut union: Vec<u32> = Vec::new();
                let mut end = ti;
                while end < t {
                    let mut u2 = union.clone();
                    for e in ids_of(end) { if !u2.contains(&e) { u2.push(e) } }
                    if u2.len() > st.capacity && end > ti { break }
                    assert!(u2.len() <= st.capacity,
                            "one token needs {} experts but only {} slots exist; FERRIC_MOE_SLOTS                              must be at least top_k", u2.len(), st.capacity);
                    union = u2;
                    end += 1;
                }
                let slot_of = st.resolve(&union).unwrap_or_else(|e| panic!("streamed experts: {e}"));
                let map: std::collections::HashMap<u32, u32> =
                    union.iter().copied().zip(slot_of).collect();

                let rows = end - ti;
                let mut chunk = vec![0f32; rows * 2 * k];
                for r in 0..rows {
                    for j in 0..2 * k {
                        let v = sel[(ti + r) * 2 * k + j];
                        // Weights pass through untouched; only the id half is remapped.
                        chunk[r * 2 * k + j] = if j < k { v } else { map[&(v as u32)] as f32 };
                    }
                }
                let csel = Tensor::from_vec(ctx, &chunk, &[rows, 2 * k]);
                let hc = if rows == t { h.clone() } else { h.narrow(0, ti, rows).contiguous() };
                let mid = hc.matmul_q4_k_swiglu_id(&st.gate_up, &csel, k, dims.expert_ff);
                parts.push(st.down.wsum(&mid, &csel, d));
                ti = end;
            }
            let routed = parts.iter().skip(1).fold(parts[0].clone(), |a, b| a.cat(b, 0));
            // No shared expert (qwen3moe): the routed sum IS the block output. Adding a zero
            // tensor instead would cost a dispatch per layer to change nothing.
            let Some(shared) = &m.shared else { return routed };
            let sh = shared.forward(h, dims.shared_ff);
            let sh = match &m.sh_gate {
                Some(sg) => {
                    let gate = h.matmul_bt(&sg.reshape(&[1, d])).sigmoid().broadcast_to(&[t, d]);
                    sh.mul(&gate)
                }
                None => sh,
            };
            return routed.add(&sh);
        }
        // Experts in the model file: the router and its top-k are the slab path's own kernels, read
        // back; each chosen expert runs once over the rows that chose it, summing in the slab
        // kernels' order; then one weighted sum in theirs.
        #[cfg(not(target_arch = "wasm32"))]
        if let MoeExperts::File(experts) = &m.experts {
            let k = m.n_used;
            let selw = h.matmul_bt(&m.router).moe_topk(m.gpu_bias.as_ref(), k, m.sigmoid, m.scale);
            if route_trace::enabled() { route_trace::record(selw.clone()); }
            let sel = pollster::block_on(selw.to_vec());
            let mut rows_of: Vec<Vec<u32>> = vec![Vec::new(); experts.len()];
            for ti in 0..t { for s in 0..k { rows_of[sel[ti * 2 * k + k + s] as usize].push((ti * k + s) as u32); } }
            let used = || experts.iter().zip(&rows_of).filter(|(_, r)| !r.is_empty());
            ferric_tensor::filew::bring_in(used().flat_map(|(e, _)| e.file_spans()));
            // The readback closed whatever batch was open, so the rest of the block opens its own.
            return ferric_tensor::batch(ctx, || {
                let (mut parts, mut at, mut n) = (Vec::new(), vec![0u32; t * k], 0u32);
                for (e, slots) in used() {
                    let x = if slots.len() == t { h.clone() } else { h.gather_rows(&slots.iter().map(|s| s / k as u32).collect::<Vec<u32>>()) };
                    parts.push(x.matmul_q_file_in_order(&e.gate_up).expect("in the file").swiglu(dims.expert_ff)
                                .matmul_q_file_in_order(&e.down).expect("in the file"));
                    for &s in slots { at[s as usize] = n; n += 1; }
                }
                // Concatenate pairwise: folding left would copy the growing result once per expert.
                while parts.len() > 1 {
                    parts = parts.chunks(2).map(|p| if p.len() == 2 { p[0].cat(&p[1], 0) } else { p[0].clone() }).collect();
                }
                m.with_shared(h, parts[0].moe_wsum(&selw, &at, k), dims)
            });
        }
        if !matches!(&m.experts, MoeExperts::PerExpert(_) | MoeExperts::Streamed(_)) {
            let k = m.n_used;
            // h·routerᵀ directly (no transpose materialized — a permute+contiguous here measured a
            // fixed ~17 ms/layer batch-splitting stall): logits [T, ne], token-major, which is also
            // the layout moe_topk's per-token thread scans contiguously.
            let selw = h.matmul_bt(&m.router).moe_topk(m.gpu_bias.as_ref(), k, m.sigmoid, m.scale); // [T, 2k]
            if route_trace::enabled() { route_trace::record(selw.clone()); }
            let routed = match &m.experts {
                MoeExperts::Slab { gate_up, down } => {
                    let mid = h.matmul_q4_k_swiglu_id(gate_up, &selw, k, dims.expert_ff); // [T, k, eff]
                    down.wsum(&mid, &selw, d)                                                 // [T, d]
                }
                MoeExperts::Slab8 { gate_up, down } => {
                    let mid = h.matmul_q8_0_swiglu_id(gate_up, &selw, k, dims.expert_ff);
                    mid.matmul_q8_0_id_wsum(down, &selw, d)
                }
                _ => unreachable!("handled above"),
            };
            return m.with_shared(h, routed, dims);
        }
        // ⚠ The per-expert path is NOT traced. Recording only the slab path would make the trace
        // look complete while silently omitting every layer stored per-expert — coverage that
        // reads as coverage and is not. Refuse instead.
        assert!(!route_trace::enabled(),
                "FERRIC_ROUTE_TRACE is set but this layer uses the per-expert (non-slab) MoE path, \
                 which has no tap. The trace would be silently incomplete, so it is refused.");
        let mut rows: Vec<Tensor> = Vec::with_capacity(t);
        for ti in 0..t {
            let h_t = h.narrow(0, ti, 1).contiguous(); // [1, d]
            let routed = match &m.experts {
                // General fallback (other quant combos): CPU routing via one small readback.
                MoeExperts::PerExpert(experts) => {
                    let lg = pollster::block_on(m.router.matmul(&h_t.reshape(&[d, 1])).to_vec());
                    let probs: Vec<f32> = if m.sigmoid {
                        lg.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect()
                    } else {
                        let maxl = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let e: Vec<f32> = lg.iter().map(|x| (x - maxl).exp()).collect();
                        let sum: f32 = e.iter().sum();
                        e.into_iter().map(|x| x / sum).collect()
                    };
                    let selp: Vec<f32> = match &m.sel_bias {
                        Some(bias) => probs.iter().zip(bias).map(|(p, b)| p + b).collect(),
                        None => probs.clone(),
                    };
                    let mut idx: Vec<usize> = (0..selp.len()).collect();
                    idx.sort_by(|&a, &b| selp[b].partial_cmp(&selp[a]).unwrap());
                    let sel = &idx[..m.n_used.min(idx.len())];
                    let wsum: f32 = sel.iter().map(|&e| probs[e]).sum();
                    let mut acc: Option<Tensor> = None;
                    for &e in sel {
                        let w = probs[e] / wsum * m.scale;
                        // scale via a broadcast [1,1] scalar — a 4-byte upload instead of an n_embd-sized one
                        let ws = Tensor::from_vec(ctx, &[w], &[1, 1]).broadcast_to(&[1, d]);
                        let y = experts[e].forward(&h_t, dims.expert_ff).mul(&ws);
                        acc = Some(match acc { Some(a) => a.add(&y), None => y });
                    }
                    acc.expect("top-k is at least 1")
                }
                _ => unreachable!("slab, streamed and file paths handled above"),
            };
            // shared expert — sigmoid-gated for qwen35moe (GPU-side, no readback), plain for laguna,
            // absent entirely for qwen3moe.
            match &m.shared {
                None => rows.push(routed),
                Some(shared) => {
                    let sh = shared.forward(&h_t, dims.shared_ff);
                    let sh = match &m.sh_gate {
                        Some(sg) => {
                            let gate = sg.reshape(&[1, d]).matmul(&h_t.reshape(&[d, 1])).sigmoid().broadcast_to(&[1, d]);
                            sh.mul(&gate)
                        }
                        None => sh,
                    };
                    rows.push(routed.add(&sh));
                }
            }
        }
        let mut it = rows.into_iter();
        let mut o = it.next().expect("moe_ffn: empty input");
        for r in it { o = o.cat(&r, 0); }
        o
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod file_moe_tests {
    use super::*;
    use ferric_gguf::write::GgufWriter;

    fn cfg(ne: usize, k: usize, eff: usize, d: usize) -> Cfg {
        Cfg {
            n_embd: d, n_layer: 1, n_head: 8, n_head_kv: 2, head_dim: 64, n_ff: 0, n_vocab: 16,
            eps: 1e-6, rope_base: 1e7, n_rot: 64, full_attention_interval: 4,
            conv_kernel: 4, n_k_heads: 16, n_v_heads: 16, head_k_dim: 64, d_inner: 16 * 64,
            n_expert: ne, n_expert_used: k, expert_ff: eff, shared_ff: 0, arch: "qwen35moe".into(),
            n_head_arr: vec![8; 1], sliding_window: 0, freq_base_swa: 0.0, n_rot_swa: 0,
            yarn_factor: 0.0, yarn_orig: 0, yarn_beta_fast: 32.0, yarn_beta_slow: 1.0,
            yarn_attn_factor: 1.0, gating_sigmoid: false, expert_scale: 1.0, n_dense_lead: 0, n_nextn: 0,
        }
    }

    /// Weight blocks with arbitrary codes and sub-scales and small, finite block scales.
    fn blocks(ty: u32, n_values: usize, rng: &mut u64) -> Vec<u8> {
        let mut byte = || { *rng ^= *rng << 13; *rng ^= *rng >> 7; *rng ^= *rng << 17; (*rng >> 32) as u8 };
        let mut v: Vec<u8> = (0..ferric_gguf::type_size(ty, n_values).unwrap()).map(|_| byte()).collect();
        let (block, scales): (usize, &[usize]) = match ty { 8 => (34, &[0]), 12 => (144, &[0, 2]), 14 => (210, &[208]), _ => panic!("type {ty}") };
        for b in v.chunks_exact_mut(block) { for &at in scales { let h = 0x1000u16 | (u16::from_le_bytes([b[at], b[at + 1]]) & 0x03ff); b[at..at + 2].copy_from_slice(&h.to_le_bytes()); } }
        v
    }

    fn noise(n: usize, rng: &mut u64) -> Vec<f32> {
        (0..n).map(|_| { *rng ^= *rng << 13; *rng ^= *rng >> 7; *rng ^= *rng << 17; ((*rng >> 40) as f32 / (1u64 << 23) as f32) - 1.0 }).collect()
    }

    /// The same layer both ways: a slab (today's packed path) and the file's own spans.
    fn both(ctx: &Arc<Context>, (gt, dt): (u32, u32), c: &Cfg, dir: &std::path::Path) -> (MoeFfn, MoeFfn) {
        let (ne, eff, d) = (c.n_expert, c.expert_ff, c.n_embd);
        let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ ((gt as u64) << 8) ^ dt as u64;
        let mut w = GgufWriter::new("qwen35moe");
        w.tensor_f32("blk.0.ffn_gate_inp.weight", &[d as u64, ne as u64], &noise(d * ne, &mut rng));
        for (n, ty, dims) in [("gate", gt, [d, eff, ne]), ("up", gt, [d, eff, ne]), ("down", dt, [eff, d, ne])] {
            w.tensor(&format!("blk.0.ffn_{n}_exps.weight"), &dims.map(|x| x as u64), ty, blocks(ty, d * eff * ne, &mut rng));
        }
        let path = dir.join(format!("moe-{gt}-{dt}-{ne}.gguf"));
        w.write_to(&path).expect("write the layer");
        let g = ferric_gguf::GgufFile::open(path.to_str().unwrap()).expect("open it");
        let load = |mode: &str| { set_file_weights(mode); match load_ffn(ctx, &g, 0, c, None).expect("load") { Ffn::Moe(m) => m, _ => panic!("not a mixture") } };
        let (slab, filed) = (load("off"), load("on"));
        set_file_weights("off");
        assert!(matches!(slab.experts, MoeExperts::Slab { .. } | MoeExperts::Slab8 { .. }), "the packed side is not a slab");
        assert!(matches!(&filed.experts, MoeExperts::File(v) if v.iter().all(|e| e.file_spans().count() == 3)), "the other side is not in the file");
        (slab, filed)
    }

    /// A mixture read from the file gives the slab path's rows, bit for bit: same router, same
    /// choice, same sums in the same order; for each pair of formats a slab carries, for one row and
    /// for many, held freely and held to less than one row's experts.
    ///
    /// `FERRIC_MOE_TIME=1` also times one row through a layer of a real model's size.
    #[test]
    #[ignore = "opens the GPU: run it under the host's GPU lock"]
    fn experts_in_the_file_give_the_slabs_bits() {
        let ctx = Arc::new(pollster::block_on(Context::new()).expect("a GPU"));
        let dir = std::env::temp_dir().join(format!("ferric-file-moe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let c = cfg(32, 4, 256, 512);
        let dims = MoeDims { d: c.n_embd, expert_ff: c.expert_ff, shared_ff: 0 };
        let mut rng = 77u64;
        for ty in [(12, 14), (12, 12), (8, 8)] {
            let (slab, filed) = both(&ctx, ty, &c, &dir);
            for budget in [None, Some(1u64 << 20)] {
                ferric_tensor::filew::set_budget(budget);
                for t in [1usize, 7, 40] {
                    let h = Tensor::from_vec(&ctx, &noise(t * c.n_embd, &mut rng), &[t, c.n_embd]);
                    let a = pollster::block_on(slab.forward(&ctx, &h, dims).to_vec());
                    let b = pollster::block_on(filed.forward(&ctx, &h, dims).to_vec());
                    assert_eq!(a.len(), t * c.n_embd);
                    assert!(a.iter().all(|x| x.is_finite()) && a.iter().any(|&x| x != 0.0), "{ty:?}: not a usable comparison");
                    let differ = a.iter().zip(&b).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
                    assert_eq!(differ, 0, "{ty:?}, {t} rows, bound {budget:?}: {differ} of {} outputs differ", a.len());
                }
            }
        }
        ferric_tensor::filew::set_budget(None);
        if std::env::var_os("FERRIC_MOE_TIME").is_some() {
            let c = cfg(128, 8, 512, 2048);
            let dims = MoeDims { d: c.n_embd, expert_ff: c.expert_ff, shared_ff: 0 };
            for ty in [(12, 14), (12, 12), (8, 8)] {
                let (slab, filed) = both(&ctx, ty, &c, &dir);
                let rows: Vec<Tensor> = (0..8).map(|_| Tensor::from_vec(&ctx, &noise(c.n_embd, &mut rng), &[1, c.n_embd])).collect();
                let run = |m: &MoeFfn, i: usize| { let t = std::time::Instant::now(); pollster::block_on(m.forward(&ctx, &rows[i % 8], dims).to_vec()); t.elapsed().as_secs_f64() * 1e3 };
                let (mut a, mut b) = (Vec::new(), Vec::new());
                for i in 0..120 { let (p, q) = (run(&slab, i), run(&filed, i)); if i >= 20 { a.push(p); b.push(q); } }
                a.sort_by(f64::total_cmp); b.sort_by(f64::total_cmp);
                println!("one row, 8 of 128 experts, types {ty:?}: slab {:.3} ms, from the file {:.3} ms (medians of 100, taken in turn)", a[50], b[50]);
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
