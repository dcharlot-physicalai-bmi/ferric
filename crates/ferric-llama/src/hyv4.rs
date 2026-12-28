//! **Tencent Hy4 (`hyv4`)** — 770B total, 49B active, 1M context, and supported by no upstream
//! runtime.
//!
//! `llama.cpp` does not have this architecture; the published GGUFs ship with two out-of-tree
//! patches. So this is not a port: it is an independent implementation from the format, and it is
//! what lets Ferric load a checkpoint nothing else can.
//!
//! ## What the architecture actually is
//!
//! DeepSeek-V3's MLA with three grafts, and one of them is genuinely new:
//!
//! * **Hyper-connections** ([`crate::hc`]) — the single residual stream becomes four, read down to
//!   one vector before each sublayer by a learned gate and written back into all four by another.
//!   Algebraically a rank-4 factorised DenseNet over sublayer outputs.
//! * **Gated MLA with a learnable sink** — the attention output is gated elementwise by a
//!   projection of the *layer input*, and each head carries one raw sink logit so its attention sums
//!   to strictly less than one.
//! * **DeepSeek Sparse Attention** ([`crate::dsa`]) — a cheap 32-head indexer scores every position
//!   and only the best `top_k` enter the real attention. Only 21 of 78 layers own indexer weights;
//!   the rest reuse the most recent preceding full layer's selection.
//!
//! plus DeepSeekMoE (256 routed + 1 shared, sigmoid gating, an expert bias used for selection) with
//! a **clamped** SwiGLU, and Q-LoRA + absorbed MLA, both of which `deepseek2` refuses.
//!
//! ## What is verified, and what a green test here does not mean
//!
//! Every component is verified on its own: the hyper-connection closed form and both absorption
//! folds exactly over GF(2⁶¹−1), the sink's softmax against its definition, the indexer's schedule
//! by bounded model checking for every `is_full` pattern, the quant formats by Kani plus an
//! interop check against Tencent's own published weights. See `VERIFICATION.md`.
//!
//! ⛔ **What is NOT verified is this file against the real model.** The smallest published
//! checkpoint is 213.66 GiB, so nothing in this file's own tests has ever seen the
//! trained weights. The test in `examples/hyv4_synthetic.rs` writes a tiny checkpoint and runs a
//! forward pass through it, which proves the WIRING — that the pieces compose, the tensor names
//! resolve, the shapes agree end to end. It cannot prove fidelity to Tencent's model, because the
//! same convention used to write the file is used to read it back. Those are different claims and
//! this file does not blur them.

use crate::dsa::{Indexer, IndexSchedule, IndexerCfg, IndexerWeights};
use crate::hc::{Hc, HcConfig, HcGate, HcHead};
use crate::mla::{CachePolicy, KvUp, Mla, MlaCache, MlaConfig, MlaWeights, Proj, QProj};
use ferric_core::Context;
use ferric_gguf::{backed::GgufBacked, GgufSource, Meta};
use ferric_tensor::{dtype::QMatrix, Tensor};
use std::sync::Arc;

/// Everything `hyv4.*` puts in the GGUF KV block, read once at load.
#[derive(Debug, Clone)]
pub struct Cfg {
    pub n_layer: usize,
    pub d: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_vocab: usize,
    pub eps: f32,
    /// `attention.key_length_mla` = qk_nope + qk_rope. The 576-wide `key_length` is the CACHE row
    /// (kv_lora + rope), a different quantity that happens to live under a similar key.
    pub qk_head: usize,
    pub qk_rope: usize,
    pub v_head: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub rope_base: f32,
    pub dense_lead: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub expert_ff: usize,
    pub routed_scale: f32,
    pub expert_norm: bool,
    pub sigmoid_gate: bool,
    /// Per-layer SwiGLU clamp. The GGUF carries 78 of these and they are all 10.0, but it is an
    /// array and reading it as a scalar would silently take layer 0's value for every layer.
    pub swiglu_clamp: Vec<f32>,
    pub hc: usize,
    pub hc_eps: f32,
    pub hc_magnitude: f32,
    pub idx_heads: usize,
    pub idx_head_dim: usize,
    pub idx_top_k: usize,
    pub idx_is_full: Vec<bool>,
}

impl Cfg {
    pub fn from_gguf(g: &impl GgufSource) -> Result<Cfg, String> {
        let md = g.metadata();
        let arch = match md.get("general.architecture") {
            Some(Meta::Str(s)) => s.clone(),
            _ => return Err("no general.architecture".into()),
        };
        if arch != "hyv4" { return Err(format!("not a hyv4 checkpoint: architecture is '{arch}'")) }
        crate::arch::rope_scaling(md, &arch, &[])?;
        // ⛔ ACCEPT BOTH SIGNAGES. GGUF's numeric KV tags distinguish signed from unsigned, and a
        // writer picks whichever it likes for a count that is never negative. Tencent's file stores
        // `indexer.is_full` as **I32**; reading only `Meta::U` silently produced an all-false
        // schedule, which `IndexSchedule::new` then refused — this loader rejected the real
        // checkpoint outright. The synthetic test could not catch it because that file was written
        // with `kv_arr_u32`: the same convention on both sides, cancelling.
        let u = |k: &str| -> Result<usize, String> {
            match md.get(&format!("hyv4.{k}")) {
                Some(Meta::U(v)) => Ok(*v as usize),
                Some(Meta::I(v)) if *v >= 0 => Ok(*v as usize),
                _ => Err(format!("hyv4.{k} missing or not a non-negative integer")),
            }
        };
        let f = |k: &str| -> Result<f32, String> {
            match md.get(&format!("hyv4.{k}")) {
                Some(Meta::F(v)) => Ok(*v as f32),
                Some(Meta::U(v)) => Ok(*v as f32),
                Some(Meta::I(v)) => Ok(*v as f32),
                _ => Err(format!("hyv4.{k} missing or not a number")),
            }
        };
        let arr_f = |k: &str| -> Result<Vec<f32>, String> {
            match md.get(&format!("hyv4.{k}")) {
                Some(Meta::Arr(v)) => v.iter().map(|m| match m {
                    Meta::F(x) => Ok(*x as f32), Meta::U(x) => Ok(*x as f32), Meta::I(x) => Ok(*x as f32),
                    _ => Err(format!("hyv4.{k} has a non-numeric element")),
                }).collect(),
                _ => Err(format!("hyv4.{k} missing or not an array")),
            }
        };
        let arr_b = |k: &str| -> Result<Vec<bool>, String> {
            match md.get(&format!("hyv4.{k}")) {
                Some(Meta::Arr(v)) => v.iter().map(|m| match m {
                    Meta::U(x) => Ok(*x != 0),
                    Meta::I(x) => Ok(*x != 0),
                    Meta::Bool(b) => Ok(*b),
                    // Never default to false here: an unreadable flag that reads as "not full"
                    // produces a schedule that is wrong rather than a load that fails.
                    _ => Err(format!("hyv4.{k} has an element that is not a flag")),
                }).collect(),
                _ => Err(format!("hyv4.{k} missing or not an array")),
            }
        };

        let n_layer = u("block_count")?;
        let swiglu_clamp = arr_f("swiglu_clamp_exp").unwrap_or_else(|_| vec![f32::INFINITY; n_layer]);
        let idx_is_full = arr_b("attention.indexer.is_full")?;
        if idx_is_full.len() != n_layer {
            return Err(format!("indexer.is_full has {} entries for {n_layer} blocks", idx_is_full.len()));
        }
        if swiglu_clamp.len() != n_layer {
            return Err(format!("swiglu_clamp_exp has {} entries for {n_layer} blocks", swiglu_clamp.len()));
        }
        Ok(Cfg {
            n_layer,
            d: u("embedding_length")?,
            n_ff: u("feed_forward_length")?,
            n_head: u("attention.head_count")?,
            n_vocab: u("vocab_size").or_else(|_| u("context_length").map(|_| 0)).unwrap_or(0),
            eps: f("attention.layer_norm_rms_epsilon")?,
            qk_head: u("attention.key_length_mla")?,
            qk_rope: u("rope.dimension_count")?,
            v_head: u("attention.value_length_mla")?,
            q_lora_rank: u("attention.q_lora_rank")?,
            kv_lora_rank: u("attention.kv_lora_rank")?,
            rope_base: f("rope.freq_base").unwrap_or(10_000_000.0),
            dense_lead: u("leading_dense_block_count").unwrap_or(1),
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            n_expert_shared: u("expert_shared_count").unwrap_or(1),
            expert_ff: u("expert_feed_forward_length")?,
            routed_scale: f("expert_weights_scale").unwrap_or(1.0),
            expert_norm: match md.get("hyv4.expert_weights_norm") {
                Some(Meta::Bool(b)) => *b, Some(Meta::U(v)) => *v != 0, Some(Meta::I(v)) => *v != 0, _ => false },
            // Gating function 2 is sigmoid; anything else here is softmax, and the two differ by
            // more than a nonlinearity — sigmoid gating does not normalise across experts.
            sigmoid_gate: matches!(md.get("hyv4.expert_gating_func"), Some(Meta::U(2)) | Some(Meta::I(2))),
            swiglu_clamp,
            hc: u("hyper_connection.count")?,
            hc_eps: f("hyper_connection.epsilon").unwrap_or(1e-6),
            hc_magnitude: f("hyper_connection.magnitude").unwrap_or(2.0),
            idx_heads: u("attention.indexer.head_count")?,
            idx_head_dim: u("attention.indexer.key_length")?,
            idx_top_k: u("attention.indexer.top_k")?,
            idx_is_full,
        })
    }

    /// The non-positional half of a query/key head.
    pub fn qk_nope(&self) -> usize { self.qk_head - self.qk_rope }
    /// Floats the KV cache holds per position per layer: the latent plus the one shared RoPE key.
    pub fn cache_floats(&self) -> usize { self.kv_lora_rank + self.qk_rope }
}

enum Ffn {
    Dense { gate: QMatrix, up: QMatrix, down: QMatrix },
    Moe {
        router: QMatrix, bias: Option<Vec<f32>>,
        /// One `QMatrix` per expert per projection, sliced out of the stacked slab at load.
        ///
        /// ⛔ NOT the fused expert-major slab `deepseek2` uses. That path runs one batched kernel
        /// over every routed expert and requires Q4_K; hyv4's published checkpoint stores its
        /// experts as STQ1_0, IQ2_XXS and IQ3_XXS, none of which has an indexed-expert kernel. A
        /// fused path would therefore refuse the real model outright. Slicing per expert keeps the
        /// weights at their on-disk size, works for every quant type Ferric reads, and costs one
        /// dispatch per routed expert instead of one per layer. That is the capability/throughput
        /// trade taken deliberately: a slow forward that runs beats a fast one that cannot load.
        gate: Vec<QMatrix>, up: Vec<QMatrix>, down: Vec<QMatrix>,
        sh_gate: QMatrix, sh_up: QMatrix, sh_down: QMatrix,
    },
}

/// One hyv4 block's weights. Public because [`BlockRef`] hands one out — a streamed block is owned
/// by the caller for the length of a step, and that drop is the eviction.
pub struct Block {
    hc_attn: HcGate,
    hc_ffn: HcGate,
    attn_norm: Tensor,
    ffn_norm: Tensor,
    mla: Mla,
    /// Present only on the 21 `is_full` layers; the others reuse a preceding selection.
    indexer: Option<Indexer>,
    ffn: Ffn,
}

pub struct Hyv4 {
    pub cfg: Cfg,
    ctx: Arc<Context>,
    tok_embd: Tensor,
    /// Resident blocks. **Empty when streaming** — `stream` builds them on demand instead.
    blocks: Vec<Block>,
    /// Present when the model was opened with [`Hyv4::load_streaming`].
    stream: Option<Hyv4Stream>,
    hc: Hc,
    head: HcHead,
    output_norm: Tensor,
    output: QMatrix,
    schedule: IndexSchedule,
}

/// Decode state for a whole hyv4 model: one [`MlaCache`] per layer, plus the indexer's key cache.
///
/// ⭐ **The index cache is allocated per FULL layer, not per layer.** Only the 21 `is_full` layers of
/// 78 ever write an indexer key; the rest reuse a preceding layer's selection through
/// [`IndexSchedule::source`]. Reserving one slot per block would be 20.9 GiB per sequence at the
/// published 1M context against 5.63 GiB — the sharing schedule is not a micro-optimisation, it is
/// most of the cache.
pub struct Hyv4Cache {
    mla: Vec<MlaCache>,
    /// Indexed by layer; `Some` only where the schedule says that layer owns an indexer.
    index_keys: Vec<Option<Tensor>>,
    n_past: usize,
}

impl Hyv4Cache {
    /// Sized from the model's own schedule, so it cannot disagree with it.
    pub fn new(m: &Hyv4) -> Result<Hyv4Cache, String> {
        let mla = (0..m.cfg.n_layer)
            .map(|_| MlaCache::new(CachePolicy::Latent))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Hyv4Cache {
            mla,
            index_keys: (0..m.cfg.n_layer).map(|il| if m.schedule.is_full(il) { Some(Tensor::from_vec(&m.ctx, &[], &[0, m.cfg.idx_head_dim])) } else { None }).collect(),
            n_past: 0,
        })
    }
    /// Positions already consumed.
    pub fn len(&self) -> usize { self.n_past }
    pub fn is_empty(&self) -> bool { self.n_past == 0 }
    /// How many layers actually hold an index cache — the schedule's own count, checked.
    pub fn index_slots(&self) -> usize { self.index_keys.iter().filter(|k| k.is_some()).count() }
}


/// A [`GgufSource`] over one block's fetched run.
///
/// Mirrors `stream::LayerBytes`, which is private and typed into a `LayerStream` that is itself
/// typed to qwen3's `Layer` and calls `qwen3::build_layer` directly. Generalising that would touch
/// the one streaming path with a measured budget table behind it; this is forty lines that touch
/// nothing.
struct BlockBytes<'a> {
    inner: &'a GgufBacked,
    run_start: u64,
    bytes: &'a [u8],
}

impl BlockBytes<'_> {
    /// Byte range of `name` inside the fetched run, if it belongs to this block.
    fn local(&self, name: &str) -> Option<(usize, usize)> {
        let t = self.inner.tensor(name)?;
        let abs = self.inner.data_start() + t.offset;
        let n: usize = t.dims.iter().product::<u64>() as usize;
        let sz = ferric_gguf::type_size(t.ggml_type, n).ok()?;
        let off = abs.checked_sub(self.run_start)? as usize;
        (off + sz <= self.bytes.len()).then_some((off, sz))
    }
}

impl GgufSource for BlockBytes<'_> {
    fn metadata(&self) -> &std::collections::HashMap<String, Meta> { self.inner.metadata() }
    fn tensor(&self, n: &str) -> Option<&ferric_gguf::TensorInfo> { self.inner.tensor(n) }
    fn raw(&self, n: &str) -> Result<Vec<u8>, String> {
        match self.local(n) {
            Some((o, sz)) => Ok(self.bytes[o..o + sz].to_vec()),
            // Not part of this run: the embedding table, the output head, the hc head.
            None => self.inner.raw(n),
        }
    }
    fn dequant(&self, n: &str) -> Result<Vec<f32>, String> {
        match self.local(n) {
            Some((o, sz)) => {
                let t = self.tensor(n).ok_or("missing tensor")?;
                let count: usize = t.dims.iter().product::<u64>() as usize;
                ferric_gguf::deq_raw(&self.bytes[o..o + sz], count, t.ggml_type)
            }
            None => self.inner.dequant(n),
        }
    }
}

/// Everything needed to rebuild a hyv4 block on demand.
pub struct Hyv4Stream {
    src: GgufBacked,
    cache: std::cell::RefCell<ferric_tier::LayerCache>,
    backing: Arc<dyn ferric_tier::Backing + Send + Sync>,
    runs: Vec<ferric_tier::LayerDesc>,
    /// Blocks rebuilt so far. A counter, not a cache — reported so a caller sees the cost it pays.
    pub rebuilds: std::cell::Cell<u64>,
}

impl Hyv4Stream {
    pub fn rebuilds(&self) -> u64 { self.rebuilds.get() }
    /// Bytes the tier holds resident for block weights.
    pub fn resident_bytes(&self) -> u64 { self.cache.borrow().plan().spent }
}

/// A block for one forward step: borrowed when resident, owned when streamed.
pub enum BlockRef<'a> {
    Borrowed(&'a Block),
    Built(Block),
}

impl std::ops::Deref for BlockRef<'_> {
    type Target = Block;
    fn deref(&self) -> &Block {
        match self { BlockRef::Borrowed(b) => b, BlockRef::Built(b) => b }
    }
}

/// Env-gated tensor dump for bisecting against llama.cpp's `llama-eval-callback`, whose
/// `common_debug_cb_eval` lines carry comparable names (`embd`, `hc_init`, `attn_norm-N`,
/// `attn_out-N`, `ffn_out-N`). Set `FERRIC_DUMP=<block index>`; `FERRIC_DUMP=-1` dumps
/// pre-block tensors only, which is enough to localise an embedding or tokenizer difference
/// without paying for a 78-block forward.
///
/// ⚠ Prints the SUM as well as the head values. Ferric agrees with Tencent's implementation on a
/// synthetic checkpoint and DISAGREES on the real weights (sum -208343.8 against -377666.7 on the
/// same five tokens), so what is wanted is the first stage where they part — and a mean or a range
/// can match while a permutation hides underneath, which is why the head values are printed too.
pub(crate) fn dump(tag: &str, il: i64, t: &Tensor) {
    let Ok(want) = std::env::var("FERRIC_DUMP") else { return };
    // `FERRIC_DUMP=all` prints EVERY block, which is what a bisect over 78 of them actually wants:
    // one run yields the whole curve, and the first block whose sum departs from the reference's is
    // the answer. At ~250 s per run on the real checkpoint, one-block-at-a-time is not a search.
    if want != "all" && want.parse::<i64>().ok() != Some(il) { return }
    let v = pollster::block_on(t.to_vec());
    let (mut mn, mut mx, mut sum, mut sum_abs) = (f32::MAX, f32::MIN, 0f64, 0f64);
    for &x in &v { mn = mn.min(x); mx = mx.max(x); sum += x as f64; sum_abs += (x as f64).abs() }
    let head: Vec<String> = v.iter().take(6).map(|x| format!("{x:+.5}")).collect();
    // ⚠ `sum` CANCELS. Two tensors whose sums agree to 1e-5 can differ by 1e-3 per element, and this
    // comparison was flattered by exactly that: hyv4's per-block l_out sums matched to 8.4e-6 while
    // `result_norm` was 1e-3 out per element. `sum_abs` does not cancel, so it is the number that
    // says whether the VALUES agree rather than whether their errors offset.
    println!("  [{il}] {tag:<12} {:?} n={} sum {sum:+.4} sum_abs {sum_abs:.4} min {mn:+.5} max {mx:+.5}\n               {}",
             t.shape, v.len(), head.join(" "));
    // ⚠ THE LAST ROW, SEPARATELY. llama.cpp's eval-callback prints head tensors for the LAST TOKEN
    // only ({6144, 1}), while these are [seq, d]. Comparing a 5-token sum against a 1-token sum is
    // the same error as comparing `ffn_out` against `ffn_moe_out` — a plausible number that is not
    // the same quantity.
    if t.shape.len() == 2 && t.shape[0] > 1 {
        let (rows, cols) = (t.shape[0], t.shape[1]);
        let last = &v[(rows - 1) * cols..];
        let s: f64 = last.iter().map(|x| *x as f64).sum();
        let h: Vec<String> = last.iter().take(3).map(|x| format!("{x:+.5}")).collect();
        println!("               last row: sum {s:+.6}  {}", h.join(" "));
    }
}

/// Build one hyv4 block from a weight source.
///
/// **Extracted from `Hyv4::load` unchanged**, for the reason `qwen3::build_layer` gives: every
/// weight here goes through `GgufSource`, so a block can equally be built from bytes a tier has
/// just fetched. That is the property that makes streaming a matter of swapping the source rather
/// than rewriting the model — and streaming is what a 213.66 GiB checkpoint needs, because loading
/// it whole peaks past 250 GiB and the kernel kills it on a 256 GiB machine.
pub fn build_block(
    ctx: &Arc<Context>,
    g: &impl GgufSource,
    cfg: &Cfg,
    schedule: &IndexSchedule,
    il: usize,
) -> Result<Block, String> {
    let qm = |name: &str| -> Result<QMatrix, String> {
        let t = g.tensor(name).ok_or_else(|| format!("missing {name}"))?;
        let (ty, rows, cols) = (t.ggml_type, t.dims[1] as usize, t.dims[0] as usize);
        if QMatrix::block_bytes(ty).is_some() {
            QMatrix::from_bytes(ctx, &g.raw(name)?, ty, rows, cols)
        } else {
            Ok(QMatrix::from_dense(ctx, &g.dequant(name)?, rows, cols))
        }
    };
    let ft = |name: &str, shape: &[usize]| -> Result<Tensor, String> {
        let v = g.dequant(name)?;
        let want: usize = shape.iter().product();
        if v.len() != want {
            return Err(format!("{name}: {} elements for shape {shape:?} ({want})", v.len()));
        }
        Ok(Tensor::from_vec(ctx, &v, shape))
    };
    // ⚠ The MLA projections load DENSE, not as QMatrix: `MlaWeights` consumes `Tensor` and the
    // absorbed path needs `matmul_bt`. On the 770B that is a real memory cost and the right fix
    // is a packed MLA path; it is not a correctness issue and it is not what this file is for.
    //
    // ⚠ A 2-D GGUF weight is ne = [in, out]; Ferric wants [out, in]. A 3-D one is
    // ne = [a, b, heads] and reverses whole. Getting this backwards is the transposition class
    // of bug: right element count, wrong arrangement, fluent output.
    let ft3 = |name: &str, a: usize, b: usize, h: usize| -> Result<Tensor, String> { ft(name, &[h, b, a]) };

    let (hc, d) = (cfg.hc, cfg.d);
        let b = |s: &str| format!("blk.{il}.{s}");
        let dense = il < cfg.dense_lead;
        for t in Hyv4::required_block_tensors(schedule.is_full(il), dense) {
            if g.tensor(&b(t)).is_none() {
                return Err(format!("block {il} is missing {t}; hyv4 requires it \
                                    ({} layer, {} FFN)",
                                   if schedule.is_full(il) { "indexer" } else { "shared-index" },
                                   if dense { "dense" } else { "MoE" }));
            }
        }

        let hcg = |half: &str| -> Result<HcGate, String> {
            Ok(HcGate {
                fn_w: ft(&b(&format!("hc_{half}_fn.weight")), &[2 * hc, hc * d])?,
                base: ft(&b(&format!("hc_{half}_base.weight")), &[2 * hc])?,
                scale: {
                    let s = g.dequant(&b(&format!("hc_{half}_scale.weight")))?;
                    if s.len() != 2 { return Err(format!("hc_{half}_scale has {} entries, want 2", s.len())) }
                    [s[0], s[1]]
                },
            })
        };

        let mla = Mla::new(
            MlaConfig {
                n_heads: cfg.n_head,
                qk_nope_dim: cfg.qk_nope(),
                qk_rope_dim: cfg.qk_rope,
                v_head_dim: cfg.v_head,
                kv_lora_rank: cfg.kv_lora_rank,
                // hyv4 writes no YaRN keys, so the scale is the plain 1/sqrt(qk_head) --
                // over the FULL head width, not the 576-wide dot the absorbed path takes.
                scaling: 1.0 / (cfg.qk_head as f32).sqrt(),
                eps: cfg.eps,
                rope_interleaved: true,
            },
            MlaWeights {
                q: QProj::LowRank {
                    a: ft(&b("attn_q_a.weight"), &[cfg.q_lora_rank, d])?,
                    a_norm: ft(&b("attn_q_a_norm.weight"), &[cfg.q_lora_rank])?,
                    b: ft(&b("attn_q_b.weight"), &[cfg.n_head * cfg.qk_head, cfg.q_lora_rank])?,
                },
                kv_a_proj_with_mqa: ft(&b("attn_kv_a_mqa.weight"), &[cfg.kv_lora_rank + cfg.qk_rope, d])?,
                kv_a_layernorm: ft(&b("attn_kv_a_norm.weight"), &[cfg.kv_lora_rank])?,
                kv_up: KvUp::Absorbed {
                    k_b: ft3(&b("attn_k_b.weight"), cfg.qk_nope(), cfg.kv_lora_rank, cfg.n_head)?,
                    v_b: ft3(&b("attn_v_b.weight"), cfg.kv_lora_rank, cfg.v_head, cfg.n_head)?,
                },
                // ⭐ PACKED, not dense. These two are 100.7M elements each; as f32 they were
                // 62 GiB across the stack and put the 770B at 276.7 GiB against 256 GiB of RAM.
                // `matmul_q` and `matmul_bt` are both y = x·Wᵀ, so this is storage only.
                o_proj: Proj::Packed(qm(&b("attn_output.weight"))?),
                gate_proj: Some(Proj::Packed(qm(&b("attn_gate.weight"))?)),
                sinks: Some(ft(&b("attn_sinks.weight"), &[cfg.n_head])?),
            },
        );

        let indexer = if schedule.is_full(il) {
            Some(Indexer::new(
                IndexerCfg {
                    n_heads: cfg.idx_heads,
                    head_dim: cfg.idx_head_dim,
                    rope_dim: cfg.qk_rope,
                    top_k: cfg.idx_top_k,
                    eps: cfg.eps,
                    rope_interleaved: true,
                },
                IndexerWeights {
                    q_b: ft(&b("indexer.attn_q_b.weight"), &[cfg.idx_heads * cfg.idx_head_dim, cfg.q_lora_rank])?,
                    k: ft(&b("indexer.attn_k.weight"), &[cfg.idx_head_dim, d])?,
                    k_norm_w: ft(&b("indexer.k_norm.weight"), &[cfg.idx_head_dim])?,
                    k_norm_b: ft(&b("indexer.k_norm.bias"), &[cfg.idx_head_dim])?,
                    proj: ft(&b("indexer.proj.weight"), &[cfg.idx_heads, d])?,
                },
            ))
        } else { None };

        let ffn = if dense {
            Ffn::Dense { gate: qm(&b("ffn_gate.weight"))?, up: qm(&b("ffn_up.weight"))?, down: qm(&b("ffn_down.weight"))? }
        } else {
            // Slice a stacked [n_expert, rows, cols] slab into one QMatrix per expert.
            let slab = |name: &str| -> Result<Vec<QMatrix>, String> {
                let t = g.tensor(name).ok_or_else(|| format!("missing {name}"))?;
                let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
                let raw = g.raw(name)?;
                let per = rows * ferric_gguf::type_size(t.ggml_type, cols)?;
                if raw.len() != per * cfg.n_expert {
                    return Err(format!("{name}: {} bytes for {} experts of {per}", raw.len(), cfg.n_expert));
                }
                (0..cfg.n_expert).map(|e| {
                    let bytes = &raw[e * per..(e + 1) * per];
                    if QMatrix::block_bytes(t.ggml_type).is_some() {
                        QMatrix::from_bytes(ctx, bytes, t.ggml_type, rows, cols)
                    } else {
                        let v = ferric_gguf::deq_raw(bytes, rows * cols, t.ggml_type)?;
                        Ok(QMatrix::from_dense(ctx, &v, rows, cols))
                    }
                }).collect()
            };
            Ffn::Moe {
                router: qm(&b("ffn_gate_inp.weight"))?,
                bias: match g.tensor(&b("exp_probs_b.bias")) {
                    Some(_) => Some(g.dequant(&b("exp_probs_b.bias"))?),
                    None => None,
                },
                gate: slab(&b("ffn_gate_exps.weight"))?,
                up: slab(&b("ffn_up_exps.weight"))?,
                down: slab(&b("ffn_down_exps.weight"))?,
                sh_gate: qm(&b("ffn_gate_shexp.weight"))?,
                sh_up: qm(&b("ffn_up_shexp.weight"))?,
                sh_down: qm(&b("ffn_down_shexp.weight"))?,
            }
        };

    Ok(Block {
        hc_attn: hcg("attn")?, hc_ffn: hcg("ffn")?,
        attn_norm: ft(&b("attn_norm.weight"), &[d])?,
        ffn_norm: ft(&b("ffn_norm.weight"), &[d])?,
        mla, indexer, ffn,
    })
}

impl Hyv4 {
    /// Bytes one sequence's state may take once it has been fed `n` tokens, at f32 (`FERRIC_KVQ` takes
    /// less). `examples/fit_state.rs` holds this against what a real sequence is charged.
    pub fn state_bytes(&self, n: usize) -> u64 {
        let c = &self.cfg;
        let index = c.idx_is_full.iter().filter(|f| **f).count() * c.idx_head_dim;
        ((c.n_layer * (c.kv_lora_rank + c.qk_rope) + index) * n * 4) as u64
    }

    /// Every tensor this loader will ask for, with the dims it expects, in **GGUF `ne` order**
    /// (`ne0` fastest — a `[out, in]` matrix appears as `[in, out]`).
    ///
    /// This is the loader's own expectations, not a second copy of them: `load` resolves the same
    /// names, and `examples/hyv4_validate.rs` checks this table against a real published header. A
    /// shape stated here and read differently there is the transposition class of bug, and it is
    /// the one thing about a format that a synthetic checkpoint can never catch — writing and
    /// reading with the same wrong convention cancels.
    pub fn expected_tensors(cfg: &Cfg, schedule: &IndexSchedule) -> Vec<(String, Vec<u64>)> {
        let (d, h) = (cfg.d as u64, cfg.n_head as u64);
        let (qk, vh) = (cfg.qk_head as u64, cfg.v_head as u64);
        let (ql, kvl, rope) = (cfg.q_lora_rank as u64, cfg.kv_lora_rank as u64, cfg.qk_rope as u64);
        let (hc, nope) = (cfg.hc as u64, cfg.qk_nope() as u64);
        let (ne, eff, ff) = (cfg.n_expert as u64, cfg.expert_ff as u64, cfg.n_ff as u64);
        let mut v: Vec<(String, Vec<u64>)> = vec![
            ("token_embd.weight".into(), vec![d, cfg.n_vocab as u64]),
            ("output.weight".into(), vec![d, cfg.n_vocab as u64]),
            ("output_norm.weight".into(), vec![d]),
            ("output_hc_fn.weight".into(), vec![hc * d, hc]),
            ("output_hc_base.weight".into(), vec![hc]),
            ("output_hc_scale.weight".into(), vec![1]),
        ];
        for il in 0..cfg.n_layer {
            let b = |s: &str| format!("blk.{il}.{s}");
            v.extend([
                (b("attn_norm.weight"), vec![d]),
                (b("ffn_norm.weight"), vec![d]),
                (b("attn_q_a.weight"), vec![d, ql]),
                (b("attn_q_a_norm.weight"), vec![ql]),
                (b("attn_q_b.weight"), vec![ql, h * qk]),
                (b("attn_kv_a_mqa.weight"), vec![d, kvl + rope]),
                (b("attn_kv_a_norm.weight"), vec![kvl]),
                (b("attn_k_b.weight"), vec![nope, kvl, h]),
                (b("attn_v_b.weight"), vec![kvl, vh, h]),
                (b("attn_gate.weight"), vec![d, h * vh]),
                (b("attn_output.weight"), vec![h * vh, d]),
                (b("attn_sinks.weight"), vec![h]),
                (b("hc_attn_fn.weight"), vec![hc * d, 2 * hc]),
                (b("hc_attn_base.weight"), vec![2 * hc]),
                (b("hc_attn_scale.weight"), vec![2]),
                (b("hc_ffn_fn.weight"), vec![hc * d, 2 * hc]),
                (b("hc_ffn_base.weight"), vec![2 * hc]),
                (b("hc_ffn_scale.weight"), vec![2]),
            ]);
            if schedule.is_full(il) {
                let (ih, idk) = (cfg.idx_heads as u64, cfg.idx_head_dim as u64);
                v.extend([
                    (b("indexer.attn_q_b.weight"), vec![ql, ih * idk]),
                    (b("indexer.attn_k.weight"), vec![d, idk]),
                    (b("indexer.k_norm.weight"), vec![idk]),
                    (b("indexer.k_norm.bias"), vec![idk]),
                    (b("indexer.proj.weight"), vec![d, ih]),
                ]);
            }
            if il < cfg.dense_lead {
                v.extend([
                    (b("ffn_gate.weight"), vec![d, ff]),
                    (b("ffn_up.weight"), vec![d, ff]),
                    (b("ffn_down.weight"), vec![ff, d]),
                ]);
            } else {
                v.extend([
                    (b("ffn_gate_inp.weight"), vec![d, ne]),
                    // Optional in `load` (a checkpoint may route without a selection bias) but
                    // present on every MoE block of the published file, so it belongs here: a
                    // tensor the loader reads and the table omits shows up as "never read".
                    (b("exp_probs_b.bias"), vec![ne]),
                    (b("ffn_gate_exps.weight"), vec![d, eff, ne]),
                    (b("ffn_up_exps.weight"), vec![d, eff, ne]),
                    (b("ffn_down_exps.weight"), vec![eff, d, ne]),
                    (b("ffn_gate_shexp.weight"), vec![d, eff]),
                    (b("ffn_up_shexp.weight"), vec![d, eff]),
                    (b("ffn_down_shexp.weight"), vec![eff, d]),
                ]);
            }
        }
        v
    }

    /// The tensor names this architecture requires, as they appear in the published checkpoints.
    ///
    /// Listed because a missing tensor should fail at load with a name, not at the first forward
    /// pass with a shape mismatch four layers deep.
    pub fn required_block_tensors(is_full: bool, dense: bool) -> Vec<&'static str> {
        let mut v = vec![
            "attn_norm.weight", "ffn_norm.weight",
            "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight",
            "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight",
            "attn_k_b.weight", "attn_v_b.weight",
            "attn_gate.weight", "attn_output.weight", "attn_sinks.weight",
            "hc_attn_base.weight", "hc_attn_fn.weight", "hc_attn_scale.weight",
            "hc_ffn_base.weight", "hc_ffn_fn.weight", "hc_ffn_scale.weight",
        ];
        if is_full {
            v.extend(["indexer.attn_q_b.weight", "indexer.attn_k.weight",
                      "indexer.k_norm.weight", "indexer.k_norm.bias", "indexer.proj.weight"]);
        }
        if dense {
            v.extend(["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"]);
        } else {
            v.extend(["ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight",
                      "ffn_down_exps.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                      "ffn_down_shexp.weight"]);
        }
        v
    }
}

impl Hyv4 {
    pub fn load(ctx: &Arc<Context>, g: &impl GgufSource) -> Result<Hyv4, String> {
        Hyv4::load_inner(ctx, g, None)
    }

    /// **Open a checkpoint that does not fit in memory.** `budget_bytes` bounds the block weights
    /// the tier keeps resident; everything outside a block — the embedding table, the output head,
    /// the hyper-connection head — stays loaded, because every step touches it.
    ///
    /// ⭐ WHY THIS EXISTS. Hy4-preview is 213.66 GiB. Loaded whole it peaked past 250 GiB on a
    /// 256 GiB M3 Ultra and the kernel killed it (SIGKILL, exit 137) — and packing the two largest
    /// projections, worth 62 GiB, still was not enough. A model does not have to be resident to run:
    /// its blocks are visited 0..N once per token, which is the access order that makes a pinned
    /// prefix right and an LRU worthless. Hy4's blocks are 0.46–3.37 GiB, so a few slots is ~10 GiB.
    ///
    /// ⚠ The cost is REBUILDING a block's GPU tensors on every visit, not the disk read — `stream.rs`
    /// measured that on qwen3 and it was the dominant term by a wide margin. Expect it to dominate
    /// here too, more so: a hyv4 block is two orders of magnitude larger than a qwen2.5-0.5B layer.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_streaming(ctx: &Arc<Context>, path: &str, budget_bytes: u64) -> Result<Hyv4, String> {
        use ferric_gguf::GgufFile;
        let backing: Arc<dyn ferric_tier::Backing + Send + Sync> =
            Arc::new(ferric_tier::FileBacking::open(path).map_err(|e| e.to_string())?);
        let file = GgufFile::open(path)?;
        if file.shard_count() > 1 {
            return Err(format!("this checkpoint is {} shards and the streaming reader addresses one \
                                file positionally; merge it (llama-gguf-split --merge)", file.shard_count()));
        }
        // ⛔ `total` is the FILE SIZE, and passing u64::MAX for it (as `stream::open_with` does)
        // disables both things it is for: capping the probe buffer, and the "whole file read without
        // a valid header" exit. On a file SHORTER than the initial probe the loop then grows the
        // buffer toward `max`, zero-filling and re-parsing each time — a 100 KB checkpoint hung here
        // for nineteen minutes inside `_xzm_malloc_large_huge` before I sampled the stack.
        let total = std::fs::metadata(path).map(|m| m.len()).map_err(|e| format!("{path}: {e}"))?;
        let (header, _) = ferric_gguf::backed::header_probe(&*backing, total, 1 << 20, 64 << 20)
            .or_else(|_| std::fs::read(path).map(|b| { let n = b.len(); (b, n) }).map_err(|e| e.to_string()))?;
        let src = GgufBacked::new(header, Arc::clone(&backing))?;
        let runs = crate::stream::layer_runs_of(&file.tensors, file.data_start())?;
        let plan = ferric_tier::plan_layers(&runs, budget_bytes, 0, 4096);
        if !plan.fits(budget_bytes) {
            return Err(format!("budget {budget_bytes} B cannot hold even one block slot (needs {} B); \
                                hyv4 blocks are up to 3.4 GiB", plan.spent));
        }
        let mut cache = ferric_tier::LayerCache::new(plan, runs.clone());
        cache.prefill(&*backing).map_err(|e| e.to_string())?;
        let stream = Hyv4Stream {
            src, cache: std::cell::RefCell::new(cache), backing, runs,
            rebuilds: std::cell::Cell::new(0),
        };
        Hyv4::load_inner(ctx, &file, Some(stream))
    }

    fn load_inner(ctx: &Arc<Context>, g: &impl GgufSource, stream: Option<Hyv4Stream>) -> Result<Hyv4, String> {
        let cfg = Cfg::from_gguf(g)?;
        let schedule = IndexSchedule::new(cfg.idx_is_full.clone())?;

        // The per-block weights now come from `build_block`, which any source can feed. These two
        // remain here for the tensors that are NOT per block: the embedding table, the output head
        // and the hyper-connection head, which a streamed model holds resident regardless.
        let qm = |name: &str| -> Result<QMatrix, String> {
            let t = g.tensor(name).ok_or_else(|| format!("missing {name}"))?;
            let (ty, rows, cols) = (t.ggml_type, t.dims[1] as usize, t.dims[0] as usize);
            if QMatrix::block_bytes(ty).is_some() {
                QMatrix::from_bytes(ctx, &g.raw(name)?, ty, rows, cols)
            } else {
                Ok(QMatrix::from_dense(ctx, &g.dequant(name)?, rows, cols))
            }
        };
        let ft = |name: &str, shape: &[usize]| -> Result<Tensor, String> {
            let v = g.dequant(name)?;
            let want: usize = shape.iter().product();
            if v.len() != want {
                return Err(format!("{name}: {} elements for shape {shape:?} ({want})", v.len()));
            }
            Ok(Tensor::from_vec(ctx, &v, shape))
        };

        let (hc, d) = (cfg.hc, cfg.d);
        // ⚠ Streaming still validates every block's tensors up front, via `required_block_tensors`
        // inside `build_block` — but only builds them when resident. A checkpoint missing a weight
        // must fail at open, not on the token that first reaches that block.
        let mut blocks = Vec::with_capacity(if stream.is_some() { 0 } else { cfg.n_layer });
        if stream.is_none() {
            for il in 0..cfg.n_layer {
                blocks.push(build_block(ctx, g, &cfg, &schedule, il)?);
            }
        }

        Ok(Hyv4 {
            hc: Hc::new(HcConfig { hc, d, eps_hc: cfg.hc_eps, eps_rms: cfg.eps, magnitude: cfg.hc_magnitude }),
            head: HcHead {
                fn_w: ft("output_hc_fn.weight", &[hc, hc * d])?,
                base: ft("output_hc_base.weight", &[hc])?,
                scale: { let s = g.dequant("output_hc_scale.weight")?; s[0] },
            },
            tok_embd: {
                let v = g.dequant("token_embd.weight")?;
                let n = v.len() / d;
                Tensor::from_vec(ctx, &v, &[n, d])
            },
            output_norm: ft("output_norm.weight", &[d])?,
            output: qm("output.weight")?,
            ctx: ctx.clone(), cfg, blocks, schedule, stream,
        })
    }
}

impl Hyv4 {
    /// SwiGLU with hyv4's per-layer clamp: `silu(clamp(gate)) * clamp(up)`.
    ///
    /// ⚠ The clamp is symmetric and applies to BOTH branches. Clamping only the gate, or only the
    /// positive side, leaves every shape intact and changes the model. `f32::INFINITY` (the default
    /// when the key is absent) makes `maximum`/`minimum` the identity, so an unclamped checkpoint
    /// takes the same code path rather than a second one.
    fn swiglu_clamped(&self, gate: &Tensor, up: &Tensor, limit: f32) -> Tensor {
        if !limit.is_finite() { return gate.silu().mul(up) }
        // No `minimum` op: `min(x, L) = −max(−x, −L)`, so the upper clamp is the lower one twice
        // through a negation. Same arithmetic, and it avoids a second kernel for one bound.
        let clamp = |t: &Tensor| {
            let lo = t.maximum(&t.scalar(-limit));
            lo.neg().maximum(&t.scalar(-limit)).neg()
        };
        clamp(gate).silu().mul(&clamp(up))
    }

    /// **Routing forced from an external file**, for comparing expert ARITHMETIC across
    /// implementations without the argsort in the way.
    ///
    /// ⛔ WHY THIS EXISTS. Expert selection is a top-k argsort over 256 near-tied logits, so it is
    /// discontinuous: an accumulated 1e-3 flips which expert ranks eighth, and from that point two
    /// implementations compute DIFFERENT FUNCTIONS and no downstream number is comparable. Against
    /// Tencent's own implementation on the real weights, block 29 selects one different expert on
    /// two of five tokens. Holding selection fixed is what makes the rest of the stack comparable
    /// at all, and every per-block number in VERIFICATION.md §3d is measured with it.
    ///
    /// ⚠ IT DID NOT EXPLAIN THE DIVERGENCE IT WAS BUILT FOR. Forcing the reference's own 385-entry
    /// table into Ferric left the block-29 gap exactly where it was; the cause was the SwiGLU clamp
    /// being applied to the SHARED expert, which is a routed-expert rule (see `ffn`). Selection
    /// divergence was a true observation that explained nothing — a reminder that the discontinuity
    /// makes a comparison FRAGILE, not that it is the cause of any particular disagreement.
    ///
    /// Format: one line per (block, token), `block token e0 e1 … e{k-1}`. The WEIGHTS stay Ferric's
    /// own — the point is to hold the selection fixed and compare everything else, not to import the
    /// reference's arithmetic and compare it with itself.
    fn forced_routing() -> Option<&'static std::collections::HashMap<(usize, usize), Vec<usize>>> {
        use std::sync::OnceLock;
        static TABLE: OnceLock<Option<std::collections::HashMap<(usize, usize), Vec<usize>>>> = OnceLock::new();
        TABLE.get_or_init(|| {
            let path = std::env::var("FERRIC_FORCE_ROUTING").ok()?;
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("FERRIC_FORCE_ROUTING={path}: {e}"));
            let mut m = std::collections::HashMap::new();
            for (ln, line) in text.lines().enumerate() {
                let v: Vec<usize> = line.split_whitespace()
                    .map(|t| t.parse().unwrap_or_else(|_| panic!("{path}:{}: not an integer: {t:?}", ln + 1)))
                    .collect();
                assert!(v.len() > 2, "{path}:{}: want `block token e0 …`", ln + 1);
                m.insert((v[0], v[1]), v[2..].to_vec());
            }
            eprintln!("forced routing: {} (block, token) entries from {path}", m.len());
            Some(m)
        }).as_ref()
    }

    /// Pick this token's experts and their combining weights.
    ///
    /// The order is the whole content of the function, and every step of it is a same-shape trap:
    ///
    /// 1. **Gate first.** Sigmoid (`expert_gating_func == 2`) or softmax. Sigmoid does NOT normalise
    ///    across experts, which is why the renormalisation below is a separate, configurable step
    ///    rather than something the gate already did.
    /// 2. **The bias is added for SELECTION ONLY.** `exp_probs_b` shifts which experts win and is
    ///    then dropped; the combining weight is the UNBIASED gate value. Carrying the bias into the
    ///    weight keeps every shape and silently reweights the mixture.
    /// 3. **Renormalise over the chosen k** if `expert_weights_norm`, not over all experts.
    /// 4. **Scale last** by `expert_weights_scale` (2.827). Scaling before the renormalisation
    ///    cancels it out entirely, which is the failure that looks like nothing happening.
    fn route(&self, logits: &[f32], bias: Option<&[f32]>, il: usize, tok: usize) -> Vec<(usize, f32)> {
        let cfg = &self.cfg;
        let gated: Vec<f32> = if cfg.sigmoid_gate {
            logits.iter().map(|z| 1.0 / (1.0 + (-z).exp())).collect()
        } else {
            let m = logits.iter().cloned().fold(f32::MIN, f32::max);
            let e: Vec<f32> = logits.iter().map(|z| (z - m).exp()).collect();
            let s: f32 = e.iter().sum();
            e.iter().map(|v| v / s).collect()
        };
        let mut order: Vec<usize> = match Self::forced_routing().and_then(|m| m.get(&(il, tok))) {
            // Selection imposed from outside; everything after this line is unchanged, so the
            // weights and the expert arithmetic remain entirely Ferric's.
            Some(sel) => sel.clone(),
            None => {
                let mut order: Vec<usize> = (0..cfg.n_expert).collect();
                let key = |i: usize| gated[i] + bias.map_or(0.0, |b| b[i]);
                order.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap_or(std::cmp::Ordering::Equal));
                order.truncate(cfg.n_expert_used);
                order
            }
        };

        // The WEIGHT is the unbiased gate value, whatever the bias did to the ordering.
        let mut w: Vec<f32> = order.iter().map(|&i| gated[i]).collect();
        if cfg.expert_norm {
            let s: f32 = w.iter().sum();
            if s > 0.0 { for v in &mut w { *v /= s } }
        }
        for v in &mut w { *v *= cfg.routed_scale }
        order.into_iter().zip(w).collect()
    }

    fn ffn(&self, f: &Tensor, blk: &Block, il: usize) -> Tensor {
        let cfg = &self.cfg;
        let limit = cfg.swiglu_clamp[il];
        match &blk.ffn {
            // ⛔ NOT CLAMPED. The clamp is a ROUTED-EXPERT rule. llama.cpp's hyv4 says so where it
            // reads the key: "routed-expert SwiGLU logits clamp (shared/dense experts are NOT
            // clamped, so swiglu_clamp_shexp is intentionally left at its 0 default)". Clamping here
            // is the IDENTITY while activations stay inside ±limit, which is why it survived every
            // test in this repo: it only bites once something exceeds 10, and nothing did until
            // block 29 of the real checkpoint.
            Ffn::Dense { gate, up, down } =>
                f.matmul_q(gate).silu().mul(&f.matmul_q(up)).matmul_q(down),
            Ffn::Moe { router, bias, gate, up, down, sh_gate, sh_up, sh_down } => {
                let t = f.shape[0];
                let logits = pollster::block_on(f.matmul_q(router).to_vec());
                // The ROUTER OUTPUT, before any selection. This is the decisive quantity when two
                // implementations pick different experts: if these agree to noise, the disagreement
                // is tie-breaking among near-equal logits (two correct implementations, one
                // discontinuous choice); if they differ materially, the gate itself is wrong.
                if std::env::var("FERRIC_DUMP_MOE").ok().and_then(|v| v.parse::<usize>().ok()) == Some(il) {
                    let (mut mn, mut mx, mut sum) = (f32::MAX, f32::MIN, 0f64);
                    for &x in &logits { mn = mn.min(x); mx = mx.max(x); sum += x as f64 }
                    let head: Vec<String> = logits.iter().take(6).map(|x| format!("{x:+.4}")).collect();
                    println!("  moe[{il}] router logits n={} sum {sum:+.4} min {mn:+.4} max {mx:+.4}  {}",
                             logits.len(), head.join(" "));
                }
                let mut routed = Tensor::from_vec(&self.ctx, &vec![0.0f32; t * cfg.d], &[t, cfg.d]);
                let dump_moe = std::env::var("FERRIC_DUMP_MOE").ok()
                    .and_then(|v| v.parse::<usize>().ok()) == Some(il);
                for tok in 0..t {
                    let sel = self.route(&logits[tok * cfg.n_expert..(tok + 1) * cfg.n_expert], bias.as_deref(), il, tok);
                    // ⚠ Expert selection is a top-k ARGSORT over 256 near-tied logits, so it is
                    // DISCONTINUOUS in its input: a perturbation far below any tolerance can flip
                    // which expert ranks kth, and a different expert is not a small change. When two
                    // implementations of a 78-layer MoE disagree, the first question is whether they
                    // even chose the same experts — comparing activations assumes they did.
                    if dump_moe {
                        let ids: Vec<usize> = sel.iter().map(|(e, _)| *e).collect();
                        let ws: Vec<String> = sel.iter().map(|(_, w)| format!("{w:.4}")).collect();
                        println!("  moe[{il}] tok {tok}: experts {ids:?}\n            weights {ws:?}");
                    }
                    let row = f.narrow(0, tok, 1).contiguous();
                    let mut acc = Tensor::from_vec(&self.ctx, &vec![0.0f32; cfg.d], &[1, cfg.d]);
                    for (e, w) in sel {
                        let mid = self.swiglu_clamped(&row.matmul_q(&gate[e]), &row.matmul_q(&up[e]), limit);
                        acc = acc.add(&mid.matmul_q(&down[e]).mul(&row.scalar(w)));
                    }
                    // Scatter this token's row back. `narrow` is a view, so the write is an explicit
                    // concatenation rather than an in-place store.
                    let before = if tok == 0 { None } else { Some(routed.narrow(0, 0, tok).contiguous()) };
                    let after = if tok + 1 == t { None } else { Some(routed.narrow(0, tok + 1, t - tok - 1).contiguous()) };
                    routed = match (before, after) {
                        (None, None) => acc,
                        (None, Some(a)) => acc.cat(&a, 0),
                        (Some(b), None) => b.cat(&acc, 0),
                        (Some(b), Some(a)) => b.cat(&acc, 0).cat(&a, 0),
                    };
                }
                // ⛔ The SHARED expert is NOT clamped either — same rule, same source. Measured on
                // Tencent's real weights at block 29, where the shared expert's output is -849.87
                // against +19.9 and +11.4 at its neighbours: clamping it gave -337.78, a factor of
                // 2.5 too small, and that single term is what moved the whole model off the
                // reference from block 29 onward.
                let shared = f.matmul_q(sh_gate).silu().mul(&f.matmul_q(sh_up)).matmul_q(sh_down);
                // ⚠ SPLIT, because `ffn_out` is routed + shared and the reference names them
                // separately (`ffn_moe_out` and `ffn_shexp`). Comparing a total against a part is
                // how a factor of 2.12 appeared where there was none — the reference's
                // `ffn_moe_out-29` is routed ONLY.
                dump("routed", il as i64, &routed);
                dump("shexp", il as i64, &shared);
                routed.add(&shared)
            }
        }
    }

    /// Full-sequence forward. Returns logits `[seq, n_vocab]`.
    ///
    /// The block schedule, which is the part that has to be right in order rather than in isolation:
    ///
    /// ```text
    /// H = replicate(emb)
    /// for il:
    ///     res = H;  (x, q) = hc_pre(H, hc_attn[il])
    ///     H = hc_post( attention( rmsnorm(x, attn_norm[il]) ), res, q )
    ///     res = H;  (x, q) = hc_pre(H, hc_ffn[il])      // RE-READ after attention
    ///     H = hc_post( ffn( rmsnorm(x, ffn_norm[il]) ), res, q )
    /// y = rmsnorm( collapse(H), output_norm )
    /// ```
    ///
    /// ⚠ `res` is re-read after the attention sublayer. Hoisting it out of the loop, or reusing the
    /// pre-attention value for the FFN write-back, keeps every shape and silently drops the
    /// attention's contribution from the FFN's residual.
    pub fn forward(&self, tokens: &[u32]) -> Tensor {
        let cfg = &self.cfg;
        let t = tokens.len();
        let rows: Vec<u32> = tokens.to_vec();
        let emb = self.tok_embd.gather_rows(&rows);
        dump("embd", -1, &emb);
        let (cos, sin) = self.rope_tables(t);

        let mut h = self.hc.replicate(&emb);
        dump("hc_init", -1, &h);
        // The selection is graph-local: recomputed at every full layer, reused by the layers after
        // it. It is NOT cached across forward passes -- both the query and the key set move.
        let mut last_mask: Option<Tensor> = None;

        for il in 0..cfg.n_layer {
            let blk = self.block(il);
            let blk = &*blk;

            let res = h.clone();
            let (x, q) = self.hc.pre(&h, &blk.hc_attn);
            dump("hc_pre", il as i64, &x);
            let cur = x.rmsnorm(&blk.attn_norm, cfg.eps);
            dump("attn_norm", il as i64, &cur);

            debug_assert_eq!(blk.indexer.is_some(), self.schedule.is_full(il),
                             "block {il}: indexer presence disagrees with the schedule");
            if let Some(ix) = &blk.indexer {
                // `cur` feeds the indexer's key and per-head weights; its QUERY comes off the q_a
                // latent, which `Indexer::scores` recomputes from `qr`. Both are the same `cur` here
                // because this file does not yet share the latent between them -- a compute saving,
                // not a semantic difference.
                let qr = cur.matmul_bt(match &blk.mla.w.q { QProj::LowRank { a, .. } => a, QProj::Whole(w) => w })
                    .rmsnorm(match &blk.mla.w.q { QProj::LowRank { a_norm, .. } => a_norm, QProj::Whole(_) => &blk.attn_norm }, cfg.eps);
                let keys = ix.keys(&cur, &cos, &sin);
                let scores = ix.scores(&qr, &cur, &keys, &cos, &sin);
                let m = crate::dsa::top_k_mask(&scores, cfg.idx_top_k, 0);
                last_mask = Some(m.reshape(&[1, t, t]).broadcast_to(&[cfg.n_head, t, t]).contiguous());
            }
            assert!(last_mask.is_some(), "layer {il} has no selection; is_full[0] must be true");

            // The MLA module has no block index of its own; stamp it so its internal dumps
            // (kv_cmpr / q_pe / k_pe / attn_kqv / attn_gated) carry the same `[il]` prefix as
            // every other dump and line up with the reference's `<name>-N` tensors.
            crate::mla::set_dump_block(il as i64);
            let a = blk.mla.forward_masked(&cur, &cos, &sin, last_mask.as_ref());
            dump("attn_out", il as i64, &a);
            h = self.hc.post(&a, &res, &q);

            let res = h.clone();
            let (x, q) = self.hc.pre(&h, &blk.hc_ffn);
            let cur = x.rmsnorm(&blk.ffn_norm, cfg.eps);
            let f = self.ffn(&cur, blk, il);
            dump("ffn_out", il as i64, &f);
            h = self.hc.post(&f, &res, &q);
            dump("l_out", il as i64, &h);
        }

        let y = self.hc.collapse(&h, &self.head).rmsnorm(&self.output_norm, cfg.eps);
        y.matmul_q(&self.output)
    }

    /// **Cached incremental decode.** `tokens` are the NEW tokens; everything before them comes from
    /// `cache`. Returns logits for the new tokens only, `[tokens.len(), n_vocab]`.
    ///
    /// The oracle is `decode_equals_forward`: any split of a sequence into decode blocks must equal
    /// `forward` over the whole thing. That composes with `mla.rs`'s own chain — prefill is pinned
    /// to AMD's real module, decode is pinned to prefill — so nothing here rests on a reference this
    /// machine does not have.
    ///
    /// Three things move between prefill and decode, and each is a way to keep every shape and be
    /// wrong:
    /// 1. **RoPE is taken at ABSOLUTE positions** (`rope_tables_at`), not at the block's own 0..n.
    /// 2. **The indexer scores new queries against the WHOLE key cache**, and `top_k_mask` is given
    ///    the query's absolute offset so it selects from `0..=n_past+i` rather than `0..=i`.
    /// 3. **The selection mask is `[n_head, t_new, m_total]`**, rectangular — square is the prefill
    ///    special case.
    pub fn decode(&self, tokens: &[u32], cache: &mut Hyv4Cache) -> Tensor {
        let cfg = &self.cfg;
        let t = tokens.len();
        assert!(t > 0, "decode called with no tokens");
        assert_eq!(cache.mla.len(), cfg.n_layer, "cache was built for a different model");
        let n_past = cache.n_past;

        let emb = self.tok_embd.gather_rows(&tokens.to_vec());
        dump("embd", -1, &emb);
        let (cos, sin) = self.rope_tables_at(n_past, t);

        let mut h = self.hc.replicate(&emb);
        dump("hc_init", -1, &h);
        let mut last_mask: Option<Tensor> = None;

        for il in 0..cfg.n_layer {
            let blk = self.block(il);
            let blk = &*blk;

            let res = h.clone();
            let (x, q) = self.hc.pre(&h, &blk.hc_attn);
            dump("hc_pre", il as i64, &x);
            let cur = x.rmsnorm(&blk.attn_norm, cfg.eps);
            dump("attn_norm", il as i64, &cur);

            if let Some(ix) = &blk.indexer {
                let qr = cur.matmul_bt(match &blk.mla.w.q { QProj::LowRank { a, .. } => a, QProj::Whole(w) => w })
                    .rmsnorm(match &blk.mla.w.q { QProj::LowRank { a_norm, .. } => a_norm, QProj::Whole(_) => &blk.attn_norm }, cfg.eps);
                // Append this block's keys, then score against the WHOLE history.
                let fresh = ix.keys(&cur, &cos, &sin);
                let slot = cache.index_keys[il].as_ref().expect("schedule says this layer owns an indexer");
                let all = if slot.shape[0] == 0 { fresh } else { slot.cat(&fresh, 0) };
                let m_total = all.shape[0];
                let scores = ix.scores(&qr, &cur, &all, &cos, &sin);
                let m = crate::dsa::top_k_mask(&scores, cfg.idx_top_k, n_past);
                last_mask = Some(m.reshape(&[1, t, m_total]).broadcast_to(&[cfg.n_head, t, m_total]).contiguous());
                cache.index_keys[il] = Some(all);
            }
            assert!(last_mask.is_some(), "layer {il} has no selection; is_full[0] must be true");

            crate::mla::set_dump_block(il as i64);
            let a = blk.mla.decode(&cur, &cos, &sin, &mut cache.mla[il], last_mask.as_ref());
            dump("attn_out", il as i64, &a);
            h = self.hc.post(&a, &res, &q);

            let res = h.clone();
            let (x, q) = self.hc.pre(&h, &blk.hc_ffn);
            let cur = x.rmsnorm(&blk.ffn_norm, cfg.eps);
            let f = self.ffn(&cur, blk, il);
            dump("ffn_out", il as i64, &f);
            h = self.hc.post(&f, &res, &q);
            dump("l_out", il as i64, &h);
        }

        cache.n_past += t;
        // The head: collapse the 4 hyper-connection streams, norm, project. Blocks agree to ~1e-5
        // through block 77 while the final logits differ by ~2%, so the residual is HERE, and these
        // two dumps are what separate the collapse from the norm from the output matmul. The
        // reference names them `hc_collapse`/`norm`/`result_norm` and `result_output`.
        let collapsed = self.hc.collapse(&h, &self.head);
        dump("collapse", -2, &collapsed);
        let y = collapsed.rmsnorm(&self.output_norm, cfg.eps);
        dump("result_norm", -2, &y);
        y.matmul_q(&self.output)
    }

    /// **Batched decode**: advance N independent sequences by one token each, in one pass.
    ///
    /// `tokens[i]` is the next token for `caches[i]`. Returns `[N, n_vocab]`; row `i` is sequence `i`.
    ///
    /// ⭐ For SINGLE-TOKEN decode, N sequences look exactly like a T=N sequence to everything except
    /// attention — the embedding, both hyper-connection gates, every norm, the router and the MoE are
    /// all per-token and batch for free across the N rows. Attention is the one place where sequence
    /// `i` must not see sequence `j`, so it loops, exactly as `deepseek2::attn_batch` does: each
    /// sequence has its own MLA cache, its own indexer key cache, and its own `n_past`, so its own
    /// RoPE position and its own top-k selection.
    ///
    /// ⛔ `n_past` is bumped AFTER every layer, never inside the loop. Each layer reads it to place
    /// RoPE and to offset the selection, so advancing it early ropes layer 1 one step ahead of layer
    /// 0 — a per-layer position skew that keeps every shape and produces fluent, wrong output.
    /// `deepseek2` carries the same warning about `c.pos` for the same reason.
    ///
    /// The bar this must meet is `examples/hyv4_batched_decode.rs`: every sequence's logits identical
    /// to driving it alone through [`Self::decode`]. A batched path that crosses sequences produces
    /// finite logits and fluent text with nothing to catch it.
    pub fn decode_batch(&self, tokens: &[u32], caches: &mut [&mut Hyv4Cache]) -> Tensor {
        let cfg = &self.cfg;
        let n = tokens.len();
        assert_eq!(n, caches.len(), "one token per sequence");
        assert!(n > 0, "decode_batch needs at least one sequence");
        for c in caches.iter() {
            assert_eq!(c.mla.len(), cfg.n_layer, "a cache was built for a different model");
        }

        // Per-sequence RoPE: each row sits at its own absolute position.
        let rope: Vec<(Tensor, Tensor)> = caches.iter().map(|c| self.rope_tables_at(c.n_past, 1)).collect();
        let emb = self.tok_embd.gather_rows(&tokens.to_vec());
        let mut h = self.hc.replicate(&emb);
        // One carried selection PER SEQUENCE — the schedule is per layer, the selection is per stream.
        let mut last_mask: Vec<Option<Tensor>> = vec![None; n];

        for il in 0..cfg.n_layer {
            let blk = self.block(il);
            let blk = &*blk;

            let res = h.clone();
            let (x, q) = self.hc.pre(&h, &blk.hc_attn);
            let cur = x.rmsnorm(&blk.attn_norm, cfg.eps);

            let mut rows: Vec<Tensor> = Vec::with_capacity(n);
            for i in 0..n {
                let row = cur.narrow(0, i, 1).contiguous();
                let (cos, sin) = (&rope[i].0, &rope[i].1);
                if let Some(ix) = &blk.indexer {
                    let qr = row.matmul_bt(match &blk.mla.w.q { QProj::LowRank { a, .. } => a, QProj::Whole(w) => w })
                        .rmsnorm(match &blk.mla.w.q { QProj::LowRank { a_norm, .. } => a_norm, QProj::Whole(_) => &blk.attn_norm }, cfg.eps);
                    let fresh = ix.keys(&row, cos, sin);
                    let slot = caches[i].index_keys[il].as_ref().expect("schedule says this layer owns an indexer");
                    let all = if slot.shape[0] == 0 { fresh } else { slot.cat(&fresh, 0) };
                    let m_total = all.shape[0];
                    let scores = ix.scores(&qr, &row, &all, cos, sin);
                    let m = crate::dsa::top_k_mask(&scores, cfg.idx_top_k, caches[i].n_past);
                    last_mask[i] = Some(m.reshape(&[1, 1, m_total]).broadcast_to(&[cfg.n_head, 1, m_total]).contiguous());
                    caches[i].index_keys[il] = Some(all);
                }
                assert!(last_mask[i].is_some(), "layer {il} has no selection; is_full[0] must be true");
                crate::mla::set_dump_block(il as i64);
                rows.push(blk.mla.decode(&row, cos, sin, &mut caches[i].mla[il], last_mask[i].as_ref()));
            }
            let a = rows.iter().skip(1).fold(rows[0].clone(), |acc, t| acc.cat(t, 0));
            h = self.hc.post(&a, &res, &q);

            let res = h.clone();
            let (x, q) = self.hc.pre(&h, &blk.hc_ffn);
            let cur = x.rmsnorm(&blk.ffn_norm, cfg.eps);
            let f = self.ffn(&cur, blk, il);
            h = self.hc.post(&f, &res, &q);
        }

        for c in caches.iter_mut() { c.n_past += 1; }
        let y = self.hc.collapse(&h, &self.head).rmsnorm(&self.output_norm, cfg.eps);
        y.matmul_q(&self.output)
    }

    /// The block at `il`: resident, or rebuilt from the tier.
    ///
    /// ⚠ A streamed block is OWNED by the caller for the length of the step, and dropping it is the
    /// eviction. That is why this returns a `BlockRef` rather than a reference: there is nothing to
    /// borrow from when the weights did not exist a moment ago.
    ///
    /// It panics rather than returning a Result because `forward` and `decode` return a `Tensor`.
    /// A tier that cannot bind is not a recoverable condition for a caller mid-token — the read
    /// already failed — and threading `Result` through the forward would change every signature to
    /// report something no caller can act on.
    fn block(&self, il: usize) -> BlockRef<'_> {
        let Some(s) = &self.stream else { return BlockRef::Borrowed(&self.blocks[il]) };
        let mut cache = s.cache.borrow_mut();
        let bytes = cache
            .bind(il as u32, &*s.backing)
            .map(|(b, _)| b)
            .unwrap_or_else(|e| panic!("tier bind for block {il}: {e}"));
        let src = BlockBytes { inner: &s.src, run_start: s.runs[il].offset, bytes };
        s.rebuilds.set(s.rebuilds.get() + 1);
        BlockRef::Built(
            build_block(&self.ctx, &src, &self.cfg, &self.schedule, il)
                .unwrap_or_else(|e| panic!("rebuild block {il}: {e}")),
        )
    }

    /// The tier, when this model is streamed. `None` for a resident one.
    pub fn stream(&self) -> Option<&Hyv4Stream> { self.stream.as_ref() }

    /// Which layers own an indexer, and therefore how many index-cache slots to reserve.
    ///
    /// A naive allocator reserves one per block. Only the `is_full` layers ever write a key — 21 of
    /// 78 on the published checkpoint — so the difference is 5.63 GiB against 20.9 GiB per sequence
    /// at the full 1M context.
    pub fn index_schedule(&self) -> &IndexSchedule { &self.schedule }

    /// Doubled cos/sin tables for the `qk_rope`-wide rotation. hyv4 writes no `rope.scaling.*`, so
    /// there is no YaRN term and no `mscale` folded into the attention scale.
    fn rope_tables(&self, seq: usize) -> (Tensor, Tensor) { self.rope_tables_at(0, seq) }

    /// The same tables for ABSOLUTE positions `start..start+seq`.
    ///
    /// ⚠ Decode's whole positional correctness is here. A block of new tokens is rotated at its real
    /// position in the sequence, not at its offset within the block — using `rope_tables(seq)` for a
    /// decode step would restart every block at position 0, keep every shape, and silently make the
    /// model position-blind beyond the first block.
    fn rope_tables_at(&self, start: usize, seq: usize) -> (Tensor, Tensor) {
        let r = self.cfg.qk_rope;
        let (mut c, mut s) = (vec![0.0f32; seq * r], vec![0.0f32; seq * r]);
        for row in 0..seq {
            let p = start + row;
            let p_idx = row;
            for i in 0..r / 2 {
                let th = p as f32 * (self.cfg.rope_base as f64).powf(-2.0 * i as f64 / r as f64) as f32;
                let (ct, st) = (th.cos(), th.sin());
                c[p_idx * r + i] = ct; c[p_idx * r + i + r / 2] = ct;
                s[p_idx * r + i] = st; s[p_idx * r + i + r / 2] = st;
            }
        }
        (Tensor::from_vec(&self.ctx, &c, &[seq, r]), Tensor::from_vec(&self.ctx, &s, &[seq, r]))
    }
}
