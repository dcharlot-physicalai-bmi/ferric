//! **Qwen4 (`general.architecture = qwen4exp`)**: gated delta net and attention blocks on four
//! hyper-connected residual streams, a mixture-of-experts feed-forward with a shared expert,
//! hashed n-gram per-layer embeddings, and a block-pooled sparse attention selector.
//!
//! Written against llama.cpp snapshot 4530d1c836d8 (`src/models/qwen4exp.cpp`), which is the
//! reference for every convention below. It is not the model authors' own code.
//!
//! The forward pass, with `x` the wide residual `[T, hc, d]` (hc = 4 streams of width d = 2048):
//!
//! ```text
//! x      = token_embd[tok] copied into every stream
//! block il (0..40):
//!   if il is a PLE layer:  x = x + gated + silu(conv(norm(gated)))        (see `ple`)
//!   (h, inj) = mix(x, hc_attn)           h [T, d], inj [T, hc]
//!   y        = gated delta net (h)  or  attention (h)
//!   x        = x + y * (2*sigmoid(inj))  per stream
//!   (h, inj) = mix(x, hc_ffn)
//!   y        = MoE(h) + sigmoid(h . g_sh) * shared_expert(h)
//!   x        = x + y * (2*sigmoid(inj))
//! logits = output . mix(x, output_hc).h          (the last mixer is the output norm)
//!
//! mix(x, w):  xn   = rms_norm(x per stream) * w.norm            [T, hc*d]
//!             lo   = (w.down_inject . xn) / hc                  first `rank` rows; the last hc rows are inj
//!             gate = w.up . silu(lo)                            [T, hc*d]
//!             h    = mean over streams of xn * sigmoid(gate)
//! ```
//!
//! **Gated delta net** blocks are Qwen3.5's (the same reference op, `ggml_gated_delta_net`), with
//! three differences in the file and one in the math: `attn_qkv_gate` holds `[qkv | z]` in one
//! weight, `ssm_beta_alpha` holds `[beta | alpha]` (beta first), and the output gate is
//! `sigmoid(z)`, not `silu(z)`.
//!
//! **Attention** blocks are gated GQA (16 query heads on 2 key/value heads, width 256, q and k
//! RMS-normed per head, rotary on the first 64 dims, `attn_q` holding `[q | gate]` per head).
//! Which cells a query attends to is chosen by the selector ("QSA"): cells are grouped in blocks
//! of `compress_ratio` (4) in sequence order; each complete block has one pooled key (the mean of
//! its members' raw selector keys, RMS-normed, rotated to the first member's position); a query
//! scores the blocks that end at or before it with `sum_heads relu(q_h . key) / sqrt(dim)` and
//! keeps the best `top_k / ratio` (512), plus the cells of its own incomplete block. Scores can
//! tie (a score is a sum of rectified dot products), and the reference's two backends break ties
//! differently: its GPU top-k keeps the lowest-indexed tied blocks, its CPU top-k whatever
//! `std::partial_sort`'s heap leaves. This runtime follows the GPU rule (`top_k_lowest_ties`),
//! taken from reading that kernel: in the one long comparison run (7,450 selections) no tie fell
//! on the cut, so the rule itself has not been exercised against the reference. **Until a
//! sequence holds more than 512 complete blocks before a query (2,052 tokens) every visible block
//! is kept and the result is plain causal attention**; this file takes the dense kernels then.
//! Past that point the selection runs on the host and attention takes an explicit mask.
//!
//! **Per-layer embeddings** ("PLE", block 1 here): each token hashes itself with its one and two
//! predecessors into 16 rows of a 160M-row table (`per_layer_token_embd.weight`, the second file
//! of the model, 11.5 GB). The rows are read from the file one at a time; the table is never
//! loaded.
//!
//! **Batched decode** (`forward_batch`): several sequences advance one token each in one pass.
//! The stream mixers, the projections, the experts and the output head run once over all rows;
//! the delta-net state and conv window, the attention cells with their position and selector
//! keys, and the per-layer embedding's token history stay with their own sequence.
//! `examples/batched_decode_qwen4exp.rs` checks every sequence of a batch against the same
//! sequence decoded alone.
//!
//! **The next-N draft block** (`blk.40`, `nextn.*`; the reference calls it MTP) is loaded only
//! by `load_with(.., true)`. `draft_wide` runs it on pairs (a token, the wide residual of the
//! position before it) with its own cache, and `draft_logits` reads its guess at the token after.
//! A draft is only a guess: the caller (`examples/qwen4exp_draft.rs`, ferric-serve's
//! `generate_q4_draft`) feeds the guesses to the trunk together with the tokens it still owes,
//! and keeps only what the trunk itself picks. `scripts/qwen4exp_draft_vs_reference.sh` compares
//! the block with the reference's draft context.
//!
//! **Pictures** (`forward_pictures`). The tower is a separate projector file
//! ([`crate::qwen3vl_vision`], `load_gguf`); its rows take the place of the token embeddings at the
//! picture's `<|image_pad|>` run. Three things then differ from text, each read from the reference
//! and from the authors' code (`modeling_qwen4_exp.py`, transformers 5.24.0), which agree:
//!
//! - *Positions.* A picture's tokens all sit at one time position, and carry their row and column in
//!   the merged grid as the second and third component; the text after it goes on from
//!   `start + max(rows, columns)`, not from the token count. The 32 rotary pairs take time, row,
//!   column in turn (sections 11, 11, 10). `Cache::rope_pos` is the one place that knows this, so a
//!   decode step after a picture needs no special call.
//! - *The n-gram embeddings* hash a picture's tokens as the id `ple.image_token_id`, in sequence
//!   order: the token before a picture token is the picture token before it. (llama.cpp gets this
//!   right only while a picture fits one micro-batch; see `examples/refgen/qwen4exp_mm.cpp`.)
//! - *The attention selector* groups cells in sequence order, picture or not; only the position a
//!   block's pooled key is rotated to is the three-part position of its first member. Attention
//!   stays causal inside a picture.
//!
//! `scripts/qwen4exp_mm_vs_reference.sh` compares every stage with the reference, and the tower with the
//! authors' own class; the numbers are in the registry note in `arch.rs`. Hold ferric to the reference's
//! float kernels there, not to its batched ones: on picture rows those two are whole logits apart.
//!
//! **Two ways to run it.** The device path (the `dev` module, kernels in
//! `ferric_tensor::dtype::q4x`) takes some 670 dispatches a token in 8 submissions, with one readback, the logits. What it
//! computes for a row does not depend on the rows beside it or on how a prompt was cut, to the last bit
//! (`the_device_path_is_the_host_path_and_rows_never_meet`), so a prompt, a decode step and a batch agree exactly. The
//! host path below, one tensor operation after another with each block's experts chosen on the host, is what it was
//! checked against, and runs wherever a file has formats or shapes the device kernels do not take.
//! `scripts/qwen4exp_speed.sh` times it beside the reference's server.
//!
//! **Where the weights lie decides which** (`Qwen4Exp::choose`, one rule on every platform). A model that fits what
//! may be used is held whole and runs on the device, on Metal several times as fast as from the host, whatever
//! `--file-weights` says. One that does not fit stays in its file: read there in place and run from the host where the
//! device can do that (Metal), and elsewhere with the experts copied into device buffers as they are picked
//! (`ferric_tensor::dtype::q4x::slots`), the same kernels and the same bits as whole, with a readback a block.
//! `FERRIC_Q4_HOST` overrules it; which it was is said on stderr.
//!
//! **Left out, on purpose:** video; the draft block after a picture; sequence edits other than
//! appending. On the host path each expert is its own packed weight (its formats, IQ4_XS, Q4_K, Q5_K and Q6_K, are not
//! all ones the generic slab kernels take) and the router's choice is read back once per block per call.
//!
//! **Experts read in place** (a model that does not fit, on Metal): since the host path's choice is made before any
//! expert runs, each expert can be its own span of the mapped file, adopted when it is chosen
//! (`qwen35::file_experts`, `ferric_tensor::filew`). Same kernels' arithmetic, same bits; nothing is
//! read at load, and what is held can be bounded far below the model's size (docs/FILE-WEIGHTS.md).
//!
//! **What it was compared with, and how.** The reference's GPU backend fed one token per
//! micro-batch: its matrix-vector kernels keep float activations, as this file does. Its other two
//! paths are further from that one than this runtime is: the batched GPU matmuls work in half
//! precision, and the CPU backend quantises every activation to 8 bits before a matmul with a
//! quantised weight.
//!
//! Expert routing makes the model numerically discontinuous: a top-8 of 256 flips wherever two
//! router probabilities are closer than the two runs agree, the flipped row differs in the first
//! digit, and every later row inherits it. Over a few hundred tokens that happens between any two
//! runs, this runtime's own prefill and one-token paths included (first seen at a probability gap
//! of 8.5e-9). So the arithmetic is checked with the reference's routing imposed
//! (`FERRIC_Q4_ROUTES_FROM`), which keeps two runs comparable to the last row;
//! `scripts/qwen4exp_vs_reference.sh` does that and also prints what happens without it.
use crate::qwen35::{f32t, qm, qm_cat, qm_pair, Expert, MoeExperts, MoeFfn};
use crate::toktable::TokTable;
use ferric_core::Context;
use ferric_gguf::{GgufSource, Meta};
use ferric_tensor::{nn, MropeMode, QMatrix, Tensor};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};

#[path = "qwen4exp_dev.rs"]
mod dev;

/// The hashed n-gram embedding's constants (`qwen4exp.ple.*`).
#[derive(Debug, Clone)]
pub struct PleCfg {
    /// The one block that adds the per-layer embedding (the reference refuses more than one).
    pub layer: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel: usize,
    /// Resets the n-gram window; also what a missing predecessor reads as.
    pub eos: u32,
    /// Width of one table row (`embedding_length_per_layer_input`).
    pub dim: usize,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab: Vec<u64>,
    /// The id a picture's tokens are hashed as (`ple.image_token_id`; EOS in a file without it, as
    /// the reference has it).
    pub image_token: u32,
}

impl PleCfg {
    pub fn n_heads(&self) -> usize { (self.ngram - 1) * self.heads_per_ngram }

    /// The table rows of one token: `ctx[0]` is the token, `ctx[s]` its predecessor `s` back, with
    /// everything at or before an EOS (or before the sequence start) read as EOS.
    ///   mixed_n = (ctx[0]*m[0]) ^ ... ^ (ctx[n-1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
    pub fn rows(&self, tok: u32, prev: &[u32], out: &mut Vec<u64>) {
        let mut ctx = vec![tok as u64; self.ngram];
        let mut cut = false;
        for s in 1..self.ngram {
            let t = if cut || s > prev.len() { None } else { Some(prev[prev.len() - s]) };
            cut = cut || t.is_none() || t == Some(self.eos);
            ctx[s] = if cut { self.eos as u64 } else { t.unwrap() as u64 };
        }
        for n in 2..=self.ngram {
            let mut mixed = ctx[0].wrapping_mul(self.multipliers[0]);
            for j in 1..n { mixed ^= ctx[j].wrapping_mul(self.multipliers[j]); }
            for g in 0..self.heads_per_ngram {
                let h = (n - 2) * self.heads_per_ngram + g;
                out.push(mixed % self.head_vocab[h] + self.head_offsets[h]);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Cfg {
    /// Trunk blocks: `block_count` minus the next-N draft blocks stored after them.
    pub n_layer: usize,
    pub n_nextn: usize,
    pub d: usize,
    pub n_vocab: usize,
    pub eps: f32,
    /// Residual streams and the low rank of the mixers.
    pub hc: usize,
    pub hc_rank: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_base: f32,
    pub n_rot: usize,
    pub conv_kernel: usize,
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub head_k_dim: usize,
    pub d_inner: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_ff: usize,
    pub shared_ff: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    /// Per block: cells per selector block, 0 for a block with no selector (or not attention).
    pub compress: Vec<usize>,
    /// Per block: gated delta net (true) or attention (false).
    pub recurrent: Vec<bool>,
    /// The first next-N draft block (`blk.<n_layer>`), when the file has one: whether its mixer is
    /// a gated delta net, and its selector's cells per block.
    pub nextn_recurrent: bool,
    pub nextn_compress: usize,
    pub ple: Option<PleCfg>,
    /// Rotary pairs per position component (time, row, column), interleaved. Text has all three
    /// equal; `None` in a file without them, which then cannot take pictures.
    pub rope_sections: Option<[u32; 3]>,
}

impl Cfg {
    pub fn from_gguf(g: &impl GgufSource) -> Result<Cfg, String> {
        let md = g.metadata();
        let p = "qwen4exp";
        match md.get("general.architecture") {
            Some(Meta::Str(s)) if s == p => {}
            other => return Err(format!("qwen4exp loader given general.architecture = {other:?}")),
        }
        let key = |k: &str| format!("{p}.{k}");
        let num = |m: &Meta| -> Option<u64> { match m { Meta::U(v) => Some(*v), Meta::I(v) if *v >= 0 => Some(*v as u64), _ => None } };
        let u = |k: &str| -> Result<usize, String> {
            md.get(&key(k)).and_then(num).map(|v| v as usize).ok_or_else(|| format!("missing metadata {}", key(k)))
        };
        let nz = |k: &str| -> Result<usize, String> {
            match u(k)? { 0 => Err(format!("{} must be greater than zero", key(k))), v => Ok(v) }
        };
        let uo = |k: &str| -> usize { md.get(&key(k)).and_then(num).unwrap_or(0) as usize };
        let f = |k: &str| -> Result<f32, String> {
            match md.get(&key(k)) { Some(Meta::F(v)) => Ok(*v as f32), _ => Err(format!("missing metadata {}", key(k))) }
        };
        let arr = |k: &str| -> Option<Vec<u64>> {
            match md.get(&key(k)) { Some(Meta::Arr(a)) => a.iter().map(num).collect(), _ => None }
        };
        crate::arch::rope_scaling(md, p, &[])?;

        let n_all = u("block_count")?;
        let n_nextn = uo("nextn_predict_layers");
        if n_nextn >= n_all { return Err(format!("{p}: {n_nextn} next-N blocks out of {n_all}")); }
        let n_layer = n_all - n_nextn;
        let n_vocab = match md.get("tokenizer.ggml.tokens") { Some(Meta::Arr(a)) => a.len(), _ => return Err("missing tokenizer.ggml.tokens".into()) };

        let hc = u("hyper_connection.count")?;
        if hc <= 1 { return Err(format!("{} must be greater than one, got {hc}", key("hyper_connection.count"))); }

        // Linear attention everywhere except every `full_attention_interval`-th block, unless the
        // file lists the kinds itself.
        let truthy = |m: &Meta| matches!(m, Meta::Bool(true)) || num(m).is_some_and(|v| v != 0);
        // The arrays cover the draft blocks too; a file without the arrays has attention there.
        let nextn_recurrent = match md.get(&key("attention.recurrent_layers")) {
            Some(Meta::Arr(a)) => a.get(n_layer).is_some_and(truthy),
            _ => false,
        };
        let nextn_compress = match md.get(&key("attention.compress_ratios")) {
            Some(Meta::Arr(a)) => a.get(n_layer).and_then(num).unwrap_or(0) as usize,
            Some(m) => num(m).unwrap_or(0) as usize,
            None => 0,
        };
        let recurrent: Vec<bool> = match md.get(&key("attention.recurrent_layers")) {
            Some(Meta::Arr(a)) if a.len() >= n_layer =>
                a.iter().take(n_layer).map(truthy).collect(),
            Some(_) => return Err(format!("{} does not cover {n_layer} blocks", key("attention.recurrent_layers"))),
            None => {
                let iv = match uo("full_attention_interval") { 0 => 4, v => v };
                (0..n_layer).map(|i| (i + 1) % iv != 0).collect()
            }
        };

        let compress: Vec<usize> = match md.get(&key("attention.compress_ratios")) {
            Some(Meta::Arr(a)) if a.len() >= n_layer => a.iter().take(n_layer).map(|m| num(m).unwrap_or(0) as usize).collect(),
            Some(m) => match num(m) { Some(v) => vec![v as usize; n_layer], None => return Err(format!("{} is malformed", key("attention.compress_ratios"))) },
            None => vec![0; n_layer],
        };
        let idx_top_k = nz("attention.indexer.top_k")?;
        let mut kpool = 0usize;
        for &r in compress.iter().chain(std::iter::once(&nextn_compress).filter(|_| n_nextn > 0)).filter(|&&r| r != 0) {
            if kpool != 0 && r != kpool { return Err(format!("{p}: selector blocks must share one compress ratio, got {kpool} and {r}")); }
            kpool = r;
        }
        if kpool == 1 || (kpool > 0 && idx_top_k % kpool != 0) {
            return Err(format!("{p}: the selector needs a compress ratio above 1 that divides top_k, got {kpool} and {idx_top_k}"));
        }

        let ple = match arr("ple.layers") {
            Some(l) if !l.is_empty() => {
                if l.len() != 1 { return Err(format!("{} lists {} layers, but only one is supported", key("ple.layers"), l.len())); }
                let layer = l[0] as usize;
                if layer >= n_layer { return Err(format!("PLE layer {layer} is out of range")); }
                if !recurrent[layer] { return Err(format!("PLE layer {layer} is not a linear attention layer")); }
                let (ngram, per) = (u("ple.ngram_size")?, u("ple.heads_per_ngram")?);
                if !(2..=8).contains(&ngram) { return Err(format!("PLE n-gram size {ngram} is out of range")); }
                let n_heads = (ngram - 1) * per;
                if n_heads == 0 || n_heads > 64 { return Err(format!("PLE head count {n_heads} is out of range")); }
                let need = |k: &str, n: usize| -> Result<Vec<u64>, String> {
                    let v = arr(k).ok_or_else(|| format!("missing metadata {}", key(k)))?;
                    if v.len() < n { return Err(format!("{} has {} entries, but at least {n} are required", key(k), v.len())); }
                    Ok(v)
                };
                let (offs, vocab) = (need("ple.head_offsets", n_heads)?, need("ple.head_vocab_sizes", n_heads)?);
                if vocab.iter().take(n_heads).any(|&v| v == 0) { return Err("PLE head with an empty row range".into()); }
                Some(PleCfg {
                    layer, ngram, heads_per_ngram: per,
                    conv_kernel: nz("ple.conv_kernel")?,
                    eos: u("ple.eos_token_id")? as u32,
                    dim: nz("embedding_length_per_layer_input")?,
                    multipliers: need("ple.layer_multipliers", ngram)?,
                    head_offsets: offs, head_vocab: vocab,
                    image_token: match uo("ple.image_token_id") { 0 => u("ple.eos_token_id")? as u32, v => v as u32 },
                })
            }
            _ => None,
        };

        Ok(Cfg {
            n_layer, n_nextn, n_vocab, hc,
            d: u("embedding_length")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            hc_rank: nz("hyper_connection.low_rank")?,
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            rope_base: f("rope.freq_base")?,
            n_rot: match uo("rope.dimension_count") { 0 => u("attention.key_length")?, v => v },
            conv_kernel: nz("ssm.conv_kernel")?,
            n_k_heads: nz("ssm.group_count")?,
            n_v_heads: nz("ssm.time_step_rank")?,
            head_k_dim: nz("ssm.state_size")?,
            d_inner: nz("ssm.inner_size")?,
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            expert_ff: u("expert_feed_forward_length")?,
            shared_ff: uo("expert_shared_feed_forward_length"),
            idx_heads: nz("attention.indexer.head_count")?,
            idx_dim: nz("attention.indexer.key_length")?,
            idx_top_k, compress, recurrent, nextn_recurrent, nextn_compress, ple,
            rope_sections: arr("rope.dimension_sections").filter(|s| s.len() >= 3).map(|s| [s[0] as u32, s[1] as u32, s[2] as u32]),
        })
    }
    pub fn head_v_dim(&self) -> usize { self.d_inner / self.n_v_heads }
    pub fn key_dim(&self) -> usize { self.head_k_dim * self.n_k_heads }
}

/// One hyper-connection mixer. `down` is `[rank (+ hc), hc*d]`: the low-rank rows, then (for a
/// block mixer) the `hc` rows that weigh the block's output back into each stream.
struct HcW { norm: Tensor, down: QMatrix, up: QMatrix, inject: bool }

struct GdnW {
    /// `[qkv | z]`: 2*key_dim + d_inner, then d_inner.
    qkvz: QMatrix,
    /// `[beta | alpha]`, n_v_heads each.
    beta_alpha: QMatrix,
    conv1d: Tensor,
    dt_bias: Tensor,
    a: Tensor,
    norm: Tensor,
    out: QMatrix,
}

struct AttnW {
    q: QMatrix, k: QMatrix, v: QMatrix, o: QMatrix,
    q_norm: Tensor, k_norm: Tensor,
    idx_q: QMatrix, idx_k: QMatrix,
    /// Host copies: the selector's norms run on the host with its scores.
    idx_q_norm: Vec<f32>, idx_k_norm: Vec<f32>,
    /// Cells per selector block; 0 = no selector, plain causal attention at any length.
    kpool: usize,
}

struct PleW {
    key: QMatrix,
    value: QMatrix,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    /// The depthwise kernel, one `[hc*d]` row per tap (oldest input first).
    taps: Vec<Tensor>,
}

enum Mixer { Gdn(GdnW), Attn(AttnW) }

struct Layer { hc_attn: HcW, hc_ffn: HcW, mixer: Mixer, ffn: MoeFfn, ple: Option<PleW> }

/// The next-N draft block (the reference calls it MTP): one more block, `blk.<n_layer>`, with its
/// own input projection and its own output mixer. It reads the trunk's wide residual of a
/// position together with the token that position chose, and guesses the token after.
struct NextN {
    layer: Layer,
    /// `[d, 2d]`: per stream, `[enorm(token embedding) | hnorm(trunk residual) stream]` to `d`.
    eh_proj: QMatrix,
    enorm: Tensor,
    /// One RMS norm over the whole `hc*d` residual row, not per stream.
    hnorm: Tensor,
    head_hc: HcW,
}

/// The draft block's own carried state: its attention cells and selector keys, and its position.
/// Feed it every committed (token, trunk residual) pair once, in order.
#[derive(Clone)]
pub struct DraftCache {
    pub pos: usize,
    layer: LayerState,
}

impl Default for DraftCache {
    fn default() -> Self { DraftCache { pos: 0, layer: LayerState::Empty } }
}

/// The per-layer embedding table, read by row from its file.
struct PleTable { file: std::fs::File, off: u64, rows: u64, row_bytes: usize, ty: u32, dim: usize, /** Held while reading where a file has one position for all its readers. */ #[allow(dead_code)] seat: Mutex<()> }

impl PleTable {
    fn read(&self, at: u64, buf: &mut [u8]) -> std::io::Result<()> {
        #[cfg(unix)]
        { std::os::unix::fs::FileExt::read_exact_at(&self.file, buf, at) }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let _seat = self.seat.lock().unwrap_or_else(|e| e.into_inner());
            let mut f = &self.file;
            f.seek(SeekFrom::Start(at))?;
            f.read_exact(buf)
        }
    }
    /// The given rows, one after the other. A prompt's are read by several threads: they lie all over an 11 GB file, and
    /// a drive serves many such reads at once far faster than one after the other.
    fn rows(&self, rows: &[u64]) -> Result<Vec<f32>, String> {
        if let Some(r) = rows.iter().find(|r| **r >= self.rows) { return Err(format!("PLE row {r} is past the table's {} rows", self.rows)); }
        let part = |rs: &[u64]| -> Result<Vec<f32>, String> {
            let (mut out, mut buf) = (Vec::with_capacity(rs.len() * self.dim), vec![0u8; self.row_bytes]);
            for r in rs {
                self.read(self.off + r * self.row_bytes as u64, &mut buf).map_err(|e| format!("PLE read: {e}"))?;
                out.extend(ferric_gguf::deq_raw(&buf, self.dim, self.ty)?);
            }
            Ok(out)
        };
        let threads = if cfg!(target_arch = "wasm32") { 1 } else { rows.len().div_ceil(128).min(8) };
        if threads <= 1 { return part(rows); }
        std::thread::scope(|s| {
            let hs: Vec<_> = rows.chunks(rows.len().div_ceil(threads)).map(|c| s.spawn(move || part(c))).collect();
            let mut out = Vec::with_capacity(rows.len() * self.dim);
            for h in hs { out.extend(h.join().map_err(|_| "a reading thread panicked".to_string())??); }
            Ok(out)
        })
    }
}

/// The selector's host-side state for one attention block: every cell's raw key, and the pooled
/// key of every complete block.
#[derive(Clone, Default)]
struct IdxState { raw: Vec<f32>, pooled: Vec<f32> }

#[derive(Clone)]
enum LayerState {
    Empty,
    Gdn { state: Tensor, conv: Tensor },
    Attn { k: Tensor, v: Tensor, idx: IdxState },
}

/// A picture's cells in a sequence: where they start, and the merged grid they fill row by row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span { cell: usize, lines: usize, cols: usize }

/// The rotary position (time, row, column) of cell `i` of a sequence holding the pictures `spans`.
/// Text counts up by one in all three. A picture's cells share the time position it starts at and add
/// their row and column to it; the text after it starts at `start + max(lines, cols)`.
fn rope_pos(spans: &[Span], i: usize) -> [u32; 3] {
    let mut behind = 0usize; // how far positions lag behind cells so far
    for s in spans {
        if i < s.cell { break; }
        let (n, at) = (s.lines * s.cols, s.cell - behind);
        if i < s.cell + n {
            let k = i - s.cell;
            return [at as u32, (at + k / s.cols) as u32, (at + k % s.cols) as u32];
        }
        behind += n - s.lines.max(s.cols);
    }
    [(i - behind) as u32; 3]
}

/// A picture in a prompt ([`Qwen4Exp::forward_pictures`]): the prompt index of its first token, the
/// tower's rows (`[lines * cols, d]`), and the merged grid.
pub struct Picture<'a> { pub start: usize, pub rows: &'a Tensor, pub lines: usize, pub cols: usize }

/// One sequence's carried state. Appending is the only edit: there is no rollback or removal.
#[derive(Clone)]
pub struct Cache {
    /// Cells fed so far. NOT the next rotary position once the sequence holds a picture
    /// ([`Self::rope_pos`]).
    pub pos: usize,
    /// The pictures fed so far, in order.
    spans: Vec<Span>,
    layers: Vec<LayerState>,
    /// The last `ngram - 1` token ids, oldest first.
    prev: Vec<u32>,
    /// The last `(kernel - 1) * ngram` rows of the per-layer embedding's conv input.
    ple_hist: Option<Tensor>,
    /// The device path's state, made by its first pass; then `layers` and `ple_hist` stay empty.
    dev: Option<Arc<dev::Seq>>,
}

impl Cache {
    pub fn new(cfg: &Cfg) -> Cache {
        Cache { pos: 0, spans: Vec::new(), layers: (0..cfg.n_layer).map(|_| LayerState::Empty).collect(), prev: Vec::new(), ple_hist: None, dev: None }
    }

    /// An empty sequence laid out as if it held one picture of `lines` x `cols` tokens at `start`: for
    /// checking positions without running anything.
    pub fn with_picture(cfg: &Cfg, start: usize, lines: usize, cols: usize) -> Cache {
        Cache { spans: vec![Span { cell: start, lines, cols }], ..Cache::new(cfg) }
    }

    /// The rotary position (time, row, column) of cell `i`: equal to `i` three times until the first
    /// picture.
    pub fn rope_pos(&self, i: usize) -> [u32; 3] { rope_pos(&self.spans, i) }
}

/// Where the weights lie while the model runs, and with that which way its passes take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Held {
    /// All in memory; the pass runs on the device ([`dev`]).
    Whole,
    /// The experts in the file, copied into places in device memory as a router picks them; the pass runs on the device.
    Experts,
    /// All in the file, whose pages the device reads where they lie; the pass runs from the host.
    File,
    /// Where `--file-weights` says; the pass runs from the host.
    Host,
}

/// What is known when it is decided where the weights lie.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct Asked {
    /// The device kernels can run this file.
    runs: bool,
    /// It fits with its weights in memory, and with all but its experts there and some room for those.
    fits: bool,
    fits_but_experts: bool,
    /// Said by whoever planned the load ([`hold`]).
    said: Option<Held>,
    /// `FERRIC_FILE_WEIGHTS=experts`, and `FERRIC_Q4_HOST=0`.
    only_experts: bool,
    device: bool,
    /// The device reads the file's pages in place.
    in_place: bool,
    /// What the process takes can be looked at while the model runs, or nobody asked for a bound.
    kept: bool,
}
#[cfg(not(target_arch = "wasm32"))]
fn held(a: Asked) -> Held {
    if let Some(said) = a.said && (a.runs || matches!(said, Held::File | Held::Host)) { return said; }
    if !a.runs { if a.in_place && !a.fits && !a.only_experts { Held::File } else { Held::Host } }
    else if a.only_experts { Held::Experts }
    else if a.fits { Held::Whole }
    // Copying the experts is about four times as fast as running from the host, where there is room to.
    else if a.in_place && !a.device && !(a.kept && a.fits_but_experts) { Held::File }
    else if a.kept { Held::Experts }
    else { Held::Whole } // and whoever asked for the bound finds that it does not fit
}

/// A model that has room for its weights and no more than a few thousand tokens is better off with its weights in the
/// file and room for a conversation of this many.
#[cfg(not(target_arch = "wasm32"))]
const LONG: usize = 16384;

/// And of this many where its experts are copied, which is four times as fast as leaving all of it in the file: on the device
/// the room doubles as a conversation grows, so asking for more would send a bound of 6 GB the slow way.
#[cfg(not(target_arch = "wasm32"))]
const SHORT: usize = 8192;

/// Room for the experts, beside all else, from which it pays to copy them.
#[cfg(not(target_arch = "wasm32"))]
const PLACES: u64 = 512 << 20;

/// The next loads have their weights here, if the device kernels can run the file where that takes them: a server that
/// plans a load has counted what the loader cannot know of, a picture tower. `None` leaves it to the loader.
pub fn hold(said: Option<Held>) { SAID.store(said.map_or(0, |h| h as u8 + 1), Relaxed); }
fn said() -> Option<Held> { [None, Some(Held::Whole), Some(Held::Experts), Some(Held::File), Some(Held::Host)][SAID.load(Relaxed) as usize] }
static SAID: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
pub struct Qwen4Exp {
    pub cfg: Cfg,
    held: Held,
    ctx: Arc<Context>,
    tok_embd: TokTable,
    emb_type: u32,
    emb_row_bytes: usize,
    layers: Vec<Layer>,
    nextn: Option<NextN>,
    head_hc: HcW,
    /// `None` on the device path, which has its own.
    lm_head: Option<QMatrix>,
    ple_table: Option<PleTable>,
    ones_d: Tensor,
    /// Break selector ties as the reference's CPU backend does instead of its GPU backend.
    ties_libcxx: bool,
    sel_stats: Mutex<SelectorStats>,
    /// The device path ([`dev`]), which then holds the blocks' weights and `layers` is empty; `None` on the host path.
    dev: Option<Box<dev::Dev>>,
}

/// A piece's embeddings for the device path.
enum DevRows<'a> { Host(Vec<f32>), #[allow(dead_code)] Dev(&'a Tensor) }
impl DevRows<'_> { fn as_emb(&self) -> dev::Emb<'_> { match self { DevRows::Host(v) => dev::Emb::Host(v), DevRows::Dev(t) => dev::Emb::Dev(t) } } }

/// What the block selector has done since the model was loaded (all attention blocks together).
#[derive(Debug, Clone, Copy, Default)]
pub struct SelectorStats {
    /// Queries that saw more complete blocks than the budget, so some were dropped.
    pub queries: u64,
    /// Blocks those queries scored, and how many of them they dropped.
    pub scored: u64,
    pub dropped: u64,
    /// Of those queries, how many had the last kept score equal to the first dropped one: the
    /// cases the tie rule decides.
    pub ties_at_cut: u64,
}

/// The `k` best-scoring indices, ties going to the lowest index: every score above the `k`-th
/// largest, then the lowest-indexed of those equal to it. This is the rule of the reference's GPU
/// top-k (`kernel_top_k_f32_i32`: a radix select of the `k`-th value, "the lowest tied indices
/// are the ones kept"), and the one this runtime uses.
pub fn top_k_lowest_ties(score: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..score.len()).collect();
    // total_cmp, as the kernel compares bit patterns: -0.0 ranks below +0.0
    order.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
    order.truncate(k);
    order
}

/// The same selection with ties broken as the reference's CPU backend breaks them
/// (`FERRIC_QWEN4_TIES=libcxx`):
/// `std::partial_sort(first, first + k, last, greater-by-score)` on a list of indices, as the
/// C++ library the reference was built with runs it (Apple's libc++, clang 21), returning which
/// indices end up kept.
///
/// The reference's CPU backend picks its selector blocks with exactly this call, and block scores
/// can tie (a score is a sum of rectified dot products, so exact zeros are possible). Which of
/// several tied blocks is kept is decided by where the library's heap happens to hold them, so selecting the
/// same blocks takes the same walk, not just the same ordering: `make_heap` over the first `k`
/// (for arithmetic elements this library sifts down an odd-length prefix assuming two children,
/// then sifts the last element up), then every later element that compares greater than the
/// heap's top replaces it and is sifted down. Checked against the library itself by
/// `examples/refgen/qwen4exp_topk.cpp` (3,000 tie-heavy cases). A reference built against another
/// standard library may keep different tied blocks.
pub fn top_k_kept(score: &[f32], k: usize) -> Vec<usize> {
    let n = score.len();
    if k >= n { return (0..n).collect(); }
    if k == 0 { return Vec::new(); }
    let mut a: Vec<usize> = (0..n).collect();
    let comp = |x: usize, y: usize| score[x] > score[y];
    // `both`: the caller guarantees every visited node has two children.
    let sift_down = |a: &mut [usize], len: usize, mut start: usize, both: bool| {
        if len < 2 || (len - 2) / 2 < start { return; }
        let pick = |a: &[usize], child: usize| {
            if (both || child + 1 < len) && comp(a[child], a[child + 1]) { child + 1 } else { child }
        };
        let mut child = pick(a, 2 * start + 1);
        if comp(a[child], a[start]) { return; }
        let top = a[start];
        loop {
            a[start] = a[child];
            start = child;
            if (len - 2) / 2 < child { break; }
            child = pick(a, 2 * child + 1);
            if comp(a[child], top) { break; }
        }
        a[start] = top;
    };
    if k > 1 {
        let odd = if k % 2 == 1 { k } else { k - 1 };
        if odd >= 3 { for start in (0..=(odd - 2) / 2).rev() { sift_down(&mut a[..k], odd, start, true); } }
        // sift the last of the k up (a no-op when k is odd: it is already in the heap)
        let (mut last, mut parent) = (k - 1, (k - 2) / 2);
        if comp(a[parent], a[last]) {
            let t = a[last];
            loop {
                a[last] = a[parent];
                last = parent;
                if parent == 0 { break; }
                parent = (parent - 1) / 2;
                if !comp(a[parent], t) { break; }
            }
            a[last] = t;
        }
    }
    for i in k..n {
        if comp(a[i], a[0]) { a.swap(i, 0); sift_down(&mut a[..k], k, 0, false); }
    }
    a.truncate(k);
    a
}

/// RMS norm of one row on the host, as `ggml_rms_norm` then a weight multiply.
fn rms_norm_row(x: &mut [f32], w: &[f32], eps: f32) {
    let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    let scale = 1.0 / ((ss / x.len() as f64) as f32 + eps).sqrt();
    for (v, g) in x.iter_mut().zip(w) { *v = *v * scale * g; }
}

/// Rotary on the host: the first `n_rot` dims of one head, partners `i` and `i + n_rot/2`, the
/// angle built the way ggml builds it (a running product in f32). Pair `i` turns by the time, row
/// or column position, in turn (`i % 3`; the loader checked that the sections cover every pair).
fn rope_row(x: &mut [f32], pos: [u32; 3], n_rot: usize, base: f32) {
    let half = n_rot / 2;
    let theta_scale = base.powf(-2.0 / n_rot as f32);
    let mut theta = pos.map(|p| p as f32);
    for i in 0..half {
        let (c, s) = (theta[i % 3].cos(), theta[i % 3].sin());
        let (x0, x1) = (x[i], x[i + half]);
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
        for t in theta.iter_mut() { *t *= theta_scale; }
    }
}

/// `FERRIC_Q4_TRACE=1`: print a tensor's sum and sum of squares under the reference graph's name
/// for it, to be read beside `examples/refgen/qwen4exp_layers.cpp`. A readback per call: debugging only.
fn trace(name: &str, il: usize, t: &Tensor) {
    if !tracing() { return; }
    let v = pollster::block_on(t.to_vec());
    let (s, ss) = v.iter().fold((0f64, 0f64), |(s, ss), &x| (s + x as f64, ss + x as f64 * x as f64));
    eprintln!("OUR {:<28} {:?} sum={s:.6} ssq={ss:.6} first={:.6} last={:.6}", format!("{name}-{il}"), t.shape, v[0], v[v.len() - 1]);
}

fn tracing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FERRIC_Q4_TRACE").is_ok())
}

/// `FERRIC_Q4_ROUTES=<file>`: append one line per block and position, `block position | the
/// chosen experts, ascending | the probability gap between the last chosen expert and the first
/// one left out`. Top-k routing is a discontinuity: two runs whose activations differ in the
/// sixth digit can choose different experts where that gap is tiny, and then differ in the first
/// digit. Diffing two such files (`scripts/qwen4exp_routes.py`) shows where that happened.
fn route_log(il: usize, pos: usize, sel: &[usize], gap: f32) {
    use std::io::Write;
    static OUT: std::sync::OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> = std::sync::OnceLock::new();
    let Some(out) = OUT.get_or_init(|| {
        let path = std::env::var("FERRIC_Q4_ROUTES").ok()?;
        let f = std::fs::OpenOptions::new().create(true).append(true).open(path).ok()?;
        Some(Mutex::new(std::io::BufWriter::new(f)))
    }) else { return };
    let mut ids: Vec<usize> = sel.to_vec();
    ids.sort_unstable();
    if let Ok(mut w) = out.lock() {
        let _ = writeln!(w, "{il} {pos} | {} | {gap:e}", ids.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(" "));
        // flushed per line: the writer lives in a static and is never dropped
        let _ = w.flush();
    }
}

/// `FERRIC_Q4_ROUTER=<file>`: append one binary record per block and position: `block` and
/// `position` (u32), the experts this runtime's own router picks, best first (u32 each), and the
/// router's logits for every expert (f32 each), all little-endian. With the routing imposed the
/// record still holds this runtime's own pick, so it says where the two would have parted on the
/// same state. `examples/refgen/qwen4exp_layers.cpp` writes the reference's in the same layout and
/// `scripts/qwen4exp_router.py` compares two such files.
fn router_log(il: usize, pos: usize, own: &[usize], logits: &[f32]) {
    use std::io::Write;
    let mut out = ROUTER.lock().unwrap_or_else(|e| e.into_inner());
    let out = out.get_or_insert_with(|| std::env::var("FERRIC_Q4_ROUTER").ok().map(|p| router_file(&p)));
    let Some(w) = out else { return };
    let mut rec = Vec::with_capacity(4 * (2 + own.len() + logits.len()));
    rec.extend_from_slice(&(il as u32).to_le_bytes());
    rec.extend_from_slice(&(pos as u32).to_le_bytes());
    for &e in own { rec.extend_from_slice(&(e as u32).to_le_bytes()); }
    for &x in logits { rec.extend_from_slice(&x.to_le_bytes()); }
    let _ = w.write_all(&rec);
    // flushed per record: the writer lives in a static and is never dropped
    let _ = w.flush();
}

type RouterFile = std::io::BufWriter<std::fs::File>;
/// Where [`router_log`] writes: not looked up yet, nowhere, or a file.
static ROUTER: Mutex<Option<Option<RouterFile>>> = Mutex::new(None);

fn router_file(path: &str) -> RouterFile {
    std::io::BufWriter::new(std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap_or_else(|e| panic!("router file {path}: {e}")))
}

/// Record every routing decision to this file from now on, as `FERRIC_Q4_ROUTER` does for a whole run, or
/// stop (`None`).
pub fn log_router(path: Option<&str>) {
    *ROUTER.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.map(router_file));
}

/// `FERRIC_Q4_ROUTES_FROM=<file>`: take each block's experts from a routing file (the format
/// above; `examples/refgen/qwen4exp_layers.cpp` writes the reference's) instead of choosing them.
/// The weights are still this runtime's own router probabilities, renormalised over the given
/// experts. This is how the arithmetic is compared with the reference past the first close call:
/// with the routing imposed the two runs stay comparable to the end of a long prompt, and
/// everything except the choice itself is still under test. Positions the file does not have are
/// routed normally.
fn forced_route(il: usize, pos: usize) -> Option<&'static [usize]> {
    let map = {
        let mut m = ROUTES.lock().unwrap_or_else(|e| e.into_inner());
        *m.get_or_insert_with(|| std::env::var("FERRIC_Q4_ROUTES_FROM").ok().map(|p| read_routes(&p)))
    };
    map?.get(&(il, pos)).map(|v| v.as_slice())
}

type Routes = std::collections::HashMap<(usize, usize), Vec<usize>>;
/// The imposed routing: not looked up yet, none, or a table (leaked: a few megabytes per file, in
/// comparison runs only).
static ROUTES: Mutex<Option<Option<&'static Routes>>> = Mutex::new(None);

fn read_routes(path: &str) -> &'static Routes {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("routing file {path}: {e}"));
    let mut m = Routes::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let mut f = line.split('|');
        let key: Vec<usize> = f.next().unwrap_or("").split_whitespace().map(|x| x.parse().expect("routing file key")).collect();
        let ids: Vec<usize> = f.next().unwrap_or("").split_whitespace().map(|x| x.parse().expect("routing file expert")).collect();
        assert!(key.len() == 2 && !ids.is_empty(), "malformed routing line: {line}");
        m.insert((key[0], key[1]), ids);
    }
    eprintln!("qwen4exp: expert routing imposed from {path} ({} decisions)", m.len());
    Box::leak(Box::new(m))
}

/// Whether a routing file is imposed.
fn routes_given() -> bool { let _ = forced_route(usize::MAX, usize::MAX); matches!(*ROUTES.lock().unwrap_or_else(|e| e.into_inner()), Some(Some(_))) }
/// Whether routing decisions are recorded.
fn routes_logged() -> bool {
    let mut r = ROUTER.lock().unwrap_or_else(|e| e.into_inner());
    std::env::var_os("FERRIC_Q4_ROUTES").is_some() || r.get_or_insert_with(|| std::env::var("FERRIC_Q4_ROUTER").ok().map(|p| router_file(&p))).is_some()
}
/// Record a decision the device made: the experts it took, and from the router's logits what it would have taken.
fn log_decision(il: usize, pos: usize, sel: &[usize], logits: &[f32], k: usize) {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let p: Vec<f32> = logits.iter().map(|x| (x - max).exp()).collect();
    let total: f32 = p.iter().sum();
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    route_log(il, pos, sel, (p[order[k - 1]] - p[order[k.min(p.len() - 1)]]) / total);
    router_log(il, pos, &order[..k], logits);
}

/// Impose the routing of a file from now on, as `FERRIC_Q4_ROUTES_FROM` does for a whole run, or stop
/// (`None`): for a comparison that goes through several prompts with one loaded model.
pub fn impose_routes(path: Option<&str>) {
    *ROUTES.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.map(read_routes));
}

impl Qwen4Exp {
    /// Bytes one sequence's state may take once it has been fed `n` tokens, at f32 (`FERRIC_KVQ` takes
    /// less). `examples/fit_state.rs` holds this against what a real sequence is charged.
    pub fn state_bytes(&self, n: usize) -> u64 {
        let c = &self.cfg;
        if let Some(d) = &self.dev { return d.state_bytes(n); }
        let layers: usize = self.layers.iter().map(|l| match &l.mixer {
            Mixer::Gdn(_) => c.n_v_heads * c.head_v_dim() * c.head_k_dim + (c.conv_kernel - 1) * (2 * c.key_dim() + c.d_inner),
            // The selector's keys are kept on the host, in vectors that double: every cell's, and one per block.
            Mixer::Attn(w) => c.n_head_kv * c.head_dim * 2 * n + n.checked_div(w.kpool).map_or(0, |blocks| 2 * c.idx_dim * (n + blocks)),
        }).sum();
        let ple = c.ple.as_ref().map_or(0, |p| (p.conv_kernel - 1) * p.ngram * c.hc * c.d);
        ((layers + ple) * 4) as u64
    }

    /// The trunk alone: the next-N draft block is left in the file.
    pub fn load(ctx: &Arc<Context>, g: &impl GgufSource) -> Result<Qwen4Exp, String> {
        Self::load_with(ctx, g, false)
    }

    /// As [`Self::load`]; with `draft`, also the next-N draft block (`blk.<n_layer>` and its
    /// `nextn.*` weights: another 512 expert buffers), for [`Self::draft_wide`].
    pub fn load_with(ctx: &Arc<Context>, g: &impl GgufSource, draft: bool) -> Result<Qwen4Exp, String> {
        Self::load_held(ctx, g, draft, Self::choose(ctx, g, draft))
    }

    /// As [`Self::load_with`], with the weights where the caller says.
    pub fn load_held(ctx: &Arc<Context>, g: &impl GgufSource, draft: bool, held: Held) -> Result<Qwen4Exp, String> {
        crate::qwen35::loading_as(match held { Held::Experts => Some("experts"), Held::File => Some("on"), Held::Whole | Held::Host => None },
                                  || Self::load_as(ctx, g, draft, held))
    }
    fn load_as(ctx: &Arc<Context>, g: &impl GgufSource, draft: bool, held: Held) -> Result<Qwen4Exp, String> {
        let cfg = Cfg::from_gguf(g)?;
        let (d, hcd) = (cfg.d, cfg.hc * cfg.d);
        if cfg.n_expert == 0 { return Err("qwen4exp: a file with no experts (dense feed-forward) is not handled".into()); }
        if cfg.n_head % cfg.n_head_kv != 0 { return Err("qwen4exp: head_count is not a multiple of head_count_kv".into()); }
        if cfg.head_v_dim() * cfg.n_v_heads != cfg.d_inner || cfg.n_v_heads % cfg.n_k_heads != 0 {
            return Err("qwen4exp: inconsistent gated delta net head geometry".into());
        }
        if cfg.n_rot > cfg.head_dim || cfg.n_rot > cfg.idx_dim || cfg.n_rot % 2 != 0 {
            return Err(format!("qwen4exp: rope.dimension_count {} does not fit the head widths", cfg.n_rot));
        }
        // Every rotary pair must take the text position: with interleaved sections that holds
        // when the three sections cover all pairs (11 + 11 + 10 = 32 here).
        if let Some(Meta::Arr(s)) = g.metadata().get("qwen4exp.rope.dimension_sections") {
            let s: Vec<u64> = s.iter().map(|m| match m { Meta::U(v) => *v, Meta::I(v) => *v as u64, _ => 0 }).collect();
            let half = cfg.n_rot as u64 / 2;
            let covered = (0..half).all(|i| s.get((i % 3) as usize).is_some_and(|&n| i < 3 * n));
            if !covered { return Err(format!("qwen4exp: rope sections {s:?} leave some of the {half} pairs unrotated for text, which is not handled")); }
        }
        let has = |n: &str| g.tensor(n).is_some();
        let head = if has("output.weight") { "output.weight" } else { "token_embd.weight" };
        let ties_libcxx = std::env::var("FERRIC_QWEN4_TIES").as_deref() == Ok("libcxx");

        let on_device = if matches!(held, Held::Whole | Held::Experts) && !ties_libcxx {
            match dev::Dev::load(ctx, g, &cfg, head, held == Held::Experts) {
                Ok(d) => Some(Box::new(d)),
                Err(e) => { if !ferric_tensor::survey::on() { eprintln!("qwen4exp: the device kernels cannot run this file ({e}); it takes the host path"); } None }
            }
        } else { None };
        let held = if on_device.is_some() || held == Held::File { held } else { Held::Host };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in if on_device.is_some() { 0..0 } else { 0..cfg.n_layer } {
            layers.push(Self::load_block(ctx, g, &cfg, il, cfg.recurrent[il], cfg.compress[il])?);
            // Each block allocates 512 expert buffers; commit them before the next burst.
            ctx.flush();
        }
        let nextn = if draft {
            if cfg.n_nextn != 1 { return Err(format!("qwen4exp: the draft block was asked for, but the file has {} next-N blocks (one is handled)", cfg.n_nextn)); }
            if cfg.nextn_recurrent { return Err("qwen4exp: a next-N draft block with a gated delta net is not handled (the reference's is attention)".into()); }
            let il = cfg.n_layer;
            let b = |s: &str| format!("blk.{il}.nextn.{s}.weight");
            let eh_proj = qm(ctx, g, &b("eh_proj"))?;
            if eh_proj.rows() != d || eh_proj.cols() != 2 * d { return Err(format!("blk.{il}.nextn.eh_proj is {}x{}", eh_proj.rows(), eh_proj.cols())); }
            let n = NextN {
                layer: Self::load_block(ctx, g, &cfg, il, false, cfg.nextn_compress)?,
                eh_proj,
                enorm: f32t(ctx, g, &b("enorm"), &[d])?,
                hnorm: f32t(ctx, g, &b("hnorm"), &[hcd])?,
                head_hc: HcW {
                    norm: f32t(ctx, g, &b("hc_head_norm"), &[hcd])?,
                    down: qm(ctx, g, &b("hc_head_down"))?,
                    up: qm(ctx, g, &b("hc_head_up"))?,
                    inject: false,
                },
            };
            ctx.flush();
            Some(n)
        } else { None };

        let head_hc = HcW {
            norm: f32t(ctx, g, "output_hc_norm.weight", &[hcd])?,
            down: qm(ctx, g, "output_hc_down.weight")?,
            up: qm(ctx, g, "output_hc_up.weight")?,
            inject: false,
        };
        let ple_table = match &cfg.ple {
            Some(p) => {
                let name = "per_layer_token_embd.weight";
                let t = g.tensor(name).ok_or_else(|| format!("no tensor '{name}' (is the second file of the model next to the first?)"))?;
                if has("per_layer_token_embd.scale") { return Err("per_layer_token_embd.scale (an FP8 table) is not handled".into()); }
                if t.dims.len() != 2 || t.dims[0] as usize != p.dim { return Err(format!("{name}: shape {:?}", t.dims)); }
                let need = (0..p.n_heads()).map(|h| p.head_offsets[h] + p.head_vocab[h]).max().unwrap_or(0);
                if t.dims[1] < need { return Err(format!("{name} has {} rows, too few for the PLE head ranges ({need})", t.dims[1])); }
                let (path, off, len) = g.tensor_file_range(name)
                    .ok_or_else(|| format!("{name}: this source cannot say where the table lies on disk, and it is too large to load"))?;
                let row_bytes = ferric_gguf::type_size(t.ggml_type, p.dim)?;
                if len != row_bytes as u64 * t.dims[1] { return Err(format!("{name}: {len} bytes on disk, {} rows of {row_bytes}", t.dims[1])); }
                let file = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                Some(PleTable { file, seat: Mutex::new(()), off, rows: t.dims[1], row_bytes, ty: t.ggml_type, dim: p.dim })
            }
            None => None,
        };
        let emb = g.tensor("token_embd.weight").ok_or("no token_embd")?;
        let emb_type = emb.ggml_type;
        let emb_row_bytes = ferric_gguf::type_size(emb_type, d)?;
        if emb.dims != [d as u64, cfg.n_vocab as u64] { return Err(format!("token_embd is {:?}, expected [{d}, {}]", emb.dims, cfg.n_vocab)); }
        let tok_embd = TokTable::load(g, "token_embd.weight")?;
        // On the device path the head is there already.
        let lm_head = if on_device.is_some() { None } else { Some(qm(ctx, g, head)?) };
        Ok(Qwen4Exp {
            ones_d: Tensor::from_vec(ctx, &vec![1f32; d], &[d]),
            ties_libcxx, dev: on_device,
            sel_stats: Mutex::new(SelectorStats::default()),
            lm_head,
            tok_embd, emb_type, emb_row_bytes, layers, nextn, head_hc, ple_table,
            held, cfg, ctx: ctx.clone(),
        })
    }

    /// Where the weights are to lie. It is decided here and nowhere else, the same way on every platform:
    ///
    /// - A model that fits what this process may take ([`ferric_tensor::bound::may_take`]: what is left of `--fit-gb`, or
    ///   without it of the memory available now, less what is left to others) is held whole and runs on the device, with or
    ///   without `--file-weights`. So does one where the system does not say how much there is.
    /// - One that does not fit has its experts stay in the file and copied as they are picked. Where there is no room for the
    ///   rest either, and the device reads the file's pages in place, all of it stays there and is run from the host.
    ///
    /// `FERRIC_Q4_HOST=1` takes the host path whatever fits, with the weights where `--file-weights` says; `=0` keeps to
    /// the device path, with the experts copied as they are picked where they do not all fit. Which it is, is said on
    /// stderr when the model is loaded.
    #[cfg(not(target_arch = "wasm32"))]
    fn choose(ctx: &Arc<Context>, g: &impl GgufSource, draft: bool) -> Held {
        use crate::qwen35::{file_weights, only_experts_in_file, reads_in_place};
        let say = |s: String| if !ferric_tensor::survey::on() { eprintln!("qwen4exp: {s}"); };
        let forced = std::env::var("FERRIC_Q4_HOST").ok();
        if forced.as_deref().is_some_and(|v| v != "0") { say("the pass runs from the host (FERRIC_Q4_HOST)".into()); return Held::Host; }
        // What it would take whole, with a conversation of some length: found by running the loader on nothing.
        let Ok((m, need)) = crate::fit::survey(g, |dry| Self::load_held(ctx, dry, draft, Held::Whole)) else { return Held::Host }; // the loader will say what it is
        let (runs, takes) = (m.on_device(), crate::fit::takes(&need, m.cfg.n_vocab, m.state_bytes(LONG)));
        let may = ferric_tensor::bound::may_take(ctx);
        let fits = may.is_none_or(|may| takes <= may) && !(file_weights() && ferric_tensor::filew::budget().is_some_and(|b| need.copied > b));
        let but_experts = if runs && !fits { crate::fit::survey(g, |dry| Self::load_held(ctx, dry, draft, Held::Experts)).ok() } else { None }
            .map(|(m, need)| crate::fit::takes(&need, m.cfg.n_vocab, m.state_bytes(SHORT)) + PLACES);
        let fits_but_experts = but_experts.is_some_and(|n| may.is_none_or(|may| n <= may));
        let held = held(Asked { runs, fits, fits_but_experts, said: said(), only_experts: only_experts_in_file(),
                                device: forced.is_some(), in_place: reads_in_place(ctx, g),
                                kept: !ferric_tensor::bound::asked() || ferric_tensor::filew::footprint().is_some() });
        let gb = |n: u64| n as f64 / (1u64 << 30) as f64;
        let why = match may {
            _ if !runs => "the device kernels cannot run this file".into(),
            Some(may) => format!("in memory it takes about {:.1} GB with a conversation in it{}, and {:.1} may be taken", gb(takes),
                                 but_experts.map_or(String::new(), |n| format!(", {:.1} without its experts", gb(n))), gb(may)),
            None => format!("in memory it takes about {:.1} GB with a conversation in it, and this system does not say how much may be taken", gb(takes)),
        };
        say(format!("{}: {why}", match held {
            Held::Whole => "all weights in memory, the pass on the device",
            Held::Experts => "the experts stay in the file and are copied as they are picked, the pass on the device",
            Held::File => "the weights stay in the file and are read there in place, the pass from the host",
            Held::Host => "the pass from the host",
        }));
        held
    }
    #[cfg(target_arch = "wasm32")]
    fn choose(_: &Arc<Context>, _: &impl GgufSource, _: bool) -> Held { Held::Host }
    /// Where the weights lie.
    pub fn held(&self) -> Held { self.held }
    /// Whether the forward pass runs on the device.
    pub fn on_device(&self) -> bool { self.dev.is_some() }

    /// One block's weights: `recurrent` picks the gated delta net or attention, `kpool` is the
    /// attention selector's cells per block (0 for none).
    fn load_block(ctx: &Arc<Context>, g: &impl GgufSource, cfg: &Cfg, il: usize, recurrent: bool, kpool: usize) -> Result<Layer, String> {
        let (hc, hcd) = (cfg.hc, cfg.hc * cfg.d);
        let has = |n: &str| g.tensor(n).is_some();
        // Two matmuls that read the same input: the merged `[a | b]` weight the converter writes,
        // or the two separate ones stacked the same way.
        let merged = |m: &str, a: &str, b: &str| -> Result<QMatrix, String> {
            if has(m) { qm(ctx, g, m) } else { qm_cat(ctx, g, &[a, b]) }
        };
        let dims = |n: &str, want: &[usize]| -> Result<(), String> {
            let t = g.tensor(n).ok_or_else(|| format!("no tensor '{n}'"))?;
            let got: Vec<usize> = t.dims.iter().map(|&x| x as usize).collect();
            if got.iter().product::<usize>() != want.iter().product::<usize>() {
                return Err(format!("{n}: shape {got:?}, expected {want:?}"));
            }
            Ok(())
        };
        let b = |s: &str| format!("blk.{il}.{s}");
        let hcw = |kind: &str| -> Result<HcW, String> {
            dims(&b(&format!("hc_{kind}_norm.weight")), &[hcd])?;
            let down = merged(&b(&format!("hc_{kind}_down_inject.weight")), &b(&format!("hc_{kind}_down.weight")), &b(&format!("hc_{kind}_inject.weight")))?;
            if down.rows() != cfg.hc_rank + hc || down.cols() != hcd { return Err(format!("blk.{il} hc_{kind} down/inject is {}x{}", down.rows(), down.cols())); }
            Ok(HcW {
                norm: f32t(ctx, g, &b(&format!("hc_{kind}_norm.weight")), &[hcd])?,
                down, up: qm(ctx, g, &b(&format!("hc_{kind}_up.weight")))?, inject: true,
            })
        };
        let mixer = if recurrent {
            let conv_dim = cfg.key_dim() * 2 + cfg.d_inner;
            let qkvz = merged(&b("attn_qkv_gate.weight"), &b("attn_qkv.weight"), &b("attn_gate.weight"))?;
            if qkvz.rows() != conv_dim + cfg.d_inner { return Err(format!("blk.{il} attn_qkv_gate has {} rows", qkvz.rows())); }
            let beta_alpha = merged(&b("ssm_beta_alpha.weight"), &b("ssm_beta.weight"), &b("ssm_alpha.weight"))?;
            if beta_alpha.rows() != 2 * cfg.n_v_heads { return Err(format!("blk.{il} ssm_beta_alpha has {} rows", beta_alpha.rows())); }
            Mixer::Gdn(GdnW {
                qkvz, beta_alpha,
                conv1d: f32t(ctx, g, &b("ssm_conv1d.weight"), &[conv_dim, cfg.conv_kernel])?,
                dt_bias: f32t(ctx, g, &b("ssm_dt.bias"), &[cfg.n_v_heads])?,
                a: f32t(ctx, g, &b("ssm_a"), &[cfg.n_v_heads])?,
                norm: f32t(ctx, g, &b("ssm_norm.weight"), &[cfg.head_v_dim()])?,
                out: qm(ctx, g, &b("ssm_out.weight"))?,
            })
        } else {
            let q = qm(ctx, g, &b("attn_q.weight"))?;
            if q.rows() != cfg.n_head * cfg.head_dim * 2 { return Err(format!("blk.{il} attn_q has {} rows; expected [q | gate] per head", q.rows())); }
                            Mixer::Attn(AttnW {
                q, k: qm(ctx, g, &b("attn_k.weight"))?, v: qm(ctx, g, &b("attn_v.weight"))?,
                o: qm(ctx, g, &b("attn_output.weight"))?,
                q_norm: f32t(ctx, g, &b("attn_q_norm.weight"), &[cfg.head_dim])?,
                k_norm: f32t(ctx, g, &b("attn_k_norm.weight"), &[cfg.head_dim])?,
                idx_q: qm(ctx, g, &b("indexer.q_proj.weight"))?,
                idx_k: qm(ctx, g, &b("indexer.k_proj.weight"))?,
                idx_q_norm: g.dequant(&b("indexer.q_norm.weight"))?,
                idx_k_norm: g.dequant(&b("indexer.k_norm.weight"))?,
                kpool,
            })
        };
        let ple = match &cfg.ple {
            Some(p) if p.layer == il => {
                let w = g.dequant(&b("ple_conv1d.weight"))?;
                if w.len() != p.conv_kernel * hcd { return Err(format!("blk.{il} ple_conv1d has {} values", w.len())); }
                // GGUF [kernel, hc*d]: channel-major, the kernel's taps fastest.
                let taps = (0..p.conv_kernel).map(|k| {
                    let row: Vec<f32> = (0..hcd).map(|c| w[c * p.conv_kernel + k]).collect();
                    Tensor::from_vec(ctx, &row, &[hcd])
                }).collect();
                Some(PleW {
                    key: qm(ctx, g, &b("ple_key.weight"))?,
                    value: qm(ctx, g, &b("ple_value.weight"))?,
                    norm_key: f32t(ctx, g, &b("ple_norm_key.weight"), &[hcd])?,
                    norm_query: f32t(ctx, g, &b("ple_norm_query.weight"), &[hcd])?,
                    norm_conv: f32t(ctx, g, &b("ple_norm_conv.weight"), &[hcd])?,
                    taps,
                })
            }
            _ => None,
        };
        Ok(Layer { hc_attn: hcw("attn")?, hc_ffn: hcw("ffn")?, mixer, ffn: Self::load_ffn(ctx, g, il, cfg)?, ple })
    }

    /// Router, the routed experts ([`Self::load_experts`]), the shared expert and its gate.
    fn load_ffn(ctx: &Arc<Context>, g: &impl GgufSource, il: usize, cfg: &Cfg) -> Result<MoeFfn, String> {
        let b = |s: &str| format!("blk.{il}.{s}");
        Ok(MoeFfn {
            router: f32t(ctx, g, &b("ffn_gate_inp.weight"), &[cfg.n_expert, cfg.d])?,
            experts: MoeExperts::PerExpert(Self::load_experts(ctx, g, il, cfg)?),
            shared: Some(Expert {
                gate_up: qm_pair(ctx, g, &b("ffn_gate_shexp.weight"), &b("ffn_up_shexp.weight"))?,
                down: qm(ctx, g, &b("ffn_down_shexp.weight"))?,
            }),
            sh_gate: Some(f32t(ctx, g, &b("ffn_gate_inp_shexp.weight"), &[cfg.d])?),
            n_used: cfg.n_expert_used,
            sigmoid: false,
            sel_bias: None,
            gpu_bias: None,
            scale: 1.0,
        })
    }

    /// One block's routed experts: spans of the model file when file-backed weights are on
    /// ([`crate::qwen35::file_experts`]: nothing is read here), else read, repacked and uploaded.
    pub fn load_experts(ctx: &Arc<Context>, g: &impl GgufSource, il: usize, cfg: &Cfg) -> Result<Vec<Expert>, String> {
        let b = |s: &str| format!("blk.{il}.{s}");
        let (ne, eff, d) = (cfg.n_expert, cfg.expert_ff, cfg.d);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(experts) = crate::qwen35::file_experts(ctx, g, il, ne, eff, d) { return Ok(experts); }
        let ty = |n: &str| g.tensor(n).map(|t| t.ggml_type).ok_or_else(|| format!("no tensor '{n}'"));
        let (gt, ut, dt) = (ty(&b("ffn_gate_exps.weight"))?, ty(&b("ffn_up_exps.weight"))?, ty(&b("ffn_down_exps.weight"))?);
        if gt != ut { return Err(format!("blk.{il}: gate/up expert formats differ ({gt} vs {ut})")); }
        for t in [gt, dt] {
            if QMatrix::block_bytes(t).is_none() { return Err(format!("blk.{il}: expert format {t} has no packed kernel")); }
        }
        let (gf, uf, df) = (g.raw(&b("ffn_gate_exps.weight"))?, g.raw(&b("ffn_up_exps.weight"))?, g.raw(&b("ffn_down_exps.weight"))?);
        // The expert is the slowest dimension and every expert is whole rows, so each one is a
        // contiguous run of bytes.
        let gu_per = ferric_gguf::type_size(gt, eff * d)?;
        let dn_per = ferric_gguf::type_size(dt, d * eff)?;
        if gf.len() != ne * gu_per || uf.len() != ne * gu_per || df.len() != ne * dn_per {
            return Err(format!("blk.{il}: expert tensors are {} / {} / {} bytes, expected {} / {} / {}",
                               gf.len(), uf.len(), df.len(), ne * gu_per, ne * gu_per, ne * dn_per));
        }
        let mut experts = Vec::with_capacity(ne);
        let mut gu = Vec::with_capacity(2 * gu_per);
        for e in 0..ne {
            gu.clear();
            gu.extend_from_slice(&gf[e * gu_per..(e + 1) * gu_per]);
            gu.extend_from_slice(&uf[e * gu_per..(e + 1) * gu_per]);
            experts.push(Expert {
                gate_up: QMatrix::from_bytes(ctx, &gu, gt, 2 * eff, d)?,
                down: QMatrix::from_bytes(ctx, &df[e * dn_per..(e + 1) * dn_per], dt, d, eff)?,
            });
        }
        Ok(experts)
    }

    fn embed(&self, tokens: &[u32]) -> Tensor {
        Tensor::from_vec(&self.ctx, &self.embed_rows(tokens), &[tokens.len(), self.cfg.d])
    }
    fn embed_rows(&self, tokens: &[u32]) -> Vec<f32> {
        let (d, rb) = (self.cfg.d, self.emb_row_bytes);
        let mut v = Vec::with_capacity(tokens.len() * d);
        for &t in tokens {
            assert!((t as usize) < self.cfg.n_vocab, "token id {t} is outside the vocabulary of {}", self.cfg.n_vocab);
            v.extend(ferric_gguf::deq_raw(&self.tok_embd[t as usize * rb..(t as usize + 1) * rb], d, self.emb_type).expect("embed row"));
        }
        v
    }

    /// RMS norm of each stream on its own, then the per-stream weight: `[T, hc*d]` in and out.
    fn grouped_norm(&self, x: &Tensor, w: &Tensor) -> Tensor {
        let (t, hc, d) = (x.shape[0], self.cfg.hc, self.cfg.d);
        x.reshape(&[t * hc, d]).rmsnorm(&self.ones_d, self.cfg.eps).reshape(&[t, hc * d]).mul(w)
    }

    /// The mixer before a block (or the head): the stream the block reads, `[T, d]`, and the
    /// weights that scatter the block's output back, `[T, hc]` (none for the head).
    fn hc_mix(&self, x: &Tensor, w: &HcW, il: usize) -> (Tensor, Option<Tensor>) {
        let (t, hc, d, rank) = (x.shape[0], self.cfg.hc, self.cfg.d, self.cfg.hc_rank);
        let inv = x.scalar(1.0 / hc as f32);
        let xn = self.grouped_norm(x, &w.norm);
        trace("hc_norm", il, &xn);
        let li = xn.matmul_q(&w.down).mul(&inv);
        let (lo, inj) = if w.inject {
            (li.narrow(1, 0, rank).contiguous(), Some(li.narrow(1, rank, hc).contiguous()))
        } else { (li, None) };
        if let Some(i) = &inj { trace("hc_inject", il, i); }
        let gate = lo.silu().matmul_q(&w.up);
        trace("hc_gate", il, &gate);
        let mixed = xn.mul(&gate.sigmoid()).reshape(&[t, hc, d]).sum(&[1], false).mul(&inv);
        trace("hc_mixed", il, &mixed);
        (mixed, inj)
    }

    /// Every stream adds the same block output, scaled by its own weight `2*sigmoid(inject)`.
    fn hc_combine(&self, res: &Tensor, out: &Tensor, inj: &Tensor) -> Tensor {
        let (t, hc, d) = (res.shape[0], self.cfg.hc, self.cfg.d);
        let w = inj.sigmoid().mul(&inj.scalar(2.0)).reshape(&[t, hc, 1]);
        res.reshape(&[t, hc, d]).add(&out.reshape(&[t, 1, d]).mul(&w)).reshape(&[t, hc * d])
    }

    /// The feed-forward: `top-k` routed experts weighted by their renormalised router
    /// probabilities, plus the shared expert scaled by its own sigmoid gate.
    ///
    /// The router's choice is read back once for all rows; each expert that any row chose then
    /// runs once over the rows that chose it, and the results are put back in row order. (The
    /// shared `MoeFfn::forward` reaches the same numbers one row at a time; a long prompt is
    /// several hundred times more dispatches that way.)
    ///
    /// `pos` is the position of the first row when the rows are consecutive positions of one
    /// sequence; `None` when they are different sequences (a decode batch), where the routing
    /// files, which are keyed by position, do not apply.
    fn moe(&self, h: &Tensor, m: &MoeFfn, il: usize, pos: Option<usize>) -> Tensor {
        let c = &self.cfg;
        let (k, ne) = (c.n_expert_used, c.n_expert);
        let MoeExperts::PerExpert(experts) = &m.experts else { unreachable!("qwen4exp loads one weight pair per expert") };
        let logits = pollster::block_on(h.matmul_bt(&m.router).to_vec());
        // per expert: (row, slot within the row's top-k, weight)
        let mut chosen: Vec<Vec<(u32, usize, f32)>> = vec![Vec::new(); ne];
        let mut order: Vec<usize> = Vec::with_capacity(ne);
        for (row, lg) in logits.chunks_exact(ne).enumerate() {
            let max = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = lg.iter().map(|x| (x - max).exp()).collect();
            let total: f32 = p.iter().sum();
            order.clear();
            order.extend(0..ne);
            order.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap());
            let sel: &[usize] = match pos.and_then(|p| forced_route(il, p + row)) {
                Some(f) => { assert!(f.iter().all(|&e| e < ne), "routing file names an expert past {ne}"); f }
                None => &order[..k],
            };
            assert_eq!(sel.len(), k, "block {il} row {row}: {} experts given, {k} expected", sel.len());
            // softmax, then the chosen probabilities renormalised to sum to one (the reference
            // clamps the sum at 2^-14, the smallest normal half float)
            let sum: f32 = sel.iter().map(|&e| p[e] / total).sum::<f32>().max(1.0 / 16384.0);
            for (slot, &e) in sel.iter().enumerate() { chosen[e].push((row as u32, slot, p[e] / total / sum)); }
            if let Some(pos) = pos {
                route_log(il, pos + row, sel, (p[order[k - 1]] - p[order[k.min(ne - 1)]]) / total);
                router_log(il, pos + row, &order[..k], lg);
            }
        }
        // The choice is known and nothing that reads these experts has been recorded yet: have the
        // missing ones read together (file-backed experts only; packed ones have no spans).
        #[cfg(not(target_arch = "wasm32"))]
        ferric_tensor::filew::bring_in(experts.iter().zip(&chosen).filter(|(_, r)| !r.is_empty()).flat_map(|(e, _)| e.file_spans()));
        // Nothing is read back from here to the end of the block's feed-forward, so all of it goes to
        // the device as one submit: eight experts are some thirty dispatches.
        ferric_tensor::batch(&self.ctx, || self.moe_run(h, m, experts, &chosen))
    }

    /// The experts named in `chosen` (per expert: row, slot within that row's top-k, weight), each
    /// once over its rows, summed back in row order, plus the shared expert.
    fn moe_run(&self, h: &Tensor, m: &MoeFfn, experts: &[Expert], chosen: &[Vec<(u32, usize, f32)>]) -> Tensor {
        let c = &self.cfg;
        let (t, d, k) = (h.shape[0], c.d, c.n_expert_used);
        let mut parts: Vec<Tensor> = Vec::new();
        let mut back = vec![0u32; t * k];
        let mut weights: Vec<f32> = Vec::with_capacity(t * k);
        for (e, rows) in chosen.iter().enumerate().filter(|(_, r)| !r.is_empty()) {
            let x = if rows.len() == t { h.clone() } else { h.gather_rows(&rows.iter().map(|r| r.0).collect::<Vec<u32>>()) };
            parts.push(experts[e].forward(&x, c.expert_ff));
            for &(row, slot, w) in rows {
                back[row as usize * k + slot] = weights.len() as u32;
                weights.push(w);
            }
        }
        // Concatenate pairwise: folding left would copy the growing result once per expert.
        while parts.len() > 1 {
            parts = parts.chunks(2).map(|p| if p.len() == 2 { p[0].cat(&p[1], 0) } else { p[0].clone() }).collect();
        }
        let weighted = parts[0].mul(&Tensor::from_vec(&self.ctx, &weights, &[t * k, 1]));
        let routed = weighted.gather_rows(&back).reshape(&[t, k, d]).sum(&[1], false);
        let (Some(shared), Some(sg)) = (&m.shared, &m.sh_gate) else { return routed };
        let gate = h.matmul_bt(&sg.reshape(&[1, d])).sigmoid();
        routed.add(&shared.forward(h, c.shared_ff).mul(&gate))
    }

    /// Rotary on the first `n_rot` dims of each head, for the consecutive cells from `cell`.
    fn rope(&self, x: &Tensor, n_heads: usize, cell: usize, spans: &[Span]) -> Tensor {
        let (t, hd, n_rot) = (x.shape[0], self.cfg.head_dim, self.cfg.n_rot);
        let x3 = x.reshape(&[t, n_heads, hd]);
        let turned = x3.narrow(2, 0, n_rot).contiguous().reshape(&[t, n_heads * n_rot]);
        let r = if spans.iter().any(|s| s.cell < cell + t && cell < s.cell + s.lines * s.cols) {
            // Picture cells among these rows: every row gets its own three positions, laid out
            // component by component (the fourth is unused).
            let at: Vec<[u32; 3]> = (cell..cell + t).map(|i| rope_pos(spans, i)).collect();
            let mut pos: Vec<u32> = Vec::with_capacity(4 * t);
            for k in 0..3 { pos.extend(at.iter().map(|p| p[k])); }
            pos.resize(4 * t, 0);
            let [a, b, c] = self.cfg.rope_sections.expect("checked when the picture was fed");
            turned.rope_mrope(n_heads, n_rot, self.cfg.rope_base, &pos, [a, b, c, 0], MropeMode::Interleaved)
        } else {
            // Text only: one position per row, consecutive.
            turned.rope(n_heads, n_rot, self.cfg.rope_base, rope_pos(spans, cell)[0] as usize)
        }.reshape(&[t, n_heads, n_rot]);
        if n_rot == hd { return r.reshape(&[t, n_heads * hd]); }
        r.cat(&x3.narrow(2, n_rot, hd - n_rot), 2).reshape(&[t, n_heads * hd])
    }

    fn gdn(&self, h: &Tensor, w: &GdnW, st: &mut LayerState) -> Tensor {
        let c = &self.cfg;
        let (t, nk, nv) = (h.shape[0], c.n_k_heads, c.n_v_heads);
        let (dk, dv, kd) = (c.head_k_dim, c.head_v_dim(), c.key_dim());
        let (qo, zo) = (2 * kd + c.d_inner, c.d_inner);
        let proj = h.matmul_q(&w.qkvz);
        // The gate kernel reads alpha then beta; the file stores beta then alpha.
        let ba = h.matmul_q(&w.beta_alpha);
        let ab = ba.narrow(1, nv, nv).cat(&ba.narrow(1, 0, nv), 1);
        let pad = c.conv_kernel - 1;
        let (prev_conv, prev_state) = match std::mem::replace(st, LayerState::Empty) {
            LayerState::Gdn { state, conv } => (conv, Some(state)),
            _ => (Tensor::zeros(&self.ctx, &[pad, qo]), None),
        };
        let (conv, conv_tail, v) = nn::gdn_conv(&proj, &prev_conv, &w.conv1d, qo, c.conv_kernel, c.d_inner, 2 * kd);
        let gb = nn::gdn_gate(&ab, &w.dt_bias, &w.a, nv, 0);
        let (q, k) = nn::gdn_qk(&conv, nk, dk, nv / nk, qo, 1.0 / (dk as f32).sqrt(), c.eps);
        let v = v.reshape(&[t, nv, dv]);
        let (o, state) = q.gated_delta_rule_stateful(&k, &v, &gb, nv, dk, dv, prev_state.as_ref());
        *st = LayerState::Gdn { state, conv: conv_tail };
        // RMS norm per value head, gated by sigmoid(z): the one numerical difference from Qwen3.5.
        let z = proj.narrow(1, qo, zo).contiguous();
        o.rmsnorm(&w.norm, c.eps).reshape(&[t, nv * dv]).mul(&z.sigmoid()).matmul_q(&w.out)
    }

    /// Rows of different sequences, joined in order.
    fn stack_rows(mut rows: Vec<Tensor>) -> Tensor {
        while rows.len() > 1 {
            rows = rows.chunks(2).map(|p| if p.len() == 2 { p[0].cat(&p[1], 0) } else { p[0].clone() }).collect();
        }
        rows.remove(0)
    }

    /// The gated delta net for one token of each of several sequences. The projections and the
    /// per-row arithmetic run once over all rows; the conv window and the recurrent state are one
    /// per sequence and are read and written only through that sequence's cache. (Handed stacked
    /// rows, the conv and the recurrence would take them for consecutive steps of ONE sequence.)
    fn gdn_batch(&self, h: &Tensor, w: &GdnW, caches: &mut [&mut Cache], il: usize) -> Tensor {
        let c = &self.cfg;
        let (n, nk, nv) = (h.shape[0], c.n_k_heads, c.n_v_heads);
        let (dk, dv, kd) = (c.head_k_dim, c.head_v_dim(), c.key_dim());
        let (qo, zo) = (2 * kd + c.d_inner, c.d_inner);
        let proj = h.matmul_q(&w.qkvz);
        let ba = h.matmul_q(&w.beta_alpha);
        let ab = ba.narrow(1, nv, nv).cat(&ba.narrow(1, 0, nv), 1);
        let gb = nn::gdn_gate(&ab, &w.dt_bias, &w.a, nv, 0);
        let pad = c.conv_kernel - 1;
        let (mut conv_rows, mut v_rows, mut tails, mut prev_states) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for (i, cc) in caches.iter_mut().enumerate() {
            let (prev_conv, prev_state) = match std::mem::replace(&mut cc.layers[il], LayerState::Empty) {
                LayerState::Gdn { state, conv } => (conv, Some(state)),
                _ => (Tensor::zeros(&self.ctx, &[pad, qo]), None),
            };
            let (cv, tail, vv) = nn::gdn_conv(&proj.narrow(0, i, 1), &prev_conv, &w.conv1d, qo, c.conv_kernel, c.d_inner, 2 * kd);
            conv_rows.push(cv);
            v_rows.push(vv);
            tails.push(tail);
            prev_states.push(prev_state);
        }
        let (q, k) = nn::gdn_qk(&Self::stack_rows(conv_rows), nk, dk, nv / nk, qo, 1.0 / (dk as f32).sqrt(), c.eps);
        let v = Self::stack_rows(v_rows).reshape(&[n, nv, dv]);
        let mut outs = Vec::with_capacity(n);
        for (i, (cc, tail)) in caches.iter_mut().zip(tails).enumerate() {
            let (o, state) = q.narrow(0, i, 1).gated_delta_rule_stateful(&k.narrow(0, i, 1), &v.narrow(0, i, 1), &gb.narrow(0, i, 1), nv, dk, dv, prev_states[i].as_ref());
            outs.push(o.reshape(&[1, nv * dv]));
            cc.layers[il] = LayerState::Gdn { state, conv: tail };
        }
        let z = proj.narrow(1, qo, zo).contiguous();
        Self::stack_rows(outs).reshape(&[n, nv, dv]).rmsnorm(&w.norm, c.eps).reshape(&[n, nv * dv]).mul(&z.sigmoid()).matmul_q(&w.out)
    }

    /// Take the new cells' raw selector keys, and pool every block they complete.
    fn idx_append(&self, idx: &mut IdxState, raw: &[f32], w: &AttnW, spans: &[Span]) {
        let (dim, kp) = (self.cfg.idx_dim, w.kpool);
        idx.raw.extend_from_slice(raw);
        let n_cells = idx.raw.len() / dim;
        let mut p = idx.pooled.len() / dim;
        while (p + 1) * kp <= n_cells {
            // The mean of the members' raw keys (summed in member order), normed, then rotated to
            // the position of the first member.
            let mut key = idx.raw[p * kp * dim..(p * kp + 1) * dim].to_vec();
            for m in 1..kp {
                let row = &idx.raw[(p * kp + m) * dim..(p * kp + m + 1) * dim];
                for (a, b) in key.iter_mut().zip(row) { *a += *b; }
            }
            let inv = 1.0 / kp as f32;
            for a in key.iter_mut() { *a *= inv; }
            rms_norm_row(&mut key, &w.idx_k_norm, self.cfg.eps);
            rope_row(&mut key, rope_pos(spans, p * kp), self.cfg.n_rot, self.cfg.rope_base);
            idx.pooled.extend_from_slice(&key);
            p += 1;
        }
    }

    /// The additive mask `[t, s]` of the selector for `t` queries at ranks `s0..s0+t`: 0 on the
    /// cells a query attends to, a large negative number elsewhere.
    fn qsa_mask(&self, h: &Tensor, w: &AttnW, idx: &IdxState, s0: usize, spans: &[Span]) -> Tensor {
        let c = &self.cfg;
        let (t, dim, nh, kp) = (h.shape[0], c.idx_dim, c.idx_heads, w.kpool);
        let (s, n_top) = (s0 + t, c.idx_top_k / kp);
        let wscale = 1.0 / (dim as f32).sqrt();
        let mut q = pollster::block_on(h.matmul_q(&w.idx_q).to_vec());
        let mut m = vec![-1e30f32; t * s];
        let mut score = Vec::new();
        for i in 0..t {
            let r = s0 + i;
            let nv = (r + 1) / kp;
            let row = &mut m[i * s..(i + 1) * s];
            if nv <= n_top {
                row[..=r].fill(0.0);
                continue;
            }
            score.clear();
            let qi = &mut q[i * nh * dim..(i + 1) * nh * dim];
            for hq in qi.chunks_exact_mut(dim) {
                rms_norm_row(hq, &w.idx_q_norm, c.eps);
                rope_row(hq, rope_pos(spans, r), c.n_rot, c.rope_base);
            }
            for p in 0..nv {
                let key = &idx.pooled[p * dim..(p + 1) * dim];
                let mut sc = 0f32;
                for hq in qi.chunks_exact(dim) {
                    let dot: f32 = hq.iter().zip(key).map(|(a, b)| a * b).sum();
                    sc += dot.max(0.0) * wscale;
                }
                score.push(sc);
            }
            let picked = if self.ties_libcxx { top_k_kept(&score, n_top) } else { top_k_lowest_ties(&score, n_top) };
            if let Ok(mut st) = self.sel_stats.lock() {
                let mut sorted = score.clone();
                sorted.sort_by(|a, b| b.total_cmp(a));
                st.queries += 1;
                st.scored += nv as u64;
                st.dropped += (nv - n_top) as u64;
                st.ties_at_cut += u64::from(sorted[n_top - 1] == sorted[n_top]);
            }
            for p in picked { row[p * kp..(p + 1) * kp].fill(0.0); }
            // The query's own incomplete block: itself and the cells back to the last block end.
            for k in 0..(r + 1) % kp { row[r - k] = 0.0; }
        }
        Tensor::from_vec(&self.ctx, &m, &[t, s])
    }

    /// The projections of attention, before rotary: queries, the output gate, keys and values.
    fn attn_proj(&self, h: &Tensor, w: &AttnW) -> (Tensor, Tensor, Tensor, Tensor) {
        let c = &self.cfg;
        let (t, hd, nh, nkv) = (h.shape[0], c.head_dim, c.n_head, c.n_head_kv);
        // Each query head packs [q | gate].
        let qf = h.matmul_q(&w.q).reshape(&[t, nh, 2 * hd]);
        let q = qf.narrow(2, 0, hd).rmsnorm(&w.q_norm, c.eps).reshape(&[t, nh * hd]);
        let gate = qf.narrow(2, hd, hd).contiguous().reshape(&[t, nh * hd]);
        let k = h.matmul_q(&w.k).reshape(&[t, nkv, hd]).rmsnorm(&w.k_norm, c.eps).reshape(&[t, nkv * hd]);
        (q, gate, k, h.matmul_q(&w.v))
    }

    /// One sequence's part of attention: its rows (`h`, with unrotated `q` and `k`, `v`, and the
    /// raw selector keys when the block has a selector) in the cells `pos..`, against its own
    /// cells. Returns the heads' outputs before the gate.
    fn attn_seq(&self, h: &Tensor, (q, k, v): (&Tensor, &Tensor, &Tensor), raw: Option<&[f32]>, w: &AttnW, st: &mut LayerState, (pos, spans): (usize, &[Span])) -> Tensor {
        let c = &self.cfg;
        let (t, nh, nkv) = (h.shape[0], c.n_head, c.n_head_kv);
        let q = self.rope(q, nh, pos, spans);
        let k = self.rope(k, nkv, pos, spans);
        let (kc, vc, mut idx) = match std::mem::replace(st, LayerState::Empty) {
            LayerState::Attn { k: pk, v: pv, idx } => (pk.cat(&k, 0), pv.cat(v, 0), idx),
            _ => (k, v.clone(), IdxState::default()),
        };
        let s = kc.shape[0];
        assert_eq!(s, pos + t, "qwen4exp: the cache holds {} cells at position {pos}", s - t);
        let mut select = false;
        if let (Some(n_top), Some(raw)) = (c.idx_top_k.checked_div(w.kpool), raw) {
            // Raw keys are kept from the first token on: blocks are pooled from them much later.
            self.idx_append(&mut idx, raw, w, spans);
            // The last query sees the most complete blocks; nothing is dropped until they exceed
            // the budget of `n_top`.
            select = s >= (n_top + 1) * w.kpool;
        }
        let o = if select {
            nn::masked_attention_kv(&q, &kc, &vc, &self.qsa_mask(h, w, &idx, pos, spans), nh, nkv)
        } else if t == 1 {
            nn::decode_attention(&q, &kc, &vc, nh, nkv, 0.0)
        } else if t == s {
            nn::causal_attention(&q, &kc, &vc, nh, nkv, 0.0)
        } else {
            nn::causal_attention_kv(&q, &kc, &vc, nh, nkv, 0.0)
        };
        *st = LayerState::Attn { k: kc, v: vc, idx };
        o
    }

    fn attn(&self, h: &Tensor, w: &AttnW, st: &mut LayerState, at: (usize, &[Span])) -> Tensor {
        let (q, gate, k, v) = self.attn_proj(h, w);
        let raw = (w.kpool > 0).then(|| pollster::block_on(h.matmul_q(&w.idx_k).to_vec()));
        let o = self.attn_seq(h, (&q, &k, &v), raw.as_deref(), w, st, at);
        o.mul(&gate.sigmoid()).matmul_q(&w.o)
    }

    /// Attention for one token of each of several sequences: the projections run once over all
    /// rows; each row is then rotated to its own sequence's position and attends its own
    /// sequence's cells, chosen by its own sequence's selector blocks.
    fn attn_batch(&self, h: &Tensor, w: &AttnW, caches: &mut [&mut Cache], il: usize) -> Tensor {
        let n = h.shape[0];
        let (q, gate, k, v) = self.attn_proj(h, w);
        let raw = (w.kpool > 0).then(|| pollster::block_on(h.matmul_q(&w.idx_k).to_vec()));
        let dim = self.cfg.idx_dim;
        let mut outs = Vec::with_capacity(n);
        for (i, cc) in caches.iter_mut().enumerate() {
            let row = |x: &Tensor| x.narrow(0, i, 1).contiguous();
            let at = (cc.pos, cc.spans.as_slice());
            outs.push(self.attn_seq(&row(h), (&row(&q), &row(&k), &row(&v)), raw.as_ref().map(|r| &r[i * dim..(i + 1) * dim]), w, &mut cc.layers[il], at));
        }
        Self::stack_rows(outs).mul(&gate.sigmoid()).matmul_q(&w.o)
    }

    /// The table rows of every token, gathered and laid out one token per row with the heads side
    /// by side: `[T, n_heads * dim]`. Advances the cache's token history.
    fn ple_embed(&self, tokens: &[u32], cache: &mut Cache) -> Result<Tensor, String> {
        let v = self.ple_rows(tokens, cache)?;
        Ok(Tensor::from_vec(&self.ctx, &v, &[tokens.len(), v.len() / tokens.len()]))
    }
    fn ple_rows(&self, tokens: &[u32], cache: &mut Cache) -> Result<Vec<f32>, String> {
        let (p, table) = (self.cfg.ple.as_ref().expect("ple"), self.ple_table.as_ref().expect("ple table"));
        let mut rows = Vec::with_capacity(tokens.len() * p.n_heads());
        for &tok in tokens {
            p.rows(tok, &cache.prev, &mut rows);
            cache.prev.push(tok);
            if cache.prev.len() > p.ngram - 1 { cache.prev.remove(0); }
        }
        table.rows(&rows)
    }

    /// The per-layer embedding's value, gated per stream (`[T, hc*d]`), and that value normed for
    /// the conv. Every row on its own.
    fn ple_gated(&self, x: &Tensor, emb: &Tensor, w: &PleW) -> (Tensor, Tensor) {
        let (t, hc, d) = (x.shape[0], self.cfg.hc, self.cfg.d);
        let p = self.cfg.ple.as_ref().expect("ple");
        let key = self.grouped_norm(&emb.matmul_q(&w.key), &w.norm_key);
        let value = emb.matmul_q(&w.value);
        let query = self.grouped_norm(x, &w.norm_query);
        // Per-stream dot product, then a signed square root before the sigmoid. `hc` numbers per
        // token: done on the host.
        let s = pollster::block_on(key.mul(&query).reshape(&[t, hc, d]).sum(&[2], false).to_vec());
        let inv = 1.0 / (d as f32).sqrt();
        let gate: Vec<f32> = s.iter().map(|&raw| {
            let s = raw * inv;
            let sgn = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
            1.0 / (1.0 + (-(sgn * s.abs().max(1e-6).sqrt())).exp())
        }).collect();
        let gate = Tensor::from_vec(&self.ctx, &gate, &[t, hc, 1]);
        trace("ple_gate", p.layer, &gate);
        let gated = value.reshape(&[t, 1, d]).mul(&gate).reshape(&[t, hc * d]);
        trace("ple_gated_value", p.layer, &gated);
        let normalized = self.grouped_norm(&gated, &w.norm_conv);
        (gated, normalized)
    }

    /// The dilated depthwise causal conv over one sequence's normed gated values, before its
    /// activation: `normalized` holds that sequence's new rows, `hist` the rows it carried.
    fn ple_conv(&self, normalized: &Tensor, w: &PleW, hist: &mut Option<Tensor>) -> Tensor {
        let (t, hcd) = (normalized.shape[0], self.cfg.hc * self.cfg.d);
        let p = self.cfg.ple.as_ref().expect("ple");
        // out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation], dilation = the n-gram size. The
        // rows of earlier calls are prepended, so a chunked prefill equals a single one.
        let (kern, dil) = (p.conv_kernel, p.ngram);
        let n_hist = (kern - 1) * dil;
        let full = match hist.take() {
            Some(h) => h.cat(normalized, 0),
            None => Tensor::zeros(&self.ctx, &[n_hist, hcd]).cat(normalized, 0),
        };
        let mut conv: Option<Tensor> = None;
        for (k, tap) in w.taps.iter().enumerate() {
            let term = full.narrow(0, k * dil, t).mul(tap);
            conv = Some(match conv { Some(a) => a.add(&term), None => term });
        }
        *hist = Some(full.narrow(0, t, n_hist).contiguous());
        conv.expect("kernel")
    }

    /// The per-layer embedding block: a gated value on every stream, plus a dilated depthwise
    /// causal conv over the gated value's history.
    fn ple(&self, x: &Tensor, emb: &Tensor, w: &PleW, cache: &mut Cache) -> Tensor {
        let p = self.cfg.ple.as_ref().expect("ple");
        let (gated, normalized) = self.ple_gated(x, emb, w);
        let conv = self.ple_conv(&normalized, w, &mut cache.ple_hist).silu();
        trace("ple_conv_out", p.layer, &conv);
        x.add(&gated.add(&conv))
    }

    pub fn selector_stats(&self) -> SelectorStats {
        let mut s = self.sel_stats.lock().map(|s| *s).unwrap_or_default();
        if let Some(d) = &self.dev { s.ties_at_cut += d.ties(); }
        s
    }

    // The device path's side of the calls below: a prompt in pieces of `dev::ROWS`, each a pass.

    /// The rows of `tokens`, hidden or wide, with `emb(first, n)` giving a piece's embeddings.
    fn on_device_rows<'a>(&self, d: &dev::Dev, tokens: &[u32], cache: &mut Cache, wide: bool, emb: impl Fn(usize, usize) -> DevRows<'a>) -> Tensor {
        Self::stack_rows(self.pieces(tokens).map(|(at, c)| {
            let (ple, e) = (self.ple_of(c, cache), emb(at, c.len()));
            d.rows(e.as_emb(), ple.as_deref(), cache, c.len(), wide, &self.sel_stats)
        }).collect())
    }
    fn pieces<'t>(&self, tokens: &'t [u32]) -> impl Iterator<Item = (usize, &'t [u32])> { tokens.chunks(dev::ROWS).enumerate().map(|(i, c)| (i * dev::ROWS, c)) }
    fn ple_of(&self, tokens: &[u32], cache: &mut Cache) -> Option<Vec<f32>> {
        self.cfg.ple.as_ref().map(|_| self.ple_rows(tokens, cache).unwrap_or_else(|e| panic!("qwen4exp: {e}")))
    }

    /// Feed `tokens`, carrying every block's state in `cache`: the prompt in one call or in
    /// pieces, then one token per step. Returns the logits of every fed position, `[T, n_vocab]`.
    pub fn forward(&self, tokens: &[u32], cache: &mut Cache) -> Tensor {
        self.logits(&self.forward_hidden_cached(tokens, cache))
    }

    /// As [`Self::forward`], with the output head run on the last position only: `[1, n_vocab]`.
    /// A generation step needs no more, and a long prompt's full rows are gigabytes.
    pub fn forward_last(&self, tokens: &[u32], cache: &mut Cache) -> Tensor {
        if let Some(d) = &self.dev {
            assert!(!tokens.is_empty(), "qwen4exp forward needs at least one token");
            let mut out = None;
            for (at, c) in self.pieces(tokens) {
                let (ple, e) = (self.ple_of(c, cache), self.embed_rows(c));
                if at + c.len() == tokens.len() { out = Some(d.last(dev::Emb::Host(&e), ple.as_deref(), cache, c.len(), &self.sel_stats)); }
                else { d.skip(dev::Emb::Host(&e), ple.as_deref(), cache, c.len(), &self.sel_stats); }
            }
            return out.expect("the last piece");
        }
        let h = self.forward_hidden_cached(tokens, cache);
        self.logits(&h.narrow(0, h.shape[0] - 1, 1).contiguous())
    }

    /// The output head on rows of [`Self::forward_hidden_cached`].
    pub fn logits(&self, hidden: &Tensor) -> Tensor {
        if let Some(d) = &self.dev { return d.logits(hidden); }
        hidden.matmul_q(self.lm_head.as_ref().expect("the host path's head"))
    }

    /// The stream the output head reads (after the last mixer, which stands in for an output norm).
    ///
    /// More than [`Self::MAX_ROWS`] tokens are fed in pieces of that size, each against the cache
    /// the earlier ones filled: the same numbers as one pass (every block carries its state), with
    /// every intermediate bounded. One pass over a few thousand rows of the four-stream residual
    /// runs into per-dispatch limits.
    pub fn forward_hidden_cached(&self, tokens: &[u32], cache: &mut Cache) -> Tensor {
        if let Some(d) = &self.dev { return self.on_device_rows(d, tokens, cache, false, |at, n| DevRows::Host(self.embed_rows(&tokens[at..at + n]))); }
        Self::stack_rows(tokens.chunks(Self::MAX_ROWS).map(|c| self.head(&self.forward_rows(c, None, cache))).collect())
    }

    /// A prompt that holds pictures: as [`Self::forward_hidden_cached`], with each picture's tower rows
    /// in place of the embeddings of its tokens. The ids at a picture's place are not read. `cache`
    /// keeps where the pictures lie, so the steps after it are ordinary [`Self::forward_last`] calls.
    pub fn forward_pictures(&self, tokens: &[u32], pictures: &[Picture], cache: &mut Cache) -> Result<Tensor, String> {
        if self.cfg.rope_sections.is_none() { return Err("qwen4exp: this file has no rope.dimension_sections, so pictures have no positions".into()); }
        let mut end = 0;
        for p in pictures {
            let n = p.lines * p.cols;
            if n == 0 || p.start < end || p.start + n > tokens.len() {
                return Err(format!("qwen4exp: a picture of {}x{} tokens at {} does not fit a prompt of {} tokens", p.lines, p.cols, p.start, tokens.len()));
            }
            if p.rows.shape[..] != [n, self.cfg.d] {
                return Err(format!("qwen4exp: picture rows are {:?}, expected [{n}, {}]: this projector is for another model", p.rows.shape, self.cfg.d));
            }
            end = p.start + n;
        }
        let mut ids = tokens.to_vec();
        if let Some(ple) = &self.cfg.ple {
            for p in pictures { ids[p.start..p.start + p.lines * p.cols].fill(ple.image_token); }
        }
        cache.spans.extend(pictures.iter().map(|p| Span { cell: cache.pos + p.start, lines: p.lines, cols: p.cols }));
        let mut out = Vec::new();
        let piece = if self.dev.is_some() { dev::ROWS } else { Self::MAX_ROWS };
        for (i, c) in ids.chunks(piece).enumerate() {
            let at = i * piece;
            // The rows between pictures from the embedding table, the pictures' from the tower.
            let (mut parts, mut done) = (Vec::new(), 0);
            for p in pictures {
                let (a, b) = (p.start.max(at), (p.start + p.lines * p.cols).min(at + c.len()));
                if a >= b { continue; }
                if a - at > done { parts.push(self.embed(&c[done..a - at])); }
                parts.push(p.rows.narrow(0, a - p.start, b - a).contiguous());
                done = b - at;
            }
            if done < c.len() { parts.push(self.embed(&c[done..])); }
            let rows = Self::stack_rows(parts);
            out.push(match &self.dev {
                Some(d) => { let ple = self.ple_of(c, cache); d.rows(dev::Emb::Dev(&rows), ple.as_deref(), cache, c.len(), false, &self.sel_stats) }
                None => self.head(&self.forward_rows(c, Some(rows), cache)),
            });
        }
        Ok(Self::stack_rows(out))
    }

    /// The four streams after the last block, `[T, hc*d]`, before the output mixer: what the
    /// next-N draft block reads. [`Self::head`] of it is [`Self::forward_hidden_cached`].
    pub fn forward_wide(&self, tokens: &[u32], cache: &mut Cache) -> Tensor {
        if let Some(d) = &self.dev { return self.on_device_rows(d, tokens, cache, true, |at, n| DevRows::Host(self.embed_rows(&tokens[at..at + n]))); }
        Self::stack_rows(tokens.chunks(Self::MAX_ROWS).map(|c| self.forward_rows(c, None, cache)).collect())
    }

    /// The output mixer on rows of [`Self::forward_wide`] (at most [`Self::MAX_ROWS`] at a time).
    pub fn head(&self, wide: &Tensor) -> Tensor {
        if let Some(d) = &self.dev {
            let t = wide.shape[0];
            return Self::stack_rows((0..t).step_by(dev::ROWS).map(|a| d.head(&wide.narrow(0, a, dev::ROWS.min(t - a)))).collect());
        }
        self.hc_mix(wide, &self.head_hc, self.cfg.n_layer).0
    }

    /// Rows per pass of [`Self::forward_hidden_cached`].
    pub const MAX_ROWS: usize = 1024;

    /// **Batched decode**: advance several independent sequences by one token each in one pass.
    /// `tokens[i]` is the next token of `caches[i]`; row `i` of the result (`[N, n_vocab]`) is that
    /// sequence's logits. Each sequence must have been fed its prompt through its own cache.
    ///
    /// What is one per sequence stays with its sequence: the delta-net state and conv window
    /// (`gdn_batch`), the attention cells, position and selector blocks (`attn_batch`), the
    /// per-layer embedding's token history and conv window. Everything else (the stream mixers,
    /// the projections, the experts, the output head) is per-row arithmetic and runs once over all
    /// rows. `examples/batched_decode_qwen4exp.rs` checks every sequence of a batch against the
    /// same sequence decoded alone.
    pub fn forward_batch(&self, tokens: &[u32], caches: &mut [&mut Cache]) -> Tensor {
        if let Some(d) = &self.dev {
            assert!(!tokens.is_empty() && tokens.len() == caches.len(), "forward_batch needs exactly one token per sequence, and a sequence");
            return Self::stack_rows(tokens.chunks(dev::ROWS).zip(caches.chunks_mut(dev::ROWS)).map(|(ts, cs)| {
                let ple = self.cfg.ple.is_some().then(|| ts.iter().zip(cs.iter_mut()).flat_map(|(t, c)| self.ple_of(&[*t], c).expect("this model has them")).collect::<Vec<f32>>());
                d.step(&self.embed_rows(ts), ple.as_deref(), cs, &self.sel_stats)
            }).collect());
        }
        ferric_tensor::batch_through(&self.ctx, || self.forward_batch_host(tokens, caches))
    }
    fn forward_batch_host(&self, tokens: &[u32], caches: &mut [&mut Cache]) -> Tensor {
        let (n, hc, d) = (tokens.len(), self.cfg.hc, self.cfg.d);
        assert_eq!(n, caches.len(), "forward_batch needs exactly one token per sequence");
        assert!(n > 0, "forward_batch needs at least one sequence");
        let ple_emb = self.cfg.ple.as_ref().map(|_| {
            Self::stack_rows(tokens.iter().zip(caches.iter_mut())
                .map(|(&t, c)| self.ple_embed(&[t], c).unwrap_or_else(|e| panic!("qwen4exp: {e}"))).collect())
        });
        let mut x = self.embed(tokens).reshape(&[n, 1, d]).broadcast_to(&[n, hc, d]).contiguous().reshape(&[n, hc * d]);
        for (il, l) in self.layers.iter().enumerate() {
            if let (Some(w), Some(e)) = (&l.ple, &ple_emb) {
                let (gated, normalized) = self.ple_gated(&x, e, w);
                let conv = Self::stack_rows(caches.iter_mut().enumerate()
                    .map(|(i, c)| self.ple_conv(&normalized.narrow(0, i, 1).contiguous(), w, &mut c.ple_hist)).collect());
                x = x.add(&gated.add(&conv.silu()));
            }
            let (h, inj) = self.hc_mix(&x, &l.hc_attn, il);
            let y = match &l.mixer {
                Mixer::Gdn(w) => self.gdn_batch(&h, w, caches, il),
                Mixer::Attn(w) => self.attn_batch(&h, w, caches, il),
            };
            x = self.hc_combine(&x, &y, inj.as_ref().expect("block mixer"));
            let (h, inj) = self.hc_mix(&x, &l.hc_ffn, il);
            let y = self.moe(&h, &l.ffn, il, None);
            x = self.hc_combine(&x, &y, inj.as_ref().expect("block mixer"));
        }
        // After the blocks: attention reads `pos` as the position of the token being fed.
        for c in caches.iter_mut() { c.pos += 1; }
        #[cfg(not(target_arch = "wasm32"))]
        ferric_tensor::filew::tick(n);
        self.logits(&self.head(&x))
    }

    /// The blocks over consecutive rows of one sequence; `emb` replaces the tokens' own embeddings.
    fn forward_rows(&self, tokens: &[u32], emb: Option<Tensor>, cache: &mut Cache) -> Tensor {
        ferric_tensor::batch_through(&self.ctx, || self.forward_rows_host(tokens, emb, cache))
    }
    fn forward_rows_host(&self, tokens: &[u32], emb: Option<Tensor>, cache: &mut Cache) -> Tensor {
        let (t, hc, d) = (tokens.len(), self.cfg.hc, self.cfg.d);
        assert!(t > 0, "qwen4exp forward needs at least one token");
        let pos = cache.pos;
        let ple_emb = self.cfg.ple.as_ref().map(|_| self.ple_embed(tokens, cache).unwrap_or_else(|e| panic!("qwen4exp: {e}")));
        let emb = emb.unwrap_or_else(|| self.embed(tokens));
        trace("model.input_embed", 0, &emb);
        let mut x = emb.reshape(&[t, 1, d]).broadcast_to(&[t, hc, d]).contiguous().reshape(&[t, hc * d]);
        for (il, l) in self.layers.iter().enumerate() {
            if let (Some(w), Some(e)) = (&l.ple, &ple_emb) {
                trace("ple_embd", il, e);
                x = self.ple(&x, e, w, cache);
                trace("ple_out", il, &x);
            }
            let (h, inj) = self.hc_mix(&x, &l.hc_attn, il);
            let y = match &l.mixer {
                Mixer::Gdn(w) => self.gdn(&h, w, &mut cache.layers[il]),
                Mixer::Attn(w) => self.attn(&h, w, &mut cache.layers[il], (pos, &cache.spans)),
            };
            trace(if matches!(l.mixer, Mixer::Gdn(_)) { "linear_attn_out" } else { "attn_output" }, il, &y);
            x = self.hc_combine(&x, &y, inj.as_ref().expect("block mixer"));
            trace("hc_combine", il, &x);
            let (h, inj) = self.hc_mix(&x, &l.hc_ffn, il);
            let y = self.moe(&h, &l.ffn, il, Some(pos));
            trace("ffn_out", il, &y);
            x = self.hc_combine(&x, &y, inj.as_ref().expect("block mixer"));
            trace("l_last", il, &x);
        }
        cache.pos += t;
        #[cfg(not(target_arch = "wasm32"))]
        ferric_tensor::filew::tick(t);
        x
    }

    /// Whether the next-N draft block was loaded ([`Self::load_with`]).
    pub fn has_draft(&self) -> bool { self.nextn.is_some() }

    /// The next-N draft block on pairs: `tokens[i]` with `wide[i]`, the wide residual
    /// (`[T, hc*d]`) of the position BEFORE that token: the trunk's ([`Self::forward_wide`]) for a
    /// committed token, or this block's own previous output while a draft chains. The pairs sit
    /// at consecutive positions from `dc.pos` (a token's own position). Returns the block's wide
    /// residual for every pair; [`Self::draft_logits`] of row `i` guesses the token after
    /// `tokens[i]`.
    ///
    /// ```text
    /// x      = eh_proj . [enorm(token_embd[tok]) | hnorm(wide) stream s]      per stream s
    /// block  = attention with its own cells and selector, then the experts, as a trunk block
    /// logits = output . mix(x, nextn.hc_head)
    /// ```
    pub fn draft_wide(&self, tokens: &[u32], wide: &Tensor, dc: &mut DraftCache) -> Tensor {
        let nx = self.nextn.as_ref().expect("qwen4exp: the draft block was not loaded (load_with(.., true))");
        let (t, hc, d, il) = (tokens.len(), self.cfg.hc, self.cfg.d, self.cfg.n_layer);
        assert!(t > 0 && wide.shape[..] == [t, hc * d], "draft_wide: {t} tokens with residual rows {:?}", wide.shape);
        if t > Self::MAX_ROWS {
            let mut parts = Vec::new();
            for (i, c) in tokens.chunks(Self::MAX_ROWS).enumerate() {
                parts.push(self.draft_wide(c, &wide.narrow(0, i * Self::MAX_ROWS, c.len()).contiguous(), dc));
            }
            return Self::stack_rows(parts);
        }
        let eps = self.cfg.eps;
        let e = self.embed(tokens).rmsnorm(&nx.enorm, eps).reshape(&[t, 1, d]).broadcast_to(&[t, hc, d]).contiguous();
        let h = wide.rmsnorm(&nx.hnorm, eps).reshape(&[t, hc, d]);
        let mut x = e.cat(&h, 2).reshape(&[t * hc, 2 * d]).matmul_q(&nx.eh_proj).reshape(&[t, hc * d]);
        trace("mtp_eh_proj", il, &x);
        let l = &nx.layer;
        let (hm, inj) = self.hc_mix(&x, &l.hc_attn, il);
        let Mixer::Attn(w) = &l.mixer else { unreachable!("the draft block is attention (checked at load)") };
        // Pairs are text: the callers do not draft after a picture.
        let y = self.attn(&hm, w, &mut dc.layer, (dc.pos, &[]));
        x = self.hc_combine(&x, &y, inj.as_ref().expect("block mixer"));
        let (hm, inj) = self.hc_mix(&x, &l.hc_ffn, il);
        let y = self.moe(&hm, &l.ffn, il, None);
        x = self.hc_combine(&x, &y, inj.as_ref().expect("block mixer"));
        trace("h_nextn", il, &x);
        dc.pos += t;
        x
    }

    /// The pairs of a sequence's first `tokens`, whose trunk residuals are `wide` (one row per
    /// token, from [`Self::forward_wide`]): token `p` with the residual of `p - 1`, and the first
    /// token with zeros, as the reference's driver starts a sequence. Returns the block's
    /// residual for every pair.
    pub fn draft_start(&self, tokens: &[u32], wide: &Tensor, dc: &mut DraftCache) -> Tensor {
        let (n, hcd) = (tokens.len(), self.cfg.hc * self.cfg.d);
        assert!(dc.pos == 0 && n > 0 && wide.shape[..] == [n, hcd], "draft_start: a fresh draft cache and one residual row per token");
        let zeros = Tensor::zeros(&self.ctx, &[1, hcd]);
        let shifted = if n > 1 { zeros.cat(&wide.narrow(0, 0, n - 1), 0) } else { zeros };
        self.draft_wide(tokens, &shifted, dc)
    }

    /// The draft block's logits for rows of [`Self::draft_wide`]: its own output mixer, then the
    /// trunk's output head.
    pub fn draft_logits(&self, wide: &Tensor) -> Tensor {
        let nx = self.nextn.as_ref().expect("qwen4exp: the draft block was not loaded");
        self.logits(&self.hc_mix(wide, &nx.head_hc, self.cfg.n_layer).0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The selection must be the SET libc++'s partial_sort leaves in its first k slots, ties
    /// included. Checked against a direct transcription of the algorithm's contract on inputs
    /// without ties (where any correct top-k agrees), and against hand-walked heaps with ties.
    #[test]
    fn top_k_without_ties_is_the_k_largest() {
        let mut s = 0x9e3779b97f4a7c15u64;
        for n in [1usize, 2, 3, 7, 64, 513, 700] {
            let score: Vec<f32> = (0..n).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 40) as f32 }).collect();
            for k in [0usize, 1, 2, n / 2, n.saturating_sub(1), n, n + 3] {
                let mut got = top_k_kept(&score, k);
                got.sort_unstable();
                let mut want: Vec<usize> = (0..n).collect();
                want.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap());
                want.truncate(k.min(n));
                want.sort_unstable();
                assert_eq!(got, want, "n={n} k={k}");
            }
        }
    }

    #[test]
    fn top_k_lowest_ties_keeps_everything_above_then_the_lowest_tied() {
        let kept = |score: &[f32], k: usize| { let mut v = top_k_lowest_ties(score, k); v.sort_unstable(); v };
        assert_eq!(kept(&[0.0, 2.0, 0.0, 0.0, 1.0, 0.0], 4), vec![0, 1, 2, 4]);
        assert_eq!(kept(&[1.0, 1.0, 3.0], 2), vec![0, 2]);
        assert_eq!(kept(&[0.0; 9], 4), vec![0, 1, 2, 3]);
        assert_eq!(kept(&[5.0, 4.0], 7), vec![0, 1]);
    }

    /// Ties: the kept set is whatever the library's heap walk leaves, which no ordering argument
    /// predicts. These four are output of `examples/refgen/qwen4exp_topk.cpp` on the build host
    /// (Apple clang 21's libc++), the library the reference was built with.
    #[test]
    fn top_k_ties_follow_the_heap_walk() {
        let kept = |score: &[f32], k: usize| { let mut v = top_k_kept(score, k); v.sort_unstable(); v };
        assert_eq!(kept(&[1.0, 1.0, 3.0], 2), vec![1, 2]);
        assert_eq!(kept(&[1.0, 1.0, 1.0, 1.0, 2.0], 4), vec![0, 2, 3, 4]);
        assert_eq!(kept(&[3.0, 1.0, 1.0, 2.0, 1.0, 0.0, 3.0, 0.0, 1.0], 5), vec![0, 1, 2, 3, 6]);
        assert_eq!(kept(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], 6), vec![0, 2, 3, 4, 5, 10]);
    }

    /// The same check over a whole fixture file from `examples/refgen/qwen4exp_topk.cpp`:
    ///   QWEN4_TOPK_FIXTURE=fixture.txt cargo test -p ferric-llama --lib qwen4exp -- --ignored
    #[test]
    #[ignore = "needs QWEN4_TOPK_FIXTURE, the output of examples/refgen/qwen4exp_topk.cpp"]
    fn top_k_matches_the_cxx_library_on_a_fixture() {
        let path = std::env::var("QWEN4_TOPK_FIXTURE").expect("QWEN4_TOPK_FIXTURE");
        let text = std::fs::read_to_string(path).expect("fixture");
        let nums = |s: &str| -> Vec<usize> { s.split_whitespace().map(|x| x.parse().unwrap()).collect() };
        let mut n_cases = 0;
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let parts: Vec<&str> = line.split('|').collect();
            let (head, score, want) = (nums(parts[0]), nums(parts[1]), nums(parts[2]));
            let score: Vec<f32> = score.iter().map(|&x| x as f32).collect();
            assert_eq!(score.len(), head[0]);
            let mut got = top_k_kept(&score, head[1]);
            got.sort_unstable();
            assert_eq!(got, want, "n={} k={}", head[0], head[1]);
            n_cases += 1;
        }
        assert!(n_cases > 0, "empty fixture");
        eprintln!("{n_cases} cases agree with the C++ library");
    }

    fn ple_cfg() -> PleCfg {
        PleCfg { layer: 1, ngram: 3, heads_per_ngram: 2, conv_kernel: 4, eos: 9, dim: 4,
                 multipliers: vec![23703573157769, 20109073645365, 8052911324071],
                 head_offsets: vec![0, 101, 204, 311], head_vocab: vec![101, 103, 107, 109], image_token: 7 }
    }

    /// The hash, by hand: 2-gram heads use the token and one predecessor, 3-gram heads two; a
    /// missing predecessor reads as EOS; an EOS predecessor cuts everything behind it; the token's
    /// own EOS cuts nothing.
    #[test]
    fn ple_rows_follow_the_reference_hash() {
        let p = ple_cfg();
        let m = &p.multipliers;
        let row = |mixed: u64, h: usize| mixed % p.head_vocab[h] + p.head_offsets[h];
        let two = |a: u64, b: u64| a.wrapping_mul(m[0]) ^ b.wrapping_mul(m[1]);
        let three = |a: u64, b: u64, c: u64| two(a, b) ^ c.wrapping_mul(m[2]);
        let mut out = Vec::new();
        p.rows(5, &[3, 4], &mut out);
        assert_eq!(out, vec![row(two(5, 4), 0), row(two(5, 4), 1), row(three(5, 4, 3), 2), row(three(5, 4, 3), 3)]);
        out.clear();
        p.rows(5, &[], &mut out); // sequence start
        assert_eq!(out, vec![row(two(5, 9), 0), row(two(5, 9), 1), row(three(5, 9, 9), 2), row(three(5, 9, 9), 3)]);
        out.clear();
        p.rows(5, &[3, 9], &mut out); // EOS one back hides the token behind it
        assert_eq!(out[2], row(three(5, 9, 9), 2));
        out.clear();
        p.rows(5, &[9, 4], &mut out); // EOS two back reads as itself
        assert_eq!(out[2], row(three(5, 4, 9), 2));
        out.clear();
        p.rows(9, &[3, 4], &mut out); // the token's own EOS cuts nothing
        assert_eq!(out[2], row(three(9, 4, 3), 2));
    }

    #[test]
    fn host_rope_rotates_partners_half_the_span_apart() {
        let mut x = vec![1.0f32, 0.0, 0.0, 0.0, 7.0];
        rope_row(&mut x, [1; 3], 4, 10000.0);
        // pair (0, 2) at angle 1, pair (1, 3) at angle 1 * 10000^(-2/4); the 5th dim is untouched
        assert!((x[0] - 1f32.cos()).abs() < 1e-6 && (x[2] - 1f32.sin()).abs() < 1e-6);
        assert_eq!((x[1], x[3], x[4]), (0.0, 0.0, 7.0));
    }

    /// Pairs take time, row, column in turn, each with the frequency of its own place in the ladder.
    #[test]
    fn host_rope_turns_pairs_by_time_row_and_column_in_turn() {
        let (n_rot, base) = (8usize, 10000.0f32);
        let mut x = vec![1.0f32, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        rope_row(&mut x, [3, 5, 11], n_rot, base);
        for (i, p) in [3f32, 5.0, 11.0, 3.0].into_iter().enumerate() {
            let a = p * base.powf(-2.0 * i as f32 / n_rot as f32);
            assert!((x[i] - a.cos()).abs() < 1e-5 && (x[i + 4] - a.sin()).abs() < 1e-5, "pair {i}");
        }
    }

    /// The closed form against the position index the authors' function gives (`qwen3vl_rope`, itself
    /// checked against their code's output): text, a wide picture, text, a tall one, text.
    #[test]
    fn picture_positions_are_the_authors() {
        let (a, b) = ((3usize, 5usize), (4usize, 2usize));
        let mut types = vec![0u8; 7];
        types.extend(vec![1; a.0 * a.1]);
        types.extend(vec![0; 4]);
        types.extend(vec![1; b.0 * b.1]);
        types.extend(vec![0; 3]);
        let want = crate::qwen3vl_rope::rope_index(&types, &[(1, 2 * a.0, 2 * a.1), (1, 2 * b.0, 2 * b.1)], 2).unwrap();
        let spans = [Span { cell: 7, lines: a.0, cols: a.1 }, Span { cell: 7 + 15 + 4, lines: b.0, cols: b.1 }];
        for i in 0..types.len() {
            assert_eq!(rope_pos(&spans, i).map(i64::from), [want.t[i], want.h[i], want.w[i]], "cell {i}");
        }
        // a decode step: the cell index plus the authors' delta
        assert_eq!(rope_pos(&spans, types.len() + 9), [(types.len() as i64 + 9 + want.delta) as u32; 3]);
        assert_eq!(rope_pos(&[], 41), [41; 3], "a sequence without pictures counts its cells");
    }

    /// A tiny Qwen4 file held in memory: four blocks (delta net, attention, delta net, attention), two
    /// streams, eight experts, an n-gram table, and a selector that keeps two blocks of four cells, so
    /// it drops cells from the twelfth on. The weights are noise: this checks that the ways through the
    /// code agree with each other, not that they are the model's. The attention blocks are made loud
    /// (`loud`): with plain noise their output is 1e-5 of the residual, and a wrong position would pass.
    struct Tiny { md: std::collections::HashMap<String, Meta>, t: Tensors, table: std::path::PathBuf, /** What lies in that file, and where: the n-gram table and the experts. */ at: std::collections::HashMap<String, (u64, u64)> }

    impl Drop for Tiny { fn drop(&mut self) { std::fs::remove_file(&self.table).ok(); } }

    /// A half float of a small multiple of 1/64, which is exact.
    fn half(x: f32) -> [u8; 2] {
        if x == 0.0 { return [0, 0]; }
        let b = x.to_bits();
        let h = ((b >> 16) & 0x8000) | ((((b >> 23) & 0xff) - 112) << 10) | ((b >> 13) & 0x3ff);
        (h as u16).to_le_bytes()
    }

    impl GgufSource for Tiny {
        fn metadata(&self) -> &std::collections::HashMap<String, Meta> { &self.md }
        fn tensor(&self, name: &str) -> Option<&ferric_gguf::TensorInfo> { self.t.get(name).map(|t| &t.0) }
        fn raw(&self, name: &str) -> Result<Vec<u8>, String> {
            let (i, v) = self.t.get(name).ok_or_else(|| format!("no tensor {name}"))?;
            Ok(if i.ggml_type == 1 { v.iter().flat_map(|x| half(*x)).collect() } else { v.iter().flat_map(|x| x.to_le_bytes()).collect() })
        }
        fn dequant(&self, name: &str) -> Result<Vec<f32>, String> { self.t.get(name).map(|t| t.1.clone()).ok_or_else(|| format!("no tensor {name}")) }
        fn tensor_file_range(&self, name: &str) -> Option<(std::path::PathBuf, u64, u64)> {
            self.at.get(name).map(|(off, len)| (self.table.clone(), *off, *len))
        }
    }

    const D: usize = 32;
    const V: usize = 64;
    const PIC: u32 = 63;
    const EOS: u32 = 62;

    fn noise(seed: &mut u64, n: usize) -> Vec<f32> {
        (0..n).map(|_| { *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((*seed >> 40) % 33) as f32 / 64.0 - 0.25 }).collect()
    }

    type Tensors = std::collections::HashMap<String, (ferric_gguf::TensorInfo, Vec<f32>)>;
    fn info(name: &str, dims: &[usize], ggml_type: u32) -> ferric_gguf::TensorInfo {
        ferric_gguf::TensorInfo { name: name.into(), dims: dims.iter().map(|&x| x as u64).collect(), ggml_type, offset: 0 }
    }

    /// The shape of a synthetic model.
    struct Sizes { d: usize, hc: usize, rank: usize, heads: usize, kv: usize, hd: usize, rot: usize, experts: usize, used: usize, ff: usize, sff: usize, dh: usize, nk: usize, nv: usize, idx: (usize, usize), ple: usize }
    fn tiny(tag: &str) -> Tiny {
        made(tag, &Sizes { d: D, hc: 2, rank: 8, heads: 4, kv: 2, hd: 16, rot: 8, experts: 8, used: 2, ff: 16, sff: 16, dh: 8, nk: 2, nv: 2, idx: (2, 16), ple: 8 })
    }
    /// The smallest model the device kernels take.
    fn small(tag: &str) -> Tiny {
        made(tag, &Sizes { d: 512, hc: 4, rank: 32, heads: 4, kv: 2, hd: 64, rot: 16, experts: 16, used: 8, ff: 512, sff: 64, dh: 128, nk: 2, nv: 4, idx: (4, 128), ple: 8 })
    }

    fn made(tag: &str, z: &Sizes) -> Tiny {
        let &Sizes { d, hc, rank, heads, kv, hd, rot, experts, used, ff, sff, dh, nk, nv, idx, ple } = z;
        use std::collections::HashMap;
        let mut md: HashMap<String, Meta> = HashMap::new();
        let mut u = |k: &str, v: u64| { md.insert(format!("qwen4exp.{k}"), Meta::U(v)); };
        for (k, v) in [("block_count", 4), ("embedding_length", d), ("attention.head_count", heads), ("attention.head_count_kv", kv),
                       ("attention.key_length", hd), ("rope.dimension_count", rot), ("expert_count", experts), ("expert_used_count", used),
                       ("expert_feed_forward_length", ff), ("expert_shared_feed_forward_length", sff), ("ssm.conv_kernel", 4),
                       ("ssm.state_size", dh), ("ssm.group_count", nk), ("ssm.time_step_rank", nv), ("ssm.inner_size", nv * dh),
                       ("full_attention_interval", 2), ("hyper_connection.count", hc), ("hyper_connection.low_rank", rank),
                       ("attention.indexer.head_count", idx.0), ("attention.indexer.key_length", idx.1), ("attention.indexer.top_k", 8),
                       ("attention.compress_ratios", 4), ("ple.ngram_size", 3), ("ple.heads_per_ngram", 2), ("ple.conv_kernel", 4),
                       ("ple.eos_token_id", EOS as usize), ("ple.image_token_id", PIC as usize), ("embedding_length_per_layer_input", ple)] { u(k, v as u64); }
        let arr = |v: &[u64]| Meta::Arr(v.iter().map(|x| Meta::U(*x)).collect());
        md.insert("general.architecture".into(), Meta::Str("qwen4exp".into()));
        md.insert("qwen4exp.rope.freq_base".into(), Meta::F(10000.0));
        md.insert("qwen4exp.attention.layer_norm_rms_epsilon".into(), Meta::F(1e-6));
        md.insert("qwen4exp.rope.dimension_sections".into(), arr(&[rot as u64 / 2, rot as u64 / 4, rot as u64 / 4, 0]));
        md.insert("qwen4exp.ple.layers".into(), arr(&[0]));
        md.insert("qwen4exp.ple.layer_multipliers".into(), arr(&[23703573157769, 20109073645365, 8052911324071]));
        md.insert("qwen4exp.ple.head_offsets".into(), arr(&[0, 101, 204, 311]));
        md.insert("qwen4exp.ple.head_vocab_sizes".into(), arr(&[101, 103, 107, 109]));
        md.insert("tokenizer.ggml.tokens".into(), Meta::Arr((0..V).map(|i| Meta::Str(format!("t{i}"))).collect()));

        let mut t = Tensors::new();
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut put = |name: String, dims: &[usize], ty: u32| {
            let mut v = noise(&mut seed, dims.iter().product());
            if name.ends_with("attn_q_norm.weight") || name.ends_with("attn_k_norm.weight") { v.fill(2.0); }
            if name.ends_with("attn_v.weight") || name.ends_with("attn_output.weight") { for x in v.iter_mut() { *x *= 8.0; } }
            t.insert(name.clone(), (info(&name, dims, ty), v));
        };
        let hcd = hc * d;
        put("token_embd.weight".into(), &[d, V], 0);
        put("output.weight".into(), &[d, V], 0);
        put("per_layer_token_embd.weight".into(), &[ple, 420], 0);
        for (n, dims) in [("norm", vec![hcd]), ("down", vec![hcd, rank]), ("up", vec![rank, hcd])] { put(format!("output_hc_{n}.weight"), &dims, 0); }
        for il in 0..4 {
            let mut b = |n: &str, dims: &[usize], ty: u32| put(format!("blk.{il}.{n}"), dims, ty);
            for k in ["attn", "ffn"] {
                b(&format!("hc_{k}_norm.weight"), &[hcd], 0);
                b(&format!("hc_{k}_down_inject.weight"), &[hcd, rank + hc], 0);
                b(&format!("hc_{k}_up.weight"), &[rank, hcd], 0);
            }
            if il % 2 == 0 {
                b("attn_qkv_gate.weight", &[d, (2 * nk + 2 * nv) * dh], 0);
                b("ssm_beta_alpha.weight", &[d, 2 * nv], 0);
                b("ssm_conv1d.weight", &[4, (2 * nk + nv) * dh], 0);
                b("ssm_dt.bias", &[nv], 0);
                b("ssm_a", &[nv], 0);
                b("ssm_norm.weight", &[dh], 0);
                b("ssm_out.weight", &[nv * dh, d], 0);
            } else {
                b("attn_q.weight", &[d, heads * hd * 2], 0);
                b("attn_k.weight", &[d, kv * hd], 0);
                b("attn_v.weight", &[d, kv * hd], 0);
                b("attn_output.weight", &[heads * hd, d], 0);
                b("attn_q_norm.weight", &[hd], 0);
                b("attn_k_norm.weight", &[hd], 0);
                b("indexer.q_proj.weight", &[d, idx.0 * idx.1], 0);
                b("indexer.k_proj.weight", &[d, idx.1], 0);
                b("indexer.q_norm.weight", &[idx.1], 0);
                b("indexer.k_norm.weight", &[idx.1], 0);
            }
            b("ffn_gate_inp.weight", &[d, experts], 0);
            b("ffn_gate_exps.weight", &[d, ff, experts], 1);
            b("ffn_up_exps.weight", &[d, ff, experts], 1);
            b("ffn_down_exps.weight", &[ff, d, experts], 1);
            b("ffn_gate_shexp.weight", &[d, sff], 1);
            b("ffn_up_shexp.weight", &[d, sff], 1);
            b("ffn_down_shexp.weight", &[sff, d], 1);
            b("ffn_gate_inp_shexp.weight", &[d], 0);
            if il == 0 {
                b("ple_conv1d.weight", &[4, hcd], 0);
                b("ple_key.weight", &[4 * ple, hcd], 0);
                b("ple_value.weight", &[4 * ple, d], 0);
                for k in ["key", "query", "conv"] { b(&format!("ple_norm_{k}.weight"), &[hcd], 0); }
            }
        }
        // the n-gram table is read from a file, row by row
        let table = std::env::temp_dir().join(format!("ferric-tiny-qwen4-{tag}-{}", std::process::id()));
        let mut m = Tiny { md, t, table, at: Default::default() };
        let mut bytes = m.raw("per_layer_token_embd.weight").unwrap();
        m.at.insert("per_layer_token_embd.weight".into(), (0, bytes.len() as u64));
        for il in 0..4 {
            for what in ["gate", "up", "down"] {
                let name = format!("blk.{il}.ffn_{what}_exps.weight");
                let raw = m.raw(&name).unwrap();
                m.at.insert(name, (bytes.len() as u64, raw.len() as u64));
                bytes.extend(raw);
            }
        }
        std::fs::write(&m.table, bytes).unwrap();
        m
    }

    fn device() -> Option<Arc<Context>> {
        match pollster::block_on(Context::new()) { Ok(c) => Some(Arc::new(c)), Err(_) => { eprintln!("no GPU context — skipping"); None } }
    }
    fn host(t: &Tensor) -> Vec<f32> { pollster::block_on(t.to_vec()) }
    fn worst(a: &[f32], b: &[f32]) -> f32 { assert_eq!(a.len(), b.len()); a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) }

    /// The device's rotary (which takes the three positions of every row) against the host's (the
    /// selector's), on text, picture and text again.
    #[test]
    fn device_rope_and_host_rope_agree_across_a_picture() {
        let Some(ctx) = device() else { return };
        let m = Qwen4Exp::load(&ctx, &tiny("rope")).unwrap();
        let spans = [Span { cell: 3, lines: 2, cols: 5 }];
        let (t, heads, hd) = (17usize, 4usize, m.cfg.head_dim);
        let x = noise(&mut 7, t * heads * hd);
        for (from, n) in [(0, t), (0, 3), (13, 4), (8, 6)] {
            let part = &x[from * heads * hd..(from + n) * heads * hd];
            let got = host(&m.rope(&Tensor::from_vec(&ctx, part, &[n, heads * hd]), heads, from, &spans));
            let mut want = part.to_vec();
            for (i, h) in want.chunks_exact_mut(hd).enumerate() { rope_row(h, rope_pos(&spans, from + i / heads), m.cfg.n_rot, m.cfg.rope_base); }
            assert!(worst(&got, &want) < 1e-5, "rows {from}..{}: {:.2e}", from + n, worst(&got, &want));
        }
    }

    /// Text, a picture, text: the whole prompt at once, split inside the picture, and one row at a time
    /// must give the same rows, with the selector dropping cells and the n-gram conv crossing the seams.
    /// And the picture must matter: its rows, its shape (positions), and where its tokens hash.
    #[test]
    fn a_picture_prompt_is_the_same_however_it_is_fed_and_the_picture_matters() {
        let Some(ctx) = device() else { return };
        let mut m = Qwen4Exp::load(&ctx, &tiny("mm")).unwrap();
        let (start, lines, cols) = (5usize, 3usize, 4usize);
        let mut ids: Vec<u32> = vec![4, 9, 17, 3, 60];
        ids.extend(vec![PIC; lines * cols]);
        ids.extend([61, 8, 20, 11, 30, 2]);
        let rows = noise(&mut 99, lines * cols * D);
        let pic = Tensor::from_vec(&ctx, &rows, &[lines * cols, D]);
        let whole = |m: &Qwen4Exp, ids: &[u32], pic: &Tensor, lines: usize, cols: usize| -> (Vec<f32>, Cache) {
            let mut c = Cache::new(&m.cfg);
            let h = m.forward_pictures(ids, &[Picture { start, rows: pic, lines, cols }], &mut c).unwrap();
            (host(&h), c)
        };
        let (want, mut cache) = whole(&m, &ids, &pic, lines, cols);
        assert_eq!((cache.pos, cache.rope_pos(ids.len())), (ids.len(), [(start + 4 + 6) as u32; 3]));
        assert!(want.iter().all(|x| x.is_finite()) && want.iter().any(|x| *x != 0.0));
        assert!(m.selector_stats().dropped > 0, "the selector never dropped a cell, so it is not under test");
        let scale = want.iter().fold(0f32, |m, x| m.max(x.abs()));

        // the same rows in pieces, each against the cache the earlier ones filled
        let feed = |sizes: &[usize]| -> Vec<f32> {
            let mut c = Cache::with_picture(&m.cfg, start, lines, cols);
            let (mut at, mut out) = (0, Vec::new());
            for &n in sizes {
                let part: Vec<f32> = (at..at + n).flat_map(|i| {
                    if (start..start + lines * cols).contains(&i) { rows[(i - start) * D..(i - start + 1) * D].to_vec() } else { host(&m.embed(&ids[i..i + 1])) }
                }).collect();
                out.extend(host(&m.head(&m.forward_rows(&ids[at..at + n], Some(Tensor::from_vec(&ctx, &part, &[n, D])), &mut c))));
                at += n;
            }
            assert_eq!(at, ids.len());
            out
        };
        for sizes in [vec![9, 14], vec![5, 12, 6], vec![1; 23]] {
            let d = worst(&feed(&sizes), &want) / scale;
            eprintln!("fed as {sizes:?}: off by {d:.2e} of the scale");
            assert!(d < 1e-5, "fed as {sizes:?}: off by {d:.2e} of the scale");
        }
        // steps after the picture are ordinary ones
        let step = host(&m.forward_last(&[14], &mut cache));
        let mut longer = ids.clone();
        longer.push(14);
        let all = whole(&m, &longer, &pic, lines, cols).0;
        let last = host(&m.logits(&Tensor::from_vec(&ctx, &all[all.len() - D..], &[1, D])));
        assert!(worst(&step, &last) < 1e-3, "a decode step after the picture: {:.2e}", worst(&step, &last));

        let tail = |v: &[f32]| v[v.len() - D..].to_vec();
        // Every control must move the last row at least a hundred times further than the feeds above may.
        let moved = |what: &str, v: &[f32]| { let d = worst(&tail(v), &tail(&want)) / scale; eprintln!("{what}: the last row moves by {d:.2e} of the scale"); assert!(d > 1e-3, "{what} must change the text after it: {d:.2e}"); };
        let other = Tensor::from_vec(&ctx, &noise(&mut 5, lines * cols * D), &[lines * cols, D]);
        moved("another picture", &whole(&m, &ids, &other, lines, cols).0);
        moved("the grid's shape", &whole(&m, &ids, &pic, cols, lines).0);
        // the ids given at the picture's place are not read; the image token is
        let mut other_ids = ids.clone();
        other_ids[start..start + 12].fill(1);
        assert!(worst(&whole(&m, &other_ids, &pic, lines, cols).0, &want) == 0.0);
        m.cfg.ple.as_mut().unwrap().image_token = EOS;
        moved("the id a picture is hashed as", &whole(&m, &ids, &pic, lines, cols).0);
        m.cfg.ple.as_mut().unwrap().image_token = PIC;
        // refusals
        let mut c = Cache::new(&m.cfg);
        assert!(m.forward_pictures(&ids, &[Picture { start: 20, rows: &pic, lines, cols }], &mut c).is_err());
        assert!(m.forward_pictures(&ids, &[Picture { start, rows: &pic, lines, cols: 5 }], &mut c).is_err());
    }

    /// The device path against the host path on a model small enough to make up, then against itself: a row's logits are
    /// the same BITS whether its prompt is fed whole, in pieces or a token at a time, alone or beside other sequences, and
    /// a copied cache goes its own way. The selector drops cells from the twelfth on.
    #[test]
    fn the_device_path_is_the_host_path_and_rows_never_meet() {
        let Some(ctx) = device() else { return };
        let src = small("dev");
        let (slow, fast) = (Qwen4Exp::load_held(&ctx, &src, false, Held::Host).unwrap(), Qwen4Exp::load_held(&ctx, &src, false, Held::Whole).unwrap());
        assert!(!slow.on_device() && fast.on_device(), "the device path did not take this model");
        let ids: Vec<u32> = (0..70u32).map(|i| (i * i * 7 + 3 * i + 1) % 61).collect();
        let want = host(&slow.forward(&ids, &mut Cache::new(&slow.cfg)));
        let all = host(&fast.forward(&ids, &mut Cache::new(&fast.cfg)));
        let scale = want.iter().fold(0f32, |m, x| m.max(x.abs()));
        let d = worst(&all, &want) / scale;
        eprintln!("device against host over {} rows: off by {d:.2e} of the scale", ids.len());
        assert!(scale > 0.0 && d < 2e-5, "device against host: {d:.2e} of the scale");
        let (a, b) = (slow.selector_stats(), fast.selector_stats());
        assert!(a.dropped > 0 && (a.queries, a.scored, a.dropped) == (b.queries, b.scored, b.dropped), "{a:?} against {b:?}");

        // NVIDIA's compiler does not promise the same instructions for the same expression in two kernels.
        let nvidia = ctx.adapter_name.contains("NVIDIA");
        let same = |what: &str, x: &[f32], y: &[f32]| {
            let d = worst(x, y);
            assert!(if nvidia { d <= 1e-6 * scale } else { x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits()) }, "{what}: off by {d:.2e}");
        };
        let nv = fast.cfg.n_vocab;
        for sizes in [vec![1; 70], vec![33, 37], vec![1, 9, 13, 2, 45]] {
            let (mut c, mut at, mut out) = (Cache::new(&fast.cfg), 0, Vec::new());
            for n in &sizes { out.extend(host(&fast.forward(&ids[at..at + n], &mut c))); at += n; }
            same(&format!("fed as {sizes:?}"), &out, &all);
        }
        // the streams, then the output mixer, then the head: what the draft block's caller does
        let wide = fast.forward_wide(&ids, &mut Cache::new(&fast.cfg));
        same("streams, mixer and head apart", &host(&fast.logits(&fast.head(&wide))), &all);
        let wide_host = host(&slow.forward_wide(&ids, &mut Cache::new(&slow.cfg)));
        let top = wide_host.iter().fold(0f32, |m, x| m.max(x.abs()));
        assert!(worst(&host(&wide), &wide_host) / top < 2e-5);

        // three sequences of different lengths, alone and in one batch; the batch starts from copies
        let starts = [(0usize, 11usize), (20, 3), (31, 26)];
        let caches: Vec<Cache> = starts.iter().map(|(a, n)| { let mut c = Cache::new(&fast.cfg); fast.forward_last(&ids[*a..a + n], &mut c); c }).collect();
        let solo: Vec<Vec<f32>> = starts.iter().zip(&caches).map(|((a, n), c)| { let mut c = c.clone(); (0..6).flat_map(|i| host(&fast.forward_last(&ids[a + n + i..a + n + i + 1], &mut c))).collect() }).collect();
        let mut batch = caches.clone();
        for i in 0..6 {
            let toks: Vec<u32> = starts.iter().map(|(a, n)| ids[a + n + i]).collect();
            let y = host(&fast.forward_batch(&toks, &mut batch.iter_mut().collect::<Vec<_>>()));
            for (j, s) in solo.iter().enumerate() { same(&format!("step {i} of sequence {j} in a batch"), &y[j * nv..(j + 1) * nv], &s[i * nv..(i + 1) * nv]); }
        }
        // the originals were copied before either was fed on, and stand where they stood
        for ((a, n), mut c) in starts.into_iter().zip(caches) { same("a cache whose copies went on", &host(&fast.forward_last(&ids[a + n..a + n + 1], &mut c)), &all_row(&fast, &ids[a..a + n + 1])); }

        // a picture: its rows in place of the embeddings, three-part positions
        let (start, lines, cols) = (5usize, 3usize, 4usize);
        let mut with: Vec<u32> = ids[..start].to_vec();
        with.extend(vec![PIC; lines * cols]);
        with.extend(&ids[start..start + 20]);
        let pic = Tensor::from_vec(&ctx, &noise(&mut 99, lines * cols * 512), &[lines * cols, 512]);
        let shown = |m: &Qwen4Exp| { let mut c = Cache::new(&m.cfg); let h = host(&m.forward_pictures(&with, &[Picture { start, rows: &pic, lines, cols }], &mut c).unwrap()); let l = host(&m.forward_last(&[7], &mut c)); (h, l) };
        let ((h0, l0), (h1, l1)) = (shown(&slow), shown(&fast));
        let top = h0.iter().fold(0f32, |m, x| m.max(x.abs()));
        assert!(worst(&h0, &h1) / top < 2e-5 && worst(&l0, &l1) / scale < 2e-5, "a picture: {:.2e}, the step after it {:.2e}", worst(&h0, &h1) / top, worst(&l0, &l1) / scale);
    }
    /// Experts copied from the file as a router picks them, with places for about half of them, against the same model
    /// with all of them in memory: the same bits, for a prompt that picks more of a block's than it has places for, a
    /// token at a time, and several sequences at once.
    #[test]
    fn experts_copied_as_they_are_picked_change_no_bit() {
        let Some(ctx) = device() else { return };
        let src = small("places");
        let (whole, some) = (Qwen4Exp::load_held(&ctx, &src, false, Held::Whole).unwrap(), Qwen4Exp::load_held(&ctx, &src, false, Held::Experts).unwrap());
        assert_eq!((whole.held(), some.held()), (Held::Whole, Held::Experts), "the device path did not take this model");
        let ids: Vec<u32> = (0..70u32).map(|i| (i * i * 5 + 11 * i + 2) % 61).collect();
        ferric_tensor::filew::set_budget(Some(60 << 20)); // of 96 MB
        let run = |m: &Qwen4Exp| {
            let mut out = host(&m.forward(&ids, &mut Cache::new(&m.cfg)));
            let mut a = Cache::new(&m.cfg);
            for i in &ids[..30] { out.extend(host(&m.forward_last(&[*i], &mut a))); }
            let (mut b, mut c) = (a.clone(), Cache::new(&m.cfg));
            out.extend(host(&m.forward_last(&ids[40..47], &mut c)));
            for i in 30..36 { out.extend(host(&m.forward_batch(&[ids[i], ids[i + 9], ids[i + 21]], &mut [&mut a, &mut b, &mut c]))); }
            out
        };
        let (x, y) = (run(&whole), run(&some));
        ferric_tensor::filew::set_budget(None);
        let copied = ferric_tensor::filew::held_stats().chosen_adopted;
        assert!(x.iter().any(|v| *v != 0.0) && copied > 4 * 16, "{copied} experts were copied: they all had a place");
        assert!(x.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()), "off by {:.2e}", worst(&x, &y));
    }
    /// Where the weights lie, for everything the choice depends on.
    #[test]
    fn a_model_that_fits_is_held_whole_and_one_that_does_not_stays_in_its_file() {
        let a = Asked { runs: true, fits: true, fits_but_experts: true, said: None, only_experts: false, device: false, in_place: true, kept: true };
        assert_eq!(held(a), Held::Whole);
        assert_eq!(held(Asked { in_place: false, ..a }), Held::Whole);
        let short = Asked { fits: false, ..a };
        assert_eq!(held(short), Held::Experts);
        assert_eq!(held(Asked { in_place: false, ..short }), Held::Experts);
        assert_eq!(held(Asked { fits_but_experts: false, ..short }), Held::File);
        assert_eq!(held(Asked { fits_but_experts: false, in_place: false, ..short }), Held::Experts, "and the bound says what is short");
        assert_eq!(held(Asked { fits_but_experts: false, device: true, ..short }), Held::Experts, "FERRIC_Q4_HOST=0");
        assert_eq!(held(Asked { kept: false, ..short }), Held::File, "a bound nobody can look at");
        assert_eq!(held(Asked { kept: false, in_place: false, ..short }), Held::Whole, "a bound nobody can look at");
        for said in [Held::Whole, Held::Experts, Held::File] { assert_eq!(held(Asked { said: Some(said), ..short }), said, "decided before the load"); }
        assert_eq!(held(Asked { only_experts: true, ..a }), Held::Experts);
        assert_eq!(held(Asked { runs: false, ..a }), Held::Host);
        assert_eq!(held(Asked { runs: false, said: Some(Held::Whole), ..a }), Held::Host, "the device kernels cannot");
        assert_eq!(held(Asked { runs: false, ..short }), Held::File);
        assert_eq!(held(Asked { runs: false, in_place: false, ..short }), Held::Host);
        for h in [None, Some(Held::Whole), Some(Held::Experts), Some(Held::File), Some(Held::Host)] { hold(h); assert_eq!(said(), h); }
        hold(None);
    }
    fn all_row(m: &Qwen4Exp, ids: &[u32]) -> Vec<f32> { host(&m.forward_last(ids, &mut Cache::new(&m.cfg))) }
}
