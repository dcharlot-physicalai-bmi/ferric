//! Ferric Llama bridge — maps a Llama/SmolLM-family checkpoint (HF safetensors tensor layout) onto
//! Ferric's kernels and runs the forward pass. Handles the HF conventions: linear weights stored
//! `[out, in]` (applied via `mm_bt` = x·Wᵀ), grouped-query attention (`n_kv_heads` < `n_heads`),
//! RMSNorm, rotate-half RoPE, SwiGLU MLP, and optionally tied embeddings (`lm_head` == `embed_tokens`).
//!
//! This is what turns "a transformer forward pass" into "runs Llama": point it at a real checkpoint's
//! bytes + config and it generates. No Python, no C++ — pure Rust, cross-fabric.

use ferric_core::{Context, Tensor};
use ferric_load::{safetensors, STensor};
use std::collections::HashMap;

pub struct Config {
    pub n_layers: usize,
    pub d: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub rope_theta: f32,
    pub eps: f32,
}

pub struct Llama {
    pub cfg: Config,
    w: HashMap<String, STensor>,
}

impl Llama {
    pub fn from_safetensors(bytes: &[u8], cfg: Config) -> Result<Self, String> {
        Ok(Llama { cfg, w: safetensors(bytes)? })
    }

    fn get(&self, name: &str) -> Result<&STensor, String> {
        self.w.get(name).ok_or_else(|| format!("missing weight '{name}'"))
    }
    /// Linear layer y = x·Wᵀ, W stored HF-style as [out, in]. Returns [m, out].
    fn linear(&self, ctx: &Context, x: &Tensor, name: &str, m: u32) -> Result<Tensor, String> {
        let w = self.get(name)?;
        let (out, inp) = (w.shape[0] as u32, w.shape[1] as u32);
        let wt = ctx.tensor(&w.data, &w.shape);
        Ok(ctx.mm_bt(x, &wt, m, out, inp, 1.0))
    }
    fn rmsnorm(&self, ctx: &Context, x: &Tensor, name: &str, rows: u32) -> Result<Tensor, String> {
        let w = self.get(name)?;
        let wt = ctx.tensor(&w.data, &w.shape);
        Ok(ctx.rmsnorm_t(x, &wt, rows, self.cfg.d as u32, self.cfg.eps))
    }

    /// Prefill forward over `ids`. Returns logits [T, vocab].
    pub async fn forward(&self, ctx: &Context, ids: &[u32]) -> Result<Vec<f32>, String> {
        let c = &self.cfg;
        let t = ids.len() as u32;
        let (nh, nkv, dh, base) = (c.n_heads as u32, c.n_kv_heads as u32, c.head_dim as u32, c.rope_theta);

        let emb = self.get("model.embed_tokens.weight")?;
        let embt = ctx.tensor(&emb.data, &emb.shape);
        let mut x = ctx.gather0(&embt, ids, c.d);

        for i in 0..c.n_layers {
            let p = format!("model.layers.{i}");
            let h = self.rmsnorm(ctx, &x, &format!("{p}.input_layernorm.weight"), t)?;
            let q = ctx.rope_t(&self.linear(ctx, &h, &format!("{p}.self_attn.q_proj.weight"), t)?, t, nh, dh, base);
            let k = ctx.rope_t(&self.linear(ctx, &h, &format!("{p}.self_attn.k_proj.weight"), t)?, t, nkv, dh, base);
            let v = self.linear(ctx, &h, &format!("{p}.self_attn.v_proj.weight"), t)?;
            let attn = ctx.mha_causal_t(&q, &k, &v, t, nh, nkv, dh);
            x = ctx.add_t(&x, &self.linear(ctx, &attn, &format!("{p}.self_attn.o_proj.weight"), t)?);

            let h2 = self.rmsnorm(ctx, &x, &format!("{p}.post_attention_layernorm.weight"), t)?;
            let g = self.linear(ctx, &h2, &format!("{p}.mlp.gate_proj.weight"), t)?;
            let up = self.linear(ctx, &h2, &format!("{p}.mlp.up_proj.weight"), t)?;
            let act = ctx.mul_t(&g, &ctx.sigmoid_t(&g)); // SiLU
            x = ctx.add_t(&x, &self.linear(ctx, &ctx.mul_t(&act, &up), &format!("{p}.mlp.down_proj.weight"), t)?);
        }

        let x = self.rmsnorm(ctx, &x, "model.norm.weight", t)?;
        // tied embeddings: fall back to embed_tokens if there's no separate lm_head
        let head = if self.w.contains_key("lm_head.weight") { "lm_head.weight" } else { "model.embed_tokens.weight" };
        let logits = self.linear(ctx, &x, head, t)?;
        ctx.to_vec(&logits).await
    }
}

pub mod instella;
pub mod mla;
pub mod prefix;
pub mod stream;
pub mod cosmos;
pub mod qwen35;
#[cfg(not(target_arch = "wasm32"))]
pub mod fit; // what a loader will hold, found by running it on nothing
mod toktable; // the token embedding's rows, in memory or in the file
pub mod prism_rot; // PrismML Bonsai 2: Hadamard-folded weights that carry their activation transform
pub mod qwen3;
pub mod lora; // unmerged LoRA for the Dense runtime: per-sequence adapter selection
pub mod lfm2; // Liquid LFM2/LFM2.5 with real KV + conv state
pub mod inkling2; // Inkling 2 (inkling2_loop): looped MoE, relative-position attention; the forward pass on the device (inkling2_dev.rs) or on the host
pub mod inkling2_vision; // Inkling 2's projector file (inkling2v): a picture in, rows for the text model out
pub mod dsa;
#[cfg(test)]
mod exact;
pub mod hc;
pub mod hyv4;
pub mod glimmer_vision; // Muse Glimmer ViT: mmproj in, image tokens out
/// Qwen3-VL vision tower — patch embed, 24 blocks, 2x2 merge, merger + 3 deepstack mergers.
pub mod qwen3vl_vision;
pub mod depthpro2; // Apple Depth Pro 2: a picture in, how far away every pixel is out
/// Qwen3-VL image preprocessing — smart_resize, patch rows. Resampler NOT included.
pub mod qwen3vl_image;
/// Qwen3-VL mRoPE position index for mixed text+image sequences.
pub mod qwen3vl_rope;
/// Qwen2.5-VL vision tower (MiMo-Embodied-7B) — windowed attention, RMSNorm, SwiGLU, one merger.
pub mod qwen25vl_vision;
pub mod parakeet;       // NVIDIA Parakeet / Nemotron-ASR: Conformer encoder + RNN-T decoder
pub mod mimo_asr;       // Xiaomi MiMo-V2.5-ASR: audio tokenizer (RVQ) + patch encoder + Qwen2 LM
#[cfg(not(target_arch = "wasm32"))]
pub mod cohere_asr;     // Cohere Transcribe 2.0 from its MLX safetensors folder: Conformer encoder + cached decoder
#[cfg(not(target_arch = "wasm32"))]
pub mod caramel2;       // Caramel 2 by Cloudy: English text to speech, a flow a patch behind two cached transformers, and a vocoder
pub mod mlx_random;     // MLX's random numbers, for models published to run there
pub mod unipc;

pub mod arch;
pub mod bert;
pub mod modern_bert;  // ModernBERT: RoPE + symmetric-band SWA + GeGLU, two rope bases
pub mod pooling;      // <arch>.pooling_type -> one vector; ONE copy, because it was written twice

pub mod nemotron_h; // general.architecture registry: what runs, and the refusal for what does not

pub mod gemma4; // Google Gemma 4 (E2B/E4B): per-layer embeddings, shared KV, two head widths

pub mod deepseek2; // DeepSeek-V2/V3/Coder-V2: MLA + DeepSeekMoE

pub mod qwen4exp; // Qwen4: hyper-connected GDN/attention hybrid, MoE, n-gram per-layer embeddings

pub mod sched; // continuous batching: admission, retirement, slot reuse
