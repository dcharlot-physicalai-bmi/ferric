//! **Cohere Transcribe 2.0** (`cohere_asr_v2`): speech to text in fourteen languages, read from the folder it is
//! published in for MLX, 8-bit affine or plain BF16.
//!
//! A 48-block Conformer (a log-mel frame every 10 ms, 8 frames to a row) and an 8-layer decoder that attends to
//! it. The matrices are multiplied from the file's own bytes ([`FileMat`]): on Metal the file's pages, elsewhere
//! one copy of them. Beside them only the scales, the biases and the small convolutions are held, about 6 %.
//!
//! What the published code does and this follows, checked stage by stage with `examples/cohere_asr_stages.rs` and
//! `scripts/cohere_asr_compare.py`:
//!
//! - noise is added to the sound first (1e-5 of a normal draw), seeded by the number of samples. Two published
//!   implementations draw it differently; this is MLX's generator, because MLX's is the file read here;
//! - the statistics that normalise a mel bin, and everything after them, count `samples / 160` frames, not the
//!   one more a centred transform makes;
//! - sound longer than 35 s is cut at the quietest tenth of a second of the last five, and each piece
//!   transcribed by itself;
//! - the prompt is `<|startofcontext|><|startoftranscript|><|pnc|>` with how to write (`verbatim` or `clean`) and
//!   the language. Punctuation is always asked for; there is no published prompt without it.
//!
//! Not here: the two alignment heads (a time for every word). They are not loaded.

use ferric_core::Context;
use ferric_load::SafeTensors;
use ferric_tensor::filew::FileMap;
use ferric_tensor::mlxq::{attention, depthwise_silu, norm_rotate, rotary_table, FileMat};
use ferric_tensor::{append2, batch, nn, KvBuf, Tensor};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// `model_type` in the folder's `config.json`.
pub const MODEL_TYPE: &str = "cohere_asr_v2";
/// Encoder blocks recorded before the device is given them, so that it works while the rest is recorded.
const BLOCKS_A_BATCH: usize = 4;
/// Tokens a piece may take, as the published code allows. Thirty-five seconds of speech need under 300.
const MAX_TOKENS: usize = 1024;

/// The sizes, from `config.json` and `processor_config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Cfg {
    pub enc_layers: usize,
    pub enc_width: usize,
    pub enc_heads: usize,
    pub enc_ff: usize,
    pub enc_eps: f32,
    pub enc_theta: f64,
    pub conv_taps: usize,
    pub sub_channels: usize,
    pub dec_layers: usize,
    pub dec_width: usize,
    pub dec_heads: usize,
    pub dec_kv_heads: usize,
    pub dec_ff: usize,
    pub dec_eps: f32,
    pub dec_theta: f64,
    pub vocab: usize,
    pub max_positions: usize,
    pub start: u32,
    pub eos: u32,
    pub mels: usize,
    pub sample_rate: usize,
    pub hop: usize,
    pub dither: f64,
    /// Seconds in a piece, and how many of its last ones are searched for a quiet place to cut.
    pub piece_s: usize,
    pub search_s: usize,
}

impl Cfg {
    /// Every property the forward pass takes for granted is read and compared, so that a variant is refused by
    /// name and not run as something it is not.
    pub fn read(config: &Value, processor: &Value) -> Result<Cfg, String> {
        let (e, d, f) = (&config["encoder_config"], &config["decoder_config"], &processor["feature_extractor"]);
        let u = |v: &Value, at: &str, k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| format!("{at} has no {k}"));
        let r = |v: &Value, at: &str, k: &str| v[k].as_f64().ok_or_else(|| format!("{at} has no {k}"));
        let is = |v: &Value, at: &str, k: &str, want: Value| {
            let same = match (v[k].as_f64(), want.as_f64()) { (Some(a), Some(b)) => a == b, _ => v[k] == want };
            if same { Ok(()) } else { Err(format!("{at}.{k} is {}, and only {want} is implemented", v[k])) }
        };
        if config["model_type"] != MODEL_TYPE { return Err(format!("model_type is {}, not {MODEL_TYPE}", config["model_type"])); }
        for (k, want) in [("hidden_act", "silu".into()), ("subsampling_act", "silu".into()), ("qk_norm", true.into()), ("attention_bias", false.into()),
                          ("attention_output_bias", true.into()), ("mlp_bias", true.into()), ("convolution_bias", true.into()), ("subsampling_factor", 8.into()),
                          ("subsampling_conv_kernel_size", 3.into()), ("subsampling_conv_stride", 2.into()), ("feed_forward_residual_scale", 0.5.into())] {
            is(e, "encoder_config", k, want)?;
        }
        for (k, want) in [("hidden_act", "silu".into()), ("attention_bias", false.into()), ("mlp_bias", false.into())] { is(d, "decoder_config", k, want)?; }
        is(config, "config", "tie_word_embeddings", true.into())?;
        for (v, at) in [(e, "encoder_config"), (d, "decoder_config")] { is(&v["rope_parameters"], &format!("{at}.rope_parameters"), "rope_type", "default".into())?; }
        for (k, want) in [("n_fft", 512.into()), ("win_length", 400.into()), ("preemphasis", 0.97.into())] { is(f, "feature_extractor", k, want)?; }
        match &config["quantization"] {
            Value::Null => {}
            q => for (k, want) in [("bits", 8.into()), ("group_size", 64.into()), ("mode", Value::from("affine"))] { is(q, "quantization", k, want)?; },
        }
        let c = Cfg {
            enc_layers: u(e, "encoder_config", "num_hidden_layers")?, enc_width: u(e, "encoder_config", "hidden_size")?,
            enc_heads: u(e, "encoder_config", "num_attention_heads")?, enc_ff: u(e, "encoder_config", "intermediate_size")?,
            enc_eps: r(e, "encoder_config", "rms_norm_eps")? as f32, enc_theta: r(&e["rope_parameters"], "encoder_config.rope_parameters", "rope_theta")?,
            conv_taps: u(e, "encoder_config", "conv_kernel_size")?, sub_channels: u(e, "encoder_config", "subsampling_conv_channels")?,
            dec_layers: u(d, "decoder_config", "num_hidden_layers")?, dec_width: u(d, "decoder_config", "hidden_size")?,
            dec_heads: u(d, "decoder_config", "num_attention_heads")?, dec_kv_heads: u(d, "decoder_config", "num_key_value_heads")?,
            dec_ff: u(d, "decoder_config", "intermediate_size")?, dec_eps: r(d, "decoder_config", "rms_norm_eps")? as f32,
            dec_theta: r(&d["rope_parameters"], "decoder_config.rope_parameters", "rope_theta")?, vocab: u(d, "decoder_config", "vocab_size")?,
            max_positions: u(d, "decoder_config", "max_position_embeddings")?,
            start: u(config, "config", "decoder_start_token_id")? as u32, eos: u(config, "config", "eos_token_id")? as u32,
            mels: u(e, "encoder_config", "num_mel_bins")?, sample_rate: u(f, "feature_extractor", "sampling_rate")?, hop: u(f, "feature_extractor", "hop_length")?,
            dither: r(f, "feature_extractor", "dither")?,
            piece_s: u(f, "feature_extractor", "max_audio_clip_s")?, search_s: u(f, "feature_extractor", "overlap_chunk_second")?,
        };
        if c.enc_width % c.enc_heads != 0 || c.dec_width % c.dec_heads != 0 || c.dec_heads % c.dec_kv_heads != 0 || c.conv_taps % 2 != 1 || c.search_s >= c.piece_s {
            return Err(format!("sizes that do not fit together: {c:?}"));
        }
        let dh = c.dec_width / c.dec_heads;
        is(d, "decoder_config", "head_dim", dh.into())?;
        if dh > 128 { return Err(format!("decoder heads {dh} wide, and at most 128 are implemented")); }
        Ok(c)
    }
}

// ---- the weights ----

/// The open folder: names to places in the file, and the file's mapping.
struct Folder { ctx: Arc<Context>, st: SafeTensors }
impl Folder {
    fn place(&self, name: &str) -> Result<(Arc<FileMap>, u64, usize), String> {
        let (path, at, len) = self.st.file_range(name).ok_or_else(|| format!("the model has no tensor {name}"))?;
        Ok((crate::qwen35::file_map(path.to_path_buf()).ok_or_else(|| format!("cannot map {}", path.display()))?, at, len))
    }
    fn floats(&self, name: &str, n: usize) -> Result<Vec<f32>, String> {
        let t = self.st.get(name)?;
        if t.data.len() != n { return Err(format!("{name} is {:?}, and {n} numbers were expected", t.shape)); }
        Ok(t.data)
    }
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Tensor, String> {
        Ok(Tensor::from_vec(&self.ctx, &self.floats(name, shape.iter().product())?, shape))
    }
    /// The matrix `name.weight`, `[rows, cols]`, with `name.bias` when `bias`.
    fn mat(&self, name: &str, rows: usize, cols: usize, bias: bool) -> Result<FileMat, String> {
        let w = format!("{name}.weight");
        let e = self.st.info(&w).ok_or_else(|| format!("the model has no tensor {w}"))?;
        if cols % 64 != 0 { return Err(format!("{w} has {cols} inputs, not a multiple of 64")); }
        let bias = if bias { Some(self.floats(&format!("{name}.bias"), rows)?) } else { None };
        let (map, at, len) = self.place(&w)?;
        match e.dtype.as_str() {
            "U32" if e.shape == [rows, cols / 4] => {
                let raw = |part: &str| -> Result<Vec<u8>, String> {
                    let n = format!("{name}.{part}");
                    let i = self.st.info(&n).ok_or_else(|| format!("the model has no tensor {n}"))?;
                    if i.dtype != "BF16" || i.shape != [rows, cols / 64] { return Err(format!("{n} is {} {:?}, not BF16 [{rows}, {}]", i.dtype, i.shape, cols / 64)); }
                    self.st.raw(&n)
                };
                Ok(FileMat::affine8(&self.ctx, &map, at, &raw("scales")?, &raw("biases")?, bias.as_deref(), rows, cols))
            }
            "BF16" if e.shape.first() == Some(&rows) && len == rows * cols * 2 => Ok(FileMat::bf16(&self.ctx, &map, at, bias.as_deref(), rows, cols)),
            _ => Err(format!("{w} is {} {:?}; 8-bit affine or BF16 [{rows}, {cols}] is read", e.dtype, e.shape)),
        }
    }
}

/// The token table: one row at a time from the file for an input, all of it for the scores.
struct Embedding { head: FileMat, map: Arc<FileMap>, codes: u64, low: Option<(u64, u64)>, width: usize }
impl Embedding {
    fn open(f: &Folder, name: &str, vocab: usize, width: usize) -> Result<Embedding, String> {
        let head = f.mat(name, vocab, width, false)?;
        let (map, codes, _) = f.place(&format!("{name}.weight"))?;
        // `mat` has compared the sizes of these two with the codes'.
        let low = match f.st.info(&format!("{name}.scales")) {
            None => None,
            Some(_) => {
                let ((a, s, _), (b, o, _)) = (f.place(&format!("{name}.scales"))?, f.place(&format!("{name}.biases"))?);
                if !Arc::ptr_eq(&a, &map) || !Arc::ptr_eq(&b, &map) { return Err(format!("{name} is spread over several files")); }
                Some((s, o))
            }
        };
        Ok(Embedding { head, map, codes, low, width })
    }
    fn rows(&self, ids: &[u32]) -> Vec<f32> {
        let bf = |b: &[u8]| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
        let mut out = Vec::with_capacity(ids.len() * self.width);
        for &id in ids {
            let id = id as u64;
            match self.low {
                Some((s, o)) => {
                    let n = self.width / 64;
                    let at = |p: u64| self.map.bytes(p + id * 2 * n as u64, 2 * n);
                    let codes = self.map.bytes(self.codes + id * self.width as u64, self.width);
                    for ((c, s), o) in codes.chunks_exact(64).zip(at(s).chunks_exact(2)).zip(at(o).chunks_exact(2)) {
                        let (s, o) = (bf(s), bf(o));
                        out.extend(c.iter().map(|&q| q as f32 * s + o));
                    }
                }
                None => out.extend(self.map.bytes(self.codes + id * 2 * self.width as u64, 2 * self.width).chunks_exact(2).map(bf)),
            }
        }
        out
    }
}

struct Mlp { norm: Tensor, gate: FileMat, up: FileMat, down: FileMat }
impl Mlp {
    fn open(f: &Folder, norm: &str, at: &str, width: usize, ff: usize, bias: bool) -> Result<Mlp, String> {
        Ok(Mlp { norm: f.tensor(&format!("{norm}.weight"), &[width])?, gate: f.mat(&format!("{at}.gate_proj"), ff, width, bias)?,
                 up: f.mat(&format!("{at}.up_proj"), ff, width, bias)?, down: f.mat(&format!("{at}.down_proj"), width, ff, bias)? })
    }
    fn mats(&self) -> [&FileMat; 3] { [&self.gate, &self.up, &self.down] }
    /// `x + factor * mlp(norm(x))`.
    fn on(&self, x: &Tensor, eps: f32, factor: f32) -> Tensor {
        self.down.add_to(&FileMat::swiglu(&self.gate, &self.up, &x.rmsnorm(&self.norm, eps)), x, factor)
    }
}

struct Attn { norm: Tensor, q: FileMat, k: FileMat, v: FileMat, o: FileMat, q_norm: Tensor, k_norm: Tensor }
impl Attn {
    /// `width` of the stream, `kv_heads` of `heads` for keys and values.
    #[allow(clippy::too_many_arguments)]
    fn open(f: &Folder, norm: &str, at: &str, width: usize, heads: usize, kv_heads: usize, bias_out: bool) -> Result<Attn, String> {
        let dh = width / heads;
        let m = |n: &str, rows: usize, b: bool| f.mat(&format!("{at}.{n}_proj"), rows, width, b);
        Ok(Attn { norm: f.tensor(&format!("{norm}.weight"), &[width])?, q: m("q", width, false)?, k: m("k", kv_heads * dh, false)?,
                  v: m("v", kv_heads * dh, false)?, o: m("o", width, bias_out)?,
                  q_norm: f.tensor(&format!("{at}.q_norm.weight"), &[dh])?, k_norm: f.tensor(&format!("{at}.k_norm.weight"), &[dh])? })
    }
    fn mats(&self) -> [&FileMat; 4] { [&self.q, &self.k, &self.v, &self.o] }
}

struct Conv { norm: Tensor, enter: FileMat, taps: Tensor, taps_bias: Tensor, leave: FileMat }
impl Conv {
    fn open(f: &Folder, norm: &str, at: &str, c: &Cfg) -> Result<Conv, String> {
        let (w, k) = (c.enc_width, c.conv_taps);
        let (mut taps, mut bias) = (f.floats(&format!("{at}.depthwise_conv.weight"), w * k)?, f.floats(&format!("{at}.depthwise_conv.bias"), w)?);
        // The batch norm that follows has its statistics fixed, so it is a scale and a shift of the convolution.
        let n = |p: &str| f.floats(&format!("{at}.norm.{p}"), w);
        let (gain, shift, mean, var) = (n("weight")?, n("bias")?, n("running_mean")?, n("running_var")?);
        for i in 0..w {
            let g = gain[i] as f64 / (var[i] as f64 + 1e-5).sqrt();
            for t in &mut taps[i * k..(i + 1) * k] { *t = (*t as f64 * g) as f32; }
            bias[i] = ((bias[i] as f64 - mean[i] as f64) * g + shift[i] as f64) as f32;
        }
        Ok(Conv { norm: f.tensor(&format!("{norm}.weight"), &[w])?, enter: f.mat(&format!("{at}.pointwise_conv1"), 2 * w, w, true)?,
                  taps: Tensor::from_vec(&f.ctx, &taps, &[w, k]), taps_bias: Tensor::from_vec(&f.ctx, &bias, &[w]),
                  leave: f.mat(&format!("{at}.pointwise_conv2"), w, w, true)? })
    }
    fn on(&self, x: &Tensor, eps: f32) -> Tensor {
        self.leave.add_to(&depthwise_silu(&self.enter.glu(&x.rmsnorm(&self.norm, eps)), &self.taps, &self.taps_bias), x, 1.0)
    }
}

struct Block { ff1: Mlp, attn: Attn, conv: Conv, ff2: Mlp }
/// The three halvings of time and of mel bins: a convolution, then two pairs of a depthwise one and a pointwise one.
struct Subsampler { first: (Tensor, Tensor), depth: [(Tensor, Tensor); 2], point: [FileMat; 2], out: FileMat }
struct Layer { own: Attn, cross: Attn, mlp: Mlp }

/// The loaded model.
pub struct CohereAsr {
    ctx: Arc<Context>,
    pub cfg: Cfg,
    prompt: Prompt,
    pieces: Pieces,
    ear: mel::Mel,
    sub: Subsampler,
    blocks: Vec<Block>,
    out_norm: Tensor,
    enc_rope: Tensor,
    bridge: FileMat,
    embed: Embedding,
    layers: Vec<Layer>,
    dec_norm: Tensor,
    dec_rope: Tensor,
    budget: usize,
}

/// A piece of the sound and what was said in it.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    /// Seconds from the beginning.
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub tokens: Vec<u32>,
    /// The piece used all the tokens it may and had not ended: its text is not whole.
    pub cut: bool,
}
#[derive(Debug, Clone, PartialEq)]
pub struct Transcript { pub text: String, pub segments: Vec<Segment>, pub prompt_tokens: usize }

/// What a decoder layer keeps while a piece is written: its own rows, and the sound's keys and values.
struct Seen { k: KvBuf, v: KvBuf, sound_k: Tensor, sound_v: Tensor }
/// A piece being written.
pub struct Writing { layers: Vec<Seen>, len: usize }

impl CohereAsr {
    /// Open the folder. No weight is copied that can be used where it lies.
    pub fn open(ctx: &Arc<Context>, dir: &Path) -> Result<CohereAsr, String> {
        let json = |n: &str| -> Result<Value, String> {
            serde_json::from_slice(&std::fs::read(dir.join(n)).map_err(|e| format!("{n}: {e}"))?).map_err(|e| format!("{n}: {e}"))
        };
        let (config, processor) = (json("config.json")?, json("processor_config.json")?);
        let c = Cfg::read(&config, &processor)?;
        let pieces = Pieces::read(&json("tokenizer.json")?, c.vocab)?;
        let prompt = Prompt::read(&processor, &pieces, c.start)?;
        let f = Folder { ctx: ctx.clone(), st: SafeTensors::open(dir)? };

        // `[out, height, width, in]` in the file, `[height, width, in, out]` here.
        let (s, ch) = ("model.encoder.subsampler", c.sub_channels);
        let kernel = |n: usize| -> Result<(Tensor, Tensor), String> {
            let w = f.floats(&format!("{s}.layers.{n}.weight"), ch * 9)?;
            let t: Vec<f32> = (0..9 * ch).map(|i| w[i % ch * 9 + i / ch]).collect();
            Ok((Tensor::from_vec(ctx, &t, &[3, 3, 1, ch]), f.tensor(&format!("{s}.layers.{n}.bias"), &[ch])?))
        };
        let point = |n: usize| f.mat(&format!("{s}.layers.{n}"), ch, ch, true);
        let sub = Subsampler { first: kernel(0)?, depth: [kernel(2)?, kernel(5)?], point: [point(3)?, point(6)?],
                               out: f.mat(&format!("{s}.linear"), c.enc_width, ch * (c.mels / 8), true)? };

        let mut blocks = Vec::with_capacity(c.enc_layers);
        for i in 0..c.enc_layers {
            let n = |p: &str| format!("model.encoder.layers.{i}.{p}");
            let ff = |j: usize| Mlp::open(&f, &n(&format!("norm_feed_forward{j}")), &n(&format!("feed_forward{j}")), c.enc_width, c.enc_ff, true);
            blocks.push(Block { ff1: ff(1)?, ff2: ff(2)?, conv: Conv::open(&f, &n("norm_conv"), &n("conv"), &c)?,
                                attn: Attn::open(&f, &n("norm_self_att"), &n("self_attn"), c.enc_width, c.enc_heads, c.enc_heads, true)? });
        }
        let mut layers = Vec::with_capacity(c.dec_layers);
        for i in 0..c.dec_layers {
            let n = |p: &str| format!("model.decoder.layers.{i}.{p}");
            layers.push(Layer { own: Attn::open(&f, &n("input_layernorm"), &n("self_attn"), c.dec_width, c.dec_heads, c.dec_kv_heads, false)?,
                                cross: Attn::open(&f, &n("post_attention_layernorm"), &n("encoder_attn"), c.dec_width, c.dec_heads, c.dec_heads, false)?,
                                mlp: Mlp::open(&f, &n("final_layernorm"), &n("mlp"), c.dec_width, c.dec_ff, false)? });
        }
        let budget = MAX_TOKENS.min(c.max_positions.saturating_sub(prompt.len()));
        let rows = (c.piece_s * c.sample_rate / c.hop).div_ceil(8) + 1;
        Ok(CohereAsr {
            enc_rope: rotary_table(ctx, rows, c.enc_width / c.enc_heads, c.enc_theta),
            dec_rope: rotary_table(ctx, prompt.len() + budget, c.dec_width / c.dec_heads, c.dec_theta),
            out_norm: f.tensor("model.encoder.out_norm.weight", &[c.enc_width])?,
            bridge: f.mat("model.decoder.proj", c.dec_width, c.enc_width, false)?,
            embed: Embedding::open(&f, "model.decoder.embed_tokens", c.vocab, c.dec_width)?,
            dec_norm: f.tensor("model.decoder.norm.weight", &[c.dec_width])?,
            ear: mel::Mel::new(c.mels, c.sample_rate, c.hop, c.dither),
            ctx: ctx.clone(), cfg: c, prompt, pieces, sub, blocks, layers, budget,
        })
    }

    /// Languages a request may name, beside `auto`.
    pub fn languages(&self) -> &[String] { &self.prompt.languages }
    /// Ways of writing a request may name; the first is the one used when it names none.
    pub fn modes(&self) -> &[String] { &self.prompt.modes }
    /// `(held beside the file, read from the file, whether the file's own pages are what is read)`, in bytes.
    pub fn weights(&self) -> (u64, usize, bool) {
        let mut all = vec![&self.sub.out, &self.sub.point[0], &self.sub.point[1], &self.bridge, &self.embed.head];
        for b in &self.blocks { all.extend(b.ff1.mats()); all.extend(b.attn.mats()); all.extend([&b.conv.enter, &b.conv.leave]); all.extend(b.ff2.mats()); }
        for l in &self.layers { all.extend(l.own.mats()); all.extend(l.cross.mats()); all.extend(l.mlp.mats()); }
        (all.iter().map(|m| m.side_bytes()).sum(), all.iter().map(|m| m.file_bytes()).sum(), all.iter().all(|m| m.in_place()))
    }

    /// The ids the decoder starts from. `language` is one of [`Self::languages`] or `auto`, `mode` one of [`Self::modes`].
    pub fn prompt(&self, language: &str, mode: &str) -> Result<Vec<u32>, String> { self.prompt.ids(language, mode) }
    /// The words of some ids.
    pub fn text(&self, ids: &[u32]) -> String { self.pieces.text(ids) }

    /// Mono sound at [`Cfg::sample_rate`] to text. `heard` is called with each piece as soon as it is written.
    pub fn transcribe(&self, sound: &[f32], language: &str, mode: &str, mut heard: impl FnMut(&Segment)) -> Result<Transcript, String> {
        let prompt = self.prompt(language, mode)?;
        let rate = self.cfg.sample_rate;
        let mut segments = Vec::new();
        for (from, to) in cuts(sound, self.cfg.piece_s * rate, self.cfg.search_s * rate, rate / 10) {
            let (tokens, cut) = self.write(&sound[from..to], &prompt);
            let s = Segment { start: from as f64 / rate as f64, end: to as f64 / rate as f64, text: self.text(&tokens).trim().to_string(), tokens, cut };
            heard(&s);
            segments.push(s);
        }
        let texts: Vec<&str> = segments.iter().map(|s| s.text.as_str()).collect();
        let joined = if unspaced(language, &texts) { texts.concat() } else { texts.join(" ") };
        Ok(Transcript { text: joined, prompt_tokens: prompt.len() * segments.len(), segments })
    }

    /// The likeliest ids for one piece, and whether they stop for want of room.
    fn write(&self, sound: &[f32], prompt: &[u32]) -> (Vec<u32>, bool) {
        let (mel, frames) = self.ear.hear(sound);
        if frames == 0 { return (Vec::new(), false); }
        let memory = self.encode(&mel, frames, |_, _| {});
        let mut w = self.begin(&memory);
        let mut out = Vec::new();
        let mut next = best(&self.step(&mut w, prompt, false));
        while next != self.cfg.eos {
            out.push(next);
            if out.len() == self.budget { return (out, true); }
            next = best(&self.step(&mut w, &[next], false));
        }
        (out, false)
    }

    /// Mel frames of one piece, `[frames, mels]`: what [`Self::encode`] takes.
    pub fn mel(&self, sound: &[f32]) -> (Vec<f32>, usize) { self.ear.hear(sound) }

    /// The sound as the decoder reads it, `[frames/8, decoder width]`. `see` is shown the stages on the way:
    /// `sub`, `block0`.., `enc`, `mem`.
    pub fn encode(&self, mel: &[f32], frames: usize, mut see: impl FnMut(&str, &Tensor)) -> Tensor {
        let (c, ctx) = (&self.cfg, &self.ctx);
        assert_eq!(mel.len(), frames * c.mels);
        let mut x = batch(ctx, || self.subsample(Tensor::from_vec(ctx, mel, &[1, frames, c.mels, 1])));
        see("sub", &x);
        for (at, some) in self.blocks.chunks(BLOCKS_A_BATCH).enumerate() {
            batch(ctx, || for (i, b) in some.iter().enumerate() {
                x = b.ff1.on(&x, c.enc_eps, 0.5);
                let a = &b.attn;
                let n = x.rmsnorm(&a.norm, c.enc_eps);
                let turn = |m: &FileMat, w: &Tensor| norm_rotate(&m.apply(&n), w, c.enc_eps, Some((&self.enc_rope, 0)));
                x = a.o.add_to(&attention(&turn(&a.q, &a.q_norm), &turn(&a.k, &a.k_norm), &a.v.apply(&n), c.enc_heads), &x, 1.0);
                x = b.conv.on(&x, c.enc_eps);
                x = b.ff2.on(&x, c.enc_eps, 0.5);
                see(&format!("block{}", at * BLOCKS_A_BATCH + i), &x);
            });
        }
        let x = x.rmsnorm(&self.out_norm, c.enc_eps);
        see("enc", &x);
        let m = self.bridge.apply(&x);
        see("mem", &m);
        m
    }

    fn subsample(&self, x: Tensor) -> Tensor {
        let s = &self.sub;
        let ch = self.cfg.sub_channels;
        let mut x = x.conv2d(&s.first.0, (2, 2), (1, 1)).add(&s.first.1).silu();
        for (depth, point) in s.depth.iter().zip(&s.point) {
            x = x.depthwise_conv2d(&depth.0, (2, 2), (1, 1)).add(&depth.1);
            let (h, w) = (x.shape[1], x.shape[2]);
            x = point.apply(&x.reshape(&[h * w, ch])).silu().reshape(&[1, h, w, ch]);
        }
        // A row holds its channels one after another, each with its bins.
        let (h, w) = (x.shape[1], x.shape[2]);
        s.out.apply(&x.reshape(&[h, w, ch]).permute(&[0, 2, 1]).contiguous().reshape(&[h, ch * w]))
    }

    /// Start writing from what [`Self::encode`] gave.
    pub fn begin(&self, memory: &Tensor) -> Writing {
        let c = &self.cfg;
        let layers = batch(&self.ctx, || self.layers.iter().map(|l| Seen {
            k: KvBuf::default(), v: KvBuf::default(),
            sound_k: norm_rotate(&l.cross.k.apply(memory), &l.cross.k_norm, c.dec_eps, None), sound_v: l.cross.v.apply(memory),
        }).collect());
        Writing { layers, len: 0 }
    }

    /// Take `ids` in and give the scores of what follows the last of them, or with `all` of what follows each.
    pub fn step(&self, w: &mut Writing, ids: &[u32], all: bool) -> Vec<f32> {
        let (c, t) = (&self.cfg, ids.len());
        let scores = batch(&self.ctx, || {
            let mut x = Tensor::from_vec(&self.ctx, &self.embed.rows(ids), &[t, c.dec_width]);
            for (l, seen) in self.layers.iter().zip(&mut w.layers) {
                let n = x.rmsnorm(&l.own.norm, c.dec_eps);
                let turn = |m: &FileMat, g: &Tensor| norm_rotate(&m.apply(&n), g, c.dec_eps, Some((&self.dec_rope, w.len)));
                let q = turn(&l.own.q, &l.own.q_norm);
                let (k, v) = append2(&self.ctx, &mut seen.k, &turn(&l.own.k, &l.own.k_norm), &mut seen.v, &l.own.v.apply(&n));
                let a = if t == 1 { nn::decode_attention(&q, &k, &v, c.dec_heads, c.dec_kv_heads, 0.0) }
                        else { q.flash_attention_prefill_at(&k, &v, c.dec_heads, c.dec_kv_heads, c.dec_width / c.dec_heads, w.len) };
                x = l.own.o.add_to(&a, &x, 1.0);
                let n = x.rmsnorm(&l.cross.norm, c.dec_eps);
                let q = norm_rotate(&l.cross.q.apply(&n), &l.cross.q_norm, c.dec_eps, None);
                let a = if t == 1 { nn::decode_attention(&q, &seen.sound_k, &seen.sound_v, c.dec_heads, c.dec_heads, 0.0) }
                        else { nn::full_attention_kv(&q, &seen.sound_k, &seen.sound_v, c.dec_heads, c.dec_heads) };
                x = l.cross.o.add_to(&a, &x, 1.0);
                x = l.mlp.on(&x, c.dec_eps, 1.0);
            }
            if !all && t > 1 { x = x.narrow(0, t - 1, 1).contiguous(); }
            self.embed.head.apply(&x.rmsnorm(&self.dec_norm, c.dec_eps))
        });
        w.len += t;
        pollster::block_on(scores.to_vec())
    }
}

/// The first of the largest.
fn best(scores: &[f32]) -> u32 {
    let mut b = 0;
    for (i, v) in scores.iter().enumerate() { if *v > scores[b] { b = i; } }
    b as u32
}

// ---- cutting a long recording ----

/// `[from, to)` of each piece, in samples: as long as `piece` allows, ending where the quietest `window` of its last
/// `search` begins. The last piece takes what is left.
fn cuts(sound: &[f32], piece: usize, search: usize, window: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut from = 0;
    while from < sound.len() {
        let mut to = (from + piece).min(sound.len());
        if to < sound.len() {
            let power = |i: usize| sound[i..i + window].iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
            let mut least = f64::INFINITY;
            let end = to;
            for i in (end - search..end - window).step_by(window) {
                let p = power(i);
                if p < least { least = p; to = i; }
            }
        }
        out.push((from, to));
        from = to;
    }
    out
}

/// Whether pieces are joined without a space: Japanese and Chinese, and under `auto` a text mostly in their characters.
fn unspaced(language: &str, texts: &[&str]) -> bool {
    match language {
        "ja" | "zh" => true,
        "auto" => {
            let letters = || texts.iter().flat_map(|t| t.chars()).filter(|c| c.is_alphabetic());
            2 * letters().filter(|c| is_cjk(*c as u32)).count() > letters().count()
        }
        _ => false,
    }
}
fn is_cjk(c: u32) -> bool {
    matches!(c, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF
              | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F | 0x3040..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9F)
}

// ---- the prompt and the words ----

/// The prompt of `processor_config.json`: pieces with `{transcript_mode}` and `{language}` left open.
#[derive(Debug, Clone)]
struct Prompt { template: Vec<String>, languages: Vec<String>, auto: String, modes: Vec<String>, ids: HashMap<String, u32> }
impl Prompt {
    fn read(p: &Value, pieces: &Pieces, start: u32) -> Result<Prompt, String> {
        let list = |v: &Value, at: &str| -> Result<Vec<String>, String> {
            v.as_array().and_then(|a| a.iter().map(|x| x.as_str().map(String::from)).collect()).ok_or_else(|| format!("processor_config.json has no {at}"))
        };
        let slots = &p["prompt_slots"];
        let template = list(&p["prompt_template"], "prompt_template")?;
        let languages = list(&slots["language"]["values"], "languages")?;
        let mut modes = list(&slots["transcript_mode"]["values"], "transcript modes")?;
        let first = slots["transcript_mode"]["default"].as_str().ok_or("processor_config.json has no default transcript mode")?;
        modes.sort_by_key(|m| m != first);
        let auto = slots["language"]["auto"].as_str().ok_or("processor_config.json has no name for a language left open")?.to_string();
        // Every piece the prompt can be made of is looked up now, so that no request finds one missing.
        let mut ids = HashMap::new();
        for t in &template {
            let filled = |slot: &str, with: &[&str]| with.iter().map(|w| t.replace(slot, w)).collect::<Vec<_>>();
            let some = if t.contains("{language}") { filled("{language}", &languages.iter().chain([&auto]).map(String::as_str).collect::<Vec<_>>()) }
                       else if t.contains("{transcript_mode}") { filled("{transcript_mode}", &modes.iter().map(String::as_str).collect::<Vec<_>>()) }
                       else { vec![t.clone()] };
            for s in some {
                let id = *pieces.ids.get(&s).ok_or_else(|| format!("the prompt needs {s:?}, which the tokenizer does not have"))?;
                ids.insert(s, id);
            }
        }
        if template.first().and_then(|t| ids.get(t)) != Some(&start) { return Err("the prompt does not begin with decoder_start_token_id".into()); }
        Ok(Prompt { template, languages, auto, modes, ids })
    }
    fn len(&self) -> usize { self.template.len() }
    fn ids(&self, language: &str, mode: &str) -> Result<Vec<u32>, String> {
        let open = language == "auto";
        if !open && !self.languages.iter().any(|l| l == language) { return Err(format!("language {language:?}: this model knows {}, or auto", self.languages.join(", "))); }
        if !self.modes.iter().any(|m| m == mode) { return Err(format!("transcript_mode {mode:?}: this model knows {}", self.modes.join(" and "))); }
        let l = if open { &self.auto } else { language };
        Ok(self.template.iter().map(|t| self.ids[&t.replace("{language}", l).replace("{transcript_mode}", mode)]).collect())
    }
}

/// `tokenizer.json`, as far as turning ids into words needs it.
struct Pieces { words: Vec<Piece>, ids: HashMap<String, u32> }
#[derive(Debug, Clone, PartialEq)]
enum Piece { Special, Byte(u8), Text(String) }
impl Pieces {
    fn read(t: &Value, vocab: usize) -> Result<Pieces, String> {
        let kinds: Vec<&str> = t["decoder"]["decoders"].as_array().map(|a| a.iter().filter_map(|d| d["type"].as_str()).collect()).unwrap_or_default();
        if kinds != ["Replace", "ByteFallback", "Fuse", "Strip"] || t["decoder"]["decoders"][0]["pattern"]["String"] != "\u{2581}" {
            return Err(format!("the tokenizer puts words together by {kinds:?}, which is not implemented"));
        }
        let v = t["model"]["vocab"].as_object().ok_or("tokenizer.json has no vocabulary")?;
        let mut words = vec![Piece::Special; vocab];
        let mut ids = HashMap::with_capacity(v.len());
        for (s, id) in v {
            let id = id.as_u64().filter(|i| (*i as usize) < vocab).ok_or_else(|| format!("tokenizer.json: {s:?} is not below {vocab}"))?;
            let byte = s.strip_prefix("<0x").and_then(|h| h.strip_suffix('>')).filter(|h| h.len() == 2).and_then(|h| u8::from_str_radix(h, 16).ok());
            words[id as usize] = match byte { Some(b) => Piece::Byte(b), None => Piece::Text(s.replace('\u{2581}', " ")) };
            ids.insert(s.clone(), id as u32);
        }
        for a in t["added_tokens"].as_array().into_iter().flatten() {
            let (Some(id), Some(s)) = (a["id"].as_u64(), a["content"].as_str()) else { continue };
            if id as usize >= vocab { return Err(format!("tokenizer.json: {s:?} is not below {vocab}")); }
            words[id as usize] = if a["special"] == true { Piece::Special } else { Piece::Text(s.to_string()) };
            ids.insert(s.to_string(), id as u32);
        }
        Ok(Pieces { words, ids })
    }
    fn text(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        let mut bytes: Vec<u8> = Vec::new();
        // A run of byte pieces is one stretch of UTF-8, or as many unknown characters as it has bytes.
        let flush = |bytes: &mut Vec<u8>, out: &mut String| {
            match std::str::from_utf8(bytes) { Ok(s) => out.push_str(s), Err(_) => out.extend(bytes.iter().map(|_| char::REPLACEMENT_CHARACTER)) }
            bytes.clear();
        };
        for &id in ids {
            match self.words.get(id as usize) {
                Some(Piece::Byte(b)) => bytes.push(*b),
                Some(Piece::Text(s)) => { flush(&mut bytes, &mut out); out.push_str(s); }
                _ => {}
            }
        }
        flush(&mut bytes, &mut out);
        match out.strip_prefix(' ') { Some(s) => s.to_string(), None => out }
    }
}

// ---- hearing ----

/// Sound to log-mel frames, on the processor's own cores.
mod mel {
    use std::f64::consts::PI;

    const N: usize = 512;
    const WINDOW: usize = 400;
    const BINS: usize = N / 2 + 1;
    const PRE_EMPHASIS: f64 = 0.97;
    /// Added before the logarithm: 2^-24.
    const FLOOR: f64 = 1.0 / 16_777_216.0;

    pub struct Mel {
        mels: usize,
        hop: usize,
        dither: f64,
        window: Vec<f64>,
        /// `(cos, sin)` of `-2 pi k / N`.
        turns: Vec<(f64, f64)>,
        /// Each mel band's first bin and its weights from there.
        bands: Vec<(usize, Vec<f64>)>,
    }

    impl Mel {
        pub fn new(mels: usize, rate: usize, hop: usize, dither: f64) -> Mel {
            // Slaney's scale: linear to 1 kHz, logarithmic above.
            let step = 6.4f64.ln() / 27.0;
            let to_mel = |f: f64| if f < 1000.0 { f * 3.0 / 200.0 } else { 15.0 + (f / 1000.0).ln() / step };
            let to_hz = |m: f64| if m < 15.0 { m * 200.0 / 3.0 } else { 1000.0 * (step * (m - 15.0)).exp() };
            let top = to_mel(rate as f64 / 2.0);
            let edge: Vec<f64> = (0..mels + 2).map(|i| to_hz(top * i as f64 / (mels + 1) as f64)).collect();
            let bands = edge.windows(3).map(|e| {
                let w: Vec<f64> = (0..BINS).map(|b| {
                    let f = b as f64 * rate as f64 / N as f64;
                    ((f - e[0]) / (e[1] - e[0])).min((e[2] - f) / (e[2] - e[1])).max(0.0) * 2.0 / (e[2] - e[0])
                }).collect();
                let first = w.iter().position(|v| *v > 0.0).unwrap_or(0);
                let last = w.iter().rposition(|v| *v > 0.0).map_or(first, |l| l + 1);
                (first, w[first..last].to_vec())
            }).collect();
            Mel { mels, hop, dither, bands,
                  window: (0..WINDOW).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / (WINDOW - 1) as f64).cos()).collect(),
                  turns: (0..N / 2).map(|k| { let a = -2.0 * PI * k as f64 / N as f64; (a.cos(), a.sin()) }).collect() }
        }

        /// `[frames, mels]`, normalised a band at a time, and the number of frames: one for every whole hop.
        pub fn hear(&self, sound: &[f32]) -> (Vec<f32>, usize) {
            let (n, m) = (sound.len(), self.mels);
            let frames = n / self.hop;
            if frames == 0 { return (Vec::new(), 0); }
            let mut x: Vec<f64> = if self.dither > 0.0 { sound.iter().zip(super::noise::normal(n)).map(|(s, z)| *s as f64 + self.dither * z as f64).collect() }
                                  else { sound.iter().map(|s| *s as f64).collect() };
            for i in (1..n).rev() { x[i] -= PRE_EMPHASIS * x[i - 1]; }
            let mut out = vec![0f64; frames * m];
            let cores = std::thread::available_parallelism().map_or(1, |c| c.get()).min(8);
            // Even, so that a share begins with the first frame of a pair.
            let share = frames.div_ceil(cores).next_multiple_of(2);
            std::thread::scope(|s| for (i, part) in out.chunks_mut(share * m).enumerate() {
                let x = &x;
                s.spawn(move || for (j, two) in part.chunks_mut(2 * m).enumerate() { self.pair(x, i * share + 2 * j, two); });
            });
            let mut normed = vec![0f32; frames * m];
            for b in 0..m {
                let column = || (0..frames).map(|f| out[f * m + b]);
                let mean = column().sum::<f64>() / frames as f64;
                let var = if frames > 1 { column().map(|v| (v - mean).powi(2)).sum::<f64>() / (frames - 1) as f64 } else { 0.0 };
                let by = 1.0 / (var.sqrt() + 1e-5);
                for f in 0..frames { normed[f * m + b] = ((out[f * m + b] - mean) * by) as f32; }
            }
            (normed, frames)
        }

        /// Frame `f`, and the next when `out` has room for it, in one transform: the one real, the other imaginary.
        fn pair(&self, x: &[f64], f: usize, out: &mut [f64]) {
            let mut z = [(0f64, 0f64); N];
            let two = out.len() > self.mels;
            // Frame `f` is centred on sample `f * hop`; past both ends the sound is zero.
            let sample = |f: usize, i: usize| (f * self.hop + i).checked_sub(WINDOW / 2).and_then(|p| x.get(p)).copied().unwrap_or(0.0);
            for (i, w) in self.window.iter().enumerate() {
                z[(N - WINDOW) / 2 + i] = (w * sample(f, i), if two { w * sample(f + 1, i) } else { 0.0 });
            }
            self.fft(&mut z);
            let mut power = [[0f64; BINS]; 2];
            for b in 0..BINS {
                let ((ar, ai), (br, bi)) = (z[b], z[(N - b) % N]);
                power[0][b] = ((ar + br).powi(2) + (ai - bi).powi(2)) / 4.0;
                power[1][b] = ((ai + bi).powi(2) + (br - ar).powi(2)) / 4.0;
            }
            for (p, row) in power.iter().zip(out.chunks_mut(self.mels)) {
                for ((first, w), o) in self.bands.iter().zip(row) { *o = (w.iter().zip(&p[*first..]).map(|(w, p)| w * p).sum::<f64>() + FLOOR).ln(); }
            }
        }

        fn fft(&self, z: &mut [(f64, f64); N]) {
            let mut j = 0;
            for i in 1..N {
                let mut bit = N / 2;
                while j & bit != 0 { j ^= bit; bit /= 2; }
                j |= bit;
                if i < j { z.swap(i, j); }
            }
            let mut len = 2;
            while len <= N {
                for part in z.chunks_exact_mut(len) {
                    let (lo, hi) = part.split_at_mut(len / 2);
                    for (k, (a, b)) in lo.iter_mut().zip(hi).enumerate() {
                        let (c, s) = self.turns[k * (N / len)];
                        let v = (b.0 * c - b.1 * s, b.0 * s + b.1 * c);
                        *b = (a.0 - v.0, a.1 - v.1);
                        *a = (a.0 + v.0, a.1 + v.1);
                    }
                }
                len *= 2;
            }
        }
    }
}

/// MLX's `random.normal(shape=[n], key=random.key(n))`: threefry bits, a uniform draw, the inverse of the error function.
mod noise {
    fn threefry(key: [u32; 2], mut a: u32, mut b: u32) -> (u32, u32) {
        let ks = [key[0], key[1], key[0] ^ key[1] ^ 0x1BD1_1BDA];
        const TURNS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
        a = a.wrapping_add(ks[0]);
        b = b.wrapping_add(ks[1]);
        for i in 0..5 {
            for r in TURNS[i % 2] { a = a.wrapping_add(b); b = b.rotate_left(r) ^ a; }
            a = a.wrapping_add(ks[(i + 1) % 3]);
            b = b.wrapping_add(ks[(i + 2) % 3]).wrapping_add(i as u32 + 1);
        }
        (a, b)
    }

    #[allow(clippy::excessive_precision)]
    fn inverse_erf(a: f32) -> f32 {
        let t = a.mul_add(-a, 1.0).ln();
        let c: &[f32] = if t.abs() > 6.125 {
            &[3.03697567e-10, 2.93243101e-8, 1.22150334e-6, 2.84108955e-5, 3.93552968e-4, 3.02698812e-3, 4.83185798e-3, -2.64646143e-1, 8.40016484e-1]
        } else {
            &[5.43877832e-9, 1.43285448e-7, 1.22774793e-6, 1.12963626e-7, -5.61530760e-5, -1.47697632e-4, 2.31468678e-3, 1.15392581e-2, -2.32015476e-1, 8.86226892e-1]
        };
        a * c[1..].iter().fold(c[0], |p, k| p.mul_add(t, *k))
    }

    pub fn normal(n: usize) -> Vec<f32> {
        let key = [(n as u64 >> 32) as u32, n as u32];
        let below_one = 1f32.next_down();
        let low = (-1f32).next_up();
        let z = |bits: u32| std::f32::consts::SQRT_2 * inverse_erf((1.0 - low) * (bits as f32 / u32::MAX as f32).min(below_one) + low);
        let half = n / 2;
        let mut out = vec![0f32; n];
        let (first, rest) = out.split_at_mut(half);
        // An odd count has a draw of its own in the middle.
        let second = if n % 2 == 1 { rest[0] = z(threefry(key, half as u32, 0).0); &mut rest[1..] } else { rest };
        let skip = (n - half) as u32;
        for (i, (a, b)) in first.iter_mut().zip(second).enumerate() {
            let (x, y) = threefry(key, i as u32, skip + i as u32);
            (*a, *b) = (z(x), z(y));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// `mx.random.normal((n,), key=mx.random.key(n))`, mlx 0.33.0.
    #[test]
    fn the_noise_is_mlx_s() {
        for (n, want) in NOISE {
            let got = noise::normal(*n);
            for (i, w) in want.iter() { assert!((got[*i] - w).abs() <= 1e-6 * w.abs().max(1.0), "n {n} at {i}: {} for {w}", got[*i]); }
        }
    }
    const NOISE: &[(usize, &[(usize, f32)])] = &[
        (6, &[(0, 3.8951412e-01), (1, -1.3675034e+00), (2, -1.3300824e+00), (3, 6.2018806e-01), (4, -9.7854275e-01), (5, -1.2162571e+00)]),
        (7, &[(0, -2.2590871e+00), (1, -3.0747372e-01), (2, -4.2510951e-01), (3, 2.7590105e-01), (4, 5.8008486e-01), (6, 1.1208904e+00)]),
        (1001, &[(0, 9.8358232e-01), (1, 1.3961409e+00), (499, 2.2713554e+00), (500, -4.2503828e-01), (501, -6.6245168e-01), (1000, -9.6634261e-02)]),
        (16077, &[(0, -6.0631156e-01), (1, 3.3551225e-01), (8037, 1.2003049e+00), (8038, -7.1666092e-02), (8039, -2.0604577e+00), (16076, -4.2113441e-01)])];

    /// The published front end (mlx-audio 0.6.13), noise and all, on a sound that sweeps and swells.
    #[test]
    fn the_mel_frames_are_the_published_ones() {
        let n = 16077;
        let sound: Vec<f32> = (0..n).map(|i| { let t = i as f64 / 16000.0; (0.3 * (1400.0 * t * (1.0 + t)).sin() + 0.1 * (9000.0 * t).sin() * (7.0 * t).sin()) as f32 }).collect();
        let (got, frames) = mel::Mel::new(128, 16000, 160, 1e-5).hear(&sound);
        assert_eq!((frames, got.len()), (100, 100 * 128));
        for (f, b, w) in MEL { assert!((got[f * 128 + b] - w).abs() < 1e-3, "frame {f} band {b}: {} for {w}", got[f * 128 + b]); }
        // Less than a hop is no frame, and one frame has no spread to divide by.
        assert_eq!(mel::Mel::new(128, 16000, 160, 1e-5).hear(&sound[..159]).1, 0);
        assert!(mel::Mel::new(128, 16000, 160, 1e-5).hear(&sound[..160]).0.iter().all(|v| *v == 0.0));
    }
    const MEL: &[(usize, usize, f32)] = &[(0, 0, 6.946898), (0, 64, 5.775487), (0, 127, 9.802767), (1, 5, 2.786126), (37, 0, 0.010387), (37, 90, -0.119836), (50, 17, 1.443422), (50, 31, -0.153489), (98, 2, -0.752310), (99, 0, -0.598111), (99, 63, 0.073565), (99, 127, -0.113185)];

    #[test]
    fn a_long_recording_is_cut_where_it_is_quietest_and_loses_nothing() {
        let (piece, search, window) = (350, 50, 1);
        let mut s = vec![1f32; 1000];
        s[320] = 0.1; s[330] = 0.1; s[655] = 0.0;
        let c = cuts(&s, piece, search, window);
        // The first of two equally quiet places; then 320 + 350 is the next limit; then what is left fits.
        assert_eq!(c, [(0, 320), (320, 655), (655, 1000)]);
        assert_eq!(cuts(&s[..350], piece, search, window), [(0, 350)]);
        assert_eq!(cuts(&s[..351], piece, search, window), [(0, 320), (320, 351)]);
        assert!(cuts(&[], piece, search, window).is_empty());
        let even = cuts(&vec![0.5; 2000], piece, search, 7);
        assert!(even.windows(2).all(|w| w[0].1 == w[1].0) && even.iter().all(|c| c.1 - c.0 <= piece) && even.last().unwrap().1 == 2000);
    }

    fn tokenizer() -> Value {
        json!({"decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}, {"type": "Strip"}]},
               "model": {"vocab": {"<unk>": 0, "▁": 1, "<|go|>": 2, "<|as_is|>": 3, "<|tidy|>": 4, "<|en|>": 5, "<|ja|>": 6, "<|open|>": 7, "▁he": 8, "llo": 9, "<0xE2>": 10, "<0x82>": 11, "<0xAC>": 12}},
               "added_tokens": [{"id": 0, "content": "<unk>", "special": true}, {"id": 2, "content": "<|go|>", "special": true}, {"id": 5, "content": "<|en|>", "special": true}]})
    }

    #[test]
    fn ids_become_words() {
        let p = Pieces::read(&tokenizer(), 13).unwrap();
        assert_eq!(p.text(&[2, 8, 9, 1, 10, 11, 12, 8]), "hello € he");
        assert_eq!(p.text(&[8, 10, 11, 9]), "he\u{FFFD}\u{FFFD}llo");
        assert_eq!(p.text(&[1, 8]), " he");
        assert_eq!(p.text(&[]), "");
        assert!(Pieces::read(&tokenizer(), 12).is_err());
    }

    #[test]
    fn the_prompt_is_the_folder_s_own() {
        let p = json!({"prompt_template": ["▁", "<|go|>", "<|{transcript_mode}|>", "<|{language}|>"],
                       "prompt_slots": {"language": {"values": ["en", "ja"], "auto": "open"}, "transcript_mode": {"values": ["tidy", "as_is"], "default": "as_is"}}});
        let pieces = Pieces::read(&tokenizer(), 13).unwrap();
        let q = Prompt::read(&p, &pieces, 1).unwrap();
        assert_eq!(q.modes, ["as_is", "tidy"]);
        assert_eq!(q.ids("ja", "as_is").unwrap(), [1, 2, 3, 6]);
        assert_eq!(q.ids("auto", "tidy").unwrap(), [1, 2, 4, 7]);
        assert!(q.ids("fr", "tidy").unwrap_err().contains("en, ja, or auto"));
        assert!(q.ids("en", "loud").unwrap_err().contains("as_is and tidy"));
        assert!(Prompt::read(&p, &pieces, 2).is_err());
        let mut more = p.clone();
        more["prompt_slots"]["language"]["values"] = json!(["en", "de"]);
        assert!(Prompt::read(&more, &pieces, 1).unwrap_err().contains("<|de|>"));
    }

    #[test]
    fn pieces_join_as_their_language_is_written() {
        assert!(unspaced("ja", &[]) && !unspaced("en", &["今日は"]));
        assert!(unspaced("auto", &["今日は、天気", "OK"]) && !unspaced("auto", &["hello", "今日"]) && !unspaced("auto", &["", "42"]));
    }

    fn sizes() -> (Value, Value) {
        let e = json!({"hidden_size": 1280, "num_hidden_layers": 48, "num_attention_heads": 8, "intermediate_size": 3840, "hidden_act": "silu", "attention_bias": false,
            "mlp_bias": true, "rms_norm_eps": 2.44140625e-10, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}, "convolution_bias": true, "conv_kernel_size": 9,
            "subsampling_factor": 8, "subsampling_conv_channels": 256, "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2, "num_mel_bins": 128,
            "attention_output_bias": true, "feed_forward_residual_scale": 0.5, "qk_norm": true, "subsampling_act": "silu"});
        let d = json!({"vocab_size": 16384, "hidden_size": 1024, "num_hidden_layers": 8, "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 128, "intermediate_size": 3072,
            "hidden_act": "silu", "rms_norm_eps": 2.44140625e-10, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}, "attention_bias": false, "mlp_bias": false, "max_position_embeddings": 4096});
        (json!({"model_type": "cohere_asr_v2", "encoder_config": e, "decoder_config": d, "tie_word_embeddings": true, "decoder_start_token_id": 13764, "eos_token_id": 3,
                "quantization": {"group_size": 64, "bits": 8, "mode": "affine"}}),
         json!({"feature_extractor": {"sampling_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160, "preemphasis": 0.97, "dither": 1e-5, "max_audio_clip_s": 35, "overlap_chunk_second": 5}}))
    }

    #[test]
    fn a_variant_is_refused_by_name() {
        let (c, p) = sizes();
        assert_eq!(Cfg::read(&c, &p).unwrap().enc_layers, 48);
        let refused = |at: &str, v: Value| { let (mut c, p) = sizes(); *c.pointer_mut(at).unwrap() = v; Cfg::read(&c, &p).unwrap_err() };
        assert!(refused("/quantization/bits", 4.into()).contains("quantization.bits is 4"));
        assert!(refused("/encoder_config/feed_forward_residual_scale", 1.0.into()).contains("feed_forward_residual_scale"));
        assert!(refused("/decoder_config/rope_parameters/rope_type", "yarn".into()).contains("rope_type"));
        assert!(refused("/tie_word_embeddings", false.into()).contains("tie_word_embeddings"));
        assert!(refused("/decoder_config/head_dim", 64.into()).contains("head_dim"));
        let (mut c, p) = sizes();
        c["quantization"] = Value::Null;
        assert!(Cfg::read(&c, &p).is_ok());
        c["encoder_config"].as_object_mut().unwrap().remove("qk_norm");
        assert!(Cfg::read(&c, &p).unwrap_err().contains("qk_norm"));
    }
}
