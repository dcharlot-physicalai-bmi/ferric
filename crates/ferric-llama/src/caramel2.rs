//! **Caramel 2** (`caramel-2`): English text to speech at 48 kHz, in the two voices its makers ship, read from the folder
//! `naklecha/caramel-2`.
//!
//! The model is by Cloudy (<https://cloudy.so>), Copyright 2026 Cloudy Softwares Inc., under the Apache License 2.0, and
//! was distilled from VoxCPM2 by OpenBMB (Apache License 2.0). This is their `caramel.py` said again in Rust: the
//! steps, the constants and the order are theirs. Whoever passes the weights on keeps the NOTICE that lies beside them.
//!
//! Speech is made in patches of 0.16 s. A 14-block transformer reads the text behind the voice (which is nothing but
//! keys and values), then takes a step a patch; a 4-block one follows it and hears the patches unrounded. From where the
//! two stand, a small transformer works a patch out of noise in some fifteen steps of a flow, another reads the patch
//! back for the next step, and at the end a vocoder makes sound of all of them ([`vocoder`]).
//!
//! What the published code does and this follows, checked stage by stage with `examples/caramel2_stages.rs` and
//! `scripts/caramel2_compare.py`:
//!
//! - the noise is MLX's for the seed, so a seed says the same here as there, as far as arithmetic agrees;
//! - up to four takes with neighbouring seeds are made side by side, and the clearest is kept ([`sound::choose`]);
//! - a take is over when the model says so, but never before the fourth patch; when half of them are, the others may take
//!   a third longer and no more;
//! - the finished speech is polished ([`sound::master`]), a streamed one is not.
//!
//! The matrices are multiplied from the file's own bytes ([`FileMat`]), in single precision where the published code
//! uses half. Not here: a voice taken from a recording, which the makers do not offer either.

mod sound;
#[cfg(test)]
mod tests;
mod text;
mod vocoder;

use crate::cohere_asr::Folder;
use crate::mlx_random;
use ferric_core::Context;
use ferric_load::SafeTensors;
use ferric_tensor::dtype::ink2::{read, set_uniform, uniform, upload, weights};
use ferric_tensor::filew::FileMap;
use ferric_tensor::mlxq::stack::{breathe, rows_of, turns, Block, Buffer, Each, Heads, Look, Memory, Op, Shop, Sight, Then};
use ferric_tensor::mlxq::FileMat;
use ferric_tensor::{batch, Tensor};
use serde_json::Value;
use sound::Take;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

/// `model` in the folder's `config.json`, which has no `model_type`.
pub const MODEL: &str = "caramel-2";
/// How to speak, and the words the model was taught it by.
pub const TONES: [(&str, &str); 6] = [
    ("normal", ""),
    ("thinking", "thoughtful and warm, speaking clearly with little pauses"),
    ("happy", "warm, smiling, cheerful tone"),
    ("excited", "joyful, warm and animated, speaking clearly at an easy pace"),
    ("serious", "serious, lower pitched, slow and restrained"),
    ("shout", "shouting loudly, projecting the voice over a long distance"),
];
/// Takes made side by side at the most.
pub const MOST_TAKES: usize = 4;
/// The makers' numbers: for a finished speech, and for one heard while it is made.
pub const STEPS: usize = 16;
pub const STEPS_LIVE: usize = 7;
pub const SEED: u64 = 697;

/// Rows and numbers of a patch.
const ROWS: usize = 4;
const WIDTH: usize = 64;
const PATCH: usize = ROWS * WIDTH;
/// What the flow looks at: where the two transformers stand, the time, the patch before and the one being made.
const SEEN: usize = 3 + 2 * ROWS;
/// Patches of a live speech handed on at once.
const LIVE: usize = 2;
/// Guidance over the flow, rising along half a cosine from the first to the second.
const GUIDE: (f64, f64) = (1.25, 1.80);

#[derive(Debug, Clone, PartialEq)]
pub struct Cfg {
    pub rate: usize,
    pub places: usize,
    pub vocab: usize,
    pub levels: usize,
    pub levels_width: usize,
    pub width: usize,
    pub ff: usize,
    pub layers: usize,
    pub after: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub dh: usize,
    pub eps: f32,
    pub theta: f64,
    pub stretch: Vec<f32>,
    /// The flow and the reader of patches are of one size: width, inner width, blocks.
    pub small: [usize; 3],
    pub rates: Vec<usize>,
}

impl Cfg {
    /// Whatever the code takes for granted is compared, so that another size is refused by name.
    pub fn read(c: &Value) -> Result<Cfg, String> {
        let (b, e, f) = (&c["backbone"], &c["encoder"], &c["flow"]);
        let u = |v: &Value, k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| format!("config.json has no {k}"));
        let r = |v: &Value, k: &str| v[k].as_f64().ok_or_else(|| format!("config.json has no {k}"));
        let is = |v: &Value, k: &str, want: Value| if v[k] == want { Ok(()) } else { Err(format!("{k} is {}, and only {want} is implemented", v[k])) };
        is(c, "model", MODEL.into())?;
        is(c, "patch_size", ROWS.into())?;
        is(c, "feat_dim", WIDTH.into())?;
        is(b, "residual_no_rope", true.into())?;
        is(b, "max_pos", b["rope_orig_max_pos"].clone())?;
        for k in ["hidden_size", "intermediate_size", "num_layers"] { is(e, k, f[k].clone())?; }
        for (v, k) in [(e, "num_heads"), (f, "num_heads"), (e, "head_dim"), (f, "head_dim")] { is(v, k, b[k].clone())?; }
        let numbers = |v: &Value, k: &str| v[k].as_array().and_then(|a| a.iter().map(|x| x.as_f64()).collect::<Option<Vec<f64>>>()).ok_or_else(|| format!("config.json has no {k}"));
        let c = Cfg {
            rate: u(c, "sample_rate")?, places: u(c, "max_length")?, vocab: u(b, "vocab_size")?, levels: u(c, "fsq_scale")?, levels_width: u(c, "fsq_dim")?,
            width: u(b, "hidden_size")?, ff: u(b, "intermediate_size")?, layers: u(b, "num_layers")?, after: u(b, "residual_layers")?,
            heads: u(b, "num_heads")?, kv_heads: u(b, "num_kv_heads")?, dh: u(b, "head_dim")?, eps: r(b, "rms_eps")? as f32, theta: r(b, "rope_theta")?,
            stretch: numbers(b, "rope_short_factor")?.iter().map(|v| *v as f32).collect(),
            small: [u(f, "hidden_size")?, u(f, "intermediate_size")?, u(f, "num_layers")?], rates: numbers(c, "vocoder_rates")?.iter().map(|v| *v as usize).collect(),
        };
        if c.dh != 128 || c.kv_heads == 0 || !c.heads.is_multiple_of(c.kv_heads) || c.stretch.len() != c.dh / 2 || !c.width.is_multiple_of(64) || !c.small[0].is_multiple_of(64)
            || c.levels == 0 || c.rates.is_empty() || c.rates.contains(&0) { return Err(format!("sizes that do not fit together: {c:?}")); }
        Ok(c)
    }
    fn heads(&self, width: usize) -> Heads { Heads { width, heads: self.heads, kv_heads: self.kv_heads, dh: self.dh, eps: self.eps } }
}

// ---- the weights ----

struct Weights { norm: Tensor, attention: [FileMat; 4], mlp_norm: Tensor, mlp: [FileMat; 3] }
struct Stack { z: Heads, blocks: Vec<Weights>, norm: Tensor }
impl Stack {
    fn open(f: &Folder, at: &str, layers: usize, z: Heads, ff: usize) -> Result<Stack, String> {
        let (w, q, kv) = (z.width, z.heads * z.dh, z.kv_heads * z.dh);
        let blocks = (0..layers).map(|i| {
            let at = format!("{at}.layers.{i}");
            let m = |n: &str, rows: usize, cols: usize| f.mat(&format!("{at}.{n}_proj"), rows, cols, false);
            Ok(Weights { norm: f.tensor(&format!("{at}.input_layernorm.weight"), &[w])?, mlp_norm: f.tensor(&format!("{at}.post_attention_layernorm.weight"), &[w])?,
                         attention: [m("self_attn.q", q, w)?, m("self_attn.k", kv, w)?, m("self_attn.v", kv, w)?, m("self_attn.o", w, q)?],
                         mlp: [m("mlp.gate", ff, w)?, m("mlp.up", ff, w)?, m("mlp.down", w, ff)?] })
        }).collect::<Result<_, String>>()?;
        Ok(Stack { z, blocks, norm: f.tensor(&format!("{at}.norm.weight"), &[w])? })
    }
    fn blocks(&self) -> Vec<Block<'_>> {
        self.blocks.iter().map(|b| Block { norm: &b.norm, attention: b.attention.each_ref(), mlp_norm: &b.mlp_norm, mlp: b.mlp.each_ref() }).collect()
    }
    fn mats(&self) -> impl Iterator<Item = &FileMat> { self.blocks.iter().flat_map(|b| b.attention.iter().chain(&b.mlp)) }
}

/// What the two transformers remember of a voice: keys and values for every block, `[rows, kv_heads * dh]`.
struct Voice { name: String, rows: usize, base: Vec<[Vec<f32>; 2]>, after: Vec<[Vec<f32>; 2]>, like: Vec<f32> }

struct Mats {
    /// Of the flow: a patch in, the patch before it in, a velocity out; the time and the width of a step.
    flow_in: FileMat, flow_before: FileMat, flow_out: FileMat, time: [FileMat; 2], width: [FileMat; 2],
    /// Where the two transformers stand, for the flow.
    stand: [FileMat; 2],
    patch_in: FileMat, heard: FileMat, levels: [FileMat; 2], fuse: FileMat, stop: [FileMat; 2],
}

/// The flow's steps for one count of them.
struct Pace { steps: usize, first: usize, times: Buffer, by: Vec<Buffer> }

pub struct Caramel2 {
    pub cfg: Cfg,
    ctx: Arc<Context>,
    shop: Shop,
    words: text::Words,
    embed: (Arc<FileMap>, u64),
    base: Stack, after: Stack, reader: Stack, flow: Stack,
    m: Mats,
    /// The row in front of a patch that comes out as what was heard of it.
    ear: Buffer,
    /// Turns by place in a speech, and in a patch.
    far: Buffer, near: Buffer,
    voices: Vec<Voice>,
    vocoder: vocoder::Vocoder,
    paces: RefCell<HashMap<usize, Rc<Pace>>>,
}

pub struct Ask<'a> { pub text: &'a str, pub voice: &'a str, pub tone: &'a str, pub seed: u64, pub steps: usize, pub best_of: usize }

pub struct Said {
    pub sound: Vec<f32>,
    /// The model came to an end by itself. If not, the speech was cut at the length its text may have.
    pub ended: bool,
    pub patches: usize,
    /// Which seed after the one asked for was kept.
    pub take: usize,
}

/// What [`Caramel2::trace`] saw, each stage `[rows, ...]` flat.
#[derive(Default)]
pub struct Trace {
    pub ids: Vec<u32>, pub text: Vec<f32>, pub text_res: Vec<f32>, pub times: Vec<f32>, pub noise: Vec<f32>, pub lm: Vec<f32>, pub res: Vec<f32>, pub stop: Vec<f32>,
    pub vel: Vec<f32>, pub patch: Vec<f32>, pub heard: Vec<f32>, pub wave: Vec<f32>, pub stream: Vec<f32>, pub master: Vec<f32>, pub ended: bool,
}

/// When each of several takes is over.
struct Ends { most: usize, room: usize, at: Vec<Option<usize>> }
impl Ends {
    fn new(takes: usize, room: usize) -> Ends { Ends { most: room, room, at: vec![None; takes] } }
    /// After patch `i`, with what the model said of it: whether to go on.
    fn on(&mut self, i: usize, said: &[bool]) -> bool {
        for (at, s) in self.at.iter_mut().zip(said) { if at.is_none() && i > 2 && *s { *at = Some(i + 1); } }
        let mut over: Vec<usize> = self.at.iter().flatten().copied().collect();
        let n = over.len();
        if n == self.at.len() { return false; }
        if n >= self.at.len().div_ceil(2) {
            over.sort();
            self.most = self.room.min(((over[(n - 1) / 2] + over[n / 2]) as f64 / 2.0 * 1.35) as usize + 4);
        }
        i + 1 < self.most
    }
}

/// The times of a flow's steps, its first step (what comes before is left out) and a guidance for each.
fn pace(steps: usize) -> (Vec<f32>, usize, Vec<f32>) {
    let t = (0..=steps).map(|i| { let t = (1.0 - i as f64 / steps as f64) as f32; t + ((std::f32::consts::FRAC_PI_2 * t).cos() - 1.0 + t) }).collect();
    let first = (((steps + 1) as f64 * 0.04) as usize).max(1);
    let last = steps.saturating_sub(first + 1).max(1) as f64;
    let w = (0..steps).map(|i| if i < first { 0.0 } else { (GUIDE.0 + (GUIDE.1 - GUIDE.0) * (1.0 - (std::f64::consts::PI * (i - first) as f64 / last).cos()) / 2.0) as f32 }).collect();
    (t, first, w)
}

/// A time as sines and cosines of it.
fn waves(t: f32, width: usize) -> Vec<f32> {
    let half = width / 2;
    let slow = (-(10000f64.ln() / (half - 1) as f64)) as f32;
    let at: Vec<f32> = (0..half).map(|i| (1000.0 * t as f64) as f32 * (i as f32 * slow).exp()).collect();
    at.iter().map(|a| a.sin()).chain(at.iter().map(|a| a.cos())).collect()
}

fn floats(b: &[u8]) -> impl Iterator<Item = f32> { b.as_chunks::<2>().0.iter().map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16)) }
fn go(ctx: &Context, ops: &[Op]) { for o in ops { o.go(ctx); } }

/// A text taken in, and all that a patch reads and writes, for `takes` speeches side by side.
struct Speech {
    takes: usize, prefix: usize, room: usize, ids: Vec<u32>,
    clock: Buffer, noise: Vec<Vec<f32>>, pace: Rc<Pace>,
    /// Where the two transformers stand; the patch being made; what each of the text's rows came to in either.
    lm: Buffer, res: Buffer, x: Buffer, text: [Buffer; 2],
    velocity: Buffer, heard: Buffer, stop: Buffer,
    /// Before the flow; a step of it, of which the second and the last part are the step's own; after it.
    before: Vec<Op>, lift: Op, lay: Vec<Op>, body: Vec<Op>, along: Vec<Op>, after: Vec<Op>,
}

impl Caramel2 {
    pub fn open(ctx: &Arc<Context>, dir: &Path) -> Result<Caramel2, String> {
        let json = |n: &str| -> Result<Value, String> { serde_json::from_slice(&std::fs::read(dir.join(n)).map_err(|e| format!("{n}: {e}"))?).map_err(|e| format!("{n}: {e}")) };
        let c = Cfg::read(&json("config.json")?)?;
        let words = text::Words::read(&json("tokenizer.json")?, c.vocab)?;
        let f = Folder { ctx: ctx.clone(), st: SafeTensors::open(dir)? };
        let ([w, ff, layers], lw) = (c.small, c.width);
        let m = |n: &str, rows: usize, cols: usize| f.mat(n, rows, cols, true);
        let e = "feat_decoder.estimator";
        let mats = Mats {
            flow_in: m(&format!("{e}.in_proj"), w, WIDTH)?, flow_before: m(&format!("{e}.cond_proj"), w, WIDTH)?, flow_out: m(&format!("{e}.out_proj"), WIDTH, w)?,
            time: [m(&format!("{e}.time_mlp.linear_1"), w, w)?, m(&format!("{e}.time_mlp.linear_2"), w, w)?],
            width: [m(&format!("{e}.delta_time_mlp.linear_1"), w, w)?, m(&format!("{e}.delta_time_mlp.linear_2"), w, w)?],
            stand: [m("lm_to_dit_proj", w, lw)?, m("res_to_dit_proj", w, lw)?],
            patch_in: m("feat_encoder.in_proj", w, WIDTH)?, heard: m("enc_to_lm_proj", lw, w)?,
            levels: [m("fsq_layer.in_proj", c.levels_width, lw)?, m("fsq_layer.out_proj", lw, c.levels_width)?],
            fuse: m("fusion_concat_proj", lw, 2 * lw)?, stop: [m("stop_proj", lw, lw)?, f.mat("stop_head", 2, lw, false)?],
        };
        let embed = "base_lm.embed_tokens.weight";
        let (map, at, len) = f.place(embed)?;
        if f.st.info(embed).is_none_or(|i| i.dtype != "BF16") || len != c.vocab * lw * 2 { return Err(format!("{embed} is not BF16 [{}, {lw}]", c.vocab)); }
        let mut names: Vec<String> = f.st.names().filter_map(|n| n.strip_suffix(".bk").map(String::from)).collect();
        names.sort();
        if names.is_empty() { return Err("the folder has no voices (voices.safetensors)".into()); }
        let kv = c.kv_heads * c.dh;
        let voices = names.into_iter().map(|name| {
            let rows = f.st.info(&format!("{name}.bk")).and_then(|i| i.shape.get(3).copied()).ok_or_else(|| format!("voice {name}: no keys"))?;
            // By head and then by row in the file; by row here.
            let part = |n: &str, layers: usize| -> Result<Vec<Vec<f32>>, String> {
                let v = f.floats(&format!("{name}.{n}"), layers * rows * kv)?;
                Ok(v.chunks(rows * kv).map(|l| (0..rows).flat_map(|r| (0..c.kv_heads).flat_map(move |h| &l[(h * rows + r) * c.dh..][..c.dh])).copied().collect()).collect())
            };
            let both = |k: &str, v: &str, layers: usize| Ok::<_, String>(part(k, layers)?.into_iter().zip(part(v, layers)?).map(|(k, v)| [k, v]).collect());
            Ok(Voice { rows, base: both("bk", "bv", c.layers)?, after: both("rk", "rv", c.after)?, like: f.floats(&format!("{name}.vec"), WIDTH)?, name })
        }).collect::<Result<_, String>>()?;
        let slow: Vec<f32> = (0..c.dh / 2).map(|i| (1.0 / c.theta.powf(2.0 * i as f64 / c.dh as f64)) as f32).collect();
        let table = |places: usize| turns(ctx, places, c.dh, |p, i| p as f32 * (1.0 / c.stretch[i]) * slow[i]);
        Ok(Caramel2 {
            ctx: ctx.clone(), shop: Shop::new(ctx), words, embed: (map, at), m: mats, voices, far: table(c.places), near: table(SEEN), paces: Default::default(),
            base: Stack::open(&f, "base_lm", c.layers, c.heads(lw), c.ff)?, after: Stack::open(&f, "residual_lm", c.after, c.heads(lw), c.ff)?,
            reader: Stack::open(&f, "feat_encoder.encoder", layers, c.heads(w), ff)?, flow: Stack::open(&f, &format!("{e}.decoder"), layers, c.heads(w), ff)?,
            ear: weights(ctx, &f.floats("feat_encoder.special_token", w)?), vocoder: vocoder::Vocoder::open(&f, WIDTH, &c.rates)?, cfg: c,
        })
    }

    pub fn voices(&self) -> Vec<&str> { self.voices.iter().map(|v| &v.name[..]).collect() }

    /// Bytes held beside the matrices, bytes of the matrices, and whether those are the file's own pages.
    pub fn weights(&self) -> (u64, u64, bool) {
        let m = &self.m;
        let all: Vec<&FileMat> = [&self.base, &self.after, &self.reader, &self.flow].into_iter().flat_map(Stack::mats)
            .chain([&m.flow_in, &m.flow_before, &m.flow_out, &m.patch_in, &m.heard, &m.fuse]).chain(m.time.iter().chain(&m.width).chain(&m.stand).chain(&m.levels).chain(&m.stop)).collect();
        (all.iter().map(|m| m.side_bytes()).sum::<u64>() + self.vocoder.bytes() as u64, all.iter().map(|m| m.file_bytes() as u64).sum(), all.iter().all(|m| m.in_place()))
    }

    /// The ids of a text as it is spoken in a tone, and how many patches it may take.
    fn ids(&self, ask: &Ask, voice: &Voice) -> Result<(Vec<u32>, usize), String> {
        let (_, how) = TONES.iter().find(|t| t.0 == ask.tone).ok_or_else(|| format!("tone {:?}: this model has {}", ask.tone, TONES.map(|t| t.0).join(", ")))?;
        if ask.text.trim().is_empty() { return Err("there is no text to speak".into()); }
        let ids = self.words.spoken(&if how.is_empty() { ask.text.to_string() } else { format!("({how}){}", ask.text) })?;
        let (n, most) = (ids.len(), self.cfg.places - voice.rows - 2);
        if n > most { return Err(format!("the text is {n} tokens long, and this model reads at most {most}; send it in parts")); }
        Ok((ids, (6 * (n - 1) + 10).min(4096).min(self.cfg.places - voice.rows - n - 1)))
    }

    fn pace(&self, steps: usize) -> Rc<Pace> {
        if let Some(p) = self.paces.borrow().get(&steps) { return p.clone(); }
        let (c, s, w) = (&*self.ctx, &self.shop, self.cfg.small[0]);
        let (t, first, guide) = pace(steps);
        let x: Vec<f32> = t[..steps].iter().flat_map(|t| waves(*t, w)).collect();
        let [a, a1, a2, each, times] = [(); 5].map(|_| rows_of(c, steps, w));
        let [b, b1, b2, b3] = [(); 4].map(|_| rows_of(c, 1, w));
        upload(c, &a, 0, &x);
        upload(c, &b, 0, &waves(0.0, w));
        batch(&self.ctx, || go(c, &[
            s.product(&self.m.time[0], &a, steps, Then::Nothing, &a1), s.each(Each::Silu, &a1, steps * w, &a2),
            s.product(&self.m.width[0], &b, 1, Then::Nothing, &b1), s.each(Each::Silu, &b1, w, &b2), s.product(&self.m.width[1], &b2, 1, Then::Nothing, &b3),
            s.gather(&[&b3], &vec![Some((0, 0)); steps], w, &each), s.product(&self.m.time[1], &a2, steps, Then::AddTo(&each), &times),
        ]));
        let by = (0..steps).map(|i| uniform(c, &[(t[i] - t[i + 1]).to_bits(), guide[i].to_bits(), 0, 0])).collect();
        let p = Rc::new(Pace { steps, first, times, by });
        self.paces.borrow_mut().insert(steps, p.clone());
        p
    }

    /// Take a text in, and make everything ready for its patches.
    fn begin(&self, ask: &Ask, takes: usize) -> Result<Speech, String> {
        let voice = self.voices.iter().find(|v| v.name == ask.voice).ok_or_else(|| format!("voice {:?}: this model has {}", ask.voice, self.voices().join(" and ")))?;
        let (ids, room) = self.ids(ask, voice)?;
        let (c, s, m, w, sw) = (&*self.ctx, &self.shop, &self.m, self.cfg.width, self.cfg.small[0]);
        let (past, n) = (voice.rows, ids.len());
        let places = past + n + room;
        let pace = self.pace(ask.steps);
        let clock = uniform(c, &[past as u32, 0, 0, 0]);
        let memory = |stack: &Stack, voice: &[[Vec<f32>; 2]]| -> Vec<Memory> {
            voice.iter().map(|[k, v]| {
                let m = Memory::new(c, &stack.z, takes, places);
                let copy = places * k.len() / past;
                for t in 0..takes { upload(c, &m.keys, t * copy, k); upload(c, &m.values, t * copy, v); }
                m
            }).collect()
        };
        let (base, after) = (memory(&self.base, &voice.base), memory(&self.after, &voice.after));
        let behind = |memory, turns| Sight::Behind { memory, room: places, copies: takes, clock: &clock, turns };
        let whole = |rows: usize| (0, 1, rows);
        let [lm, res] = [(); 2].map(|_| rows_of(c, takes, w));

        // The text: one sequence, remembered for every take.
        let [t0, t1, r0, r1, seen, fused] = [(); 6].map(|_| rows_of(c, n, w));
        let two = rows_of(c, n, 2 * w);
        let row = |id: u32| floats(self.embed.0.bytes(self.embed.1 + id as u64 * 2 * w as u64, 2 * w));
        upload(c, &t0, 0, &ids.iter().flat_map(|i| row(*i)).collect::<Vec<_>>());
        let (first, _) = s.blocks(&self.base.z, &self.base.blocks(), behind(&base, Some(&self.far)), (1, n), [&t0, &t1]);
        let between = [
            s.norm(&t0, whole(n), &self.base.norm, self.base.z.eps, &seen),
            s.gather(&[&seen], &(0..n).flat_map(|r| [Some((0, r)), None]).collect::<Vec<_>>(), w, &two), s.product(&m.fuse, &two, n, Then::Nothing, &r0),
        ];
        let (second, _) = s.blocks(&self.after.z, &self.after.blocks(), behind(&after, None), (1, n), [&r0, &r1]);
        let last = vec![Some((0, n - 1)); takes];
        let end = [s.norm(&r0, whole(n), &self.after.norm, self.after.z.eps, &fused), s.gather(&[&seen], &last, w, &lm), s.gather(&[&fused], &last, w, &res)];
        batch(&self.ctx, || {
            for ops in first.chunks(10) { go(c, ops); breathe(c); }
            go(c, &between);
            for ops in second.chunks(10) { go(c, ops); breathe(c); }
            go(c, &end);
        });

        // A patch. The rows of a take lie together, and in the flow the takes that are told nothing behind those that are.
        let [x, prior] = [(); 2].map(|_| rows_of(c, takes * ROWS, WIDTH));
        let [stand, stand_after] = [(); 2].map(|_| rows_of(c, takes, sw));
        let [cond, lifted, tail_in] = [(); 3].map(|_| rows_of(c, takes * ROWS, sw));
        let f = 2 * takes * SEEN;
        let [f0, f1, fout] = [(); 3].map(|_| rows_of(c, f, sw));
        let velocity = rows_of(c, f, WIDTH);
        let z = &self.flow.z;
        let before = vec![s.product(&m.stand[0], &lm, takes, Then::Nothing, &stand), s.product(&m.stand[1], &res, takes, Then::Nothing, &stand_after),
                          s.product(&m.flow_before, &prior, takes * ROWS, Then::Nothing, &cond)];
        let lift = s.product(&m.flow_in, &x, takes * ROWS, Then::Nothing, &lifted);
        let lay = |step: usize| {
            let rows = |of: usize, t: usize| (0..ROWS).map(move |r| Some((of, t * ROWS + r)));
            let picks: Vec<_> = (0..2 * takes).flat_map(|i| {
                let t = i % takes;
                let told = |of: usize| (i < takes).then_some((of, t));
                [told(0), told(1), Some((2, step))].into_iter().chain(rows(3, t)).chain(rows(4, t))
            }).collect();
            s.gather(&[&stand, &stand_after, &pace.times, &cond, &lifted], &picks, sw, &f0)
        };
        let steps = pace.first..pace.steps;
        let lay = steps.clone().map(lay).collect();
        let (mut body, _) = s.blocks(z, &self.flow.blocks(), Sight::Within { turns: &self.near }, (2 * takes, SEEN), [&f0, &f1]);
        body.push(s.norm(&f0, whole(f), &self.flow.norm, z.eps, &fout));
        body.push(s.product(&m.flow_out, &fout, f, Then::Nothing, &velocity));
        let along = steps.map(|i| s.along(&velocity, &pace.by[i], &x, takes, SEEN, (PATCH, WIDTH))).collect();

        // It is heard, and both transformers take a step.
        let [e0, e1] = [(); 2].map(|_| rows_of(c, takes * (ROWS + 1), sw));
        let ear = rows_of(c, takes, sw);
        let [heard, b0, b1, stands, a0, a1, s1, s2] = [(); 8].map(|_| rows_of(c, takes, w));
        let [l1, l2] = [(); 2].map(|_| rows_of(c, takes, self.cfg.levels_width));
        let (both, stop) = (rows_of(c, takes, 2 * w), rows_of(c, takes, 2));
        let every = |k: usize| (0..takes * k).map(|r| Some((0, r))).collect::<Vec<_>>();
        let mut after_ops = vec![s.gather(&[&x], &every(ROWS), WIDTH, &prior), s.product(&m.patch_in, &x, takes * ROWS, Then::Nothing, &tail_in),
            s.gather(&[&self.ear, &tail_in], &(0..takes).flat_map(|t| std::iter::once(Some((0, 0))).chain((0..ROWS).map(move |r| Some((1, t * ROWS + r))))).collect::<Vec<_>>(), sw, &e0)];
        after_ops.extend(s.blocks(&self.reader.z, &self.reader.blocks(), Sight::Within { turns: &self.near }, (takes, ROWS + 1), [&e0, &e1]).0);
        after_ops.extend([s.norm(&e0, (0, ROWS + 1, takes), &self.reader.norm, z.eps, &ear), s.product(&m.heard, &ear, takes, Then::Nothing, &heard), s.gather(&[&heard], &every(1), w, &b0)]);
        after_ops.extend(s.blocks(&self.base.z, &self.base.blocks(), behind(&base, Some(&self.far)), (takes, 1), [&b0, &b1]).0);
        after_ops.extend([
            s.norm(&b0, whole(takes), &self.base.norm, self.base.z.eps, &stands), s.product(&m.levels[0], &stands, takes, Then::Nothing, &l1),
            s.each(Each::Levels(self.cfg.levels as u32), &l1, takes * self.cfg.levels_width, &l2), s.product(&m.levels[1], &l2, takes, Then::Nothing, &lm),
            s.gather(&[&lm, &heard], &(0..takes).flat_map(|t| [Some((0, t)), Some((1, t))]).collect::<Vec<_>>(), w, &both), s.product(&m.fuse, &both, takes, Then::Nothing, &a0),
        ]);
        after_ops.extend(s.blocks(&self.after.z, &self.after.blocks(), behind(&after, None), (takes, 1), [&a0, &a1]).0);
        after_ops.extend([s.norm(&a0, whole(takes), &self.after.norm, self.after.z.eps, &res),
            s.product(&m.stop[0], &lm, takes, Then::Nothing, &s1), s.each(Each::Silu, &s1, takes * w, &s2), s.product(&m.stop[1], &s2, takes, Then::Nothing, &stop)]);

        // The makers' `random.seed(s)`, and the first draw after it.
        let noise = (0..takes as u64).map(|t| mlx_random::normal_bf16(mlx_random::split(mlx_random::key(ask.seed.wrapping_add(t)))[1], room * PATCH)).collect();
        Ok(Speech { takes, prefix: past + n, room, ids, clock, noise, pace, lm, res, x, text: [seen, fused], velocity, heard, stop, before, lift, lay, body, along, after: after_ops })
    }

    /// What patch `i` starts from. Whatever came before it must have been handed to the device.
    fn set(&self, s: &Speech, i: usize) {
        set_uniform(&self.ctx, &s.clock, &[(s.prefix + i) as u32, 0, 0, 0]);
        upload(&self.ctx, &s.x, 0, &s.noise.iter().flat_map(|n| &n[i * PATCH..][..PATCH]).copied().collect::<Vec<_>>());
    }
    fn flow_step(&self, s: &Speech, j: usize) { s.lift.go(&self.ctx); s.lay[j].go(&self.ctx); go(&self.ctx, &s.body); s.along[j].go(&self.ctx); }

    /// Make every take to its end. `each` is given the patches one after another, `[takes, 256]` at a time, and may end it
    /// by `false`. From patch `ahead` on the device is given the next patch while the last one is on its way, which is
    /// known never to be one too many: whether a patch is the last is said by the one before it.
    fn run(&self, s: &Speech, ahead: usize, each: &mut dyn FnMut(&[f32]) -> bool) -> Vec<Option<usize>> {
        let n = s.takes * PATCH;
        let looks = [(); 2].map(|_| Look::new(&self.ctx, n + 2 * s.takes));
        let mut ends = Ends::new(s.takes, s.room);
        // For every patch, whether it is each take's last, as far as is known.
        let (mut last, mut wanted) = (vec![vec![false; s.takes]], true);
        let mut take = |last: &mut Vec<Vec<bool>>, wanted: &mut bool| {
            let v = looks[(last.len() - 1) % 2].read(&self.ctx);
            last.push(v[n..].chunks(2).map(|p| p[1] > p[0]).collect());
            *wanted = *wanted && each(&v[..n]);
        };
        for i in 0.. {
            self.set(s, i);
            batch(&self.ctx, || {
                go(&self.ctx, &s.before);
                for j in 0..s.lay.len() { self.flow_step(s, j); breathe(&self.ctx); }
                go(&self.ctx, &s.after);
            });
            looks[i % 2].send(&self.ctx, &[(&s.x, n), (&s.stop, 2 * s.takes)]);
            let read = if i >= ahead { i } else { i + 1 };
            while last.len() <= read { take(&mut last, &mut wanted); }
            if !wanted || !ends.on(i, &last[i]) {
                while last.len() <= i + 1 { take(&mut last, &mut wanted); }
                break;
            }
        }
        ends.at
    }

    /// Have the kernels built, so that the first person does not wait for them.
    pub fn warm(&self) -> Result<(), String> {
        for takes in [1, MOST_TAKES] {
            let s = self.begin(&Ask { text: "Hello.", voice: self.voices()[0], tone: "normal", seed: SEED, steps: STEPS_LIVE, best_of: takes }, takes)?;
            self.run(&s, 0, &mut |p| { self.vocoder.go_on(p, &mut self.vocoder.start()); false });
        }
        Ok(())
    }

    fn check(&self, ask: &Ask) -> Result<(), String> {
        if !(2..=100).contains(&ask.steps) { return Err(format!("steps {}: 2 to 100", ask.steps)); }
        if !(1..=MOST_TAKES).contains(&ask.best_of) { return Err(format!("best_of {}: 1 to {MOST_TAKES}", ask.best_of)); }
        Ok(())
    }

    /// A finished speech.
    pub fn say(&self, ask: &Ask) -> Result<Said, String> {
        self.check(ask)?;
        let s = self.begin(ask, ask.best_of)?;
        let mut patches = vec![Vec::new(); s.takes];
        let ends = self.run(&s, 0, &mut |p| { for (to, p) in patches.iter_mut().zip(p.chunks(PATCH)) { to.extend_from_slice(p); } true });
        let mut takes: Vec<Take> = patches.into_iter().zip(ends).map(|(mut p, end)| {
            p.truncate(end.map_or(p.len(), |e| e * PATCH));
            Take { sound: self.vocoder.go_on(&p, &mut self.vocoder.start()), patches: p, ended: end.is_some() }
        }).collect();
        let voice = self.voices.iter().find(|v| v.name == ask.voice).expect("it has just spoken");
        let best = sound::choose(&takes, &voice.like, WIDTH, self.cfg.rate);
        let t = takes.swap_remove(best);
        Ok(Said { sound: sound::master(&t.sound, self.cfg.rate), ended: t.ended, patches: t.patches.len() / PATCH, take: best })
    }

    /// A speech handed on while it is made, 0.32 s at a time, until it is over or `heard` says `false`: one take, as it comes.
    pub fn stream(&self, ask: &Ask, heard: &mut dyn FnMut(&[f32]) -> bool) -> Result<bool, String> {
        self.check(ask)?;
        let s = self.begin(ask, 1)?;
        let (mut past, mut open) = (self.vocoder.start(), Vec::new());
        let ends = self.run(&s, LIVE, &mut |p| {
            open.extend_from_slice(p);
            open.len() < LIVE * PATCH || heard(&self.vocoder.go_on(&std::mem::take(&mut open), &mut past))
        });
        if !open.is_empty() { heard(&self.vocoder.go_on(&open, &mut past)); }
        Ok(ends[0].is_some())
    }

    /// One take with everything on the way read back. With `given` noise and patches (`[n, 256]` each) every patch starts
    /// from that noise, and what follows it from that patch, whatever came out here: so that an error is one stage's own.
    pub fn trace(&self, ask: &Ask, given: Option<(&[f32], &[f32])>) -> Result<Trace, String> {
        self.check(ask)?;
        let mut s = self.begin(ask, 1)?;
        let (c, w, n) = (&*self.ctx, self.cfg.width, s.ids.len());
        let mut t = Trace { ids: s.ids.clone(), text: read(c, &s.text[0], n * w), text_res: read(c, &s.text[1], n * w), times: read(c, &s.pace.times, s.pace.steps * self.cfg.small[0]), ..Default::default() };
        let count = given.map_or(s.room, |g| (g.0.len() / PATCH).min(s.room));
        if let Some((noise, _)) = given { s.noise[0] = noise.to_vec(); }
        let mut stop = vec![0.0; 2];
        for i in 0..count {
            self.set(&s, i);
            t.noise.extend_from_slice(&s.noise[0][i * PATCH..][..PATCH]);
            t.lm.extend(read(c, &s.lm, w));
            t.res.extend(read(c, &s.res, w));
            t.stop.extend(&stop);
            batch(&self.ctx, || go(c, &s.before));
            for j in 0..s.lay.len() {
                batch(&self.ctx, || self.flow_step(&s, j));
                let v = read(c, &s.velocity, 2 * SEEN * WIDTH);
                for half in v.chunks(SEEN * WIDTH) { t.vel.extend_from_slice(&half[(SEEN - ROWS) * WIDTH..]); }
            }
            t.patch.extend(read(c, &s.x, PATCH));
            if let Some((_, p)) = given { upload(c, &s.x, 0, &p[i * PATCH..][..PATCH]); }
            batch(&self.ctx, || go(c, &s.after));
            t.heard.extend(read(c, &s.heard, w));
            let over = i > 2 && stop[1] > stop[0];
            stop = read(c, &s.stop, 2);
            if given.is_none() && over { t.ended = true; break; }
        }
        let p = given.map_or(&t.patch[..], |g| g.1);
        t.wave = self.vocoder.go_on(p, &mut self.vocoder.start());
        let mut past = self.vocoder.start();
        t.stream = p.chunks(LIVE * PATCH).flat_map(|p| self.vocoder.go_on(p, &mut past)).collect();
        t.master = sound::master(&t.wave, self.cfg.rate);
        Ok(t)
    }
    /// The ids of a text as it stands, for the comparison.
    pub fn read(&self, text: &str) -> Result<Vec<u32>, String> { self.words.spoken(text) }
}
