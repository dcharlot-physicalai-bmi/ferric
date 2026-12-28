//! **Images in chat requests** — on the vision-language models whose image path is verified against
//! their authors, served from the authors' own checkpoint directory.
//!
//! Parity gap S18 (images over the API). The towers existed and were verified — Qwen2.5-VL on
//! MiMo-Embodied-7B from image file to logits and a 64-token greedy continuation
//! (`scripts/vl_conformance.sh`), Qwen3-VL from image file to final hidden state (`qwen3vl_e2e`) — but only
//! examples could reach them. `ferric-serve <checkpoint-dir>` (or a request naming `owner/repo` in the
//! Hugging Face cache) now serves such a model, and an image in a chat request goes through the same calls
//! those checks run:
//!
//! ```text
//! bytes (data: URL / base64) → images::decode (PIL-equivalent) → qwen3vl_image::preprocess (the authors'
//! resize and patching) → tower.encode_patches → splice into the prompt at its <|image_pad|> run →
//! forward_embeds_mm with the authors' 3-D mRoPE positions (qwen3vl_rope::rope_index) → decode steps at
//! position index + delta (NOT the cache index — see `decode`).
//! ```
//!
//! The prompt comes from the checkpoint's OWN `chat_template.json` / `tokenizer_config.json` and
//! `tokenizer.json`, not from a GGUF copy of them.
//!
//! ⛔ An image travels in the request's `GenOpts`, never in state on the `Engine`: two images of the same
//! size give IDENTICAL token ids (the same run of `<|image_pad|>`), so anything keyed on ids — the prefix
//! cache above all — could answer one request about another request's picture. Image prompts are never
//! seeded from, or offered to, the prefix cache, and never batched.
//!
//! **`--mmproj <file>`** (or `FERRIC_MMPROJ`) is the other way in, for two families whose text model is a
//! GGUF and whose tower is a second GGUF, the projector; the projector's type says which family it is.
//!
//! **Qwen4** (`qwen4exp`). The projector is Qwen3-VL's tower without deepstack,
//! so decoding, planning and patching are the same calls; `qwen4exp::Cache` keeps where the picture lies,
//! so the decode steps after it are the text path's own (`vision_feed_qwen4`). What was compared with
//! what is in the registry note for `qwen4exp` and `scripts/qwen4exp_mm_vs_reference.sh`.
//!
//! **Inkling 2** (`inkling2_loop`). A tower of its own (`inkling2_vision`); the template places one
//! `<|unused_200054|>` per image, that token becomes the tower's rows, and positions are plain (one per
//! row), so the decode steps after it are the text path's own (`vision_prefill_inkling`). Compared with
//! llama.cpp, not the authors' code: the registry note for `inkling2_loop` and
//! `scripts/inkling2_vision_vs_reference.sh`.
//!
//! Qwen4 and Inkling 2 take as many images as the context holds, wherever they stand in the conversation.
//! Limits, refused by name: one image per request on a checkpoint directory (Qwen3-VL's deepstack features land
//! at one image's rows), no video, no remote URLs (the server does not fetch: send a `data:` URL).
use crate::{byte_decoder, genopts, images, ollama, template, Engine, Model, Shared};
use ferric_llama::qwen3::{Cache, Qwen3};
use ferric_llama::inkling2_vision;
use ferric_llama::qwen3vl_image::{preprocess, PreprocCfg, KEYS_DEFAULT};
use ferric_tensor::Tensor;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// The checkpoint `model_type`s whose image path is verified here.
pub(crate) const VL_TYPES: &[&str] = &["qwen2_5_vl", "qwen3_vl"];

pub(crate) enum Tower {
    Qwen25(ferric_llama::qwen25vl_vision::VisionTower),
    Qwen3(ferric_llama::qwen3vl_vision::VisionTower),
}

/// A vision tower and what feeding it needs.
pub(crate) struct Vision {
    kind: Kind,
    /// The one token the chat template writes per image.
    img_tok: u32,
}

enum Kind {
    Qwen { tower: Box<Tower>, pcfg: PreprocCfg },
    Inkling(Box<inkling2_vision::VisionTower>),
}

/// One request's images in the order of its prompt, decoded and planned: what the prefill splices in.
pub(crate) type MmInput = Vec<Placed>;

#[derive(Debug)]
pub(crate) struct Placed {
    pic: Picture,
    /// Where its run of image tokens starts in the prompt, and how long it is.
    start: usize,
    n: usize,
}

#[derive(Debug)]
enum Picture {
    /// Qwen's flattened patch rows and their grid.
    Patches { px: Vec<f32>, gh: usize, gw: usize },
    /// Inkling's prepared pixels.
    Pixels(inkling2_vision::Pixels),
}

/// A prompt by which a conversation with pictures is known again. The ids at a picture's place are the same for every
/// picture of its size, so they are changed for ones made from what it shows, which no token has.
pub(crate) fn known_by(ids: &[u32], mm: &MmInput) -> Vec<u32> {
    let mut ids = ids.to_vec();
    for p in mm { mark(&mut ids[p.start..p.start + p.n], p.pic.seen()); }
    ids
}

fn mark(place: &mut [u32], seen: u64) {
    for (i, id) in place.iter_mut().enumerate() { *id = 1 << 31 | (seen >> (31 * (i % 2))) as u32; }
}

impl Picture {
    /// A number for what it shows.
    fn seen(&self) -> u64 {
        use std::hash::{DefaultHasher, Hasher};
        let mut h = DefaultHasher::new();
        let mut take = |px: &[f32]| for v in px { h.write_u32(v.to_bits()); };
        match self {
            Picture::Patches { px, gh, gw } => { take(px); h.write_usize(*gh); h.write_usize(*gw); }
            Picture::Pixels(p) => { take(&p.px); h.write_usize(p.h); h.write_usize(p.w); }
        }
        h.finish()
    }
}

/// The projector types of `--mmproj`'s file that are read here.
const QWEN4_PROJECTOR: &str = "qwen3vl_merger";
const INKLING_PROJECTOR: &str = "inkling2v";
const QWEN_IMAGE: &str = "<|image_pad|>";
/// The image placeholder in Inkling 2's chat template.
const INKLING_IMAGE: &str = "<|unused_200054|>";

fn projector_type(g: &ferric_gguf::GgufFile) -> Option<&str> {
    match g.metadata.get("clip.projector_type").or_else(|| g.metadata.get("clip.vision.projector_type")) {
        Some(ferric_gguf::Meta::Str(t)) => Some(t),
        _ => None,
    }
}

/// `--mmproj <file>`: refuse at startup what cannot be served, rather than answer about no image later.
pub(crate) fn check_mmproj(path: &str) -> Result<(), String> {
    let g = ferric_gguf::GgufFile::open(path).map_err(|e| format!("--mmproj {path}: {e}"))?;
    match projector_type(&g) {
        Some(QWEN4_PROJECTOR | INKLING_PROJECTOR) => Ok(()),
        Some(t) => Err(format!("--mmproj {path}: a projector of type {t:?}; {QWEN4_PROJECTOR:?} (Qwen4) and {INKLING_PROJECTOR:?} (Inkling 2) are read from a file")),
        None => Err(format!("--mmproj {path}: not a vision projector (no clip.projector_type)")),
    }
}

/// The projector `--mmproj` / `FERRIC_MMPROJ` names, for a text model it belongs to. `Ok(None)`: none is
/// named, or this is another family (served without images). One made for another width is an error.
pub(crate) fn projector(ctx: &Arc<ferric_core::Context>, model: &Model, vocab: &HashMap<String, u32>) -> Result<Option<Vision>, String> {
    let Some(path) = std::env::var("FERRIC_MMPROJ").ok().filter(|p| !p.is_empty()) else { return Ok(None) };
    let g = ferric_gguf::GgufFile::open(&path).map_err(|e| format!("{path}: {e}"))?;
    let (kind, width, d, image) = match (model, projector_type(&g)) {
        (Model::Qwen4(m), Some(QWEN4_PROJECTOR)) => {
            let tower = ferric_llama::qwen3vl_vision::VisionTower::load_gguf(ctx, &g).map_err(|e| format!("{path}: {e}"))?;
            if m.cfg.rope_sections.is_none() { return Err("this model file has no rope.dimension_sections, so an image has no positions in it".into()); }
            let width = tower.cfg.out_hidden;
            (Kind::Qwen { tower: Box::new(Tower::Qwen3(tower)), pcfg: PreprocCfg::from_gguf(&g.metadata)? }, width, m.cfg.d, QWEN_IMAGE)
        }
        (Model::Inkling2(m, _), Some(INKLING_PROJECTOR)) => {
            let tower = inkling2_vision::VisionTower::load(ctx, &path)?;
            let width = tower.cfg.proj_dim;
            (Kind::Inkling(Box::new(tower)), width, m.cfg.d, INKLING_IMAGE)
        }
        _ => {
            if !ferric_tensor::survey::on() { eprintln!("ferric-serve: the projector {path} is not this model's; it is served without images"); }
            return Ok(None);
        }
    };
    if width != d { return Err(format!("{path}: made for a text model of width {width}, this one is {d}")); }
    let img_tok = *vocab.get(image).ok_or_else(|| format!("the vocabulary has no {image} to stand for an image"))?;
    Ok(Some(Vision { kind, img_tok }))
}

/// The words of a model's vocabulary that stand for an image, which is all [`projector`] looks up in it.
pub(crate) fn image_words(g: &ferric_gguf::GgufFile) -> HashMap<String, u32> {
    let Some(ferric_gguf::Meta::Arr(a)) = g.metadata.get("tokenizer.ggml.tokens") else { return HashMap::new() };
    a.iter().enumerate().filter_map(|(i, m)| match m {
        ferric_gguf::Meta::Str(s) if s == QWEN_IMAGE || s == INKLING_IMAGE => Some((s.clone(), i as u32)),
        _ => None,
    }).collect()
}

/// Base64, standard or URL-safe alphabet, whitespace and padding ignored.
fn b64(s: &str) -> Result<Vec<u8>, String> {
    let v = |c: u8| -> Result<u32, String> { Ok(match c {
        b'A'..=b'Z' => c - b'A', b'a'..=b'z' => c - b'a' + 26, b'0'..=b'9' => c - b'0' + 52,
        b'+' | b'-' => 62, b'/' | b'_' => 63, _ => return Err(format!("not base64 (byte {c:#04x})")),
    } as u32) };
    let s: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace() && *c != b'=').collect();
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    for q in s.chunks(4) {
        if q.len() == 1 { return Err("truncated base64".into()); }
        let mut n = 0u32;
        for (i, &c) in q.iter().enumerate() { n |= v(c)? << (18 - 6 * i); }
        out.extend([(n >> 16) as u8, (n >> 8) as u8, n as u8].into_iter().take(q.len() - 1));
    }
    Ok(out)
}

/// An image's bytes from any dialect's spelling of it: OpenAI `image_url` (`{"url": …}` or a bare string),
/// the Responses API's `input_image`, Anthropic's `image` with a base64 `source`, or a bare base64 string
/// (Ollama's `images`). `data:` URLs and base64 only.
fn image_bytes(p: &Value) -> Result<Vec<u8>, String> {
    let url = p["image_url"]["url"].as_str().or_else(|| p["image_url"].as_str()).or_else(|| p.as_str());
    if let Some(u) = url {
        if u.starts_with("http://") || u.starts_with("https://") || u.starts_with("file:") {
            return Err("image URLs are not fetched by this server; send the image inline as a data: URL (base64)".into());
        }
        let data = u.strip_prefix("data:").map(|r| r.split_once(',').map(|(_, d)| d).unwrap_or("")).unwrap_or(u);
        return b64(data);
    }
    match p["source"]["type"].as_str() {
        Some("base64") => b64(p["source"]["data"].as_str().ok_or("an image source has no `data`")?),
        Some(t) => Err(format!("image source of type `{t}`: send base64")),
        None => Err("an image part carries no image (expected image_url.url, a data: URL, or source.data)".into()),
    }
}

fn is_image_part(p: &Value) -> bool { matches!(p["type"].as_str(), Some("image_url" | "input_image" | "image")) }

/// Messages as the template reads them, and the images they carry, in order. Text-only messages are left
/// exactly as the text path leaves them; a message with an image keeps its parts, the image as
/// `{"type": "image"}` — the spelling Qwen's templates test for — and never its bytes.
fn split_images(messages: &[Value]) -> Result<(Vec<Value>, Vec<Vec<u8>>), String> {
    let (mut out, mut imgs) = (Vec::with_capacity(messages.len()), Vec::new());
    for (i, m) in messages.iter().enumerate() {
        let ollama_imgs = m["images"].as_array().filter(|a| !a.is_empty());
        let parts = m["content"].as_array().filter(|a| a.iter().any(is_image_part));
        if ollama_imgs.is_none() && parts.is_none() { out.push(m.clone()); continue; }
        let mut content: Vec<Value> = Vec::new();
        // Ollama's `images` sit beside the text; they go first, as in the authors' examples.
        for b in ollama_imgs.into_iter().flatten() {
            imgs.push(image_bytes(b).map_err(|e| format!("messages[{i}].images: {e}"))?);
            content.push(json!({"type": "image"}));
        }
        match parts {
            Some(ps) => for (k, p) in ps.iter().enumerate() {
                if is_image_part(p) {
                    imgs.push(image_bytes(p).map_err(|e| format!("messages[{i}].content[{k}]: {e}"))?);
                    content.push(json!({"type": "image"}));
                } else {
                    let t = genopts::content_text(&Value::Array(vec![p.clone()])).map_err(|e| format!("messages[{i}].content[{k}]: {e}"))?;
                    content.push(json!({"type": "text", "text": t}));
                }
            },
            None => {
                let t = genopts::content_text(&m["content"]).map_err(|e| format!("messages[{i}]: {e}"))?;
                if !t.is_empty() { content.push(json!({"type": "text", "text": t})); }
            }
        }
        let mut m2 = m.clone();
        if let Some(o) = m2.as_object_mut() { o.remove("images"); }
        m2["content"] = Value::Array(content);
        out.push(m2);
    }
    Ok((out, imgs))
}

impl Vision {
    /// An image as its tower takes it, and how many tokens it will fill.
    fn plan(&self, img: &ferric_tensor::image::Rgb8) -> Result<(Picture, usize), String> {
        Ok(match &self.kind {
            Kind::Qwen { pcfg, .. } => {
                let (px, plan) = preprocess(img, pcfg, KEYS_DEFAULT)?;
                (Picture::Patches { px, gh: plan.grid_h, gw: plan.grid_w }, plan.tokens(pcfg.merge))
            }
            Kind::Inkling(t) => { let p = inkling2_vision::preprocess(img, &t.cfg)?; let n = p.tokens(&t.cfg); (Picture::Pixels(p), n) }
        })
    }
}

/// The prompt with its `k`th image token drawn out to `runs[k]` of them, and where each run starts.
fn with_runs(ids: &[u32], img_tok: u32, runs: &[usize]) -> (Vec<u32>, Vec<usize>) {
    let mut out = Vec::with_capacity(ids.len() + runs.iter().sum::<usize>());
    let mut starts = Vec::with_capacity(runs.len());
    for &id in ids {
        if id == img_tok && let Some(&n) = runs.get(starts.len()) {
            starts.push(out.len());
            out.extend(std::iter::repeat_n(img_tok, n));
        } else { out.push(id); }
    }
    (out, starts)
}

impl Engine {
    /// A chat prompt on a vision model: the template renders one `<|image_pad|>` per image, and each such
    /// token becomes the run of `n` the tower's output fills. `Ok(None)` = the conversation has no image
    /// (then it takes the text path unchanged).
    pub(crate) fn vision_prompt(&self, messages: &[Value], tools: Option<&[Value]>, kwargs: &serde_json::Map<String, Value>)
        -> Result<Option<(Vec<u32>, Arc<MmInput>)>, String>
    {
        let (msgs, imgs) = split_images(messages)?;
        if imgs.is_empty() { return Ok(None); }
        let Some(v) = &self.vision else {
            if matches!(self.model, Model::Qwen4(_) | Model::Inkling2(..)) {
                return Err(format!("{} reads images only with its projector file: start the server with --mmproj <mmproj-*.gguf>", self.name));
            }
            return Err(format!("{} does not read images; serve a vision model ({}) from its checkpoint directory",
                               self.name, VL_TYPES.join(", ")));
        };
        if imgs.len() > 1 && matches!(self.model, Model::Dense(_)) {
            return Err(format!("{} images in this conversation: {} is served with one (the verified path)", imgs.len(), self.name));
        }
        let t = self.chat_template.as_ref().ok_or("this checkpoint has no chat template to place the image")?;
        let msgs: Vec<Value> = msgs.iter().map(crate::prepare_for_template).collect();
        let ids = self.encode_special(&t.render(&msgs, tools, true, kwargs)?);
        let asked = ids.iter().filter(|x| **x == v.img_tok).count();
        if asked != imgs.len() { return Err(format!("the chat template placed {asked} image tokens for {} images", imgs.len())); }
        let mut placed = Vec::with_capacity(imgs.len());
        for (i, b) in imgs.iter().enumerate() {
            let one = images::decode(b).and_then(|img| v.plan(&img));
            placed.push(one.map_err(|e| if imgs.len() > 1 { format!("image {} of {}: {e}", i + 1, imgs.len()) } else { e })?);
        }
        let (out, starts) = with_runs(&ids, v.img_tok, &placed.iter().map(|p| p.1).collect::<Vec<_>>());
        Ok(Some((out, Arc::new(placed.into_iter().zip(starts).map(|((pic, n), start)| Placed { pic, start, n }).collect()))))
    }

    /// The prefill of an image prompt: the tower, the splice, the authors' mRoPE positions. Returns the
    /// last row's logits and `delta`, the offset every later position carries.
    pub(crate) fn vision_prefill(&self, ids: &[u32], mm: &MmInput, cache: &mut Cache) -> Result<(Vec<f32>, i64), String> {
        let (Some(Vision { kind: Kind::Qwen { tower, pcfg }, img_tok }), Model::Dense(m), [Placed { pic: Picture::Patches { px, gh, gw }, start, n }]) =
            (&self.vision, &self.model, &mm[..]) else { return Err("not a vision model with one image".into()) };
        let (gh, gw) = (*gh, *gw);
        let row_w = 3 * pcfg.temporal_patch * pcfg.patch * pcfg.patch;
        let pxt = Tensor::from_vec(&self.ctx, px, &[gh * gw, row_w]);
        let (rows, deep) = match &**tower {
            Tower::Qwen25(t) => (t.encode_patches(&pxt, gh, gw, &mut Vec::new())?, Vec::new()),
            Tower::Qwen3(t) => { let (p, d, _) = t.encode_patches(&pxt, gh, gw)?; (p, d) }
        };
        if rows.shape[0] != *n { return Err(format!("the tower gave {} rows for {n} image tokens", rows.shape[0])); }
        let types: Vec<u8> = ids.iter().map(|&x| (x == *img_tok) as u8).collect();
        let ri = ferric_llama::qwen3vl_rope::rope_index(&types, &[(1, gh, gw)], pcfg.merge)?;
        let mut mrope: Vec<u32> = Vec::with_capacity(4 * ids.len());
        for c in [&ri.t, &ri.h, &ri.w] { mrope.extend(c.iter().map(|&x| x as u32)); }
        mrope.extend(std::iter::repeat_n(0u32, ids.len()));
        let x = m.splice_image_embeds(&m.embed_tokens(ids), *start, &rows);
        let h = m.forward_embeds_mm(&x, cache, &mrope, &deep, *start, &mut Vec::new());
        let last = h.narrow(0, ids.len() - 1, 1).contiguous();
        Ok((pollster::block_on(m.logits_from_normed(&last).to_vec()), ri.delta))
    }

    /// Feeds the part of a Qwen4 prompt that follows what `cache` holds, up to `end`: text as text, and the tower's rows
    /// in place of the tokens of each picture that begins in it. Returns the last row's logits; decoding goes on as
    /// after text. A picture that was fed before is not looked at again.
    pub(crate) fn vision_feed_qwen4(&self, ids: &[u32], mm: &MmInput, end: usize, cache: &mut ferric_llama::qwen4exp::Cache) -> Result<Vec<f32>, String> {
        let (Some(Vision { kind: Kind::Qwen { tower, pcfg }, .. }), Model::Qwen4(m)) = (&self.vision, &self.model) else { return Err("not a vision model".into()) };
        let Tower::Qwen3(t) = &**tower else { return Err("not a Qwen4 projector".into()) };
        let row_w = 3 * pcfg.temporal_patch * pcfg.patch * pcfg.patch;
        // Every token fed is one cell, a picture's too.
        let from = cache.pos;
        let mut seen = Vec::new();
        for p in mm.iter().filter(|p| (from..end).contains(&p.start)) {
            let Picture::Patches { px, gh, gw } = &p.pic else { return Err("not an image for this tower".into()) };
            let (rows, _, _) = t.encode_patches(&Tensor::from_vec(&self.ctx, px, &[gh * gw, row_w]), *gh, *gw)?;
            seen.push((p.start - from, rows, gh / pcfg.merge, gw / pcfg.merge));
        }
        let ids = &ids[from..end];
        if seen.is_empty() { return Ok(pollster::block_on(m.forward_last(ids, cache).to_vec())); }
        let pics: Vec<_> = seen.iter().map(|(start, rows, lines, cols)| ferric_llama::qwen4exp::Picture { start: *start, rows, lines: *lines, cols: *cols }).collect();
        let h = m.forward_pictures(ids, &pics, cache)?;
        Ok(pollster::block_on(m.logits(&h.narrow(0, ids.len() - 1, 1).contiguous()).to_vec()))
    }

    /// The prefill of an image prompt on Inkling 2: the tower's rows in place of the image tokens, every
    /// position its index. Returns the last row's logits; decoding goes on as after text.
    pub(crate) fn vision_prefill_inkling(&self, ids: &[u32], mm: &MmInput, cache: &mut ferric_llama::inkling2::Cache) -> Result<Vec<f32>, String> {
        let (Some(Vision { kind: Kind::Inkling(t), .. }), Model::Inkling2(m, _)) = (&self.vision, &self.model) else { return Err("not a vision model".into()) };
        let mut seen = Vec::with_capacity(mm.len());
        for p in mm {
            let Picture::Pixels(px) = &p.pic else { return Err("not an image for this tower".into()) };
            let rows = t.encode_host(px)?;
            if rows.len() != p.n * m.cfg.d { return Err(format!("the tower gave {} values for {} image tokens", rows.len(), p.n)); }
            seen.push((p.start, rows));
        }
        let h = m.forward_hidden_spliced(ids, &seen.iter().map(|(at, rows)| (*at, &rows[..])).collect::<Vec<_>>(), cache)?;
        Ok(m.head(&h[h.len() - m.cfg.d..]))
    }

    /// One decode step after an image. ⛔ The position is `index + delta`, NOT the cache index: an image
    /// of `n` tokens advances the sequence position by `max(h, w) / merge`, so the text after it sits
    /// behind its index. Rotating by the index is fluent and wrong (vl_ask's `decode_cachepos` control).
    pub(crate) fn vision_decode(&self, tok: u32, pos: i64, cache: &mut Cache) -> Vec<f32> {
        let Model::Dense(m) = &self.model else { unreachable!("vision models are dense") };
        let p = pos as u32;
        let h = m.forward_embeds_mm(&m.embed_tokens(&[tok]), cache, &[p, p, p, 0], &[], 0, &mut Vec::new());
        pollster::block_on(m.logits_from_normed(&h).to_vec())
    }
}

/// Whether a directory is a checkpoint this module serves.
pub(crate) fn vl_model_type(dir: &Path) -> Option<String> {
    let c: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).ok()?).ok()?;
    let t = c["model_type"].as_str()?.to_string();
    VL_TYPES.contains(&t.as_str()).then_some(t)
}

/// The weight files' total size, parameter count and commonest dtype, from the safetensors headers.
pub(crate) fn weights_summary(dir: &Path) -> (u64, u64, String) {
    let (mut bytes, mut params) = (0u64, 0u64);
    let mut by: HashMap<String, u64> = HashMap::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.extension().is_none_or(|x| x != "safetensors") { continue; }
        bytes += std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
        let Ok(mut f) = std::fs::File::open(&p) else { continue };
        use std::io::Read;
        let mut n = [0u8; 8];
        if f.read_exact(&mut n).is_err() { continue; }
        let mut h = vec![0u8; u64::from_le_bytes(n).min(1 << 26) as usize];
        if f.read_exact(&mut h).is_err() { continue; }
        let Ok(Value::Object(hdr)) = serde_json::from_slice::<Value>(&h) else { continue };
        for (k, v) in hdr {
            if k == "__metadata__" { continue; }
            let n: u64 = v["shape"].as_array().map(|s| s.iter().filter_map(|d| d.as_u64()).product()).unwrap_or(0);
            params += n;
            *by.entry(v["dtype"].as_str().unwrap_or("?").to_string()).or_default() += n;
        }
    }
    (bytes, params, by.into_iter().max_by_key(|(_, n)| *n).map(|(t, _)| t).unwrap_or_default())
}

/// What `/api/tags` and `/api/show` say about a checkpoint directory.
pub(crate) fn card(name: &str, dir: &Path) -> Option<ollama::Card> {
    let c: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).ok()?).ok()?;
    let t = c.get("text_config").unwrap_or(&c);
    let (size, params, quant) = weights_summary(dir);
    Some(ollama::Card {
        name: name.to_string(), path: dir.to_string_lossy().into_owned(),
        arch: c["model_type"].as_str().unwrap_or("").to_string(), params, size, quant,
        modified: std::fs::metadata(dir.join("config.json")).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH),
        context: t["max_position_embeddings"].as_u64().or(c["max_position_embeddings"].as_u64()).unwrap_or(4096) as usize,
        embedding: false, template: chat_template_of(dir).unwrap_or_default(),
        dim: t["hidden_size"].as_u64().or(c["hidden_size"].as_u64()).unwrap_or(0) as usize,
    })
}

/// The authors' chat template: `chat_template.json`, else `chat_template.jinja`, else `tokenizer_config.json`.
fn chat_template_of(dir: &Path) -> Option<String> {
    let rd = |f: &str| std::fs::read(dir.join(f)).ok();
    if let Some(v) = rd("chat_template.json").and_then(|b| serde_json::from_slice::<Value>(&b).ok()) {
        if let Some(s) = v["chat_template"].as_str() { return Some(s.to_string()); }
    }
    if let Some(b) = rd("chat_template.jinja") { return String::from_utf8(b).ok(); }
    let tc: Value = serde_json::from_slice(&rd("tokenizer_config.json")?).ok()?;
    match &tc["chat_template"] {
        Value::String(s) => Some(s.clone()),
        Value::Array(a) => a.iter().find(|t| t["name"] == "default").and_then(|t| t["template"].as_str()).map(String::from),
        _ => None,
    }
}

impl Engine {
    /// Build an engine from the authors' checkpoint DIRECTORY: their safetensors (through `ferric_load::hf`),
    /// their `tokenizer.json` and their chat template, plus the vision tower.
    pub(crate) fn load_hf_in(shared: &Shared, dir: &str, name: String) -> Result<Engine, String> {
        let d = Path::new(dir);
        let mt = vl_model_type(d).ok_or_else(|| format!("{dir}: not a checkpoint of a type served here ({})", VL_TYPES.join(", ")))?;
        let ctx = shared.ctx.clone();
        let hf = ferric_load::hf::HfCheckpoint::open(d)?;
        let model = Qwen3::load(&ctx, &hf)?;
        let tj = std::fs::read(d.join("tokenizer.json")).map_err(|e| format!("tokenizer.json: {e}"))?;
        // Both served types are Qwen checkpoints: byte-level BPE with Qwen2's pre-tokenizer.
        let bpe = ferric_tokenizer::Bpe::from_tokenizer_json_with_pre(&tj, ferric_tokenizer::Pre::Qwen2)?;
        let tv: Value = serde_json::from_slice(&tj).map_err(|e| format!("tokenizer.json: {e}"))?;
        let mut tokens: Vec<String> = vec![String::new(); model.cfg.n_vocab];
        let put = |tokens: &mut Vec<String>, id: usize, s: &str| { if id >= tokens.len() { tokens.resize(id + 1, String::new()); } tokens[id] = s.to_string(); };
        for (t, id) in tv["model"]["vocab"].as_object().ok_or("tokenizer.json: no model.vocab")? {
            put(&mut tokens, id.as_u64().unwrap_or(0) as usize, t);
        }
        // Every added token is atomic to the authors' tokenizer, special or not (`<tool_call>` is not).
        let mut specials: Vec<(String, u32)> = Vec::new();
        for a in tv["added_tokens"].as_array().into_iter().flatten() {
            let (Some(c), Some(id)) = (a["content"].as_str(), a["id"].as_u64()) else { continue };
            put(&mut tokens, id as usize, c);
            specials.push((c.to_string(), id as u32));
        }
        specials.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        let id_of = |s: &str| specials.iter().find(|(t, _)| t == s).map(|(_, i)| *i);
        let cfg: Value = serde_json::from_slice(&std::fs::read(d.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let img_tok = cfg["image_token_id"].as_u64().map(|x| x as u32).or_else(|| id_of("<|image_pad|>"))
            .ok_or("config.json: no image_token_id")?;
        let gencfg: Value = std::fs::read(d.join("generation_config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
        let mut eos: Vec<u32> = match &gencfg["eos_token_id"] {
            Value::Array(a) => a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect(),
            Value::Number(n) => n.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
            _ => Vec::new(),
        };
        for t in ["<|im_end|>", "<|endoftext|>"] { if let Some(e) = id_of(t) { if !eos.contains(&e) { eos.push(e); } } }
        let template = chat_template_of(d).ok_or("no chat template in the checkpoint")?;
        let tc: Value = std::fs::read(d.join("tokenizer_config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
        let tok_s = |k: &str| tc[k].as_str().or_else(|| tc[k]["content"].as_str()).unwrap_or("").to_string();
        let chat_template = Some(template::ChatTemplate::compile(&template, &tok_s("bos_token"), &tok_s("eos_token"))?);
        let u2b = byte_decoder();
        let token_bytes: Vec<Option<Vec<u8>>> = tokens.iter().map(|t| {
            let mut b = Vec::with_capacity(t.len());
            for c in t.chars() { match u2b.get(&c) { Some(&x) => b.push(x), None => return None } }
            Some(b)
        }).collect();
        let tower = match mt.as_str() {
            "qwen2_5_vl" => Tower::Qwen25(ferric_llama::qwen25vl_vision::VisionTower::load(&ctx, dir)?),
            _ => Tower::Qwen3(ferric_llama::qwen3vl_vision::VisionTower::load(&ctx, dir)?),
        };
        let vision = Some(Vision { kind: Kind::Qwen { tower: Box::new(tower), pcfg: PreprocCfg::load(dir)? }, img_tok });
        let card = card(&name, d).ok_or("config.json unreadable")?;
        let reasoning_markers = template.contains("<think>").then(|| ("<think>".to_string(), "</think>".to_string()));
        let spec_gate = std::sync::Mutex::new(crate::specgate::SpecGate::new(model.cfg.n_layer));
        let n_ctx = crate::fit::context_beside(crate::ctx_cap(card.context), |n| model.state_bytes(n));
        let (im_start, im_end) = (id_of("<|im_start|>"), id_of("<|im_end|>"));
        Ok(Engine {
            ctx, model: Model::Dense(model), aux: shared.aux.clone(), card, chat_template, reasoning_markers,
            energy: shared.energy.clone(), responses: shared.responses.clone(), metrics: shared.metrics.clone(),
            // Image prompts never use it (see the module docs); a text turn on this model may.
            kept: None, prefix_cache: None, spec_gate, bpe, spm: None, add_space_prefix: false, tokens, u2b, im_start, im_end,
            bos_id: None, add_bos: false, eos_id: eos.first().copied(), add_eos: false, pooling: None, eos, name,
            token_bytes, specials, rstrip_after: Default::default(), template, prefix: std::cell::RefCell::new(None),
            n_ctx, sequences: if crate::fit::on() { 1 } else { usize::MAX }, vision, adapters: Vec::new(), trie: Default::default(), grammars: Default::default(), json_masks: Default::default(), sampling_defaults: Default::default(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ids of a picture's place are the same whatever it shows; those a conversation is known again by are not.
    #[test]
    fn another_picture_of_the_same_size_is_another_conversation() {
        let shows = |v: f32| vec![Placed { pic: Picture::Patches { px: vec![v; 16], gh: 4, gw: 4 }, start: 2, n: 4 }];
        let ids = [5, 6, 9, 9, 9, 9, 7];
        let red = known_by(&ids, &shows(1.0));
        assert_eq!(red, known_by(&ids, &shows(1.0)));
        assert_eq!((&red[..2], red[6]), (&ids[..2], 7));
        assert!(red[2..6].iter().all(|id| *id >= 1 << 31), "no token has such an id");
        let blue = known_by(&ids, &shows(2.0));
        assert_ne!((red[2], red[3]), (blue[2], blue[3]));
    }

    /// `--mmproj` is checked before anything is loaded: a file of another kind stops the server at once.
    #[test]
    fn a_projector_of_another_kind_is_refused_by_name() {
        let file = |name: &str, kv: &[(&str, &str)]| {
            let mut b = b"GGUF".to_vec();
            b.extend(3u32.to_le_bytes()); b.extend(0u64.to_le_bytes()); b.extend((kv.len() as u64).to_le_bytes());
            for (k, v) in kv {
                b.extend((k.len() as u64).to_le_bytes()); b.extend(k.as_bytes()); b.extend(8u32.to_le_bytes());
                b.extend((v.len() as u64).to_le_bytes()); b.extend(v.as_bytes());
            }
            b.resize(b.len().next_multiple_of(32), 0);
            let p = std::env::temp_dir().join(format!("ferric-mmproj-{}-{name}.gguf", std::process::id()));
            std::fs::write(&p, b).unwrap();
            p.to_string_lossy().into_owned()
        };
        let ok = file("ok", &[("general.architecture", "clip"), ("clip.projector_type", "qwen3vl_merger")]);
        let other = file("other", &[("general.architecture", "clip"), ("clip.projector_type", "pixtral")]);
        let text = file("text", &[("general.architecture", "qwen3")]);
        assert_eq!(check_mmproj(&ok), Ok(()));
        assert!(check_mmproj(&other).unwrap_err().contains("pixtral"));
        assert!(check_mmproj(&text).unwrap_err().contains("not a vision projector"));
        assert!(check_mmproj("/nonexistent/x.gguf").is_err());
        for p in [ok, other, text] { std::fs::remove_file(p).ok(); }
    }

    #[test]
    fn each_image_token_becomes_its_own_run() {
        assert_eq!(with_runs(&[1, 9, 2, 9, 9, 3], 9, &[2, 1, 3]), (vec![1, 9, 9, 2, 9, 9, 9, 9, 3], vec![1, 4, 5]));
        assert_eq!(with_runs(&[9], 9, &[1]), (vec![9], vec![0]));
    }

    #[test]
    fn images_are_found_in_every_dialects_spelling_and_urls_are_refused() {
        let png = b"\x89PNG\r\n\x1a\nrest";
        let enc = "iVBORw0KGgpyZXN0"; // base64 of the eight PNG magic bytes + "rest"
        assert_eq!(b64(enc).unwrap(), png);
        for part in [json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{enc}")}}),
                     json!({"type": "image_url", "image_url": format!("data:image/png;base64,{enc}")}),
                     json!({"type": "input_image", "image_url": format!("data:image/png;base64,{enc}")}),
                     json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": enc}})] {
            let (msgs, imgs) = split_images(&[json!({"role": "user", "content": [part, {"type": "text", "text": "what is this?"}]})]).unwrap();
            assert_eq!(imgs, vec![png.to_vec()]);
            assert_eq!(msgs[0]["content"], json!([{"type": "image"}, {"type": "text", "text": "what is this?"}]), "the bytes never reach the template");
        }
        let (msgs, imgs) = split_images(&[json!({"role": "user", "content": "what is this?", "images": [enc]})]).unwrap();
        assert_eq!((imgs.len(), &msgs[0]["content"]), (1, &json!([{"type": "image"}, {"type": "text", "text": "what is this?"}])));
        assert!(msgs[0].get("images").is_none());
        let (msgs, imgs) = split_images(&[json!({"role": "user", "content": "plain"})]).unwrap();
        assert!(imgs.is_empty() && msgs[0]["content"] == json!("plain"), "a text-only message is left exactly as it was");
        let e = split_images(&[json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}]})]).unwrap_err();
        assert!(e.contains("not fetched"), "{e}");
    }
}
