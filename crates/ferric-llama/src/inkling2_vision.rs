//! **Inkling 2's eyes**: the `inkling2v` projector file (`mmproj-Inkling-2-*.gguf`), from an RGB
//! picture to rows that go into the text model's input.
//!
//! Written from llama.cpp snapshot `4530d1c836d8` (`tools/mtmd/models/inkling2v.cpp`, the
//! `inkling2v` preprocessor in `mtmd-image.cpp`, and the graph helpers they call). That snapshot is
//! the only reference this was checked against; it is not the model authors' own code.
//! `scripts/inkling2_vision_vs_reference.sh` compares every stage below and has the numbers.
//!
//! ```text
//! picture, NOT resized: padded right and below to a multiple of patch * merge (40 px), where the
//!          padding is the value -1 BEFORE normalising, i.e. just under black: (-1 - 127.5) / 127.5
//!          (only above max_tokens merged tokens is it first shrunk, Pillow bicubic)
//! x  = conv(patch x patch) + position table resized to the grid (bilinear, half-pixel centres)
//! x  = [class + class position] ++ x                       one extra row, first
//! x  = layernorm(x)
//! every block (all rows see all rows):
//!   q, k = rope(q, k): first half of each head by column + 1, second half by row + 1; class at 0, 0
//!   x += ls1 * out(attention(layernorm(x)))     x += ls2 * down(gelu(up(layernorm(x))))
//! x  = x without the class row, each 2x2 square of patches laid end to end: (y,x) (y,x+1) (y+1,x) (y+1,x+1)
//! rows = mm.2 * gelu(mm.1 * x)
//! ```
//!
//! **The pixels are rounded to half precision** before the patch projection
//! ([`VisionTower::round_pixels`]). They need not be: it is what the reference does on every device
//! (`ggml_conv_2d` lays the patches out as f16), and this text model amplifies so small a difference.
//! Without it the rows are 1.4e-4 to 4.6e-3 (relative RMS) from the reference's instead of 5e-6 to
//! 1.4e-5, 35 of the 256 top tokens inside one picture were others, and one long answer was worded
//! differently in one clause. Neither is more right about the picture; with it, ferric says what the
//! reference says.
//!
//! What a wrong port would get away with, since each of these still gives plausible rows: there is NO
//! final norm after the blocks; the rope pairs neighbouring dimensions (ggml's NORM layout, not
//! rotate-half); GELU is the exact one; and the text model must take these rows as they are, NOT
//! through the token-embedding norm ([`crate::inkling2::Inkling2::forward_hidden_spliced`]).
use crate::inkling2::half_round;
use crate::qwen3vl_image::{resize_rgb8_u8, KEYS_PILLOW};
use ferric_core::Context;
use ferric_gguf::{GgufFile, Meta};
use ferric_tensor::image::Rgb8;
use ferric_tensor::{nn, QMatrix, Tensor};
use std::sync::Arc;

/// Merged tokens one picture may become: the reference's default cap (`32 * 32`; its hard limit is
/// 4096). A larger picture is shrunk to fit.
pub const MAX_TOKENS: usize = 32 * 32;
const ROPE_BASE: f32 = 10_000.0;

/// Shapes and constants, read from the projector file.
#[derive(Debug, Clone)]
pub struct VisionCfg {
    pub n_layer: usize,
    pub d: usize,
    pub n_head: usize,
    pub ff: usize,
    pub patch: usize,
    pub merge: usize,
    /// Side of the learned position table (32: a 640 px square at patch 20).
    pub side: usize,
    /// Width of a row for the text model; must be the text model's embedding width.
    pub proj_dim: usize,
    pub eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub max_tokens: usize,
}

impl VisionCfg {
    /// Pixels per merged token, a side.
    pub fn align(&self) -> usize { self.patch * self.merge }
}

/// A picture ready for the tower: `[h, w, 3]` normalised, both sides multiples of [`VisionCfg::align`].
#[derive(Debug, Clone, PartialEq)]
pub struct Pixels { pub w: usize, pub h: usize, pub px: Vec<f32> }

impl Pixels {
    /// Rows the picture becomes in the prompt.
    pub fn tokens(&self, c: &VisionCfg) -> usize { (self.w / c.align()) * (self.h / c.align()) }
}

/// The size a picture is shrunk to when it is over the cap: llama.cpp's `calc_size_preserved_ratio`
/// with a multiple and a maximum, in the same f32 arithmetic.
fn shrink_size(w: usize, h: usize, align: usize, max_px: usize) -> (usize, usize) {
    let a = align as f32;
    let round = |x: usize| ((x as f32 / a).round() as usize * align).max(align);
    let floor = |x: f32| ((x / a).floor() as usize * align).max(align);
    let (wb, hb) = (round(w), round(h));
    if wb * hb <= max_px { return (wb, hb); }
    let beta = (h as f32 * w as f32 / max_px as f32).sqrt();
    (floor(w as f32 / beta), floor(h as f32 / beta))
}

/// Pad, normalise and, above the cap only, shrink.
pub fn preprocess(img: &Rgb8, c: &VisionCfg) -> Result<Pixels, String> {
    if img.w == 0 || img.h == 0 { return Err(format!("the picture is {}x{}", img.w, img.h)); }
    let a = c.align();
    let max_px = c.max_tokens * a * a;
    let shrunk;
    let img = if img.w.next_multiple_of(a) * img.h.next_multiple_of(a) > max_px {
        let (w, h) = shrink_size(img.w, img.h, a, max_px);
        // The reference ENLARGES a picture thousands of times longer than it is wide here (its scale
        // comes out below 1) and then spends far more than its own cap on it. Refused instead.
        if w * h > max_px {
            return Err(format!("the picture is {}x{}: too long and thin to fit {} tokens; crop it", img.w, img.h, c.max_tokens));
        }
        shrunk = resize_rgb8_u8(img, h, w, KEYS_PILLOW);
        &shrunk
    } else { img };
    let (w, h) = (img.w.next_multiple_of(a), img.h.next_multiple_of(a));
    let norm = |v: f32, ch: usize| (v - c.mean[ch] * 255.0) / (c.std[ch] * 255.0);
    let pad = [norm(-1.0, 0), norm(-1.0, 1), norm(-1.0, 2)];
    let mut px = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            for (ch, &p) in pad.iter().enumerate() {
                px.push(if y < img.h && x < img.w { norm(img.px[(y * img.w + x) * 3 + ch] as f32, ch) } else { p });
            }
        }
    }
    Ok(Pixels { w, h, px })
}

/// The patch rows (raster order on a `gh x gw` grid) in merged order: each `m x m` square of patches,
/// row by row, squares in raster order.
fn merge_order(gh: usize, gw: usize, m: usize) -> Vec<u32> {
    let mut o = Vec::with_capacity(gh * gw);
    for ty in 0..gh / m {
        for tx in 0..gw / m {
            for y in 0..m { for x in 0..m { o.push(((ty * m + y) * gw + tx * m + x) as u32); } }
        }
    }
    o
}

struct Block {
    ln1: (Tensor, Tensor), ln2: (Tensor, Tensor),
    q: (QMatrix, Tensor), k: (QMatrix, Tensor), v: (QMatrix, Tensor), o: (QMatrix, Tensor),
    up: (QMatrix, Tensor), down: (QMatrix, Tensor),
    ls1: Tensor, ls2: Tensor,
}

pub struct VisionTower {
    ctx: Arc<Context>,
    pub cfg: VisionCfg,
    /// `[patch, patch, 3, d]`.
    patch_w: Tensor,
    /// `[side, side, d]`.
    pos: Tensor,
    /// Class embedding + its own position embedding, `[1, d]`.
    class: Tensor,
    pre: (Tensor, Tensor),
    blocks: Vec<Block>,
    mm1: QMatrix,
    mm2: QMatrix,
    /// Round the pixels to half precision first, as the reference does (see the module docs). On by
    /// default; off shows what that rounding alone is worth.
    pub round_pixels: bool,
}

/// Whether a GGUF is a projector this module reads (`clip.vision.projector_type = inkling2v`).
pub fn is_projector(g: &GgufFile) -> bool {
    matches!(g.metadata.get("clip.vision.projector_type").or_else(|| g.metadata.get("clip.projector_type")),
             Some(Meta::Str(s)) if s == "inkling2v")
}

impl VisionTower {
    pub fn load(ctx: &Arc<Context>, path: &str) -> Result<VisionTower, String> {
        let g = GgufFile::open(path)?;
        if !is_projector(&g) {
            return Err(format!("{path}: not an Inkling 2 projector (clip.vision.projector_type is not \"inkling2v\")"));
        }
        let key = |k: &str| format!("clip.vision.{k}");
        let u = |k: &str| match g.metadata.get(&key(k)) {
            Some(Meta::U(v)) => Ok(*v as usize),
            _ => Err(format!("{path}: missing {}", key(k))),
        };
        let arr3 = |k: &str| -> Result<[f32; 3], String> {
            match g.metadata.get(&key(k)) {
                Some(Meta::Arr(v)) => {
                    let f: Vec<f32> = v.iter().filter_map(|m| if let Meta::F(x) = m { Some(*x as f32) } else { None }).collect();
                    f.try_into().map_err(|_| format!("{path}: {} is not three numbers", key(k)))
                }
                _ => Err(format!("{path}: missing {}", key(k))),
            }
        };
        let eps = match g.metadata.get(&key("attention.layer_norm_epsilon")) {
            Some(Meta::F(v)) => *v as f32,
            _ => return Err(format!("{path}: missing {}", key("attention.layer_norm_epsilon"))),
        };
        let dims = |name: &str| -> Result<Vec<usize>, String> {
            Ok(g.tensor(name).ok_or_else(|| format!("{path}: missing {name}"))?.dims.iter().map(|&x| x as usize).collect())
        };
        let (d, n_head) = (u("embedding_length")?, u("attention.head_count")?);
        // Four quarters of a head are rotated apart (two halves, each in pairs).
        if n_head == 0 || !d.is_multiple_of(n_head) || !(d / n_head).is_multiple_of(4) {
            return Err(format!("{path}: {n_head} heads do not divide a width of {d} into multiples of 4"));
        }
        let pos_dims = dims("v.position_embd.weight")?;
        let n_pos = pos_dims.get(1).copied().unwrap_or(1);
        let side = n_pos.isqrt();
        if side * side != n_pos { return Err(format!("{path}: a position table of {n_pos} rows is not square")); }
        let cfg = VisionCfg {
            n_layer: u("block_count")?, d, n_head, ff: u("feed_forward_length")?, patch: u("patch_size")?,
            merge: u("spatial_merge_size")?, side, proj_dim: u("projection_dim")?, eps,
            mean: arr3("image_mean")?, std: arr3("image_std")?, max_tokens: MAX_TOKENS,
        };
        if cfg.patch == 0 || cfg.merge == 0 { return Err(format!("{path}: a patch or merge size of 0")); }
        // Every one of these would run and give other numbers than the reference if it were there.
        for absent in ["v.post_ln.weight", "v.patch_embd.bias", "mm.1.bias", "mm.2.bias", "v.blk.0.attn_q_norm.weight",
                       "v.blk.0.attn_k_norm.weight", "v.blk.0.ffn_gate.weight", "v.blk.0.attn_qkv.weight"] {
            if g.tensor(absent).is_some() { return Err(format!("{path}: has {absent}, which this tower does not apply")); }
        }
        // A tensor of exactly these GGUF dims (columns first), as `shape`.
        let t = |name: &str, want: &[usize], shape: &[usize]| -> Result<Tensor, String> {
            let have = dims(name)?;
            if have != want { return Err(format!("{path}: {name} is {have:?}, expected {want:?}")); }
            Ok(Tensor::from_vec(ctx, &g.dequant(name)?, shape))
        };
        let qm = |name: &str, rows: usize, cols: usize| -> Result<QMatrix, String> {
            let have = dims(name)?;
            if have != [cols, rows] { return Err(format!("{path}: {name} is {have:?}, expected [{cols}, {rows}]")); }
            let ty = g.tensor(name).unwrap().ggml_type;
            if QMatrix::block_bytes(ty).is_some() {
                QMatrix::from_bytes(ctx, &g.raw(name)?, ty, rows, cols)
            } else {
                Ok(QMatrix::from_dense(ctx, &g.dequant(name)?, rows, cols))
            }
        };
        let vec1 = |name: &str| t(name, &[d], &[d]);
        let ln = |p: &str| Ok::<_, String>((vec1(&format!("{p}.weight"))?, vec1(&format!("{p}.bias"))?));
        let lin = |p: &str, rows: usize, cols: usize| {
            Ok::<_, String>((qm(&format!("{p}.weight"), rows, cols)?, t(&format!("{p}.bias"), &[rows], &[rows])?))
        };
        let blocks = (0..cfg.n_layer).map(|il| {
            let p = |s: &str| format!("v.blk.{il}.{s}");
            Ok(Block {
                ln1: ln(&p("ln1"))?, ln2: ln(&p("ln2"))?,
                q: lin(&p("attn_q"), d, d)?, k: lin(&p("attn_k"), d, d)?, v: lin(&p("attn_v"), d, d)?,
                o: lin(&p("attn_out"), d, d)?,
                up: lin(&p("ffn_up"), cfg.ff, d)?, down: lin(&p("ffn_down"), d, cfg.ff)?,
                ls1: vec1(&p("ls1.weight"))?, ls2: vec1(&p("ls2.weight"))?,
            })
        }).collect::<Result<Vec<Block>, String>>()?;

        // The file's [x, y, channel, out] (x fastest) as conv2d's [y, x, channel, out] (out fastest).
        let p = cfg.patch;
        if dims("v.patch_embd.weight")? != [p, p, 3, d] {
            return Err(format!("{path}: v.patch_embd.weight is {:?}, expected [{p}, {p}, 3, {d}]", dims("v.patch_embd.weight")?));
        }
        let pe = g.dequant("v.patch_embd.weight")?;
        let mut hwio = vec![0f32; pe.len()];
        for o in 0..d { for c in 0..3 { for y in 0..p { for x in 0..p {
            hwio[((y * p + x) * 3 + c) * d + o] = pe[((o * 3 + c) * p + y) * p + x];
        }}}}
        let wide = d * cfg.merge * cfg.merge;
        Ok(VisionTower {
            ctx: ctx.clone(),
            patch_w: Tensor::from_vec(ctx, &hwio, &[p, p, 3, d]),
            pos: t("v.position_embd.weight", &[d, n_pos], &[side, side, d])?,
            class: t("v.class_embd", &[d], &[1, d])?.add(&t("v.class_position_embd.weight", &[d], &[1, d])?).contiguous(),
            pre: ln("v.pre_ln")?,
            blocks,
            mm1: qm("mm.1.weight", dims("mm.1.weight")?.get(1).copied().unwrap_or(0), wide)?,
            mm2: qm("mm.2.weight", cfg.proj_dim, dims("mm.1.weight")?.get(1).copied().unwrap_or(0))?,
            round_pixels: true,
            cfg,
        })
    }

    /// The picture's rows for the text model, `[tokens, proj_dim]`, in reading order.
    pub fn encode(&self, px: &Pixels) -> Result<Tensor, String> { self.encode_taps(px, &mut |_, _| {}) }

    /// [`VisionTower::encode`], handing every stage to `tap` under the reference's name for it:
    /// `patch_embd`, `embeddings` (class row first), `pre_ln`, `layer_out-<i>`, `pixel_shuffle`
    /// (merged, before the projector) and `projected`.
    pub fn encode_taps(&self, px: &Pixels, tap: &mut dyn FnMut(&str, &Tensor)) -> Result<Tensor, String> {
        let c = &self.cfg;
        let (d, m, dh) = (c.d, c.merge, c.d / c.n_head);
        let a = c.align();
        if px.w == 0 || px.h == 0 || !px.w.is_multiple_of(a) || !px.h.is_multiple_of(a) || px.px.len() != px.w * px.h * 3 {
            return Err(format!("{}x{} with {} values is not a prepared picture (sides in multiples of {a})", px.w, px.h, px.px.len()));
        }
        let (gh, gw) = (px.h / c.patch, px.w / c.patch);
        let n = gh * gw;

        let rounded: Vec<f32>;
        let pixels = if self.round_pixels { rounded = px.px.iter().map(|&v| half_round(v)).collect(); &rounded } else { &px.px };
        let x = Tensor::from_vec(&self.ctx, pixels, &[1, px.h, px.w, 3])
            .conv2d(&self.patch_w, (c.patch, c.patch), (0, 0)).reshape(&[n, d]);
        tap("patch_embd", &x);
        let pos = if (gh, gw) == (c.side, c.side) { self.pos.clone() } else { self.pos.resize_bilinear(gh, gw) };
        let x = self.class.cat(&x.add(&pos.reshape(&[n, d])), 0);
        tap("embeddings", &x);
        let mut x = x.layernorm(&self.pre.0, &self.pre.1, c.eps);
        tap("pre_ln", &x);

        // The class row sits at (0, 0) and the patches count from 1.
        let col: Vec<u32> = std::iter::once(0).chain((0..n).map(|i| (i % gw) as u32 + 1)).collect();
        let row: Vec<u32> = std::iter::once(0).chain((0..n).map(|i| (i / gw) as u32 + 1)).collect();
        let half = dh / 2;
        let rope = |t: &Tensor| {
            let part = |lo: usize, at: &[u32]| t.reshape(&[n + 1, c.n_head, dh]).narrow(2, lo, half).contiguous()
                .reshape(&[n + 1, c.n_head * half])
                .rope_at_ex(c.n_head, half, ROPE_BASE, at, None, true)
                .reshape(&[n + 1, c.n_head, half]);
            part(0, &col).cat(&part(half, &row), 2).reshape(&[n + 1, d])
        };
        let lin = |x: &Tensor, w: &(QMatrix, Tensor)| x.matmul_q(&w.0).add(&w.1);
        for (il, b) in self.blocks.iter().enumerate() {
            let h = x.layernorm(&b.ln1.0, &b.ln1.1, c.eps);
            let (q, k, v) = (rope(&lin(&h, &b.q)), rope(&lin(&h, &b.k)), lin(&h, &b.v));
            // All rows see all rows. The queries go in slices because the score matrix of a full
            // 4096-patch picture is 1 GB per block in one piece.
            let mut att: Option<Tensor> = None;
            let mut at = 0;
            while at < n + 1 {
                let len = 1024.min(n + 1 - at);
                let part = nn::full_attention_kv(&q.narrow(0, at, len).contiguous(), &k, &v, c.n_head, c.n_head);
                att = Some(match att { None => part, Some(p) => p.cat(&part, 0) });
                at += len;
            }
            x = x.add(&lin(&att.unwrap(), &b.o).mul(&b.ls1));
            let h = x.layernorm(&b.ln2.0, &b.ln2.1, c.eps);
            x = x.add(&lin(&lin(&h, &b.up).gelu(), &b.down).mul(&b.ls2));
            // Lets the device free a block's score matrices before the next one asks for its own.
            if n > 2048 { self.ctx.flush(); }
            tap(&format!("layer_out-{il}"), &x);
        }

        let x = x.narrow(0, 1, n).contiguous().gather_rows(&merge_order(gh, gw, m)).reshape(&[n / (m * m), d * m * m]);
        tap("pixel_shuffle", &x);
        let out = x.matmul_q(&self.mm1).gelu().matmul_q(&self.mm2);
        tap("projected", &out);
        Ok(out)
    }

    /// [`VisionTower::encode`] read back to the host. A device that dropped a buffer in an allocation
    /// burst reads back as zeros with no error; that is refused, not fed to the text model.
    pub fn encode_host(&self, px: &Pixels) -> Result<Vec<f32>, String> {
        let v = pollster::block_on(self.encode(px)?.to_vec());
        if v.iter().all(|&x| x == 0.0) || v.iter().any(|x| !x.is_finite()) {
            return Err("the vision tower gave no usable rows (all zero or not finite): a device error, not a picture".into());
        }
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> VisionCfg {
        VisionCfg { n_layer: 1, d: 8, n_head: 2, ff: 16, patch: 20, merge: 2, side: 32, proj_dim: 8, eps: 1e-5,
                    mean: [0.5; 3], std: [0.5; 3], max_tokens: MAX_TOKENS }
    }

    /// Nothing is resized below the cap: the picture sits top-left, and the rest is the reference's
    /// fused "-1 before normalising", which is darker than black.
    #[test]
    fn a_small_picture_is_padded_not_resized() {
        let img = Rgb8 { w: 41, h: 3, px: (0..41 * 3 * 3).map(|i| (i % 256) as u8).collect() };
        let p = preprocess(&img, &cfg()).unwrap();
        assert_eq!((p.w, p.h, p.tokens(&cfg())), (80, 40, 2));
        for y in 0..40 { for x in 0..80 { for ch in 0..3 {
            let want = if x < 41 && y < 3 { (img.px[(y * 41 + x) * 3 + ch] as f32 - 127.5) / 127.5 } else { -128.5 / 127.5 };
            assert_eq!(p.px[(y * 80 + x) * 3 + ch].to_bits(), want.to_bits(), "({x},{y},{ch})");
        }}}
        assert!(p.px[79 * 3] < -1.0, "padding is below black, so it cannot be mistaken for it");
    }

    /// The cap applies to the PADDED size, and the shrunk size is a multiple of 40 on both sides.
    #[test]
    fn a_large_picture_is_shrunk_to_the_cap() {
        let max = MAX_TOKENS * 1600;
        // By hand: beta = sqrt(1800 * 2400 / 1638400) = 1.62380; 2400 / beta = 1478.0 -> 1440, 1800 / beta = 1108.5 -> 1080.
        assert_eq!(shrink_size(2400, 1800, 40, max), (1440, 1080));
        // Padding alone puts 1281x1280 over the cap; rounding to the nearest multiple brings it back under.
        assert_eq!(shrink_size(1281, 1280, 40, max), (1280, 1280));
        let img = Rgb8 { w: 1281, h: 1280, px: vec![200; 1281 * 1280 * 3] };
        let p = preprocess(&img, &cfg()).unwrap();
        assert_eq!((p.w, p.h, p.tokens(&cfg())), (1280, 1280, 1024));
        assert!(p.px.iter().all(|&v| v == (200.0 - 127.5) / 127.5), "a flat picture stays flat");
        // At the cap exactly, nothing is resized.
        let img = Rgb8 { w: 1280, h: 1280, px: vec![7; 1280 * 1280 * 3] };
        assert_eq!(preprocess(&img, &cfg()).unwrap().tokens(&cfg()), 1024);
    }

    #[test]
    fn empty_and_absurdly_thin_pictures_are_refused() {
        assert!(preprocess(&Rgb8 { w: 0, h: 5, px: vec![] }, &cfg()).is_err());
        let e = preprocess(&Rgb8 { w: 60_000, h: 1, px: vec![0; 180_000] }, &cfg()).unwrap_err();
        assert!(e.contains("crop"), "{e}");
    }

    /// The reference's reshape / permute / reshape / permute written out, as a second statement of the order.
    #[test]
    fn merge_order_agrees_with_the_references_reshapes() {
        for (gh, gw) in [(2, 2), (4, 6), (6, 4), (8, 2)] {
            let (m, n) = (2usize, gh * gw);
            // (d*m, w/m, h) -> permute(0,2,1) -> (d*m, h, w/m) -> (d*m*m, h/m, w/m) -> permute(0,2,1)
            let pairs: Vec<[u32; 2]> = (0..n / m).map(|i| [(i * m) as u32, (i * m + 1) as u32]).collect(); // [w/m, h], w fastest
            let mut by_col = Vec::new(); // [h, w/m], h fastest
            for tx in 0..gw / m { for y in 0..gh { by_col.push(pairs[y * (gw / m) + tx]); } }
            let quads: Vec<Vec<u32>> = by_col.chunks(m).map(|c| c.concat()).collect(); // [h/m, w/m], h fastest
            let mut want: Vec<u32> = Vec::new();
            for ty in 0..gh / m { for tx in 0..gw / m { want.extend(&quads[tx * (gh / m) + ty]); } }
            assert_eq!(merge_order(gh, gw, m), want, "grid {gh}x{gw}");
        }
        assert_eq!(merge_order(2, 4, 2), [0, 1, 4, 5, 2, 3, 6, 7]);
    }
}
