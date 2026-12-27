//! **Depth Pro 2** (Apple, `DepthPro2-S` and its larger plain-MLP siblings): how far away every pixel of a
//! picture is.
//!
//! Read from the published folder (`config.json` + `model.safetensors`); structure from the authors' code
//! (`depth_pro_2/network/{encoder,decoder}.py`, 26 Nov 2026) and the DINOv3 transformer they build on:
//!
//! picture → 16-pixel patches, behind one class and four register tokens → transformer blocks with a two-axis
//! rotary position → the patch rows after four of the blocks → a pyramid at 1/4, 1/8, 1/16 and 1/32 → a
//! decoder that fuses it from coarse to fine → one number per pixel.
//!
//! - The number is **inverse depth divided by the focal length**: `1 / depth = value · width / focal_px`. Metres
//!   need the camera's focal length in pixels ([`metres`]); without it the values still order the scene.
//! - The blocks in `cross_frame_blocks` look at the patches of ALL frames of a clip at once, behind the MEAN
//!   of the frames' class and register tokens, and those tokens pass such a block unchanged. That holds for one
//!   picture too: the block's own update of them is dropped.
//! - Positions divide both axes by the LONGER side (`normalize_coords = "max"`), not each by its own.
//! - The query/key/value weight has no bias. A file that brings one, or any tensor not named here (the gated
//!   feed-forward of the H+ size), is refused.
//! - A transposed convolution whose stride is its kernel spreads every input pixel over a square of its own, so
//!   it is a matrix product and a reordering here.
//!
//! The estimator that guesses a focal length from the picture is a file of its own, and is not read.
use ferric_core::Context;
use ferric_load::SafeTensors;
use ferric_tensor::Tensor;
use ferric_tensor::image::Rgb8;
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

const PATCH: usize = 16;
const PREFIX: usize = 5;
/// The padded picture is a multiple of this: the coarsest level of the pyramid is at 1/32.
const MULTIPLE: usize = 32;
const EPS: f32 = 1e-5;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

struct Lin { w: Tensor, b: Option<Tensor> }
impl Lin {
    fn of(&self, x: &Tensor) -> Tensor {
        x.matmul_and_bias(&self.w, self.b.as_ref())
    }
}

/// A convolution on `[rows, columns, channels]`. A 1x1 one is a matrix product.
struct Conv { w: Tensor, b: Option<Tensor>, stride: usize, pad: usize }
impl Conv {
    fn of(&self, x: &Tensor) -> Tensor {
        let (h, w, c) = (x.shape[0], x.shape[1], x.shape[2]);
        let y = x.reshape(&[1, h, w, c]).conv2d_and_bias(&self.w, self.b.as_ref(), (self.stride, self.stride), (self.pad, self.pad));
        y.reshape(&[y.shape[1], y.shape[2], y.shape[3]])
    }
}

/// A transposed convolution with its stride equal to its kernel: `w` is `[in, k * k * out]`, and `b` its bias for each.
struct Spread { w: Tensor, b: Option<Tensor>, k: usize }
impl Spread {
    fn of(&self, x: &Tensor) -> Tensor {
        let (h, w, c, k) = (x.shape[0], x.shape[1], x.shape[2], self.k);
        let out = self.w.shape[1] / (k * k);
        let y = x.reshape(&[h * w, c]).matmul_and_bias(&self.w, self.b.as_ref());
        y.reshape(&[h, w, k, k, out]).permute(&[0, 2, 1, 3, 4]).reshape(&[h * k, w * k, out])
    }
}

struct Block { ln1: Lin, qkv: Lin, proj: Lin, g1: Tensor, ln2: Lin, fc1: Lin, fc2: Lin, g2: Tensor }

/// `x + conv(relu(conv(relu(x))))`
struct Residual { a: Conv, b: Conv }
impl Residual {
    fn of(&self, x: &Tensor) -> Tensor { x.add(&self.b.of(&self.a.of(&x.relu()).relu())) }
}

struct Fusion { skip: Option<Residual>, refine: Residual, up: Spread, out: Lin }

pub struct DepthPro2 {
    ctx: Arc<Context>,
    dim: usize,
    heads: usize,
    taps: Vec<usize>,
    across: BTreeSet<usize>,
    patch: Lin,
    prefix: Tensor,
    blocks: Vec<Block>,
    /// Per level: to its channels, then its own change of size.
    narrow: Vec<Lin>,
    grow: Vec<Option<Spread>>,
    shrink: Conv,
    convs: Vec<Conv>,
    fusions: Vec<Fusion>,
    head: (Conv, Spread, Conv, Lin),
}

/// Reads tensors by name and remembers which, so that a leftover is noticed.
struct Reader<'a> { ctx: &'a Arc<Context>, st: &'a SafeTensors, read: RefCell<BTreeSet<String>> }

impl Reader<'_> {
    fn host(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let t = self.st.get(name)?;
        if t.shape != shape { return Err(format!("{name}: shape {:?}, expected {shape:?}", t.shape)); }
        self.read.borrow_mut().insert(name.to_owned());
        Ok(t.data)
    }
    fn shape(&self, name: &str) -> Result<Vec<usize>, String> {
        Ok(self.st.info(name).ok_or_else(|| format!("no tensor '{name}'"))?.shape.clone())
    }
    fn has(&self, name: &str) -> bool { self.st.info(name).is_some() }
    fn vec1(&self, name: &str, n: usize) -> Result<Tensor, String> {
        Ok(Tensor::from_vec(self.ctx, &self.host(name, &[n])?, &[n]))
    }
    /// `at.weight` is `[out, in]`, or `[out, in, 1, 1]` for a 1x1 convolution. Held as `[in, out]`.
    fn lin(&self, at: &str, inn: usize, out: usize, bias: bool) -> Result<Lin, String> {
        let name = format!("{at}.weight");
        let shape = if self.shape(&name)?.len() == 4 { vec![out, inn, 1, 1] } else { vec![out, inn] };
        let w = Tensor::from_vec(self.ctx, &self.host(&name, &shape)?, &[out, inn]).transpose(0, 1).contiguous();
        Ok(Lin { w, b: bias.then(|| self.vec1(&format!("{at}.bias"), out)).transpose()? })
    }
    fn norm(&self, at: &str, n: usize) -> Result<Lin, String> {
        Ok(Lin { w: self.vec1(&format!("{at}.weight"), n)?, b: Some(self.vec1(&format!("{at}.bias"), n)?) })
    }
    fn conv3(&self, at: &str, inn: usize, out: usize, stride: usize, bias: bool) -> Result<Conv, String> {
        let w = self.host(&format!("{at}.weight"), &[out, inn, 3, 3])?;
        let w = Tensor::from_vec(self.ctx, &w, &[out, inn, 3, 3]).permute(&[2, 3, 1, 0]).contiguous();
        Ok(Conv { w, b: bias.then(|| self.vec1(&format!("{at}.bias"), out)).transpose()?, stride, pad: 1 })
    }
    fn spread(&self, at: &str, n: usize, k: usize, bias: bool) -> Result<Spread, String> {
        let w = self.host(&format!("{at}.weight"), &[n, n, k, k])?;
        let w = Tensor::from_vec(self.ctx, &w, &[n, n, k, k]).permute(&[0, 2, 3, 1]).reshape(&[n, k * k * n]);
        let b = bias.then(|| self.host(&format!("{at}.bias"), &[n])).transpose()?;
        Ok(Spread { w, b: b.map(|b| Tensor::from_vec(self.ctx, &b.repeat(k * k), &[k * k * n])), k })
    }
    fn residual(&self, at: &str, n: usize) -> Result<Residual, String> {
        Ok(Residual {
            a: self.conv3(&format!("{at}.residual.1"), n, n, 1, true)?,
            b: self.conv3(&format!("{at}.residual.3"), n, n, 1, true)?,
        })
    }
}

/// Whether a folder's settings are this family's. The file does not name its kind, so its own words are used.
#[must_use]
pub fn is_family(config: &serde_json::Value) -> bool {
    config["backbone_preset"].as_str().is_some_and(|p| p.starts_with("vit_") && p.contains("dinov3"))
        && config["dims_reassemble"].is_array()
        && config["cross_frame_blocks"].is_array()
}

impl DepthPro2 {
    pub fn open(ctx: &Arc<Context>, dir: impl AsRef<Path>) -> Result<DepthPro2, String> {
        let dir = dir.as_ref();
        let text = std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("config.json: {e}"))?;
        let cfg: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
        if !is_family(&cfg) { return Err(format!("{}: not a Depth Pro 2 folder", dir.display())); }
        let list = |key: &str| -> Result<Vec<usize>, String> {
            let all = cfg[key].as_array().ok_or_else(|| format!("config.json: no {key}"))?;
            all.iter().map(|n| n.as_u64().map(|n| n as usize).ok_or_else(|| format!("config.json: {key}"))).collect()
        };
        let (taps, across, dims) = (list("reassembled_blocks")?, list("cross_frame_blocks")?, list("dims_reassemble")?);
        let mid = cfg["dim_decoder"].as_u64().ok_or("config.json: no dim_decoder")? as usize;
        let st = SafeTensors::open(dir)?;
        let r = Reader { ctx, st: &st, read: RefCell::default() };

        let name = "encoder.patch_embed.proj.weight";
        let dim = r.shape(name)?[0];
        let depth = (0..).take_while(|i| r.has(&format!("encoder.blocks.{i}.gamma_1"))).count();
        // Every DINOv3 size has heads 64 wide.
        if taps.len() != 4 || dims.len() != 4 || !dim.is_multiple_of(64) || taps.iter().any(|&t| t >= depth) {
            return Err(format!("Depth Pro 2: width {dim}, {depth} blocks, taps {taps:?}, levels {dims:?}"));
        }
        let wide = 3 * PATCH * PATCH;
        let w = Tensor::from_vec(ctx, &r.host(name, &[dim, 3, PATCH, PATCH])?, &[dim, wide]);
        let patch = Lin { w: w.transpose(0, 1).contiguous(), b: Some(r.vec1("encoder.patch_embed.proj.bias", dim)?) };
        let mut first = r.host("encoder.cls_token", &[1, 1, dim])?;
        first.extend(r.host("encoder.reg_token", &[1, PREFIX - 1, dim])?);
        let mut blocks = Vec::with_capacity(depth);
        for i in 0..depth {
            let at = |s: &str| format!("encoder.blocks.{i}.{s}");
            let ff = r.shape(&at("mlp.fc1.weight"))?[0];
            blocks.push(Block {
                ln1: r.norm(&at("norm1"), dim)?, qkv: r.lin(&at("attn.qkv"), dim, 3 * dim, false)?,
                proj: r.lin(&at("attn.proj"), dim, dim, true)?, g1: r.vec1(&at("gamma_1"), dim)?,
                ln2: r.norm(&at("norm2"), dim)?, fc1: r.lin(&at("mlp.fc1"), dim, ff, true)?,
                fc2: r.lin(&at("mlp.fc2"), ff, dim, true)?, g2: r.vec1(&at("gamma_2"), dim)?,
            });
        }
        let level = |i: usize, part: usize| format!("encoder.reassemble.{i}.{part}");
        let narrow = (0..4).map(|i| r.lin(&level(i, 0), dim, dims[i], true)).collect::<Result<_, _>>()?;
        let grow = vec![
            Some(r.spread(&level(0, 1), dims[0], 4, true)?), Some(r.spread(&level(1, 1), dims[1], 2, true)?), None, None,
        ];
        let shrink = r.conv3(&level(3, 1), dims[3], dims[3], 2, true)?;
        let convs = (0..4).map(|i| r.conv3(&format!("decoder.convs.{i}"), dims[i], mid, 1, false)).collect::<Result<_, _>>()?;
        let fusions = (0..4).map(|i| {
            let at = |s: &str| format!("decoder.fusions.{i}.{s}");
            Ok(Fusion {
                skip: (i < 3).then(|| r.residual(&at("resnet1"), mid)).transpose()?,
                refine: r.residual(&at("resnet2"), mid)?,
                up: r.spread(&at("deconv"), mid, 2, false)?,
                out: r.lin(&at("out_conv"), mid, mid, true)?,
            })
        }).collect::<Result<_, String>>()?;
        let head = (
            r.conv3("head.0", mid, mid / 2, 1, true)?, r.spread("head.1", mid / 2, 2, true)?,
            r.conv3("head.2", mid / 2, 32, 1, true)?, r.lin("head.4", 32, 1, true)?,
        );
        let read = r.read.into_inner();
        if let Some(left) = st.names().find(|n| !read.contains(*n)) {
            return Err(format!("Depth Pro 2: this file also has '{left}', which this reader does not know"));
        }
        ctx.flush();
        Ok(DepthPro2 {
            ctx: ctx.clone(), dim, heads: dim / 64, taps, across: across.into_iter().collect(), patch,
            prefix: Tensor::from_vec(ctx, &first, &[PREFIX, dim]), blocks, narrow, grow, shrink, convs, fusions, head,
        })
    }

    /// `[tokens, 32]` cosines and sines: a row of none for each of `PREFIX` tokens, then the patches of `frames`
    /// equal grids. The row's angle fills the first half of a head's pairs, the column's the second.
    fn turns(&self, gh: usize, gw: usize, frames: usize) -> (Tensor, Tensor) {
        let half = 32;
        let periods: Vec<f32> = (0..half / 2).map(|i| 100f32.powf(2.0 * i as f32 / half as f32)).collect();
        let long = gh.max(gw) as f32;
        let at = |i: usize| 2.0 * ((i as f32 + 0.5) / long) - 1.0;
        let (mut cos, mut sin) = (vec![1f32; PREFIX * half], vec![0f32; PREFIX * half]);
        for _ in 0..frames {
            for i in 0..gh * gw {
                for x in [at(i / gw), at(i % gw)] {
                    for p in &periods {
                        let angle = std::f32::consts::TAU * x / p;
                        cos.push(angle.cos());
                        sin.push(angle.sin());
                    }
                }
            }
        }
        let shape = [PREFIX + frames * gh * gw, half];
        (Tensor::from_vec(&self.ctx, &cos, &shape), Tensor::from_vec(&self.ctx, &sin, &shape))
    }

    fn block(&self, b: &Block, x: &Tensor, (cos, sin): &(Tensor, Tensor)) -> Tensor {
        let (d, h) = (self.dim, self.heads);
        let norm = |x: &Tensor, n: &Lin| x.layernorm(&n.w, n.b.as_ref().expect("a norm has both"), EPS);
        let all = b.qkv.of(&norm(x, &b.ln1));
        let part = |i: usize| all.narrow(1, i * d, d);
        let (q, k) = (part(0).rope_with_table(cos, sin, h, 64, false), part(1).rope_with_table(cos, sin, h, 64, false));
        let seen = ferric_tensor::nn::look_at_all(&q, &k, &part(2).contiguous(), h);
        let x = x.add(&b.proj.of(&seen).mul(&b.g1));
        x.add(&b.fc2.of(&b.fc1.of(&norm(&x, &b.ln2)).gelu()).mul(&b.g2))
    }

    /// The patch rows of every frame after each of the four tapped blocks, `[frame][level]`, from rows of
    /// normalised pixels.
    fn encode(&self, frames: &[Tensor], gh: usize, gw: usize) -> Vec<Vec<Tensor>> {
        let (n, many) = (gh * gw, frames.len());
        let alone = self.turns(gh, gw, 1);
        let together = if many > 1 { self.turns(gh, gw, many) } else { alone.clone() };
        let mut x: Vec<Tensor> = frames.iter().map(|f| self.prefix.cat(&self.patch.of(f), 0)).collect();
        let mut taps = vec![Vec::new(); many];
        for (i, b) in self.blocks.iter().enumerate() {
            ferric_tensor::batch(&self.ctx, || {
                if self.across.contains(&i) {
                    let first = |t: &Tensor| t.narrow(0, 0, PREFIX);
                    let mean = x[1..].iter().fold(first(&x[0]).contiguous(), |sum, t| sum.add(&first(t)));
                    let mean = mean.mul(&mean.scalar(1.0 / many as f32));
                    let all = x.iter().fold(mean, |all, t| all.cat(&t.narrow(0, PREFIX, n), 0));
                    let out = self.block(b, &all, &together);
                    x = x.iter().enumerate().map(|(f, t)| first(t).cat(&out.narrow(0, PREFIX + f * n, n), 0)).collect();
                } else {
                    x = x.iter().map(|t| self.block(b, t, &alone)).collect();
                }
                if self.taps.contains(&i) {
                    for (f, t) in x.iter().enumerate() { taps[f].push(t.narrow(0, PREFIX, n).contiguous()); }
                }
            });
            self.let_go(many * n);
        }
        taps
    }

    /// One frame's tapped rows to its values, `[16 gh, 16 gw, 1]`.
    fn decode(&self, taps: &[Tensor], gh: usize, gw: usize) -> Tensor {
        let level = |i: usize| {
            let x = self.narrow[i].of(&taps[i]);
            let x = x.reshape(&[gh, gw, x.shape[1]]);
            let x = match &self.grow[i] { Some(up) => up.of(&x), None => x };
            self.convs[i].of(&if i == 3 { self.shrink.of(&x) } else { x })
        };
        let mut x = ferric_tensor::batch(&self.ctx, || level(3));
        for i in (0..4).rev() {
            let f = &self.fusions[i];
            x = ferric_tensor::batch(&self.ctx, || {
                if let Some(skip) = &f.skip { x = x.add(&skip.of(&level(i))); }
                let x = f.up.of(&f.refine.of(&x));
                let (h, w, c) = (x.shape[0], x.shape[1], x.shape[2]);
                f.out.of(&x.reshape(&[h * w, c])).reshape(&[h, w, c])
            });
            self.let_go(gh * gw);
        }
        ferric_tensor::batch(&self.ctx, || {
            let x = self.head.2.of(&self.head.1.of(&self.head.0.of(&x))).relu();
            let (h, w) = (x.shape[0], x.shape[1]);
            self.head.3.of(&x.reshape(&[h * w, 32])).relu().reshape(&[h, w, 1])
        })
    }

    /// Wait for the work so far where a picture is large, so that the memory of one step serves the next.
    fn let_go(&self, patches: usize) { if patches > 4096 { self.ctx.flush(); } }

    /// Whether a picture of this size goes through: its widest layer, 32 numbers a pixel, has to fit one binding.
    pub fn takes(&self, w: usize, h: usize) -> Result<(), String> {
        let pixels = w.next_multiple_of(MULTIPLE) as u64 * h.next_multiple_of(MULTIPLE) as u64;
        let most = u64::from(self.ctx.device.limits().max_storage_buffer_binding_size).min(self.ctx.device.limits().max_buffer_size) / 128;
        if pixels <= most { return Ok(()); }
        Err(format!("a picture of {w}x{h} is larger than this machine's graphics chip takes in one piece ({:.0} megapixels); send a smaller one", most as f64 / 1e6))
    }

    /// Inverse depth over focal length for every pixel, row by row, of one picture or of the frames of one clip
    /// (all of one size, which look at one another).
    pub async fn infer(&self, frames: &[&Rgb8]) -> Result<Vec<Vec<f32>>, String> {
        let first = frames.first().ok_or("no picture")?;
        let (w, h) = (first.w, first.h);
        if w == 0 || h == 0 || frames.iter().any(|f| (f.w, f.h) != (w, h) || f.px.len() != w * h * 3) {
            return Err("the frames of a clip must be whole and of one size".into());
        }
        let (gh, gw) = (h.next_multiple_of(MULTIPLE) / PATCH, w.next_multiple_of(MULTIPLE) / PATCH);
        let rows: Vec<Tensor> = frames.iter()
            .map(|f| Tensor::from_vec(&self.ctx, &patches(f, gh, gw), &[gh * gw, 3 * PATCH * PATCH])).collect();
        let mut out = Vec::with_capacity(frames.len());
        for taps in self.encode(&rows, gh, gw) {
            let all = self.decode(&taps, gh, gw).to_vec().await;
            out.push(all.chunks_exact(gw * PATCH).take(h).flat_map(|row| &row[..w]).copied().collect());
        }
        Ok(out)
    }

    /// The tapped rows of one picture, for a comparison stage by stage.
    pub async fn taps(&self, img: &Rgb8) -> Vec<Vec<f32>> {
        let (gh, gw) = (img.h.next_multiple_of(MULTIPLE) / PATCH, img.w.next_multiple_of(MULTIPLE) / PATCH);
        let rows = Tensor::from_vec(&self.ctx, &patches(img, gh, gw), &[gh * gw, 3 * PATCH * PATCH]);
        let mut out = Vec::new();
        for t in &self.encode(&[rows], gh, gw)[0] { out.push(t.to_vec().await); }
        out
    }
}

/// Normalised pixels, a row per patch: channel, then row, then column. Past its edge a picture repeats its last pixel.
fn patches(img: &Rgb8, gh: usize, gw: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(gh * gw * 3 * PATCH * PATCH);
    for i in 0..gh * gw {
        for c in 0..3 {
            for p in 0..PATCH * PATCH {
                let y = (i / gw * PATCH + p / PATCH).min(img.h - 1);
                let x = (i % gw * PATCH + p % PATCH).min(img.w - 1);
                out.push((f32::from(img.px[(y * img.w + x) * 3 + c]) / 255.0 - MEAN[c]) / STD[c]);
            }
        }
    }
    out
}

/// Metres along the camera's view, from a value and the focal length in pixels of a picture `width` wide. What is
/// infinitely far, such as sky, stays so.
#[must_use]
pub fn metres(value: f32, focal_px: f32, width: usize) -> f32 { focal_px / (width as f32 * value) }

/// A 35 mm-equivalent focal length, as cameras write it into a photo, in pixels of a picture of this size.
#[must_use]
pub fn focal_px(mm35: f32, w: usize, h: usize) -> f32 { mm35 * (w as f32).hypot(h as f32) / 36f32.hypot(24.0) }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_past_its_edge_repeats_its_last_pixel() {
        let img = Rgb8 { w: 17, h: 1, px: (0..51).collect() };
        let rows = patches(&img, 2, 2);
        assert_eq!(rows.len(), 4 * 768);
        let value = |p: usize, c: usize| (p as f32 / 255.0 - MEAN[c]) / STD[c];
        // The second patch starts at column 16, the last there is; the third is all below the picture.
        assert_eq!((rows[768], rows[768 + 15], rows[768 + 256]), (value(48, 0), value(48, 0), value(49, 1)));
        assert_eq!(rows[2 * 768 + 3], value(9, 0));
    }

    #[test]
    fn metres_need_the_focal_length() {
        assert_eq!(metres(0.5, 1000.0, 1000), 2.0);
        assert_eq!(metres(0.0, 1000.0, 1000), f32::INFINITY);
        // The whole of a 3:2 frame is the whole of a film frame.
        assert!((focal_px(36.0, 3600, 2400) - 3600.0).abs() < 0.01);
    }

    #[test]
    fn a_folder_is_known_by_its_settings() {
        let one = serde_json::json!({"backbone_preset": "vit_small_patch16_dinov3", "dims_reassemble": [48], "cross_frame_blocks": [5]});
        assert!(is_family(&one));
        assert!(!is_family(&serde_json::json!({"model_type": "llama"})));
    }
}
