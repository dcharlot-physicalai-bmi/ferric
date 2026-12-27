//! From latents (100 rows of 64 numbers for a second) to 48,000 samples: six times a snake and a transposed convolution,
//! each followed by three residual units. Everything in it is causal, so a speech made in pieces is the speech made at
//! once, given what every convolution still remembers ([`Past`]).

use super::Folder;
use ferric_core::Context;
use ferric_tensor::mlxq::stack::breathe;
use ferric_tensor::wave::{snake_and_before, snake_depthwise, snake_mix};
use ferric_tensor::{batch, Tensor};
use std::sync::Arc;

/// Rows made in one go. Every sixteen of them need some 200 MB until they are done, and with 64 a dispatch would come to
/// the most workgroups it may have.
const MOST: usize = 32;
/// How far apart the taps of a block's three units are.
const APART: [usize; 3] = [1, 3, 9];
const TAPS: usize = 7;

struct Unit { before: Tensor, along: (Tensor, Tensor), between: Tensor, across: (Tensor, Tensor) }
struct Stage { scale: Tensor, shift: Tensor, snake: Tensor, up: (Tensor, Tensor), stride: usize, units: Vec<Unit> }
pub struct Vocoder { ctx: Arc<Context>, enter: [(Tensor, Tensor); 2], stages: Vec<Stage>, last: (Tensor, Tensor, f32), width: usize, held: usize }

/// The rows each convolution looks back on.
pub struct Past { enter: Tensor, stages: Vec<(Tensor, Vec<Tensor>)>, last: Tensor }

impl Vocoder {
    pub fn open(f: &Folder, width: usize, rates: &[usize]) -> Result<Vocoder, String> {
        let shape = |n: &str| f.st.info(n).map(|i| i.shape.clone()).ok_or_else(|| format!("the vocoder has no tensor {n}"));
        let (mut held, ctx) = (0, &f.ctx);
        let mut get = |n: &str, want: &[usize]| { held += 4 * want.iter().product::<usize>(); f.tensor(n, want) };
        // `[out, 1, in]` in the file, `[in, out]` for a product.
        let turned = |t: Tensor, i: usize, o: usize| t.reshape(&[o, i]).transpose(0, 1).contiguous();
        let mut c = shape("in1.w")?[0];
        let enter = [(get("in0.w", &[width, TAPS])?, get("in0.b", &[width])?), (turned(get("in1.w", &[c, width])?, width, c), get("in1.b", &[c])?)];
        let mut stages = Vec::new();
        for (i, s) in rates.iter().enumerate() {
            let o = shape(&format!("b{i}.up_b"))?.iter().product::<usize>();
            let w = get(&format!("b{i}.up_w"), &[o, 2 * s, c])?;
            // The `2 * stride` rows an input reaches, as two halves: its own, and those of the input after it.
            let up = w.reshape(&[o, 2, *s, c]).transpose(0, 1).transpose(1, 3).contiguous().reshape(&[2 * c, s * o]);
            let bias = get(&format!("b{i}.up_b"), &[o])?.broadcast_to(&[*s, o]).contiguous().reshape(&[s * o]);
            let mut part = |n: &str| get(&format!("b{i}.{n}"), &[c]);
            let (scale, shift, snake) = (part("sr_scale")?, part("sr_bias")?, part("up_a")?);
            let units = (0..APART.len()).map(|j| {
                let mut part = |n: &str, shape: &[usize]| get(&format!("b{i}.r{j}.{n}"), shape);
                Ok(Unit { before: part("a0", &[o])?, along: (part("w1", &[o, TAPS])?, part("b1", &[o])?), between: part("a2", &[o])?, across: (turned(part("w3", &[o, o])?, o, o), part("b3", &[o])?) })
            }).collect::<Result<_, String>>()?;
            stages.push(Stage { scale, shift, snake, up: (up, bias), stride: *s, units });
            c = o;
        }
        let last = (get("out.a", &[c])?, get("out.w", &[TAPS, c])?, f.floats("out.b", 1)?[0]);
        Ok(Vocoder { ctx: ctx.clone(), enter, stages, last, width, held })
    }

    pub fn bytes(&self) -> usize { self.held }

    /// Silence.
    pub fn start(&self) -> Past {
        let none = |rows: usize, c: usize| Tensor::zeros(&self.ctx, &[rows, c]);
        let c = self.last.0.numel();
        Past { enter: none(TAPS - 1, self.width), last: none(TAPS - 1, c), stages: self.stages.iter().map(|s| {
            (none(1, s.snake.numel()), s.units.iter().zip(APART).map(|(u, d)| none((TAPS - 1) * d, u.before.numel())).collect())
        }).collect() }
    }

    /// The samples of the next `[t * width]` numbers.
    pub fn go_on(&self, latents: &[f32], past: &mut Past) -> Vec<f32> {
        latents.chunks(MOST * self.width).flat_map(|l| { let p = batch(&self.ctx, || self.piece(l, past)); pollster::block_on(p.to_vec()) }).collect()
    }

    fn piece(&self, latents: &[f32], past: &mut Past) -> Tensor {
        /// The past in front of `x`, and what of both is the past from here on.
        fn behind(past: &mut Tensor, x: &Tensor) -> Tensor {
            let (n, all) = (past.shape[0], past.cat(x, 0));
            *past = all.narrow(0, all.shape[0] - n, n).contiguous();
            all
        }
        let x = Tensor::from_vec(&self.ctx, latents, &[latents.len() / self.width, self.width]);
        let [first, second] = &self.enter;
        let mut x = snake_depthwise(&behind(&mut past.enter, &x), &first.0, &first.1, 1, None).matmul_and_bias(&second.0, Some(&second.1));
        for (s, (before, units)) in self.stages.iter().zip(&mut past.stages) {
            let (t, c) = (x.shape[0], x.shape[1]);
            let y = snake_and_before(&x, &s.scale, &s.shift, &s.snake, before);
            *before = y.narrow(0, t - 1, 1).narrow(1, 0, c).contiguous();
            let y = y.matmul_and_bias(&s.up.0, Some(&s.up.1));
            x = y.reshape(&[t * s.stride, y.shape[1] / s.stride]);
            for ((u, d), before) in s.units.iter().zip(APART).zip(units) {
                let y = snake_depthwise(&behind(before, &x), &u.along.0, &u.along.1, d, Some((&u.before, &u.between)));
                x = x.add(&y.matmul_and_bias(&u.across.0, Some(&u.across.1)));
            }
            breathe(&self.ctx);
        }
        snake_mix(&behind(&mut past.last, &x), &self.last.0, &self.last.1, self.last.2)
    }
}

/// The definition, for [`super::tests`]: `x [t][c]` by weights as they lie in the file.
#[cfg(test)]
pub(super) fn plainly(w: &dyn Fn(&str) -> Vec<f64>, rates: &[usize], latents: &[f64]) -> Vec<f64> {
    let snake = |x: f64, a: f64| x + (a * x).sin().powi(2) / (a + 1e-9);
    let depthwise = |x: &[f64], w: &[f64], b: &[f64], d: usize| -> Vec<f64> {
        let c = b.len();
        (0..x.len()).map(|i| b[i % c] + (0..TAPS).map(|j| { let back = (TAPS - 1 - j) * d * c; if i >= back { x[i - back] * w[i % c * TAPS + j] } else { 0.0 } }).sum::<f64>()).collect()
    };
    let across = |x: &[f64], w: &[f64], b: &[f64]| -> Vec<f64> {
        let i = w.len() / b.len();
        x.chunks(i).flat_map(|r| w.chunks(i).zip(b).map(move |(w, b)| b + r.iter().zip(w).map(|(x, w)| x * w).sum::<f64>())).collect()
    };
    let snaked = |x: &[f64], a: &[f64]| -> Vec<f64> { x.iter().enumerate().map(|(i, x)| snake(*x, a[i % a.len()])).collect() };
    let mut x = across(&depthwise(latents, &w("in0.w"), &w("in0.b"), 1), &w("in1.w"), &w("in1.b"));
    for (i, s) in rates.iter().enumerate() {
        let of = |n: &str| w(&format!("b{i}.{n}"));
        let (scale, shift, kernel, bias) = (of("sr_scale"), of("sr_bias"), of("up_w"), of("up_b"));
        let (c, o) = (scale.len(), bias.len());
        x = snaked(&x.iter().enumerate().map(|(i, x)| x * scale[i % c] + shift[i % c]).collect::<Vec<_>>(), &of("up_a"));
        let t = x.len() / c;
        let mut y = vec![0.0; (t + 1) * s * o];
        for (at, x) in x.chunks(c).enumerate() { for k in 0..2 * s { for o1 in 0..o { y[(at * s + k) * o + o1] += (0..c).map(|c1| x[c1] * kernel[(o1 * 2 * s + k) * c + c1]).sum::<f64>(); } } }
        y.truncate(t * s * o);
        x = y.iter().enumerate().map(|(i, y)| y + bias[i % o]).collect();
        for (j, d) in APART.into_iter().enumerate() {
            let of = |n: &str| w(&format!("b{i}.r{j}.{n}"));
            let y = across(&snaked(&depthwise(&snaked(&x, &of("a0")), &of("w1"), &of("b1"), d), &of("a2")), &of("w3"), &of("b3"));
            for (x, y) in x.iter_mut().zip(y) { *x += y; }
        }
    }
    let (a, kernel, b) = (w("out.a"), w("out.w"), w("out.b")[0]);
    let (x, c) = (snaked(&x, &a), a.len());
    (0..x.len() / c).map(|t| (b + (0..TAPS).filter(|j| t + j + 1 >= TAPS).map(|j| (0..c).map(|c1| x[(t + j + 1 - TAPS) * c + c1] * kernel[j * c + c1]).sum::<f64>()).sum::<f64>()).tanh()).collect()
}
