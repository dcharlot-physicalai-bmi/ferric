//! **What a vocoder does that nothing else here does**: the snake `x + sin²(a x) / a` around a causal depthwise
//! convolution, and the rows a transposed convolution lays over each other. All on `[time, channels]`, all causal: the
//! caller puts the samples before the first one in front, so a sound can be made in pieces.
//!
//! The sine is worked out here. WGSL promises an absolute error of 2^-11 for the device's own, which is a hundred
//! times what single precision can do and would be heard as noise under a quiet voice.

use crate::{empty, run, unibuf, work, Tensor};

const SNAKE: &str = "
fn snake(x: vec4<f32>, a: vec4<f32>) -> vec4<f32> {
    let u = a * x;
    let n = round(u * 0.318309886);
    let r = (u - n * 3.14159274) + n * 8.74227766e-8;
    let q = r * r;
    let s = r * (1.0 + q * (-0.166666667 + q * (8.33333333e-3 + q * (-1.98412698e-4 + q * (2.75573192e-6 - q * 2.50521084e-8)))));
    return x + s * s / (a + 1e-9);
}
";

/// `snake(x * scale + shift, a)`, each row followed by the one before it: `[t, c]` to `[t, 2c]`. `before` `[c]` is what
/// the row before the first one came to, nothing at a sound's start. A transposed convolution over twice its stride
/// is then one matrix product.
pub fn snake_and_before(x: &Tensor, scale: &Tensor, shift: &Tensor, a: &Tensor, before: &Tensor) -> Tensor {
    let x = x.contiguous();
    let (t, c) = (x.shape[0], x.shape[1]);
    assert!(c.is_multiple_of(4) && [scale, shift, a, before].iter().all(|v| v.numel() == c));
    let out = empty(&x.ctx, 2 * t * c);
    let src = format!("
@group(0) @binding(0) var<storage,read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> scale: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> shift: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read> a: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read> before: array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> out: array<vec4<f32>>;
@group(0) @binding(6) var<uniform> d: vec4<u32>;
{SNAKE}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let c = id.x; let t = id.y; let q = d.y;
    if (c >= q || t >= d.x) {{ return; }}
    let y = snake(x[t * q + c] * scale[c] + shift[c], a[c]);
    out[2u * t * q + c] = y;
    if (t + 1u < d.x) {{ out[(2u * t + 3u) * q + c] = y; }}
    if (t == 0u) {{ out[q + c] = before[c]; }}
}}
");
    let b = [scale, shift, a, before].map(|v| v.contiguous());
    work(t * c * 8);
    run(&x.ctx, &src, "snake_and_before", &[&x.buf, &b[0].buf, &b[1].buf, &b[2].buf, &b[3].buf, &out, &unibuf(&x.ctx, &[t as u32, c as u32 / 4, 0, 0])],
        ((c / 4).div_ceil(64) as u32, t as u32, 1));
    Tensor::from_parts(&x.ctx, out, vec![t, 2 * c])
}

/// A causal convolution of every channel by itself, a snake before it and one after: `x [(taps - 1) * apart + t, c]` with
/// the past in front, `w [c, taps]`, `b [c]`, `snakes` the `a [c]` of either.
pub fn snake_depthwise(x: &Tensor, w: &Tensor, b: &Tensor, apart: usize, snakes: Option<(&Tensor, &Tensor)>) -> Tensor {
    let x = x.contiguous();
    let (c, taps) = (w.shape[0], w.shape[1]);
    let past = (taps - 1) * apart;
    let t = x.shape[0] - past;
    assert!(t > 0 && x.shape[1] == c && b.numel() == c && c.is_multiple_of(4));
    let out = empty(&x.ctx, t * c);
    let one = if snakes.is_none() { x.scalar(1.0).broadcast_to(&[c]) } else { x.clone() };
    let (a, z) = snakes.unwrap_or((&one, &one));
    let (into, last) = if snakes.is_some() { ("snake(x[(t + j * d.w) * q + c], a[c])", "snake(y, z[c])") } else { ("x[(t + j * d.w) * q + c]", "y + 0.0 * (a[c] + z[c])") };
    // By tap and then by channel, so that four channels are one read.
    let turned = w.transpose(0, 1).contiguous();
    let src = format!("
@group(0) @binding(0) var<storage,read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> b: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read> a: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read> z: array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> out: array<vec4<f32>>;
@group(0) @binding(6) var<uniform> d: vec4<u32>;
{SNAKE}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.y * {across}u + id.x; let q = d.y; let t = i / q; let c = i % q;
    if (t >= d.x) {{ return; }}
    var y = b[c];
    for (var j = 0u; j < d.z; j = j + 1u) {{ y = y + w[j * q + c] * {into}; }}
    out[i] = {last};
}}
", across = 64 * 1024);
    work(t * c * taps * 8);
    let n = t * c / 4;
    run(&x.ctx, &src, "snake_depthwise", &[&x.buf, &turned.buf, &b.contiguous().buf, &a.contiguous().buf, &z.contiguous().buf, &out, &unibuf(&x.ctx, &[t as u32, c as u32 / 4, taps as u32, apart as u32])],
        (n.div_ceil(64).min(1024) as u32, n.div_ceil(64 * 1024) as u32, 1));
    Tensor::from_parts(&x.ctx, out, vec![t, c])
}

/// The last convolution, all channels into one: `tanh(Σ w[j, c] snake(x[t + j, c], a[c]) + b)`, `x [taps - 1 + t, c]`.
pub fn snake_mix(x: &Tensor, a: &Tensor, w: &Tensor, b: f32) -> Tensor {
    let x = x.contiguous();
    let (taps, c) = (w.shape[0], w.shape[1]);
    let t = x.shape[0] + 1 - taps;
    assert!(x.shape[1] == c && a.numel() == c && c.is_multiple_of(4));
    let out = empty(&x.ctx, t);
    let src = format!("
@group(0) @binding(0) var<storage,read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> a: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> d: vec4<u32>;
{SNAKE}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let t = id.x; let q = d.y;
    if (t >= d.x) {{ return; }}
    var y = bitcast<f32>(d.w);
    for (var j = 0u; j < d.z; j = j + 1u) {{ for (var c = 0u; c < q; c = c + 1u) {{ y = y + dot(w[j * q + c], snake(x[(t + j) * q + c], a[c])); }} }}
    out[t] = tanh(clamp(y, -20.0, 20.0));
}}
");
    work(t * c * taps * 8);
    run(&x.ctx, &src, "snake_mix", &[&x.buf, &w.contiguous().buf, &a.contiguous().buf, &out, &unibuf(&x.ctx, &[t as u32, c as u32 / 4, taps as u32, b.to_bits()])], (t.div_ceil(64) as u32, 1, 1));
    Tensor::from_parts(&x.ctx, out, vec![t])
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::Context;
    use std::sync::Arc;

    fn ctx() -> Option<Arc<Context>> { pollster::block_on(Context::new()).ok().map(Arc::new) }
    fn some(s: &mut u32, n: usize, by: f32) -> Vec<f32> {
        (0..n).map(|_| { *s = s.wrapping_mul(1664525).wrapping_add(1013904223); by * ((*s >> 8) as f32 / (1u32 << 23) as f32 - 1.0) }).collect()
    }
    fn snake(x: f64, a: f64) -> f64 { x + (a * x).sin().powi(2) / (a + 1e-9) }
    fn close(what: &str, got: &Tensor, want: &[f64]) {
        let got = pollster::block_on(got.to_vec());
        assert_eq!(got.len(), want.len(), "{what}");
        let size = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        let off = got.iter().zip(want).map(|(g, w)| (*g as f64 - w).abs()).fold(0f64, f64::max);
        assert!(size > 0.0 && off < 4e-6 * size, "{what}: off by {off:.2e} of {size:.2e}");
    }

    #[test]
    fn the_vocoders_kernels_are_their_definitions() {
        let Some(ctx) = ctx() else { return };
        let mut s = 7;
        let t = |v: &[f32], shape: &[usize]| Tensor::from_vec(&ctx, v, shape);
        for (rows, c, apart) in [(5, 64, 1), (300, 16, 9), (3, 260, 3), (9000, 32, 3)] {
            let taps = 7;
            let past = (taps - 1) * apart;
            // Large enough that the argument of the sine goes round several times.
            let x = some(&mut s, (past + rows) * c, 6.0);
            let (a, z): (Vec<f32>, Vec<f32>) = (some(&mut s, c, 1.0).iter().map(|v| 2.0 + v).collect(), some(&mut s, c, 1.0).iter().map(|v| 1.5 + v).collect());
            let (w, b) = (some(&mut s, c * taps, 0.3), some(&mut s, c, 0.5));
            let conv = |i: usize, ch: usize, before: &dyn Fn(f64, usize) -> f64| b[ch] as f64 + (0..taps).map(|j| w[ch * taps + j] as f64 * before(x[(i + j * apart) * c + ch] as f64, ch)).sum::<f64>();
            let want: Vec<f64> = (0..rows * c).map(|i| snake(conv(i / c, i % c, &|v, ch| snake(v, a[ch] as f64)), z[i % c] as f64)).collect();
            let plain: Vec<f64> = (0..rows * c).map(|i| conv(i / c, i % c, &|v, _| v)).collect();
            let (xt, wt, bt, at, zt) = (t(&x, &[past + rows, c]), t(&w, &[c, taps]), t(&b, &[c]), t(&a, &[c]), t(&z, &[c]));
            close("snaked depthwise", &snake_depthwise(&xt, &wt, &bt, apart, Some((&at, &zt))), &want);
            close("depthwise", &snake_depthwise(&xt, &wt, &bt, apart, None), &plain);

            let (scale, shift, before) = (some(&mut s, c, 1.0), some(&mut s, c, 1.0), some(&mut s, c, 1.0));
            let n = past + rows;
            let y = |i: usize, ch: usize| snake(x[i * c + ch] as f64 * scale[ch] as f64 + shift[ch] as f64, a[ch] as f64);
            let want: Vec<f64> = (0..n).flat_map(|i| (0..2 * c).map(move |j| (i, j))).map(|(i, j)| if j < c { y(i, j) } else if i > 0 { y(i - 1, j - c) } else { before[j - c] as f64 }).collect();
            close("a row and the one before", &snake_and_before(&xt, &t(&scale, &[c]), &t(&shift, &[c]), &at, &t(&before, &[c])), &want);

            let mix = some(&mut s, taps * c, 0.02);
            let want: Vec<f64> = (0..n + 1 - taps).map(|i| (0.1f32 as f64 + (0..taps * c).map(|j| mix[j] as f64 * snake(x[i * c + j] as f64, a[j % c] as f64)).sum::<f64>()).tanh()).collect();
            close("mixed down", &snake_mix(&xt, &at, &t(&mix, &[taps, c]), 0.1), &want);
        }
    }
}
