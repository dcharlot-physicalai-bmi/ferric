//! **The heavy steps of a network that looks at pictures, four numbers at a time**: convolution, matrix product, and
//! attention in which every query looks at every key.
//!
//! One lane works on 4 places by 4 channels at once, so that each weight and each input it reads is used four times. The
//! general kernels work out one number per lane and read everything again for each.
use crate::{Tensor, empty, run, unibuf, work};
use std::borrow::Cow;

/// `x` `[n, h, w, c]` by weights `[kh, kw, c, o]` and a bias for each `o`, both channel counts multiples of four.
const CONV: &str = r#"
struct Info { h: u32, w: u32, c4: u32, o4: u32, kh: u32, kw: u32, ho: u32, wo: u32, sh: u32, sw: u32, ph: i32, pw: i32 }
@group(0) @binding(0) var<storage,read>       x: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read>       wt: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> out: array<vec4<f32>>;
@group(0) @binding(3) var<uniform>            I: Info;
@group(0) @binding(4) var<storage,read>       bias: array<vec4<f32>>;  // [o], or nothing but zeros
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let oc = gid.x % I.o4; let x0 = gid.x / I.o4 * 4u;
    if (x0 >= I.wo) { return; }
    let yo = gid.y % I.ho; let pic = gid.y / I.ho;
    let left = vec4<i32>(vec4<u32>(x0, x0 + 1u, x0 + 2u, x0 + 3u) * I.sw) - I.pw;
    var a = bias[oc]; var b = a; var c = a; var d = a;
    for (var ky = 0u; ky < I.kh; ky = ky + 1u) {
        let yi = i32(yo * I.sh + ky) - I.ph;
        if (yi < 0 || yi >= i32(I.h)) { continue; }
        for (var kx = 0u; kx < I.kw; kx = kx + 1u) {
            let xi = left + i32(kx);
            // Outside the picture there is nothing: a place is read from its edge and counts for zero.
            let in = select(vec4<f32>(0.0), vec4<f32>(1.0), (xi >= vec4<i32>(0)) & (xi < vec4<i32>(i32(I.w))));
            let at = ((pic * I.h + u32(yi)) * I.w + vec4<u32>(clamp(xi, vec4<i32>(0), vec4<i32>(i32(I.w) - 1)))) * I.c4;
            let wb = (ky * I.kw + kx) * I.c4 * 4u * I.o4 + oc;
            for (var ci = 0u; ci < I.c4; ci = ci + 1u) {
                let r = wb + ci * 4u * I.o4;
                let m = mat4x4<f32>(wt[r], wt[r + I.o4], wt[r + 2u * I.o4], wt[r + 3u * I.o4]);
                a = a + m * (x[at.x + ci] * in.x); b = b + m * (x[at.y + ci] * in.y);
                c = c + m * (x[at.z + ci] * in.z); d = d + m * (x[at.w + ci] * in.w);
            }
        }
    }
    let o = (gid.y * I.wo + x0) * I.o4 + oc;
    out[o] = a;
    if (x0 + 1u < I.wo) { out[o + I.o4] = b; }
    if (x0 + 2u < I.wo) { out[o + 2u * I.o4] = c; }
    if (x0 + 3u < I.wo) { out[o + 3u * I.o4] = d; }
}
"#;

/// One workgroup is one head of `QN` queries. It goes through the keys 32 at a time: scores, 4 queries by 4 keys a lane;
/// the largest of them for each query; their exponentials relative to it; and the values so weighted, 8 queries by 4
/// columns a lane. What comes out is joined to what came before, so no table of all scores exists. A query's bits do
/// not depend on the queries beside it.
const LOOK: &str = r#"
struct Info { tq: u32, tk: u32, scale: f32, pad: u32 }
@group(0) @binding(0) var<storage,read>       q: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read>       k: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read>       v: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> out: array<vec4<f32>>;
@group(0) @binding(4) var<uniform>            I: Info;
const NH = __NH__u; const H4 = __H4__u; const S = __S__u;
const W = H4 * S; const QG = 2u * S; const QN = 4u * QG; const KEYS = 32u; const PARTS = H4 / 2u;
const LEAST = -1.0e30;
var<workgroup> qs: array<vec4<f32>, __QS__>;   // [H4][QN]
var<workgroup> p: array<vec4<f32>, __P__>;     // [KEYS][QG], four queries each
var<workgroup> top: array<vec4<f32>, __W__>;   // [PARTS][QG]
fn largest(g: u32) -> vec4<f32> {
    var m = top[g];
    for (var j = 1u; j < PARTS; j = j + 1u) { m = max(m, top[j * QG + g]); }
    return m;
}
@compute @workgroup_size(__W__)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let h = wg.x; let row0 = wg.y * QN;
    for (var i = t; i < H4 * QN; i = i + W) { qs[i] = q[(min(row0 + i % QN, I.tq - 1u) * NH + h) * H4 + i / QN]; }
    workgroupBarrier();
    let c = t % H4; let g0 = t / H4 * 2u; let g1 = g0 + 1u;
    var m0 = vec4<f32>(LEAST); var m1 = m0;
    var l0 = vec4<f32>(0.0); var l1 = l0;
    var a = mat4x4<f32>(); var b = mat4x4<f32>();
    for (var k0 = 0u; k0 < I.tk; k0 = k0 + KEYS) {
        for (var i = t; i < QG * (KEYS / 4u); i = i + W) {
            let g = i % QG; let kk = i / QG * 4u; let first = k0 + kk;
            let at = (min(vec4<u32>(first, first + 1u, first + 2u, first + 3u), vec4<u32>(I.tk - 1u)) * NH + h) * H4;
            var r0 = vec4<f32>(0.0); var r1 = r0; var r2 = r0; var r3 = r0;
            for (var e = 0u; e < H4; e = e + 1u) {
                let f = e * QN + g * 4u;
                let m = mat4x4<f32>(qs[f], qs[f + 1u], qs[f + 2u], qs[f + 3u]);
                r0 = r0 + k[at.x + e] * m; r1 = r1 + k[at.y + e] * m; r2 = r2 + k[at.z + e] * m; r3 = r3 + k[at.w + e] * m;
            }
            let o = kk * QG + g;
            p[o] = r0 * I.scale;
            p[o + QG] = select(vec4<f32>(LEAST), r1 * I.scale, first + 1u < I.tk);
            p[o + 2u * QG] = select(vec4<f32>(LEAST), r2 * I.scale, first + 2u < I.tk);
            p[o + 3u * QG] = select(vec4<f32>(LEAST), r3 * I.scale, first + 3u < I.tk);
            if (first >= I.tk) { p[o] = vec4<f32>(LEAST); }
        }
        workgroupBarrier();
        let g = t % QG;
        var m = vec4<f32>(LEAST);
        for (var j = t / QG; j < KEYS; j = j + PARTS) { m = max(m, p[j * QG + g]); }
        top[t] = m;
        workgroupBarrier();
        m = largest(g);
        for (var j = t / QG; j < KEYS; j = j + PARTS) { p[j * QG + g] = exp(p[j * QG + g] - m); }
        workgroupBarrier();
        var s0 = vec4<f32>(0.0); var s1 = s0;
        var na = mat4x4<f32>(); var nb = mat4x4<f32>();
        for (var j = 0u; j < min(KEYS, I.tk - k0); j = j + 1u) {
            let x = v[((k0 + j) * NH + h) * H4 + c];
            let w0 = p[j * QG + g0]; let w1 = p[j * QG + g1];
            s0 = s0 + w0; s1 = s1 + w1;
            na = na + mat4x4<f32>(x * w0.x, x * w0.y, x * w0.z, x * w0.w);
            nb = nb + mat4x4<f32>(x * w1.x, x * w1.y, x * w1.z, x * w1.w);
        }
        let c0 = largest(g0); let c1 = largest(g1);
        let n0 = max(m0, c0); let n1 = max(m1, c1);
        let f0 = exp(m0 - n0); let e0 = exp(c0 - n0); let f1 = exp(m1 - n1); let e1 = exp(c1 - n1);
        l0 = l0 * f0 + s0 * e0; l1 = l1 * f1 + s1 * e1;
        a = mat4x4<f32>(a[0] * f0.x + na[0] * e0.x, a[1] * f0.y + na[1] * e0.y, a[2] * f0.z + na[2] * e0.z, a[3] * f0.w + na[3] * e0.w);
        b = mat4x4<f32>(b[0] * f1.x + nb[0] * e1.x, b[1] * f1.y + nb[1] * e1.y, b[2] * f1.z + nb[2] * e1.z, b[3] * f1.w + nb[3] * e1.w);
        m0 = n0; m1 = n1;
        workgroupBarrier();
    }
    for (var j = 0u; j < 4u; j = j + 1u) {
        let r = row0 + g0 * 4u + j;
        if (r < I.tq) { out[(r * NH + h) * H4 + c] = a[j] / l0[j]; }
        if (r + 4u < I.tq) { out[((r + 4u) * NH + h) * H4 + c] = b[j] / l1[j]; }
    }
}
"#;

const MOST: usize = 65_535;

impl Tensor {
    /// [`Tensor::conv2d`] four at a time; `None` where a count of channels is not a multiple of four. Both are contiguous.
    pub(crate) fn conv2d_by_four(&self, w: &Tensor, bias: Option<&Tensor>, stride: (usize, usize), pad: (usize, usize), (ho, wo): (usize, usize)) -> Option<Tensor> {
        let (&[n, h, wd, c], &[kh, kw, _, o]) = (&self.shape[..], &w.shape[..]) else { return None };
        let across = (wo.div_ceil(4) * (o / 4)).div_ceil(64);
        if !c.is_multiple_of(4) || !o.is_multiple_of(4) || n * ho > MOST || across > MOST { return None; }
        let none = || Tensor::from_vec(&self.ctx, &vec![0.0; o], &[o]);
        let bias = bias.map_or_else(none, |b| b.contiguous());
        assert_eq!(bias.numel(), o, "a bias for each of {o} channels");
        let out = empty(&self.ctx, n * ho * wo * o);
        work(n * ho * wo * o * kh * kw * c);
        let info = [h, wd, c / 4, o / 4, kh, kw, ho, wo, stride.0, stride.1, pad.0, pad.1].map(|v| v as u32);
        run(&self.ctx, CONV, "conv2d_by_four", &[&self.buf, &w.buf, &out, &unibuf(&self.ctx, &info), &bias.buf], (across as u32, (n * ho) as u32, 1));
        Some(Tensor::from_parts(&self.ctx, out, vec![n, ho, wo, o]))
    }

    /// [`Tensor::conv2d`], and a number for each channel added to what comes out.
    pub fn conv2d_and_bias(&self, w: &Tensor, bias: Option<&Tensor>, stride: (usize, usize), pad: (usize, usize)) -> Tensor {
        let (x, w) = (self.contiguous(), w.contiguous());
        let (ho, wo) = ((x.shape[1] + 2 * pad.0 - w.shape[0]) / stride.0 + 1, (x.shape[2] + 2 * pad.1 - w.shape[1]) / stride.1 + 1);
        let y = x.conv2d_by_four(&w, bias, stride, pad, (ho, wo));
        y.unwrap_or_else(|| { let y = x.conv2d(&w, stride, pad); if let Some(b) = bias { y.add(b) } else { y } })
    }

    /// `[m, k]` by `[k, n]`, and a bias `[n]`: a convolution whose kernel is one place. By the plain product where it
    /// cannot be that.
    pub fn matmul_and_bias(&self, w: &Tensor, bias: Option<&Tensor>) -> Tensor {
        if let (&[m, k], &[k2, n]) = (&self.shape[..], &w.shape[..]) {
            assert_eq!(k, k2, "matmul inner dims {k} != {k2}");
            let (x, w4) = (self.contiguous().reshape(&[1, 1, m, k]), w.contiguous().reshape(&[1, 1, k, n]));
            if let Some(y) = x.conv2d_by_four(&w4, bias, (1, 1), (0, 0), (1, m)) { return y.reshape(&[m, n]); }
        }
        let y = self.matmul(w);
        if let Some(b) = bias { y.add(b) } else { y }
    }

    /// Attention in which every query, `self` `[Tq, heads * dh]`, looks at every key, `k` and `v` `[Tk, heads * dh]`,
    /// without a table of all their scores. `None` for a head this cannot cut up.
    pub(crate) fn look_at_all(&self, k: &Tensor, v: &Tensor, heads: usize) -> Option<Tensor> {
        let (tq, d, tk) = (self.shape[0], self.shape[1], k.shape[0]);
        let h4 = d / heads / 4;
        if d != heads * h4 * 4 || h4 == 0 || !h4.is_multiple_of(2) || h4 > 64 { return None; }
        let s = (64 / h4).min(4);
        let rows = tq.div_ceil(8 * s);
        if rows > MOST { return None; }
        let whole = |t: &Tensor| t.contiguous();
        let (q, k, v) = (whole(self), whole(k), whole(v));
        let src = [("__NH__", heads), ("__H4__", h4), ("__S__", s), ("__QS__", 8 * s * h4), ("__P__", 64 * s), ("__W__", h4 * s)]
            .iter().fold(Cow::Borrowed(LOOK), |t, (name, n)| t.replace(name, &n.to_string()).into());
        let out = empty(&self.ctx, tq * d);
        work(2 * tq * tk * d);
        let info = unibuf(&self.ctx, &[tq as u32, tk as u32, (1.0 / (4.0 * h4 as f32).sqrt()).to_bits(), 0]);
        run(&self.ctx, &src, "look_at_all", &[&q.buf, &k.buf, &v.buf, &out, &info], (heads as u32, rows as u32, 1));
        Some(Tensor::from_parts(&self.ctx, out, vec![tq, d]))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use ferric_core::Context;
    use std::sync::Arc;

    fn some(ctx: &Arc<Context>, mut s: u32, shape: &[usize]) -> Tensor {
        let v: Vec<f32> = (0..shape.iter().product())
            .map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0 }).collect();
        Tensor::from_vec(ctx, &v, shape)
    }
    fn read(x: &Tensor) -> Vec<f32> { pollster::block_on(x.to_vec()) }
    fn off(got: &Tensor, want: &Tensor) -> f32 {
        assert_eq!(got.shape, want.shape);
        let (g, w) = (read(got), read(want));
        g.iter().zip(&w).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / w.iter().fold(1e-9f32, |m, x| m.max(x.abs()))
    }

    #[test]
    fn a_product_is_the_plain_one() {
        let Ok(ctx) = pollster::block_on(Context::new()) else { return };
        let ctx = Arc::new(ctx);
        for (m, k, n) in [(1, 4, 4), (37, 64, 192), (130, 20, 8), (5, 384, 1152), (9, 6, 8), (9, 8, 6)] {
            let (x, w, b) = (some(&ctx, 1, &[m, k]), some(&ctx, 2, &[k, n]), some(&ctx, 3, &[n]));
            let d = off(&x.matmul_and_bias(&w, None), &x.matmul(&w));
            assert!(d < 1e-6, "{m} x {k} x {n}: {d:.1e} off");
            let d = off(&x.matmul_and_bias(&w, Some(&b)), &x.matmul(&w).add(&b));
            assert!(d < 1e-6, "{m} x {k} x {n} and a bias: {d:.1e} off");
        }
    }

    #[test]
    fn a_convolution_adds_its_bias() {
        let Ok(ctx) = pollster::block_on(Context::new()) else { return };
        let ctx = Arc::new(ctx);
        for (c, o) in [(4, 8), (4, 3), (3, 4)] {
            let (x, w, b) = (some(&ctx, 1, &[2, 5, 7, c]), some(&ctx, 2, &[3, 3, c, o]), some(&ctx, 3, &[o]));
            let d = off(&x.conv2d_and_bias(&w, Some(&b), (2, 1), (1, 0)), &x.conv2d(&w, (2, 1), (1, 0)).add(&b));
            assert!(d < 1e-6, "{c} to {o}: {d:.1e} off");
        }
    }

    #[test]
    fn looking_at_all_is_the_composed_attention_and_a_query_has_the_same_bits_in_any_company() {
        let Ok(ctx) = pollster::block_on(Context::new()) else { return };
        let ctx = Arc::new(ctx);
        // heads, head width, queries, keys
        for (nh, dh, tq, tk) in [(6, 64, 100, 100), (6, 64, 33, 1), (3, 72, 70, 131), (2, 32, 5, 64), (4, 128, 40, 33), (1, 256, 9, 200), (2, 8, 17, 30)] {
            let (q, k, v) = (some(&ctx, 1, &[tq, nh * dh]), some(&ctx, 2, &[tk, nh * dh]), some(&ctx, 3, &[tk, nh * dh]));
            // Large scores as well: the sums are taken relative to the largest of each query.
            let q = q.mul(&q.scalar(9.0));
            let got = q.look_at_all(&k, &v, nh).expect("a head this kernel takes");
            let d = off(&got, &crate::nn::full_attention_kv(&q, &k, &v, nh, nh));
            assert!(d < 1e-5, "{nh} heads of {dh}, {tq} queries, {tk} keys: {d:.1e} off");
            let all = read(&got);
            for r in [0, tq / 2, tq - 1] {
                let one = read(&q.narrow(0, r, 1).look_at_all(&k, &v, nh).unwrap());
                assert!(one.iter().zip(&all[r * nh * dh..]).all(|(a, b)| a.to_bits() == b.to_bits()), "{nh} heads of {dh}: query {r} alone");
            }
        }
        // An odd count of fours to a head: by the general operations, the queries in groups or all at once.
        let (q, k, v) = (some(&ctx, 1, &[37, 72]), some(&ctx, 2, &[41, 72]), some(&ctx, 3, &[41, 72]));
        assert!(q.look_at_all(&k, &v, 2).is_none());
        let whole = read(&crate::nn::look_at_all(&q, &k, &v, 2));
        assert_eq!(whole, read(&crate::nn::full_attention_kv(&q, &k, &v, 2, 2)));
        for rows in [1, 5, 36] { assert_eq!(read(&crate::nn::in_groups(&q, &k, &v, 2, rows * 2 * 41)), whole, "{rows} at a time"); }
    }
}
