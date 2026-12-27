//! **Causal attention for every family, off Metal**: queries at the end of a history of keys, with or without a window,
//! softcapped scores or not, one query or a whole prompt, in one kernel.
//!
//! What it replaces there: for heads up to 128 wide two fused kernels that read one f32 at a time, for wider heads a dozen
//! general operations around two matrix products. On a Radeon 8060S those products were half of a decoded token of a
//! 27B with heads of 256.
//!
//! **A query's bits depend on its keys alone**, not on the queries beside it or on how a prompt was cut. Keys are taken 128 at a
//! time, counted from the first key of the history; each such chunk gives its largest score, its sum of exponentials
//! relative to that and its weighted values; the chunks are joined in order. For many queries one workgroup does all of
//! a query's chunks; for few a workgroup does one chunk, and a second kernel joins them in the same order.
use crate::{Tensor, dtype::q4x};
use ferric_core::Context;

/// Keys of one chunk.
const KEYS: usize = 128;
/// Workgroups that a dispatch should have before a query's chunks are left to one of them.
const ENOUGH: usize = 256;

const HEAD: &str = r#"
struct Info { row0: u32, off: u32, window: u32, cap: f32, chunk0: u32, chunks: u32, scale: f32, pad: u32 }
const NH = __NH__u; const NKV = __NKV__u; const H4 = __H4__u; const KEYS = __KEYS__u;
// First key a query sees, and the one past its last.
fn first(row: u32) -> u32 { let e = I.off + row + 1u; return select(0u, e - I.window, I.window > 0u && e > I.window); }
fn past(row: u32) -> u32 { return I.off + row + 1u; }
"#;

/// A chunk's part of the answer: lanes are `K` keys by `P` pieces of the head for the scores, and columns of the head for the
/// values. A lane that had a key to itself would read 64 places a power of two apart, which a Radeon does slowly.
const CHUNK: &str = r#"
@group(0) @binding(0) var<storage,read>       q: array<vec4<f32>>;    // [T][NH][H4]
@group(0) @binding(1) var<storage,read>       k: array<vec4<f32>>;    // [S][NKV][H4]
@group(0) @binding(2) var<storage,read>       v: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> out: array<vec4<f32>>;  // [T][NH][H4], or [NH][chunks][1 + H4]
@group(0) @binding(4) var<uniform>            I: Info;
const P = __P__u; const K = 64u / P; const PD = H4 / P; const COPIES = 64u / H4;
var<workgroup> qs: array<vec4<f32>, H4>;
var<workgroup> pr: array<f32, __KP__>;
var<workgroup> sc: array<f32, KEYS>;
var<workgroup> red: array<vec4<f32>, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let h = wg.x; let row = I.row0 + wg.y;
    if (t < H4) { qs[t] = q[(row * NH + h) * H4 + t]; }
    workgroupBarrier();
    let ko = (h / (NH / NKV)) * H4; let b = t % P; let kl = t / P; let c = t % H4; let sh = t / H4;
    var m_run = -3.4e38; var l_run = 0.0; var acc = vec4<f32>(0.0);
    let lo = first(row); let hi = past(row);
    __CHUNKS__ {
        let i0 = max(lo, ch * KEYS) - ch * KEYS; let i1 = min(hi, (ch + 1u) * KEYS) - ch * KEYS;
        for (var i = kl; i < i1; i = i + K) {
            if (i < i0) { continue; }
            let kb = (ch * KEYS + i) * NKV * H4 + ko + b * PD;
            var s = 0.0;
            for (var e = 0u; e < PD; e = e + 1u) { s = s + dot(k[kb + e], qs[b * PD + e]); }
            pr[i * P + b] = s;
        }
        workgroupBarrier();
        var cm = -3.4e38;
        for (var i = t; i < i1; i = i + 64u) {
            if (i < i0) { continue; }
            var s = pr[i * P]; for (var j = 1u; j < P; j = j + 1u) { s = s + pr[i * P + j]; }
            s = s * I.scale;
            if (I.cap > 0.0) { s = I.cap * tanh(s / I.cap); }
            sc[i] = s; cm = max(cm, s);
        }
        red[t].x = cm;
        workgroupBarrier();
        if (t < 8u) { var m = red[t].x; for (var j = t + 8u; j < 64u; j = j + 8u) { m = max(m, red[j].x); } red[t].y = m; }
        workgroupBarrier();
        cm = red[0].y; for (var j = 1u; j < 8u; j = j + 1u) { cm = max(cm, red[j].y); }
        workgroupBarrier();
        var ls = 0.0;
        for (var i = t; i < i1; i = i + 64u) { if (i < i0) { continue; } let e = xexp(sc[i] - cm); sc[i] = e; ls = ls + e; }
        red[t].x = ls;
        workgroupBarrier();
        if (t < 8u) { var m = red[t].x; for (var j = t + 8u; j < 64u; j = j + 8u) { m = m + red[j].x; } red[t].y = m; }
        workgroupBarrier();
        ls = red[0].y; for (var j = 1u; j < 8u; j = j + 1u) { ls = ls + red[j].y; }
        workgroupBarrier();
        var a = vec4<f32>(0.0);
        if (sh < COPIES) { for (var i = sh; i < i1; i = i + COPIES) { if (i >= i0) { a = a + sc[i] * v[(ch * KEYS + i) * NKV * H4 + ko + c]; } } }
        red[t] = a;
        workgroupBarrier();
        if (t < H4) { a = red[t]; for (var j = 1u; j < COPIES; j = j + 1u) { a = a + red[t + j * H4]; } }
        workgroupBarrier();
        __KEEP__
    }
    __END__
}
"#;
/// Join a chunk to what came before it.
const FOLD: &str = "let m = max(m_run, cm); let f = xexp(m_run - m); let g = xexp(cm - m); l_run = l_run * f + ls * g; acc = acc * f + a * g; m_run = m;";
const JOIN: &str = r#"
@group(0) @binding(0) var<storage,read>       part: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read_write> out: array<vec4<f32>>;
@group(0) @binding(2) var<uniform>            I: Info;
@compute @workgroup_size(__H4__)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let at = (wg.y * NH + wg.x) * I.chunks * (1u + H4);
    var m_run = -3.4e38; var l_run = 0.0; var acc = vec4<f32>(0.0);
    for (var c = I.chunk0; c < I.chunks; c = c + 1u) {
        let e = part[at + c * (1u + H4)]; let a = part[at + c * (1u + H4) + 1u + t]; let cm = e.x; let ls = e.y;
        if (ls == 0.0) { continue; } // no key of this chunk is in the query's window
        __FOLD__
    }
    out[(wg.y * NH + wg.x) * H4 + t] = acc / l_run;
}
"#;

fn source(body: &str, nh: usize, nkv: usize, dh: usize) -> String {
    let p = [8usize, 4, 2, 1].into_iter().find(|p| (dh / 4).is_multiple_of(*p)).unwrap_or(1);
    format!("{}{HEAD}{body}", q4x::ACCURATE).replace("__NH__", &nh.to_string()).replace("__NKV__", &nkv.to_string()).replace("__H4__", &(dh / 4).to_string())
        .replace("__KEYS__", &KEYS.to_string()).replace("__KP__", &(KEYS * p).to_string()).replace("__P__", &p.to_string()).replace("__FOLD__", FOLD)
}
fn whole() -> String {
    CHUNK.replace("__CHUNKS__", "for (var ch = lo / KEYS; ch * KEYS < hi; ch = ch + 1u)").replace("__KEEP__", "__FOLD__")
        .replace("__END__", "if (t < H4) { out[(row * NH + h) * H4 + t] = acc / l_run; }")
}
/// Workgroups (head, query, chunk). A chunk with none of the query's keys says so with a sum of zero.
fn parts() -> String {
    CHUNK.replace("__CHUNKS__", "let at = ((row * NH + h) * I.chunks + wg.z) * (1u + H4); let ch = wg.z;\n if (ch * KEYS >= hi || (ch + 1u) * KEYS <= lo) { if (t == 0u) { out[at] = vec4<f32>(0.0); } } else")
        .replace("__KEEP__", "if (t < H4) { out[at + 1u + t] = a; } if (t == 0u) { out[at] = vec4<f32>(cm, ls, 0.0, 0.0); }").replace("__END__", "")
}

impl Tensor {
    /// `self` `[T, nh * dh]`: queries at the last `T` places of a history whose keys and values are `k`, `v` `[S, nkv * dh]`;
    /// each sees the keys up to its own place, or the last `window` of them (0: all). `softcap`: 0 for none. `None`: not on this
    /// device, or a head this kernel cannot cut up.
    pub(crate) fn attention(&self, k: &Tensor, v: &Tensor, nh: usize, nkv: usize, window: usize, softcap: f32) -> Option<Tensor> {
        let (ctx, t, d): (&Context, _, _) = (&self.ctx, self.shape[0], self.shape[1]);
        let dh = d / nh;
        if !dh.is_multiple_of(4) || dh > 256 || self.shape.len() != 2 || !q4x::shards(ctx) { return None; }
        let (q, k, v) = (self.contiguous(), k.contiguous(), v.contiguous());
        let s = k.numel() / (nkv * dh);
        assert!(s >= t && v.numel() == k.numel(), "attention: {t} queries, {s} keys, {} values", v.numel());
        let (off, chunks) = (s - t, s.div_ceil(KEYS));
        let out = crate::empty(ctx, t * d);
        let info = |row0: usize| crate::unibuf(ctx, &[row0 as u32, off as u32, window as u32, softcap.to_bits(), 0, chunks as u32, (1.0 / (dh as f32).sqrt()).to_bits(), 0]);
        let macs = |rows: usize| 2 * nh * dh * rows * if window > 0 { s.min(window) } else { s };
        if chunks > 1 && t * nh < ENOUGH && chunks <= 65535 {
            let part = crate::empty(ctx, t * nh * chunks * (dh + 4));
            crate::work(macs(t));
            crate::run(ctx, &source(&parts(), nh, nkv, dh), "attention_part", &[&q.buf, &k.buf, &v.buf, &part, &info(0)], (nh as u32, t as u32, chunks as u32));
            crate::run(ctx, &source(JOIN, nh, nkv, dh), "attention_join", &[&part, &out, &info(0)], (nh as u32, t as u32, 1));
        } else {
            crate::work(macs(t));
            crate::run(ctx, &source(&whole(), nh, nkv, dh), "attention", &[&q.buf, &k.buf, &v.buf, &out, &info(0)], (nh as u32, t as u32, 1));
        }
        Some(Tensor::from_parts(&self.ctx, out, vec![t, d]))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn rnd(ctx: &Arc<Context>, seed: u32, shape: &[usize]) -> Tensor {
        let mut s = seed;
        let v: Vec<f32> = (0..shape.iter().product()).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0 }).collect();
        Tensor::from_vec(ctx, &v, shape)
    }
    fn read(x: &Tensor) -> Vec<f32> { pollster::block_on(x.to_vec()) }

    /// Against the same thing said in general operations, and a query's bits with other queries beside it or none.
    #[test]
    fn a_query_gives_the_composed_attention_and_the_same_bits_in_any_company() {
        let Ok(ctx) = pollster::block_on(Context::new()) else { return };
        let ctx = Arc::new(ctx);
        if !q4x::shards(&ctx) { return; }
        // heads, key heads, head width, keys, queries, window, softcap
        for (nh, nkv, dh, s, t, window, cap) in [(24, 4, 256, 300, 300, 0, 0.0f32), (24, 4, 256, 700, 1, 0, 0.0), (8, 4, 256, 200, 9, 150, 50.0), (4, 4, 96, 130, 130, 40, 0.0),
                                                 (16, 2, 64, 1000, 3, 0, 0.0), (12, 12, 32, 129, 1, 128, 0.0), (6, 3, 80, 50, 50, 0, 0.0), (2, 1, 12, 5, 5, 3, 0.0)] {
            let (q, k, v) = (rnd(&ctx, 1, &[t, nh * dh]), rnd(&ctx, 2, &[s, nkv * dh]), rnd(&ctx, 3, &[s, nkv * dh]));
            let got = read(&q.attention(&k, &v, nh, nkv, window, cap).expect("a head this kernel takes"));
            q4x::each_its_own(true);
            let want = read(&crate::nn::causal_attention_win(&q, &k, &v, nh, nkv, window, cap));
            q4x::each_its_own(false);
            let scale = want.iter().fold(0f32, |m, x| m.max(x.abs()));
            let off = got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale;
            assert!(off < 1e-5, "{nh} heads of {dh}, {t} queries over {s} keys: {off:.1e} off");
            for r in [0, t / 2, t - 1] {
                let n = s - t + r + 1;
                let one = q.narrow(0, r, 1).contiguous().attention(&k.narrow(0, 0, n).contiguous(), &v.narrow(0, 0, n).contiguous(), nh, nkv, window, cap).unwrap();
                assert!(read(&one).iter().zip(&got[r * nh * dh..]).all(|(a, b)| a.to_bits() == b.to_bits()), "{nh} heads of {dh}: query {r} of {t} alone");
            }
        }
    }
}
