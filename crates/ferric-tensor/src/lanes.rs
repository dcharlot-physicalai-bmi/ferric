//! **The small operators between a model's multiplies, off Metal**: the RMS norms and the delta net's own steps.
//!
//! The kernels these stand in for read one f32 at a time and wait for it before they ask for the next, or keep a state in
//! memory of the thread that is addressed by an index. For one token that is nearly all waiting: a Radeon 8060S took 0.1 ms
//! over the norm of a row of 5,120 and 0.5 ms over a layer's delta net, together as long as the multiplies of a 27B. Here a
//! workgroup has one row, a lane asks for all of its part at once, and what it holds stays in registers.
//!
//! A row's bits depend on that row alone (and on the state it finds), so a prompt gives what its tokens give one by one.
use crate::{Tensor, dtype::q4x};
use ferric_core::Context;

/// Most vectors a lane holds.
const HELD: usize = 16;

/// Workgroup memory for [`total`].
const PART: &str = "var<workgroup> part: array<f32, L>;\nvar<workgroup> more: array<f32, 8>;\n";
/// `part[t]` of all `L` lanes (8 or more) added up into `all`, in every lane.
const TOTAL: &str = "workgroupBarrier(); if (t < 8u) { var m = part[t]; for (var j = t + 8u; j < L; j = j + 8u) { m = m + part[j]; } more[t] = m; } workgroupBarrier();
    var all = more[0]; for (var j = 1u; j < 8u; j = j + 1u) { all = all + more[j]; }\n";

fn each(n: usize, f: impl Fn(usize) -> String) -> String { (0..n).map(f).collect() }
/// Whether these kernels are for `ctx`, and `d` a row they can cut up; the lanes for one, and the vectors each of them holds.
fn lanes(ctx: &Context, d: usize) -> Option<(usize, usize)> {
    if !q4x::shards(ctx) || !d.is_multiple_of(4) || d < 32 { return None; }
    let v = d / 4;
    let l = [128usize, 64, 32, 16, 8].into_iter().find(|l| v >= *l)?.min(ctx.device.limits().max_compute_invocations_per_workgroup as usize / 8 * 8);
    let held = v.div_ceil(l);
    (held <= HELD).then_some((l, held))
}
/// A grid of one workgroup for each of `n` rows: `wg.x + wg.y * 32768`.
fn grid(n: usize) -> (u32, u32, u32) { let x = (n as u32).clamp(1, 32768); (x, (n as u32).div_ceil(x), 1) }

/// `x` (or `x + y`, which `sum` keeps) by its root mean square, times a weight each. A lane has the vectors `t`, `t + L`, ..
/// of the row; one past the end is taken as zero.
fn norm(d: usize, l: usize, held: usize, add: bool) -> String {
    let at = |i: usize| format!("t + {}u", i * l);
    let whole = (d / 4).is_multiple_of(l);
    let within = |i: usize, s: String| if whole { s } else { format!("if ({} < D4) {{ {s} }}", at(i)) };
    format!("const L = {l}u; const D4 = {}u;
@group(0) @binding(0) var<storage,read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> weight: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> out: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> G: vec4<u32>; // rows, eps
{}{PART}@compute @workgroup_size({l})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let t = lid.x; let row = wg.x + wg.y * 32768u; if (row >= G.x) {{ return; }}
    let b = row * D4;
    {}{}part[t] = {};
    {TOTAL}let inv = 1.0 / sqrt(all / f32(D4 * 4u) + bitcast<f32>(G.y));
    {}
}}\n", d / 4,
        if add { "@group(0) @binding(4) var<storage,read> y: array<vec4<f32>>;\n@group(0) @binding(5) var<storage,read_write> sum: array<vec4<f32>>;\n" } else { "" },
        each(held, |i| format!("var v{i} = vec4<f32>(0.0); {} ", within(i, format!("v{i} = x[b + {0}]{1};", at(i), if add { format!(" + y[b + {}]", at(i)) } else { String::new() })))),
        if add { each(held, |i| within(i, format!("sum[b + {}] = v{i};", at(i))) + " ") } else { String::new() },
        (1..held).fold("dot(v0, v0)".to_string(), |s, i| format!("({s} + dot(v{i}, v{i}))")),
        each(held, |i| within(i, format!("out[b + {0}] = v{i} * inv * weight[{0}];", at(i))) + " "))
}

/// `rmsnorm(x) * weight`, rows of `d`.
pub(crate) fn rmsnorm(x: &Tensor, weight: &Tensor, eps: f32) -> Option<Tensor> {
    let (ctx, d) = (&x.ctx, *x.shape.last()?);
    let (l, held) = lanes(ctx, d)?;
    let (n, out) = (x.numel() / d, crate::empty(ctx, x.numel()));
    crate::run(ctx, &norm(d, l, held, false), "rmsnorm/v", &[&x.buf, &weight.contiguous().buf, &out, &crate::unibuf(ctx, &[n as u32, eps.to_bits(), 0, 0])], grid(n));
    Some(Tensor::from_parts(ctx, out, x.shape.clone()))
}
/// `s = x + y`, and `rmsnorm(s) * weight`.
pub(crate) fn add_rmsnorm(x: &Tensor, y: &Tensor, weight: &Tensor, eps: f32) -> Option<(Tensor, Tensor)> {
    let (ctx, d) = (&x.ctx, *x.shape.last()?);
    let (l, held) = lanes(ctx, d)?;
    let (n, sum, out) = (x.numel() / d, crate::empty(ctx, x.numel()), crate::empty(ctx, x.numel()));
    crate::run(ctx, &norm(d, l, held, true), "add_rmsnorm/v", &[&x.buf, &weight.contiguous().buf, &out, &crate::unibuf(ctx, &[n as u32, eps.to_bits(), 0, 0]), &y.buf, &sum], grid(n));
    Some((Tensor::from_parts(ctx, sum, x.shape.clone()), Tensor::from_parts(ctx, out, x.shape.clone())))
}

/// `conv [T][cd]`, which starts with `nk` queries and `nk` keys of `dk`: each to length one, the queries times `scale`, and
/// `rep` times over: `q`, `k` `[T][rep * nk][dk]`. A workgroup per (row, head, which of the two).
pub(crate) fn delta_qk(conv: &Tensor, nk: usize, dk: usize, rep: usize, cd: usize, scale: f32, eps: f32) -> Option<[Tensor; 2]> {
    let ctx = &conv.ctx;
    let (l, held) = lanes(ctx, dk)?;
    if held > 1 || !(dk / 4).is_multiple_of(l) || !cd.is_multiple_of(4) { return None; }
    let t = conv.shape[0];
    let src = format!("const L = {l}u; const NK = {nk}u; const REP = {rep}u; const CD4 = {}u;
@group(0) @binding(0) var<storage,read> conv: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read_write> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> k: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> G: vec4<u32>; // rows, scale, eps
{PART}@compute @workgroup_size({l})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let t = lid.x; let i = wg.x + wg.y * 32768u; if (i >= G.x * NK * 2u) {{ return; }}
    let key = i % 2u == 1u; let h = (i / 2u) % NK; let row = i / (2u * NK);
    let v = conv[row * CD4 + select(h, NK + h, key) * L + t];
    part[t] = dot(v, v);
    {TOTAL}let one = v * (1.0 / max(sqrt(all), bitcast<f32>(G.z)));
    for (var r = 0u; r < REP; r = r + 1u) {{
        let at = ((row * REP + r) * NK + h) * L + t;
        if (key) {{ k[at] = one; }} else {{ q[at] = one * bitcast<f32>(G.y); }}
    }}
}}\n", cd / 4);
    let n = t * nk * rep * dk;
    let (q, k) = (crate::empty(ctx, n), crate::empty(ctx, n));
    crate::run(ctx, &src, "gdn_qk/v", &[&conv.buf, &q, &k, &crate::unibuf(ctx, &[t as u32, scale.to_bits(), eps.to_bits(), 0])], grid(t * nk * 2));
    Some([q, k].map(|b| Tensor::from_parts(ctx, b, vec![t, nk * rep, dk])))
}

/// The delta net's output `o [T][nv][dv]`, normed, weighed and gated by `silu` of the projection's columns from `z` on.
pub(crate) fn delta_post(o: &Tensor, proj: &Tensor, weight: &Tensor, z: usize, eps: f32) -> Option<Tensor> {
    let (ctx, t, nv, dv, pw) = (&o.ctx, o.shape[0], o.shape[1], o.shape[2], proj.shape[1]);
    let (l, held) = lanes(ctx, dv)?;
    if held > 1 || !(dv / 4).is_multiple_of(l) || !z.is_multiple_of(4) || !pw.is_multiple_of(4) { return None; }
    let src = format!("{}const L = {l}u; const NV = {nv}u; const PW4 = {}u; const Z4 = {}u;
@group(0) @binding(0) var<storage,read> o: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> proj: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> weight: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> out: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> G: vec4<u32>; // rows, eps
{PART}@compute @workgroup_size({l})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let t = lid.x; let i = wg.x + wg.y * 32768u; if (i >= G.x * NV) {{ return; }}
    let v = o[i * L + t]; let z = proj[(i / NV) * PW4 + Z4 + (i % NV) * L + t]; let w = weight[t];
    part[t] = dot(v, v);
    {TOTAL}out[i * L + t] = v * (1.0 / sqrt(all / f32(L * 4u) + bitcast<f32>(G.y))) * w * (z * xsig4(z));
}}\n", q4x::ACCURATE, pw / 4, z / 4);
    let out = crate::empty(ctx, t * nv * dv);
    crate::run(ctx, &src, "gdn_post/v", &[&o.buf, &proj.buf, &weight.contiguous().buf, &out, &crate::unibuf(ctx, &[t as u32, eps.to_bits(), 0, 0])], grid(t * nv));
    Some(Tensor::from_parts(ctx, out, vec![t, nv * dv]))
}

/// **The gated delta rule** ([`Tensor::gated_delta_rule_stateful`]) with the state's column in registers and one walk over a key
/// and a query for each row: `out = q . (g S + k d)`, which is `g (q . S) + d (q . k)`, with `d = (v - g (k . S)) beta`.
/// `false`: not on this device or for keys of this width. `state [h][dv][dk]` is read when `resume`, and written.
#[allow(clippy::too_many_arguments)]
pub(crate) fn delta(ctx: &Context, [q, k, v, gb]: [&Tensor; 4], out: &wgpu::Buffer, state: &wgpu::Buffer, t: usize, h: usize, dk: usize, dv: usize, resume: bool) -> bool {
    if !q4x::shards(ctx) || !dk.is_multiple_of(4) || !(4..=128).contains(&dk) { return false; }
    let n = dk / 4;
    let src = format!("{}const H = {h}u; const N = {n}u; const DV = {dv}u;
@group(0) @binding(0) var<storage,read> q: array<vec4<f32>>;          // [T][H][N]
@group(0) @binding(1) var<storage,read> k: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> v: array<f32>;                // [T][H][DV]
@group(0) @binding(3) var<storage,read> gb: array<vec2<f32>>;         // [T][H]: log of the decay, beta
@group(0) @binding(4) var<storage,read_write> out: array<f32>;        // [T][H][DV]
@group(0) @binding(5) var<storage,read_write> S: array<vec4<f32>>;    // [H][DV][N]
@group(0) @binding(6) var<uniform> G: vec4<u32>;                      // rows, whether there is a state
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    if (gid.x >= H * DV) {{ return; }}
    let h = gid.x / DV; let j = gid.x % DV; let sb = gid.x * N;
    {}
    if (G.y == 1u) {{ {} }}
    for (var r = 0u; r < G.x; r = r + 1u) {{
        let at = r * H + h; let b = at * N;
        let g = xexp(gb[at].x);
        var sk = 0.0; var sq = 0.0; var kq = 0.0;
        {}
        let d = (v[at * DV + j] - g * sk) * gb[at].y;
        {}
        out[at * DV + j] = g * sq + d * kq;
    }}
    {}
}}\n", q4x::ACCURATE, each(n, |i| format!("var s{i} = vec4<f32>(0.0); ")), each(n, |i| format!("s{i} = S[sb + {i}u]; ")),
        each(n, |i| format!("let k{i} = k[b + {i}u]; let q{i} = q[b + {i}u]; sk = sk + dot(s{i}, k{i}); sq = sq + dot(s{i}, q{i}); kq = kq + dot(k{i}, q{i});\n")),
        each(n, |i| format!("s{i} = s{i} * g + k{i} * d; ")), each(n, |i| format!("S[sb + {i}u] = s{i}; ")));
    crate::run(ctx, &src, "gdn/v", &[&q.buf, &k.buf, &v.buf, &gb.buf, out, state, &crate::unibuf(ctx, &[t as u32, resume as u32, 0, 0])], crate::groups(h * dv));
    true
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
    fn near(what: &str, got: &Tensor, want: &Tensor) {
        assert_eq!(got.shape, want.shape, "{what}");
        let (g, w) = (read(got), read(want));
        let off = g.iter().zip(&w).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / w.iter().fold(0f32, |m, x| m.max(x.abs()));
        assert!(off < 2e-6, "{what}: {off:.1e} off"); // NaN fails too
    }
    fn same(what: &str, got: &Tensor, want: &[f32]) { assert!(read(got).iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}"); }

    #[test]
    fn a_row_gives_what_the_plain_kernels_give_and_the_same_bits_alone() {
        let Ok(ctx) = pollster::block_on(Context::new()).map(Arc::new) else { return };
        if !q4x::shards(&ctx) { return; }
        let plain = |f: &dyn Fn() -> Vec<Tensor>| { q4x::each_its_own(true); let v = f(); q4x::each_its_own(false); v };
        for d in [32usize, 96, 256, 260, 1000, 2048, 5120, 8192] {
            let (x, y, w) = (rnd(&ctx, 1, &[5, d]), rnd(&ctx, 2, &[5, d]), rnd(&ctx, 3, &[d]));
            let f = |x: &Tensor, y: &Tensor| { let (s, n) = x.add_rmsnorm(y, &w, 1e-6); vec![x.rmsnorm(&w, 1e-6), s, n] };
            let (got, want) = (f(&x, &y), plain(&|| f(&x, &y)));
            for (g, w) in got.iter().zip(&want) { near(&format!("norm of {d}"), g, w); }
            let one = f(&x.narrow(0, 3, 1).contiguous(), &y.narrow(0, 3, 1).contiguous());
            for (g, all) in one.iter().zip(&got) { same(&format!("norm of {d}, a row alone"), g, &read(all)[3 * d..]); }
        }
        // key heads, times over, key width, value width, rows
        for (nk, rep, dk, dv, t) in [(16usize, 3usize, 128usize, 128usize, 9usize), (8, 1, 64, 96, 4), (3, 2, 32, 40, 5)] {
            let (nv, cd) = (nk * rep, nk * 2 * dk + nk * rep * dv);
            let (conv, proj, w) = (rnd(&ctx, 4, &[t, cd]), rnd(&ctx, 5, &[t, cd + nv * dv + 2 * nv]), rnd(&ctx, 6, &[dv]));
            let (v, dt, a) = (rnd(&ctx, 7, &[t, nv, dv]), rnd(&ctx, 8, &[nv]), Tensor::from_vec(&ctx, &(0..nv).map(|h| -0.1 - h as f32 / nv as f32).collect::<Vec<_>>(), &[nv]));
            let rows = |from: usize, n: usize, state: Option<&Tensor>| {
                let cut = |x: &Tensor| x.narrow(0, from, n).contiguous();
                let (q, k) = crate::nn::gdn_qk(&cut(&conv), nk, dk, rep, cd, 0.3, 1e-6);
                let gb = crate::nn::gdn_gate(&cut(&proj), &dt, &a, nv, cd + nv * dv);
                let (o, s) = q.gated_delta_rule_stateful(&k, &cut(&v), &gb, nv, dk, dv, state);
                vec![crate::nn::gdn_post(&o, &cut(&proj), &w, cd, 1e-6), q, k, o, s]
            };
            let (got, want) = (rows(0, t, None), plain(&|| rows(0, t, None)));
            for (i, (g, w)) in got.iter().zip(&want).enumerate() { near(&format!("delta net of {nv} x {dk} x {dv}, {i}"), g, w); }
            // the first two rows together, then one by one
            let (post, last) = (read(&got[0]), read(&got[4]));
            let first = rows(0, 2, None);
            same("two rows of a prompt", &first[0], &post);
            let mut state = first[4].clone();
            for r in 2..t { let o = rows(r, 1, Some(&state)); same(&format!("row {r} alone"), &o[0], &post[r * nv * dv..]); state = o[4].clone(); }
            same("the state", &state, &last);
        }
    }
}
