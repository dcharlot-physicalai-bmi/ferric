//! **Transformer blocks run over a few rows, again and again**, over matrices read from the model file ([`FileMat`]):
//! what a speech model does that makes its sound patch by patch, each patch some fifteen passes of a small
//! transformer (a flow) over eleven rows and one step of a larger one over a single row.
//!
//! Composed of tensors such a patch is some 2,000 operations on almost nothing, and making their buffers and bindings
//! would take longer than the arithmetic. Here every dispatch is made ready once ([`Op`]) and only recorded again.
//!
//! Several sequences lie one behind the other in a buffer, `[sequences * rows, width]`; no row sees another
//! sequence's. All kernels work in f32, but for the tensor units' inputs (fp16, see [`super`]).

use super::*;
use crate::dtype::ink2::{work as room, Kernel};
pub use crate::dtype::ink2::{BindGroup, Buffer};
use std::cell::RefCell;
use std::collections::HashMap;

/// Rows a buffer of [`rows_of`] is filled up to: the most a kernel takes at once.
const TILE: usize = 32;
/// Rows of memory whose scores are held at once by a workgroup.
const HELD: usize = 1024;

/// A buffer for `m` rows of `width`, and for what a product may read past the last of them.
pub fn rows_of(ctx: &Context, m: usize, width: usize) -> Buffer { room(ctx, m.next_multiple_of(TILE) * width) }

/// A dispatch made ready: a pipeline, what it reads and writes, and how many workgroups it takes.
pub struct Op { label: &'static str, pipe: wgpu::ComputePipeline, bound: BindGroup, groups: (u32, u32, u32) }
impl Op {
    pub fn go(&self, ctx: &Context) { crate::record_bound(ctx, self.label, &self.pipe, self.bound.clone(), self.groups); }
}

/// What becomes of a product.
#[derive(Clone, Copy)]
pub enum Then<'a> {
    Nothing,
    /// `silu(it) * the other's`.
    SwiGlu(&'a FileMat),
    /// Added to these rows.
    AddTo(&'a Buffer),
}

/// What is done to every number.
#[derive(Clone, Copy)]
pub enum Each {
    Silu,
    /// `round(tanh(v) * n) / n`, halves to the even side.
    Levels(u32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Heads {
    /// Of the stream; the queries together may be wider.
    pub width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub dh: usize,
    pub eps: f32,
}

/// RMS norm, attention, RMS norm, SwiGLU; no biases.
pub struct Block<'a> {
    pub norm: &'a Tensor,
    /// Queries, keys, values, output.
    pub attention: [&'a FileMat; 4],
    pub mlp_norm: &'a Tensor,
    /// Gate, up, down.
    pub mlp: [&'a FileMat; 3],
}

/// Keys and values of the rows behind, of several copies of a sequence: `[copies, room, kv_heads * dh]` each.
pub struct Memory { pub keys: Buffer, pub values: Buffer }
impl Memory {
    pub fn new(ctx: &Context, z: &Heads, copies: usize, rows: usize) -> Memory {
        let n = copies * rows * z.kv_heads * z.dh;
        Memory { keys: room(ctx, n), values: room(ctx, n) }
    }
}

/// What a row attends to.
#[derive(Clone, Copy)]
pub enum Sight<'a> {
    /// All rows of its own sequence, turned by their place in it.
    Within { turns: &'a Buffer },
    /// Itself and what is behind it. The rows stand at `clock[0]` and after in a memory of `room` rows for each of `copies`;
    /// `turns` is by place, or `None` for a stack that knows no places. One sequence written to several copies is
    /// written to each.
    Behind { memory: &'a [Memory], room: usize, copies: usize, clock: &'a Buffer, turns: Option<&'a Buffer> },
}

/// Makes dispatches ready, and keeps the compiled kernels: a model has one.
pub struct Shop { ctx: Arc<Context>, made: RefCell<HashMap<String, Arc<Kernel>>> }

impl Shop {
    pub fn new(ctx: &Arc<Context>) -> Shop { Shop { ctx: ctx.clone(), made: Default::default() } }

    fn op(&self, label: &'static str, src: String, bufs: &[&Buffer], groups: (usize, usize, usize)) -> Op {
        let k = self.made.borrow_mut().entry(src).or_insert_with_key(|src| Arc::new(Kernel::new(&self.ctx, label, src))).clone();
        let g = (groups.0 as u32, groups.1 as u32, groups.2 as u32);
        assert!(g.0.max(g.1).max(g.2) <= 65535, "{label}: {g:?} workgroups");
        Op { label, bound: k.bind(&self.ctx, bufs), pipe: k.pipeline().clone(), groups: g }
    }
    fn sizes(&self, d: &[usize]) -> Buffer { let mut v: Vec<u32> = d.iter().map(|v| *v as u32).collect(); v.resize(v.len().next_multiple_of(4), 0); unibuf(&self.ctx, &v) }

    /// `rows` rows of `x`, in a buffer from [`rows_of`], times a matrix.
    pub fn product(&self, mat: &FileMat, x: &Buffer, rows: usize, then: Then, out: &Buffer) -> Op { self.product_by(mat, x, rows, then, out, mat.route_few(rows)) }
    fn product_by(&self, mat: &FileMat, x: &Buffer, m: usize, then: Then, out: &Buffer, route: Route) -> Op {
        let (n, k) = (mat.rows, mat.cols);
        let (mode, b, res) = match then {
            Then::Nothing => (Mode::Plain, mat, None),
            Then::SwiGlu(up) => { assert!(up.kind == mat.kind && up.rows == n && up.cols == k); (Mode::SwiGlu, up, None) }
            Then::AddTo(r) => (Mode::Add, mat, Some(r)),
        };
        let route = if mode == Mode::SwiGlu && b.route_few(m) != route { Route::Wgsl } else { route };
        let ((ca, base_a), (cb, base_b)) = (mat.codes.bind(m), b.codes.bind(m));
        let dims = unibuf(&self.ctx, &[m as u32, n as u32, k as u32, 0, base_a + mat.first, 0, mat.bias_at, 0, base_b + b.first, 0, b.bias_at, 0, 1f32.to_bits(), 0, 0, 0]);
        #[cfg(target_os = "macos")]
        if route != Route::Wgsl {
            assert!(x.size() >= (m.next_multiple_of(if m <= 8 { 8 } else { TILE }) * k * 4) as u64, "{m} rows of {k} in a buffer that ends with them");
            let (entry, groups) = metal::entry(mat.kind, mode, route, m, n);
            let (pipe, layout) = metal::pipeline(&self.ctx, entry).expect("only routed here where it builds");
            let bufs = [x, &*ca, &*mat.side, &*cb, &*b.side, res.unwrap_or(x), out, &dims];
            let entries: Vec<_> = bufs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
            let bound = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(entry), layout: &layout, entries: &entries });
            return Op { label: entry, pipe, bound, groups };
        }
        let tile = match m { 1 => 1, 2..=4 => 4, _ => 8 };
        // Words read at once, where all the numbers lie on that grid: two is what most files have in place.
        let at = |f: &FileMat, base: u32| if f.kind == Kind::Bf16 { (base + f.first).trailing_zeros().min(4) } else { 0 };
        let words = (1usize << at(mat, base_a).min(at(b, base_b))) / 4;
        let mut bufs: Vec<&Buffer> = vec![x, &ca, &mat.side];
        if mode == Mode::SwiGlu { bufs.extend([&*cb, &*b.side]); }
        bufs.extend(res);
        bufs.extend([out, &dims]);
        if words >= 2 && n.is_multiple_of(4) {
            // As measured with `examples/few_rows.rs` on an M5 Max and a Radeon 8060S; other devices take the Radeon's.
            let ahead = if self.ctx.backend == wgpu::Backend::Metal { 2 } else { match tile { 1 => 16, 4 => 8, _ => 4 } };
            return self.op("matmul_mlx_few4", four_wgsl(mode, tile, words, ahead), &bufs, (m.div_ceil(tile), n.div_ceil(16), 1));
        }
        self.op("matmul_mlx_few", wgsl(mat.kind, mode, tile), &bufs, (n.div_ceil(4), m.div_ceil(tile), 1))
    }

    /// The RMS norm of `rows` rows of `x`: those at `first`, `first + every` and so on.
    #[allow(clippy::too_many_arguments)]
    pub fn norm(&self, x: &Buffer, (first, every, rows): (usize, usize, usize), weight: &Tensor, eps: f32, out: &Buffer) -> Op {
        let w = weight.contiguous();
        self.op("few_norm", norm_wgsl(w.numel(), eps), &[x, &w.buf, out, &self.sizes(&[first, every])], (rows, 1, 1))
    }

    /// Every number of `x` changed by itself.
    pub fn each(&self, what: Each, x: &Buffer, n: usize, out: &Buffer) -> Op {
        let (label, body) = match what {
            Each::Silu => ("few_silu", "v / (1.0 + exp(-v))".to_string()),
            // Past 20 the tangent is 1, and some devices' own overflows.
            Each::Levels(n) => ("few_levels", format!("round(tanh(clamp(v, vec4<f32>(-20.0), vec4<f32>(20.0))) * {n}.0) / {n}.0")),
        };
        assert!(n.is_multiple_of(4));
        let src = format!("
@group(0) @binding(0) var<storage,read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read_write> out: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{ if (id.x < arrayLength(&out)) {{ let v = x[id.x]; out[id.x] = {body}; }} }}
");
        self.op(label, src, &[x, out], (n.div_ceil(256), 1, 1))
    }

    /// Rows gathered from others: `out[r]` is row `picks[r].1` of source `picks[r].0`, or nothing at all where that is `None`.
    /// Up to five sources, each of rows `width` wide.
    pub fn gather(&self, from: &[&Buffer], picks: &[Option<(usize, usize)>], width: usize, out: &Buffer) -> Op {
        assert!(from.len() <= 5 && width.is_multiple_of(4));
        let mut s = String::new();
        for i in 0..from.len() { let _ = writeln!(s, "@group(0) @binding({i}) var<storage,read> x{i}: array<vec4<f32>>;"); }
        let _ = write!(s, "@group(0) @binding({}) var<storage,read> picks: array<vec2<u32>>;
@group(0) @binding({}) var<storage,read_write> out: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let p = picks[wg.x]; let at = p.y * {q}u; let to = wg.x * {q}u;
    for (var i = li; i < {q}u; i = i + 64u) {{
        var v = vec4<f32>();
        switch p.x {{\n", from.len(), from.len() + 1, q = width / 4);
        for i in 0..from.len() { let _ = writeln!(s, "            case {i}u: {{ v = x{i}[at + i]; }}"); }
        s.push_str("            default: { }\n        }\n        out[to + i] = v;\n    }\n}\n");
        let words: Vec<u32> = picks.iter().flat_map(|p| p.map_or([u32::MAX, 0], |(s, r)| [s as u32, r as u32])).collect();
        let table = self.ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("few.picks"), contents: bytemuck::cast_slice(&words), usage: wgpu::BufferUsages::STORAGE });
        let mut bufs = from.to_vec();
        bufs.extend([&table, out]);
        self.op("few_gather", s, &bufs, (picks.len(), 1, 1))
    }

    /// Keys and values (`rows` rows of each of `given` sequences) written into the memory at `clock[0]`, one sequence into
    /// every copy or each into its own; turned by their place when there are `turns`, which the values never are.
    #[allow(clippy::too_many_arguments)]
    pub fn keep(&self, z: &Heads, k: &Buffer, v: &Buffer, (given, rows): (usize, usize), memory: &Memory, (copies, room): (usize, usize), clock: &Buffer, turns: Option<&Buffer>) -> Op {
        assert!(given == 1 || given == copies);
        let mut bufs = vec![k, v, &memory.keys, &memory.values, clock];
        let d = self.sizes(&[rows, room, given]);
        bufs.push(&d);
        bufs.extend(turns);
        self.op("few_keep", keep_wgsl(z, turns.is_some()), &bufs, (rows, copies, 1))
    }

    /// The blocks over `sequences` of `rows` rows. The stream goes back and forth between the two buffers `x`, starting in
    /// the first and ending in the one whose number is returned.
    pub fn blocks(&self, z: &Heads, blocks: &[Block], sight: Sight, (sequences, rows): (usize, usize), x: [&Buffer; 2]) -> (Vec<Op>, usize) {
        let m = sequences * rows;
        let (qw, kw, ff) = (z.heads * z.dh, z.kv_heads * z.dh, blocks[0].mlp[0].rows);
        assert!(z.dh.is_multiple_of(8) && z.heads.is_multiple_of(z.kv_heads) && z.width.is_multiple_of(4));
        let c = &*self.ctx;
        let [normed, q, k, v, seen, inner] = [z.width, qw, kw, kw, qw, ff].map(|w| rows_of(c, m, w));
        let mut ops = Vec::with_capacity(blocks.len() * 10);
        for (i, b) in blocks.iter().enumerate() {
            let [wq, wk, wv, wo] = b.attention;
            assert!(wq.rows == qw && wk.rows == kw && wv.rows == kw && wo.rows == z.width && b.mlp[0].rows == ff && b.mlp[2].rows == z.width, "block {i} is not of the sizes given");
            let all = (0, 1, m);
            ops.push(self.norm(x[0], all, b.norm, z.eps, &normed));
            for (mat, out) in [(wq, &q), (wk, &k), (wv, &v)] { ops.push(self.product(mat, &normed, m, Then::Nothing, out)); }
            match sight {
                Sight::Within { turns } => ops.push(self.op("few_within", within_wgsl(z, rows), &[&q, &k, &v, turns, &seen], (z.heads, sequences, 1))),
                Sight::Behind { memory, room, copies, clock, turns } => {
                    ops.push(self.keep(z, &k, &v, (sequences, rows), &memory[i], (copies, room), clock, turns));
                    let mut bufs = vec![&q, &memory[i].keys, &memory[i].values, &seen, clock];
                    let d = self.sizes(&[rows, room]);
                    bufs.push(&d);
                    bufs.extend(turns);
                    ops.push(self.op("few_behind", behind_wgsl(z, turns.is_some()), &bufs, (z.heads, rows, sequences)));
                }
            }
            ops.push(self.product(wo, &seen, m, Then::AddTo(x[0]), x[1]));
            ops.push(self.norm(x[1], all, b.mlp_norm, z.eps, &normed));
            ops.push(self.product(b.mlp[0], &normed, m, Then::SwiGlu(b.mlp[1]), &inner));
            // Two additions to the stream a block, so it ends where it began.
            ops.push(self.product(b.mlp[2], &inner, m, Then::AddTo(x[1]), x[0]));
        }
        (ops, 0)
    }

    /// One step along a flow with guidance: `x [n, size]` goes `by` (a width of time and a weight, two f32) along the
    /// velocity `v [2n * rows, w]`, whose last `size / w` rows of a sequence are the ones meant: `n` sequences that were told
    /// what to say, then `n` that were not. The untold one is first scaled to the told one's length along itself
    /// (CFG-Zero*).
    pub fn along(&self, v: &Buffer, by: &Buffer, x: &Buffer, n: usize, rows: usize, (size, w): (usize, usize)) -> Op {
        assert!(size == 256 && size.is_multiple_of(w) && w.is_multiple_of(4));
        let src = format!("
@group(0) @binding(0) var<storage,read> v: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read_write> x: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> by: vec4<f32>;
var<workgroup> part: array<vec2<f32>, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let told = v[(wg.x * {rows}u + {skip}u) * {q}u + li]; let not_told = v[((wg.x + {n}u) * {rows}u + {skip}u) * {q}u + li];
    part[li] = vec2<f32>(dot(told, not_told), dot(not_told, not_told));
    workgroupBarrier();
    var s = vec2<f32>(); for (var l = 0u; l < 64u; l = l + 1u) {{ s = s + part[l]; }}
    let base = not_told * (s.x / (s.y + 1e-8));
    x[wg.x * 64u + li] = x[wg.x * 64u + li] - by.x * (base + by.y * (told - base));
}}
", skip = rows - size / w, q = w / 4);
        self.op("few_along", src, &[v, x, by], (n, 1, 1))
    }
}

/// Numbers on their way back to the host while the device works on.
pub struct Look { buf: Buffer, sent: std::cell::Cell<Option<(wgpu::SubmissionIndex, usize)>> }
impl Look {
    pub fn new(ctx: &Context, n: usize) -> Look {
        Look { buf: ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("few.look"), size: (n * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), sent: Default::default() }
    }
    /// Hand over what is recorded, and after it a copy of the first so many f32s of each buffer.
    pub fn send(&self, ctx: &Context, from: &[(&Buffer, usize)]) {
        crate::flush_batch(ctx);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        let mut at = 0;
        for (b, n) in from { enc.copy_buffer_to_buffer(b, 0, &self.buf, at as u64 * 4, *n as u64 * 4); at += n; }
        let sent = ctx.queue.submit([enc.finish()]);
        self.buf.slice(..at as u64 * 4).map_async(wgpu::MapMode::Read, |r| r.expect("reading what was made"));
        self.sent.set(Some((sent, at)));
    }
    /// Wait for what was sent.
    pub fn read(&self, ctx: &Context) -> Vec<f32> {
        let (sent, n) = self.sent.take().expect("something was sent");
        let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: Some(sent), timeout: None });
        let v = { let m = self.buf.slice(..n as u64 * 4).get_mapped_range().expect("mapped once the copy is done"); bytemuck::cast_slice::<u8, f32>(&m).to_vec() };
        self.buf.unmap();
        v
    }
    pub fn waits(&self) -> bool { let s = self.sent.take(); let w = s.is_some(); self.sent.set(s); w }
}

/// Hand over what is recorded where submissions must be short, and not on Metal, where one more only costs.
pub fn breathe(ctx: &Context) { if !crate::as_measured_on_metal(ctx) { crate::submit_open(ctx); } }

/// `(cos, sin)` pairs for the kernels here: `angle(place, c)` for `c < dh / 2`.
pub fn turns(ctx: &Context, places: usize, dh: usize, angle: impl Fn(usize, usize) -> f32) -> Buffer {
    let v: Vec<f32> = (0..places).flat_map(|p| (0..dh / 2).map(move |c| (p, c))).flat_map(|(p, c)| { let (s, c) = (angle(p, c) as f64).sin_cos(); [c as f32, s as f32] }).collect();
    crate::dtype::ink2::weights(ctx, &v)
}

// ---- the kernels ----

/// The portable kernel for few rows of BF16 numbers that lie on a grid of `words` (two or four) words. Against
/// [`super::wgsl`]: a thread makes four outputs of every number of `x` it reads; it asks for `ahead` fours of weights at
/// once, of each of its rows; and the workgroups that follow each other are other rows of the same outputs, which find the
/// weights in a cache. Over matrices that come from memory it is 3 to 6 times as fast for 20 rows and more on a Radeon
/// 8060S and up to twice for fewer; on an M5 Max without its tensor units mostly twice.
fn four_wgsl(mode: Mode, tile: usize, words: usize, ahead: usize) -> String {
    let two = mode == Mode::SwiGlu;
    let codes = format!("array<vec{words}<u32>>");
    let mut names = vec!["var<storage,read> x: array<vec4<f32>>".to_string(), format!("var<storage,read> ca: {codes}"), "var<storage,read> sa: array<u32>".into()];
    if two { names.extend([format!("var<storage,read> cb: {codes}"), "var<storage,read> sb: array<u32>".into()]); }
    if mode == Mode::Add { names.push("var<storage,read> res: array<f32>".into()); }
    names.extend(["var<storage,read_write> out: array<f32>".into(), "var<uniform> d: array<vec4<u32>, 4>".into()]);
    let mut s = String::new();
    for (i, n) in names.iter().enumerate() { let _ = writeln!(s, "@group(0) @binding({i}) {n};"); }
    let parts = if two { &["a", "b"][..] } else { &["a"] };
    for p in parts { let _ = writeln!(s, "var<workgroup> part_{p}: array<vec4<f32>, {}>;", 64 * tile); }
    let _ = write!(s, "fn four(v: vec2<u32>) -> vec4<f32> {{ return bitcast<vec4<f32>>(vec4<u32>(v.x << 16u, v.x & 0xffff0000u, v.y << 16u, v.y & 0xffff0000u)); }}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let m0 = wg.x * {tile}u; let o = (wg.y * 4u + (li >> 4u)) * 4u; let lane = li & 15u;
    let quads = d[0].z >> 2u; let groups = d[0].z >> 6u;
    if (o < d[0].y) {{\n");
    for (p, at) in parts.iter().zip([1, 2]) {
        let _ = writeln!(s, "    {{\n        let w0 = (d[{at}].x >> 3u) + (d[{at}].y + o) * quads; let w1 = w0 + quads; let w2 = w1 + quads; let w3 = w2 + quads;");
        for r in 0..tile { let _ = writeln!(s, "        let x{r} = (m0 + {r}u) * quads; var t{r} = vec4<f32>();"); }
        let _ = writeln!(s, "        for (var g = lane; g < groups; g = g + 16u) {{ for (var q = g * 16u; q < g * 16u + 16u; q = q + {ahead}u) {{");
        for w in 0..4 {
            for j in 0..ahead * 2 / words { let _ = write!(s, " let c{w}_{j} = c{p}[{} + {j}u];", if words == 4 { format!("((w{w} + q) >> 1u)") } else { format!("w{w} + q") }); }
            s.push('\n');
        }
        for r in 0..tile { for j in 0..ahead { let _ = write!(s, " let v{r}_{j} = x[x{r} + q + {j}u];"); } s.push('\n'); }
        for j in 0..ahead {
            s.push_str("            {");
            for w in 0..4 { let _ = write!(s, " let w{w} = four(c{w}_{});", if words == 4 { format!("{}.{}", j / 2, ["xy", "zw"][j % 2]) } else { j.to_string() }); }
            for r in 0..tile { let _ = write!(s, "\n              t{r} = t{r} + vec4<f32>(dot(w0, v{r}_{j}), dot(w1, v{r}_{j}), dot(w2, v{r}_{j}), dot(w3, v{r}_{j}));"); }
            s.push_str(" }\n");
        }
        s.push_str("        } }\n");
        for r in 0..tile { let _ = writeln!(s, "        part_{p}[{}u + li] = t{r};", 64 * r); }
        s.push_str("    }\n");
    }
    // Then a thread adds up a row.
    let _ = write!(s, "    }}\n    workgroupBarrier();
    let m = m0 + lane;
    if (lane >= {tile}u || m >= d[0].x || o >= d[0].y) {{ return; }}
    let lot = lane * 64u + (li & 48u);\n");
    for (p, at) in parts.iter().zip([1, 2]) {
        let _ = writeln!(s, "    var {p} = part_{p}[lot]; for (var l = 1u; l < 16u; l = l + 1u) {{ {p} = {p} + part_{p}[lot + l]; }}
    if (d[{at}].z != 0xffffffffu) {{ let i = d[{at}].z + d[{at}].y + o; {p} = {p} + bitcast<vec4<f32>>(vec4<u32>(s{p}[i], s{p}[i + 1u], s{p}[i + 2u], s{p}[i + 3u])); }}");
    }
    s.push_str("    let to = m * d[0].y + o;\n");
    s.push_str(match mode {
        Mode::Plain => "",
        Mode::SwiGlu => "    a = a / (1.0 + exp(-a)) * b;\n",
        Mode::Add => "    a = vec4<f32>(res[to], res[to + 1u], res[to + 2u], res[to + 3u]) + bitcast<f32>(d[3].x) * a;\n",
        Mode::Glu => unreachable!("no blocks with a GLU"),
    });
    s.push_str("    out[to] = a.x; out[to + 1u] = a.y; out[to + 2u] = a.z; out[to + 3u] = a.w;\n}\n");
    s
}

fn norm_wgsl(width: usize, eps: f32) -> String {
    format!("
@group(0) @binding(0) var<storage,read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> weight: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> out: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> d: vec4<u32>;
var<workgroup> part: array<f32, 64>;
const Q = {q}u;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let at = (d.x + wg.x * d.y) * Q; let to = wg.x * Q;
    var t = 0.0; for (var i = li; i < Q; i = i + 64u) {{ t = t + dot(x[at + i], x[at + i]); }}
    part[li] = t;
    workgroupBarrier();
    var all = 0.0; for (var l = 0u; l < 64u; l = l + 1u) {{ all = all + part[l]; }}
    let by = 1.0 / sqrt(all / {width}.0 + {eps:e}f);
    for (var i = li; i < Q; i = i + 64u) {{ out[to + i] = x[at + i] * by * weight[i]; }}
}}
", q = width / 4)
}

/// `turned(v, lower half?)`: two halves of a head turned by the place's angles, a vec4 of each at a time.
const TURN: &str = "
struct Two { a: vec4<f32>, b: vec4<f32> }
fn turn(a: vec4<f32>, b: vec4<f32>, at: u32) -> Two {
    let t = turns[at]; let u = turns[at + 1u];
    let c = vec4<f32>(t.x, t.z, u.x, u.z); let s = vec4<f32>(t.y, t.w, u.y, u.w);
    return Two(a * c - b * s, b * c + a * s);
}
";

fn keep_wgsl(z: &Heads, turned: bool) -> String {
    let (q, half) = (z.dh / 4, z.dh / 8);
    let (table, key) = if turned {
        (format!("@group(0) @binding(6) var<storage,read> turns: array<vec4<f32>>;{TURN}"),
         format!("let c = i % {q}u; if (c < {half}u) {{ let p = turn(k[at + i], k[at + i + {half}u], (clock.x + wg.x) * {q}u + 2u * c); keys[to + i] = p.a; keys[to + i + {half}u] = p.b; }}"))
    } else { (String::new(), "keys[to + i] = k[at + i];".into()) };
    format!("
@group(0) @binding(0) var<storage,read> k: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> v: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> keys: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> values: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> clock: vec4<u32>;
@group(0) @binding(5) var<uniform> d: vec4<u32>;
{table}
const W = {}u;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let at = (min(wg.y, d.z - 1u) * d.x + wg.x) * W; let to = (wg.y * d.y + clock.x + wg.x) * W;
    for (var i = li; i < W; i = i + 64u) {{ values[to + i] = v[at + i]; {key} }}
}}
", z.kv_heads * q)
}

/// Every row of a sequence of `rows` over all of them, a workgroup a head and sequence.
fn within_wgsl(z: &Heads, rows: usize) -> String {
    let (q, half) = (z.dh / 4, z.dh / 8);
    format!("
@group(0) @binding(0) var<storage,read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> k: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> v: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read> turns: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> out: array<vec4<f32>>;
{TURN}
const L = {rows}u; const Q = {q}u; const HALF = {half}u;
var<workgroup> qs: array<vec4<f32>, {held}>; var<workgroup> ks: array<vec4<f32>, {held}>; var<workgroup> score: array<f32, {pairs}>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let h = wg.x * Q; let kh = wg.x / {share}u * Q; let first = wg.y * L;
    for (var i = li; i < L * HALF; i = i + 64u) {{
        let r = i / HALF; let c = i % HALF;
        let qa = (first + r) * {qw}u + h + c; let ka = (first + r) * {kw}u + kh + c;
        let a = turn(q[qa], q[qa + HALF], r * Q + 2u * c); let b = turn(k[ka], k[ka + HALF], r * Q + 2u * c);
        qs[r * Q + c] = a.a; qs[r * Q + c + HALF] = a.b; ks[r * Q + c] = b.a; ks[r * Q + c + HALF] = b.b;
    }}
    workgroupBarrier();
    for (var i = li; i < L * L; i = i + 64u) {{
        let a = i / L * Q; let b = i % L * Q; var t = 0.0;
        for (var c = 0u; c < Q; c = c + 1u) {{ t = t + dot(qs[a + c], ks[b + c]); }}
        score[i] = t * {scale:e}f;
    }}
    workgroupBarrier();
    for (var i = li; i < L * Q; i = i + 64u) {{
        let r = i / Q; let c = i % Q;
        var m = score[r * L]; for (var j = 1u; j < L; j = j + 1u) {{ m = max(m, score[r * L + j]); }}
        var all = 0.0; var acc = vec4<f32>();
        for (var j = 0u; j < L; j = j + 1u) {{ let e = exp(score[r * L + j] - m); all = all + e; acc = acc + e * v[(first + j) * {kw}u + kh + c]; }}
        out[(first + r) * {qw}u + h + c] = acc / all;
    }}
}}
", held = rows * q, pairs = rows * rows, share = z.heads / z.kv_heads, qw = z.heads * q, kw = z.kv_heads * q, scale = 1.0 / (z.dh as f64).sqrt())
}

/// A row over itself and all rows before it in the memory, a workgroup a head and row: `HELD` rows at a time, each lot's
/// share counted from the largest score so far.
fn behind_wgsl(z: &Heads, turned: bool) -> String {
    let (q, half) = (z.dh / 4, z.dh / 8);
    let (table, query) = if turned {
        (format!("@group(0) @binding(6) var<storage,read> turns: array<vec4<f32>>;{TURN}"),
         format!("if (li < {half}u) {{ let p = turn(q[qb + li], q[qb + li + {half}u], me * Q + 2u * li); mine[li] = p.a; mine[li + {half}u] = p.b; }}"))
    } else { (String::new(), "if (li < Q) { mine[li] = q[qb + li]; }".into()) };
    format!("
@group(0) @binding(0) var<storage,read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> keys: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> values: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> out: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> clock: vec4<u32>;
@group(0) @binding(5) var<uniform> d: vec4<u32>;
{table}
const Q = {q}u; const HELD = {HELD}u;
var<workgroup> mine: array<vec4<f32>, {q}>; var<workgroup> score: array<f32, {HELD}>; var<workgroup> most: array<f32, 64>;
var<workgroup> sum: array<f32, 64>; var<workgroup> part: array<vec4<f32>, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let kh = wg.x / {share}u; let me = clock.x + wg.y; let n = me + 1u; let base = wg.z * d.y;
    let qb = ((wg.z * d.x + wg.y) * {heads}u + wg.x) * Q;
    {query}
    workgroupBarrier();
    let c = li & 31u;
    var top = 0.0; var all = 0.0; var acc = vec4<f32>();
    for (var lot = 0u; lot < n; lot = lot + HELD) {{
        let here = min(n - lot, HELD);
        var m = -3.0e38;
        for (var r = li; r < here; r = r + 64u) {{
            let at = ((base + lot + r) * {kv}u + kh) * Q; var t = 0.0;
            for (var i = 0u; i < Q; i = i + 1u) {{ t = t + dot(mine[i], keys[at + i]); }}
            t = t * {scale:e}f; score[r] = t; m = max(m, t);
        }}
        most[li] = m;
        workgroupBarrier();
        for (var l = 0u; l < 64u; l = l + 1u) {{ m = max(m, most[l]); }}
        if (lot == 0u) {{ top = m; }}
        m = max(m, top);
        let less = exp(top - m); top = m; all = all * less; acc = acc * less;
        for (var r = li; r < here; r = r + 64u) {{ all = all + exp(score[r] - m); }}
        if (c < Q) {{
            for (var r = li >> 5u; r < here; r = r + 2u) {{ acc = acc + exp(score[r] - m) * values[((base + lot + r) * {kv}u + kh) * Q + c]; }}
        }}
        workgroupBarrier();
    }}
    sum[li] = all; part[li] = acc;
    workgroupBarrier();
    if (li >= Q) {{ return; }}
    all = 0.0; for (var l = 0u; l < 64u; l = l + 1u) {{ all = all + sum[l]; }}
    out[qb + li] = (part[li] + part[li + 32u]) / all;
}}
", share = z.heads / z.kv_heads, heads = z.heads, kv = z.kv_heads, scale = 1.0 / (z.dh as f64).sqrt())
}

#[cfg(test)]
mod tests {
    use super::super::tests::{ctx, matrix, Rng};
    use super::*;
    use crate::dtype::ink2::{read, uniform, upload, weights};

    fn silu(a: f64) -> f64 { a / (1.0 + (-a).exp()) }
    fn worst(got: &[f32], want: &[f64]) -> (f64, f64) {
        assert_eq!(got.len(), want.len());
        (got.iter().zip(want).map(|(g, w)| if g.is_finite() { (*g as f64 - w).abs() } else { f64::INFINITY }).fold(0.0, f64::max), want.iter().fold(0.0, |m, v| m.max(v.abs())))
    }
    fn some(rng: &mut Rng, n: usize) -> Vec<f32> { (0..n).map(|_| rng.unit()).collect() }

    /// `x·Wᵀ + b` in f64.
    fn times(x: &[f64], w: &[f64], b: &[f64], cols: usize) -> Vec<f64> {
        x.chunks(cols).flat_map(|r| w.chunks(cols).zip(b).map(move |(w, b)| b + r.iter().zip(w).map(|(x, w)| x * w).sum::<f64>())).collect()
    }

    /// Products of a few rows, by either route, against f64.
    #[test]
    fn a_few_rows_are_multiplied_as_the_format_says() {
        let Some(ctx) = ctx() else { return };
        let (shop, mut rng) = (Shop::new(&ctx), Rng(21));
        // On a grid of four words, of two, and on none.
        for (off_a, off_b, m, rows, cols) in [(0, 0, 1, 32, 64), (8, 0, 1, 40, 2048), (2, 8, 5, 96, 256), (0, 16, 4, 68, 1024), (0, 0, 8, 256, 64), (8, 8, 9, 64, 512), (0, 0, 22, 288, 256), (4, 0, 22, 288, 256), (0, 8, 88, 128, 768)] {
            let (a, wa, ba) = matrix(&ctx, &mut rng, Kind::Bf16, off_a, rows, cols, true, "thin");
            let (b, wb, bb) = matrix(&ctx, &mut rng, Kind::Bf16, off_b, rows, cols, false, "thin");
            let (x, res) = (some(&mut rng, m * cols), some(&mut rng, m * rows));
            let (xb, rb, out) = (rows_of(&ctx, m, cols), weights(&ctx, &res), room(&ctx, m * rows));
            upload(&ctx, &xb, 0, &x);
            let x: Vec<f64> = x.iter().map(|v| *v as f64).collect();
            let (ya, yb) = (times(&x, &wa, &ba, cols), times(&x, &wb, &bb, cols));
            let swi: Vec<f64> = ya.iter().zip(&yb).map(|(g, u)| silu(*g) * u).collect();
            let add: Vec<f64> = ya.iter().zip(&res).map(|(y, r)| *r as f64 + y).collect();
            let mut routes = vec![(Route::Wgsl, 2e-6)];
            if a.thin() { routes.push((Route::Thin, 3e-3)); } else { eprintln!("no tensor units for a few rows here"); }
            for (route, tol) in routes {
                for (what, then, want) in [("plain", Then::Nothing, &ya), ("swiglu", Then::SwiGlu(&b), &swi), ("added", Then::AddTo(&rb), &add)] {
                    shop.product_by(&a, &xb, m, then, &out, route).go(&ctx);
                    let (off, size) = worst(&read(&ctx, &out, m * rows), want);
                    assert!(off < tol * size, "{route:?} {what}, {m} x [{rows}, {cols}] at {off_a} and {off_b}: off by {off:.2e} of {size:.2e}");
                }
            }
        }
    }

    /// A matrix, and its numbers and biases in f64.
    type Known = (FileMat, Vec<f64>, Vec<f64>);
    struct Small { z: Heads, mats: Vec<Vec<Known>>, norms: Vec<[Vec<f32>; 2]>, turns: Vec<[f64; 2]>, turned: Buffer, on_device: Vec<[Tensor; 2]> }
    impl Small {
        fn new(ctx: &Arc<Context>, rng: &mut Rng, layers: usize, places: usize) -> Small {
            let (width, heads, kv_heads, dh, ff) = (256, 8, 2, 32, 512);
            let z = Heads { width, heads, kv_heads, dh, eps: 1e-5 };
            let shapes = [(heads * dh, width), (kv_heads * dh, width), (kv_heads * dh, width), (width, heads * dh), (ff, width), (ff, width), (width, ff)];
            let mats = (0..layers).map(|_| shapes.iter().enumerate().map(|(i, (r, c))| matrix(ctx, rng, Kind::Bf16, i % 2 * 2, *r, *c, false, "stack")).collect()).collect();
            let mut s = Small { z, mats, norms: vec![], turns: vec![], turned: room(ctx, 4), on_device: vec![] };
            s.norms = (0..layers).map(|_| [0; 2].map(|_| some(rng, width).iter().map(|v| 1.0 + 0.3 * v).collect())).collect();
            s.on_device = s.norms.iter().map(|n| [0, 1].map(|i| Tensor::from_vec(ctx, &n[i], &[width]))).collect();
            let angle = |p: usize, c: usize| p as f32 * 0.7 / (1.0 + c as f32);
            s.turns = (0..places).flat_map(|p| (0..dh / 2).map(move |c| { let (s, c) = (angle(p, c) as f64).sin_cos(); [c, s] })).collect();
            s.turned = turns(ctx, places, dh, angle);
            s
        }
        fn blocks(&self) -> Vec<Block<'_>> {
            self.mats.iter().zip(&self.on_device).map(|(m, n)| Block { norm: &n[0], attention: [&m[0].0, &m[1].0, &m[2].0, &m[3].0], mlp_norm: &n[1], mlp: [&m[4].0, &m[5].0, &m[6].0] }).collect()
        }
        fn norm(&self, x: &[f64], w: &[f32]) -> Vec<f64> {
            x.chunks(self.z.width).flat_map(|r| { let by = 1.0 / (r.iter().map(|v| v * v).sum::<f64>() / r.len() as f64 + 1e-5).sqrt(); r.iter().zip(w).map(move |(v, w)| v * by * *w as f64) }).collect()
        }
        /// One sequence in f64: row `r` sees row `s` when `sees(r, s)`.
        fn exact(&self, x: &[f64], turned: bool, sees: impl Fn(usize, usize) -> bool) -> Vec<f64> {
            let z = &self.z;
            let (mut x, rows) = (x.to_vec(), x.len() / z.width);
            let turn = |v: &[f64], p: usize| -> Vec<f64> {
                if !turned { return v.to_vec(); }
                let h = z.dh / 2; let t = &self.turns[p * h..][..h];
                (0..z.dh).map(|c| if c < h { v[c] * t[c][0] - v[c + h] * t[c][1] } else { v[c] * t[c - h][0] + v[c - h] * t[c - h][1] }).collect()
            };
            for (m, n) in self.mats.iter().zip(&self.norms) {
                let by = |i: usize, x: &[f64]| times(x, &m[i].1, &m[i].2, m[i].0.cols);
                let s = self.norm(&x, &n[0]);
                let (q, k, v) = (by(0, &s), by(1, &s), by(2, &s));
                let mut seen = Vec::new();
                for r in 0..rows { for h in 0..z.heads {
                    let mine = turn(&q[(r * z.heads + h) * z.dh..][..z.dh], r);
                    let share: Vec<(f64, usize)> = (0..rows).filter(|s| sees(r, *s)).map(|s| {
                        let at = (s * z.kv_heads + h * z.kv_heads / z.heads) * z.dh;
                        ((turn(&k[at..][..z.dh], s).iter().zip(&mine).map(|(a, b)| a * b).sum::<f64>() / (z.dh as f64).sqrt()).exp(), at)
                    }).collect();
                    let all: f64 = share.iter().map(|s| s.0).sum();
                    seen.extend((0..z.dh).map(|c| share.iter().map(|(e, at)| e * v[at + c]).sum::<f64>() / all));
                } }
                x.iter_mut().zip(by(3, &seen)).for_each(|(x, y)| *x += y);
                let s = self.norm(&x, &n[1]);
                let inner: Vec<f64> = by(4, &s).iter().zip(by(5, &s)).map(|(g, u)| silu(*g) * u).collect();
                x.iter_mut().zip(by(6, &inner)).for_each(|(x, y)| *x += y);
            }
            x
        }
    }
    /// What the route taken here may be off by: single precision, or the rounding of the tensor units' inputs through the blocks.
    fn allowed(ctx: &Context) -> f64 { if tensor_units(ctx) { 6e-3 } else { 2e-5 } }

    /// Sequences side by side, each seeing itself whole.
    #[test]
    fn blocks_within_sequences_are_their_definition() {
        let Some(ctx) = ctx() else { return };
        let (shop, mut rng) = (Shop::new(&ctx), Rng(4));
        let s = Small::new(&ctx, &mut rng, 3, 16);
        for (sequences, rows) in [(2, 11), (4, 5), (1, 5), (8, 11)] {
            let given = some(&mut rng, sequences * rows * s.z.width);
            let x = [weights(&ctx, &given), room(&ctx, given.len())];
            let (ops, end) = shop.blocks(&s.z, &s.blocks(), Sight::Within { turns: &s.turned }, (sequences, rows), [&x[0], &x[1]]);
            let want: Vec<f64> = given.chunks(rows * s.z.width).flat_map(|x| s.exact(&x.iter().map(|v| *v as f64).collect::<Vec<_>>(), true, |_, _| true)).collect();
            // Again and again, from the same start.
            for _ in 0..2 {
                upload(&ctx, &x[0], 0, &given);
                crate::batch(&ctx, || for o in &ops { o.go(&ctx); });
                let (off, size) = worst(&read(&ctx, &x[end], given.len()), &want);
                assert!(off < allowed(&ctx) * size, "{sequences} of {rows}: off by {off:.2e} of {size:.2e}");
            }
        }
    }

    /// A text taken in once, kept for several copies, and each copy going its own way a row at a time, past the
    /// number of rows whose scores fit at once.
    #[test]
    fn blocks_behind_a_memory_are_their_definition() {
        let Some(ctx) = ctx() else { return };
        let (shop, mut rng) = (Shop::new(&ctx), Rng(5));
        for (turned, first, copies, steps) in [(true, 7, 3, 4), (false, 7, 2, 3), (true, HELD + 5, 1, 2)] {
            let places = first + steps;
            let s = Small::new(&ctx, &mut rng, 2, places);
            let w = s.z.width;
            let memory: Vec<Memory> = (0..2).map(|_| Memory::new(&ctx, &s.z, copies, places)).collect();
            let clock = uniform(&ctx, &[0; 4]);
            let sight = Sight::Behind { memory: &memory, room: places, copies, clock: &clock, turns: turned.then_some(&s.turned) };
            let text = some(&mut rng, first * w);
            let x = [weights(&ctx, &text), room(&ctx, text.len())];
            // Not all at once: what is behind the second lot is only in the memory.
            let split = first / 2;
            let y = [room(&ctx, copies * w), room(&ctx, copies * w)];
            let mut said: Vec<Vec<f64>> = vec![text.iter().map(|v| *v as f64).collect(); copies];
            let mut got = Vec::new();
            for (from, rows) in [(0, split), (split, first - split)] {
                let (ops, end) = shop.blocks(&s.z, &s.blocks(), sight, (1, rows), [&x[0], &x[1]]);
                upload(&ctx, &x[0], 0, &text[from * w..][..rows * w]);
                crate::dtype::ink2::set_uniform(&ctx, &clock, &[from as u32, 0, 0, 0]);
                crate::batch(&ctx, || for o in &ops { o.go(&ctx); });
                got.extend(read(&ctx, &x[end], rows * w));
            }
            let (off, size) = worst(&got, &s.exact(&said[0], turned, |r, t| t <= r));
            assert!(off < allowed(&ctx) * size, "the text, {first} rows: off by {off:.2e} of {size:.2e}");
            let (ops, end) = shop.blocks(&s.z, &s.blocks(), sight, (copies, 1), [&y[0], &y[1]]);
            for step in 0..steps {
                let next = some(&mut rng, copies * w);
                upload(&ctx, &y[0], 0, &next);
                crate::dtype::ink2::set_uniform(&ctx, &clock, &[(first + step) as u32, 0, 0, 0]);
                crate::batch(&ctx, || for o in &ops { o.go(&ctx); });
                let got = read(&ctx, &y[end], copies * w);
                for (c, said) in said.iter_mut().enumerate() {
                    said.extend(next[c * w..][..w].iter().map(|v| *v as f64));
                    let all = s.exact(said, turned, |r, t| t <= r);
                    let (off, size) = worst(&got[c * w..][..w], &all[all.len() - w..]);
                    assert!(off < allowed(&ctx) * size, "copy {c}, {step} after {first}: off by {off:.2e} of {size:.2e}");
                }
            }
        }
    }

    #[test]
    fn the_small_kernels_are_their_definitions() {
        let Some(ctx) = ctx() else { return };
        let (shop, mut rng) = (Shop::new(&ctx), Rng(6));
        let x: Vec<f32> = some(&mut rng, 520).iter().map(|v| 3.0 * v).collect();
        let (xb, out) = (weights(&ctx, &x), room(&ctx, 520));
        shop.each(Each::Silu, &xb, 520, &out).go(&ctx);
        let (off, _) = worst(&read(&ctx, &out, 520), &x.iter().map(|v| silu(*v as f64)).collect::<Vec<_>>());
        assert!(off < 1e-6, "silu: {off:.2e}");
        shop.each(Each::Levels(9), &xb, 520, &out).go(&ctx);
        let (off, _) = worst(&read(&ctx, &out, 520), &x.iter().map(|v| ((*v as f64).tanh() * 9.0).round_ties_even() / 9.0).collect::<Vec<_>>());
        assert!(off < 1e-6, "levels: {off:.2e}");
        // Every second of five rows of 104, from the second on.
        let w: Vec<f32> = some(&mut rng, 104);
        shop.norm(&xb, (1, 2, 2), &Tensor::from_vec(&ctx, &w, &[104]), 1e-5, &out).go(&ctx);
        let want: Vec<f64> = [1, 3].iter().flat_map(|r| { let r = &x[r * 104..][..104]; let by = (r.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / 104.0 + 1e-5).sqrt(); r.iter().zip(&w).map(move |(v, w)| *v as f64 / by * *w as f64) }).collect();
        let (off, size) = worst(&read(&ctx, &out, 208), &want);
        assert!(off < 1e-6 * size, "norm: {off:.2e} of {size:.2e}");
        let y = some(&mut rng, 208);
        shop.gather(&[&xb, &weights(&ctx, &y)], &[Some((1, 1)), None, Some((0, 4)), Some((1, 0))], 104, &out).go(&ctx);
        let want: Vec<f32> = [&y[104..], &[0.0; 104][..], &x[416..], &y[..104]].concat();
        assert_eq!(read(&ctx, &out, 416), want, "gathered rows");
        // Two takes, five rows a sequence, of which the last four are the velocity.
        let (v, at) = (some(&mut rng, 4 * 5 * 64), some(&mut rng, 512));
        let moved = weights(&ctx, &at);
        shop.along(&weights(&ctx, &v), &uniform(&ctx, &[0.25f32.to_bits(), 1.6f32.to_bits(), 0, 0]), &moved, 2, 5, (256, 64)).go(&ctx);
        let want: Vec<f64> = (0..2).flat_map(|n| {
            let part = |s: usize| v[(s * 5 + 1) * 64..][..256].iter().map(|v| *v as f64).collect::<Vec<_>>();
            let (told, not) = (part(n), part(n + 2));
            let k = told.iter().zip(&not).map(|(a, b)| a * b).sum::<f64>() / (not.iter().map(|b| b * b).sum::<f64>() + 1e-8);
            let at = &at[n * 256..];
            (0..256).map(|i| at[i] as f64 - 0.25 * (not[i] * k + 1.6f32 as f64 * (told[i] - not[i] * k))).collect::<Vec<_>>()
        }).collect();
        let (off, size) = worst(&read(&ctx, &moved, 512), &want);
        assert!(off < 2e-6 * size, "a step along the flow: {off:.2e} of {size:.2e}");
        let look = Look::new(&ctx, 520);
        look.send(&ctx, &[(&xb, 8), (&moved, 4)]);
        assert!(look.waits());
        assert_eq!(look.read(&ctx)[..8], x[..8]);
        assert!(!look.waits());
    }
}
