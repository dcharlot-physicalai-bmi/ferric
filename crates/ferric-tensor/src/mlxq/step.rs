//! **A decoder that writes a token at a time**, over matrices read from an MLX file ([`FileMat`]): its own rows
//! behind it, a memory of something heard or seen beside it (cross attention), and the choice of the next token, all
//! on the device.
//!
//! Composed of tensors, a token of such a decoder is some 140 small operations, and on an M5 Max nearly all of its
//! 3.5 ms went into making buffers, starting kernels and waiting for a number to come back. Here a layer is eight
//! kernels, their buffers and bindings are made once, and the next step looks the chosen token up by itself: steps
//! are recorded [`AHEAD`] at a time and what the ones before chose is read while they run. The few steps past the
//! end are thrown away.
//!
//! Every kernel works in f32 and computes what the composed operations do, with the sums grouped differently.

use super::*;
use crate::dtype::ink2::{upload, upload_words, work as room, BindGroup, Buffer, Kernel};

/// Steps recorded between two looks at what was chosen.
const AHEAD: usize = 4;
/// Rows of memory one workgroup attends to. A head has a workgroup for every so many of them, and a second kernel
/// puts their shares together; up to this many it is one kernel and no shares.
const SHARE: usize = 72;

/// One layer's weights: attention to what was written, attention to the memory, and the MLP, each behind an RMS
/// norm. Queries and keys are normalised per head, and those of the first attention turned by their position. The
/// memory's keys and values are given to [`Decoder::begin`] as the attention uses them.
pub struct LayerWeights<'a> {
    pub own_norm: &'a Tensor,
    /// Queries, keys, values, output.
    pub own: [&'a FileMat; 4],
    pub own_q_norm: &'a Tensor,
    pub own_k_norm: &'a Tensor,
    pub cross_norm: &'a Tensor,
    pub cross_q: &'a FileMat,
    pub cross_o: &'a FileMat,
    pub cross_q_norm: &'a Tensor,
    pub mlp_norm: &'a Tensor,
    pub gate: &'a FileMat,
    pub up: &'a FileMat,
    pub down: &'a FileMat,
}

#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    pub width: usize,
    pub heads: usize,
    /// Heads of the first attention's keys and values.
    pub kv_heads: usize,
    pub eps: f32,
    /// The most tokens, those given included.
    pub rows: usize,
    /// The most rows of memory.
    pub memory: usize,
}

/// A kernel, what it reads and writes, and how many workgroups it takes.
struct Op { kernel: Arc<Kernel>, bound: BindGroup, groups: usize }
impl Op { fn go(&self, ctx: &Context) { self.kernel.go(ctx, &self.bound, (self.groups, 1, 1)); } }

/// Attention to the memory, which is bound anew for every memory.
struct Cross { q_norm: Buffer, bound: Option<BindGroup> }
struct Layer { before: [Op; 4], cross: Cross, after: [Op; 3] }

pub struct Decoder {
    ctx: Arc<Context>,
    sizes: Sizes,
    embed: Op,
    layers: Vec<Layer>,
    /// Attention to a short memory; to a share of a long one; and the shares put together.
    attend: [Arc<Kernel>; 2],
    join: Op,
    /// The scores of what follows, and the choice.
    last: [Op; 2],
    /// Queries of either attention (then the first one's keys and values); what either attention gave.
    parts: Buffer,
    seen: Buffer,
    shares: Buffer,
    scores: Buffer,
    vocab: usize,
    /// Every token, as f32: those given and those chosen.
    ids: Buffer,
    /// `[tokens taken in, tokens given, rows of memory, -]`. A step's first kernel counts it.
    clock: Buffer,
    looks: [Buffer; 2],
    /// Tokens taken in, and rows of memory.
    len: usize,
    heard: usize,
}

struct Maker<'a> { ctx: &'a Arc<Context>, eps: f32, made: Vec<(String, Arc<Kernel>)> }
impl Maker<'_> {
    fn kernel(&mut self, label: &'static str, src: String) -> Arc<Kernel> {
        if let Some((_, k)) = self.made.iter().find(|(s, _)| *s == src) { return k.clone(); }
        let k = Arc::new(Kernel::new(self.ctx, label, &src));
        self.made.push((src, k.clone()));
        k
    }
    fn op(&mut self, label: &'static str, src: String, bufs: &[&Buffer], groups: usize) -> Op {
        let kernel = self.kernel(label, src);
        Op { bound: kernel.bind(self.ctx, bufs), kernel, groups }
    }
    /// One row times `mats`, behind an RMS norm when `norm` is given.
    fn row(&mut self, label: &'static str, x: &Buffer, norm: Option<&Tensor>, mats: &[&FileMat], then: RowThen, out: &Buffer) -> Op {
        let kind = mats[0].kind;
        assert!(mats.iter().all(|m| m.kind == kind && m.cols == mats[0].cols && m.rows.is_multiple_of(4)), "matrices of one kind and width");
        let outputs: usize = match then { RowThen::Stack => mats.iter().map(|m| m.rows).sum(), _ => mats[0].rows };
        let mut dims = vec![outputs as u32, mats[0].cols as u32, self.eps.to_bits(), 0];
        let (mut held, mut from) = (Vec::new(), 0);
        for m in mats {
            let (codes, base) = m.codes.bind(1);
            dims.extend([base + m.first, from, m.bias_at, 0]);
            from += m.rows as u32;
            held.push(codes);
        }
        let (d, norm_buf) = (unibuf(self.ctx, &dims), norm.map(whole));
        let mut b: Vec<&Buffer> = vec![x];
        b.extend(&norm_buf);
        for (c, m) in held.iter().zip(mats) { b.extend([&**c, &*m.side]); }
        if let RowThen::Add(res) = then { b.push(res); }
        b.extend([out, &d]);
        self.op(label, row_wgsl(kind, norm.is_some(), mats.len(), then), &b, outputs.div_ceil(4))
    }
}

fn whole(t: &Tensor) -> Buffer { (*t.contiguous().buf).clone() }

impl Decoder {
    /// `turns` is [`rotary_table`] for at least `sizes.rows` positions; `embed` is the token table and the scores'
    /// matrix both.
    pub fn new(ctx: &Arc<Context>, sizes: Sizes, embed: &FileMat, layers: &[LayerWeights], last_norm: &Tensor, turns: &Tensor) -> Decoder {
        let (w, h, kv) = (sizes.width, sizes.heads, sizes.kv_heads);
        let dh = w / h;
        assert!(dh * h == w && dh.is_multiple_of(8) && dh <= 128 && h.is_multiple_of(kv) && embed.cols == w && !layers.is_empty(), "a decoder {w} wide with {h} heads, {kv} for keys");
        assert!(turns.numel() >= sizes.rows * dh, "the rotary table is shorter than the longest text");
        let mut m = Maker { ctx, eps: sizes.eps, made: Vec::new() };
        let (ids, clock, scores) = (room(ctx, sizes.rows + 1), room(ctx, 4), room(ctx, embed.rows));
        // A kernel never writes what it reads: the stream goes from one of these to the other.
        let stream = [room(ctx, w), room(ctx, w)];
        let (parts, seen, inner) = (room(ctx, w + 2 * kv * dh), room(ctx, w), room(ctx, layers[0].gate.rows));
        let shares = room(ctx, h * sizes.memory.div_ceil(SHARE) * (dh + 4));
        let turns = whole(turns);
        let made = layers.iter().enumerate().map(|(i, l)| {
            let (x, y) = (&stream[i % 2], &stream[1 - i % 2]);
            let [q, k, v, o] = l.own;
            assert!(q.rows == w && k.rows == kv * dh && v.rows == kv * dh && l.cross_q.rows == w && l.gate.rows == layers[0].gate.rows);
            let (keys, values) = (room(ctx, sizes.rows * kv * dh), room(ctx, sizes.rows * kv * dh));
            Layer {
                before: [
                    m.row("step_qkv", x, Some(l.own_norm), &[q, k, v], RowThen::Stack, &parts),
                    m.op("step_attend", attend(&sizes, Over::Written), &[&parts, &whole(l.own_q_norm), &whole(l.own_k_norm), &turns, &keys, &values, &clock, &seen], h),
                    m.row("step_add", &seen, None, &[o], RowThen::Add(x), y),
                    m.row("step_query", y, Some(l.cross_norm), &[l.cross_q], RowThen::Stack, &parts),
                ],
                cross: Cross { q_norm: whole(l.cross_q_norm), bound: None },
                after: [
                    m.row("step_add", &seen, None, &[l.cross_o], RowThen::Add(y), x),
                    m.row("step_swiglu", x, Some(l.mlp_norm), &[l.gate, l.up], RowThen::SwiGlu, &inner),
                    m.row("step_add", &inner, None, &[l.down], RowThen::Add(x), y),
                ],
            }
        }).collect();
        let (codes, base) = embed.codes.bind(1);
        let look = || ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("step.look"), size: (sizes.rows * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        Decoder {
            embed: m.op("step_embed", embed_wgsl(embed.kind, w), &[&ids, &codes, &embed.side, &clock, &stream[0], &unibuf(ctx, &[base + embed.first, 0, 0, 0])], 1),
            last: [m.row("step_scores", &stream[layers.len() % 2], Some(last_norm), &[embed], RowThen::Stack, &scores),
                   m.op("step_choose", choose_wgsl(embed.rows), &[&scores, &clock, &ids], 1)],
            attend: [m.kernel("step_attend_memory", attend(&sizes, Over::Memory)), m.kernel("step_attend_share", attend(&sizes, Over::Share))],
            join: m.op("step_join", join_wgsl(&sizes), &[&shares, &clock, &seen], h),
            ctx: ctx.clone(), sizes, layers: made, parts, seen, shares, scores, vocab: embed.rows, ids, clock, looks: [look(), look()], len: 0, heard: 0,
        }
    }

    /// Forget what was written and attend to another memory: each layer's keys (normalised) and values, `[rows, width]`.
    pub fn begin(&mut self, memory: &[(Tensor, Tensor)]) {
        assert_eq!(memory.len(), self.layers.len());
        let rows = memory[0].0.shape[0];
        assert!(rows > 0 && rows <= self.sizes.memory, "{rows} rows of memory, and room for {}", self.sizes.memory);
        let (kernel, out) = if rows > SHARE { (&self.attend[1], &self.shares) } else { (&self.attend[0], &self.seen) };
        for (l, (k, v)) in self.layers.iter_mut().zip(memory) {
            assert!(k.shape == [rows, self.sizes.width] && v.shape == k.shape);
            l.cross.bound = Some(kernel.bind(&self.ctx, &[&self.parts, &l.cross.q_norm, &whole(k), &whole(v), &self.clock, out]));
        }
        (self.len, self.heard) = (0, rows);
    }
    /// Between submissions only: what is recorded and not yet handed over would see it too.
    fn set(&self, taken: usize, given: usize) {
        crate::flush_batch(&self.ctx);
        upload_words(&self.ctx, &self.clock, &[taken as u32, given as u32, self.heard as u32, 0]);
    }

    /// Tokens taken in since [`Self::begin`].
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }

    /// Record one step: take in the token at `len`, and with `choose` score what follows and write it down.
    fn step(&mut self, choose: bool) {
        assert!(self.len < self.sizes.rows, "no room for another token");
        let c = &self.ctx;
        self.embed.go(c);
        for l in &self.layers {
            for o in &l.before { o.go(c); }
            let bound = l.cross.bound.as_ref().expect("`begin` comes first");
            if self.heard > SHARE {
                self.attend[1].go(c, bound, (self.sizes.heads, self.heard.div_ceil(SHARE), 1));
                self.join.go(c);
            } else { self.attend[0].go(c, bound, (self.sizes.heads, 1, 1)); }
            for o in &l.after { o.go(c); }
        }
        if choose { for o in &self.last { o.go(c); } }
        self.len += 1;
    }

    /// Take in one token and read the scores of what follows it.
    pub fn feed(&mut self, id: u32) -> Vec<f32> {
        let (ctx, at) = (self.ctx.clone(), self.len);
        // Everything up to here counts as given, so the choice is not written over it.
        self.set(at, at + 2);
        upload(&ctx, &self.ids, at, &[id as f32]);
        crate::batch(&ctx, || self.step(true));
        pollster::block_on(crate::readback(&ctx, &self.scores, self.vocab))
    }

    /// After [`Self::begin`]: take in `given` and write the likeliest token again and again, up to `most` of them.
    /// `end` stops it and is not in what is returned.
    pub fn write(&mut self, given: &[u32], end: u32, most: usize) -> Vec<u32> {
        let ctx = self.ctx.clone();
        assert!(self.len == 0 && !given.is_empty() && given.len() + most <= self.sizes.rows + 1, "{} tokens given, {most} to write, and room for {}", given.len(), self.sizes.rows);
        self.set(0, given.len());
        upload(&ctx, &self.ids, 0, &given.iter().map(|i| *i as f32).collect::<Vec<_>>());
        crate::batch(&ctx, || for _ in 1..given.len() { self.step(false); });
        let mut out = Vec::new();
        // The tokens asked for so far, and the looks still to be read.
        let (mut asked, mut turn) = (0, 0);
        let mut waiting = std::collections::VecDeque::new();
        while out.len() < most {
            while waiting.len() < 2 && asked < most {
                let n = AHEAD.min(most - asked);
                crate::batch(&ctx, || for _ in 0..n { self.step(true); });
                waiting.push_back((turn, n, self.look(turn, given.len() + asked, n)));
                asked += n;
                turn = 1 - turn;
            }
            let (which, n, sent) = waiting.pop_front().expect("there was room for more");
            for id in self.read(which, n, sent) {
                if id == end {
                    // The other look must be done with before it is written to again.
                    for (which, n, sent) in waiting { self.read(which, n, sent); }
                    return out;
                }
                out.push(id);
            }
        }
        out
    }

    fn look(&self, which: usize, from: usize, n: usize) -> wgpu::SubmissionIndex {
        crate::flush_batch(&self.ctx);
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.ids, from as u64 * 4, &self.looks[which], 0, n as u64 * 4);
        let sent = self.ctx.queue.submit([enc.finish()]);
        self.looks[which].slice(..n as u64 * 4).map_async(wgpu::MapMode::Read, |r| r.expect("reading what was chosen"));
        sent
    }
    fn read(&self, which: usize, n: usize, sent: wgpu::SubmissionIndex) -> Vec<u32> {
        let _ = self.ctx.device.poll(wgpu::PollType::Wait { submission_index: Some(sent), timeout: None });
        let look = &self.looks[which];
        let ids = {
            let v = look.slice(..n as u64 * 4).get_mapped_range().expect("mapped once the copy is done");
            bytemuck::cast_slice::<u8, f32>(&v).iter().map(|f| *f as u32).collect()
        };
        look.unmap();
        ids
    }
}

// ---- the kernels ----

/// What a row's products become.
#[derive(Clone, Copy)]
enum RowThen<'a> {
    /// The matrices' outputs one after another.
    Stack,
    /// `silu(first) * second`.
    SwiGlu,
    /// Added to this.
    Add(&'a Buffer),
}

/// One row times `n` matrices. As in [`super::wgsl`], a workgroup makes four outputs with sixteen lanes each. With
/// `norm`, `x` is first divided by its root mean square and multiplied by the norm's weights, in every workgroup by
/// itself: a kernel more would cost more.
fn row_wgsl(kind: Kind, norm: bool, n: usize, then: RowThen) -> String {
    let mut names = vec!["var<storage,read> x: array<vec4<f32>>".to_string()];
    if norm { names.push("var<storage,read> weight: array<vec4<f32>>".into()); }
    for i in 0..n { names.extend([format!("var<storage,read> c{i}: array<u32>"), format!("var<storage,read> s{i}: array<u32>")]); }
    if matches!(then, RowThen::Add(_)) { names.push("var<storage,read> res: array<f32>".into()); }
    // outputs, inputs, eps, - | a matrix each: first byte, first output, bias word, -
    names.extend(["var<storage,read_write> out: array<f32>".into(), format!("var<uniform> d: array<vec4<u32>, {}>", n + 1)]);
    let mut s = String::new();
    for (i, v) in names.iter().enumerate() { let _ = writeln!(s, "@group(0) @binding({i}) {v};"); }
    s.push_str("var<workgroup> pa: array<f32, 64>; var<workgroup> pb: array<f32, 64>; var<workgroup> pc: array<f32, 8>;\n");
    let x = if norm { "x[q] * weight[q]" } else { "x[q]" };
    for i in 0..n {
        let bytes = kind.bytes();
        let _ = write!(s, "fn part{i}(row: u32, lane: u32) -> f32 {{
    let k = d[0].y; let groups = k >> 6u; let byte0 = d[{at}].x + row * k * {bytes}u; let down = 8u * (byte0 & 3u); let up = 31u - down;
    var t = 0.0;
    for (var g = lane; g < groups; g = g + 16u) {{
        let c = (byte0 >> 2u) + g * {}u; var w = c{i}[c];\n", 16 * bytes, at = i + 1);
        s.push_str(&match kind {
            Kind::Affine8 => format!("        let e = s{i}[row * groups + g]; let scale = bitcast<f32>(e << 16u); let low = bitcast<f32>(e & 0xffff0000u);
        for (var j = 0u; j < 16u; j = j + 1u) {{
            let n1 = c{i}[c + j + 1u]; let v = vec4<f32>(unpack4xU8((w >> down) | ((n1 << up) << 1u))) * scale + low; w = n1;\n"),
            Kind::Bf16 => format!("        for (var j = 0u; j < 16u; j = j + 1u) {{
            let n1 = c{i}[c + 2u * j + 1u]; let n2 = c{i}[c + 2u * j + 2u];
            let l = (w >> down) | ((n1 << up) << 1u); let h = (n1 >> down) | ((n2 << up) << 1u); w = n2;
            let v = bitcast<vec4<f32>>(vec4<u32>(l << 16u, l & 0xffff0000u, h << 16u, h & 0xffff0000u));\n"),
        });
        let _ = write!(s, "            let q = g * 16u + j; t = t + dot(v, {x});\n        }}\n    }}\n    return t;\n}}\n");
        let _ = writeln!(s, "fn bias{i}(row: u32) -> f32 {{ let b = d[{}].z; if (b == 0xffffffffu) {{ return 0.0; }} return bitcast<f32>(s{i}[b + row]); }}", i + 1);
    }
    s.push_str("@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let o = wg.x * 4u + (li >> 4u); let lane = li & 15u; let used = min(o, d[0].x - 1u); var by = 1.0;\n");
    if norm {
        s.push_str("    var sq = 0.0; let quads = d[0].y / 4u;
    for (var q = li; q < quads; q = q + 64u) { sq = sq + dot(x[q], x[q]); }
    pa[li] = sq;
    workgroupBarrier();
    if (li < 8u) { var t = 0.0; for (var j = 0u; j < 8u; j = j + 1u) { t = t + pa[li * 8u + j]; } pc[li] = t; }
    workgroupBarrier();
    var all = 0.0; for (var j = 0u; j < 8u; j = j + 1u) { all = all + pc[j]; }
    by = 1.0 / sqrt(all / f32(d[0].y) + bitcast<f32>(d[0].z));\n");
    }
    match then {
        RowThen::Stack => {
            for i in 0..n {
                let last = i + 1 == n;
                let _ = writeln!(s, "    {}{{ pa[li] = part{i}(used - d[{at}].y, lane); }}", if last { String::new() } else { format!("if (used < d[{}].y) ", i + 2) }, at = i + 1);
                if !last { s.push_str("    else "); }
            }
        }
        RowThen::SwiGlu => s.push_str("    pa[li] = part0(used, lane); pb[li] = part1(used, lane);\n"),
        RowThen::Add(_) => s.push_str("    pa[li] = part0(used, lane);\n"),
    }
    s.push_str("    workgroupBarrier();
    if (lane != 0u || o >= d[0].x) { return; }
    var a = 0.0; for (var l = 0u; l < 16u; l = l + 1u) { a = a + pa[li + l]; }\n    a = a * by;\n");
    match then {
        RowThen::Stack => for i in 0..n {
            let last = i + 1 == n;
            let _ = writeln!(s, "    {}{{ a = a + bias{i}(o - d[{at}].y); }}", if last { String::new() } else { format!("if (o < d[{}].y) ", i + 2) }, at = i + 1);
            if !last { s.push_str("    else "); }
        },
        RowThen::SwiGlu => s.push_str("    a = a + bias0(o);
    var b = 0.0; for (var l = 0u; l < 16u; l = l + 1u) { b = b + pb[li + l]; }
    b = b * by + bias1(o);
    a = a / (1.0 + exp(-a)) * b;\n"),
        RowThen::Add(_) => s.push_str("    a = res[o] + a + bias0(o);\n"),
    }
    s.push_str("    out[o] = a;\n}\n");
    s
}

/// The token at the clock, looked up; then the clock goes on. One workgroup, so that all of it has read the clock.
fn embed_wgsl(kind: Kind, width: usize) -> String {
    let value = match kind {
        Kind::Affine8 => "let e = side[id * (W >> 6u) + (i >> 6u)];
        out[i] = f32(byte(id * W + i)) * bitcast<f32>(e << 16u) + bitcast<f32>(e & 0xffff0000u);",
        Kind::Bf16 => "let p = 2u * (id * W + i); out[i] = bitcast<f32>(((byte(p) | (byte(p + 1u) << 8u)) << 16u) | (side[0] & 0u));",
    };
    format!("
@group(0) @binding(0) var<storage,read> ids: array<f32>;
@group(0) @binding(1) var<storage,read> codes: array<u32>;
@group(0) @binding(2) var<storage,read> side: array<u32>;
@group(0) @binding(3) var<storage,read_write> clock: array<u32>;
@group(0) @binding(4) var<storage,read_write> out: array<f32>;
@group(0) @binding(5) var<uniform> d: vec4<u32>;
const W = {width}u;
fn byte(at: u32) -> u32 {{ let p = d.x + at; return (codes[p >> 2u] >> (8u * (p & 3u))) & 255u; }}
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32) {{
    let at = clock[0]; let id = u32(ids[at]);
    for (var i = li; i < W; i = i + 64u) {{
        {value}
    }}
    storageBarrier();
    if (li == 0u) {{ clock[0] = at + 1u; }}
}}
")
}

/// The first of the largest scores, written after the last token unless a given one stands there.
fn choose_wgsl(vocab: usize) -> String {
    format!("
@group(0) @binding(0) var<storage,read> scores: array<f32>;
@group(0) @binding(1) var<storage,read> clock: array<u32>;
@group(0) @binding(2) var<storage,read_write> ids: array<f32>;
var<workgroup> best: array<f32, 256>; var<workgroup> which: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {{
    var b = scores[min(li, {last}u)]; var w = min(li, {last}u);
    for (var i = li + 256u; i <= {last}u; i = i + 256u) {{ if (scores[i] > b) {{ b = scores[i]; w = i; }} }}
    best[li] = b; which[li] = w;
    workgroupBarrier();
    if (li != 0u || clock[0] < clock[1]) {{ return; }}
    for (var l = 1u; l < 256u; l = l + 1u) {{ if (best[l] > b || (best[l] == b && which[l] < w)) {{ b = best[l]; w = which[l]; }} }}
    ids[clock[0]] = f32(w);
}}
", last = vocab - 1)
}

#[derive(Clone, Copy, PartialEq)]
enum Over {
    /// The decoder's rows, the newest of which this kernel makes: normalises, turns, writes down.
    Written,
    /// All rows of the memory, or `SHARE` of them; then what is given is not divided by its total yet.
    Memory, Share,
}

/// One query over many rows, a workgroup a head (and a share).
fn attend(z: &Sizes, over: Over) -> String {
    let own = over == Over::Written;
    let dh = z.width / z.heads;
    let (quads, kv) = (dh / 4, if own { z.kv_heads } else { z.heads });
    let mut s = String::new();
    let names: &[&str] = if own {
        &["var<storage,read> x: array<vec4<f32>>", "var<storage,read> q_norm: array<vec4<f32>>", "var<storage,read> k_norm: array<vec4<f32>>", "var<storage,read> turns: array<vec4<f32>>",
          "var<storage,read_write> keys: array<vec4<f32>>", "var<storage,read_write> values: array<vec4<f32>>", "var<storage,read> clock: array<u32>", "var<storage,read_write> out: array<vec4<f32>>"]
    } else {
        &["var<storage,read> x: array<vec4<f32>>", "var<storage,read> q_norm: array<vec4<f32>>", "var<storage,read> keys: array<vec4<f32>>", "var<storage,read> values: array<vec4<f32>>",
          "var<storage,read> clock: array<u32>", "var<storage,read_write> out: array<vec4<f32>>"]
    };
    for (i, v) in names.iter().enumerate() { let _ = writeln!(s, "@group(0) @binding({i}) {v};"); }
    let _ = write!(s, "const HEADS = {}u; const KV = {kv}u; const Q = {quads}u; const HALF = {}u; const EPS = {:e}f; const SHARE = {SHARE}u;
var<workgroup> q: array<vec4<f32>, {quads}>; var<workgroup> k: array<vec4<f32>, {quads}>; var<workgroup> v: array<vec4<f32>, {quads}>;
var<workgroup> score: array<f32, {}>; var<workgroup> most: array<f32, 64>; var<workgroup> sum: array<f32, 64>; var<workgroup> part: array<vec4<f32>, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let h = wg.x; let kh = h / (HEADS / KV); let qb = h * Q;
    var a = 0.0; for (var i = 0u; i < Q; i = i + 1u) {{ a = a + dot(x[qb + i], x[qb + i]); }}
    let by = 1.0 / sqrt(a / f32(4u * Q) + EPS);\n", z.heads, quads / 2, z.eps, match over { Over::Written => z.rows, Over::Memory => SHARE, Over::Share => SHARE });
    s.push_str(if own { "    let last = clock[0] - 1u; let n = clock[0]; let first = 0u;
    let kb = (HEADS + kh) * Q; let vb = (HEADS + KV + kh) * Q;
    var b = 0.0; for (var i = 0u; i < Q; i = i + 1u) { b = b + dot(x[kb + i], x[kb + i]); }
    let by_k = 1.0 / sqrt(b / f32(4u * Q) + EPS);
    if (li < HALF) {
        let t = turns[last * Q + 2u * li]; let u = turns[last * Q + 2u * li + 1u];
        let c = vec4<f32>(t.x, t.z, u.x, u.z); let s = vec4<f32>(t.y, t.w, u.y, u.w);
        let q0 = x[qb + li] * by * q_norm[li]; let q1 = x[qb + li + HALF] * by * q_norm[li + HALF];
        q[li] = q0 * c - q1 * s; q[li + HALF] = q1 * c + q0 * s;
        let k0 = x[kb + li] * by_k * k_norm[li]; let k1 = x[kb + li + HALF] * by_k * k_norm[li + HALF];
        k[li] = k0 * c - k1 * s; k[li + HALF] = k1 * c + k0 * s;
    }
    if (li < Q) { v[li] = x[vb + li]; }
    workgroupBarrier();
    // One head of those that share a row writes it down; none reads it from there in this step.
    if (li < Q && h % (HEADS / KV) == 0u) { let at = (last * KV + kh) * Q + li; keys[at] = k[li]; values[at] = v[li]; }\n" } else { "    let first = wg.y * SHARE; let n = min(clock[2] - first, SHARE);
    if (li < Q) { q[li] = x[qb + li] * by * q_norm[li]; }
    workgroupBarrier();\n" });
    let old = |body: &str, new: &str| if own { format!("if (r == last) {{ {new} }} else {{ {body} }}") } else { body.to_string() };
    let _ = write!(s, "    let scale = 1.0 / sqrt(f32(4u * Q));
    var m = -3.0e38;
    for (var r = li; r < n; r = r + 64u) {{
        let at = ((first + r) * KV + kh) * Q; var t = 0.0;
        {}
        t = t * scale; score[r] = t; m = max(m, t);
    }}
    most[li] = m;
    workgroupBarrier();
    m = most[0]; for (var l = 1u; l < 64u; l = l + 1u) {{ m = max(m, most[l]); }}
    var total = 0.0;
    for (var r = li; r < n; r = r + 64u) {{ let e = exp(score[r] - m); score[r] = e; total = total + e; }}
    sum[li] = total;
    workgroupBarrier();
    // Four numbers of the answer to a lane, and the rows shared by two of them.
    let c = li & 31u; var acc = vec4<f32>();
    if (c < Q) {{
        for (var r = li >> 5u; r < n; r = r + 2u) {{ let at = ((first + r) * KV + kh) * Q + c; {} }}
    }}
    part[li] = acc;
    workgroupBarrier();
    if (li >= Q) {{ return; }}
    total = 0.0; for (var l = 0u; l < 64u; l = l + 1u) {{ total = total + sum[l]; }}
    {}
}}
", old("for (var i = 0u; i < Q; i = i + 1u) { t = t + dot(q[i], keys[at + i]); }", "for (var i = 0u; i < Q; i = i + 1u) { t = t + dot(q[i], k[i]); }"),
   old("acc = acc + score[r] * values[at];", "acc = acc + score[r] * v[c];"),
   if over == Over::Share { "let to = (wg.y * HEADS + h) * (Q + 1u); out[to + li] = part[li] + part[li + 32u];
    if (li == 0u) { out[to + Q] = vec4<f32>(m, total, 0.0, 0.0); }" } else { "out[qb + li] = (part[li] + part[li + 32u]) / total;" });
    s
}

/// The shares of a head put together: each counted from its own largest score.
fn join_wgsl(z: &Sizes) -> String {
    format!("
@group(0) @binding(0) var<storage,read> shares: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> clock: array<u32>;
@group(0) @binding(2) var<storage,read_write> out: array<vec4<f32>>;
const HEADS = {}u; const Q = {}u;
@compute @workgroup_size({})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let n = (clock[2] + {}u) / {SHARE}u;
    var m = -3.0e38; for (var i = 0u; i < n; i = i + 1u) {{ m = max(m, shares[(i * HEADS + wg.x) * (Q + 1u) + Q].x); }}
    var total = 0.0; var a = vec4<f32>();
    for (var i = 0u; i < n; i = i + 1u) {{
        let at = (i * HEADS + wg.x) * (Q + 1u); let e = shares[at + Q]; let by = exp(e.x - m);
        total = total + by * e.y; a = a + by * shares[at + li];
    }}
    out[wg.x * Q + li] = a / total;
}}
", z.heads, z.width / z.heads / 4, z.width / z.heads / 4, SHARE - 1)
}

#[cfg(test)]
mod tests {
    use super::super::tests::{ctx, matrix, Rng};
    use super::*;
    use crate::{append2, nn, KvBuf};

    /// A small decoder of random weights, written by hand from the composed operations and by [`Decoder`].
    #[test]
    fn the_decoder_is_the_composed_one() {
        let Some(ctx) = ctx() else { return };
        for kind in [Kind::Affine8, Kind::Bf16] {
            let mut rng = Rng(11);
            let (w, h, kv, ff, vocab, eps) = (128, 4, 2, 192, 512, 1e-9);
            let dh = w / h;
            let (embed, table, _) = matrix(&ctx, &mut rng, kind, 3, vocab, w, false, "table");
            let mut mat = |rows, cols, off, bias| matrix(&ctx, &mut rng, kind, off, rows, cols, bias, "step").0;
            let mats: Vec<Vec<FileMat>> = (0..3).map(|_| vec![mat(w, w, 3, false), mat(kv * dh, w, 1, false), mat(kv * dh, w, 0, true), mat(w, w, 2, true),
                mat(w, w, 3, true), mat(w, w, 1, false), mat(ff, w, 2, true), mat(ff, w, 3, false), mat(w, ff, 1, false)]).collect();
            let mut vec = |n: usize| Tensor::from_vec(&ctx, &(0..n).map(|_| 1.0 + 0.3 * rng.unit()).collect::<Vec<_>>(), &[n]);
            let norms: Vec<Vec<Tensor>> = (0..3).map(|_| vec![vec(w), vec(dh), vec(dh), vec(w), vec(dh), vec(w)]).collect();
            let last = vec(w);
            let turns = rotary_table(&ctx, 40, dh, 10000.0);
            let layers: Vec<LayerWeights> = mats.iter().zip(&norms).map(|(m, n)| LayerWeights {
                own_norm: &n[0], own: [&m[0], &m[1], &m[2], &m[3]], own_q_norm: &n[1], own_k_norm: &n[2], cross_norm: &n[3], cross_q: &m[4], cross_o: &m[5], cross_q_norm: &n[4],
                mlp_norm: &n[5], gate: &m[6], up: &m[7], down: &m[8] }).collect();
            let mut d = Decoder::new(&ctx, Sizes { width: w, heads: h, kv_heads: kv, eps, rows: 40, memory: 200 }, &embed, &layers, &last, &turns);
            // Shared among several, then not: nothing may be left of the one before.
            for rows in [177, 5, 73, 72] {
                let mut some = |k: f32| Tensor::from_vec(&ctx, &(0..rows * w).map(|_| k * rng.unit()).collect::<Vec<_>>(), &[rows, w]);
                let memory: Vec<(Tensor, Tensor)> = (0..3).map(|_| (some(1.0), some(0.5))).collect();
                let row = |id: u32| Tensor::from_vec(&ctx, &table[id as usize * w..][..w].iter().map(|v| *v as f32).collect::<Vec<_>>(), &[1, w]);
                let mut caches: Vec<(KvBuf, KvBuf)> = (0..3).map(|_| Default::default()).collect();
                let mut composed = |id: u32, at: usize| -> Vec<f32> {
                    let mut x = row(id);
                    for ((l, m), c) in layers.iter().zip(&memory).zip(&mut caches) {
                        let n = x.rmsnorm(l.own_norm, eps);
                        let q = norm_rotate(&l.own[0].apply(&n), l.own_q_norm, eps, Some((&turns, at)));
                        let k = norm_rotate(&l.own[1].apply(&n), l.own_k_norm, eps, Some((&turns, at)));
                        let (k, v) = append2(&ctx, &mut c.0, &k, &mut c.1, &l.own[2].apply(&n));
                        x = l.own[3].add_to(&nn::decode_attention(&q, &k, &v, h, kv, 0.0), &x, 1.0);
                        let q = norm_rotate(&l.cross_q.apply(&x.rmsnorm(l.cross_norm, eps)), l.cross_q_norm, eps, None);
                        x = l.cross_o.add_to(&nn::decode_attention(&q, &m.0, &m.1, h, h, 0.0), &x, 1.0);
                        x = l.down.add_to(&FileMat::swiglu(l.gate, l.up, &x.rmsnorm(l.mlp_norm, eps)), &x, 1.0);
                    }
                    pollster::block_on(embed.apply(&x.rmsnorm(&last, eps)).to_vec())
                };
                let best = |v: &[f32]| (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b }) as u32;
                let given = [7u32, 300, 511];
                d.begin(&memory);
                let (mut ids, mut want) = (given.to_vec(), Vec::new());
                for at in 0..30 {
                    let (a, b) = (d.feed(ids[at]), composed(ids[at], at));
                    let size = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let off = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                    assert!(size > 0.0 && off < 2e-5 * size, "{kind:?}, {rows} rows of memory, token {at}: off by {off} of {size}");
                    if at + 1 >= given.len() { want.push(best(&b)); if at + 1 == ids.len() { ids.push(best(&b)); } }
                }
                // By itself it writes the same, stops at the limit, and at the end mark wherever that falls.
                for most in [1, 4, 9, 28] {
                    d.begin(&memory);
                    assert_eq!(d.write(&given, u32::MAX, most), want[..most], "{most} tokens");
                }
                for end in [want[0], want[5], want[9]] {
                    d.begin(&memory);
                    let until = want.iter().position(|t| *t == end).unwrap();
                    assert_eq!(d.write(&given, end, 28), want[..until], "until {end}");
                }
            }
        }
    }
}
