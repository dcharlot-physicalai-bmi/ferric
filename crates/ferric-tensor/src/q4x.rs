//! **The Qwen4 family's forward pass as device kernels** (`qwen4exp`): stream mixers, gated delta net,
//! gated attention with its block selector, the n-gram embedding, the router and its experts, so that a decoded
//! token is one chain of submissions with nothing read back but the logits.
//!
//! The driver is `ferric_llama::qwen4exp` (its `dev` half); this module knows shapes and arithmetic. It is a child
//! of `dtype` because the packed weights' buffers are private there, and it follows `ink2`'s rules:
//! - **A row's result never depends on the rows beside it**, nor on how a prompt was cut. Every sum runs in an
//!   order fixed by the matrix's shape: a weight row is cut into `parts` runs of blocks, each run summed first block
//!   to last, the runs added in order. For a few rows the runs are lanes of a workgroup ([`Form::Few`]); for many, one
//!   thread adds them one after the other and serves 8 rows with every weight it unpacks ([`Form::Many`]).
//! - Rows come first in every working buffer, so one set of buffers serves every row count and the bind groups over
//!   them are made once.
//!
//! **One multiply for every format.** A decoder hands over 32 weights at a time as eight `vec4<f32>`, the exact values
//! the format stands for, and the multiply is a sum of dot products with them. Q4_K, Q5_K and IQ4_XS blocks are read
//! as the file lays them out (their blocks are whole words), so nothing is converted at load.
use super::ink2::Kernel;
pub use super::ink2::{read, set_uniform, submit, uniform, upload, weights, work, BindGroup, Buffer};
use super::{QMatrix, QShard};
use ferric_core::Context;

#[cfg(not(target_arch = "wasm32"))]
#[path = "q4x_slots.rs"]
pub mod slots;

/// The fabric on which a few defaults elsewhere differ.
pub const METAL: wgpu::Backend = wgpu::Backend::Metal;

/// Copy the first `n` f32s of `src` to element `at` of `dst` (submits what was batched first).
pub fn copy_to(ctx: &Context, src: &Buffer, dst: &Buffer, at: usize, n: usize) {
    submit(ctx);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(src, 0, dst, (at * 4) as u64, (n * 4) as u64);
    ctx.queue.submit([enc.finish()]);
}

/// How a weight matrix is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fmt {
    F32, Bf16, F16, Q8,
    /// `Q6_KWeights`' two buffers.
    Q6K,
    /// The file's own blocks.
    Q4K, Q5K, Iq4Xs,
    /// The two buffers of `Q4_KWeights`, `Q5_KWeights` and `Q2_0Weights`.
    Q4KSplit, Q5KSplit, Q2,
}
impl Fmt {
    /// Bindings of one matrix.
    fn n_bufs(self) -> usize { if matches!(self, Fmt::Q8 | Fmt::Q6K | Fmt::Q4KSplit | Fmt::Q5KSplit | Fmt::Q2) { 2 } else { 1 } }
    /// The format of file blocks read in place, by ggml type.
    pub fn of_file(ggml_type: u32) -> Option<Fmt> {
        match ggml_type { 0 => Some(Fmt::F32), 12 => Some(Fmt::Q4K), 13 => Some(Fmt::Q5K), 23 => Some(Fmt::Iq4Xs), 30 => Some(Fmt::Bf16), 1 => Some(Fmt::F16), _ => None }
    }
    /// Weights in a block.
    #[cfg(not(target_arch = "wasm32"))]
    fn per(self) -> usize { match self { Fmt::Q4K | Fmt::Q4KSplit | Fmt::Q5K | Fmt::Q5KSplit | Fmt::Iq4Xs | Fmt::Q6K => 256, Fmt::Q2 => 128, _ => 32 } }
    pub fn label(self) -> &'static str {
        match self { Fmt::F32 => "f32", Fmt::Bf16 => "bf16", Fmt::F16 => "f16", Fmt::Q8 => "q8", Fmt::Q6K => "q6k", Fmt::Q4K => "q4k", Fmt::Q5K => "q5k", Fmt::Iq4Xs => "iq4xs", Fmt::Q4KSplit => "q4k/2", Fmt::Q5KSplit => "q5k/2", Fmt::Q2 => "q2" }
    }
}

/// A weight matrix on the device in one of the formats the kernels read.
#[derive(Clone)]
pub struct Mat { pub fmt: Fmt, pub rows: usize, pub cols: usize, bufs: Vec<Part> }
/// A range of a device buffer.
#[derive(Clone)]
pub struct Part { buf: Buffer, off: u64, len: u64 }
impl Part {
    fn whole(buf: Buffer) -> Part { let len = buf.size(); Part { buf, off: 0, len } }
    fn bound(&self) -> wgpu::BufferBinding<'_> { wgpu::BufferBinding { buffer: &self.buf, offset: self.off, size: std::num::NonZeroU64::new(self.len) } }
}
fn whole(b: &Buffer) -> wgpu::BufferBinding<'_> { b.as_entire_buffer_binding() }
impl Mat {
    /// Bytes laid out as the file has them ([`Fmt::of_file`]). `None`: another format, or a buffer too large to bind.
    pub fn from_file_bytes(ctx: &Context, bytes: &[u8], ggml_type: u32, rows: usize, cols: usize) -> Option<Mat> {
        let fmt = Fmt::of_file(ggml_type)?;
        if !cols.is_multiple_of(if matches!(fmt, Fmt::Q4K | Fmt::Q5K | Fmt::Iq4Xs) { 256 } else { 32 }) || bytes.len() as u64 > ctx.max_binding || !bytes.len().is_multiple_of(4) { return None; }
        let (bytes, _) = crate::survey::first_row(bytes, rows);
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("q4x.w"), size: bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: true });
        buf.slice(..).get_mapped_range_mut().expect("mapped at creation").copy_from_slice(bytes);
        buf.unmap();
        Some(Mat { fmt, rows, cols, bufs: vec![Part::whole(buf)] })
    }
    pub fn from_f32(ctx: &Context, v: &[f32], rows: usize, cols: usize) -> Mat {
        assert_eq!(v.len(), rows * cols);
        Mat { fmt: Fmt::F32, rows, cols, bufs: vec![Part::whole(weights(ctx, v))] }
    }
    /// The buffers of a packed matrix, shared, not copied. `None`: a format or a split these kernels do not read.
    pub fn of(m: &QMatrix) -> Option<Mat> {
        let [s] = m.shards.as_slice() else { return None };
        Mat::of_shard(s)
    }
    pub(super) fn of_shard(s: &QShard) -> Option<Mat> {
        let (fmt, rows, cols, bufs) = match s {
            QShard::Q8_0(w) => (Fmt::Q8, w.rows, w.cols, vec![&w.codes, &w.scales]),
            QShard::Q6_K(w) => (Fmt::Q6K, w.rows, w.cols, vec![&w.codes, &w.aux]),
            QShard::Q4_K(w) => (Fmt::Q4KSplit, w.rows, w.cols, vec![&w.codes, &w.aux]),
            QShard::Q5_K(w) => (Fmt::Q5KSplit, w.rows, w.cols, vec![&w.codes, &w.aux]),
            QShard::Q2_0(w) if !super::q2_0_transposed() => (Fmt::Q2, w.rows, w.cols, vec![&w.codes, &w.scales]),
            QShard::Half(w) => (if w.bf16 { Fmt::Bf16 } else { Fmt::F16 }, w.rows, w.cols, vec![&w.words]),
            QShard::Dense(w) => return w.mat.clone(),
            _ => return None,
        };
        cols.is_multiple_of(32).then(|| Mat { fmt, rows, cols, bufs: bufs.into_iter().map(|b| Part::whole((**b).clone())).collect() })
    }
    pub fn nbytes(&self) -> u64 { self.bufs.iter().map(|b| b.len).sum() }
}

// ---- from the file to the device ------------------------------------------------------------

/// Bytes of one tensor in a model file: which file, from where, how many.
pub type FilePart = (std::path::PathBuf, u64, u64);

/// **Weights from the model file into device buffers**, read by several threads straight into upload memory. One thread
/// reading into a vector, splitting its blocks and copying the result into a buffer mapped at creation loaded a
/// 16 GB model at 0.4 GB/s on an NVIDIA Thor (a third of the time reading, a third in buffers the graphics layer first
/// fills with zeros, a third splitting blocks); this keeps two upload buffers for the whole load and reuses them.
#[cfg(not(target_arch = "wasm32"))]
pub struct Loader<'a> { ctx: &'a Context, stage: [Buffer; 2], sent: std::cell::RefCell<[Option<wgpu::SubmissionIndex>; 2]>, turn: std::cell::Cell<usize>, threads: usize,
                         pool: std::cell::RefCell<Pool>, bufs: std::cell::RefCell<Vec<Buffer>> }

/// Upload memory, and the largest piece of a file one thread takes at a time.
#[cfg(not(target_arch = "wasm32"))]
const STAGE: usize = 96 << 20;
#[cfg(not(target_arch = "wasm32"))]
const PIECE: usize = 2 << 20;

/// Weights lie one after the other in a few large buffers. The graphics layer gives a buffer of up to 256 MB a block of
/// device memory of that size to itself when it does not fit one it has, so a 150 MB tensor took 256 MB: 1.6 times the
/// model, and on an NVIDIA Thor 16 of the 20 seconds a load took went into finding that memory. A tensor goes into the
/// first of them with room for it.
#[cfg(not(target_arch = "wasm32"))]
struct Pool { /** Each one's size and how much of it is in use. */ bufs: Vec<(u64, u64)>, /** Still to come. */ left: u64, /** The largest there can be. */ most: u64 }
#[cfg(not(target_arch = "wasm32"))]
impl Pool {
    /// Where `len` bytes go: in which buffer, from where, and whether that buffer is a new one.
    fn place(&mut self, len: u64) -> (usize, u64, bool) {
        let at = self.bufs.iter().position(|(size, used)| size - used >= len);
        let new = at.is_none();
        let i = at.unwrap_or_else(|| {
            // What is still to come, with a little for what the tensors' ends waste; never less than what is asked for.
            self.bufs.push(((self.left + self.left / 64 + (1 << 20)).min(self.most).max(len).next_multiple_of(256), 0));
            self.bufs.len() - 1
        });
        let off = self.bufs[i].1;
        // 256: the largest alignment a device may ask of a bound range.
        self.bufs[i].1 = (off + len).next_multiple_of(256);
        self.left = self.left.saturating_sub(len);
        (i, off, new)
    }
}
#[cfg(not(target_arch = "wasm32"))]
const POOL: u64 = 1 << 30;

/// How the blocks of a file's format are stored: the format here, and the bytes of a block in the file, in the first
/// buffer and in the second. `None`: a format these kernels do not take.
#[cfg(not(target_arch = "wasm32"))]
fn stored(ggml_type: u32) -> Option<(Fmt, (usize, usize, usize))> {
    Some(match (ggml_type, Fmt::of_file(ggml_type)) {
        (_, Some(f)) => { let n = match f { Fmt::Q4K => 144, Fmt::Q5K => 176, Fmt::Iq4Xs => 136, Fmt::F32 => 128, _ => 64 }; (f, (n, n, 0)) }
        (8, _) => (Fmt::Q8, (34, 32, 2)),
        (14, _) => (Fmt::Q6K, (210, 192, 20)),
        _ => return None,
    })
}
/// The file's blocks `raw` of a format with two buffers, each block's bytes to its place in the one and the other.
#[cfg(not(target_arch = "wasm32"))]
fn take_apart(fmt: Fmt, (blk, a, b): (usize, usize, usize), raw: &[u8], da: &mut [u8], db: &mut [u8]) {
    for ((r, x), y) in raw.chunks_exact(blk).zip(da.chunks_exact_mut(a)).zip(db.chunks_exact_mut(b)) {
        match fmt {
            Fmt::Q8 => { y.copy_from_slice(&r[..2]); x.copy_from_slice(&r[2..]); }
            // `ql qh | scales d` as `Q6_KWeights` has them: codes, then d and the scales
            _ => { x.copy_from_slice(&r[..192]); y[..4].copy_from_slice(&[r[208], r[209], 0, 0]); y[4..].copy_from_slice(&r[192..208]); }
        }
    }
}

/// A place in upload memory that several threads write, each its own part.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct Dst(*mut u8);
// SAFETY: the pointer is only used through `Dst::at`, for ranges no two threads share.
#[cfg(not(target_arch = "wasm32"))]
unsafe impl Send for Dst {}
#[cfg(not(target_arch = "wasm32"))]
unsafe impl Sync for Dst {}

#[cfg(not(target_arch = "wasm32"))]
impl Dst {
    /// # Safety
    /// `n` is inside the mapping.
    unsafe fn at(self, n: usize) -> *mut u8 { unsafe { self.0.add(n) } }
}

#[cfg(not(target_arch = "wasm32"))]
impl<'a> Loader<'a> {
    /// `expected`: about how many bytes will be asked for, so that the last pool is no larger than it needs to be.
    pub fn new(ctx: &'a Context, expected: u64) -> Loader<'a> {
        let stage = [0, 1].map(|_| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("q4x.stage"), size: if crate::survey::on() { 256 } else { STAGE as u64 },
            usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }));
        Loader { ctx, stage, sent: Default::default(), turn: Default::default(), threads: std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 12),
                 pool: std::cell::RefCell::new(Pool { bufs: Vec::new(), left: expected, most: POOL.min(ctx.device.limits().max_buffer_size) }), bufs: Default::default() }
    }
    /// Room for `len` bytes.
    fn room(&self, len: u64) -> Part {
        let mut pool = self.pool.borrow_mut();
        let mut bufs = self.bufs.borrow_mut();
        let (i, off, new) = pool.place(len);
        if new {
            bufs.push(self.ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("q4x.w"), size: pool.bufs[i].0,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }));
        }
        Part { buf: bufs[i].clone(), off, len }
    }

    /// The tensors `parts`, all of one format and width, stacked on the output side. `Ok(None)`: a format or a size these
    /// kernels do not take.
    pub fn mat(&self, parts: &[FilePart], ggml_type: u32, rows: usize, cols: usize) -> Result<Option<Mat>, String> {
        let Some((fmt, (blk, a, b))) = stored(ggml_type) else { return Ok(None) };
        let bytes: u64 = parts.iter().map(|p| p.2).sum();
        let per = fmt.per();
        // Two blocks of Q8_0 share a word of scales.
        let even = |n: u64| n.is_multiple_of(2 * blk as u64);
        if !cols.is_multiple_of(per) || bytes != (rows * (cols / per) * blk) as u64 || !parts.iter().all(|p| even(p.2)) { return Ok(None); }
        let blocks = rows * (cols / per);
        if (blocks * a) as u64 > self.ctx.max_binding { return Ok(None); }
        if crate::survey::on() {
            // Nothing is read: the matrix takes its place in buffers that are not made, and has its shape and a few bytes to bind.
            let mut pool = self.pool.borrow_mut();
            for n in [a, b].into_iter().filter(|n| *n > 0) { let (i, _, new) = pool.place((blocks * n) as u64); if new { crate::survey::read_straight(pool.bufs[i].0); } }
            let n = if b > 0 { 2 } else { 1 };
            return Ok(Some(Mat { fmt, rows, cols, bufs: (0..n).map(|_| Part::whole(crate::empty(self.ctx, 64))).collect() }));
        }
        let mut bufs = vec![self.room((blocks * a) as u64)];
        if b > 0 { bufs.push(self.room((blocks * b) as u64)); }
        // blocks that fit the upload memory at once
        let most = STAGE / (a + b) / 64 * 64;
        let mut done = 0;
        for (path, off, len) in parts {
            let n = *len as usize / blk;
            for from in (0..n).step_by(most) {
                let m = most.min(n - from);
                self.send(m * a, m * b, |dst| self.fill(path, off + (from * blk) as u64, m, fmt, (blk, a, b), dst), &bufs, (done * a) as u64, (done * b) as u64)?;
                done += m;
            }
        }
        Ok(Some(Mat { fmt, rows, cols, bufs }))
    }

    /// Fill upload memory with `la` bytes for the first buffer and `lb` for the second, and send them on their way.
    fn send(&self, la: usize, lb: usize, fill: impl FnOnce(Dst) -> Result<(), String>, bufs: &[Part], at_a: u64, at_b: u64) -> Result<(), String> {
        let i = self.turn.replace(1 - self.turn.get());
        let s = &self.stage[i];
        s.slice(..).map_async(wgpu::MapMode::Write, |_| {});
        // Mapping waits for the copy this buffer was last read by.
        self.ctx.device.poll(match self.sent.borrow_mut()[i].take() { Some(ix) => wgpu::PollType::Wait { submission_index: Some(ix), timeout: None }, None => wgpu::PollType::Poll })
            .map_err(|e| format!("upload memory: {e:?}"))?;
        let r = {
            let mut view = s.slice(..).get_mapped_range_mut().map_err(|e| format!("upload memory: {e:?}"))?;
            fill(Dst(view.slice(..).as_raw_element_ptr().as_ptr()))
        };
        s.unmap();
        r?;
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(s, 0, &bufs[0].buf, bufs[0].off + at_a, la as u64);
        if lb > 0 { enc.copy_buffer_to_buffer(s, la as u64, &bufs[1].buf, bufs[1].off + at_b, lb as u64); }
        self.sent.borrow_mut()[i] = Some(self.ctx.queue.submit([enc.finish()]));
        Ok(())
    }

    /// `n` blocks from `off` of a file: those of one buffer as they are, the others taken apart, in pieces by several threads.
    fn fill(&self, path: &std::path::Path, off: u64, n: usize, fmt: Fmt, (blk, a, b): (usize, usize, usize), dst: Dst) -> Result<(), String> {
        use std::io::{Read, Seek, SeekFrom};
        let piece = (PIECE / blk).next_multiple_of(2);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = || -> Result<(), String> {
            let say = |e: std::io::Error| format!("{}: {e}", path.display());
            let mut f = std::fs::File::open(path).map_err(say)?;
            let mut raw = vec![0u8; if b > 0 { piece * blk } else { 0 }];
            loop {
                let from = next.fetch_add(piece, std::sync::atomic::Ordering::Relaxed);
                if from >= n { return Ok(()); }
                let m = piece.min(n - from);
                f.seek(SeekFrom::Start(off + (from * blk) as u64)).map_err(say)?;
                // SAFETY: `from .. from + m` was handed to this thread alone, and `n` blocks of `a` bytes, then `n` of `b`, fit
                // the mapping (`most` in `mat`). The memory is written here and read by nobody until it is unmapped.
                let (da, db) = unsafe { (std::slice::from_raw_parts_mut(dst.at(from * a), m * a), std::slice::from_raw_parts_mut(dst.at(n * a + from * b), m * b)) };
                if b == 0 { f.read_exact(da).map_err(say)?; continue; }
                let raw = &mut raw[..m * blk];
                f.read_exact(raw).map_err(say)?;
                take_apart(fmt, (blk, a, b), raw, da, db);
            }
        };
        std::thread::scope(|s| {
            let hs: Vec<_> = (0..self.threads.min(n.div_ceil(piece))).map(|_| s.spawn(work)).collect();
            hs.into_iter().try_for_each(|h| h.join().map_err(|_| "a loading thread panicked".to_string())?)
        })
    }
}

// ---- decoders: 32 weights at a time ---------------------------------------------------------

/// Eight vectors of four weights, in the row's order.
const W8: &str = "struct W8 { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>, e: vec4<f32>, f: vec4<f32>, g: vec4<f32>, h: vec4<f32> }\n";

/// The bindings of a matrix from slot `at` on, and `NAME(row, unit)`: weights `32 unit ..` of a row, in two parts:
/// `NAME_get(row, unit)` loads the words they are in, `NAME_of(words, unit)` makes the weights. `nu` is the units in a row. A matrix read as file blocks starts `BASE` vectors into its buffer (of 16 bytes; IQ4_XS: of 8).
fn decoder(fmt: Fmt, name: &str, at: usize, nu: usize, base: &str) -> String {
    let four = |f: &str| "abcdefgh".chars().enumerate().map(|(i, _)| f.replace("#", &i.to_string())).collect::<Vec<_>>().join(", ");
    let src = match fmt {
        Fmt::F32 => format!("@group(0) @binding(A0) var<storage,read> N_w: array<vec4<f32>>;\n\
            struct N_R {{ v: W8 }}\nfn N_get(o: u32, u: u32) -> N_R {{ let p = (o * NU + u) * 8u; return N_R(W8({})); }}\nfn N_of(r: N_R, u: u32) -> W8 {{ return r.v; }}\n", four("N_w[p + #u]")),
        Fmt::Bf16 | Fmt::F16 => format!("@group(0) @binding(A0) var<storage,read> N_w: array<vec4<u32>>;\n\
            fn N_x(v: vec2<u32>) -> vec4<f32> {{ {} }}\n\
            struct N_R {{ a: vec4<u32>, b: vec4<u32>, c: vec4<u32>, d: vec4<u32> }}\nfn N_get(o: u32, u: u32) -> N_R {{ let p = (o * NU + u) * 4u; return N_R(N_w[p], N_w[p + 1u], N_w[p + 2u], N_w[p + 3u]); }}\n\
            fn N_of(r: N_R, u: u32) -> W8 {{ let a = r.a; let b = r.b; let c = r.c; let d = r.d;\n\
                return W8(N_x(a.xy), N_x(a.zw), N_x(b.xy), N_x(b.zw), N_x(c.xy), N_x(c.zw), N_x(d.xy), N_x(d.zw)); }}\n",
            if fmt == Fmt::Bf16 { "return bitcast<vec4<f32>>(vec4<u32>(v.x << 16u, v.x & 0xffff0000u, v.y << 16u, v.y & 0xffff0000u));" }
            else { "return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));" }),
        Fmt::Q8 => "@group(0) @binding(A0) var<storage,read> N_w: array<vec4<u32>>;\n@group(0) @binding(A1) var<storage,read> N_s: array<u32>;\n\
            struct N_R { p: vec4<u32>, q: vec4<u32>, s: u32, odd: u32 }\nfn N_get(o: u32, u: u32) -> N_R { let b = o * NU + u; return N_R(N_w[2u * b], N_w[2u * b + 1u], N_s[b >> 1u], b & 1u); }\n\
            fn N_of(r: N_R, u: u32) -> W8 { let sw = unpack2x16float(r.s); let d = select(sw.y, sw.x, r.odd == 0u); let p = r.p; let q = r.q;\n\
                return W8(d * vec4<f32>(unpack4xI8(p.x)), d * vec4<f32>(unpack4xI8(p.y)), d * vec4<f32>(unpack4xI8(p.z)), d * vec4<f32>(unpack4xI8(p.w)),\n\
                          d * vec4<f32>(unpack4xI8(q.x)), d * vec4<f32>(unpack4xI8(q.y)), d * vec4<f32>(unpack4xI8(q.z)), d * vec4<f32>(unpack4xI8(q.w))); }\n".to_string(),
        // The K formats and IQ4 are read a vector at a time: a load costs the same whatever its width.
        // Half of a block is 128 values; unit j of it takes the low (j < 2) or high nibbles of 8 `ql` words, two bits
        // each of 8 `qh` words, and a scale per 16 values.
        Fmt::Q6K => format!("@group(0) @binding(A0) var<storage,read> N_w: array<vec4<u32>>;\n@group(0) @binding(A1) var<storage,read> N_s: array<u32>;\n\
            fn N_x(l: u32, h: u32, s: f32) -> vec4<f32> {{ return s * (vec4<f32>(unpack4xU8((l & 0x0f0f0f0fu) | ((h & 0x03030303u) << 4u))) - 32.0); }}\n\
            struct N_R {{ l0: vec4<u32>, l1: vec4<u32>, h0: vec4<u32>, h1: vec4<u32>, d: u32, s: u32 }}\n\
            fn N_get(o: u32, u: u32) -> N_R {{ let b = (o * NU + u) >> 3u; let hf = (u >> 2u) & 1u; let j = u & 3u; let ab = b * 5u;\n\
                let l = b * 12u + 4u * hf + 2u * (j & 1u); let h = b * 12u + 8u + 2u * hf;\n\
                return N_R(N_w[l], N_w[l + 1u], N_w[h], N_w[h + 1u], N_s[ab], N_s[ab + 1u + 2u * hf + (j >> 1u)]); }}\n\
            fn N_of(r: N_R, u: u32) -> W8 {{ let j = u & 3u; let d = unpack2x16float(r.d).x; let sw = r.s >> (16u * (j & 1u));\n\
                let s0 = d * f32(i32(sw << 24u) >> 24u); let s1 = d * f32(i32(sw << 16u) >> 24u); let n = vec4<u32>(4u * (j >> 1u)); let t = vec4<u32>(2u * j);\n\
                let l0 = r.l0 >> n; let l1 = r.l1 >> n; let h0 = r.h0 >> t; let h1 = r.h1 >> t;\n\
                return W8({}); }}\n", (0..8).map(|i| format!("N_x(l{0}.{1}, h{0}.{1}, s{0})", i / 4, ["x", "y", "z", "w"][i % 4])).collect::<Vec<_>>().join(", ")),
        // 128 values of two bits, 0 1 2 for -1 0 1, and a scale.
        Fmt::Q2 => "@group(0) @binding(A0) var<storage,read> N_w: array<vec2<u32>>;\n@group(0) @binding(A1) var<storage,read> N_s: array<u32>;\n\
            fn N_x(w: u32, s: vec4<u32>, d: f32) -> vec4<f32> { return d * (vec4<f32>((vec4<u32>(w) >> s) & vec4<u32>(3u)) - 1.0); }\n\
            struct N_R { p: vec2<u32>, s: u32, odd: u32 }\nfn N_get(o: u32, u: u32) -> N_R { let b = o * NU + u; return N_R(N_w[b], N_s[b >> 3u], b & 4u); }\n\
            fn N_of(r: N_R, u: u32) -> W8 { let sw = unpack2x16float(r.s); let d = select(sw.y, sw.x, r.odd == 0u); let p = r.p;\n\
                let s0 = vec4<u32>(0u, 2u, 4u, 6u); let s1 = s0 + 8u; let s2 = s0 + 16u; let s3 = s0 + 24u;\n\
                return W8(N_x(p.x, s0, d), N_x(p.x, s1, d), N_x(p.x, s2, d), N_x(p.x, s3, d), N_x(p.y, s0, d), N_x(p.y, s1, d), N_x(p.y, s2, d), N_x(p.y, s3, d)); }\n".to_string(),
        // A block's first vector is `d | dmin`, then 12 bytes of 6-bit scales and minimums.
        Fmt::Q4K | Fmt::Q5K | Fmt::Q4KSplit | Fmt::Q5KSplit => {
            let five = matches!(fmt, Fmt::Q5K | Fmt::Q5KSplit);
            // Where a block's three parts lie, in vectors: in the file's order, or with the head apart and the fifth bits last.
            let (step, head, low, high) = match fmt {
                Fmt::Q4K => (9, "N_w[b]", 1, 0), Fmt::Q5K => (11, "N_w[b]", 3, 1),
                Fmt::Q4KSplit => (8, "N_s[(o * NU + u) >> 3u]", 0, 0), _ => (10, "N_s[(o * NU + u) >> 3u]", 0, 8) };
            let more = if fmt.n_bufs() == 2 { "@group(0) @binding(A1) var<storage,read> N_s: array<vec4<u32>>;\n" } else { "" };
            let one = |i: usize| format!("fma(ds, vec4<f32>(unpack4xU8(w{}.{})), dm)", i / 4, ["x", "y", "z", "w"][i % 4]);
            let word = |i: usize| if five { format!("((r.l{i} >> n) & vec4<u32>(0x0f0f0f0fu)) | (((r.h{i} >> vec4<u32>(s)) & vec4<u32>(0x01010101u)) << vec4<u32>(4u))") }
                                  else { format!("(r.l{i} >> n) & vec4<u32>(0x0f0f0f0fu)") };
            let (more_words, more_loads) = if five { (", h0: vec4<u32>, h1: vec4<u32>", format!(", N_w[b + {high}u], N_w[b + {high}u + 1u]")) } else { ("", String::new()) };
            format!("@group(0) @binding(A0) var<storage,read> N_w: array<vec4<u32>>;\n{more}\
                struct N_R {{ hd: vec4<u32>, l0: vec4<u32>, l1: vec4<u32>{more_words} }}\n\
                fn N_get(o: u32, u: u32) -> N_R {{ let s = u & 7u; let b = BASE + ((o * NU + u) >> 3u) * {step}u; let c = b + {low}u + 2u * (s >> 1u); return N_R({head}, N_w[c], N_w[c + 1u]{more_loads}); }}\n\
                fn N_of(r: N_R, u: u32) -> W8 {{ let s = u & 7u; let hd = r.hd; let dd = unpack2x16float(hd.x);\n\
                    let j = 8u * (s & 3u); let p = hd.y >> j; let q = hd.z >> j; let z = hd.w >> j; var sc = p & 63u; var mn = q & 63u;\n\
                    if (s >= 4u) {{ sc = (z & 15u) | ((p >> 2u) & 48u); mn = ((z >> 4u) & 15u) | ((q >> 2u) & 48u); }}\n\
                    let ds = vec4<f32>(dd.x * f32(sc)); let dm = vec4<f32>(-(dd.y * f32(mn))); let n = vec4<u32>(4u * (s & 1u));\n\
                    let w0 = {}; let w1 = {};\n return W8({}); }}\n", word(0), word(1), (0..8).map(one).collect::<Vec<_>>().join(", "))
        }
        // Low nibbles are values 0..16 of a sub-block, high nibbles 16..32. See `IQ4_POLY` for the codebook.
        Fmt::Iq4Xs => format!("@group(0) @binding(A0) var<storage,read> N_w: array<vec2<u32>>;\n{}\
            struct N_R {{ hd: vec2<u32>, p: vec2<u32>, q: vec2<u32> }}\n\
            fn N_get(o: u32, u: u32) -> N_R {{ let b = BASE + ((o * NU + u) >> 3u) * 17u; let c = b + 1u + 2u * (u & 7u); return N_R(N_w[b], N_w[c], N_w[c + 1u]); }}\n\
            fn N_of(r: N_R, u: u32) -> W8 {{ let s = u & 7u; let hd = r.hd; let d = unpack2x16float(hd.x).x;\n\
                let lo = (hd.y >> (4u * s)) & 15u; let hi = (hd.x >> (16u + 2u * s)) & 3u; let ds = d * f32(i32(lo | (hi << 4u)) - 32);\n\
                let p = r.p; let q = r.q;\n\
                return W8(N_x(p.x, ds), N_x(p.y, ds), N_x(q.x, ds), N_x(q.y, ds), N_x(p.x >> 4u, ds), N_x(p.y >> 4u, ds), N_x(q.x >> 4u, ds), N_x(q.y >> 4u, ds)); }}\n",
            IQ4_POLY),
    };
    src.replace("A0", &at.to_string()).replace("A1", &(at + 1).to_string()).replace("NU", &format!("{nu}u")).replace("BASE", base).replace("N_", &format!("{name}_"))
        + &format!("fn {name}(o: u32, u: u32) -> W8 {{ return {name}_of({name}_get(o, u), u); }}\n")
}

/// IQ4's 16 levels (-127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113) without a table: a polynomial of degree
/// four through them misses by at most 0.477, so rounding it gives each one exactly (`the_iq4_levels_are_exact`).
const IQ4_POLY: &str = "fn N_x(w: u32, ds: f32) -> vec4<f32> {
    let t = vec4<f32>(unpack4xU8(w & 0x0f0f0f0fu)) * 0.13333333333333333 - 1.0;
    return ds * round((((4.191497417539891 * t + 34.15433734222434) * t - 7.071298597880448) * t + 85.73472354528856) * t - 4.274739583333333);
}
";

// ---- the multiply ---------------------------------------------------------------------------

/// Lanes for few rows, or one thread for 8 of many. Both give the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Form { Few, Many, /** On the device's matrix units ([`coop`]): the same sums, rounded elsewhere. */ Coop(Block) }

/// What [`coop`] gives a workgroup: `rows` x `outs` tiles of 16 x 16 a subgroup, `down` x `across` subgroups of `lanes` lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Block { pub rows: usize, pub outs: usize, pub down: usize, pub across: usize, pub lanes: usize }
impl Block {
    fn threads(self) -> usize { self.lanes * self.down * self.across }
    /// Bytes of workgroup memory [`coop`] takes: the halves of 32 columns, and the sums of a tile of rows a subgroup.
    /// **wgpu does not hold a kernel to the device's limit here, and a driver need not either**: 56 KB and 64 KB on an NVIDIA
    /// Thor, which has 48, stopped the program's channel (Xid 13, Graphics Exception) and the program waited forever. So
    /// [`units`] asks first, and `every_kernel_validates_without_a_gpu` holds the kernels to this figure.
    fn memory(self) -> usize { (self.all_rows() + self.all_outs()) * 128 + self.all_outs() * 64 * self.down }
    fn all_rows(self) -> usize { 16 * self.rows * self.down }
    fn all_outs(self) -> usize { 16 * self.outs * self.across }
}

/// Lanes that share one thread's work when there are many rows: a run each ([`many`]), or one for a row too short to share.
fn many_lanes(c: Cut, share: bool) -> usize { if share && c.lanes > 8 { c.runs } else { 1 } }
/// How a weight row of `units` runs of 32 is summed: `lanes` shares of units ([`Cut::unit`]), each summed first to last; the
/// shares of each of `runs` runs added in order; the runs added in order. Fixed by the matrix's shape, never by the row
/// count, so few rows (a share a lane) and many rows (one thread for all of it) give the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut { pub lanes: usize, pub runs: usize }
impl Cut {
    /// WGSL for unit `i` of the `k` in share `l`: consecutive ones, or in long shares every `lanes`-th, so that the lanes of
    /// a workgroup read one stretch of the row together and go through it once. With 17 units a share (5,120 x 17,408, Q2_0)
    /// lanes that keep apart took a Radeon 8060S 2.7 times as long over one row and 5.6 times over eight; with up to 5
    /// it made no difference.
    fn unit(self, k: usize, l: &str, i: &str) -> String { if k < 8 { format!("{l} * {k}u + {i}") } else { format!("{l} + {i} * {}u", self.lanes) } }
}
/// How the form for many rows is laid out: outputs a thread computes, and whether the lanes of a workgroup share a weight
/// row ([`many`]). Changes no bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout { pub each: usize, pub share: bool }
/// The layouts a device is given: `small`, and `large` from so many rows and so many threads with work of their own on; and
/// the routed experts', which have a few rows each whatever the prompt's length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tune { pub small: Layout, pub large: Layout, pub large_from: LargeFrom, pub experts: Layout, /** The device's matrix units, if they are to be used. */ pub units: Option<Units>, /** Outputs a lane computes for few rows, for a matrix with fewer than 8,192. */ pub few_each: usize }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LargeFrom { pub rows: usize, pub threads: usize }
/// How [`coop`] is laid out, and from how many rows on it is used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Units { pub block: Block, pub from: usize }
pub fn cut(outputs: usize, units: usize) -> Cut {
    // As short as the workgroup allows: with one token in flight a lane that walks a long row spends its time waiting.
    let want = if outputs > 65536 { 16 } else { 64 };
    let mut lanes = 1;
    while lanes * 2 <= want && units.is_multiple_of(lanes * 2) { lanes *= 2; }
    Cut { lanes, runs: lanes.min(8) }
}

/// What a multiply does beside multiplying.
#[derive(Clone, Debug)]
pub struct Shape {
    /// f32s from one row of `x` to the next.
    pub stride: usize,
    /// The matrix rows (outputs) thread `g` computes, up to four, in WGSL.
    pub of: Vec<String>,
    /// WGSL that stores them, given `row`, `g` and the sums `s0`, `s1`, ..
    pub post: String,
    /// More bindings for `post`, from slot [`Shape::MORE`] on.
    pub more: String,
    /// See [`Tune`].
    pub share: bool,
}
impl Shape {
    pub const MORE: usize = 6;
    /// `each` neighbouring rows a thread.
    pub fn beside(each: usize) -> Vec<String> { (0..each).map(|j| format!("g * {each}u + {j}u")).collect() }
    /// `out[row][o] = s`, `each` neighbouring outputs a thread.
    pub fn plain(cols: usize, rows: usize, each: usize) -> Shape {
        assert!(rows.is_multiple_of(each) && each <= 4);
        Shape { stride: cols, of: Shape::beside(each), more: String::new(), share: false, post: (0..each).map(|j| format!("out[(G.w + row) * {rows}u + g * {each}u + {j}u] = s{j}; ")).collect() }
    }
}

const DOTS: [(&str, &str); 8] = [("0", "a"), ("1", "b"), ("2", "c"), ("3", "d"), ("4", "e"), ("5", "f"), ("6", "g"), ("7", "h")];
/// Add a unit's 32 products to `to`: one chain of fused multiply-adds, value by value, then `to = to + chain`. Written
/// out as `fma` so that no compiler decides for itself which products to fuse (one did, differently in two kernels
/// that must agree to the last bit), and because it is a fifth fewer instructions than eight `dot`s and their sum.
fn add_products(to: &str, x: &str, w: &str) -> String {
    let mut s = String::from("{ ");
    for (n, (i, f)) in DOTS.iter().enumerate() {
        for (m, c) in ["x", "y", "z", "w"].iter().enumerate() {
            s += &if n + m == 0 { format!("var p = {x}{i}.{c} * {w}.{f}.{c}; ") } else { format!("p = fma({x}{i}.{c}, {w}.{f}.{c}, p); ") };
        }
    }
    s + &format!("{to} = {to} + p; }}\n")
}
/// `let x<name>0 .. x<name>7`: a unit's activations from vector `at` on.
fn loads(name: &str, at: &str) -> String { (0..8).map(|i| format!("let {name}{i} = x[{at} + {i}u]; ")).collect() }

/// Source of `x [T][stride] * W^T`.
pub fn mul_source(fmt: Fmt, rows: usize, cols: usize, s: &Shape, form: Form) -> String {
    let (nu, each) = (cols / 32, s.of.len());
    let threads = rows / each;
    let c = cut(rows, nu);
    let head = format!("{ACCURATE}{W8}{}\
        @group(0) @binding(0) var<storage,read> x: array<vec4<f32>>;\n@group(0) @binding(1) var<storage,read_write> out: array<f32>;\n\
        @group(0) @binding(2) var<uniform> G: vec4<u32>;\n{}\n", decoder(fmt, "W", 3, nu, "G.z"), s.more);
    let decode = s.of.iter().enumerate().map(|(j, o)| format!("let w{j} = W({o}, u);\n")).collect::<String>();
    match form {
        Form::Few => few(&head, &Few { threads, nu, cut: c, each, decode, live: "row < G.x".into(), setup: "let row = wg.y;".into(),
                                       x_at: format!("(G.y + row) * {}u", s.stride / 4), post: s.post.clone() }),
        Form::Many => many(&head, &Many { nu, cut: c, share: s.share, each, decode,
            setup: format!("{} let live = g < {threads}u; let r0 = wg.x * 8u; let n = min(8u, G.x - r0);\n", many_who(c, s.share, "wg.y")),
            row_at: format!("(G.y + r0 + #u) * {}u", s.stride / 4), post: format!("let row = r0 + #u; {}", s.post) }),
        Form::Coop(b) => {
            let l = b.threads();
            // the matrix row of the workgroup's output `i`
            let which = (1..each).rev().fold(s.of[0].clone(), |e, j| format!("select({e}, {}, i % {each}u == {j}u)", s.of[j]));
            let helpers = format!("fn weight_row(g0: u32, i: u32) -> u32 {{ let g = g0 + i / {each}u; return min({which}, {}u); }}\n", rows - 1);
            let items = (0..b.all_outs().div_ceil(l)).map(|n| { let i = format!("(t + {}u)", n * l); Item { live: format!("{i} < NO"), row: format!("weight_row(g0, {i})"), slot: i, of: "W" } }).collect();
            coop(&(head + &helpers), &Coop { nu, b, each, threads: format!("{threads}u"), items, exact: matches!(fmt, Fmt::Q2 | Fmt::F16 | Fmt::Bf16),
                setup: format!("let g0 = wg.x * {}u; let r0 = wg.y * NR; let n = min(NR, G.x - r0);", b.all_outs() / each),
                row_at: format!("(G.y + r0 + #u) * {}u", s.stride / 4), post: format!("let row = r0 + #u; {}", s.post) })
        }
    }
}

struct Coop { nu: usize, b: Block, each: usize, threads: String, items: Vec<Item>, /** No weight needs a second half. */ exact: bool, setup: String, row_at: String, post: String }
/// Weights a lane unpacks: which (decoder and row), into which of the workgroup's outputs, and when.
struct Item { live: String, slot: String, of: &'static str, row: String }
/// **The multiply on the device's 16 x 16 half-precision matrix units**, for many rows. The units take half-precision
/// factors and add up in single precision, and a factor cut to half precision is not the factor: so each is given as two
/// halves whose sum it is to 22 bits, `(x + x')(w + w')`, and the products `x w`, `x w'` and `x' w` are added up (`x' w'` is
/// below the last bit of the sum). The sums are as good as the other forms', not the same to the last bit.
///
/// The units themselves cost next to nothing; what they wait for is their factors. So a workgroup unpacks 32 columns of
/// all its rows and outputs once into its own memory, and its subgroups load their tiles from there.
fn coop(head: &str, m: &Coop) -> String {
    let (Block { rows, outs, down, across, .. }, nr, no, l) = (m.b, m.b.all_rows(), m.b.all_outs(), m.b.threads());
    let q = (nr * 8).div_ceil(l);
    let parts = if m.exact { 1 } else { 2 };
    let mut s = format!("enable wgpu_cooperative_matrix;\nenable f16;\n{head}const NR = {nr}u; const NO = {no}u; const L = {l}u;\n\
        var<workgroup> xs: array<vec4<f16>, {}>;\nvar<workgroup> ws: array<vec4<f16>, {}>;\nvar<workgroup> red: array<vec4<f32>, {}>;\n\
        fn upper(v: vec4<f32>) -> vec4<f32> {{ return bitcast<vec4<f32>>((bitcast<vec4<u32>>(v) + 0x1000u) & vec4<u32>(0xffffe000u)); }}\n\
        fn put4(p: u32, v: vec4<f32>) {{ let s = v * {WS}; let h = upper(s); ws[p] = vec4<f16>(h); {} }}\n\
        fn put(o: u32, v: W8) {{ let p = o * 8u; put4(p, v.a); put4(p + 1u, v.b); put4(p + 2u, v.c); put4(p + 3u, v.d); put4(p + 4u, v.e); put4(p + 5u, v.f); put4(p + 6u, v.g); put4(p + 7u, v.h); }}\n\
        fn row(p: u32, v: vec4<f32>) {{ let h = upper(v); xs[p] = vec4<f16>(h); xs[p + NR * 8u] = vec4<f16>(v - h); }}\n\
        @compute @workgroup_size({l})\nfn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_id) sg: u32) {{\n\
        let t = lid.x; {}\nlet xq = t * {q}u; let xb = {} + xq % 8u; let oe = (sg % {across}u) * {}u; let or = (sg / {across}u) % {down}u * {}u;\n",
        nr * 16, no * 8 * parts, no * 4 * down, if parts == 2 { "ws[p + NO * 8u] = vec4<f16>(s - h);" } else { "" },
        m.setup, m.row_at.replace("#u", "min(xq / 8u, n - 1u)"), 16 * outs, 16 * rows);
    for i in 0..rows { for e in 0..outs { s += &format!("var c{i}_{e} = coop_mat16x16<f32, C>(); "); } }
    // The words of the next columns are asked for before the units start on these: a load from the device's memory takes
    // about as long as they do.
    s += "\n";
    for (n, i) in m.items.iter().enumerate() { s += &format!("let v{n} = {}; let o{n} = {}; var w{n}: {}_R;\n", i.live, i.row, i.of); }
    for i in 0..q { s += &format!("var x{i}: vec4<f32>; "); }
    let load = |u: &str| m.items.iter().enumerate().map(|(n, i)| format!("if (v{n}) {{ w{n} = {}_get(o{n}, {u}); }} ", i.of)).collect::<String>() + &(0..q).map(|i| format!("x{i} = x[xb + ({u}) * 8u + {i}u]; ")).collect::<String>();
    s += &load("0u");
    s += &format!("\nfor (var u = 0u; u < {}u; u = u + 1u) {{\n", m.nu);
    for (n, i) in m.items.iter().enumerate() { s += &format!("if (v{n}) {{ put({}, {}_of(w{n}, u)); }}\n", i.slot, i.of); }
    for i in 0..q { s += &format!("if (xq + {i}u < NR * 8u) {{ row(xq + {i}u, x{i}); }}\n"); }
    s += &format!("if (u + 1u < {}u) {{ {} }}\n", m.nu, load("u + 1u"));
    s += "workgroupBarrier();\nfor (var k = 0u; k < 8u; k = k + 4u) {\n";
    for e in 0..outs {
        s += &format!("let q{e} = (oe + {}u) * 8u + k; let h{e} = coopLoad<coop_mat16x16<f16, B>>(&ws[q{e}], 8u);\n", 16 * e);
        if parts == 2 { s += &format!("let y{e} = q{e} + NO * 8u; let l{e} = coopLoad<coop_mat16x16<f16, B>>(&ws[y{e}], 8u);\n"); }
    }
    for i in 0..rows {
        s += &format!("if (n > {}u) {{ let p = (or + {}u) * 8u + k; let o = p + NR * 8u; let a = coopLoadT<coop_mat16x16<f16, A>>(&xs[p], 8u); let b = coopLoadT<coop_mat16x16<f16, A>>(&xs[o], 8u);\n", 16 * i, 16 * i);
        for e in 0..outs { s += &format!("c{i}_{e} = coopMultiplyAdd(a, h{e}, c{i}_{e}); c{i}_{e} = coopMultiplyAdd(b, h{e}, c{i}_{e});\n"); if parts == 2 { s += &format!("c{i}_{e} = coopMultiplyAdd(a, l{e}, c{i}_{e});\n"); } }
        s += "}\n";
    }
    s += "}\nworkgroupBarrier();\n}\n";
    let th = no / m.each;
    for i in 0..rows {
        s += &format!("if (n > {}u) {{ ", 16 * i);
        for e in 0..outs { s += &format!("let z{e} = (sg / {across}u) % {down}u * NO * 4u + (oe + {}u) / 4u; coopStoreT(c{i}_{e}, &red[z{e}], NO / 4u); ", 16 * e); }
        s += &format!("}}\nworkgroupBarrier();\nfor (var i = t; i < {}u; i = i + L) {{ let ri = {}u + (i / {}u) * {}u + (i / {th}u) % 16u; let h = i % {th}u; let g = g0 + h; if (ri < n && g < {}) {{ let p = (i / {th}u) * NO + h * {}u; {}{} }} }}\nworkgroupBarrier();\n",
            16 * th * down, 16 * i, 16 * th, 16 * rows, m.threads, m.each, (0..m.each).map(|j| format!("let s{j} = red[(p + {j}u) / 4u][(p + {j}u) % 4u] * {}; ", 1.0 / WS)).collect::<String>(), m.post.replace("#u", "ri"));
    }
    s + "}\n"
}
/// What [`coop`] multiplies weights by, to keep their lower halves (2^-11 of them) clear of the smallest half-precision number.
/// Weights from 4094 on would be too large, and none are.
const WS: f32 = 16.0;

/// Which output and which run a lane of [`many`] has: `g` and `q`, `at` counting the workgroups along the outputs.
fn many_who(c: Cut, share: bool, at: &str) -> String { let l = many_lanes(c, share); format!("let t = lid.x; let q = t % {l}u; let g = {at} * {}u + t / {l}u;", 64 / l) }

struct Few { threads: usize, nu: usize, cut: Cut, each: usize, decode: String, live: String, setup: String, x_at: String, post: String }
/// A share of a weight row a lane; workgroups (outputs, row).
fn few(head: &str, f: &Few) -> String {
    let (c, Cut { lanes, runs }) = (f.each, f.cut);
    let (k, per) = (f.nu / lanes, lanes / runs);
    let v = ["x", "y", "z", "w"];
    let run = format!("{}\n{}{}", loads("x", "xu"), f.decode, (0..c).map(|j| add_products(&format!("a.{}", v[j]), "x", &format!("w{j}"))).collect::<String>());
    let walk = if k == 1 { format!("{{ let u = lane; let xu = xb + u * 8u; {run} }}") } else { format!("for (var i = 0u; i < {k}u; i = i + 1u) {{ let u = {}; let xu = xb + u * 8u; {run} }}", f.cut.unit(k, "lane", "i")) };
    format!("{head}var<workgroup> red: array<vec4<f32>, 64>;\n@compute @workgroup_size(64)\n\
        fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
        let t = lid.x; let lane = t % {lanes}u; let g = wg.x * {}u + t / {lanes}u; {} let live = g < {}u && {};\n\
        var a = vec4<f32>(0.0);\n if (live) {{ let xb = {}; {walk} }}\n\
        red[t] = a;\nworkgroupBarrier();\n\
        {} if (lane == 0u && live) {{ var s = red[t]; for (var j = 1u; j < {runs}u; j = j + 1u) {{ s = s + red[t + j]; }}\n{} {} }} }}\n",
        64 / lanes, f.setup, f.threads, f.live, f.x_at,
        // the runs' sums, by the first `runs` lanes, into the first `runs` places: each reads its own run whole first
        if per == 1 { String::new() } else { format!("if (lane < {runs}u) {{ let b = t - lane + lane * {per}u; var s = red[b]; for (var j = 1u; j < {per}u; j = j + 1u) {{ s = s + red[b + j]; }} a = s; }} workgroupBarrier(); if (lane < {runs}u) {{ red[t] = a; }} workgroupBarrier();\n") },
        (0..c).map(|j| format!("let s{j} = s.{}; ", v[j])).collect::<String>(), f.post)
}

struct Many { nu: usize, cut: Cut, share: bool, each: usize, decode: String, setup: String, row_at: String, post: String }
/// `each` outputs for 8 rows (rows 4..8 are skipped together when there are at most four); workgroups (rows, outputs), so
/// that neighbours in time read the same weights. A lane adds up one run of the weight row, and lane `q` then adds the
/// runs for row `q`; `setup` says how many lanes that is and which. The rows are written out one by one, so every sum
/// lives in a register.
///
/// Why lanes share a row here too: 64 threads with a weight row each read 64 places a power of two apart. While the
/// matrix comes from memory and not from a cache that is several times slower than the memory is (a Radeon 8060S took 3.7 ms
/// over a matrix of 27 MB, whatever the number of rows).
fn many(head: &str, m: &Many) -> String {
    let (c, Cut { lanes, runs }) = (m.each, m.cut);
    let (k, per, share) = (m.nu / lanes, lanes / runs, many_lanes(m.cut, m.share));
    let each = |f: &dyn Fn(usize, usize) -> String| (0..8).map(|i| (0..c).map(|j| f(i, j)).collect::<String>()).collect::<String>();
    let half = |lo: usize, f: &dyn Fn(usize) -> String| (lo..lo + 4).map(f).collect::<String>();
    let step = |i: usize| format!("{{ let xu = b{i} + u * 8u; {}\n {} }}\n", loads("x", "xu"),
        (0..c).map(|j| add_products(&format!("a{i}_{j}"), "x", &format!("w{j}"))).collect::<String>());
    let run = format!("{}{}if (n > 4u) {{\n{}}}\n", m.decode, half(0, &step), half(4, &step));
    let base = (0..8).map(|i| format!("let b{i} = {}; ", m.row_at.replace('#', &i.to_string()))).collect::<String>();
    let zero = |v: &str| each(&|i, j| format!("var {v}{i}_{j} = 0.0; "));
    let fold = |to: &str, from: &str| each(&|i, j| format!("{to}{i}_{j} = {to}{i}_{j} + {from}{i}_{j}; "));
    // shares of one unit need no sum of their own, and runs of one share none either
    let (one, inner) = if k == 1 { (format!("{{ let u = l;\n{run} }}\n"), "a") } else {
        (format!("{} for (var i = 0u; i < {k}u; i = i + 1u) {{ let u = {};\n{run}}}\n{}\n", zero("a"), m.cut.unit(k, "l", "i"), fold("r", "a")), "r") };
    let walk = |q: &str| format!("for (var l = {q} * {per}u; l < {q} * {per}u + {per}u; l = l + 1u) {{\n{one}}}\n");
    let head = format!("{head}{}@compute @workgroup_size(64)\nfn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n",
                       if share > 1 { format!("var<workgroup> red: array<array<f32, {}>, 64>;\n", 8 * c) } else { String::new() });
    if share == 1 {
        let post = (0..8).map(|i| format!("if ({i}u < n) {{ {} {} }}\n", (0..c).map(|j| format!("let s{j} = t{i}_{j}; ")).collect::<String>(), m.post.replace('#', &i.to_string()))).collect::<String>();
        return format!("{head}{} if (!live) {{ return; }}\n{base}\n{}\nfor (var q = 0u; q < {runs}u; q = q + 1u) {{ {}\n{}{}\n}}\n{post}}}\n", m.setup, zero("t"), zero(inner), walk("q"), fold("t", inner));
    }
    let keep = each(&|i, j| format!("red[t][{}] = {inner}{i}_{j}; ", i * c + j));
    // `t - q` is the first of this output's lanes
    let sums = (0..c).map(|j| format!("var s{j} = red[t - q][i * {c}u + {j}u]; for (var r = 1u; r < {share}u; r = r + 1u) {{ s{j} = s{j} + red[t - q + r][i * {c}u + {j}u]; }}\n")).collect::<String>();
    format!("{head}{}{}\nif (live) {{ {base}\n{}{keep} }}\nworkgroupBarrier();\nif (live) {{ for (var i = q; i < n; i = i + {share}u) {{ {sums} {} }} }}\n}}\n", m.setup, zero(inner), walk("q"), m.post.replace("#u", "i"))
}

impl Tune {
    /// By measured rate (`examples/q4x_bench.rs`, and `qwen4exp_speed --kernels` inside the model; 26 December 2026).
    /// An NVIDIA Thor starts workgroups slowly: a whole row a thread is 2.5 times as fast there as sharing it, once
    /// that gives threads enough. A Radeon 8060S is 2 to 6 times as fast sharing rows while the matrix comes from memory,
    /// which is what a prompt of up to a few hundred rows waits for, and a little slower once the later rows find it in
    /// a cache. Other devices take the Radeon's: it is the one that cannot fall far behind.
    pub fn of(ctx: &Context) -> Tune {
        let (shared, whole) = (Layout { each: 4, share: true }, |each| Layout { each, share: false });
        if ctx.adapter_name.contains("NVIDIA") { Tune { small: shared, large: whole(2), large_from: LargeFrom { rows: 12, threads: 8000 }, experts: whole(4), few_each: 2,
            // 128 rows and 128 outputs to a workgroup. Fewer of either, or fewer lanes to share the unpacking, were slower
            // (`examples/q4x_bench.rs`); from 64 rows on this is no slower than the other forms.
            units: units(ctx, Block { rows: 4, outs: 2, down: 2, across: 4, lanes: 32 }, 64) } }
        else { Tune { small: shared, large: whole(2), large_from: LargeFrom { rows: 256, threads: 0 }, experts: shared, few_each: 4, units: None } }
    }
}
/// The matrix units of a device, laid out as `block`, for `from` rows and more: `None` where it has none of the kind [`coop`]
/// takes, or not the memory. `FERRIC_UNITS=0` leaves them alone.
fn units(ctx: &Context, block: Block, from: usize) -> Option<Units> {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let limits = || ctx.device.limits();
    (ctx.coop16_ok() && ctx.subgroups && !*OFF.get_or_init(|| std::env::var("FERRIC_UNITS").is_ok_and(|v| v == "0"))
        && block.memory() <= limits().max_compute_workgroup_storage_size as usize && block.threads() <= limits().max_compute_invocations_per_workgroup as usize)
        .then_some(Units { block, from })
}

/// Compiled kernels by their source: every layer's multiply of one shape is one pipeline.
#[derive(Default)]
pub struct Pipes(std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<Kernel>>>);
impl Pipes {
    pub fn get(&self, ctx: &Context, label: &'static str, src: String) -> std::sync::Arc<Kernel> {
        self.all(ctx, vec![(label, src)]).pop().expect("one for one")
    }
    /// The kernels of these sources, those not known yet compiled at the same time: a driver takes 50 to 350 ms for one
    /// and does several as fast as a single one (`Kernels::new` and the loads of Qwen 4 spent 9 s of 24 on a Thor so).
    pub fn all(&self, ctx: &Context, src: Vec<(&'static str, String)>) -> Vec<std::sync::Arc<Kernel>> {
        let mut known = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut new: Vec<&(&'static str, String)> = Vec::new();
        for s in &src { if !known.contains_key(&s.1) && !new.iter().any(|n| n.1 == s.1) { new.push(s); } }
        for (s, k) in new.iter().zip(compile(ctx, &new)) { known.insert(s.1.clone(), std::sync::Arc::new(k)); }
        src.iter().map(|s| known[&s.1].clone()).collect()
    }
}
/// Kernels compiled at the same time, in the order of their sources.
fn compile(ctx: &Context, src: &[&(&'static str, String)]) -> Vec<Kernel> {
    if cfg!(target_arch = "wasm32") || src.len() < 2 { return src.iter().map(|(l, s)| Kernel::new(ctx, l, s)).collect(); }
    std::thread::scope(|t| {
        let all: Vec<_> = src.iter().map(|(l, s)| t.spawn(move || Kernel::new(ctx, l, s))).collect();
        all.into_iter().map(|k| k.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    })
}

/// A compiled multiply with its bindings: for few rows, for many, and for very many.
pub struct Mul { of: Vec<Bound>, large_from: LargeFrom }
/// `threads`: lanes with work of their own, for 8 rows. `rows`: those of a workgroup, 0 for one that has a single one.
struct Bound { k: std::sync::Arc<Kernel>, bg: BindGroup, groups: usize, threads: usize, rows: usize }
impl Mul {
    /// `shapes`: what a thread does in each form ([`Shape::plain`] with as many outputs as suit it); all store the same.
    /// `rows`: a uniform `[row count, first row of x, first vector of the weights, first row of out]`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(ctx: &Context, pipes: &Pipes, label: &'static str, w: &Mat, shapes: [&Shape; 3], large_from: LargeFrom, x: &Buffer, out: &Buffer, rows: &Buffer, more: &[&Buffer]) -> Mul {
        let mut forms = vec![(Form::Few, shapes[0]), (Form::Many, shapes[1]), (Form::Many, shapes[2])];
        if let Some(u) = Tune::of(ctx).units { forms.push((Form::Coop(u.block), shapes[0])); }
        let k = pipes.all(ctx, forms.iter().map(|&(f, s)| (label, mul_source(w.fmt, w.rows, w.cols, s, f))).collect());
        Mul { of: forms.into_iter().zip(k).map(|((f, s), k)| Bound::new(ctx, k, w, f, s, [x, out, rows], more)).collect(), large_from }
    }
    pub fn go(&self, ctx: &Context, t: usize) {
        let units = self.of.len() > 3 && Tune::of(ctx).units.is_some_and(|u| t >= u.from);
        self.go_as(ctx, t, if units { 3 } else { form(t, self.large_from, self.of[2].threads) })
    }
    /// `form`: 0 for few rows, 1 for many, 2 for very many, 3 on the matrix units where there are any ([`Self::forms`]).
    pub fn go_as(&self, ctx: &Context, t: usize, form: usize) { self.of[form].go(ctx, t) }
    pub fn forms(&self) -> usize { self.of.len() }
}
/// The form for `t` rows, `threads` being those the last form has for 8 of them.
fn form(t: usize, l: LargeFrom, threads: usize) -> usize {
    if t < MANY_FROM { 0 } else if t >= l.rows && threads * t.div_ceil(8) >= l.threads { 2 } else { 1 }
}
impl Bound {
    fn new(ctx: &Context, k: std::sync::Arc<Kernel>, w: &Mat, f: Form, s: &Shape, [x, out, rows]: [&Buffer; 3], more: &[&Buffer]) -> Bound {
        let c = cut(w.rows, w.cols / 32);
        let mut b = vec![(0, whole(x)), (1, whole(out)), (2, whole(rows))];
        b.extend(w.bufs.iter().enumerate().map(|(i, b)| (3 + i as u32, b.bound())));
        b.extend(more.iter().enumerate().map(|(i, b)| ((Shape::MORE + i) as u32, whole(b))));
        let threads = w.rows / s.of.len();
        let (lanes, each, rows) = match f { Form::Few => (c.lanes, 64 / c.lanes, 0), Form::Many => { let l = many_lanes(c, s.share); (l, 64 / l, 8) } Form::Coop(b) => (1, b.all_outs() / s.of.len(), b.all_rows()) };
        Bound { bg: k.bind_at(ctx, b), k, groups: threads.div_ceil(each), threads: threads * lanes, rows }
    }
    fn go(&self, ctx: &Context, t: usize) {
        self.k.go(ctx, &self.bg, match self.rows { 0 => (self.groups, t, 1), 8 => (t.div_ceil(8), self.groups, 1), n => (self.groups, t.div_ceil(n), 1) });
    }
}
/// Rows from which a weight is read once for 8 of them.
const MANY_FROM: usize = 12;

// ---- any family's weights -------------------------------------------------------------------

thread_local! {
    static OLD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Compiled multiplies of whole matrices, and the workgroups along their outputs, by device and shape.
    static SHARDS: std::cell::RefCell<std::collections::HashMap<(usize, Fmt, usize, usize, usize), (std::sync::Arc<Kernel>, usize)>> = Default::default();
    /// What multiplies were seen to take, by device, format and form: see [`cost`].
    static COSTS: std::cell::RefCell<std::collections::HashMap<(usize, &'static str, usize), Cost>> = Default::default();
}
/// Give this thread the kernels every format had to itself before ([`shard`]), or take them away: for comparing the two.
pub fn each_its_own(on: bool) { OLD.set(on); }

/// Whether `ctx`'s weights are multiplied by [`shard`]. Vulkan only: Metal's kernels and their choice were measured there and
/// stay. `FERRIC_MATMUL=each` keeps the kernels every format has to itself, and so does asking for one of those by name.
pub(crate) fn shards(ctx: &Context) -> bool {
    if ctx.backend != wgpu::Backend::Vulkan || OLD.get() { return false; }
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*ASKED.get_or_init(|| std::env::var("FERRIC_MATMUL").is_ok_and(|v| v == "each")
        || ["FERRIC_Q2_0_KERNEL", "FERRIC_Q2_0_SPLITK_MAX", "FERRIC_COOP", "FERRIC_COOP16", "FERRIC_Q4K_TRANS"].iter().any(|v| std::env::var_os(v).is_some()))
}

/// **`x [T][cols] * W^T` for the weights of every family**, with the multiply above. `None`: a format or a shape it does not
/// read, or not on this device.
pub(super) fn shard(x: &crate::Tensor, s: &QShard) -> Option<crate::Tensor> {
    let ctx = &x.ctx;
    if !shards(ctx) && !matches!(s, QShard::Dense(w) if w.mat.is_some()) { return None; }
    let w = Mat::of_shard(s)?;
    let (cols, lead) = x.shape.split_last()?;
    assert_eq!(*cols, w.cols, "inner dim mismatch: x[..,{cols}] vs W[..,{}]", w.cols);
    let shape = [lead, &[w.rows]].concat();
    let t = lead.iter().product();
    let x = x.contiguous();
    let out = work(ctx, t * w.rows);
    let tune = Tune::of(ctx);
    let each = |l: Layout| [l.each, 2, 1].into_iter().find(|e| *e <= l.each && w.rows.is_multiple_of(*e)).unwrap_or(1);
    let few = Layout { each: if w.rows < 8192 { tune.few_each } else { FEW.each }, share: false };
    let on_units = tune.units.filter(|u| t >= u.from);
    let f = if on_units.is_some() { 3 } else { form(t, tune.large_from, w.rows / each(tune.large)) };
    let device = (&ctx.device as *const wgpu::Device) as usize;
    let (k, groups) = SHARDS.with(|c| c.borrow_mut().entry((device, w.fmt, w.rows, w.cols, f)).or_insert_with(|| {
        let l = [few, tune.small, tune.large, few][f];
        let (e, c) = (each(l), cut(w.rows, w.cols / 32));
        let (form, lanes) = match on_units { Some(u) => (Form::Coop(u.block), u.block.all_outs()), None if f == 0 => (Form::Few, 64 / c.lanes), None => (Form::Many, 64 / many_lanes(c, l.share)) };
        let k = Kernel::new(ctx, "matmul_any/8", &mul_source(w.fmt, w.rows, w.cols, &Shape { share: l.share, ..Shape::plain(w.cols, w.rows, e) }, form));
        // workgroups along the outputs: as many threads as fit one, or as many outputs
        (std::sync::Arc::new(k), if on_units.is_some() { w.rows.div_ceil(lanes) } else { (w.rows / e).div_ceil(lanes) })
    }).clone());
    // Rows `a .. a + n`.
    let go = |a: usize, n: usize| {
        let g = crate::unibuf(ctx, &[n as u32, a as u32, 0, a as u32]);
        let mut b = vec![(0, whole(&x.buf)), (1, whole(&out)), (2, whole(&g))];
        b.extend(w.bufs.iter().enumerate().map(|(i, b)| (3 + i as u32, b.bound())));
        k.go(ctx, &k.bind_at(ctx, b), match on_units { Some(u) => (groups, n.div_ceil(u.block.all_rows()), 1), None if f == 0 => (groups, n, 1), None => (n.div_ceil(8), groups, 1) });
    };
    let Some(budget) = crate::submission_budget_ms(ctx) else { go(0, t); return Some(crate::Tensor::from_parts(ctx, out, shape)) };
    let (row, step) = ((w.rows * w.cols) as f64, match on_units { Some(u) => u.block.all_rows(), None if f == 0 => 1, None => 8 });
    let c = cost(ctx, (device, w.fmt.label(), f), row, step, t, budget, &go);
    let n = c.rows(row, step, budget);
    for a in (0..t).step_by(n) {
        let n = n.min(t - a);
        crate::charge(ctx, c.ms(row, n), budget);
        go(a, n);
    }
    Some(crate::Tensor::from_parts(ctx, out, shape))
}

/// What a multiply of a format takes here, for keeping submissions short ([`crate::charge`]): milliseconds for a multiply-add
/// of each of `n` rows are `once + n * more`. The weights are read once however many rows want them, so a rate seen with 8
/// rows says little about 500: taken for theirs it cut a prompt's multiplies so small that they stayed that slow.
#[derive(Clone, Copy)]
struct Cost { once: f64, more: f64, /** The most rows it was timed with. */ seen: usize }
/// What to expect of a kernel nobody timed: the K formats' rate in `estimated_ms`.
const SLOW: Cost = Cost { once: 0.0, more: 0.5 / 8e6, seen: 0 };
impl Cost {
    /// To expect of `n` rows of `row` weights: **twice what was seen**.
    fn ms(&self, row: f64, n: usize) -> f64 { 2.0 * row * (self.once + n as f64 * self.more) }
    /// Rows, whole steps of them, that fit a budget.
    fn rows(&self, row: f64, step: usize, budget: f64) -> usize { (((budget / (2.0 * row) - self.once) / self.more).max(0.0) as usize / step * step).max(step) }
}

/// The cost of a kernel, timed the first time it has rows worth timing, and again when it may have twice as many as it was
/// ever timed with. The rows timed are the caller's own, done once more. Changes no result, since where a multiply is
/// cut changes none.
fn cost(ctx: &Context, key: (usize, &'static str, usize), row: f64, step: usize, t: usize, budget: f64, go: &dyn Fn(usize, usize)) -> Cost {
    let mut c = COSTS.with(|r| r.borrow().get(&key).copied()).unwrap_or(SLOW);
    let least = step.min(t);
    if c.seen == 0 && (row * (least as f64) < 16e6 || SLOW.ms(row, least) > budget) { return c; }
    let timed = |n: usize, times: usize| {
        let at = crate::profclock::now();
        for _ in 0..times { go(0, n); }
        submit(ctx);
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        crate::profclock::elapsed_ns(&at) as f64 / 1e6
    };
    loop {
        // no more than the budget holds by what is known
        let n = if c.seen == 0 { least } else { c.rows(row, step, budget).min(t) };
        if n < 2 * c.seen || n == 0 { break; }
        // What the rows wait for; then the multiply, once to compile it and touch the weights, once to see how often it goes
        // into a few milliseconds, and that often: a submission has costs of its own.
        timed(n, 0);
        if c.seen == 0 { timed(n, 1); }
        let one = timed(n, 1);
        let times = (6.0 / one.max(0.01)).ceil().clamp(1.0, 32.0) as usize;
        let ms = if times == 1 { one } else { timed(n, times) / times as f64 } / row;
        // A line through this and what was known; at first, and where more rows took no longer, one through zero.
        let (was, more) = (c.once + c.seen as f64 * c.more, if c.seen == 0 { 0.0 } else { (ms - c.once - c.seen as f64 * c.more) / (n - c.seen) as f64 });
        c = if more > 0.0 && more * n as f64 <= ms && ms > was { Cost { once: ms - more * n as f64, more, seen: n } } else { Cost { once: 0.0, more: ms / n as f64, seen: n } };
        COSTS.with(|m| m.borrow_mut().insert(key, c));
    }
    c
}

/// **A 16- or 32-bit float matrix for many rows at once**: `Tensor::matmul` with a weight read once for every 8 rows, for
/// a tower's or a projector's layers on a device whose own matrix units ferric does not use.
pub struct FloatMat { w: Mat, cols: usize }
impl FloatMat {
    /// `[rows][cols]` in the file's row order, F32 (0), F16 (1) or BF16 (30).
    pub fn new(ctx: &Context, bytes: &[u8], ggml_type: u32, rows: usize, cols: usize) -> Option<FloatMat> {
        let each = match ggml_type { 0 => 4, 1 | 30 => 2, _ => return None };
        if !cols.is_multiple_of(4) || bytes.len() != rows * cols * each { return None; }
        // The kernels take 32 weights at a time: a narrower end is filled up with zeros, which whatever stands beside the
        // row of `x` is multiplied by.
        let wide = cols.next_multiple_of(32);
        let w = if wide == cols { Mat::from_file_bytes(ctx, bytes, ggml_type, rows, cols) } else {
            let mut v = vec![0u8; rows * wide * each];
            for (to, from) in v.chunks_exact_mut(wide * each).zip(bytes.chunks_exact(cols * each)) { to[..from.len()].copy_from_slice(from); }
            Mat::from_file_bytes(ctx, &v, ggml_type, rows, wide)
        }?;
        Some(FloatMat { w, cols })
    }
    /// `x [T][cols] * W^T`.
    pub fn mul(&self, pipes: &Pipes, x: &crate::Tensor) -> crate::Tensor {
        let (ctx, x) = (&x.ctx, x.contiguous());
        assert_eq!(x.shape[1], self.cols, "inner dim mismatch");
        let (t, rows) = (x.shape[0], self.w.rows);
        let out = work(ctx, t * rows);
        let shape = |l: Layout| Shape { stride: self.cols, share: l.share, ..Shape::plain(self.w.cols, rows, if rows.is_multiple_of(l.each) { l.each } else { 1 }) };
        let tune = Tune::of(ctx);
        let shapes = [shape(FEW), shape(tune.small), shape(tune.large)];
        // Pieces of rows, each a submission of its own when there are several: see `submission_budget_ms`.
        for a in (0..t).step_by(FLOAT_ROWS) {
            let n = FLOAT_ROWS.min(t - a);
            // Only the form this many rows take is compiled: a tower has seven shapes, and three forms of each are seconds.
            let units = tune.units.filter(|u| n >= u.from);
            let f = form(n, tune.large_from, rows / shapes[2].of.len());
            let (as_, s) = match units { Some(u) => (Form::Coop(u.block), &shapes[0]), None => (if f == 0 { Form::Few } else { Form::Many }, &shapes[f]) };
            let k = pipes.get(ctx, "matmul_float/8", mul_source(self.w.fmt, rows, self.w.cols, s, as_));
            Bound::new(ctx, k, &self.w, as_, s, [&x.buf, &out, &uniform(ctx, &[n as u32, a as u32, 0, a as u32])], &[]).go(ctx, n);
            if t > FLOAT_ROWS { submit(ctx); }
        }
        crate::Tensor::from_parts(ctx, out, vec![t, rows])
    }
}
/// Four outputs a lane, for few rows.
const FEW: Layout = Layout { each: 4, share: false };
/// Rows of one submission of [`FloatMat::mul`].
const FLOAT_ROWS: usize = 2048;

/// exp and the sigmoid to about one unit in the last place, whatever the device's own are (see `ink2`).
pub(crate) const ACCURATE: &str = r#"
fn xexp(x: f32) -> f32 {
    let v = clamp(x, -87.0, 88.0);
    let k = round(v * 1.4426950408889634);
    let r = fma(k, -1.4286068203094172e-6, fma(k, -0.693145751953125, v));
    let q = fma(fma(fma(fma(fma(1.98412698e-4, r, 1.38888889e-3), r, 8.33333333e-3), r, 4.16666667e-2), r, 0.166666667), r, 0.5);
    return (1.0 + fma(r * r, q, r)) * bitcast<f32>(u32(i32(k) + 127) << 23u);
}
fn xsig(x: f32) -> f32 { return 1.0 / (1.0 + xexp(-x)); }
fn xsig4(v: vec4<f32>) -> vec4<f32> { return vec4<f32>(xsig(v.x), xsig(v.y), xsig(v.z), xsig(v.w)); }
fn xsilu(x: f32) -> f32 { return x / (1.0 + xexp(-x)); }
"#;

// ---- the model's own operators --------------------------------------------------------------

/// What the kernels are compiled for. One model has one of these.
#[derive(Clone, Debug)]
pub struct Dims {
    /// Rows a working buffer holds: the most tokens one pass may carry. A multiple of 8.
    pub rows: usize,
    pub d: usize,
    /// Residual streams, and the low rank of their mixers.
    pub hc: usize, pub rank: usize,
    pub n_head: usize, pub n_head_kv: usize, pub head_dim: usize, pub n_rot: usize,
    /// The delta net: key heads, value heads, their width, convolution taps.
    pub nk: usize, pub nv: usize, pub dh: usize, pub conv: usize,
    pub n_expert: usize, pub n_used: usize, pub ff: usize, pub shared_ff: usize,
    /// The block selector: heads, width, cells a block, blocks kept.
    pub idx_heads: usize, pub idx_dim: usize, pub kpool: usize, pub keep: usize,
    /// The n-gram embedding's convolution: taps, and rows from one to the next (0 taps: the model has none).
    pub ple_taps: usize, pub ple_dil: usize,
    pub eps: f32,
}
impl Dims {
    /// Why these kernels cannot run a model of this shape, if they cannot.
    pub fn check(&self) -> Result<(), String> {
        let no = |s: String| Err(s);
        if !self.d.is_multiple_of(512) || !self.rows.is_multiple_of(8) { return no(format!("embedding width {}", self.d)); }
        if self.hc != 4 { return no(format!("{} residual streams", self.hc)); }
        if !self.rank.is_multiple_of(32) { return no(format!("mixer rank {}", self.rank)); }
        if self.dh != 128 || !self.nv.is_multiple_of(self.nk) || !(2..=8).contains(&self.conv) { return no(format!("delta net of {} x {} heads of {}, {} taps", self.nk, self.nv, self.dh, self.conv)); }
        if !matches!(self.head_dim, 64 | 128 | 256) || !self.n_rot.is_multiple_of(8) || self.n_rot > self.head_dim.min(self.idx_dim) { return no(format!("attention heads of {}, {} rotated", self.head_dim, self.n_rot)); }
        if self.n_expert > 256 || !self.n_expert.is_multiple_of(4) || self.n_used != 8 { return no(format!("{} of {} experts", self.n_used, self.n_expert)); }
        if !self.ff.is_multiple_of(512) || !self.shared_ff.is_multiple_of(64) || self.shared_ff == 0 { return no(format!("feed-forward widths {} and {}", self.ff, self.shared_ff)); }
        if self.kpool > 0 && (self.idx_heads * self.idx_dim != 512 || self.idx_dim != 128 || !(2..=32).contains(&self.kpool)) { return no(format!("a selector of {} heads of {}", self.idx_heads, self.idx_dim)); }
        if self.ple_taps > 8 { return no(format!("{} taps", self.ple_taps)); }
        Ok(())
    }
    pub fn wide(&self) -> usize { self.hc * self.d }
    /// Channels of the delta net's convolution: q, k, v.
    pub fn qkv(&self) -> usize { (2 * self.nk + self.nv) * self.dh }
    pub fn inner(&self) -> usize { self.nv * self.dh }
    /// Outputs of the delta net's stacked projection `q k v | z | beta alpha`, and of attention's `[q | gate] per head | k | v`.
    pub fn gdn_rows(&self) -> usize { self.qkv() + self.inner() + 2 * self.nv }
    pub fn attn_rows(&self) -> usize { 2 * (self.n_head + self.n_head_kv) * self.head_dim }
    pub fn proj(&self) -> usize { self.gdn_rows().max(self.attn_rows()) }
    /// f32s from one row of a mixer's low rows to the next.
    pub fn low(&self) -> usize { self.rank + self.hc }
    /// Router outputs a row: the experts, and the shared expert's gate.
    pub fn routed(&self) -> usize { self.n_expert + 1 }
    /// f32s of the shares attention keeps per (row, head) before they are joined.
    pub fn att_part(&self) -> usize { ATT_SHARES * (self.head_dim + 4) }
    pub fn ple_hist(&self) -> usize { self.ple_taps.saturating_sub(1) * self.ple_dil }
}

fn f(v: f32) -> String { format!("bitcast<f32>({}u)", v.to_bits()) }

/// The per-sequence uniform of a pass.
#[derive(Clone, Copy, Debug, Default)]
pub struct Step {
    /// The sequence's first new cell, how many there are, and its first row in the working buffers.
    pub pos0: u32, pub n: u32, pub r0: u32,
    /// Whether the selector drops blocks in this pass, 32-block words and score places a row has.
    pub select: u32, pub words: u32, pub scores: u32,
    /// The first block the new cells complete.
    pub block0: u32,
}
impl Step { pub fn words(&self) -> [u32; 8] { [self.pos0, self.n, self.r0, self.select, self.words, self.scores, self.block0, 0] } }
const STEP: &str = "struct Step { pos0: u32, n: u32, r0: u32, sel: u32, sw: u32, sp: u32, block0: u32, p1: u32 }\n";

/// What a combine-and-norm dispatch adds to the residual streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Add {
    /// Nothing: the norm alone.
    Nothing,
    /// The streams begin: a token's embedding in every one.
    Start,
    /// A mixer's output, by the stream weights.
    Mixer,
    /// The routed experts' sum and the gated shared expert, by the stream weights.
    Experts,
}

/// The most shares a query's keys are cut into: 128 keys each, and twice as many for every doubling past
/// `128 * ATT_SHARES`, so a query's own key count decides how it is cut.
const ATT_SHARES: usize = 16;
/// The third dimension of an attention dispatch whose longest query reaches `keys` keys.
pub fn att_shares(keys: usize) -> usize { keys.div_ceil(128).clamp(1, ATT_SHARES) }

pub struct Kernels {
    pub dims: Dims,
    pub pipes: Pipes,
    pub tune: Tune,
    comb: [Kernel; 4],
    pub gdn_in: Kernel, pub delta: Kernel,
    pub kv: Kernel, pub att: Kernel, pub join: Kernel,
    pub keys: Kernel, pub pool: Kernel, pub select: Kernel,
    pub pick: Kernel, pub group: Kernel, pub sum: Kernel,
    pub ple_gate: Option<Kernel>, pub ple_add: Option<Kernel>,
}

/// The routed experts of one layer: three slabs, expert-major, bound for few rows and for rows gathered by expert.
pub struct Experts { few: [(std::sync::Arc<Kernel>, BindGroup); 2], many: [(std::sync::Arc<Kernel>, BindGroup); 2], /** On the matrix units, for experts with [`WIDE_MIN`] rows and more. */ wide: Option<[(std::sync::Arc<Kernel>, BindGroup); 2]> }
/// Rows of one expert from which the matrix units compute them: a tile of 128 costs them as much as eight of 8 rows cost
/// the other kernels.
const WIDE_MIN: usize = 64;

/// The working buffers the experts use.
pub struct ExpertBufs<'a> { pub x: &'a Buffer, pub selw: &'a Buffer, pub act: &'a Buffer, pub out: &'a Buffer, pub each: &'a Buffer, pub order: &'a Buffer, pub tiles: &'a Buffer, pub rows: &'a Buffer }

impl Kernels {
    fn header(c: &Dims) -> String {
        format!("const D4 = {}u; const D = {}u; const HC = {}u; const WD4 = {}u; const RANK = {}u; const LO = {}u; const NE = {}u; const RT = {}u; const K = {}u; const FF = {}u;\n\
                 const NK = {}u; const NV = {}u; const QO4 = {}u; const PJ4 = {}u; const NC = {}u; const NC1 = {}u; const H4 = {}u; const NH = {}u; const NKV = {}u; const KO4 = {}u; const VO4 = {}u; const R8 = {}u; const HDM = {}u;\n\
                 const NI = {}u; const KP = {}u; const KEEP = {}u;\n{ACCURATE}fn eps() -> f32 {{ return {}; }}\n{STEP}",
                c.d / 4, c.d, c.hc, c.wide() / 4, c.rank, c.low(), c.n_expert, c.routed(), c.n_used, c.ff,
                c.nk, c.nv, c.qkv() / 4, c.proj() / 4, c.conv, c.conv - 1, c.head_dim / 4, c.n_head, c.n_head_kv, 2 * c.n_head * c.head_dim / 4, (2 * c.n_head + c.n_head_kv) * c.head_dim / 4, c.n_rot / 8, c.head_dim,
                c.idx_heads, c.kpool.max(1), c.keep, f(c.eps))
    }

    /// The WGSL of every fixed-shape kernel, by label.
    fn sources(c: &Dims, wide: Option<Units>) -> Vec<(&'static str, String)> {
        let h = Self::header(c);
        let comb = |binds: &str, new: &str, w: &str| format!("{h}{}", COMB.replace("__BINDS__", binds).replace("__NEW__", new).replace("__W__", w));
        let low = "@group(0) @binding(4) var<storage,read> low: array<f32>;\n@group(0) @binding(5) var<storage,read> y: array<vec4<f32>>;\n";
        let att = |s: &str| format!("{h}{}", s.replace("__COUNT__", ATT_COUNT));
        let mut v = vec![
            ("q4x.norm", comb("", "x[b + i]", "0.0")),
            ("q4x.start", comb("@group(0) @binding(5) var<storage,read> y: array<vec4<f32>>;\n", "y[row * D4 + i]", "0.0")),
            ("q4x.comb", comb(low, "x[b + i] + y[row * D4 + i] * w", "low[row * LO + RANK + s]")),
            ("q4x.comb_moe", comb(&format!("{low}@group(0) @binding(6) var<storage,read> sh: array<vec4<f32>>;\n@group(0) @binding(7) var<storage,read> rt: array<f32>;\n"),
                                  "x[b + i] + (y[row * D4 + i] + sh[row * D4 + i] * gate) * w", "low[row * LO + RANK + s]; let gate = rt[row * RT + NE]")),
            ("q4x.gdn_in", format!("{h}{}", GDN_IN.replace("__QS__", &f(1.0 / (c.dh as f32).sqrt())))),
            ("q4x.delta", format!("{h}{}", delta_source())),
            ("q4x.kv", format!("{h}{KV}")), ("q4x.att", att(&ATT.replace("__AS__", &f(1.0 / (c.head_dim as f32).sqrt())))), ("q4x.join", att(ATT_JOIN)),
            ("q4x.keys", format!("{h}{SEL_KEYS}")), ("q4x.pool", format!("{h}{SEL_POOL}")), ("q4x.select", format!("{h}{}", SELECT.replace("__WS__", &f(1.0 / (c.idx_dim as f32).sqrt())))),
            ("q4x.pick", format!("{h}{}", PICK.replace("__NEN__", &c.n_expert.to_string()).replace("__NEN4__", &(c.n_expert / 4).to_string()).replace("__KN__", &c.n_used.to_string()))),
            ("q4x.group", format!("{h}{}", GROUP.replace("__NEN__", &c.n_expert.to_string()).replace("__PICKS4__", &(c.rows * c.n_used).div_ceil(4).to_string())
                .replace("__WIDE__", &wide.map_or(0, |u| u.block.all_rows()).to_string()).replace("__WMIN__", &WIDE_MIN.to_string()).replace("__WFROM__", &wide.map_or(u32::MAX as usize, |u| u.from).to_string()))), ("q4x.sum", format!("{h}{SUM}")),
        ];
        if c.ple_taps > 0 {
            v.push(("q4x.ple_gate", format!("{h}{}", PLE_GATE.replace("__SD__", &f(1.0 / (c.d as f32).sqrt())))));
            v.push(("q4x.ple_add", comb(PLE_ADD_BINDS, "x[b + i] + (pk[row * PK4 + WD4 + i] * g + ple_conv(wg.y, s * D4 + i))", "0.0; let g = pg[row * HC + s]")
                .replace("__HIST__", &c.ple_hist().to_string()).replace("__TAPS__", &c.ple_taps.to_string()).replace("__DIL__", &c.ple_dil.to_string())
                .replace("let row = wg.y;", "let row = step.r0 + wg.y;").replace("/*KEEP*/", "if (wg.y == 0u) { ple_keep(s * D4 + t); }")));
        }
        v
    }

    pub fn new(ctx: &Context, dims: &Dims) -> Result<Kernels, String> {
        dims.check()?;
        let l = ctx.device.limits();
        if l.max_storage_buffers_per_shader_stage < 10 || l.max_compute_invocations_per_workgroup < 256 || l.max_compute_workgroup_size_x < 256 || l.max_compute_workgroup_storage_size < 16384 {
            return Err(format!("this device takes {} storage buffers a kernel and workgroups of {} with {} bytes", l.max_storage_buffers_per_shader_stage, l.max_compute_invocations_per_workgroup, l.max_compute_workgroup_storage_size));
        }
        let src = Self::sources(dims, Tune::of(ctx).units);
        let mut made: Vec<Option<Kernel>> = compile(ctx, &src.iter().collect::<Vec<_>>()).into_iter().map(Some).collect();
        let mut has = |label: &'static str| src.iter().position(|s| s.0 == label).and_then(|i| made[i].take());
        let (ple_gate, ple_add) = (has("q4x.ple_gate"), has("q4x.ple_add"));
        let mut k = |label: &'static str| has(label).expect("a kernel of this module");
        Ok(Kernels {
            dims: dims.clone(), pipes: Pipes::default(), tune: Tune::of(ctx),
            comb: [k("q4x.norm"), k("q4x.start"), k("q4x.comb"), k("q4x.comb_moe")],
            gdn_in: k("q4x.gdn_in"), delta: k("q4x.delta"), kv: k("q4x.kv"), att: k("q4x.att"), join: k("q4x.join"),
            keys: k("q4x.keys"), pool: k("q4x.pool"), select: k("q4x.select"), pick: k("q4x.pick"), group: k("q4x.group"), sum: k("q4x.sum"),
            ple_gate, ple_add,
        })
    }

    /// Bind a combine-and-norm: `x` and `xn` are the streams and their normed form, `wn` the weights of the norm.
    /// `y`: the embedding, the mixer's output or the routed sum; `low`: the mixer's stream weights; `shared`: the shared
    /// expert's output and the router's row, which ends with its gate.
    #[allow(clippy::too_many_arguments)]
    pub fn comb(&self, ctx: &Context, add: Add, x: &Buffer, xn: &Buffer, wn: &Buffer, low: &Buffer, y: &Buffer, shared: [&Buffer; 2]) -> BindGroup {
        let mut b: Vec<(u32, &Buffer)> = vec![(0, x), (1, xn), (2, wn)];
        match add { Add::Nothing => {} Add::Start => b.push((5, y)), Add::Mixer => b.extend([(4, low), (5, y)]), Add::Experts => b.extend([(4, low), (5, y), (6, shared[0]), (7, shared[1])]) }
        self.comb[add as usize].bind_at(ctx, b.into_iter().map(|(i, b)| (i, whole(b))).collect())
    }
    pub fn comb_go(&self, ctx: &Context, add: Add, bg: &BindGroup, t: usize) { self.comb[add as usize].go(ctx, bg, (self.dims.hc, t, 1)); }

    /// The three shapes of a multiply, by layout.
    fn shapes(&self, rows: usize, f: impl Fn(Layout) -> Shape) -> [Shape; 3] {
        let few = Layout { each: if rows < 8192 { self.tune.few_each } else { 4 }, share: false };
        [f(few), f(self.tune.small), f(self.tune.large)]
    }
    /// `out[row][..] = W . x[row]`, for a matrix whose outputs are stored `stride` apart from row to row.
    #[allow(clippy::too_many_arguments)]
    pub fn mul(&self, ctx: &Context, label: &'static str, w: &Mat, x: &Buffer, x_stride: usize, out: &Buffer, out_stride: usize, rows: &Buffer) -> Mul {
        let s = self.shapes(w.rows, |l| {
            let e = if w.rows.is_multiple_of(l.each) { l.each } else { 1 };
            Shape { stride: x_stride, of: Shape::beside(e), more: String::new(), share: l.share,
                    post: (0..e).map(|j| format!("out[(G.w + row) * {out_stride}u + g * {e}u + {j}u] = s{j}; ")).collect() }
        });
        Mul::new(ctx, &self.pipes, label, w, s.each_ref(), self.tune.large_from, x, out, rows, &[])
    }
    /// A mixer's low rows: `silu` of the first `rank`, and the stream weights `2 sigmoid` of the rest (none for the head).
    pub fn low(&self, ctx: &Context, w: &Mat, xn: &Buffer, low: &Buffer, rows: &Buffer) -> Mul {
        let c = &self.dims;
        let s = self.shapes(w.rows, |l| Shape { stride: c.wide(), of: Shape::beside(l.each), more: String::new(), share: l.share,
            post: (0..l.each).map(|j| format!("{{ let o = g * {}u + {j}u; let v = s{j} * {}; if (o < {}u) {{ out[row * {}u + o] = xsilu(v); }} else {{ out[row * {}u + o] = 2.0 * xsig(v); }} }} ",
                l.each, f(1.0 / c.hc as f32), c.rank, c.low(), c.low())).collect() });
        Mul::new(ctx, &self.pipes, "q4x.low", w, s.each_ref(), self.tune.large_from, xn, low, rows, &[])
    }
    /// The stream a block reads: the mean over the streams of `xn * sigmoid(up . low)`. A thread does one channel of all of them.
    pub fn up(&self, ctx: &Context, w: &Mat, low: &Buffer, xn: &Buffer, h: &Buffer, rows: &Buffer) -> Mul {
        let c = &self.dims;
        let sum = (0..c.hc).map(|j| format!("xn[row * {}u + {}u + g] * xsig(s{j})", c.wide(), j * c.d)).collect::<Vec<_>>().join(" + ");
        let s = Shape { stride: c.low(), of: (0..c.hc).map(|j| format!("g + {}u", j * c.d)).collect(), share: false, post: format!("out[row * {}u + g] = ({sum}) * {};", c.d, f(1.0 / c.hc as f32)),
                        more: format!("@group(0) @binding({}) var<storage,read> xn: array<f32>;", Shape::MORE) };
        Mul::new(ctx, &self.pipes, "q4x.up", w, [&s; 3], LargeFrom { rows: 0, threads: 0 }, low, h, rows, &[xn])
    }
    /// The router's rows with the shared expert's gate after them, filled up to a multiple of four.
    pub fn router_mat(&self, ctx: &Context, mut v: Vec<f32>) -> Mat {
        let c = &self.dims;
        assert_eq!(v.len(), c.routed() * c.d, "the router and the shared expert's gate");
        let rows = c.routed().next_multiple_of(4);
        v.resize(rows * c.d, 0.0);
        Mat::from_f32(ctx, &v, rows, c.d)
    }
    /// The router's logits, and after them the sigmoid of the shared expert's gate. `w`: [`Self::router_mat`].
    pub fn router(&self, ctx: &Context, w: &Mat, h: &Buffer, rt: &Buffer, rows: &Buffer) -> Mul {
        let c = &self.dims;
        let s = self.shapes(w.rows, |l| Shape { stride: c.d, of: Shape::beside(l.each), more: String::new(), share: l.share,
            post: (0..l.each).map(|j| format!("{{ let o = g * {}u + {j}u; if (o < {ne}u) {{ out[row * {rt}u + o] = s{j}; }} else if (o == {ne}u) {{ out[row * {rt}u + o] = xsig(s{j}); }} }} ",
                l.each, ne = c.n_expert, rt = c.routed())).collect() });
        Mul::new(ctx, &self.pipes, "q4x.router", w, s.each_ref(), self.tune.large_from, h, rt, rows, &[])
    }
    /// `silu(gate) * up` for one stacked matrix `[gate; up]`.
    pub fn glu(&self, ctx: &Context, w: &Mat, h: &Buffer, act: &Buffer, rows: &Buffer) -> Mul {
        let ff = w.rows / 2;
        let two = Shape { stride: self.dims.d, of: vec!["g * 2u".into(), format!("g * 2u + {ff}u"), "g * 2u + 1u".into(), format!("g * 2u + {}u", ff + 1)], more: String::new(), share: false,
                          post: format!("out[row * {ff}u + g * 2u] = xsilu(s0) * s1; out[row * {ff}u + g * 2u + 1u] = xsilu(s2) * s3;") };
        let one = Shape { of: vec!["g".into(), format!("g + {ff}u")], post: format!("out[row * {ff}u + g] = xsilu(s0) * s1;"), ..two.clone() };
        let s = self.shapes(w.rows, |l| Shape { share: l.share, ..if l.each == 4 { two.clone() } else { one.clone() } });
        Mul::new(ctx, &self.pipes, "q4x.glu", w, s.each_ref(), self.tune.large_from, h, act, rows, &[])
    }

    /// Bind a layer's expert slabs: gate and up `[n_expert ff][d]`, down `[n_expert d][ff]`.
    pub fn experts(&self, ctx: &Context, gate: &Mat, up: &Mat, down: &Mat, b: &ExpertBufs) -> Result<Experts, String> {
        let c = &self.dims;
        let (gu_cut, dn_cut) = (cut(c.ff, c.d / 32), cut(c.d, c.ff / 32));
        if dn_cut.runs * c.n_used > 64 || !dn_cut.lanes.is_multiple_of(dn_cut.runs) { return Err(format!("experts of {} x {}", c.ff, c.d)); }
        let h = Self::header(c);
        let (na, nb) = (gate.fmt.n_bufs(), up.fmt.n_bufs());
        let named = |a: &str, b: &str, at: usize| format!("{W8}{}{}", decoder(gate.fmt, a, at, c.d / 32, "0u"), decoder(up.fmt, b, at + na, c.d / 32, "0u"));
        let two = |at: usize| named("A", "B", at);
        let x_out = |x: &str, out: &str| format!("@group(0) @binding(0) var<storage,read> x: array<vec4<f32>>; // {x}\n@group(0) @binding(1) var<storage,read_write> out: array<f32>; // {out}\n");
        let gather = "@group(0) @binding(2) var<storage,read> order: array<u32>;\n@group(0) @binding(3) var<storage,read> tiles: array<vec4<u32>>;\n";
        // few rows: workgroups (outputs, slot, row)
        let head = format!("{h}{}@group(0) @binding(2) var<storage,read> selw: array<f32>;\n@group(0) @binding(3) var<uniform> G: vec4<u32>;\n{}", x_out("[T][D4]", "[T K][FF]"), two(4));
        let glu_few = few(&head, &Few { threads: c.ff / 2, nu: c.d / 32, cut: gu_cut, each: 4,
            decode: "let w0 = A(e * FF + 2u * g, u); let w1 = B(e * FF + 2u * g, u); let w2 = A(e * FF + 2u * g + 1u, u); let w3 = B(e * FF + 2u * g + 1u, u);\n".into(),
            live: "row < G.x".into(), setup: "let row = wg.z; let slot = wg.y; let e = u32(selw[row * 2u * K + K + slot]);".into(), x_at: "row * D4".into(),
            post: "let ob = (row * K + slot) * FF + 2u * g; out[ob] = xsilu(s0) * s1; out[ob + 1u] = xsilu(s2) * s3;".into() });
        // workgroups (outputs, row); a lane is a slot's run of shares, for four outputs
        let units = c.ff / 32 / dn_cut.runs;
        let down_few = format!("{h}{}@group(0) @binding(2) var<storage,read> selw: array<f32>;\n@group(0) @binding(3) var<uniform> G: vec4<u32>;\n{W8}{}{}",
            x_out("[T K][FF / 4]", "[T][D]"), decoder(down.fmt, "A", 4, c.ff / 32, "0u"),
            DOWN_FEW.replace("__RUNS__", &format!("{}u", dn_cut.runs)).replace("__UNITS__", &format!("{units}u")).replace("__LOADS__", &loads("x", "xu"))
                .replace("__DOTS__", &["x", "y", "z", "w"].iter().enumerate().map(|(j, v)| format!("let w{j} = A(e * D + 4u * wg.x + {j}u, u); {}", add_products(&format!("a.{v}"), "x", &format!("w{j}")))).collect::<String>()));
        let l = self.tune.experts;
        // rows gathered by expert: workgroups (outputs, tile), so that neighbours in time read the same rows of x
        let tile = |c: Cut, threads: &str| format!("{} let tile = tiles[wg.y]; let n = tile.y; let e = tile.x; let live = n > 0u && g < {threads};\n", many_who(c, l.share, "wg.x"));
        let pair = l.each / 2; // values of `silu(gate) * up` a thread makes: one, or two when it computes four outputs
        let pair = pair.max(1);
        let glu_many = many(&format!("{h}{}{gather}{}", x_out("[T][D4]", "[T K][FF]"), two(4)), &Many { nu: c.d / 32, cut: gu_cut, share: l.share, each: 2 * pair,
            decode: (0..pair).map(|j| format!("let w{} = A(e * FF + g * {pair}u + {j}u, u); let w{} = B(e * FF + g * {pair}u + {j}u, u);\n", 2 * j, 2 * j + 1)).collect(), setup: tile(gu_cut, &format!("{}u", c.ff / pair)),
            row_at: "(order[tile.z + min(#u, n - 1u)] / K) * D4".into(), post: (0..pair).map(|j| format!("out[order[tile.z + #u] * FF + g * {pair}u + {j}u] = xsilu(s{}) * s{}; ", 2 * j, 2 * j + 1)).collect() });
        let e = l.each;
        let down_many = many(&format!("{h}{}{gather}{W8}{}", x_out("[T K][FF / 4]", "[T K][D]"), decoder(down.fmt, "A", 4, c.ff / 32, "0u")), &Many { nu: c.ff / 32, cut: dn_cut, share: l.share, each: e,
            decode: (0..e).map(|j| format!("let w{j} = A(e * D + g * {e}u + {j}u, u);\n")).collect(), setup: tile(dn_cut, &format!("{}u", c.d / e)),
            row_at: "order[tile.z + min(#u, n - 1u)] * (FF / 4u)".into(), post: (0..e).map(|j| format!("out[order[tile.z + #u] * D + g * {e}u + {j}u] = s{j}; ")).collect() });
        // many rows of one expert on the matrix units: workgroups (outputs, tile)
        let wide = self.tune.units.map(|u| {
            let (b, l) = (u.block, u.block.threads());
            let (no, exact) = (b.all_outs(), |f: Fmt| matches!(f, Fmt::Q2 | Fmt::F16 | Fmt::Bf16));
            let more = "@group(0) @binding(8) var<uniform> G: vec4<u32>;\n";
            let setup = |each: usize| format!("let tile = tiles[min(G.x * K, G.x * K / 8u + NE) + wg.y]; let n = tile.y; let e = tile.x; let g0 = wg.x * {}u; if (n == 0u) {{ return; }}", no / each);
            // (`A`, `B` and `C` are what the units call their factors and sums). A lane unpacks one matrix's weights, so that the lanes of a subgroup do the same thing
            let glu = coop(&format!("{h}{}{gather}{more}{}", x_out("[T][D4]", "[T K][FF]"), named("P", "Q", 4)), &Coop { nu: c.d / 32, b, each: 2, threads: "FF".into(), exact: exact(gate.fmt) && exact(up.fmt),
                items: (0..no.div_ceil(l)).flat_map(|n| [("P", 0), ("Q", 1)].map(|(of, j)| { let i = format!("(t + {}u - {}u)", n * l, j * no / 2);
                    Item { live: format!("t + {}u >= {}u && {i} < {}u", n * l, j * no / 2, no / 2), slot: format!("(2u * {i} + {j}u)"), of, row: format!("(e * FF + min(g0 + {i}, FF - 1u))") } })).collect(),
                setup: setup(2), row_at: "(order[tile.z + #u] / K) * D4".into(), post: "out[order[tile.z + #u] * FF + g] = xsilu(s0) * s1;".into() });
            let down = coop(&format!("{h}{}{gather}{more}{W8}{}", x_out("[T K][FF / 4]", "[T K][D]"), decoder(down.fmt, "P", 4, c.ff / 32, "0u")), &Coop { nu: c.ff / 32, b, each: 4, threads: "D4".into(), exact: exact(down.fmt),
                items: (0..no.div_ceil(l)).map(|n| { let i = format!("(t + {}u)", n * l); Item { live: format!("{i} < NO"), slot: i.clone(), of: "P", row: format!("(e * D + min(4u * g0 + {i}, D - 1u))") } }).collect(),
                setup: setup(4), row_at: "order[tile.z + #u] * (FF / 4u)".into(), post: "let to = order[tile.z + #u] * D + 4u * g; out[to] = s0; out[to + 1u] = s1; out[to + 2u] = s2; out[to + 3u] = s3;".into() });
            [glu, down]
        });
        let bind = |k: std::sync::Arc<Kernel>, first: [&Buffer; 4], w: &[&Mat]| {
            let v = first.into_iter().map(whole).chain(w.iter().flat_map(|m| m.bufs.iter().map(Part::bound)));
            let bg = k.bind_at(ctx, v.enumerate().map(|(i, b)| (i as u32, b)).collect());
            (k, bg)
        };
        debug_assert_eq!(nb, up.bufs.len());
        let bind_wide = |k: std::sync::Arc<Kernel>, first: [&Buffer; 4], w: &[&Mat]| {
            let mut v: Vec<(u32, wgpu::BufferBinding)> = first.into_iter().map(whole).chain(w.iter().flat_map(|m| m.bufs.iter().map(Part::bound))).enumerate().map(|(i, b)| (i as u32, b)).collect();
            v.push((8, whole(b.rows)));
            let bg = k.bind_at(ctx, v);
            (k, bg)
        };
        let mut src = vec![("q4x.exp_glu", glu_few), ("q4x.exp_down", down_few), ("q4x.exp_glu/8", glu_many), ("q4x.exp_down/8", down_many)];
        if let Some([g, d]) = wide { src.extend([("q4x.exp_glu/w", g), ("q4x.exp_down/w", d)]); }
        let mut k = self.pipes.all(ctx, src).into_iter();
        let mut two = || k.next().zip(k.next()).map(|(a, b)| [a, b]);
        let (Some([fg, fd]), Some([mg, md]), wk) = (two(), two(), two()) else { unreachable!("four kernels or six") };
        Ok(Experts {
            wide: wk.map(|[g, d]| [bind_wide(g, [b.x, b.act, b.order, b.tiles], &[gate, up]), bind_wide(d, [b.act, b.each, b.order, b.tiles], &[down])]),
            few: [bind(fg, [b.x, b.act, b.selw, b.rows], &[gate, up]), bind(fd, [b.act, b.out, b.selw, b.rows], &[down])],
            many: [bind(mg, [b.x, b.act, b.order, b.tiles], &[gate, up]), bind(md, [b.act, b.each, b.order, b.tiles], &[down])],
        })
    }
    /// The most groups of 8 rows of one expert that `t` rows can make.
    pub fn tiles(&self, t: usize) -> usize { let n = t * self.dims.n_used; n.min(n / 8 + self.dims.n_expert) }
    /// Rows from which the experts are computed for rows gathered by expert ([`Self::experts_many`]).
    pub const GROUP_FROM: usize = 12;
    /// Routed sum into `out`, few rows.
    pub fn experts_few(&self, ctx: &Context, e: &Experts, t: usize) {
        let c = &self.dims;
        e.few[0].0.go(ctx, &e.few[0].1, ((c.ff / 2).div_ceil(64 / cut(c.ff, c.d / 32).lanes), c.n_used, t));
        e.few[1].0.go(ctx, &e.few[1].1, (c.d / 4, t, 1));
    }
    /// Every pick's output into `each`, after [`Kernels::group`]; [`Kernels::sum`] weighs them.
    pub fn experts_many(&self, ctx: &Context, e: &Experts, t: usize) {
        let wide = e.wide.as_ref().zip(self.tune.units).filter(|(_, u)| t >= u.from);
        for (i, wide_out) in [self.dims.ff * 2, self.dims.d].into_iter().enumerate() { // the second kernels wait for both of the first
            if let Some((w, u)) = wide { w[i].0.go(ctx, &w[i].1, (wide_out.div_ceil(u.block.all_outs()), t * self.dims.n_used / WIDE_MIN, 1)); }
            self.tiled(ctx, e, i, self.tiles(t));
        }
    }
    /// As [`Self::experts_many`], for the first `n` groups of 8 picks and none for the matrix units.
    pub fn experts_tiled(&self, ctx: &Context, e: &Experts, n: usize) { for i in 0..2 { self.tiled(ctx, e, i, n); } }
    fn tiled(&self, ctx: &Context, e: &Experts, i: usize, n: usize) {
        let (c, l) = (&self.dims, self.tune.experts);
        let (threads, cols) = [(c.ff / (l.each / 2).max(1), c.d), (c.d / l.each, c.ff)][i];
        let rows = [c.ff, c.d][i];
        e.many[i].0.go(ctx, &e.many[i].1, (threads.div_ceil(64 / many_lanes(cut(rows, cols / 32), l.share)), n, 1));
    }
}

/// `red[t]`, one value a lane of 128, added up into `all` in every lane.
const REDUCE_128: &str = "workgroupBarrier(); if (t < 8u) { var m = red[t]; for (var j = t + 8u; j < 128u; j = j + 8u) { m = m + red[j]; } r8[t] = m; } workgroupBarrier();
    var all = r8[0]; for (var j = 1u; j < 8u; j = j + 1u) { all = all + r8[j]; }";

// The residual streams take a block's output and are normed for the next one, each stream by itself: a workgroup per
// (stream, row).
const COMB: &str = r#"
@group(0) @binding(0) var<storage,read_write> x: array<vec4<f32>>;    // [T][HC][D4]
@group(0) @binding(1) var<storage,read_write> xn: array<vec4<f32>>;   // [T][HC][D4]
@group(0) @binding(2) var<storage,read>       wn: array<vec4<f32>>;   // [HC][D4]
__BINDS__
var<workgroup> red: array<f32, 128>;
var<workgroup> r8: array<f32, 8>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let s = wg.x; let row = wg.y; let b = (row * HC + s) * D4;
    let w = __W__;
    var m = 0.0;
    for (var i = t; i < D4; i = i + 128u) { let v = __NEW__; x[b + i] = v; m = m + dot(v, v); }
    red[t] = m;
    workgroupBarrier();
    if (t < 8u) { var a = red[t]; for (var j = t + 8u; j < 128u; j = j + 8u) { a = a + red[j]; } r8[t] = a; }
    workgroupBarrier();
    var all = r8[0]; for (var j = 1u; j < 8u; j = j + 1u) { all = all + r8[j]; }
    let inv = 1.0 / sqrt(all / f32(D) + eps());
    for (var i = t; i < D4; i = i + 128u) { xn[b + i] = x[b + i] * inv * wn[s * D4 + i]; }
    /*KEEP*/
}
"#;

// The delta net's q, k, v: a causal convolution over the sequence's rows, silu, and q and k brought to length one per
// head. A workgroup per (head, row), the heads counted q, k, v.
const GDN_IN: &str = r#"
@group(0) @binding(0) var<storage,read>       pj: array<vec4<f32>>;    // [T][PJ4]: q k v | z | beta alpha
@group(0) @binding(1) var<storage,read>       C: array<vec4<f32>>;     // [NC][QO4], oldest tap first
@group(0) @binding(2) var<storage,read>       old: array<vec4<f32>>;   // [NC1][QO4]
@group(0) @binding(3) var<storage,read_write> fresh: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> qkv: array<vec4<f32>>;   // [T][QO4]
@group(0) @binding(5) var<uniform>            step: Step;
var<workgroup> red: array<f32, 32>;
fn past(j: u32, c: u32) -> vec4<f32> { if (j < NC1) { return old[j * QO4 + c]; } return pj[(step.r0 + j - NC1) * PJ4 + c]; }
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let c = wg.x * 32u + t;
    var a = vec4<f32>(0.0);
    for (var k = 0u; k < NC; k = k + 1u) { a = a + C[k * QO4 + c] * past(wg.y + k, c); }
    let v = a * xsig4(a);
    red[t] = dot(v, v);
    workgroupBarrier();
    var k = 1.0;
    if (wg.x < 2u * NK) {
        var s = red[0]; for (var j = 1u; j < 32u; j = j + 1u) { s = s + red[j]; }
        k = 1.0 / max(sqrt(s), eps());
        if (wg.x < NK) { k = k * __QS__; }
    }
    qkv[(step.r0 + wg.y) * QO4 + c] = v * k;
    if (wg.y == 0u) { for (var h = 0u; h < NC1; h = h + 1u) { fresh[h * QO4 + c] = past(step.n + h, c); } }
}
"#;

/// The recurrence. Per value head a state `S [128][128]`: `S = S g; dl = (v - S k) b; S = S + k dl; out = S q`, here with
/// both products of the state taken before its update (`S' q = g S q + dl (k . q)`), so a row of the state is read once
/// and written once a token. One workgroup per head, a lane per column of `v`, its state row in registers. The norm
/// and the gate that follow are done here.
fn delta_source() -> String {
    let each = |f: &dyn Fn(usize) -> String| (0..32).map(f).collect::<String>();
    DELTA.replace("__LOAD__", &each(&|i| format!("var s{i} = S[sb + {i}u]; ")))
        .replace("__READ__", &each(&|i| format!("let k{i} = qkv[kb + {i}u]; let q{i} = qkv[qb + {i}u]; sk = sk + dot(s{i}, k{i}); sq = sq + dot(s{i}, q{i}); kq = kq + dot(k{i}, q{i});\n")))
        .replace("__STEP__", &each(&|i| format!("s{i} = s{i} * g + k{i} * dl; ")))
        .replace("__STORE__", &each(&|i| format!("S[sb + {i}u] = s{i}; "))).replace("__REDUCE__", REDUCE_128)
}
const DELTA: &str = r#"
@group(0) @binding(0) var<storage,read>       pj: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read>       qkv: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read>       A: array<f32>;            // time-step bias [NV], decay rate [NV], norm [128]
@group(0) @binding(3) var<storage,read_write> S: array<vec4<f32>>;      // [NV][128][32]
@group(0) @binding(4) var<storage,read_write> out: array<f32>;          // [T][NV][128]
@group(0) @binding(5) var<uniform>            step: Step;
var<workgroup> red: array<f32, 128>;
var<workgroup> r8: array<f32, 8>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let hv = wg.x; let hk = hv % NK; let sb = (hv * 128u + t) * 32u;
    __LOAD__
    for (var r = 0u; r < step.n; r = r + 1u) {
        let row = step.r0 + r; let pb = row * PJ4 + QO4;
        let br = pj[pb + NV * 32u + (hv >> 2u)][hv & 3u];
        let ar = pj[pb + NV * 32u + ((NV + hv) >> 2u)][(NV + hv) & 3u] + A[hv];
        let g = xexp(A[NV + hv] * (max(ar, 0.0) + log(1.0 + xexp(-abs(ar)))));
        let qb = row * QO4 + hk * 32u; let kb = qb + NK * 32u;
        var sk = 0.0; var sq = 0.0; var kq = 0.0;
        __READ__
        let dl = (qkv[row * QO4 + (2u * NK + hv) * 32u + (t >> 2u)][t & 3u] - g * sk) * xsig(br);
        __STEP__
        let o = g * sq + dl * kq;
        red[t] = o * o;
        __REDUCE__
        out[(row * NV + hv) * 128u + t] = o * (1.0 / sqrt(all / 128.0 + eps())) * A[2u * NV + t] * xsig(pj[pb + hv * 32u + (t >> 2u)][t & 3u]);
    }
    __STORE__
}
"#;

// Attention's keys, normed and rotated, and its values, into the sequence's cells. A workgroup per (head, row).
const KV: &str = r#"
@group(0) @binding(0) var<storage,read>       pj: array<vec4<f32>>;   // [T][PJ4]: [q | gate] per head | k | v
@group(0) @binding(1) var<storage,read>       wn: array<vec4<f32>>;   // [2][H4]: q's norm weights, k's
@group(0) @binding(2) var<storage,read>       cs: array<vec4<f32>>;   // [T][2][R8]: cosines, sines
@group(0) @binding(3) var<storage,read_write> kc: array<vec4<f32>>;   // [cells][NKV][H4]
@group(0) @binding(4) var<storage,read_write> vc: array<vec4<f32>>;
@group(0) @binding(5) var<uniform>            step: Step;
var<workgroup> ks: array<vec4<f32>, H4>;
var<workgroup> red: array<f32, H4>;
@compute @workgroup_size(H4)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let row = step.r0 + wg.y; let c = wg.x * H4 + t;
    let k = pj[row * PJ4 + KO4 + c];
    red[t] = dot(k, k);
    workgroupBarrier();
    var s = red[0]; for (var j = 1u; j < H4; j = j + 1u) { s = s + red[j]; }
    ks[t] = k * (1.0 / sqrt(s / f32(HDM) + eps())) * wn[H4 + t];
    workgroupBarrier();
    var v = ks[t]; let cb = row * 2u * R8;
    if (t < R8) { v = ks[t] * cs[cb + t] - ks[t + R8] * cs[cb + R8 + t]; }
    else if (t < 2u * R8) { v = ks[t] * cs[cb + t - R8] + ks[t - R8] * cs[cb + t]; }
    let at = (step.pos0 + wg.y) * NKV * H4 + c;
    kc[at] = v;
    vc[at] = pj[row * PJ4 + VO4 + c];
}
"#;

// How many cells the query at `pos` reaches, and the size and number of its shares.
const ATT_COUNT: &str = r#"
    let cnt = pos + 1u;
    var size = 128u;
    for (var k = 0u; k < 24u; k = k + 1u) { if (size * 16u < cnt) { size = size * 2u; } }
    let shares = (cnt + size - 1u) / size;
"#;

// softmax(q . k / sqrt(width)) over the cells up to the query's own, V summed with it, times the sigmoid gate. One
// workgroup per (head, row, share of the cells); a share's softmax is taken against its own maximum and left in `part` as
// (maximum, sum, weighted V) for `ATT_JOIN`; a query of one share is finished here. With the selector on, a cell counts
// only if its block was kept or it is in the query's own incomplete block.
const ATT: &str = r#"
@group(0) @binding(0) var<storage,read>       pj: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read>       wn: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read>       cs: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read>       kc: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read>       vc: array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> out: array<vec4<f32>>;  // [T][NH][H4]
@group(0) @binding(6) var<storage,read_write> part: array<vec4<f32>>; // [T][NH][16][1 + H4]
@group(0) @binding(7) var<storage,read>       kept: array<u32>;       // [n][words]
@group(0) @binding(8) var<uniform>            step: Step;
const L = 128u; const PART = L / H4;
var<workgroup> qn: array<vec4<f32>, H4>;
var<workgroup> qs: array<vec4<f32>, H4>;
var<workgroup> sc: array<f32, 2048>;
var<workgroup> red: array<f32, 128>;
var<workgroup> r16: array<f32, 16>;
var<workgroup> av: array<vec4<f32>, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let h = wg.x; let row = step.r0 + wg.y; let pos = step.pos0 + wg.y;
__COUNT__
    if (wg.z >= shares) { return; }
    let pb = row * PJ4 + h * 2u * H4; let cb = row * 2u * R8;
    if (t < H4) { qn[t] = pj[pb + t]; }
    workgroupBarrier();
    var nq = dot(qn[0], qn[0]); for (var i = 1u; i < H4; i = i + 1u) { nq = nq + dot(qn[i], qn[i]); }
    let kq = 1.0 / sqrt(nq / f32(HDM) + eps());
    if (t < H4) {
        var v = qn[t] * kq * wn[t];
        if (t < R8) { v = v * cs[cb + t] - (qn[t + R8] * kq * wn[t + R8]) * cs[cb + R8 + t]; }
        else if (t < 2u * R8) { v = v * cs[cb + t - R8] + (qn[t - R8] * kq * wn[t - R8]) * cs[cb + t]; }
        qs[t] = v * __AS__;
    }
    let ko = (h / (NH / NKV)) * H4; let c = t % H4; let sh = t / H4;
    let k1 = min(cnt, (wg.z + 1u) * size); let own = (cnt / KP) * KP;
    workgroupBarrier();
    var m_run = -3.4e38; var l_run = 0.0; var acc = vec4<f32>(0.0);
    for (var c0 = wg.z * size; c0 < k1; c0 = c0 + 2048u) {
        let clen = min(2048u, k1 - c0);
        var cm = -3.4e38;
        for (var i = t; i < clen; i = i + L) {
            let p = c0 + i;
            if (step.sel != 0u && p < own && ((kept[wg.y * step.sw + p / KP / 32u] >> ((p / KP) & 31u)) & 1u) == 0u) { sc[i] = -3.4e38; continue; }
            let kb = p * NKV * H4 + ko;
            var s = 0.0;
            for (var e = 0u; e < H4; e = e + 1u) { s = s + dot(kc[kb + e], qs[e]); }
            sc[i] = s; cm = max(cm, s);
        }
        red[t] = cm;
        workgroupBarrier();
        if (t < 16u) { var m = red[t]; for (var j = t + 16u; j < L; j = j + 16u) { m = max(m, red[j]); } r16[t] = m; }
        workgroupBarrier();
        var m_new = m_run;
        for (var j = 0u; j < 16u; j = j + 1u) { m_new = max(m_new, r16[j]); }
        let corr = xexp(m_run - m_new);
        var ls = 0.0;
        for (var i = t; i < clen; i = i + L) { var e = 0.0; if (sc[i] > -3.3e38) { e = xexp(sc[i] - m_new); } sc[i] = e; ls = ls + e; }
        red[t] = ls;
        workgroupBarrier();
        if (t < 16u) { var m = red[t]; for (var j = t + 16u; j < L; j = j + 16u) { m = m + red[j]; } r16[t] = m; }
        workgroupBarrier();
        ls = 0.0;
        for (var j = 0u; j < 16u; j = j + 1u) { ls = ls + r16[j]; }
        l_run = l_run * corr + ls;
        var a = vec4<f32>(0.0);
        for (var i = sh; i < clen; i = i + PART) { let w = sc[i]; if (w != 0.0) { a = a + w * vc[(c0 + i) * NKV * H4 + ko + c]; } }
        acc = acc * corr + a;
        m_run = m_new;
        workgroupBarrier();
    }
    av[t] = acc;
    workgroupBarrier();
    if (t < H4) {
        var o = av[t];
        for (var j = t + H4; j < L; j = j + H4) { o = o + av[j]; }
        if (shares == 1u) { out[(row * NH + h) * H4 + t] = o * (1.0 / l_run) * xsig4(pj[pb + H4 + t]); }
        else {
            let at = ((row * NH + h) * 16u + wg.z) * (1u + H4);
            part[at + 1u + t] = o;
            if (t == 0u) { part[at] = vec4<f32>(m_run, l_run, 0.0, 0.0); }
        }
    }
}
"#;

// The shares of a query: one workgroup per (head, row).
const ATT_JOIN: &str = r#"
@group(0) @binding(0) var<storage,read>       pj: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read>       part: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> out: array<vec4<f32>>;
@group(0) @binding(3) var<uniform>            step: Step;
@compute @workgroup_size(H4)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let h = wg.x; let row = step.r0 + wg.y; let pos = step.pos0 + wg.y;
__COUNT__
    if (shares == 1u) { return; }
    let at = (row * NH + h) * 16u * (1u + H4);
    var m = part[at].x;
    for (var s = 1u; s < shares; s = s + 1u) { m = max(m, part[at + s * (1u + H4)].x); }
    var l = 0.0; var o = vec4<f32>(0.0);
    for (var s = 0u; s < shares; s = s + 1u) {
        let ml = part[at + s * (1u + H4)];
        let k = xexp(ml.x - m);
        l = l + ml.y * k;
        o = o + part[at + s * (1u + H4) + 1u + t] * k;
    }
    out[(row * NH + h) * H4 + t] = o * (1.0 / l) * xsig4(pj[row * PJ4 + (h * 2u + 1u) * H4 + t]);
}
"#;

// The selector's raw keys into the sequence's cells: a workgroup per row.
const SEL_KEYS: &str = r#"
@group(0) @binding(0) var<storage,read>       ik: array<vec4<f32>>;    // [T][32]
@group(0) @binding(1) var<storage,read_write> raw: array<vec4<f32>>;   // [cells][32]
@group(0) @binding(2) var<uniform>            step: Step;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    raw[(step.pos0 + wg.x) * 32u + lid.x] = ik[(step.r0 + wg.x) * 32u + lid.x];
}
"#;
// The key of every block the new cells complete: the mean of its cells' raw keys, normed, rotated to its first cell.
const SEL_POOL: &str = r#"
@group(0) @binding(0) var<storage,read>       raw: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read_write> pooled: array<vec4<f32>>; // [blocks][32]
@group(0) @binding(2) var<storage,read>       wn: array<vec4<f32>>;     // [2][32]: the queries' norm weights, the keys'
@group(0) @binding(3) var<storage,read>       cs: array<vec4<f32>>;     // [new blocks][2][R8]
@group(0) @binding(4) var<uniform>            step: Step;
var<workgroup> ks: array<vec4<f32>, 32>;
var<workgroup> red: array<f32, 32>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let p = step.block0 + wg.x;
    var k = raw[p * KP * 32u + t];
    for (var m = 1u; m < KP; m = m + 1u) { k = k + raw[(p * KP + m) * 32u + t]; }
    k = k * (1.0 / f32(KP));
    red[t] = dot(k, k);
    workgroupBarrier();
    var s = red[0]; for (var j = 1u; j < 32u; j = j + 1u) { s = s + red[j]; }
    ks[t] = k * (1.0 / sqrt(s / 128.0 + eps())) * wn[32u + t];
    workgroupBarrier();
    var v = ks[t]; let cb = (step.r0 + wg.x) * 2u * R8;
    if (t < R8) { v = ks[t] * cs[cb + t] - ks[t + R8] * cs[cb + R8 + t]; }
    else if (t < 2u * R8) { v = ks[t] * cs[cb + t - R8] + ks[t - R8] * cs[cb + t]; }
    pooled[p * 32u + t] = v;
}
"#;
// The blocks a query attends to: `sum over heads of relu(q . key) / sqrt(width)`, the KEEP best of the complete blocks at
// or before it, ties going to the earlier block. The KEEP-th best score is found bit by bit (scores are not negative, so
// their bits order as they do), then every block above it is kept and the first few equal to it. One workgroup a row.
const SELECT: &str = r#"
@group(0) @binding(0) var<storage,read>       iq: array<vec4<f32>>;     // [T][NI][32]
@group(0) @binding(1) var<storage,read>       wn: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read>       cs: array<vec4<f32>>;     // [T][2][R8]
@group(0) @binding(3) var<storage,read>       pooled: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> score: array<u32>;        // [n][step.sp]
@group(0) @binding(5) var<storage,read_write> kept: array<u32>;         // [n][step.sw]
@group(0) @binding(6) var<storage,read_write> ties: array<atomic<u32>>;
@group(0) @binding(7) var<uniform>            step: Step;
var<workgroup> qn: array<vec4<f32>, 128>;
var<workgroup> qs: array<vec4<f32>, 128>;
var<workgroup> cnt: array<vec2<u32>, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let row = step.r0 + wg.x; let nv = (step.pos0 + wg.x + 1u) / KP;
    let sb = wg.x * step.sp; let kb = wg.x * step.sw;
    qn[t] = iq[row * 128u + t];
    workgroupBarrier();
    let h0 = t & 96u; let e = t & 31u; let cb = row * 2u * R8;
    var nq = dot(qn[h0], qn[h0]); for (var i = 1u; i < 32u; i = i + 1u) { nq = nq + dot(qn[h0 + i], qn[h0 + i]); }
    let kq = 1.0 / sqrt(nq / 128.0 + eps());
    var v = qn[t] * kq * wn[e];
    if (e < R8) { v = v * cs[cb + e] - (qn[t + R8] * kq * wn[e + R8]) * cs[cb + R8 + e]; }
    else if (e < 2u * R8) { v = v * cs[cb + e - R8] + (qn[t - R8] * kq * wn[e - R8]) * cs[cb + e]; }
    qs[t] = v;
    workgroupBarrier();
    for (var p = t; p < nv; p = p + 128u) {
        var sc = 0.0;
        for (var h = 0u; h < NI; h = h + 1u) {
            var d = 0.0;
            for (var i = 0u; i < 32u; i = i + 1u) { d = d + dot(qs[h * 32u + i], pooled[p * 32u + i]); }
            if (d > 0.0) { sc = sc + d * __WS__; }
        }
        score[sb + p] = bitcast<u32>(sc);
    }
    storageBarrier();
    // lanes take the blocks in runs, whole words of `kept` each
    let run = ((nv + 31u) / 32u + 127u) / 128u * 32u; let p0 = t * run; let p1 = min(nv, p0 + run);
    var thr = 0u; let some = nv > KEEP;
    for (var b = 0u; b < 31u; b = b + 1u) {
        let bit = 1u << (30u - b);
        var n = 0u;
        for (var p = p0; p < p1; p = p + 1u) { if (score[sb + p] >= (thr | bit)) { n = n + 1u; } }
        cnt[t] = vec2<u32>(n, 0u);
        workgroupBarrier();
        var all = 0u; for (var j = 0u; j < 128u; j = j + 1u) { all = all + cnt[j].x; }
        if (all >= KEEP) { thr = thr | bit; }
        workgroupBarrier();
    }
    if (!some) { thr = 0u; }
    var c = vec2<u32>(0u);
    for (var p = p0; p < p1; p = p + 1u) { let s = score[sb + p]; if (s > thr) { c.x = c.x + 1u; } else if (s == thr) { c.y = c.y + 1u; } }
    cnt[t] = c;
    workgroupBarrier();
    var above = 0u; var before = 0u; var equal = 0u;
    for (var j = 0u; j < 128u; j = j + 1u) { above = above + cnt[j].x; if (j < t) { before = before + cnt[j].y; } equal = equal + cnt[j].y; }
    let room = select(nv, KEEP - min(above, KEEP), some);
    if (t == 0u && some && equal > room) { atomicAdd(&ties[0], 1u); }
    for (var w = p0 / 32u; w * 32u < p1; w = w + 1u) {
        var bits = 0u;
        for (var p = w * 32u; p < min(p1, w * 32u + 32u); p = p + 1u) {
            let s = score[sb + p];
            if (s > thr) { bits = bits | (1u << (p & 31u)); }
            else if (s == thr) { if (before < room) { bits = bits | (1u << (p & 31u)); } before = before + 1u; }
        }
        kept[kb + w] = bits;
    }
}
"#;

// The router's choice: the K best logits (ties to the lower id), softmax probabilities renormed over them (the reference
// clamps their sum at 2^-14, the smallest normal half float). `selw` is `[T][weights | ids]`. `P.x = 1` takes the experts
// from `forced` instead, except for a row whose first entry there is negative; the weights stay this router's.
const PICK: &str = r#"
@group(0) @binding(0) var<storage,read>       rt: array<f32>;      // [T][RT]
@group(0) @binding(1) var<storage,read_write> selw: array<f32>;    // [T][2 K]
@group(0) @binding(2) var<storage,read>       forced: array<f32>;  // [T][K]
@group(0) @binding(3) var<uniform>            P: vec4<u32>;
var<workgroup> lg: array<vec4<f32>, __NEN4__>;
var<workgroup> pr: array<f32, __NEN__>;
var<workgroup> part: array<f32, 16>;
var<workgroup> pick: array<u32, __KN__>;
@compute @workgroup_size(__NEN__)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let row = wg.x; let b = row * RT; let s = rt[b + t];
    if (t < NE / 4u) { let i = b + 4u * t; lg[t] = vec4<f32>(rt[i], rt[i + 1u], rt[i + 2u], rt[i + 3u]); }
    workgroupBarrier();
    // How many experts go before this one, four at a time.
    var before = vec4<u32>(0u); var m = vec4<f32>(s);
    for (var o = 0u; o < NE / 4u; o = o + 1u) {
        let v = lg[o]; let id = vec4<u32>(4u * o) + vec4<u32>(0u, 1u, 2u, 3u);
        before = before + select(vec4<u32>(0u), vec4<u32>(1u), (v > vec4<f32>(s)) | ((v == vec4<f32>(s)) & (id < vec4<u32>(t))));
        m = max(m, v);
    }
    let rank = before.x + before.y + before.z + before.w;
    if (rank < K) { pick[rank] = t; }
    pr[t] = xexp(s - max(max(m.x, m.y), max(m.z, m.w)));
    workgroupBarrier();
    if (t < 16u) { var a = 0.0; for (var o = t; o < NE; o = o + 16u) { a = a + pr[o]; } part[t] = a; }
    workgroupBarrier();
    if (t == 0u) {
        let force = P.x == 1u && forced[row * K] >= 0.0;
        var total = 0.0;
        for (var o = 0u; o < 16u; o = o + 1u) { total = total + part[o]; }
        var ids: array<u32, K>; var sum = 0.0;
        for (var i = 0u; i < K; i = i + 1u) {
            ids[i] = pick[i];
            if (force) { ids[i] = u32(forced[row * K + i]); }
            sum = sum + pr[ids[i]] / total;
        }
        sum = max(sum, 0.00006103515625);
        for (var i = 0u; i < K; i = i + 1u) { selw[row * 2u * K + i] = pr[ids[i]] / total / sum; selw[row * 2u * K + K + i] = f32(ids[i]); }
    }
}
"#;

// The picks of a pass gathered by expert: `order` holds pick numbers (row * K + slot) sorted by expert, `tiles` (expert,
// how many picks, the first one's place in `order`) for up to 8 picks each, padded with empty ones. On a device whose
// matrix units are used (`WIDE` > 0) an expert's first picks go into tiles of WIDE while there are at least WMIN of them;
// those tiles come after the others and their padding.
const GROUP: &str = r#"
@group(0) @binding(0) var<storage,read>       selw: array<f32>;
@group(0) @binding(1) var<storage,read_write> order: array<u32>;           // [T K]
@group(0) @binding(2) var<storage,read_write> tiles: array<vec4<u32>>;
@group(0) @binding(3) var<uniform>            G: vec4<u32>;                // rows
const WIDE = __WIDE__u; const WMIN = __WMIN__u; const WFROM = __WFROM__u;
var<workgroup> cnt: array<u32, __NEN__>;
var<workgroup> ids: array<u32, __PICKS4__>;                               // the picks' experts, a byte each
fn id(i: u32) -> u32 { return u32(selw[(i / K) * 2u * K + K + i % K]); }
fn wide(c: u32) -> u32 { if (G.x < WFROM) { return 0u; } return c / max(WIDE, 1u) + u32(c % max(WIDE, 1u) >= WMIN); }
fn small(c: u32) -> u32 { return (c - min(c, wide(c) * WIDE) + 7u) / 8u; }
@compute @workgroup_size(__NEN__)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let e = lid.x; let n = G.x * K; let e4 = vec4<u32>(e);
    for (var w = e; w * 4u < n; w = w + NE) { ids[w] = id(4u * w) | (id(4u * w + 1u) << 8u) | (id(4u * w + 2u) << 16u) | (id(4u * w + 3u) << 24u); }
    workgroupBarrier();
    var c = 0u;
    for (var w = 0u; w * 4u < n; w = w + 1u) { let hit = vec4<u32>(unpack4xU8(ids[w]) == e4); c = c + hit.x + hit.y + hit.z + hit.w; }
    cnt[e] = c;
    workgroupBarrier();
    var first = 0u; var tile = 0u; var all = 0u; var big = 0u; var bigs = 0u;
    for (var o = 0u; o < NE; o = o + 1u) {
        let a = cnt[o];
        if (o < e) { first = first + a; tile = tile + small(a); big = big + wide(a); }
        all = all + small(a); bigs = bigs + wide(a);
    }
    var j = first;
    for (var w = 0u; w * 4u < n; w = w + 1u) {
        let hit = unpack4xU8(ids[w]) == e4;
        if (any(hit)) { for (var k = 0u; k < 4u; k = k + 1u) { if (hit[k]) { order[j] = 4u * w + k; j = j + 1u; } } }
    }
    let w = wide(c); let after = min(n, n / 8u + NE);
    for (var k = 0u; k < w; k = k + 1u) { tiles[after + big + k] = vec4<u32>(e, min(WIDE, c - k * WIDE), first + k * WIDE, 0u); }
    let past = min(c, w * WIDE);
    for (var k = 0u; past + k * 8u < c; k = k + 1u) { tiles[tile + k] = vec4<u32>(e, min(8u, c - past - k * 8u), first + past + k * 8u, 0u); }
    for (var i = all + e; i < after; i = i + NE) { tiles[i] = vec4<u32>(0u); }
    if (WIDE > 0u && G.x >= WFROM) { for (var i = bigs + e; i < n / max(WMIN, 1u); i = i + NE) { tiles[after + i] = vec4<u32>(0u); } }
}
"#;

const SUM: &str = r#"
@group(0) @binding(0) var<storage,read>       each: array<vec4<f32>>;   // [T K][D4]
@group(0) @binding(1) var<storage,read>       selw: array<f32>;
@group(0) @binding(2) var<storage,read_write> out: array<vec4<f32>>;    // [T][D4]
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let o = wg.x * 64u + lid.x;
    if (o >= D4) { return; }
    var total = vec4<f32>(0.0);
    for (var s = 0u; s < K; s = s + 1u) { total = total + selw[wg.y * 2u * K + s] * each[(wg.y * K + s) * D4 + o]; }
    out[wg.y * D4 + o] = total;
}
"#;

// down of the picked experts and their weighted sum. A workgroup per (four outputs, row): a lane is one slot's run of
// shares, a slot's runs are added in order, then the slots.
const DOWN_FEW: &str = r#"
const RUNS = __RUNS__;
var<workgroup> red: array<vec4<f32>, 64>;
var<workgroup> slots: array<vec4<f32>, 8>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let slot = t / RUNS; let q = t % RUNS; let row = wg.y; let sb = row * 2u * K;
    var a = vec4<f32>(0.0);
    if (slot < K && row < G.x) {
        let e = u32(selw[sb + K + slot]); let xb = (row * K + slot) * (FF / 4u);
        for (var u = q * __UNITS__; u < q * __UNITS__ + __UNITS__; u = u + 1u) { let xu = xb + u * 8u; __LOADS__
__DOTS__ }
    }
    red[t] = a;
    workgroupBarrier();
    if (t < K) { var s = red[t * RUNS]; for (var j = 1u; j < RUNS; j = j + 1u) { s = s + red[t * RUNS + j]; } slots[t] = s; }
    workgroupBarrier();
    if (t < 4u && row < G.x) { var total = 0.0; for (var s = 0u; s < K; s = s + 1u) { total = total + selw[sb + s] * slots[s][t]; } out[row * D + 4u * wg.x + t] = total; }
}
"#;

// The n-gram embedding's gate, one a stream: how the normed key and the normed stream agree. Then its value, gated and
// normed for the convolution. A workgroup per (stream, row).
const PLE_GATE: &str = r#"
@group(0) @binding(0) var<storage,read>       pk: array<vec4<f32>>;   // [T][HC D4 | D4]: key, value
@group(0) @binding(1) var<storage,read>       x: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read>       W: array<vec4<f32>>;    // [3][HC][D4]: norm weights of key, query, convolution input
@group(0) @binding(3) var<storage,read_write> pg: array<f32>;         // [T][HC]
@group(0) @binding(4) var<storage,read_write> pn: array<vec4<f32>>;   // [T][HC][D4]
var<workgroup> red: array<vec4<f32>, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x; let s = wg.x; let row = wg.y; let pb = row * (WD4 + D4); let b = (row * HC + s) * D4;
    var a = vec4<f32>(0.0);
    for (var i = t; i < D4; i = i + 128u) {
        let c = s * D4 + i; let k = pk[pb + c]; let q = x[b + i]; let v = pk[pb + WD4 + i];
        a = a + vec4<f32>(dot(k, k), dot(q, q), dot(k * W[c], q * W[WD4 + c]), dot(v, v));
    }
    red[t] = a;
    workgroupBarrier();
    if (t < 8u) { var m = red[t]; for (var j = t + 8u; j < 128u; j = j + 8u) { m = m + red[j]; } red[t] = m; }
    workgroupBarrier();
    var all = red[0]; for (var j = 1u; j < 8u; j = j + 1u) { all = all + red[j]; }
    let ik = 1.0 / sqrt(all.x / f32(D) + eps()); let iq = 1.0 / sqrt(all.y / f32(D) + eps());
    let dt = all.z * ik * iq * __SD__;
    let g = xsig(sign(dt) * sqrt(max(abs(dt), 1e-6)));
    let inv = 1.0 / sqrt(all.w * g * g / f32(D) + eps());
    if (t == 0u) { pg[row * HC + s] = g; }
    for (var i = t; i < D4; i = i + 128u) { pn[b + i] = pk[pb + WD4 + i] * g * inv * W[2u * WD4 + s * D4 + i]; }
}
"#;
// The gated value and `silu` of a dilated causal convolution over the normed ones, for `COMB`.
const PLE_ADD_BINDS: &str = r#"
@group(0) @binding(3) var<storage,read>       pk: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read>       pg: array<f32>;
@group(0) @binding(5) var<storage,read>       pn: array<vec4<f32>>;
@group(0) @binding(6) var<storage,read>       C: array<vec4<f32>>;     // [taps][HC D4], oldest first
@group(0) @binding(7) var<storage,read>       old: array<vec4<f32>>;   // [__HIST__][HC D4]
@group(0) @binding(8) var<storage,read_write> fresh: array<vec4<f32>>;
@group(0) @binding(9) var<uniform>            step: Step;
const PK4 = WD4 + D4;
fn ple_past(j: u32, c: u32) -> vec4<f32> { if (j < __HIST__u) { return old[j * WD4 + c]; } return pn[(step.r0 + j - __HIST__u) * WD4 + c]; }
fn ple_conv(r: u32, c: u32) -> vec4<f32> {
    var a = vec4<f32>(0.0);
    for (var k = 0u; k < __TAPS__u; k = k + 1u) { a = a + C[k * WD4 + c] * ple_past(r + k * __DIL__u, c); }
    return a * xsig4(a);
}
fn ple_keep(c: u32) { for (var i = c; i < (c / D4) * D4 + D4; i = i + 128u) { for (var j = 0u; j < __HIST__u; j = j + 1u) { fresh[j * WD4 + i] = ple_past(step.n + j, i); } } }
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    /// Qwen4-35B-A3B's shape.
    fn a3b() -> Dims {
        Dims { rows: 512, d: 2048, hc: 4, rank: 256, n_head: 16, n_head_kv: 2, head_dim: 256, n_rot: 64, nk: 16, nv: 32, dh: 128, conv: 4,
               n_expert: 256, n_used: 8, ff: 512, shared_ff: 512, idx_heads: 4, idx_dim: 128, kpool: 4, keep: 512, ple_taps: 4, ple_dil: 3, eps: 1e-6 }
    }

    #[test]
    fn the_iq4_levels_are_exact() {
        let want = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
        for (n, w) in want.iter().enumerate() {
            let t = n as f32 * 0.133_333_33 - 1.0;
            let v = (((4.191_497_3_f32 * t + 34.154_34) * t - 7.071_298_6) * t + 85.734_72) * t - 4.274_739_7;
            // a unit in the last place either way must not matter
            assert!((v - *w as f32).abs() < 0.48, "level {n}: {v}");
        }
    }

    #[test]
    fn every_kernel_validates_without_a_gpu() {
        let d = a3b();
        d.check().unwrap();
        let mut all: Vec<(String, String)> = Kernels::sources(&d, None).into_iter().map(|(l, s)| (l.to_string(), s)).collect();
        for fmt in [Fmt::F32, Fmt::Bf16, Fmt::F16, Fmt::Q8, Fmt::Q6K, Fmt::Q4K, Fmt::Q5K, Fmt::Iq4Xs] {
            for (rows, cols) in [(12352, 2048), (260, 8192), (2048, 512), (248320, 2048), (8192, 256)] {
                for form in [Form::Few, Form::Many] { for each in [1, 2, 4] { for share in [false, true] { all.push((format!("{fmt:?} {rows} x {cols} {form:?} {each} {share}"), mul_source(fmt, rows, cols, &Shape { share, ..Shape::plain(cols, rows, each) }, form))); } } }
            }
        }
        // The matrix units take the devices' own extensions, which every one of these kernels asks for by name.
        for fmt in [Fmt::F32, Fmt::Bf16, Fmt::Q8, Fmt::Q6K, Fmt::Q4KSplit, Fmt::Q5K, Fmt::Q5KSplit, Fmt::Q2, Fmt::Iq4Xs] {
            for each in [1, 2, 4] { all.push((format!("{fmt:?} on units, {each}"), mul_source(fmt, 260, 2048, &Shape::plain(2048, 260, each), Form::Coop(Block { rows: 4, outs: 2, down: 2, across: 4, lanes: 32 })))); }
        }
        // The two shapes that stopped a Thor's channel, and the one in use.
        assert_eq!([(1, 1, 16), (4, 4, 2), (2, 2, 4)].map(|(outs, down, across)| Block { rows: if outs == 4 { 2 } else { 4 }, outs, down, across, lanes: 32 }.memory() >> 10), [56, 64, 48]);
        for (label, src) in all {
            let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
            // What a workgroup shares, of the 16 KB every device has, or of what the matrix units' shape says.
            let shared: u32 = module.global_variables.iter().filter(|(_, v)| v.space == naga::AddressSpace::WorkGroup).map(|(_, v)| module.types[v.ty].inner.size(module.to_ctx())).sum();
            let most = if label.contains("on units") { Block { rows: 4, outs: 2, down: 2, across: 4, lanes: 32 }.memory() } else { 16 << 10 };
            assert!(shared as usize <= most, "{label}: {shared} bytes of workgroup memory, {most} allowed");
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
            // A binding the kernel never reads is dropped from the derived layout, and the bind group would
            // then not match it.
            let entry = info.get_entry_point(0);
            for (h, v) in module.global_variables.iter().filter(|(_, v)| v.binding.is_some()) {
                assert!(!entry[h].is_empty(), "{label}: binding {:?} is never used", v.name);
            }
        }
    }

    /// The matrix units take half-precision factors; two halves of each make the sums as good as the other forms'. With one
    /// half they are off by 2e-4.
    #[test]
    fn the_matrix_units_give_the_same_sums() {
        let Ok(ctx) = pollster::block_on(Context::new()).map(std::sync::Arc::new) else { return };
        if Tune::of(&ctx).units.is_none() { eprintln!("skipped: no matrix units used on {}", ctx.adapter_name); return; }
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 40) as u32 };
        let (rows, cols, first, t) = (260, 512, 3, 150);
        let pipes = Pipes::default();
        for ty in [0u32, 1, 8, 12, 13, 14, 23, 30, 42] {
            let (bv, bb) = match ty { 0 => (1, 4), 1 | 30 => (1, 2), _ => QMatrix::block_bytes(ty).unwrap() };
            let mut bytes: Vec<u8> = (0..rows * cols / bv * bb).map(|_| (rnd() >> 8) as u8).collect();
            // scales near 2^-9, no powers of two; floats below 0.1
            let mut small = |b: &mut [u8]| b.copy_from_slice(&(0x1c00u16 + (rnd() & 0x3ff) as u16).to_le_bytes());
            for b in bytes.chunks_exact_mut(bb) { match ty {
                0 => { let v = (b[0] as f32 - 127.3) * 7.1e-4; b.copy_from_slice(&v.to_le_bytes()) }
                30 => { let v = ((b[0] as f32 - 127.3) * 7.1e-4).to_bits() >> 16; b.copy_from_slice(&(v as u16).to_le_bytes()) }
                1 => { small(b); }
                12 | 13 => { small(&mut b[..2]); small(&mut b[2..4]); }
                14 => small(&mut b[208..210]),
                42 => { small(&mut b[..2]); for c in &mut b[2..] { let h = *c & 0x55; *c = h | (!(h << 1) & *c & 0xaa); } }
                _ => small(&mut b[..2]),
            } }
            let w = match Fmt::of_file(ty) { Some(_) => Mat::from_file_bytes(&ctx, &bytes, ty, rows, cols), None => QMatrix::from_bytes(&ctx, &bytes, ty, rows, cols).ok().as_ref().and_then(Mat::of) }.expect("a format of these kernels");
            // the first rows are not part of it, and one row is a thousand times the others
            let x: Vec<f32> = (0..(first + t) * cols).map(|i| (rnd() as f32 / (1u32 << 23) as f32 - 1.0) * if i / cols == first + 70 { 1000.0 } else { 1.0 }).collect();
            let (x, g) = (weights(&ctx, &x), uniform(&ctx, &[t as u32, first as u32, 0, 0]));
            let run = |form: usize| {
                let out = work(&ctx, t * rows);
                let m = Mul::new(&ctx, &pipes, "mul", &w, [&Shape::plain(cols, rows, 2); 3], LargeFrom { rows: 0, threads: 0 }, &x, &out, &g, &[]);
                m.go_as(&ctx, t, form);
                read(&ctx, &out, t * rows)
            };
            let (a, b) = (run(0), run(3));
            for (r, (a, b)) in a.chunks_exact(rows).zip(b.chunks_exact(rows)).enumerate() {
                let (d, m) = a.iter().zip(b).fold((0f32, 0f32), |(d, m), (a, b)| (if b.is_finite() { d.max((a - b).abs()) } else { f32::INFINITY }, m.max(a.abs())));
                assert!(d < 3e-5 * m, "{} row {r}: off by {:.1e}", w.fmt.label(), d / m);
            }
        }
    }
}
