//! **A mixture's experts in slots**: a model larger than the memory it may take, on a fabric that cannot read the
//! model file's pages where they lie.
//!
//! Where it can, an expert is a span of the mapped file, adopted when a router picks it (`crate::filew`). Here it has to
//! be copied into a device buffer. So each block gets room for some of its experts, its gate, up and down rows one
//! expert after the other as the whole tensors have them, and an expert is copied into one of these places when it is
//! picked and not there. The kernels find an expert's rows by the number its pick carries; a pick that carries the
//! place's number runs the same kernels on the same bytes, so where an expert lies changes no bit.
//!
//! - **What it costs** is a round trip a block: the choice has to come back to the host before the experts can be
//!   there. What is held already is not read again; what is missing is read by several threads straight into upload
//!   memory.
//! - **Who goes** when a place is needed is the block's least used expert, by the use count `filew` has: it halves every
//!   [`crate::filew::HALF_LIFE`] tokens and outlives the expert's stay.
//! - **More experts than places** (a long prompt picks nearly all of a block's): they take turns. What the picks of one
//!   turn wrote is not touched by the next, and the device runs them in order.
//! - **Room that shrinks**, since a conversation grows: the places lie in a few large buffers, several blocks to each,
//!   and [`Slots::fit`] makes one of them again smaller. What it held is read again when it is picked. (Buffers this
//!   large get device memory of their own, so what is let go goes back to the system, all of it.)
use super::*;
use crate::filew;
use std::path::PathBuf;
use std::sync::Arc;

/// One of the three tensors a block's experts lie in, an expert after the other.
struct Source { file: Arc<std::fs::File>, path: Arc<PathBuf>, off: u64, fmt: Fmt, blk: (usize, usize, usize), /** Blocks of one expert. */ blocks: usize, /** Of one expert. */ rows: usize, cols: usize }
impl Source {
    fn open(at: &FilePart, ggml_type: u32, n_expert: usize, rows: usize, cols: usize) -> Result<Source, String> {
        let (path, off, len) = at;
        let (fmt, blk) = stored(ggml_type).ok_or_else(|| format!("no device kernel for format {ggml_type}"))?;
        let blocks = rows * cols / fmt.per();
        // An expert has to start on a word in both buffers: they are copied to by themselves.
        if !cols.is_multiple_of(fmt.per()) || *len != (n_expert * blocks * blk.0) as u64 || !(blocks * blk.1).is_multiple_of(4) || !(blocks * blk.2).is_multiple_of(4) {
            return Err(format!("experts of {rows} x {cols} in format {ggml_type} cannot be read one at a time"));
        }
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        filew::forget(&file, *off, *len);
        Ok(Source { file: Arc::new(file), path: Arc::new(path.clone()), off: *off, fmt, blk, blocks, rows, cols })
    }
    /// Bytes of one expert in the first buffer and in the second.
    fn bytes(&self) -> [u64; 2] { [(self.blocks * self.blk.1) as u64, (self.blocks * self.blk.2) as u64] }
}

const NONE: u16 = u16::MAX;

struct Block {
    from: [Source; 3],
    arena: usize,
    /// The places' buffers and the kernels bound to them.
    on: Option<([Mat; 3], Experts)>,
    /// Which place an expert is in, and which expert is in a place.
    place: Vec<u16>,
    holds: Vec<u16>,
    /// `filew::used_again`'s, by expert.
    score: Vec<f64>,
}
impl Block {
    /// Bytes of one expert on the device.
    fn each(&self) -> u64 { self.from.iter().flat_map(|s| s.bytes()).sum() }
}
/// A device buffer with the places of several blocks, as many for each.
struct Arena { places: usize, buf: Option<Buffer>, blocks: Vec<usize> }

/// See the module.
pub struct Slots {
    blocks: Vec<Block>,
    arenas: Vec<Arena>,
    n_expert: usize,
    n_used: usize,
    stage: Vec<Stage>,
    turn: usize,
    readers: Readers,
    /// Where the device leaves its picks for the host.
    picks: Buffer,
    /// What [`filew`] was told these take.
    told: u64,
    /// Seconds waited for upload memory, spent reading, and spent handing over the copies (`FERRIC_FILE_STATS`).
    spent: [f64; 3],
    loads: u64,
}
struct Stage { buf: Buffer, sent: Option<wgpu::SubmissionIndex> }

/// Upload memory, twice. One turn of a long prompt loads no more than fits it, so that the device works on one turn
/// while the next one is read.
const STAGE: u64 = 32 << 20;
/// About how large a buffer with places is: above the size up to which the graphics layer puts several buffers into one
/// block of device memory, and below what a device may refuse.
const ARENA: std::ops::Range<u64> = 512 << 20..1 << 30;
/// What a bound range of a buffer starts on.
const ALIGN: u64 = 256;

/// The three tensors of one block's experts: `(where, format, rows of one expert, columns)` of gate, up and down.
pub type BlockFiles = [(FilePart, u32, usize, usize); 3];

impl Slots {
    /// `files`: every block's; `rows`: the most in a pass. Nothing is held yet ([`Self::fit`]).
    pub fn new(ctx: &Context, files: &[BlockFiles], n_expert: usize, n_used: usize, rows: usize) -> Result<Slots, String> {
        assert!(n_expert < NONE as usize);
        let blocks = files.iter().map(|f| {
            let s = |i: usize| { let (at, ty, rows, cols) = &f[i]; Source::open(at, *ty, n_expert, *rows, *cols) };
            Ok(Block { from: [s(0)?, s(1)?, s(2)?], arena: 0, on: None, place: vec![NONE; n_expert], holds: Vec::new(), score: vec![f64::NEG_INFINITY; n_expert] })
        }).collect::<Result<Vec<_>, String>>()?;
        let largest = blocks.iter().map(Block::each).max().ok_or("a mixture without blocks")?;
        let stage = (0..2).map(|_| Stage { sent: None, buf: ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("q4x.slots.stage"),
            size: if crate::survey::on() { 256 } else { STAGE.max(largest) }, usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }) }).collect();
        let all = Slots { picks: ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("q4x.slots.picks"), size: (rows * 2 * n_used * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), told: 0, spent: [0.0; 3], loads: 0, stage, turn: 0, readers: Readers::new(), arenas: Vec::new(), blocks, n_expert, n_used };
        crate::survey::left_in_file(all.of(n_expert), all.of(n_used));
        crate::survey::is_an_expert(all.of(n_expert));
        Ok(all)
    }

    /// Bytes of `n` experts of every block: all there are, or with as many as a row picks the least there can be.
    fn of(&self, n: usize) -> u64 { n as u64 * self.blocks.iter().map(Block::each).sum::<u64>() }
    /// Bytes the places take now.
    pub fn bytes(&self) -> u64 { self.arenas.iter().filter_map(|a| a.buf.as_ref()).map(|b| b.size()).sum() }
    /// Experts there is room for, of all there are.
    pub fn places(&self) -> (usize, usize) { (self.arenas.iter().map(|a| a.places * a.blocks.len()).sum(), self.blocks.len() * self.n_expert) }

    /// Bytes an arena takes with `n` places a block.
    fn size(&self, arena: usize, n: usize) -> u64 {
        self.arenas[arena].blocks.iter().flat_map(|b| self.blocks[*b].from.iter().flat_map(|s| s.bytes())).map(|x| (x * n as u64).next_multiple_of(ALIGN)).sum()
    }

    /// Hold no more than `room` bytes of experts (`None`: nothing says how many, so all of them or what there is). The first time, and with `grow` (between conversations) also when there is
    /// room for a fifth more, as many as go into it. Never fewer than a row picks.
    pub fn fit(&mut self, ctx: &Context, k: &Kernels, bufs: &ExpertBufs, room: Option<u64>, grow: bool) -> Result<(), String> {
        let room = room.unwrap_or(u64::MAX);
        let first = self.arenas.is_empty();
        if first {
            let all = self.of(self.n_expert).min(room);
            let n = all.div_ceil(ARENA.start).min(8).max(all.div_ceil(ARENA.end.min(ctx.device.limits().max_buffer_size / 2))).clamp(1, self.blocks.len() as u64) as usize;
            // Neighbouring blocks lie apart, so that losing one buffer's experts is spread over the model.
            self.arenas = (0..n).map(|a| Arena { places: 0, buf: None, blocks: (a..self.blocks.len()).step_by(n).collect() }).collect();
            for (i, b) in self.blocks.iter_mut().enumerate() { b.arena = i % n; }
        }
        let sizes = |s: &Slots, places: &[usize]| places.iter().enumerate().map(|(a, n)| s.size(a, *n)).sum::<u64>();
        let mut places: Vec<usize> = self.arenas.iter().map(|a| a.places).collect();
        let even = ((room / self.of(1)) as usize).clamp(self.n_used, self.n_expert);
        if first || grow && even * self.arenas.len() * 5 > places.iter().sum::<usize>() * 6 {
            places.fill(even);
            // What is left over is another place for the blocks of some.
            for a in 0..places.len() { if places[a] < self.n_expert { places[a] += 1; if sizes(self, &places) > room { places[a] -= 1; break; } } }
        }
        // As few buffers as will do, each no more than a quarter smaller: what they hold is lost.
        while sizes(self, &places) > room {
            let a = (0..places.len()).max_by_key(|a| (places[*a], *a)).expect("an arena");
            let over = sizes(self, &places) - room;
            let n = (places[a].saturating_sub(over.div_ceil(self.size(a, 1).max(1)) as usize)).max(places[a] - places[a] / 4 - 1).max(self.n_used);
            if n >= places[a] { break; } // the least there can be
            places[a] = n;
        }
        let new: Vec<usize> = (0..places.len()).filter(|a| self.arenas[*a].places != places[*a]).collect();
        if new.is_empty() { return Ok(()); }
        for a in &new {
            self.arenas[*a].buf = None;
            for b in &self.arenas[*a].blocks { let b = &mut self.blocks[*b]; b.on = None; b.place.fill(NONE); b.holds.clear(); }
        }
        self.tell(self.bytes());
        // The memory is given back once the device is done with what used it.
        crate::device_sync(ctx);
        for a in new {
            let size = self.size(a, places[a]);
            let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("q4x.slots"), size, mapped_at_creation: false,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST });
            let (n, mut at) = (places[a], 0);
            let mut part = |bytes: u64| { let p = Part { buf: buf.clone(), off: at, len: bytes * n as u64 }; at += p.len.next_multiple_of(ALIGN); p };
            for i in self.arenas[a].blocks.clone() {
                let b = &mut self.blocks[i];
                let mats = b.from.each_ref().map(|s| Mat { fmt: s.fmt, rows: n * s.rows, cols: s.cols, bufs: s.bytes().into_iter().filter(|x| *x > 0).map(&mut part).collect() });
                let bound = k.experts(ctx, &mats[0], &mats[1], &mats[2], bufs)?;
                b.on = Some((mats, bound));
                b.holds = vec![NONE; n];
            }
            let arena = &mut self.arenas[a];
            (arena.places, arena.buf) = (n, Some(buf));
        }
        self.tell(self.bytes());
        Ok(())
    }

    /// The first `rows` rows of the picks the device has just made, `[weights | experts]` each.
    pub fn picks(&self, ctx: &Context, selw: &Buffer, rows: usize) -> Vec<f32> {
        crate::read_between(ctx, selw, rows * 2 * self.n_used, &self.picks, std::time::Duration::from_millis(1))
    }

    fn tell(&mut self, now: u64) { filew::slots_take(std::mem::replace(&mut self.told, now), now); }

    /// The experts named in `ids` (one for every pick), each once, in turns: those of one turn fit the block's places
    /// together ([`Self::load`]). What is there already comes first.
    pub fn turns(&mut self, block: usize, ids: &[u32]) -> Vec<Vec<u16>> {
        let tokens = filew::tokens_fed();
        let mut uses = vec![0usize; self.n_expert];
        for e in ids { uses[*e as usize] += 1; }
        let b = &mut self.blocks[block];
        let (mut here, mut missing) = (Vec::new(), Vec::new());
        for (e, n) in uses.iter().enumerate().filter(|(_, n)| **n > 0) {
            b.score[e] = filew::used_again(b.score[e], tokens, *n);
            if b.place[e] != NONE { here.push(e as u16) } else { missing.push(e as u16) }
        }
        filew::chose(here.len() + missing.len(), missing.len(), missing.len() as u64 * b.each());
        // As many as are read at once, and never more than there are places for.
        let most = ((STAGE / b.each()) as usize).clamp(1, b.holds.len());
        let beside = most.min(b.holds.len() - here.len()).min(missing.len());
        let rest = missing.split_off(beside);
        here.extend(missing);
        std::iter::once(here).filter(|t| !t.is_empty()).chain(rest.chunks(most).map(|c| c.to_vec())).collect()
    }

    /// Have the experts of one turn in their places. What the device was given before still finds the experts it was
    /// recorded with; what is recorded after finds these.
    pub fn load(&mut self, ctx: &Context, block: usize, turn: &[u16]) -> Result<(), String> {
        let missing: Vec<u16> = turn.iter().copied().filter(|e| self.blocks[block].place[*e as usize] == NONE).collect();
        if missing.is_empty() { return Ok(()); }
        submit(ctx);
        // Free places first, then those of the least used, this turn's excepted.
        let b = &mut self.blocks[block];
        let mut out: Vec<(f64, usize)> = b.holds.iter().enumerate().filter(|(_, e)| !turn.contains(e))
            .map(|(i, e)| (if *e == NONE { f64::NEG_INFINITY } else { b.score[*e as usize] }, i)).collect();
        assert!(out.len() >= missing.len(), "a turn of {} experts in {} places", turn.len(), b.holds.len());
        out.sort_unstable_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
        for (e, (_, at)) in missing.iter().zip(&out) {
            let old = std::mem::replace(&mut b.holds[*at], *e);
            if old != NONE { b.place[old as usize] = NONE; }
            b.place[*e as usize] = *at as u16;
        }
        let some = ((self.stage[0].buf.size() / b.each()) as usize).max(1);
        for (i, now) in missing.chunks(some).enumerate() {
            if let Err(e) = self.send(ctx, block, now) {
                // What was not read is not there, for whoever asks next.
                let b = &mut self.blocks[block];
                for e in &missing[i * some..] { b.holds[std::mem::replace(&mut b.place[*e as usize], NONE) as usize] = NONE; }
                return Err(e);
            }
        }
        Ok(())
    }

    /// Read these experts of a block and copy them to the places they have been given.
    fn send(&mut self, ctx: &Context, block: usize, experts: &[u16]) -> Result<(), String> {
        let b = &self.blocks[block];
        let stage = &mut self.stage[self.turn];
        self.turn = 1 - self.turn;
        let say = |e: &dyn std::fmt::Debug| format!("upload memory: {e:?}");
        let t0 = std::time::Instant::now();
        stage.buf.slice(..).map_async(wgpu::MapMode::Write, |_| {});
        // Mapping waits for the copy this memory was last read by.
        ctx.device.poll(match stage.sent.take() { Some(ix) => wgpu::PollType::Wait { submission_index: Some(ix), timeout: None }, None => wgpu::PollType::Poll }).map_err(|e| say(&e))?;
        let t1 = std::time::Instant::now();
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        let read = {
            let mut view = stage.buf.slice(..).get_mapped_range_mut().map_err(|e| say(&e))?;
            let to = Dst(view.slice(..).as_raw_element_ptr().as_ptr());
            let mats = &b.on.as_ref().expect("a block with places").0;
            let (mut at, mut reads) = (0u64, Vec::with_capacity(3 * experts.len()));
            for e in experts {
                let place = b.place[*e as usize] as u64;
                for (s, m) in b.from.iter().zip(mats) {
                    let [x, y] = s.bytes();
                    // SAFETY: `some` in `load` lets no more experts through than the mapping has room for, and every part has its own bytes.
                    let (a, b) = unsafe { (Dst(to.at(at as usize)), Dst(to.at((at + x) as usize))) };
                    reads.push(Read { file: s.file.clone(), path: s.path.clone(), off: s.off + *e as u64 * (s.blocks * s.blk.0) as u64, blocks: s.blocks, fmt: s.fmt, blk: s.blk, a, b });
                    for (p, n) in m.bufs.iter().zip([x, y]) { enc.copy_buffer_to_buffer(&stage.buf, at, &p.buf, p.off + place * n, n); at += n; }
                }
            }
            assert!(at <= stage.buf.size());
            self.readers.run(reads)
        };
        let t2 = std::time::Instant::now();
        stage.buf.unmap();
        read?;
        stage.sent = Some(ctx.queue.submit([enc.finish()]));
        for (s, d) in self.spent.iter_mut().zip([t1 - t0, t2 - t1, t2.elapsed()]) { *s += d.as_secs_f64(); }
        self.loads += 1;
        Ok(())
    }

    /// The place an expert is in, after [`Self::load`].
    pub fn place(&self, block: usize, expert: u32) -> u32 { let p = self.blocks[block].place[expert as usize]; debug_assert_ne!(p, NONE); p as u32 }
    /// The block's kernels over its places.
    pub fn bound(&self, block: usize) -> &Experts { &self.blocks[block].on.as_ref().expect("a block with places").1 }
}
impl Drop for Slots {
    fn drop(&mut self) {
        if std::env::var_os("FERRIC_FILE_STATS").is_some() { eprintln!("  experts in places: {} loads, seconds waiting {:.3}, reading {:.3}, handing over {:.3}", self.loads, self.spent[0], self.spent[1], self.spent[2]); }
        self.tell(0);
    }
}

/// One tensor's rows of one expert, to be read into upload memory.
struct Read { file: Arc<std::fs::File>, path: Arc<PathBuf>, off: u64, blocks: usize, fmt: Fmt, blk: (usize, usize, usize), a: Dst, b: Dst }
impl Read {
    fn run(self, raw: &mut Vec<u8>) -> Result<(), String> {
        let (blk, a, b) = self.blk;
        let n = self.blocks;
        // SAFETY: both ranges are inside the mapping and this read's alone (`Slots::send`), and nobody looks at them before
        // [`Readers::run`] has returned, which is after this.
        let (da, db) = unsafe { (std::slice::from_raw_parts_mut(self.a.at(0), n * a), std::slice::from_raw_parts_mut(self.b.at(0), n * b)) };
        let say = |e: std::io::Error| format!("{}: {e}", self.path.display());
        if b == 0 { filew::read_at(&self.file, da, self.off).map_err(say)?; }
        else {
            raw.resize(n * blk, 0);
            filew::read_at(&self.file, raw, self.off).map_err(say)?;
            take_apart(self.fmt, self.blk, raw, da, db);
        }
        filew::forget(&self.file, self.off, (n * blk) as u64);
        Ok(())
    }
}

/// Threads that wait for something to read: a token reads in every block, and starting threads each time would take
/// longer than the reading.
struct Readers { jobs: Option<flume::Sender<Job>>, waiting: flume::Receiver<Job>, threads: Vec<std::thread::JoinHandle<()>> }
/// What to read, and whom to tell how it went.
type Job = (Read, flume::Sender<Result<(), String>>);
impl Readers {
    fn new() -> Readers {
        let (jobs, waiting) = flume::unbounded::<Job>();
        let n = if crate::survey::on() { 0 } else { std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8) };
        let threads = (0..n).map(|_| { let w = waiting.clone(); std::thread::spawn(move || { let mut raw = Vec::new(); while let Ok((r, done)) = w.recv() { let _ = done.send(r.run(&mut raw)); } }) }).collect();
        Readers { jobs: Some(jobs), waiting, threads }
    }
    /// Returns when all of it is there, or could not be read.
    fn run(&self, reads: Vec<Read>) -> Result<(), String> {
        let (done, results) = flume::unbounded();
        let n = reads.len();
        for r in reads { let _ = self.jobs.as_ref().expect("until dropped").send((r, done.clone())); }
        drop(done);
        // This thread reads too.
        let mut raw = Vec::new();
        while let Ok((r, done)) = self.waiting.try_recv() { let _ = done.send(r.run(&mut raw)); }
        // Every one is waited for, whatever became of the others: they write into memory that is unmapped next.
        let all: Vec<Result<(), String>> = results.iter().collect();
        if all.len() != n { return Err("a reading thread panicked".into()); }
        all.into_iter().collect()
    }
}
impl Drop for Readers {
    fn drop(&mut self) { self.jobs = None; for t in self.threads.drain(..) { let _ = t.join(); } }
}
