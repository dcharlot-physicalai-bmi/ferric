//! **Keeping what this process holds within N bytes.**
//!
//! Three things take memory while a model answers: weights held as device buffers ([`crate::filew`]),
//! what a sequence carries (K/V rows), and working memory. The first two are the model's and the
//! caller's to size. The third was nobody's: every kernel writes a fresh buffer, a buffer is only freed
//! once the device has run the commands that use it, and the host records a whole prompt far faster than
//! the device runs it. A prompt of 504 tokens through a 27B model piled up 33 GB that way (measured
//! 2026-12-26), for tensors of which a few dozen megabytes are alive at any one moment.
//!
//! With a bound set ([`set`]):
//!
//! - no more than `work` bytes of fresh buffers are ever waiting to be freed: at half of that the open
//!   batch is submitted, and at all of it the device is waited for until it has finished the older half
//!   (so it always has the newer one to work on), which frees everything nothing refers to any more;
//! - the weights may hold what is left: `total - what the process is charged for - work`. What it is
//!   charged for is asked of the system ([`crate::filew::footprint`]), not added up here, so K/V rows, a
//!   picture tower, a tokenizer or a driver's own memory all count without anybody having to say so. As a
//!   conversation grows, the weights held shrink.
//!
//! Neither changes a result: the same kernels run on the same inputs in the same order. The first can be had
//! by itself ([`limit_work`]), and costs nothing that was measured.
//!
//! A held weight is NOT in what the process is charged for (it is a span of the file), so the figure
//! kept under `total` is the two together ([`peak`]), which is what the machine has to find room for.

use ferric_core::Context;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// A bound on this process, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bound {
    /// What it is charged for and the file-backed weights it holds, together.
    pub total: u64,
    /// Of that, for working memory.
    pub work: u64,
    /// What it will be charged for once it has run, working memory aside: a driver takes some of its memory
    /// during the first passes, and the weights must not have filled that room by then.
    pub settled: u64,
}

static TOTAL: AtomicU64 = AtomicU64::new(0);
static SETTLED: AtomicU64 = AtomicU64::new(0);
static WORK: AtomicU64 = AtomicU64::new(0);
/// What the process is charged for besides working memory: looked at when the device has nothing to do.
static STAYS: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
/// What commands keep alive: fresh buffers, and spans of the model file already let go (`filew`).
#[derive(Clone, Copy, Default)]
struct Alive { fresh: u64, let_go: u64 }
#[derive(Default)]
struct Flight {
    /// Since the last cut, and up to each cut the device has not been seen to pass, oldest first.
    open: Alive,
    cuts: VecDeque<(wgpu::SubmissionIndex, Alive)>,
}
impl Flight {
    fn total(&self) -> Alive {
        self.cuts.iter().map(|c| &c.1).fold(self.open, |a, b| Alive { fresh: a.fresh + b.fresh, let_go: a.let_go + b.let_go })
    }
}
thread_local! { static FLIGHT: RefCell<Flight> = RefCell::default(); }
/// Spans let go that commands may still read, all threads' together (one runs a model).
static LET_GO: AtomicU64 = AtomicU64::new(0);

/// Submit what is recorded so far; what it keeps alive is known by the submission from here on.
fn cut(ctx: &Context) {
    crate::submit_open(ctx);
    let upto = ctx.queue.submit([]);
    FLIGHT.with_borrow_mut(|f| { let a = std::mem::take(&mut f.open); f.cuts.push_back((upto, a)); });
}

/// Wait until the device has passed the oldest cut, making one first when there is none.
fn retire(ctx: &Context) {
    if FLIGHT.with_borrow(|f| f.cuts.is_empty()) { cut(ctx); }
    let Some((upto, a)) = FLIGHT.with_borrow_mut(|f| f.cuts.pop_front()) else { return };
    let _ = ctx.device.poll(wgpu::PollType::Wait { submission_index: Some(upto), timeout: None });
    LET_GO.fetch_sub(a.let_go.min(LET_GO.load(Relaxed)), Relaxed);
}

/// Submit what is recorded and wait for all of it: everything nothing refers to any more is freed, and what
/// stays is looked at again. For between the passes of a long prompt, whose K/V rows grow from one to the next
/// with nothing read back.
pub fn settle(ctx: &Context) {
    crate::submit_open(ctx);
    crate::device_sync(ctx);
    idle();
}

/// Keep this process within `bound`. `None` takes the bound off. Returns `false`, and sets nothing, where
/// the system does not say what a process is charged for.
pub fn set(bound: Option<Bound>) -> bool {
    if bound.is_some() && crate::filew::footprint().is_none() { return false; }
    let b = bound.unwrap_or(Bound { total: 0, work: 0, settled: 0 });
    SETTLED.store(b.settled, Relaxed);
    STAYS.store(crate::filew::footprint().unwrap_or(0).max(b.settled), Relaxed);
    WORK.store(b.work, Relaxed);
    TOTAL.store(b.total, Relaxed);
    true
}

/// Bound working memory alone: no more than `work` bytes of fresh buffers waiting to be freed, whatever is
/// held besides. A [`Bound`] replaces it. On Metal, where it was measured; elsewhere this does nothing.
pub fn limit_work(ctx: &Context, work: u64) {
    if !on() && matches!(ctx.backend, wgpu::Backend::Metal) { WORK.store(work, Relaxed); }
}

// ---- before a model is loaded ----------------------------------------------------------------

/// What the process will be kept within, said before anything is known about the model; 0 for nothing said.
static ASKED: AtomicU64 = AtomicU64::new(0);
/// `total` bytes are what this process is going to be kept within ([`set`], once it is known how).
pub fn ask(total: u64) { ASKED.store(total, Relaxed); }
/// Whether there is, or is going to be, a bound.
pub fn asked() -> bool { ASKED.load(Relaxed).max(TOTAL.load(Relaxed)) > 0 }

/// How many bytes a model that is about to be loaded may take, everything it needs to run included: what is left of
/// the bound, or without one what is available now less what is left to others. `None` where the system does not say.
pub fn may_take(ctx: &Context) -> Option<u64> {
    let total = match TOTAL.load(Relaxed) { 0 => ASKED.load(Relaxed), n => n };
    let free = if total > 0 { total.saturating_sub(margin(total) + crate::filew::footprint().unwrap_or(0)) } else {
        // A card with memory of its own: the machine's says nothing about it.
        if ctx.device.adapter_info().device_type == wgpu::DeviceType::DiscreteGpu { return None; }
        let (free, all) = memory()?;
        free.saturating_sub(for_others(all))
    };
    Some(free.min(driver_most(ctx)))
}
/// Metal keeps no more than this in memory for the device at once, whatever is free; past it, buffers go in and out.
#[cfg(target_os = "macos")]
fn driver_most(ctx: &Context) -> u64 {
    use objc2_metal::MTLDevice;
    // SAFETY: the device is only asked for a number.
    let Some(hal) = (unsafe { ctx.device.as_hal::<wgpu::hal::api::Metal>() }) else { return u64::MAX };
    let d = hal.raw_device();
    match d.recommendedMaxWorkingSetSize() { 0 => u64::MAX, most => most.saturating_sub(d.currentAllocatedSize() as u64) }
}
#[cfg(not(target_os = "macos"))]
fn driver_most(_: &Context) -> u64 { u64::MAX }

/// What is left to other programs where nobody says how much this one may use: a sixteenth of the machine's memory,
/// 2 GB at the least.
pub fn for_others(installed: u64) -> u64 { (installed / 16).max(2 << 30) }

/// The machine's memory in bytes.
pub fn installed() -> Option<u64> {
    if cfg!(target_os = "macos") {
        let o = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "hw.memsize"]).output().ok()?;
        return String::from_utf8_lossy(&o.stdout).trim().parse().ok();
    }
    meminfo("MemTotal:")
}
fn meminfo(what: &str) -> Option<u64> {
    let m = std::fs::read_to_string("/proc/meminfo").ok()?;
    Some(m.lines().find(|l| l.starts_with(what))?.split_whitespace().nth(1)?.parse::<u64>().ok()? * 1024)
}
/// `(available, installed)` memory in bytes. Available is what is not in use by programs or the system:
/// file cache and purgeable memory count as available, since the system gives them up when asked. Where a control group
/// limits what this process may have (a container, a systemd unit, a hosted server), it is what the limit leaves, and
/// the limit stands for what is installed.
pub fn memory() -> Option<(u64, u64)> {
    let all = installed()?;
    if cfg!(target_os = "macos") {
        let o = std::process::Command::new("/usr/bin/vm_stat").output().ok()?;
        return Some((all.saturating_sub(vm_stat_used(&String::from_utf8_lossy(&o.stdout))?), all));
    }
    let (free, limit) = std::fs::read_to_string("/proc/self/cgroup").ok()
        .and_then(|own| limits(&own, std::path::Path::new("/sys/fs/cgroup"))).unwrap_or((u64::MAX, u64::MAX));
    Some((meminfo("MemAvailable:")?.min(free), all.min(limit)))
}
/// What the memory limits of this process's control group and of every one around it leave, and the smallest of the
/// limits: `own` is `/proc/self/cgroup`, `root` where the version 2 hierarchy is mounted. `None`: nothing limits it.
/// File pages a group has not used lately count as free: they are dropped before the limit kills anything.
fn limits(own: &str, root: &std::path::Path) -> Option<(u64, u64)> {
    let path = own.lines().find_map(|l| l.strip_prefix("0::/"))?;
    // A group outside the part of the tree that is mounted here reads as `/../x`: the root is all that can be seen.
    let path = if path.split('/').any(|p| p == "..") { "" } else { path };
    let number = |dir: &std::path::Path, file: &str| std::fs::read_to_string(dir.join(file)).ok()?.trim().parse::<u64>().ok(); // `max` is no number
    let of = |dir: &std::path::Path| {
        let (most, now) = (number(dir, "memory.max")?, number(dir, "memory.current")?);
        let stat = std::fs::read_to_string(dir.join("memory.stat")).unwrap_or_default();
        let idle = stat.lines().find_map(|l| l.strip_prefix("inactive_file ")?.trim().parse::<u64>().ok()).unwrap_or(0);
        Some((most.saturating_sub(now.saturating_sub(idle)), most))
    };
    root.join(path).ancestors().take_while(|d| d.starts_with(root)).filter_map(of).reduce(|a, b| (a.0.min(b.0), a.1.min(b.1)))
}
/// Bytes in use as `vm_stat` tells it: what programs allocated and cannot be thrown away, what is wired,
/// and what the compressor holds (Activity Monitor's "Memory Used").
fn vm_stat_used(out: &str) -> Option<u64> {
    let page: u64 = out.split("page size of ").nth(1)?.split_whitespace().next()?.parse().ok()?;
    let n = |what: &str| -> Option<u64> { out.lines().find(|l| l.starts_with(what))?.split(':').nth(1)?.trim().trim_end_matches('.').parse().ok() };
    Some((n("Anonymous pages")?.saturating_sub(n("Pages purgeable")?) + n("Pages wired down")? + n("Pages occupied by compressor")?) * page)
}

/// Whether a bound is set.
pub fn on() -> bool { TOTAL.load(Relaxed) > 0 }

/// The most that was charged for and held together, in bytes, since the process started, as far as it was
/// looked at: whenever a weight is adopted, before working memory is freed, and when the host reads a result.
pub fn peak() -> u64 { note(); PEAK.load(Relaxed) }

fn note() -> u64 {
    let now = crate::filew::footprint().unwrap_or(0);
    PEAK.fetch_max(now + crate::filew::in_memory_now(), Relaxed);
    now
}
/// Whether it is worth asking the system again when nothing in particular has happened. It takes a microsecond on
/// macOS and some fifty elsewhere, where a mixture reads its router's choice back forty times a token.
fn due() -> bool {
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    if cfg!(target_os = "macos") { return true; }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let due = last.is_none_or(|t| t.elapsed() > std::time::Duration::from_millis(10));
    if due { *last = Some(std::time::Instant::now()); }
    due
}

/// What is left alone of a bound of `total` bytes: for what the driver takes, and what reading weights back in
/// takes, between one look and the next.
pub fn margin(total: u64) -> u64 { total / 64 + (64 << 20) }

/// How many bytes of weights may be held right now, `extra` bytes being about to be allocated beside them.
/// `None`: no bound.
pub(crate) fn weights_room(extra: u64) -> Option<u64> {
    let total = TOTAL.load(Relaxed);
    if total == 0 { return None; }
    // Beside what stays goes all the working memory a pass may take, whether it has it yet or not.
    let taken = (note() + extra).max(STAYS.load(Relaxed) + WORK.load(Relaxed).max(extra));
    Some(total.saturating_sub(taken + margin(total)))
}

/// `bytes` of working memory are about to be allocated: free what is finished with first, if that is due.
pub(crate) fn before_alloc(ctx: &Context, bytes: u64) {
    let work = WORK.load(Relaxed);
    if work == 0 { return; }
    if FLIGHT.with_borrow(|f| f.open.fresh > 0 && f.open.fresh + bytes > work / 2) { cut(ctx); }
    if FLIGHT.with_borrow(|f| f.total().fresh) + bytes > work {
        note();
        while FLIGHT.with_borrow(|f| { let t = f.total().fresh; t > 0 && t + bytes > work }) { retire(ctx); }
        // What does not come back is a sequence growing (Inkling 2's K/V rows double, all layers at once), or one
        // allocation larger than the whole allowance: the weights make way for it now, not at the next read.
        if let Some(most) = crate::filew::shrink_to_room(bytes) { drain(ctx, most, most); }
    }
    FLIGHT.with_borrow_mut(|f| f.open.fresh += bytes);
}

/// `bytes` of held spans were let go: commands may still read them.
pub(crate) fn let_go(bytes: u64) {
    LET_GO.fetch_add(bytes, Relaxed);
    FLIGHT.with_borrow_mut(|f| f.open.let_go += bytes);
}

/// Spans let go that commands in flight may still read, in bytes.
pub(crate) fn let_go_in_flight() -> u64 { LET_GO.load(Relaxed) }

/// Wait for the device until no more than `most` bytes that were let go are still in use; `ahead` bytes of
/// them may go unsubmitted before the device is given what is recorded.
pub(crate) fn drain(ctx: &Context, most: u64, ahead: u64) {
    if FLIGHT.with_borrow(|f| f.open.let_go > ahead) { cut(ctx); }
    while FLIGHT.with_borrow(|f| f.total().let_go) > most { retire(ctx); }
}

/// The device has nothing to do (the host has just waited for it): everything nothing refers to is freed.
pub(crate) fn idle() {
    landed();
    if !on() || !due() { return; }
    STAYS.store(note().max(SETTLED.load(Relaxed)), Relaxed);
    // What was allocated since the last time may be here to stay.
    crate::filew::shrink_to_room(0);
    landed();
    crate::filew::push_out_what_is_gone();
}
/// Nothing is in flight any more.
fn landed() {
    FLIGHT.with_borrow_mut(|f| {
        LET_GO.fetch_sub(f.total().let_go.min(LET_GO.load(Relaxed)), Relaxed);
        f.open = Alive::default();
        f.cuts.clear();
    });
}

/// An allocator that gives large blocks back to the system when they are freed, for a program to install
/// (`#[global_allocator]`; `ferric-serve` does).
///
/// macOS's own keeps them with the process, charged to it, for the next allocation: 1.6 to 2.4 GB of them after a
/// loader had read and repacked a 15 GB model, and `malloc_zone_pressure_relief` did not move them (macOS 27).
/// Blocks of [`LARGE`] and more are mapped and unmapped here instead; everything else is the system's as before.
/// Elsewhere it is the system's allocator and nothing else.
pub struct GivesBack;
/// From this size on a block is mapped by itself.
#[cfg(target_os = "macos")]
const LARGE: usize = 2 << 20;

#[cfg(target_os = "macos")]
fn mapped(l: std::alloc::Layout) -> bool { l.size() >= LARGE && l.align() <= 16384 }
#[cfg(target_os = "macos")]
fn map(size: usize) -> *mut u8 {
    // SAFETY: a fresh private mapping of no file, wherever the system likes; its pages read as zero.
    let p = unsafe { libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
    if p == libc::MAP_FAILED { std::ptr::null_mut() } else { p.cast() }
}

// SAFETY: a block is mapped or the system's by its layout alone, which the caller must give back unchanged, so it
// is freed the way it was made; a mapping starts on a page (16 KB here), which is more than `mapped` lets pass.
unsafe impl std::alloc::GlobalAlloc for GivesBack {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        #[cfg(target_os = "macos")]
        if mapped(l) { return map(l.size()); }
        unsafe { std::alloc::System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: std::alloc::Layout) -> *mut u8 {
        #[cfg(target_os = "macos")]
        if mapped(l) { return map(l.size()); }
        unsafe { std::alloc::System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        #[cfg(target_os = "macos")]
        if mapped(l) { unsafe { libc::munmap(p.cast(), l.size()); } return; }
        unsafe { std::alloc::System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, size: usize) -> *mut u8 {
        #[cfg(target_os = "macos")]
        {
            // SAFETY: the caller promises that `size` rounded up to the alignment does not overflow.
            let to = unsafe { std::alloc::Layout::from_size_align_unchecked(size, l.align()) };
            if mapped(l) || mapped(to) {
                let q = unsafe { self.alloc(to) };
                if !q.is_null() { unsafe { std::ptr::copy_nonoverlapping(p, q, l.size().min(size)); self.dealloc(p, l); } }
                return q;
            }
        }
        unsafe { std::alloc::System.realloc(p, l, size) }
    }
}

/// The most entries a cache of small constant buffers may hold. Each is a page of its own (16 KB on Apple
/// silicon), so 4,096 of them, which cost nothing worth counting on a machine with room, are 64 MB.
pub(crate) fn small_buffers() -> usize { if on() { 512 } else { 4096 } }

/// Rows a K/V buffer grows to when it must hold `need` and holds `cap`: double, or a quarter more under a bound.
pub(crate) fn grown_rows(cap: usize, need: usize) -> usize {
    need.max(if on() { cap + cap / 4 } else { cap * 2 }).max(64)
}

/// A sequence's rows were moved (the copy is recorded) from `old` bytes to `new` of them. The growth is here to stay
/// from now on, not from the next time the device is idle, since a long pass grows every layer's rows before
/// that; and the old buffer is alive until the copy has run.
pub fn moved(old: usize, new: usize) {
    if on() { STAYS.fetch_add(new.saturating_sub(old) as u64, Relaxed); }
    if WORK.load(Relaxed) > 0 { FLIGHT.with_borrow_mut(|f| f.open.fresh += old as u64); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout};

    /// Blocks on both sides of the size at which they are mapped keep what was written in them through every
    /// way of growing and shrinking, and come zeroed when asked.
    #[test]
    fn large_blocks_hold_what_is_written_and_come_zeroed() {
        let a = GivesBack;
        let sizes = [100, (2 << 20) - 1, 2 << 20, (2 << 20) + 5, 9 << 20, 3 << 20, 1 << 20, 64];
        let of = |n: usize| Layout::from_size_align(n, 16).expect("a layout");
        // SAFETY: every block is used within its size and given back with the layout it was made with.
        unsafe {
            let mut p = a.alloc_zeroed(of(sizes[0]));
            assert!((0..sizes[0]).all(|i| *p.add(i) == 0));
            let mut kept = sizes[0];
            for i in 0..kept { *p.add(i) = (i % 251) as u8; }
            for w in sizes.windows(2) {
                p = a.realloc(p, of(w[0]), w[1]);
                assert!(!p.is_null());
                kept = kept.min(w[1]);
                assert!((0..kept).all(|i| *p.add(i) == (i % 251) as u8), "{} to {}", w[0], w[1]);
                *p.add(w[1] - 1) = 1;
                if kept == w[1] { *p.add(w[1] - 1) = ((w[1] - 1) % 251) as u8; }
            }
            a.dealloc(p, of(sizes[sizes.len() - 1]));
            let z = a.alloc_zeroed(of(5 << 20));
            assert!((0..5 << 20).step_by(4093).all(|i| *z.add(i) == 0));
            a.dealloc(z, of(5 << 20));
        }
    }

    /// The group with the least left counts, its own or one around it, and a limit is not a number where there is none.
    #[test]
    fn a_control_groups_limit_is_what_is_available() {
        let root = std::env::temp_dir().join(format!("ferric-cgroup-{}", std::process::id()));
        let group = |path: &str, max: &str, now: u64, idle: u64| {
            let d = root.join(path);
            std::fs::create_dir_all(&d).expect("a folder");
            for (f, s) in [("memory.max", max.to_string()), ("memory.current", now.to_string()), ("memory.stat", format!("anon 7\ninactive_file {idle}\nactive_file 900\n"))] {
                std::fs::write(d.join(f), s + "\n").expect("a file");
            }
        };
        let of = |own: &str| limits(own, &root);
        std::fs::create_dir_all(root.join("a/b/c")).expect("a folder"); // the root of a machine's own tree has no such files
        assert_eq!(of("0::/a/b/c\n"), None);
        group("a/b/c", "max", 50, 0);
        assert_eq!(of("0::/a/b/c\n"), None, "no limit anywhere");
        group("a/b/c", "1000", 300, 100);
        assert_eq!(of("0::/a/b/c\n"), Some((800, 1000)));
        group("a", "2000", 1900, 250);
        assert_eq!(of("12:memory:/x\n0::/a/b/c\n"), Some((350, 1000)), "one further out has less left");
        assert_eq!((of("0::/a/b\n"), of("0::/other\n"), of("12:memory:/a\n")), (Some((350, 2000)), None, None));
        group("a/b/c", "1000", 1300, 0);
        assert_eq!(of("0::/a/b/c\n"), Some((0, 1000)), "already past it");
        // In a container the root that is mounted is the group itself.
        group("", "500", 100, 40);
        assert_eq!((of("0::/\n"), of("0::/../../elsewhere\n"), of("0::/a/b\n")), (Some((440, 500)), Some((440, 500)), Some((350, 500))));
        std::fs::remove_dir_all(&root).expect("made here");
    }

    #[test]
    fn memory_in_use_is_read_from_vm_stat() {
        let out = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:                              100.\n\
                   Pages wired down:                         30.\nPages purgeable:                           5.\nAnonymous pages:                          60.\n\
                   Pages stored in compressor:              900.\nPages occupied by compressor:             10.\n";
        assert_eq!(vm_stat_used(out), Some((60 - 5 + 30 + 10) * 16384));
        assert_eq!(vm_stat_used("no such thing"), None);
    }

    #[test]
    fn what_may_be_taken_leaves_something_to_others() {
        assert_eq!((for_others(16 << 30), for_others(256 << 30)), (2 << 30, 16 << 30));
        let (free, all) = memory().expect("this system says");
        assert!(free > 0 && free <= all, "{free} of {all}");
    }

    #[test]
    fn rows_grow_by_doubling_unless_there_is_a_bound() {
        assert!(!on());
        assert_eq!((grown_rows(0, 1), grown_rows(100, 101), grown_rows(100, 900)), (64, 200, 900));
        assert_eq!(weights_room(0), None);
    }
}
