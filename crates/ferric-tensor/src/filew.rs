//! **File-backed weights**: the model file's own pages ARE the weights.
//!
//! Every other load path in this crate moves a weight three times before a kernel sees it: file →
//! `Vec<u8>` (`GgufSource::raw`), `Vec<u8>` → repacked `Vec<u32>` (`Q4_KWeights::from_bytes` splits a
//! block into `codes` and `aux`), `Vec<u32>` → device buffer (`create_buffer_init`). On a machine where
//! the processor and the graphics unit share one memory that is three copies of bytes that were
//! already readable where they lay.
//!
//! This module removes all three. The file is mapped read-only and shared, and a weight is a device
//! buffer that *is* a page-aligned span of that mapping. The kernel reads the file's block layout as
//! stored (a Q4_K block is 144 bytes = 36 words: 4 of header, 32 of codes), so nothing is repacked.
//!
//! What that buys, and why it matters beyond load time:
//!
//! - **The weights are not the process's memory.** They are clean file pages. The system brings them
//!   in from storage when a kernel touches them and may drop them again under pressure without
//!   writing anything to swap. A model larger than memory runs; how fast depends on storage.
//! - **Nothing is rebuilt.** `ferric-llama`'s `stream` measured that the cost of running with a
//!   bounded budget was rebuilding device tensors per visit, not the read. A span is built once and
//!   kept; residency becomes the system's job.
//! - **Results cannot depend on placement.** The arithmetic is the existing kernel text with two
//!   index expressions changed; the sums are formed in the same order. `examples/file_weights.rs`
//!   checks that bit for bit against the copying path.
//!
//! One fabric adopts pages today (Metal, `newBufferWithBytesNoCopy`). Everywhere else [`span`] falls
//! back to ONE copy of the raw bytes — still no repack and the same kernel — so a caller never
//! branches on fabric. Adopting on Vulkan (`VK_EXT_external_memory_host`) is written and is OFF:
//! on AMD it hangs the graphics unit (see [`span`]).
//!
//! ⚠ Adopt file pages only where the graphics unit can already read them. On a discrete card the
//! same idea is a regression (arXiv 2608.12114 measures 39× slower over PCIe), which is why the
//! fallback is a copy and not a mapped import.

use crate::{empty, run, unibuf, Tensor};
use ferric_core::Context;
use std::sync::Arc;
use wgpu::util::DeviceExt;

/// A read-only shared mapping of one file. Kept alive by every [`Span`] cut from it.
pub struct FileMap {
    #[cfg(unix)]
    file: std::fs::File,
    ptr: *mut u8,
    len: usize,
    map_len: usize,
    page: usize,
}
// The mapping is read-only for its whole life; sharing a pointer to immutable pages is sound.
unsafe impl Send for FileMap {}
unsafe impl Sync for FileMap {}

impl FileMap {
    #[cfg(unix)]
    pub fn open(path: impl AsRef<std::path::Path>) -> std::io::Result<Arc<FileMap>> {
        use std::os::fd::AsRawFd;
        let f = std::fs::File::open(path)?;
        let len = f.metadata()?.len() as usize;
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let map_len = len.div_ceil(page).max(1) * page;
        // MAP_SHARED, not MAP_PRIVATE: a private mapping of a large file can be accounted as the
        // process's own memory; a shared read-only one stays the file's.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), map_len, libc::PROT_READ, libc::MAP_SHARED, f.as_raw_fd(), 0) };
        if p == libc::MAP_FAILED { return Err(std::io::Error::last_os_error()); }
        let map = FileMap { file: f, ptr: p as *mut u8, len, map_len, page };
        if short() { map.page_out(0, len); }
        Ok(Arc::new(map))
    }
    #[cfg(not(unix))]
    pub fn open(_path: impl AsRef<std::path::Path>) -> std::io::Result<Arc<FileMap>> {
        Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "file mapping is not wired on this platform yet"))
    }
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    pub fn page(&self) -> usize { self.page }
    pub fn bytes(&self, off: u64, len: usize) -> &[u8] {
        let off = off as usize;
        assert!(off + len <= self.len, "range {off}+{len} is past the end of the file ({})", self.len);
        unsafe { std::slice::from_raw_parts(self.ptr.add(off), len) }
    }
    fn pages(&self, off: u64, len: usize) -> (usize, usize) {
        let start = off as usize / self.page * self.page;
        let end = (off as usize + len).div_ceil(self.page) * self.page;
        (start, end.min(self.map_len) - start)
    }
    /// Ask the system to start reading a range. Issue it for the weights a kernel will touch next,
    /// while the current ones compute: a fault taken by the graphics unit stalls it, a read started
    /// ahead of time does not.
    pub fn will_need(&self, off: u64, len: usize) {
        #[cfg(unix)]
        { let (s, n) = self.pages(off, len); unsafe { libc::madvise(self.ptr.add(s) as *mut _, n, libc::MADV_WILLNEED); } }
        #[cfg(not(unix))]
        { let _ = (off, len); }
    }
    /// Bring a range into memory now, by reading it. Returns when the bytes are in the file cache,
    /// which is the same memory the mapping shows; the bytes read are thrown away.
    pub fn read_in(&self, off: u64, len: usize) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let mut buf = vec![0u8; len.min(256 << 10)];
            let (mut at, end) = (off, (off + len as u64).min(self.len as u64));
            while at < end {
                let n = ((end - at) as usize).min(buf.len());
                // A failed read is not an error here: the kernel's own touch will bring the page in.
                match self.file.read_at(&mut buf[..n], at) { Ok(0) | Err(_) => return, Ok(k) => at += k as u64 }
            }
        }
        #[cfg(not(unix))]
        { let _ = (off, len); }
    }
    /// Ask the system to push a range out of memory now. The pages stay valid: the next touch
    /// reads them back from the file. For showing that the weights do not need to be in memory, and
    /// for giving memory back between uses. Returns whether the system took the request.
    pub fn page_out(&self, off: u64, len: usize) -> bool {
        #[cfg(unix)]
        {
            let (s, n) = self.pages(off, len);
            let p = unsafe { self.ptr.add(s) } as *mut libc::c_void;
            // macOS refuses MADV_PAGEOUT (ENOTSUP) and MADV_DONTNEED leaves the pages where they are
            // (probed 2026-12-25, macOS 27); `msync(MS_INVALIDATE)` is the call that drops clean
            // file pages there. Linux takes MADV_PAGEOUT (21; not in every libc release).
            #[cfg(target_os = "macos")]
            { return unsafe { libc::msync(p, n, libc::MS_INVALIDATE) } == 0; }
            #[cfg(not(target_os = "macos"))]
            {
                if unsafe { libc::madvise(p, n, 21) } == 0 { return true; }
                return unsafe { libc::madvise(p, n, libc::MADV_DONTNEED) } == 0;
            }
        }
        #[cfg(not(unix))]
        { let _ = (off, len); false }
    }
    /// Bytes of a range that are in memory right now. Reporting only: nothing may branch on it.
    pub fn resident(&self, off: u64, len: usize) -> usize {
        #[cfg(unix)]
        {
            let (s, n) = self.pages(off, len);
            let mut v = vec![0u8; n / self.page];
            let rc = unsafe { libc::mincore(self.ptr.add(s) as *mut _, n, v.as_mut_ptr() as *mut _) };
            if rc != 0 { return 0; }
            v.iter().filter(|b| **b & 1 == 1).count() * self.page
        }
        #[cfg(not(unix))]
        { let _ = (off, len); 0 }
    }
}
impl Drop for FileMap {
    fn drop(&mut self) {
        #[cfg(unix)]
        unsafe { libc::munmap(self.ptr as *mut _, self.map_len); }
    }
}

/// One weight's bytes as a device buffer.
pub struct Span {
    pub buf: Arc<wgpu::Buffer>,
    /// Byte offset of the weight inside `buf` (a multiple of 4).
    pub base: u32,
    /// `true` when `buf` is the file's own pages; `false` when this fabric took one copy.
    pub in_place: bool,
}

/// Cut `[off, off+len)` of the file as a device buffer: adopted in place where the fabric can read
/// host pages, copied once where it cannot.
pub fn span(ctx: &Arc<Context>, map: &Arc<FileMap>, off: u64, len: usize) -> Span {
    assert_eq!(off % 4, 0, "a weight must start on a word boundary (GGUF aligns to 32 bytes)");
    #[cfg(target_os = "macos")]
    if std::env::var("FERRIC_FILE_COPY").is_err() {
        if let Some(s) = metal_span(ctx, map, off, len) { return s; }
    }
    // ⛔ OPT-IN, AND NOT YET SAFE ON AMD. Measured 2026-12-25 on a Ryzen AI Max+ 395 (Radeon 8060S,
    // RADV, Ubuntu 26.04): the driver ACCEPTS the import of a read-only file mapping, and the first
    // kernel that reads it hangs the graphics ring ("ring gfx_0.0.0 timeout"); the kernel resets the
    // device and every other program using it is disturbed. So the import is never tried unless
    // FERRIC_FILE_ADOPT_VULKAN is set, and it must not be set on a shared machine until a driver
    // route that works is found. Without it Vulkan takes one copy and runs the same kernel.
    #[cfg(all(feature = "file-adopt-vulkan", not(target_os = "macos")))]
    if std::env::var("FERRIC_FILE_ADOPT_VULKAN").is_ok() && std::env::var("FERRIC_FILE_COPY").is_err() {
        if let Some(s) = vulkan_span(ctx, map, off, len) { return s; }
    }
    span_copied(ctx, map, off, len)
}

/// Whether this fabric reads a file's pages where they lie: found out by adopting the first of them.
pub fn adopts(ctx: &Arc<Context>, map: &Arc<FileMap>) -> bool { span(ctx, map, 0, map.page().min(map.len()) / 4 * 4).in_place }

/// The same bytes as [`span`], always as ONE copy in an ordinary device buffer. This is what a
/// fabric that cannot adopt host pages gets, and it lets a measurement separate the cost of the
/// file's block layout from the cost of reading adopted pages.
pub fn span_copied(ctx: &Arc<Context>, map: &Arc<FileMap>, off: u64, len: usize) -> Span {
    let mut bytes = map.bytes(off, len).to_vec();
    bytes.resize(len.div_ceil(4) * 4 + 4, 0); // one spare word: an off-grid read takes two halves
    let buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("file.copy"), contents: &bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    Span { buf: Arc::new(buf), base: 0, in_place: false }
}

#[cfg(target_os = "macos")]
fn metal_span(ctx: &Arc<Context>, map: &Arc<FileMap>, off: u64, len: usize) -> Option<Span> {
    use objc2_metal::{MTLDevice, MTLResourceOptions};
    use std::ffi::c_void;
    use std::ptr::NonNull;
    let (start, n) = map.pages(off, len);
    if n as u64 > ctx.device.limits().max_storage_buffer_binding_size as u64 { return None; }
    let hal = unsafe { ctx.device.as_hal::<wgpu::hal::api::Metal>() }?;
    // The mapping must outlive the Metal buffer, and Metal — not this crate — decides when that
    // buffer dies (it is retained by in-flight commands). So the deallocator owns a reference.
    let keep = map.clone();
    let dealloc = block2::RcBlock::new(move |_p: NonNull<c_void>, _n: usize| { let _ = &keep; });
    let raw = unsafe {
        hal.raw_device().newBufferWithBytesNoCopy_length_options_deallocator(
            NonNull::new(map.ptr.add(start) as *mut c_void)?, n,
            MTLResourceOptions::StorageModeShared, Some(&dealloc))
    }?;
    let hb = unsafe { wgpu::hal::metal::Device::buffer_from_raw(raw, n as u64) };
    // No COPY_DST: nothing may ever write here. The pages are a read-only view of the file.
    let buf = unsafe {
        ctx.device.create_buffer_from_hal::<wgpu::hal::api::Metal>(hb, &wgpu::BufferDescriptor {
            label: Some("file.adopted"), size: n as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        })
    };
    Some(Span { buf: Arc::new(buf), base: (off as usize - start) as u32, in_place: true })
}

/// Why the last Vulkan adoption on this thread was refused, for reporting. A refusal is not an
/// error: the caller gets one copy and the same kernel.
#[cfg(all(feature = "file-adopt-vulkan", not(target_os = "macos")))]
thread_local! { static VK_REFUSED: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) }; }
/// The reason the most recent [`span`] on this thread could not adopt pages on Vulkan, if it could not.
pub fn adoption_refused() -> Option<String> {
    #[cfg(all(feature = "file-adopt-vulkan", not(target_os = "macos")))]
    { return VK_REFUSED.with(|r| r.borrow().clone()); }
    #[allow(unreachable_code)]
    None
}

#[cfg(all(feature = "file-adopt-vulkan", not(target_os = "macos")))]
fn vulkan_span(ctx: &Arc<Context>, map: &Arc<FileMap>, off: u64, len: usize) -> Option<Span> {
    use ash::vk;
    let no = |why: String| -> Option<Span> { VK_REFUSED.with(|r| *r.borrow_mut() = Some(why)); None };
    let (start, n) = map.pages(off, len);
    if n as u64 > ctx.device.limits().max_storage_buffer_binding_size as u64 {
        return no(format!("a {n}-byte span is larger than one binding"));
    }
    let Some(hal) = (unsafe { ctx.device.as_hal::<wgpu::hal::api::Vulkan>() }) else { return no("not a Vulkan device".into()) };
    if !hal.enabled_device_extensions().contains(&ash::ext::external_memory_host::NAME) {
        return no("VK_EXT_external_memory_host is not enabled on this device".into());
    }
    let inst = hal.shared_instance().raw_instance();
    let pd = hal.raw_physical_device();
    // Adopt only where the graphics unit already reads host memory. On a separate card the same
    // import is a regression (every read crosses the bus), so that case keeps the copy.
    let props = unsafe { inst.get_physical_device_properties(pd) };
    if props.device_type != vk::PhysicalDeviceType::INTEGRATED_GPU && std::env::var("FERRIC_FILE_ADOPT_ANY").is_err() {
        return no("the graphics unit does not share host memory".into());
    }
    let mut hp = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut hp);
    unsafe { inst.get_physical_device_properties2(pd, &mut p2) };
    let align = (hp.min_imported_host_pointer_alignment as usize).max(1);
    let ptr = unsafe { map.ptr.add(start) } as *mut std::ffi::c_void;
    if (ptr as usize) % align != 0 || n % align != 0 {
        return no(format!("the span is not aligned to the driver's {align} bytes"));
    }
    let dev = hal.raw_device();
    let host = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
    let ext = ash::ext::external_memory_host::Device::new(inst, dev);
    let mut mhp = vk::MemoryHostPointerPropertiesEXT::default();
    if let Err(e) = unsafe { (ext.fp().get_memory_host_pointer_properties_ext)(dev.handle(), host, ptr, &mut mhp) }.result() {
        return no(format!("the driver does not accept these host pages: {e}"));
    }
    let mut ext_info = vk::ExternalMemoryBufferCreateInfo::default().handle_types(host);
    let binfo = vk::BufferCreateInfo::default().size(n as u64)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC)
        .sharing_mode(vk::SharingMode::EXCLUSIVE).push_next(&mut ext_info);
    let buffer = match unsafe { dev.create_buffer(&binfo, None) } { Ok(b) => b, Err(e) => return no(format!("create buffer: {e}")) };
    let req = unsafe { dev.get_buffer_memory_requirements(buffer) };
    let bits = req.memory_type_bits & mhp.memory_type_bits;
    if bits == 0 {
        unsafe { dev.destroy_buffer(buffer, None) };
        return no("no memory type serves both the buffer and these host pages".into());
    }
    let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(host).host_pointer(ptr);
    let ainfo = vk::MemoryAllocateInfo::default().allocation_size(n as u64)
        .memory_type_index(bits.trailing_zeros()).push_next(&mut imp);
    let mem = match unsafe { dev.allocate_memory(&ainfo, None) } {
        Ok(m) => m,
        Err(e) => { unsafe { dev.destroy_buffer(buffer, None) }; return no(format!("the driver refused to import the file's pages: {e}")); }
    };
    if let Err(e) = unsafe { dev.bind_buffer_memory(buffer, mem, 0) } {
        unsafe { dev.destroy_buffer(buffer, None); dev.free_memory(mem, None); }
        return no(format!("bind: {e}"));
    }
    // The mapping must outlive the import; the buffer's own drop releases all three, in order.
    let (devc, keep) = (dev.clone(), map.clone());
    let hb = unsafe {
        wgpu::hal::vulkan::Buffer::from_raw_externally_owned(buffer, Box::new(move || {
            unsafe { devc.destroy_buffer(buffer, None); devc.free_memory(mem, None); }
            drop(keep);
        }))
    };
    let buf = unsafe {
        ctx.device.create_buffer_from_hal::<wgpu::hal::api::Vulkan>(hb, &wgpu::BufferDescriptor {
            label: Some("file.adopted"), size: n as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        })
    };
    VK_REFUSED.with(|r| *r.borrow_mut() = None);
    Some(Span { buf: Arc::new(buf), base: (off as usize - start) as u32, in_place: true })
}

// ---- holding: which spans are held as device buffers right now ----
//
// ⭐ MEASURED 2026-12-25 (M3 Ultra, macOS 27, Qwen3-8B Q4_K_M): a Metal buffer that adopts file
// pages KEEPS THEM IN MEMORY after a kernel has read it. With all 254 buffers alive, asking the system
// to drop the file's pages released 0.33 GB of 4.68 GB. MEASURED 2026-12-26: it keeps them for about a
// second after its last use (all there at 0.8 s, none at 1.6 s), not for as long as it lives. So "the
// weights are only file pages" is true for what the process is charged, and NOT for what the machine
// must hold: a weight every token uses is never given back while its buffer lives.
//
// Making a buffer costs microseconds and moves no data (254 of them: 1.3 ms). So the way to bound
// memory is to bound which buffers are alive. Where the bytes were served from changes time, never
// results.
//
// ⭐ THE POLICY IS A PINNED PREFIX PLUS A RING, NOT AN LRU, for the reason `ferric-tier` gives: a
// dense model touches its weights in the same order every token, so with less room than weights a
// least-recently-used rule lets go of each span just before it is needed again and EVERY use
// re-adopts. Measured that way first (1 GB bound on 4.68 GB): 6,547 re-adoptions over 24 tokens,
// 838 ms a token against 33. So the first spans adopted, up to three quarters of the bound, are
// kept while there is room for that, and only the rest pass through the remaining quarter, oldest out first.
//
// Letting a span go does not ask for its pages back: the buffer may still be read by commands in
// flight, and once it is gone the pages are ordinary file cache that the system reclaims when it
// needs room, which is the system's decision to make. [`release_all`] is the explicit hand-back.

//
// ⭐ A MIXTURE'S EXPERTS ARE THE OTHER KIND OF WEIGHT, and they have the other policy. Which ones a
// token uses is the router's choice (8 of 256 in Qwen4), so they are not touched in a fixed order and
// how often an expert has been chosen does say something about whether it will be again. A span made
// with [`QFile::chosen`] is therefore never pinned; when room is needed the least-used one goes first,
// by a use count that halves every [`HALF_LIFE`] tokens and outlives the span itself (as
// `ferric-tier`'s `ExpertCache` counts it). A weight every token needs is worth more per byte than any
// expert, so experts go before those do.

//
// ⭐ LETTING GO TAKES EFFECT WHEN THE DEVICE HAS CAUGHT UP. A buffer named by commands that have not run
// yet keeps its pages whatever this module thinks, and the host records a token's forward pass, all of
// the model's weights with it, in a few milliseconds. So a bound that only counted the spans held here
// was a bound on nothing for a dense model: a 7 GB one "held to 2 GB" had its 7 GB named by commands in
// flight at once. What has been let go is therefore counted until the device has passed the commands
// that may read it, room is made BEFORE a weight is adopted, and when the two together would pass the
// bound the device is waited for ([`crate::bound::drain`]).

type Slot = Arc<std::sync::Mutex<Option<Span>>>;
/// Bytes of a file: which, from where, how many.
type FileRange = (Arc<FileMap>, u64, usize);
/// Where a held span stands when room is needed.
#[derive(Clone, Copy, PartialEq)]
enum Class {
    /// Kept while there is room for all that is kept; the last one kept goes first.
    Pinned(u64),
    /// Used every token, no room to keep it: oldest out first.
    Ring(u64),
    /// A chosen expert: `(use score as ordered bits, last use)`, lowest out first.
    Chosen(u64, u64),
}
struct Held { slot: std::sync::Weak<std::sync::Mutex<Option<Span>>>, map: Arc<FileMap>, off: u64, len: usize, bytes: u64, class: Class }
#[derive(Default)]
struct Holding { clock: u64, bytes: u64, pinned: u64, budget: Option<u64>, budget_read: bool, held: std::collections::HashMap<u64, Held>, releases: u64,
                 /// The spans that may be let go, in the order they go: experts, the ring, and last
                 /// (from its end) what is kept.
                 chosen: std::collections::BTreeSet<(u64, u64, u64)>, ring: std::collections::BTreeSet<(u64, u64)>, kept: std::collections::BTreeSet<(u64, u64)>,
                 /// Tokens fed so far ([`tick`]): the clock an expert's use count fades by.
                 tokens: u64, uses: u64, adopted: u64, adopted_bytes: u64,
                 /// Spans let go and not adopted again since [`hand_back`] last ran, once it has run.
                 gone: Option<std::collections::HashMap<u64, FileRange>>,
                 /// Which weight was used after which, as last seen: `id -> (next id, its file range)`.
                 after: std::collections::HashMap<u64, (u64, Arc<FileMap>, u64, usize)>, last: Option<u64> }
static HOLDING: std::sync::Mutex<Option<Holding>> = std::sync::Mutex::new(None);
static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Tokens over which an expert's use count halves (`ferric-tier`'s `DECAY_TOKENS`).
pub const HALF_LIFE: f64 = 16.0;

impl Holding {
    fn enter(&mut self, id: u64, v: Held) {
        self.bytes += v.bytes;
        if let Some(gone) = &mut self.gone { gone.remove(&id); }
        match v.class {
            Class::Pinned(born) => { self.pinned += v.bytes; self.kept.insert((born, id)); }
            Class::Ring(born) => { self.ring.insert((born, id)); }
            Class::Chosen(score, last) => { self.chosen.insert((score, last, id)); }
        }
        self.held.insert(id, v);
    }
    fn leave(&mut self, id: u64) -> Option<Held> {
        let v = self.held.remove(&id)?;
        self.bytes -= v.bytes;
        match v.class {
            Class::Pinned(born) => { self.pinned -= v.bytes; self.kept.remove(&(born, id)); }
            Class::Ring(born) => { self.ring.remove(&(born, id)); }
            Class::Chosen(score, last) => { self.chosen.remove(&(score, last, id)); }
        }
        Some(v)
    }
    /// A held expert was used again: move it up the order.
    fn touch(&mut self, id: u64, score: u64, last: u64) {
        let Some(v) = self.held.get_mut(&id) else { return };
        if let Class::Chosen(s0, l0) = v.class {
            v.class = Class::Chosen(score, last);
            self.chosen.remove(&(s0, l0, id));
            self.chosen.insert((score, last, id));
        }
    }
    /// The next span to let go so that `using` can stay, or `None` when nothing else is held.
    fn next_out(&self, using: u64) -> Option<u64> {
        self.chosen.iter().map(|k| k.2).find(|id| *id != using)
            .or_else(|| self.ring.iter().map(|k| k.1).find(|id| *id != using))
            .or_else(|| self.kept.iter().rev().map(|k| k.1).find(|id| *id != using))
    }
    /// Let spans go, `using` excepted, until no more than `to` bytes are held.
    fn down_to(&mut self, to: u64, using: u64) -> Vec<Held> {
        let mut out = Vec::new();
        while self.bytes > to {
            let Some(id) = self.next_out(using) else { break };
            let v = self.leave(id).expect("listed as held");
            if let Some(gone) = &mut self.gone { gone.insert(id, (v.map.clone(), v.off, v.len)); }
            self.releases += 1;
            out.push(v);
        }
        out
    }
}

/// How much of a bound of `room` bytes is left free for what is let go while the device still reads it:
/// the device is waited for once per this many bytes. For experts, whose runtimes wait for the device
/// in every block anyway, a little is enough, and the rest holds more of them.
fn slack(room: u64, chosen: bool) -> u64 { (room / 8).min(if chosen { 32 << 20 } else { 256 << 20 }) }

/// How many bytes may be held now: the smaller of the two bounds, or `None` when there is neither.
fn room() -> Option<u64> { room_beside(0) }
/// The same with `extra` bytes about to be allocated for something else.
pub fn room_beside(extra: u64) -> Option<u64> {
    let (fixed, left) = (holding(|h| h.budget), crate::bound::weights_room(extra));
    fixed.into_iter().chain(left).min()
}

/// Whether what may be held of the model files is bounded, by itself or with the whole process.
pub fn bounded() -> bool { room().is_some() }

/// Bytes of weights the machine cannot take back at this moment: held, or named by commands in flight.
pub(crate) fn in_memory_now() -> u64 { holding(|h| h.bytes) + SLOTS.load(std::sync::atomic::Ordering::Relaxed) + crate::bound::let_go_in_flight() }

/// Bytes of device buffers with places for experts copied from a model file (`crate::dtype::q4x::slots`).
static SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// One model's places take `now` bytes and no longer `before`.
pub(crate) fn slots_take(before: u64, now: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    SLOTS.fetch_add(now, Relaxed);
    SLOTS.fetch_sub(before, Relaxed);
}
/// `uses` picked experts, of which `copied` had to be copied into a place first.
pub(crate) fn chose(uses: usize, copied: usize, bytes: u64) { holding(|h| { h.uses += uses as u64; h.adopted += copied as u64; h.adopted_bytes += bytes; }); }
/// Tokens fed so far ([`tick`]).
pub(crate) fn tokens_fed() -> u64 { holding(|h| h.tokens) }

/// Fill `to` from byte `off` of a file on, whatever other threads read of it.
pub(crate) fn read_at(file: &std::fs::File, to: &mut [u8], off: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::read_exact_at(file, to, off);
    #[cfg(windows)]
    {
        let mut at = 0;
        while at < to.len() {
            match std::os::windows::fs::FileExt::seek_read(file, &mut to[at..], off + at as u64)? { 0 => return Err(std::io::ErrorKind::UnexpectedEof.into()), n => at += n }
        }
        return Ok(());
    }
    #[cfg(not(any(unix, windows)))]
    { let _ = (file, to, off); Err(std::io::ErrorKind::Unsupported.into()) }
}
/// With `FERRIC_FILE_SHORT`: the system does not keep these bytes of a file it has just read.
pub(crate) fn forget(file: &std::fs::File, off: u64, len: u64) {
    if !short() { return; }
    #[cfg(target_os = "linux")]
    // SAFETY: advice about an open file; it touches no memory of this process.
    unsafe { libc::posix_fadvise(std::os::fd::AsRawFd::as_raw_fd(file), off as i64, len as i64, libc::POSIX_FADV_DONTNEED); }
    #[cfg(not(target_os = "linux"))]
    let _ = (file, off, len);
}

/// Hold no more than there is room for beside `extra` bytes about to be allocated. Returns how much of what was let
/// go may still be in use beside what is held, `None` for no bound.
pub(crate) fn shrink_to_room(extra: u64) -> Option<u64> {
    let room = crate::bound::weights_room(extra)?;
    let (out, held) = holding(|h| (h.down_to(room, 0), h.bytes));
    if !out.is_empty() { crate::bound::let_go(out.iter().map(|v| v.bytes).sum()); }
    for v in &out { let_go(v); }
    Some(room.saturating_sub(held))
}

/// Make room for `bytes` that span `using` is about to adopt. Returns how much there is in all, `None` for no bound.
fn make_room(ctx: &Context, using: u64, bytes: u64, chosen: bool) -> Option<u64> {
    let room = room()?;
    let slack = slack(room, chosen);
    let (out, held) = holding(|h| (h.down_to((room - slack).saturating_sub(bytes), using), h.bytes));
    if !out.is_empty() { crate::bound::let_go(out.iter().map(|v| v.bytes).sum()); }
    for v in &out { let_go(v); }
    crate::bound::drain(ctx, room.saturating_sub(held + bytes), slack / 2);
    Some(room)
}

/// A use count that halves every [`HALF_LIFE`] tokens, kept as its base-2 logarithm at token zero, so
/// that nothing has to be aged: two counts compare the same way whenever they are compared.
pub(crate) fn used_again(score: f64, tokens: u64, uses: usize) -> f64 {
    let now = tokens as f64 / HALF_LIFE + (uses.max(1) as f64).log2();
    let (hi, lo) = if score > now { (score, now) } else { (now, score) };
    hi + (1.0 + (lo - hi).exp2()).log2()
}

fn holding<R>(f: impl FnOnce(&mut Holding) -> R) -> R {
    let mut g = HOLDING.lock().unwrap_or_else(|e| e.into_inner());
    let h = g.get_or_insert_with(Holding::default);
    if !h.budget_read {
        h.budget_read = true;
        h.budget = std::env::var("FERRIC_FILE_BUDGET_MB").ok().and_then(|s| s.parse::<u64>().ok()).map(|mb| mb << 20);
    }
    f(h)
}

/// Bound the bytes of file-backed weights held as device buffers (`None`: no bound). Also settable
/// once from `FERRIC_FILE_BUDGET_MB`. A weight in use is never let go, so the working set of one
/// multiply always fits whatever the bound. Weights already held stay as they are: set the bound before
/// the first multiply, or [`release_all`] after it. [`crate::bound`] bounds the whole process instead,
/// weights included; with both set the smaller room counts.
pub fn set_budget(bytes: Option<u64>) { holding(|h| { h.budget_read = true; h.budget = bytes; }); }

/// And that bound, if there is one.
pub fn budget() -> Option<u64> { holding(|h| h.budget) }

/// `(bytes held as device buffers now, spans let go so far)`. Reporting only.
pub fn held() -> (u64, u64) { holding(|h| (h.bytes + SLOTS.load(std::sync::atomic::Ordering::Relaxed), h.releases)) }

/// What holding has done since the process started. Reporting only.
#[derive(Debug, Clone, Copy, Default)]
pub struct HeldStats {
    pub bytes: u64, pub spans: usize, pub pinned_bytes: u64, pub let_go: u64,
    /// Uses of a chosen expert's span, and how many of them had to adopt it first.
    pub chosen_uses: u64, pub chosen_adopted: u64, pub chosen_adopted_bytes: u64,
}
pub fn held_stats() -> HeldStats {
    holding(|h| HeldStats { bytes: h.bytes + SLOTS.load(std::sync::atomic::Ordering::Relaxed), spans: h.held.len(), pinned_bytes: h.pinned, let_go: h.releases,
                            chosen_uses: h.uses, chosen_adopted: h.adopted, chosen_adopted_bytes: h.adopted_bytes })
}

/// A model has been fed `tokens` more tokens. Experts' use counts fade by this clock; a runtime that
/// never calls it gets plain counts.
pub fn tick(tokens: usize) { holding(|h| h.tokens += tokens as u64); }

/// Bring in the bytes of the given spans that are not in memory, all of them at once, before the
/// kernels that read them are recorded.
///
/// The router has just named a layer's experts, so their bytes are known to be needed and nothing
/// else has asked for them. Left to the graphics unit, a missing page is read when its buffer is
/// first used, one buffer after the other; the drive serves many requests at once far faster than
/// one at a time. Changes no result. `FERRIC_FILE_ASK=off` leaves it to the graphics unit.
///
/// ⭐ Asking whether a span is in memory is not free (about 25 µs, and Qwen4 uses 960 a token: 12% of
/// a token when all of them are in memory). So every span is asked about at its first use, and after
/// that one in [`SAMPLE`] is, until one is found missing; then all of them are for the next
/// [`ALERT`], which on a machine short of memory is always. A held span is asked about like any other:
/// a buffer that has not been used for a while does not keep its pages (docs/FILE-WEIGHTS.md).
pub fn bring_in<'a>(spans: impl Iterator<Item = &'a QFile>) {
    read_together(spans.filter(|w| w.is_missing()).map(|w| (&w.map, w.off, w.len)).collect());
}

/// Read these ranges into memory, up to twelve at a time.
fn read_together(missing: Vec<(&Arc<FileMap>, u64, usize)>) {
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..missing.len().min(12) {
            s.spawn(|| while let Some((map, off, len)) = missing.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) { map.read_in(*off, *len); });
        }
    });
}
static ASKED: Asking = Asking { left: std::sync::atomic::AtomicU32::new(0), n: std::sync::atomic::AtomicU32::new(0) };
/// With nothing missing lately, one span in this many is asked about.
const SAMPLE: u32 = 16;
/// After one was missing, this many are asked about whatever they answer: a few tokens' worth.
const ALERT: u32 = 4096;
struct Asking { left: std::sync::atomic::AtomicU32, n: std::sync::atomic::AtomicU32 }
/// Subtract one from `left` when it is still positive. Returns whether a count was taken.
fn decrement_if_positive(left: &std::sync::atomic::AtomicU32) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let mut n = left.load(Relaxed);
    while n > 0 {
        match left.compare_exchange_weak(n, n - 1, Relaxed, Relaxed) {
            Ok(_) => return true,
            Err(actual) => n = actual,
        }
    }
    false
}
impl Asking {
    fn worth_it(&self, first_use: bool) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        // `AtomicU32::try_update` is the same decrement, and is stable on the workspace toolchain.
        // Kani 0.67 ships rustc 1.93, which still gates `try_update` behind `atomic_try_update`, so
        // `cargo kani -p ferric-llama` failed to compile this crate before any harness ran.
        first_use || decrement_if_positive(&self.left) || self.n.fetch_add(1, Relaxed).is_multiple_of(SAMPLE)
    }
}

/// Let go of every held span, wait for the device to finish with them, and hand their pages back
/// to the system. Weights stay usable: the next multiply re-adopts what it needs.
pub fn release_all(ctx: &Context) {
    let all: Vec<Held> = holding(|h| {
        h.bytes = 0; h.pinned = 0; h.chosen.clear(); h.ring.clear(); h.kept.clear(); h.releases += h.held.len() as u64;
        h.held.drain().map(|(_, v)| v).collect()
    });
    for v in &all { let_go(v); }
    // A buffer still pins its pages until the device has destroyed it, so wait before asking.
    crate::device_sync(ctx);
    for v in &all { v.map.page_out(v.off, v.len); }
}

/// Push the pages of every span let go since the last call out of memory, and return their bytes.
/// Without this they stay as file cache until the system wants the room; with it, called between
/// tokens, what the weights take of the machine is the bound and no more. The first call only starts
/// the record. For measuring a machine that has no room for the rest (`examples/file_experts.rs`).
pub fn hand_back(ctx: &Context) -> u64 {
    let gone = holding(|h| h.gone.replace(Default::default())).unwrap_or_default();
    if gone.is_empty() { return 0; }
    // A buffer still being read keeps its pages: let the device finish with them first.
    crate::device_sync(ctx);
    gone.values().map(|(map, off, len)| { map.page_out(*off, *len); *len as u64 }).sum()
}

/// `FERRIC_FILE_SHORT`: a machine with no room for what is not held, for measuring. The model file starts out
/// of memory, and whenever the device has nothing to do the pages of every span let go since are pushed
/// out, so the next use of any of them reads the drive.
fn short() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FERRIC_FILE_SHORT").is_some())
}
pub(crate) fn push_out_what_is_gone() {
    if !short() { return; }
    for (map, off, len) in holding(|h| h.gone.replace(Default::default())).unwrap_or_default().values() { map.page_out(*off, *len); }
}

fn let_go(v: &Held) {
    if let Some(slot) = v.slot.upgrade() { *slot.lock().unwrap_or_else(|e| e.into_inner()) = None; }
}

/// A quantized weight matrix read where the file stores it, in the file's own block layout.
pub struct QFile {
    ctx: Arc<Context>,
    map: Arc<FileMap>,
    off: u64,
    len: usize,
    copied: bool,
    slot: Slot,
    id: u64,
    /// One expert of a mixture: used when the router chooses it, not every token.
    chosen: bool,
    /// Asked about before ([`Self::is_missing`]).
    used: std::sync::atomic::AtomicBool,
    /// [`used_again`]'s score, as bits. Kept here, not with the span, so it outlives letting go.
    score: std::sync::atomic::AtomicU64,
    ggml_type: u32,
    pub rows: usize,
    pub cols: usize,
}

impl QFile {
    /// Whether `ggml_type` has a file-backed kernel. Others still take the copying path.
    pub fn supports(ggml_type: u32) -> bool { crate::dtype::q_file_block(ggml_type).is_some() }

    fn make(ctx: &Arc<Context>, map: &Arc<FileMap>, off: u64, ggml_type: u32, rows: usize, cols: usize, copied: bool) -> Option<QFile> {
        let (per, bytes) = crate::dtype::q_file_block(ggml_type)?;
        if cols % per != 0 { return None; }
        let held = s_bytes(map, off, rows * (cols / per) * bytes);
        crate::survey::left_in_file(held, held);
        Some(QFile { ctx: ctx.clone(), map: map.clone(), off, len: rows * (cols / per) * bytes, copied,
                     slot: Arc::new(std::sync::Mutex::new(None)),
                     id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed), chosen: false, used: false.into(),
                     score: std::sync::atomic::AtomicU64::new(f64::NEG_INFINITY.to_bits()), ggml_type, rows, cols })
    }
    /// `off` is the tensor's absolute offset in the file (`GgufSource::tensor_file_range`). Nothing
    /// is adopted until the first multiply.
    pub fn new(ctx: &Arc<Context>, map: &Arc<FileMap>, off: u64, ggml_type: u32, rows: usize, cols: usize) -> Option<QFile> {
        Self::make(ctx, map, off, ggml_type, rows, cols, false)
    }
    /// The same weight and kernel with the bytes copied once (see [`span_copied`]).
    pub fn new_copied(ctx: &Arc<Context>, map: &Arc<FileMap>, off: u64, ggml_type: u32, rows: usize, cols: usize) -> Option<QFile> {
        Self::make(ctx, map, off, ggml_type, rows, cols, true)
    }
    /// A run of the file's bytes, whatever they mean, held as weights are: for a runtime with kernels of its
    /// own ([`Self::bind`]).
    pub fn bytes(ctx: &Arc<Context>, map: &Arc<FileMap>, off: u64, len: usize) -> QFile {
        crate::survey::left_in_file(s_bytes(map, off, len), s_bytes(map, off, len));
        QFile { ctx: ctx.clone(), map: map.clone(), off, len, copied: false, slot: Arc::new(std::sync::Mutex::new(None)),
                id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed), chosen: false, used: false.into(),
                score: std::sync::atomic::AtomicU64::new(f64::NEG_INFINITY.to_bits()), ggml_type: u32::MAX, rows: 0, cols: 0 }
    }
    /// The device buffer these bytes are in, and where in it they start, adopting them if they are not held.
    /// `uses`: how many rows are about to be multiplied by them.
    pub fn bind(&self, uses: usize) -> (Arc<wgpu::Buffer>, u32) { let (b, at, _) = self.hold(uses); (b, at) }

    /// This weight is one expert of a mixture: a router chooses when it is used. It is held by how
    /// often it is chosen and goes before any weight every token uses.
    pub fn chosen(mut self) -> QFile {
        self.chosen = true;
        crate::survey::is_an_expert(s_bytes(&self.map, self.off, self.len));
        self
    }
    /// Where the weight lies: `(file, offset, bytes)`.
    pub fn range(&self) -> (&Arc<FileMap>, u64, usize) { (&self.map, self.off, self.len) }
    /// The device buffer for this weight, adopting it if it is not held, and letting other spans go
    /// if that puts the total past the budget. Returns `(buffer, byte offset inside it, in place)`.
    /// `uses` is how many rows this multiply runs, which is how many times a router chose it.
    fn hold(&self, uses: usize) -> (Arc<wgpu::Buffer>, u32, bool) {
        let bytes = s_bytes(&self.map, self.off, self.len);
        let mut room = None;
        if self.slot.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
            room = make_room(&self.ctx, self.id, bytes, self.chosen);
            if !self.chosen { self.read_again(); }
        }
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let fresh = slot.is_none();
        if fresh {
            *slot = Some(if self.copied { span_copied(&self.ctx, &self.map, self.off, self.len) }
                         else { span(&self.ctx, &self.map, self.off, self.len) });
        }
        let s = slot.as_ref().expect("just filled");
        let out = (s.buf.clone(), s.base, s.in_place);
        drop(slot);
        // ⭐ READ AHEAD. A page the graphics unit touches that is not in memory stalls the whole
        // pipeline while it is read (an outside measurement: ~60 ms a layer against 0.065 ms when the
        // pages were asked for first). A dense model uses its weights in the same order every token,
        // so the weight used after this one LAST time is the one to ask the system for now, while
        // this one computes. Asking is a hint: it moves no data here and changes no result.
        //
        // ⛔ OFF UNLESS `FERRIC_FILE_AHEAD` IS SET: MEASURED, AND IT BOUGHT NOTHING. Ternary-Bonsai-2.5
        // 27B (7.15 GB) on an M3 Ultra, every weight page pushed out, then the first token from the
        // drive, two runs each way taken in turn: 1894 and 2095 ms without, 2580 and 2439 ms with.
        // That first token reads 6.7 GB in about two seconds, which is the drive's own rate (the file
        // was on an external volume): the drive was already the bound, and a hint adds no bandwidth.
        // Nor in the case it was kept for, a machine short of memory in steady state, where each token
        // reads part of the model again: 0.55 tokens/s with, 0.64 without (held to 3 GB in all, what is let go
        // pushed out). What helped there is reading a missing weight in pieces side by side ([`Self::read_again`]).
        if ahead() {
            if fresh { self.map.will_need(self.off, self.len); }
            let next = holding(|h| {
                if let Some(prev) = h.last.replace(self.id) {
                    if prev != self.id { h.after.insert(prev, (self.id, self.map.clone(), self.off, self.len)); }
                }
                h.after.get(&self.id).filter(|(id, ..)| !h.held.contains_key(id)).map(|(_, m, o, l)| (m.clone(), *o, *l))
            });
            if let Some((m, o, l)) = next { m.will_need(o, l); }
        }
        let limit = room.map(|r| (r - slack(r, false)) / 4 * 3);
        holding(|h| {
            h.clock += 1;
            let mut class = Class::Ring(h.clock);
            if self.chosen {
                let old = f64::from_bits(self.score.load(std::sync::atomic::Ordering::Relaxed));
                let score = used_again(old, h.tokens, uses).to_bits();
                self.score.store(score, std::sync::atomic::Ordering::Relaxed);
                class = Class::Chosen(score, h.clock);
                h.uses += 1;
                if !fresh { h.touch(self.id, score, h.clock); }
            }
            if !fresh { return; }
            if self.chosen { h.adopted += 1; h.adopted_bytes += bytes; }
            // Kept while such spans stay inside three quarters of the room.
            else if limit.is_none_or(|l| h.pinned + bytes <= l) { class = Class::Pinned(h.clock); }
            h.enter(self.id, Held { slot: Arc::downgrade(&self.slot), map: self.map.clone(), off: self.off, len: self.len, bytes, class });
        });
        // `FERRIC_FILE_STATS`: a line on stderr now and then, for a run that wants to see the bound work.
        if fresh && stats() {
            static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let (held, let_go_n, spans) = holding(|h| (h.bytes, h.releases, h.held.len()));
            if let_go_n >= SAID.load(std::sync::atomic::Ordering::Relaxed) + 256 {
                SAID.store(let_go_n, std::sync::atomic::Ordering::Relaxed);
                eprintln!("  file weights: {:.2} GB held in {spans} spans; {let_go_n} let go and re-adopted so far", held as f64 / (1u64 << 30) as f64);
            }
        }
        out
    }
    /// Whether some of these bytes are not in memory, as far as it is worth asking ([`bring_in`]).
    fn is_missing(&self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let first = !self.used.swap(true, Relaxed);
        if !*ON.get_or_init(|| std::env::var("FERRIC_FILE_ASK").as_deref() != Ok("off")) || !ASKED.worth_it(first) { return false; }
        let gone = self.map.resident(self.off, self.len) < self.map.pages(self.off, self.len).1;
        // A first use says nothing about whether the system is taking pages back.
        if gone && !first { ASKED.left.store(ALERT, Relaxed); }
        gone
    }

    /// A weight every token uses, let go because there was no room to keep it, is about to be adopted again: if
    /// its pages have been taken back in the meantime they are read now, in pieces side by side. Left to the
    /// graphics unit they are read as it meets them, 3.3 GB a second against 4.6 (M3 Ultra, its own drive).
    fn read_again(&self) {
        const PIECE: usize = 4 << 20;
        if !self.used.load(std::sync::atomic::Ordering::Relaxed) { self.used.store(true, std::sync::atomic::Ordering::Relaxed); return; }
        if self.is_missing() {
            read_together((0..self.len).step_by(PIECE).map(|at| (&self.map, self.off + at as u64, PIECE.min(self.len - at))).collect());
        }
    }
    pub fn in_place(&self) -> bool { self.hold(1).2 }
    pub fn nbytes(&self) -> usize { self.len }
}

fn stats() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FERRIC_FILE_STATS").is_some())
}

fn ahead() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FERRIC_FILE_AHEAD").is_some())
}

fn s_bytes(map: &FileMap, off: u64, len: usize) -> u64 { map.pages(off, len).1 as u64 }

impl Drop for QFile {
    fn drop(&mut self) {
        holding(|h| { h.after.remove(&self.id); h.leave(self.id); });
    }
}

impl Tensor {
    /// `x · Wᵀ` on a file-backed weight. Same kernel text and summation order as the format's
    /// portable `matmul_q*`, so the result is bit-identical to it.
    pub fn matmul_q_file(&self, w: &QFile) -> Tensor { self.matmul_q_file_as(w, None) }

    /// [`Self::matmul_q_file`] with the kernel's shell given: `Some(false)` sums each output in one
    /// thread, first block to last; `None` picks as the packed multiply does.
    pub(crate) fn matmul_q_file_as(&self, w: &QFile, split: Option<bool>) -> Tensor {
        assert_eq!(self.shape[1], w.cols, "inner dim mismatch: x[..,{}] vs W[..,{}]", self.shape[1], w.cols);
        let (buf, base, _) = w.hold(self.shape[0]);
        self.matmul_q_bound_as(&buf, base, w.ggml_type, w.rows, split)
    }

    /// `x · Wᵀ` where `W` starts `at` bytes into a buffer that holds file bytes ([`Span::buf`]). A
    /// buffer may hold more than the weight: `examples/file_experts.rs` uses that to measure one
    /// span over a whole layer's experts against one span per expert.
    pub fn matmul_q_bound(&self, buf: &wgpu::Buffer, at: u32, ggml_type: u32, w_rows: usize) -> Tensor {
        self.matmul_q_bound_as(buf, at, ggml_type, w_rows, None)
    }
    fn matmul_q_bound_as(&self, buf: &wgpu::Buffer, at: u32, ggml_type: u32, w_rows: usize, split: Option<bool>) -> Tensor {
        let x = self.contiguous();
        let (rows, inn) = (x.shape[0], x.shape[1]);
        let out = empty(&self.ctx, rows * w_rows);
        let base = kernel_offset(ggml_type, at);
        let (grid, rs, src, label) = crate::dtype::q_file_plan(&self.ctx, split, ggml_type, rows, w_rows, inn, base);
        // The file buffer is bound at both weight slots; the kernel finds header and codes inside
        // the one block. The bind group keeps the buffer alive until the dispatch has run, so a
        // span let go right after this call is still read correctly.
        let info = unibuf(&self.ctx, &[rows as u32, w_rows as u32, inn as u32, rs, base, 0, 0, 0]);
        if matches!(ggml_type, 1 | 30) {
            // The 16-bit kernels have one weight slot.
            run(&self.ctx, &src, label, &[x.buf.as_ref(), buf, &out, &info], grid);
        } else {
            run(&self.ctx, &src, label, &[x.buf.as_ref(), buf, buf, &out, &info], grid);
        }
        Tensor::from_parts(&self.ctx, out, vec![rows, w_rows])
    }

    /// `x · [A; B]ᵀ` for a weight whose rows lie in two spans of the file: one multiply, `A`'s outputs
    /// then `B`'s. Bit-identical to the same bytes fused into one packed weight. `None` when the
    /// two differ in format or width, or the format has no such kernel; the caller then multiplies
    /// twice and joins the halves, which is the same bits again.
    pub(crate) fn matmul_q_file_pair(&self, a: &QFile, b: &QFile, split: Option<bool>) -> Option<Tensor> {
        if a.ggml_type != b.ggml_type || a.cols != b.cols { return None; }
        let (rows, inn, n_out) = (self.shape[0], a.cols, a.rows + b.rows);
        let (grid, rs, src, label) = crate::dtype::q_file_pair_plan(&self.ctx, split, a.ggml_type, rows, n_out, inn)?;
        let x = self.contiguous();
        assert_eq!(inn, x.shape[1], "inner dim mismatch: x[..,{}] vs W[..,{inn}]", x.shape[1]);
        let out = empty(&self.ctx, rows * n_out);
        let ((ba, oa, _), (bb, ob, _)) = (a.hold(rows), b.hold(rows));
        let info = unibuf(&self.ctx, &[rows as u32, n_out as u32, inn as u32, rs,
                                       kernel_offset(a.ggml_type, oa), kernel_offset(a.ggml_type, ob), a.rows as u32, 0]);
        run(&a.ctx, &src, label, &[x.buf.as_ref(), ba.as_ref(), bb.as_ref(), &out, &info], grid);
        Some(Tensor::from_parts(&self.ctx, out, vec![rows, n_out]))
    }
}

/// Whole-word blocks are indexed by word, the others by byte (see `q_file_plan`).
fn kernel_offset(ggml_type: u32, base: u32) -> u32 { if matches!(ggml_type, 1 | 30 | 12 | 13 | 23) { base / 4 } else { base } }

/// What this process is charged for, in bytes, the weights of [`held`] aside. `None` where it cannot be told.
///
/// - macOS: the figure Activity Monitor shows as Memory. Clean file pages are not in it, which is the point of
///   this module, and an adopted weight is nothing else.
/// - Linux: its own memory (anonymous, shared and swapped out; file pages are the system's to take back) and its
///   device buffers. A device that shares the machine's memory takes them from the same place, and the process's
///   resident size says nothing about them, so the driver is asked (`fdinfo`), or where it does not say (NVIDIA's), the
///   graphics layer is: what it has taken from the driver, with [`watch`] called first. A held weight is a copy
///   there and part of that, so it is taken off.
pub fn footprint() -> Option<u64> {
    let slots = SLOTS.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(target_os = "macos")]
    unsafe {
        let mut ri: libc::rusage_info_v2 = std::mem::zeroed();
        let rc = libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V2, &mut ri as *mut _ as *mut libc::rusage_info_t);
        if rc == 0 { return Some(ri.ri_phys_footprint.saturating_sub(slots)); }
    }
    #[cfg(target_os = "linux")]
    { let _ = slots; return Some((linux::own()? + linux::device()?).saturating_sub(in_memory_now())); }
    #[allow(unreachable_code)]
    { let _ = slots; None }
}

/// Take what the graphics layer has allocated on this device for what [`footprint`] cannot ask a driver. One device a
/// process.
pub fn watch(ctx: &Context) {
    #[cfg(target_os = "linux")]
    let _ = linux::DEVICE.set((ctx.device.clone(), ctx.adapter_name.contains("llvmpipe")));
    #[cfg(not(target_os = "linux"))]
    let _ = ctx;
}

#[cfg(target_os = "linux")]
mod linux {
    /// And whether it is the processor, whose buffers are the process's own memory.
    pub static DEVICE: std::sync::OnceLock<(wgpu::Device, bool)> = std::sync::OnceLock::new();

    /// The sum of the `kB` lines of `text` that start with one of `names`.
    pub fn kb(text: &str, names: &[&str]) -> u64 {
        text.lines().filter_map(|l| l.split_once(':')).filter(|(k, _)| names.contains(k))
            .filter_map(|(_, v)| v.split_whitespace().next()?.parse::<u64>().ok()).sum::<u64>() * 1024
    }
    /// The process's own memory.
    pub fn own() -> Option<u64> { Some(kb(&std::fs::read_to_string("/proc/self/status").ok()?, &["RssAnon", "RssShmem", "VmSwap"])) }

    /// What a driver says of one open device: which client of it this is, and the memory of its buffers wherever that
    /// lies now. `None`: not a device, or one whose driver does not say.
    pub fn client(fdinfo: &str) -> Option<(String, u64)> {
        let id = |k: &str| fdinfo.lines().find_map(|l| l.strip_prefix(k)).map(|v| v.trim().to_string());
        let (dev, client) = (id("drm-pdev:").unwrap_or_default(), id("drm-client-id:")?);
        const OLD: [&str; 3] = ["drm-memory-vram", "drm-memory-gtt", "drm-memory-cpu"];
        const NEW: [&str; 6] = ["drm-resident-vram", "drm-resident-gtt", "drm-resident-cpu", "drm-resident-system", "drm-resident-system0", "drm-resident-vram0"];
        let names: &[&str] = if fdinfo.contains(OLD[1]) { &OLD } else if fdinfo.contains("drm-resident-") { &NEW } else { return None };
        Some((format!("{dev} {client}"), kb(fdinfo, names)))
    }
    pub fn device() -> Option<u64> {
        if DEVICE.get().is_some_and(|d| d.1) { return Some(0); }
        // Descriptors of one client all say the same. Which ones they are does not change once the device is open.
        static OPEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
        let mut open = OPEN.lock().unwrap_or_else(|e| e.into_inner());
        if open.is_empty() {
            let mut seen = std::collections::HashSet::new();
            for f in std::fs::read_dir("/proc/self/fdinfo").ok()?.flatten() {
                let path = f.path().to_string_lossy().into_owned();
                if let Some((id, _)) = std::fs::read_to_string(&path).ok().and_then(|t| client(&t)) && seen.insert(id) { open.push(path); }
            }
        }
        if !open.is_empty() { return open.iter().map(|p| Some(client(&std::fs::read_to_string(p).ok()?)?.1)).sum(); }
        Some(DEVICE.get()?.0.generate_allocator_report()?.total_reserved_bytes)
    }
}

/// Bytes this process has read from storage so far (macOS and Linux). `None` where not wired.
pub fn storage_read() -> Option<u64> {
    #[cfg(target_os = "macos")]
    unsafe {
        let mut ri: libc::rusage_info_v2 = std::mem::zeroed();
        let rc = libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V2, &mut ri as *mut _ as *mut libc::rusage_info_t);
        if rc == 0 { return Some(ri.ri_diskio_bytesread); }
    }
    #[cfg(target_os = "linux")]
    { return std::fs::read_to_string("/proc/self/io").ok()?.lines().find_map(|l| l.strip_prefix("read_bytes: "))?.trim().parse().ok(); }
    #[allow(unreachable_code)]
    None
}

#[cfg(test)]
mod holding_tests {
    use super::*;

    /// As an AMD driver writes it (kernel 7.0), and as others do.
    #[cfg(target_os = "linux")]
    #[test]
    fn what_a_driver_says_a_process_takes() {
        let amd = "pos:\t0\nflags:\t02100002\ndrm-driver:\tamdgpu\ndrm-client-id:\t2087\ndrm-pdev:\t0000:c2:00.0\n\
                   drm-total-vram:\t24327460 KiB\ndrm-resident-vram:\t335544 KiB\ndrm-memory-vram:\t1000 KiB\ndrm-memory-gtt: \t2000 KiB\ndrm-memory-cpu: \t30 KiB\n";
        assert_eq!(linux::client(amd), Some(("0000:c2:00.0 2087".to_string(), 3030 * 1024)));
        let other = "drm-client-id:\t7\ndrm-total-system0:\t900 KiB\ndrm-resident-system0:\t800 KiB\n";
        assert_eq!(linux::client(other), Some((" 7".to_string(), 800 * 1024)));
        assert_eq!(linux::client("drm-driver:\tnvidia-drm\ndrm-client-id:\t3\n"), None);
        assert_eq!(linux::client("pos:\t0\nmnt_id:\t12\n"), None);
        assert_eq!(linux::kb("VmRSS:\t  500 kB\nRssAnon:\t  300 kB\nVmSwap:\t  7 kB\n", &["RssAnon", "RssShmem", "VmSwap"]), 307 * 1024);
    }

    /// A use count kept as a logarithm orders experts exactly as a count that is halved every
    /// [`HALF_LIFE`] tokens would.
    #[test]
    fn the_faded_count_orders_as_the_plain_one_does() {
        // (token, uses) for a few experts; the plain count is the sum of uses faded to `now`
        let runs: [&[(u64, usize)]; 5] = [&[(0, 9)], &[(40, 1), (41, 1)], &[(0, 1), (16, 1), (32, 1), (48, 1)], &[(50, 1)], &[(0, 400)]];
        let now = 60u64;
        let plain = |r: &[(u64, usize)]| r.iter().map(|&(t, u)| u as f64 * (-((now - t) as f64) / HALF_LIFE).exp2()).sum::<f64>();
        let kept = |r: &[(u64, usize)]| r.iter().fold(f64::NEG_INFINITY, |s, &(t, u)| used_again(s, t, u));
        for a in runs { for b in runs {
            assert_eq!(plain(a).partial_cmp(&plain(b)), kept(a).partial_cmp(&kept(b)), "{a:?} against {b:?}");
        } }
        // and as an integer key: the scores are never negative, so their bits order as they do
        assert!(used_again(f64::NEG_INFINITY, 0, 1) >= 0.0);
        assert!(used_again(f64::NEG_INFINITY, 1 << 40, 1).to_bits() > used_again(f64::NEG_INFINITY, 0, 1).to_bits());
    }

    /// Room is made by the least-used expert first, then by the oldest of the ring, then by what was kept
    /// last, never by the one in use; the running totals come back to nothing.
    #[test]
    fn room_is_made_by_experts_then_the_ring_then_what_was_kept_last() {
        let map = FileMap::open(std::env::current_exe().expect("this program")).expect("map it");
        let v = |class| Held { slot: std::sync::Weak::new(), map: map.clone(), off: 0, len: 1, bytes: 10, class };
        let mut h = Holding::default();
        h.enter(1, v(Class::Pinned(1)));
        h.enter(2, v(Class::Ring(7)));
        h.enter(3, v(Class::Ring(5)));
        h.enter(4, v(Class::Chosen(100, 1)));
        h.enter(5, v(Class::Chosen(90, 2)));
        h.enter(6, v(Class::Chosen(90, 3)));
        assert_eq!((h.bytes, h.pinned), (60, 10));
        h.touch(5, 200, 9); // chosen again: now the most used
        h.enter(7, v(Class::Pinned(8)));
        let mut out = Vec::new();
        while let Some(id) = h.next_out(3) { h.leave(id).expect("held"); out.push(id); }
        assert_eq!(out, [6, 4, 5, 2, 7, 1], "span 3 is in use; what is kept goes last, the last one kept first");
        assert_eq!((h.bytes, h.pinned), (10, 0));
        h.leave(3);
        assert_eq!((h.bytes, h.pinned, h.chosen.len(), h.ring.len(), h.kept.len()), (0, 0, 0, 0, 0));
        assert!(h.leave(1).is_none());
        for (i, class) in [Class::Pinned(1), Class::Ring(2), Class::Chosen(9, 3)].into_iter().enumerate() { h.enter(i as u64, v(class)); }
        assert_eq!(h.down_to(10, 1).len(), 2, "down to one span's bytes");
        assert_eq!((h.bytes, h.held.contains_key(&1)), (10, true), "the one in use stays");
    }

    /// Whether a span is in memory is asked at its first use and one time in [`SAMPLE`] after that,
    /// and every time for a while once something was missing.
    #[test]
    fn residency_is_asked_about_rarely_until_something_is_missing() {
        let a = Asking { left: 0.into(), n: 0.into() };
        assert!((0..100).all(|_| a.worth_it(true)));
        assert_eq!((0..SAMPLE * 10).filter(|_| a.worth_it(false)).count(), 10);
        a.left.store(ALERT, std::sync::atomic::Ordering::Relaxed);
        assert!((0..ALERT).all(|_| a.worth_it(false)));
        assert_eq!((0..SAMPLE * 10).filter(|_| a.worth_it(false)).count(), 10);
    }

    /// A read brings a range in; asking for a range past the end stops quietly at the end.
    #[test]
    fn reading_a_range_in_leaves_it_in_memory() {
        let map = FileMap::open(std::env::current_exe().expect("this program")).expect("map it");
        let n = (map.page() * 4).min(map.len());
        map.read_in(0, n);
        assert!(map.resident(0, n) >= n / map.page() * map.page());
        map.read_in(map.len() as u64 - 1, map.page());
    }
}
