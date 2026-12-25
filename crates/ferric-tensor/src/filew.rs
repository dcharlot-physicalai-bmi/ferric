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
        Ok(Arc::new(FileMap { ptr: p as *mut u8, len, map_len, page }))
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
// pages KEEPS THEM IN MEMORY once a kernel has read it. With all 254 buffers alive, asking the system
// to drop the file's pages released 0.33 GB of 4.68 GB. So "the weights are only file pages" is true
// for what the process is charged, and NOT yet true for what the machine must hold: while a buffer
// lives, its pages are pinned.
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
// kept for good, and only the rest pass through the remaining quarter, oldest out first.
//
// Letting a span go does not ask for its pages back: the buffer may still be read by commands in
// flight, and once it is gone the pages are ordinary file cache that the system reclaims when it
// needs room, which is the system's decision to make. [`release_all`] is the explicit hand-back.

type Slot = Arc<std::sync::Mutex<Option<Span>>>;
struct Held { slot: std::sync::Weak<std::sync::Mutex<Option<Span>>>, map: Arc<FileMap>, off: u64, len: usize, bytes: u64, born: u64, pinned: bool }
#[derive(Default)]
struct Holding { clock: u64, bytes: u64, budget: Option<u64>, budget_read: bool, held: std::collections::HashMap<u64, Held>, releases: u64,
                 /// Which weight was used after which, as last seen: `id -> (next id, its file range)`.
                 after: std::collections::HashMap<u64, (u64, Arc<FileMap>, u64, usize)>, last: Option<u64> }
static HOLDING: std::sync::Mutex<Option<Holding>> = std::sync::Mutex::new(None);
static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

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
/// multiply always fits whatever the bound.
pub fn set_budget(bytes: Option<u64>) { holding(|h| { h.budget_read = true; h.budget = bytes; }); }

/// `(bytes held as device buffers now, spans let go so far)`. Reporting only.
pub fn held() -> (u64, u64) { holding(|h| (h.bytes, h.releases)) }

/// Let go of every held span, wait for the device to finish with them, and hand their pages back
/// to the system. Weights stay usable: the next multiply re-adopts what it needs.
pub fn release_all(ctx: &Context) {
    let all: Vec<Held> = holding(|h| { h.bytes = 0; h.releases += h.held.len() as u64; h.held.drain().map(|(_, v)| v).collect() });
    for v in &all { let_go(v); }
    // A buffer still pins its pages until the device has destroyed it, so wait before asking.
    crate::device_sync(ctx);
    for v in &all { v.map.page_out(v.off, v.len); }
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
        Some(QFile { ctx: ctx.clone(), map: map.clone(), off, len: rows * (cols / per) * bytes, copied,
                     slot: Arc::new(std::sync::Mutex::new(None)),
                     id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed), ggml_type, rows, cols })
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
    /// The device buffer for this weight, adopting it if it is not held, and letting older spans go
    /// if that puts the total past the budget. Returns `(buffer, byte offset inside it, in place)`.
    fn hold(&self) -> (Arc<wgpu::Buffer>, u32, bool) {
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
        // Kept because the case it is for was not the one measured: a machine short of memory in
        // steady state, where each token re-reads part of the model and the read can hide behind
        // the previous weight's compute.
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
        let over: Vec<Held> = holding(|h| {
            if !fresh { return Vec::new(); }
            h.clock += 1;
            let bytes = s_bytes(&self.map, self.off, self.len);
            h.bytes += bytes;
            // Kept for good while the total stays inside three quarters of the bound.
            let pinned = h.budget.is_none_or(|b| h.bytes <= b / 4 * 3);
            h.held.insert(self.id, Held { slot: Arc::downgrade(&self.slot), map: self.map.clone(), off: self.off, len: self.len, bytes, born: h.clock, pinned });
            let mut gone = Vec::new();
            if let Some(budget) = h.budget {
                while h.bytes > budget {
                    // Oldest of the ring first; never a pinned span, never the one being used now.
                    let Some(id) = h.held.iter().filter(|(k, v)| **k != self.id && !v.pinned).min_by_key(|(_, v)| v.born).map(|(k, _)| *k) else { break };
                    let v = h.held.remove(&id).expect("just found");
                    h.bytes -= v.bytes; h.releases += 1;
                    gone.push(v);
                }
            }
            gone
        });
        // `FERRIC_FILE_STATS`: a line on stderr now and then, for a run that wants to see the bound work.
        if !over.is_empty() && std::env::var_os("FERRIC_FILE_STATS").is_some() {
            let (bytes, let_go_n, spans) = holding(|h| (h.bytes, h.releases, h.held.len()));
            if let_go_n % 256 < over.len() as u64 {
                eprintln!("  file weights: {:.2} GB held in {spans} spans; {let_go_n} let go and re-adopted so far", bytes as f64 / (1u64 << 30) as f64);
            }
        }
        for v in &over { let_go(v); }
        out
    }
    pub fn in_place(&self) -> bool { self.hold().2 }
    pub fn nbytes(&self) -> usize { self.len }
}

fn ahead() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FERRIC_FILE_AHEAD").is_some())
}

fn s_bytes(map: &FileMap, off: u64, len: usize) -> u64 { map.pages(off, len).1 as u64 }

impl Drop for QFile {
    fn drop(&mut self) {
        holding(|h| { h.after.remove(&self.id); if let Some(v) = h.held.remove(&self.id) { h.bytes -= v.bytes; } });
    }
}

impl Tensor {
    /// `x · Wᵀ` on a file-backed weight. Same kernel text and summation order as the format's
    /// portable `matmul_q*`, so the result is bit-identical to it.
    pub fn matmul_q_file(&self, w: &QFile) -> Tensor {
        let x = self.contiguous();
        let (rows, inn) = (x.shape[0], x.shape[1]);
        assert_eq!(inn, w.cols, "inner dim mismatch: x[..,{inn}] vs W[..,{}]", w.cols);
        let out = empty(&self.ctx, rows * w.rows);
        let (buf, base, _) = w.hold();
        // Whole-word blocks index by word, the others by byte (see `q_file_plan`).
        let base = if matches!(w.ggml_type, 1 | 30 | 12 | 13) { base / 4 } else { base };
        let (grid, rs, src, label) = crate::dtype::q_file_plan(&self.ctx, w.ggml_type, rows, w.rows, inn, base);
        // The file buffer is bound at both weight slots; the kernel finds header and codes inside
        // the one block. The bind group keeps the buffer alive until the dispatch has run, so a
        // span let go right after this call is still read correctly.
        let info = unibuf(&self.ctx, &[rows as u32, w.rows as u32, inn as u32, rs, base, 0, 0, 0]);
        if matches!(w.ggml_type, 1 | 30) {
            // The 16-bit kernels have one weight slot.
            run(&w.ctx, &src, label, &[x.buf.as_ref(), buf.as_ref(), &out, &info], grid);
        } else {
            run(&w.ctx, &src, label, &[x.buf.as_ref(), buf.as_ref(), buf.as_ref(), &out, &info], grid);
        }
        Tensor::from_parts(&self.ctx, out, vec![rows, w.rows])
    }
}

/// What this process is charged for, in bytes (macOS: the figure Activity Monitor shows as Memory).
/// Clean file pages are not in it — which is the point of this module. `None` where not wired.
pub fn footprint() -> Option<u64> {
    #[cfg(target_os = "macos")]
    unsafe {
        let mut ri: libc::rusage_info_v2 = std::mem::zeroed();
        let rc = libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V2, &mut ri as *mut _ as *mut libc::rusage_info_t);
        if rc == 0 { return Some(ri.ri_phys_footprint); }
    }
    None
}
