# File-backed weights

**Status: built and measured, off by default.** `ferric-serve --file-weights` (or
`FERRIC_FILE_WEIGHTS=auto`) turns it on where the machine adopts the file's pages in place, which
today is Metal. Code: `crates/ferric-tensor/src/filew.rs`, the kernel plans at the end of
`crates/ferric-tensor/src/dtype.rs`, the loader hook in `crates/ferric-llama/src/qwen35.rs`.

## What it is

A weight is a page-aligned span of the mapped model file, bound as a device buffer, and the kernel
reads the file's own block layout. Nothing is read into a `Vec`, repacked, or uploaded.

The packed path moves every weight three times (file → `Vec<u8>` → repacked `Vec<u32>` → device
buffer). On a machine where the processor and the graphics unit share one memory, all three copies
are of bytes that were already readable where they lay.

## What was measured

Every run compares each output **bit for bit** with the packed path
(`examples/file_weights.rs`). One differing bit is a failure.

| Machine | Model | Matrices | Outputs compared | Differ | In place |
|---|---|---|---|---|---|
| M3 Ultra, Metal | Qwen3-8B Q4_K_M (Q4_K, Q6_K) | 254 | 28,979,968 | 0 | 254 |
| M3 Ultra, Metal | Ternary-Bonsai-2.5-27B Q2_0 | 402 | 74,732,544 | 0 | 402 |
| M3 Ultra, Metal | Inkling-2-Mini UD-Q4_K_M (its Q8_0 matrices) | 146 | 11,273,856 | 0 | 146 |
| M3 Ultra, Metal | Qwen4-35B-A3B UD-Q4_K_M, two files (F16, BF16, Q5_K, Q8_0 matrices) | 453 | 32,571,592 | 0 | 453 |
| Ryzen AI Max+ 395, Vulkan | LFM3-1.7B Q8_0 | 154 | 12,049,328 | 0 | 0 (one copy) |
| Ryzen AI Max+ 395, Vulkan | Ternary-Bonsai-2.5-27B Q2_0 | 402 | 74,732,544 | 0 | 0 (one copy) |
| Ryzen AI Max+ 395, Vulkan | a 16-bit projector (F16) | 110 | 4,732,528 | 0 | 0 (one copy) |

Whole model, Qwen3-8B Q4_K_M on the M3 Ultra, greedy, same prompt (`examples/run_qwen3.rs`):

| | packed | file-backed |
|---|---|---|
| text | — | identical |
| load | 1.73 s | 0.074 s |
| peak charged to the process | 13.4 GB | 0.95 GB |
| per token | 30 ms | 32 ms |

Through the server, Ternary-Bonsai-2.5-27B Q2_0 on the M3 Ultra, temperature 0, 48 tokens, the second
of two identical requests (`scripts/file_weights_serve_check.sh`):

| | packed | file-backed | file-backed, 2 GB bound |
|---|---|---|---|
| text | — | identical | identical |
| ready after | 6 s | 1 s | 1 s |
| 48 tokens | 10.55 s | 10.77 s | 11.33 s |
| charged to the server | 7,632 MB | 1,125 MB | 1,112 MB |
| held as device buffers | all 7.2 GB | all 7.2 GB | 2.00 GB (29,440 spans let go and re-adopted) |

⚠ The times were taken on a shared machine and are indications. A run alone on the graphics unit was
refused twice (other programs were using it), so no figure here is a clean measurement.

Formats with a file-backed kernel: F16, BF16, Q2_0 (one scale per 128), mainline Q2_0 (two scales
per 128, the layout the Bonsai files use; this is the per-64-scale kernel the packed path does not
have), Q4_K, Q5_K, Q6_K, Q8_0. Every one of them has been checked on a real file. Anything else takes
the packed path, tensor by tensor, in the same model.

## Three findings that decide how to use it

### 1. Reading the file's pages costs nothing; the file's layout costs something

Three arms, taken in turn on the same tensor (`packed`, the file kernel on a copied buffer, the file
kernel on the file's own pages):

| Format | packed | file layout, copied | file layout, file's pages |
|---|---|---|---|
| Q4_K | 1.226 ms | 1.368 ms | 1.386 ms |
| Q6_K | 2.927 ms | 4.138 ms | 4.046 ms |
| Q8_0 | 1.210 ms | 1.451 ms | 1.463 ms |
| mainline Q2_0 | 2.023 ms | 2.176 ms | 2.181 ms |
| F16 (Vulkan) | 0.227 ms | 0.232 ms | 0.232 ms |
| Q5_K | 1.417 ms | 1.443 ms | 1.473 ms |
| BF16 | 0.329 ms | 0.346 ms | 0.348 ms |

So adopted pages are as fast as an ordinary buffer, and the cost is in the block layout: about 8% on
Q2_0, 12% on Q4_K, 20% on Q8_0, 40% on Q6_K, none on 16-bit.

**Not the cause** (both measured, neither moved the number): reading the offset once per kernel
instead of once per block, and writing the offset into the kernel text. The cause is still unknown.
Q6_K and Q8_0 blocks are not whole words (210 and 34 bytes), so every other block sits two bytes off
the word grid; that is the first thing to look at, and Q4_K's 12% says it is not the whole story.

### 2. On Metal, a buffer over file pages pins them while it lives

With all 254 buffers alive, asking the system for the file's pages back released 0.33 GB of 4.68 GB.
After letting the buffers go (and waiting for the device), the same request left 0.07 GB, and the
model then ran from the drive and produced the same tokens (`examples/file_weights_evict.rs`).

So "the weights are only file pages" is true for what the process is charged, and it becomes true
for what the machine must hold only when the buffers are bounded. `filew` therefore adopts lazily and
holds spans under a budget (`--file-budget-mb`, `FERRIC_FILE_BUDGET_MB`).

The policy is a **pinned prefix plus a ring**, for the reason `ferric-tier` gives: a dense model
touches its weights in the same order every token, so a least-recently-used rule lets go of each
span just before it is needed again. Measured that way first (1 GB bound on 4.68 GB): 6,547
re-adoptions over 24 tokens and 838 ms a token against 33. Under the pinned prefix, the first spans
adopted (three quarters of the bound) are never let go.

The same on a recent model, Ternary-Bonsai-2.5-27B (7.15 GB of weights), four times over, tokens
identical in every run: pushed out to 0.00–0.25 GB; the first token from the drive took 1.9–2.6 s (about
the drive's own rate for 6.7 GB) and later tokens ran at the usual speed; held to 2 GB at once it ran at
the same speed per token as unbounded (211–270 ms against 198–281 ms; the machine was busy and the
spread between runs is larger than the difference).

macOS note: `madvise(MADV_PAGEOUT)` is refused (ENOTSUP) and `MADV_DONTNEED` leaves the pages where
they are; `msync(MS_INVALIDATE)` is the call that drops clean file pages.

### 3. On AMD (RADV), adopting file pages hangs the graphics unit

`VK_EXT_external_memory_host` is written (`vulkan_span`, feature `file-adopt-vulkan`). On a Ryzen AI
Max+ 395 (Radeon 8060S, RADV, Ubuntu 26.04) the driver **accepted** the import of a read-only file
mapping, and the first kernel that read it hung the graphics ring (`ring gfx_0.0.0 timeout`). The
kernel reset the device and it recovered; other programs using it were disturbed.

The likely reason is the driver's host-pointer route itself: it takes user pages for writing, which a
read-only shared file mapping cannot give, and a private writable mapping would be copied page by
page into anonymous memory the first time it is taken (an outside measurement saw exactly that:
a 60 GB private mapping became 58 GB of anonymous memory). Either way the file's pages do not become
the device's memory on that driver.

So the import is opt-in only (`FERRIC_FILE_ADOPT_VULKAN`) and must not be set on a shared machine.
On Vulkan, file-backed mode takes ONE copy of the raw bytes and runs the same kernel; the holding
budget still bounds how much is held at once. `--file-weights` with no value means `auto`, which
leaves such a machine on the packed path, since there the packed kernels are the faster ones.

## Not done

- A model larger than the machine it runs on. Every machine reached had more memory than any model
  on it. The push-out run shows the weights need not be held; it does not show the bounded speed on
  a machine that is actually short.
- The bounded mode's speed where the pages are NOT still in the file cache. The 2 GB-of-7.2 GB run
  above cost 5% because the machine kept every page cached; on a machine that is short each
  re-adopted span is also a read from the drive.
- Three of the newest families do not load in this runtime at all, file-backed or not:
  `inkling2_loop`, `qwen4exp`, `lfm3`. The server refuses them by name.
- MoE experts: the slabs in `qwen35`, `deepseek2` and `hyv4` are still packed and resident.
- The LFM and Gemma loaders are wired (`lfm2.rs`, `gemma4.rs`) and unverified end to end.
- Prefill routes that the packed path has and this does not: the Metal-4 tensor-unit route and the
  fused gate|up kernels. File-backed projections of several tensors run one multiply per tensor.
- Read-ahead for the next weight is written and OFF (`FERRIC_FILE_AHEAD`): measured on the first
  token after a push-out, it bought nothing (1.9–2.1 s without, 2.4–2.6 s with). The drive was
  already the bound. Its real case, a machine short of memory in steady state, was not measured.
