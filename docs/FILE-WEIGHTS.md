# File-backed weights

**Status: built and measured, off by default.** `ferric-serve --file-weights` (or
`FERRIC_FILE_WEIGHTS=auto`) turns it on where the machine adopts the file's pages in place, which
today is Metal. Code: `crates/ferric-tensor/src/filew.rs`, the kernel plans at the end of
`crates/ferric-tensor/src/dtype.rs`, the loader hooks in `crates/ferric-llama/src/qwen35.rs`
(`file_qm` for a matrix, `file_experts` for a mixture's experts).

## What it is

A weight is a page-aligned span of the mapped model file, bound as a device buffer, and the kernel
reads the file's own block layout. Nothing is read into a `Vec`, repacked, or uploaded.

The packed path moves every weight three times (file → `Vec<u8>` → repacked `Vec<u32>` → device
buffer). On a machine where the processor and the graphics unit share one memory, all three copies
are of bytes that were already readable where they lay.

**A mixture's experts stay in the file too**, each expert its own spans, adopted when the router picks
it. That is where most of a mixture's bytes are and where the fewest are used: see
[A mixture's experts](#a-mixtures-experts).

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
have), Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0. Every one of them has been checked on a real file. Anything
else takes the packed path, tensor by tensor, in the same model.

## A mixture's experts

Qwen4-35B-A3B has 256 experts in each of 40 blocks and uses 8 of them per token: 19.3 GB of its
22 GB main file, 0.57 GB of it touched by one token. `examples/file_experts.rs` checks and measures
it, `scripts/file_experts_check.sh` runs the whole comparison.

**Bit for bit.** Every expert of all 41 blocks (the draft block included), packed against in the file, at
1 row and at 16: 31,488 spans, 548,143,104 outputs, **0 differ**. The gate and up experts are IQ4_XS and
lie in two tensors 142 MB apart; the packed path fuses them into one weight, and a two-span kernel
does that multiply with nothing fused.

**The whole model**, M3 Ultra, three prompts (5, 45 and 504 ids), 48 greedy tokens each. In all five runs
the token ids are the same and so is **every bit of every logits row**:

| | packed | file-backed | pushed out of memory first | held to 4 GB | 4 GB, and no room for more |
|---|---|---|---|---|---|
| ids and logits | — | identical | identical | identical | identical |
| load | 9.2 s | 0.06 s | 0.06 s | 0.16 s | 0.08 s |
| charged to the process, loaded | 23.66 GB | 0.42 GB | 0.42 GB | 0.42 GB | 0.42 GB |
| charged at the end | 23.7 GB | 0.9 GB | 0.9 GB | 0.8 GB | 1.5 GB |
| weights held as device buffers at the end | all of them | 15.1 GB | 15.1 GB | 4.0 GB | 4.0 GB |
| spans let go, most of them adopted again | — | 0 | 0 | 67,300 | 67,300 |
| expert spans adopted per token, of 960 used | — | 85, 52, 3 | 85, 52, 3 | 208, 346, 321 | 208, 346, 321 |
| the first prompt (5 ids) | 0.58 s | 0.40 s | 1.54 s (4.2 GB read) | 0.58 s | 1.57 s (4.2 GB read) |
| the third (504 ids) | 4.7 s | 5.5 s | 6.0 s | 6.9 s | 7.6 s |
| tokens/s after each prompt | 3.7, 3.9, 3.9 | 5.2, 5.1, 4.6 | 4.0, 4.9, 3.9 | 4.5, 3.5, 3.8 | 2.6, 3.5, 3.5 |

⚠ A shared machine again: the graphics unit was this run's alone (it was queued for), the processor was
not, and single figures move by a third between runs. Packed, file-backed and held to 4 GB were also taken in
turn, two rounds of two prompts: packed 4.1, 3.0, 4.5, 4.2 tokens/s; file-backed 4.1, 4.1, 4.8, 4.8; held to 4 GB
3.9, 4.1, 4.9, 4.7. Generation is not slower with the experts in the file; a long prompt is, by about a sixth.

This family's speed is held down by how it is run (each block reads the router back, and nearly every
operation is its own submit), not by where its weights are: sending a block's feed-forward as one submit
took it from 3.3–3.7 to 4.2–4.5 tokens/s, and both paths have that now.

Through the server (temperature 0, 48 tokens, the second of two identical requests, same text in all
three): packed 12.7 s and 23 GB charged; file-backed 10.1 s and 817 MB; held to 4 GB 10.0 s and 764 MB.

### One span per expert, not one per tensor

The kernels could pick experts on the graphics unit from one buffer over the whole tensor, with no
trip back to the host. Eight experts of one block, 14.0 MB of weights, the block's pages pushed out
first:

| | from the drive | read | held | already in memory |
|---|---|---|---|---|
| one span over each whole expert tensor | 129 ms | 464 MB | 464 MB | 8.0 ms |
| one span per expert | 9.4 ms | 14.9 MB | 14.9 MB | 3.8 ms |
| one span per expert, missing ones read together first | **7.5 ms** | 14.9 MB | 14.9 MB | 3.9 ms |

A buffer is brought in whole, so a span over the tensor reads and holds all 256 experts for the 8 that
are used. So the choice comes back to the host first (one readback per block, which this family's
packed path already pays) and each chosen expert is adopted by itself. Once every buffer is held
the three are equal (3.1 ms).

### What is let go when there is a bound

A dense model's weights are used in the same order every token, and the policy in finding 2 below is for that. An
expert is used when it is chosen, so experts have the other policy, `ferric-tier`'s: the least-used one
goes first, by a use count that halves every 16 tokens and that outlives the span. Experts are never kept
for good and go before any weight every token needs. Replayed on the routing of the three prompts above
and 31 tokens after each (experts adopted again per token, of 320 used; the last column is the best any
policy could do):

| Room for experts | least recently used | use count, never fading | halving every 16 tokens | perfect knowledge |
|---|---|---|---|---|
| 0.7 GB | 192 | 180 | **161** | 106 |
| 1.1 GB | 156 | 149 | **130** | 77 |
| 1.8 GB | 108 | 102 | **88** | 45 |
| 2.9 GB | 63 | 64 | **54** | 29 |
| 4.3 GB | 47 | 40 | **34** | 18 |
| 6.4 GB | 34 | 24 | **23** | 18 |

The dense weights of this model take 2.29 GB and are kept for good when the bound allows, so a 6 GB
bound leaves the experts about 3.7 GB. The room one token's experts need is 0.57 GB; below that no
policy helps.

### On a machine with no room for the rest

The host has 256 GB, so the state was made: everything pushed out first, and before every token the
pages of every span let go since are pushed out too (`--short`). Each token then starts with exactly the
bound in memory, and whatever else it needs is read from the drive (an external solid-state drive). Three
prompts, 47 tokens each, every logits row bit-identical to the packed run's:

| Bound | in memory when a token starts | read from the drive per token | tokens/s |
|---|---|---|---|
| 8 GB | 7.9 GB | 37–58 MB | 4.0–4.4 |
| 6 GB | 6.0 GB | 56–94 MB | 3.8–4.2 |
| 4 GB | 4.0 GB | 127–215 MB | 3.4–3.8 (another run: 2.6–3.5) |
| 3 GB | 3.0 GB | 268–343 MB | 3.3–3.6 (another run, the machine busy: 1.6–3.2) |
| none, all 22 GB in memory | | 0 | 4.1–5.2 |

So this 22 GB model runs in 3 to 4 GB of weights at seven to eight tenths of its speed in memory. At 3 GB the
dense weights no longer fit in the part of the bound that is kept (1.78 of 2.29 GB) and the experts have
0.7 GB, just past what one token uses; below that every expert would be read again every token.

The first token after everything was pushed out took 1.4–1.5 s (4.2 GB read), against 0.4–0.5 s.

**Missing experts are read together.** The choice is known before anything that reads the experts is
recorded, so the ones not in memory are read then, twelve at a time, instead of one after the other as
the graphics unit meets them (`filew::bring_in`). Held to 4 GB: the
three prompts took 1.4, 1.9 and 7.2 s against 2.0, 3.0 and 9.6 s, and the tokens after them ran at 3.4–3.8 a
second against 3.0–3.5. A hint to the system instead (`MADV_WILLNEED`)
bought nothing, as it had not for dense weights. Asking whether a span is in memory costs about 25 µs
and Qwen4 uses 960 a token, so with everything in memory asking every time cost 12% (3.9 against 4.5
tokens/s); now one in sixteen is asked about until one is found missing.

### Families that take a slab

`qwen35moe`, `qwen3moe` and `laguna` keep a block's experts in one packed slab and choose on the graphics
unit (`MoeFfn` in `qwen35.rs`). With file-backed weights on they now take the same route as Qwen4: the
same router and top-k kernels, the choice read back, one span per expert, the sums in the slab
kernels' order. Checked on layers of made-up weights, the three format pairs a slab carries (Q4_K with
Q6_K, Q4_K with Q4_K, Q8_0 with Q8_0), 1, 7 and 40 rows, unbounded and bounded to 1 MB: bit-identical
(`qwen35::file_moe_tests`). **Not checked on a real model**: there was no file of these families on the
machine. It is slower than the slab: one row
through a layer of a real model's size (8 of 128 experts, 2,048 wide) takes 2.8–3.0 ms against 1.2–1.3 ms,
which over 40 blocks is some 65 ms a token. That is the price of the readback and of eight small
multiplies for one wide one; what it buys is that nothing is read, packed or held at load.

Inkling 2's experts (NVFP4, or Q5_K with Q8_0) are still packed. They need: a file-layout NVFP4 kernel
(a block is 36 bytes, nine whole words: one of scales, then eight of codes, so it derives as IQ4_XS's
did); one span per expert over `ffn_gate_up_exps` and `ffn_down_exps` (gate and up are one tensor
there, so no two-span kernel); and the activation and per-expert scale as their own step after the
multiply, since its slab kernels fuse them. Its forward already has the choice on the host.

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

### 2. On Metal, a buffer over file pages keeps them for about a second after its last use

With all 254 buffers alive, asking the system for the file's pages back released 0.33 GB of 4.68 GB.
After letting the buffers go (and waiting for the device), the same request left 0.07 GB, and the
model then ran from the drive and produced the same tokens (`examples/file_weights_evict.rs`).

⚠ This was first written as "pins them while it lives". It does not: eight spans used once, their
buffers kept alive, and the pages asked back after a pause (`file_experts <model> idle`): all still there
at 0.8 s, all gone at 1.6 s. So a weight every token uses is never given back however little memory there
is, while an expert nobody has chosen for a second can be, bound or no bound.

So "the weights are only file pages" is true for what the process is charged, and for what the
machine must hold it is true of the weights a token does not use. To hold less than what every token uses, the
buffers must be bounded. `filew` therefore adopts lazily and holds spans under a budget
(`--file-budget-mb`, `FERRIC_FILE_BUDGET_MB`).

For weights used every token the policy is a **pinned prefix plus a ring**, for the reason `ferric-tier` gives: a dense model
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
  on it. For Qwen4 the state was made by hand (above): the weights a token starts with are the bound and
  the rest is read from the drive. What the system itself does when it is short, with other programs
  wanting the memory too, was not seen.
- The bounded mode's speed for a dense model where the pages are NOT still in the file cache. The
  2 GB-of-7.2 GB run above cost 5% because the machine kept every page cached; on a machine that is
  short each re-adopted span is also a read from the drive, and a dense model reads all of what is not
  held, every token.
- A bound is not chosen for you. With none, `--file-weights` holds what it uses; on a machine smaller
  than the model that is the system's to sort out, about a second after each expert's last use.
- MoE experts elsewhere: Inkling 2's (`inkling2.rs`) and the slabs in `deepseek2` and `hyv4` are still
  packed and resident. The shared path in `qwen35.rs` is done and has not met a real file (above).
- The vision towers, projectors and per-layer norms of every family are read and uploaded as before.
- The Gemma loader is wired (`gemma4.rs`) and unverified end to end. (LFM3-1.7B Q4_K_M, `lfm2.rs`, was
  checked through the server: the same 48 tokens packed, file-backed and held to 512 MB; 2,013 MB charged
  against 929 MB.)
- Prefill routes that the packed path has and this does not: the Metal-4 tensor-unit route and the
  fused gate|up kernels. File-backed projections of several tensors run one multiply per tensor.
- Read-ahead for the next weight is written and OFF (`FERRIC_FILE_AHEAD`): measured on the first
  token after a push-out, it bought nothing (1.9–2.1 s without, 2.4–2.6 s with). The drive was
  already the bound. Its real case, a machine short of memory in steady state, was not measured.
