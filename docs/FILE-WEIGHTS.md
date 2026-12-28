# File-backed weights

**Status: built and measured, off by default.** `ferric-serve --fit-gb N` keeps the whole server within N GB,
whatever the size of the model, and says so when it cannot: [Fitting a model into N GB](#fitting-a-model-into-n-gb).
`ferric-serve --file-weights` (or
`FERRIC_FILE_WEIGHTS=auto`) only leaves the weights in the file, where the machine adopts the file's pages in
place, which today is Metal. Code: `crates/ferric-tensor/src/filew.rs`, the kernel plans at the end of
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
have), Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0; and for Inkling 2's experts NVFP4 and IQ4_NL too. Every one of them has been checked on a real file. Anything
else takes the packed path, tensor by tensor, in the same model.

## Fitting a model into N GB

    ferric-serve model.gguf --fit-gb 4        (or FERRIC_FIT_GB=4; --fit-gb auto)

What the system charges the server for, plus the weights it holds, stays within N GB (1 GB = 2^30 bytes): weights,
what a conversation carries, working memory, the picture tower of `--mmproj`, the tokenizer, the driver's own
memory. The two are added because the system does not charge a process for file pages, while a held weight
does have to be in memory.

- It implies `--file-weights` and chooses the bound on held weights itself, continuously: a conversation that grows
  takes its room from them.
- **A model that fits is not read from its file.** Qwen4 then has all its weights in memory and runs on the device, which on Metal
  is several times as fast; what "fits" means is decided in one place for every platform (`Qwen4Exp::choose`), against N, or
  without a bound against the memory available less what `auto` leaves. One line on stderr says which it was.
- The context is as long as one conversation can fill within N, at most the model's own or `--ctx-size`. More requests
  than one run at once only if that many whole contexts fit, or if `--max-batch K` asks for K, which shortens the
  context instead. Prompts of finished requests are kept for reuse only where there is room for that too.
- One model at a time (`--max-models 1`) unless told otherwise. Drafting is off.
- `--fit-gb auto` takes the memory that is available (installed, less what programs and the system use; file cache
  counts as available) less 2 GB or a sixteenth of what is installed, whichever is more. On Linux a memory limit counts too:
  in a container, a systemd unit with `MemoryMax` or a hosted server with a limit, available is what the tightest limit
  around the process leaves, and the limit stands for what is installed.

One line on stderr says what was decided:

    ferric-serve: holding at most 3.0 of 21.6 GB of weights; context 45824 of the model's 1048576, one request at a time (--fit-gb 4)

(a dense model that is not held whole adds `, the other 4.7 read again for every token`). **When it cannot be done the
server ends with status 3 before anything is loaded**, which nothing else in it ends with, and the last line on
stderr is one sentence with the reason and the size that would do:

    ferric-serve: X cannot be held within 8 GB: its loader still packs 29.4 GB of its 29.4 GB of weights into memory instead of reading them from the file; it needs about 31.8 GB

A `--fit-gb` that is neither a number nor `auto` ends it with status 2. `/metrics` has `ferric_memory_charged_bytes`,
`ferric_weights_held_bytes`, `ferric_memory_peak_bytes` (the most the two came to together) and `ferric_memory_bound_bytes`.

### What was measured

`scripts/fit_check.py`, through the server at temperature 0: a prompt of 5 tokens and one of 504 to 546, 48 tokens after each,
an M3 Ultra (256 GB), alone on the graphics unit and not on the processor (others' builds were running, so compare the
speeds within one model and no further). "Charged" is the most the system ever charged the
process, from its start on; "with held" the most that and the weights held came to together, which is what N bounds. **The text
is the unbounded run's in every row.**

| | N | charged, at most | with held, at most | context | first token of the long prompt | tokens/s after the short and the long prompt |
|---|---|---|---|---|---|---|
| **LFM3-1.7B Q4_K_M**, 1.0 GB | none | 2.19 GB | 2.17 GB | 262,144 | 2.09 s | 29.2, 26.6 |
| | 1.25 | 0.66 | 1.11 | 6,912 | 1.48 s | 23.2, 20.6 |
| | 1 | 0.70 | 0.92 | 2,560 | 1.48 s | 21.1, 20.3 |
| **Ternary-Bonsai-2.5-27B Q2_0**, 6.8 GB | none | 2.94 GB | 9.44 GB | 262,144 | 15.8 s | 5.0 |
| | 5 | 1.46 | 4.77 | 26,880 | 15.4 s | 4.4 |
| | 4 | 1.19 | 3.74 | 19,456 | 15.6 s | 4.2 |
| | 3 | 1.23 | 2.84 | 12,032 | 15.6 s | 4.6 |
| **Qwen4-35B-A3B UD-Q4_K_M**, 21.6 GB used | none | 1.72 GB | 15.18 GB | 1,048,576 | 6.9 s | 3.7, 4.2 (10 GB of its file came from the drive) |
| | 8 | 1.39 | 7.42 | 118,016 | 5.6 s | 3.9, 3.8 |
| | 4 | 1.14 | 3.71 | 45,824 | 4.9 s | 4.7, 4.5 |
| | 3 | 1.10 | 2.80 | 27,904 | 5.1 s | 4.4, 4.1 |
| **Inkling-2-Mini UD-Q4_K_M**, 15.3 GB | none, packed | 16.53 GB | the same | 1,048,576 | 1.5 s | 57.9, 55.4 |
| | 18, packed | 17.25 | the same | 8,192 | 1.5 s | 57.1, 55.8 |
| | 8 | 2.53 | 7.44 | 65,536 | 8.9 s | 20.2, 21.0 |
| | 4 | 2.50 | 3.81 | 8,192 | 9.7 s | 18.1, 17.8 |
| | 3 | 2.50 | 2.92 | 2,048 | 11.3 s | 16.1, 15.5 |

**Since 27 December 2026 the Qwen4 rows are out of date for a model that fits**, and Inkling 2's larger files run too (the same
check, the same text in every row):

| | N | with held, at most | first token of the long prompt | tokens/s after the short and the long prompt |
|---|---|---|---|---|
| **Qwen4-35B-A3B UD-Q4_K_M**, M3 Ultra | none, on the device | 23.0 GB | 1.2 s | 67.8, 72.9 |
| | 40, on the device | 23.01 | 1.2 s | 74.8, 72.6 |
| | 8, read in place | 7.43 | 5.2 s | 7.6, 7.1 |
| | 4, read in place | 3.76 | 5.2 s | 7.8, 3.3 |
| | 8, copied as picked | 7.86 | not noted | 24.4, 28.4 |
| | 6, copied as picked | 5.88 | not noted | 24.7, 21.2 |
| **Inkling-2-Mini UD-Q4_K_XL**, 16.2 GB, M5 Max (48 GB) | none, packed | 17.3 GB | 1.6 s | 64.7, 65.7 |
| | 8 | 7.42 | 6.9 s | 23.6, 24.6 |
| | 6 | 5.42 | 7.6 s | 17.8, 23.1 |
| | 4 | 3.68 | 8.1 s | 20.8, 20.4 |
| | 3 | 2.81 | 9.1 s | 19.1, 18.5 |

On Metal, then, copying Qwen4's experts as they are picked is some three times as fast as reading them in place, and its last
digits are those of the model held whole. So that is what happens wherever there is room for everything but the experts, half a
GB of those and a conversation of 8,192 tokens, which is from 6 GB for UD-Q4_K_M; below that, and down to 3 GB, the file is read in
place. The room for a conversation is smaller that way: 8,192 tokens at 6 GB, where in place it is 82,176. A context asked for by name
(`--ctx-size`) that does not fit beside copied experts is served from the file in place. M3 Ultra, 27 December 2026, after 5 and 504
tokens, the same text everywhere: 67.8 and 71.7 tokens/s with no bound; 31.5 and 28.0 at 6 GB (5.89 GB at most); 6.6 and 6.6 at 5 GB;
7.4 and 6.3 at 6 GB with `--ctx-size 65536`.

On a quieter processor, before the last change to how room is made, the first of the two speeds was: LFM3 32.0 with no bound, 29.7
and 29.5 within 1.25 and 1; Bonsai 5.1, and 4.8 within 5, 4 and 3; Qwen4 5.3, and 5.3, 5.2 and 4.8 within 8, 4 and 3; Inkling
62.8 packed, and 23.6, 19.4 and 18.4 within 8, 4 and 3.

The table was taken before the last fix (a conversation growing in the middle of a pass, below). After it, at a load of 50, where a
speed says nothing, again with the same text everywhere: LFM3 1.13 GB within 1.25 and 0.91 within 1; Bonsai 4.76 within 5 and 2.83 within
3; Qwen4 3.71 within 4 and 2.77 within 3; Inkling 7.42 within 8, 3.71 within 4 and 2.87 within 3. LFM3 with 5,320 tokens 1.20 within
1.25, twice; Inkling with 1,638 tokens 3.71 within 4 and 4.67 within 5. Bonsai with 2,016 tokens 2.88
within 3; Inkling with a picture 4.57 within 5; Qwen4 with four requests at once 5.62 within 6. With what is let go
pushed out: LFM3 0.92 within 1 and 1.23 within 1.25, Inkling 2.87 within 3. Not taken again: Bonsai within 4, Qwen4 within 8, Inkling
within 18, Bonsai and Qwen4 pushed out, and Qwen4 with 4,032 tokens (3.89 within 4 before the fix).

("None" is `--file-weights` with nothing bounded but working memory, which is what the server now does by itself. Its
first figure for Bonsai was 33.5 GB before that, LFM3's 5.5.)

**On a machine with no room for more than N**, made by hand (`FERRIC_FILE_SHORT=1`: the file starts out of memory, and whatever
is let go is pushed out before the next pass, so that using it again reads the drive), same text again:

| | N | with held, at most | first token of the short prompt | read from the drive per token | tokens/s |
|---|---|---|---|---|---|
| LFM3-1.7B | 1 | 0.97 GB | 0.36 s | 0.7 to 0.8 GB | 3.3, 2.7 |
| Ternary-Bonsai-2.5-27B | 3 | 2.82 GB | 2.1 s | 5 GB | 0.6 |
| Qwen4-35B-A3B | 4 | 3.71 GB | 1.6 s | 0.15 to 0.35 GB | 2.5, 1.8 |
| Inkling-2-Mini | 4 | 3.81 GB | 1.3 s | 0.4 GB | 4.5, 4.4 |
| Inkling-2-Mini | 3 | 2.95 GB | 1.3 s | 0.4 GB | 5.0, 4.6 |

(On a busy host: Qwen4 with no bound made 2.3 tokens/s beside these. Quieter, before the last change: 4.8, 0.9, 3.8 and 6.8 at best, in
the order of the first four rows.)

A mixture reads what its router asks for and no more. A dense model needs every
weight for every token, so it reads all that is not held, and the drive's rate is its speed: a 6.8 GB model
held to 3 GB is usable while its file is in the cache and slow when it is not.

### Where the device cannot read the file's pages: Vulkan

There an expert is **copied from the file into a place in a device buffer when a router picks it** (`q4x::slots`). The kernels are
the ones that run when everything is in memory, over the same bytes. Every block has as many places as its share of what is
left of N; an expert that is not there takes the place of the least used one, eight threads read, and the picks come back to
the host once a block. What every token needs stays in memory (2.9 GB of Qwen4), so N cannot be below about 5.5 GB. This is Qwen4's
alone. Any other model that does not fit is refused, with the reason in the sentence:

    ferric-serve: X cannot be held within 6 GB: Vulkan on this machine copies weights and cannot read them from the file in place, so all 7.1 GB of its weights would be in memory, since a dense model needs every one of them for every token; it needs about 9.3 GB

What N bounds there is what the process has of its own (`RssAnon`, `RssShmem`, `VmSwap`) and what the driver says its device buffers
take (`fdinfo` on AMD; the graphics layer's own count on NVIDIA, where the driver does not say, and it agrees with `nvidia-smi`).
`scripts/fit_check.py` looks at the same every 20 ms from outside.

Qwen4-35B-A3B through the server, 27 December 2026, prompts of 5 and 504 tokens, 48 tokens after each, **the same text in every
row**. The Radeon's host was busy (a load of 30 to 40 on 32 threads):

| | N | at most | first token of the long prompt | tokens/s after the short and the long prompt | read from the drive per token, nothing in the file cache |
|---|---|---|---|---|---|
| **Radeon 8060S**, UD-Q4_K_M | none | 23.2 GB | 0.95 s | 39.0, 38.9 | |
| | 40, all in memory | 23.27 | 1.05 s | 37.4, 37.8 | |
| | 8 | 7.60 | 2.5 s (1.3 quieter) | 12.5, 9.6 (26.6, 26.9 quieter) | 0.10 GB |
| | 6 | 5.64 | 2.1 s | 9.3, 8.2 | 0.21 GB |
| **NVIDIA Thor**, UD-Q4_K_XL | none | 24.0 GB | 2.1 s | 35.4, 35.7 | |
| | 40, all in memory | 24.05 | 2.1 s | 33.7, 33.9 | |
| | 8 | 7.61 | 2.6 s | 13.1, 14.7 | 0.21 GB |
| | 6 | 5.63 | 2.7 s | 9.8, 14.4 | 0.30 GB |

The last column is what 48 tokens after five read, the first filling of the places included. The logits are the unbounded run's **bit for bit**
on both machines (prompts of 45, 504 and 1,557 ids and 24 steps each, at 8 and 6 GB), and so are batches of up to four
sequences. Four requests at once within 8 GB: 7.60 and 7.61 GB; 3,024 tokens within 8 GB: 7.62 and 7.64 GB.

### How it is decided

Which weights a family keeps in memory is written nowhere but in its loader, so the loader is asked: it is run on a
source that knows every tensor and hands out zeros for the large ones, while each constructor of a device weight notes
its size and keeps one row (`ferric_llama::fit::survey`, `ferric_tensor::survey`). That takes 0.2 to 2 s and says how
much would be copied into memory and how much left in the file. It cannot go stale, and it already disagreed with what
was believed: `nemotron_h`'s matrices were thought to be packed and are not, since its loader goes through the shared
function; Inkling 2 turned out to have four layers whose experts are in another format than the rest. What a sequence
takes is each family's `state_bytes`. Both are reached through matches without a default (`Model::build`,
`Model::state_bytes`), so a new family does not compile until it has an answer. Whether the machine reads file pages in
place is found by adopting the first page of the model.

`scripts/fit_refusals.py` runs every refusal: `deepseek2` and `hyv4` on made-up files (a real header over a hole:
29.5 and 8.5 GB on paper), a driver that copies (`FERRIC_FILE_COPY=1` on Metal; **not** tried on a machine that has
such a driver), and a bound too small for anything.

### How it is kept

**A bound on held weights alone was no bound for a dense model.** A buffer named by commands that have not run yet keeps
its pages, and the host records a whole token in a few milliseconds: with "2 GB held", all 6.8 GB of a 27B model were
named by commands in flight. Room is now made before a weight is adopted, what was let go counts until the device has
passed the commands that read it, and the device is waited for when the two together reach the bound
(`filew`, `ferric_tensor::bound`). It always has the newer half of the work in hand while the older is waited for, so
little speed is lost (a sixth on that model at worst, a quarter on a 1.7B; the table above). `--file-budget-mb` is kept the same way.

**A conversation grows in the middle of a pass.** K/V rows are moved to a larger buffer layer by layer, and what the process holds
besides working memory was only looked at when the device was idle: LFM3 with a prompt of 5,320 tokens within 1.25 GB came to
1.26. The growth now counts from the moment the copy is recorded, and so does the buffer being left until the copy has run; the
same prompt stays at 1.20.

**Working memory was the larger half of the problem.** Every kernel writes a fresh buffer, freed once the device has run
what uses it, and nothing slowed the host down: 504 tokens through the 27B model peaked at 33.5 GB, and a prompt of
4,032 tokens ended the server on a 256 GB machine. Now no more than a set amount waits to be freed (a twelfth of N, 64 to 768
MB). More does not make a pass faster: 16 to 256 MB on a 1.7B model and 64 to 800 MB on a 27B came out the same. **On Metal
`ferric-serve` does this without `--fit-gb` too, at 2 GB** (or an eighth of the machine): the same 504 tokens peak at 2.9 GB,
in the same time.

What else was found on the way, all of it fixed for every run and not only a bounded one:

- **Opening Qwen4 read 11.5 GB of it, twice.** Its second file is one tensor larger than the piece the header is read from,
  the size check took the end of the piece for the end of the file, and the reader asked for more until it had all of it.
  Ready after 2.7 s before and 0.5 to 0.7 s now, with everything in the file cache.
- **macOS keeps large freed blocks with the process**, 2.3 GB of them after Inkling 2 was read and repacked.
  `ferric-serve` maps blocks of 2 MB and more itself and gives them back.
- Token tables stay in the file for every family (`TokTable`), as Qwen4's did.
- Apple's driver keeps small buffers in heaps of 16 MB, about twenty of them whatever the model: 300 MB that cannot
  be had back. With the tokenizer that makes about 0.5 GB the least any model needs besides itself.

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

### Inkling 2, whose token is one readback

Inkling 2's experts are 13.8 of its 15.3 GB (NVFP4 in 20 layers, Q5_K with Q8_0 in four; in the larger files, UD-Q4_K_XL
and IQ4_NL, those four are Q8_0 with Q8_0). Its forward pass runs on the device
from the first layer visit to the last, 48 of them, and reads back only the logits. A span can only be bound once its
expert is known, so experts from the file take a readback in every visit. Measured before anything was built: one more
readback per visit, nothing else changed, takes it from 61.6 and 60.9 tokens/s to 29.5 and 29.6 (0.37 ms each).

So its experts stay in the file **only where the model would not fit otherwise**: `--fit-gb` packs them when it can, and
`--file-weights` by itself leaves them packed as before (`inkling2::leave_experts_in_file`, `FERRIC_INKLING2_FILE=1` for the
examples). The kernels are the slab kernels with the reads of a block changed (`ink2::FileKernels`): a decoded row's eight
experts are eight bindings of one dispatch. `scripts/inkling2_file_check.sh`, prompts of 12, 58 and 420 ids and 48 greedy
tokens each: **every logit identical to the packed path's, bit for bit** (126,236,598 of them, unbounded and held to 4 GB).

The four layers whose experts are Q8_0 in both tensors had no kernel for that until 27 December 2026. They ran on the host, two round
trips a visit, from 4 GB that stayed in memory, so UD-Q4_K_XL was refused at 6 GB and made 11 tokens/s on an M5 Max with nothing bounded.
With one (`ink2.situ_q8`, and its form for a span of the file) it makes 65 there. The other 20 layers of the IQ4_NL file, and those in IQ4_XS
of the file named for it, waited for the host until the same day; with kernels for both, on an M3 Ultra (it was about 2.5 tokens/s for IQ4_NL):

| tokens/s after 12 / 58 / 420 ids | packed | from the file | from the file, held to 4 GB |
|---|---|---|---|
| Inkling-2-Mini-IQ4_NL | 58.7 / 58.0 / 55.3 | 16.9 / 14.4 / 18.6 | 19.1 / 19.6 / 23.1 |
| Inkling-2-Mini-Base-IQ4_XS | 59.9 / 60.4 / 57.4 | 16.9 / 20.4 / 21.3 | 20.0 / 17.5 / 19.9 |

and again every logit from the file is the packed path's (126,236,598 for each file, unbounded and held). `output.weight` (0.46 GB) is still
copied: every token multiplies by all of it, so left in the file it would be held all the time, and N counts what is held.
`token_embd.weight` is read from the file a row at a time, as before.

| | packed | from the file | from the file, held to 4 GB |
|---|---|---|---|
| tokens/s after 12 / 58 / 420 ids | 61.9 / 61.5 / 58.2 | 23.4 / 23.6 / 24.2 | 22.5 / 22.6 / 24.3 |
| prompt, ids/s, logits for every row | 74 / 307 / 378 | 17 / 42 / 103 | 16 / 40 / 97 |

## Four findings that decide how to use it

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
(`--file-budget-mb`, `FERRIC_FILE_BUDGET_MB`; `--fit-gb` chooses it). The figures below for a bound are from before
26 December 2026, evening, when what was let go was not waited for: see [How it is kept](#how-it-is-kept).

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

### 4. On NVIDIA, closing a device while another thread submits can lock both up

Driver 595.78 on a Thor, 27 December 2026. The unit tests open and close a device each, eight at a time, and stopped for good
in two crates of three, the graphics unit idle. The stacks: one thread in `vkDestroyDevice` waits for a thread of the driver's
to end; that one, ending, waits for a lock; four others, submitting to devices of their own, wait for a second lock. Who holds
which is not to be seen, but it fits two locks taken in opposite orders. A server is not touched: it opens one device and
keeps it. The tests run there one at a time:

```
cargo test --release -p ferric-tensor -p ferric-serve -p ferric-llama --lib -- --test-threads=1
```

A program that lets one model go while another answers would meet it, and nothing here guards against that.

## Not done

- **Off Metal** nothing is read in place, and only Qwen4 runs there when it does not fit. Inkling 2 is refused, and so are the
  slab families of `qwen35.rs`, whose experts could be copied through the same code but were never run that way on a real file.
- **Models served from a folder** (speech to text, text to speech, distances out of a picture) are held whole or not at all: once such a model is
  loaded, what the system charges the process and what a request may have waiting to be freed are held against N, and the
  server ends with status 3 when that is more.
- **`deepseek2` and `hyv4`** pack their experts and are refused where they do not fit. `hyv4` has a streaming loader of its
  own (`FERRIC_STREAM_GIB`), which `--fit-gb` does not use: there was no file to check it with.
- The slab families of `qwen35.rs` (`qwen35moe`, `qwen3moe`, `laguna`) and `gemma4`, `nemotron_h`, `qwen3` go through the same
  code as the checked ones, and none of them was run under `--fit-gb` on a real file. Their `state_bytes` is arithmetic from
  the configuration; `examples/fit_state.rs` held it against the system's figure for `lfm3`, `qwen35`, `qwen4exp` and
  `inkling2_loop`.
- A machine that is really short of memory, with other programs wanting it too. Every machine reached had more
  than any model on it. `FERRIC_FILE_SHORT=1` makes the state instead: whatever is let go is pushed out and read from the
  drive again.
- **A dense model larger than its bound reads the rest from the drive for every token** when it is not in the file cache, and
  the drive decides: 0.6 to 0.9 tokens/s for 4.7 GB a token. Reading the weight after next while this one computes would hide at most
  the computing, about a fifth; `FERRIC_FILE_AHEAD` (a hint to the system) made it slower (0.55 against 0.64 before missing weights
  were read in pieces side by side).
- The bound is looked at when a weight is adopted, when working memory is due and when a result is read. A margin of a
  64th of N and 64 MB covers what happens in between; `scripts/fit_check.py` checks the peak the system itself recorded. The
  least left of N by the code as it is, on a host with a load of 50: 0.02 GB of 1.25 (LFM3, everything let go pushed out),
  0.08 of 1, 0.13 of 3.
- A LoRA adapter (`--lora`) and a second model asked for by name are not planned for: the weights held make room for what they
  turn out to take. A vision checkpoint directory is loaded whole and refused by its size alone.
- Prompts of an Inkling 2 with its experts in the file run at a third to a quarter of the packed speed: its four Q5_K/Q8_0 layers
  have no kernel that takes several rows at once, and every expert of a pass is a dispatch of its own.
- MoE experts of the shared path in `qwen35.rs` have not met a real file (above).
- The vision towers, projectors and per-layer norms of every family are read and uploaded as before.
- The Gemma loader is wired (`gemma4.rs`) and unverified end to end. (LFM3-1.7B Q4_K_M, `lfm2.rs`, was
  checked through the server: the same 48 tokens packed, file-backed and held to 512 MB; 2,013 MB charged
  against 929 MB.)
- Prefill routes that the packed path has and this does not: the Metal-4 tensor-unit route and the
  fused gate|up kernels. File-backed projections of several tensors run one multiply per tensor.
