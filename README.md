# Ferric

[![CI](https://github.com/dcharlot-physicalai-bmi/ferric/actions/workflows/ci.yml/badge.svg)](https://github.com/dcharlot-physicalai-bmi/ferric/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-stable-orange.svg)](https://www.rust-lang.org)

**One pure-Rust AI compute ecosystem across every fabric — cloud, local, browser.** Maximally
optimized, heterogeneous, no Python/C++ in the hot path. A model defined once runs the *same code* on
a datacenter GPU, a laptop, an edge robot, and a browser tab.

> **Status: runs a current-generation flagship, end to end.** The cross-fabric thesis is proven — one
> Rust kernel runs *bit-identical* on a native GPU and in the browser — and Ferric assembles that into a
> full language-model runtime: embedding → RoPE grouped-query attention → RMSNorm → SwiGLU, a KV cache
> and autoregressive generation, the standard quantized-GGUF ecosystem, and the **Qwen3.5/3.6 GDN-hybrid**
> (gated delta net + periodic full attention). The OpenAI-compatible server runs **Qwen3.6-27B** (a 2026
> flagship) with **in-runtime constrained decoding** (schema-conformant JSON), plus a pure-Rust ONNX
> importer and safetensors loader. Every step is validated against a reference. See
> [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Why
Browser AI today is JavaScript / C++-WASM (ONNX Runtime Web, WebLLM, Transformers.js). Rust's AI story
is fragmented and weak in the browser, and the one Rust WebGPU ONNX runtime is stalled. **No one has a
single coherent Rust ecosystem that is genuinely the same across cloud + local + browser.** Ferric is
that: build on the SOTA pure-Rust compute layer (`wgpu`), own the kernels, model runtime, weight
loading, and browser packaging — and, the eventual differentiator, a heterogeneous scheduler that
partitions a model across whatever compute is present.

## What's proven
Everything below is validated against an independent reference (CPU, `onnxruntime`, or `numpy`) and
builds fully offline from vendored source.

| Milestone | Result |
|---|---|
| One matmul kernel, native **Metal** vs browser **WebGPU** | bit-identical, `max‖gpu−cpu‖ = 7.15e-7` |
| Transformer kernels (matmul, flash attention, RoPE, RMSNorm, LayerNorm, SwiGLU, softmax) | validated vs CPU |
| Pure-Rust **ONNX** importer (~22 ops) — MLP, self-attention, real **SmolVLA** components | matches `onnxruntime` |
| Full modern **decoder layer** (RoPE GQA attention + SwiGLU) on-GPU | matches CPU |
| Multi-layer **LM forward pass** (embed → N layers → head → logits) | matches CPU `1.9e-6` |
| **KV-cache** autoregressive generation | *exact* vs full recompute |
| Pure-Rust **safetensors** loader (F32/F16/BF16) | exact round-trip |
| **Llama/SmolLM** checkpoint bridge (HF layout, GQA, tied embeddings) | matches `numpy` `1.2e-6` |
| **General tensor runtime** — arbitrary rank, strided views, broadcasting, any-axis reductions, batched matmul | matches CPU ref |
| **Autograd** — reverse-mode; an MLP *and* a transformer trained on the GPU | grad-check `1.5e-5`, 100% acc |
| **Runs a REAL model** — SmolLM2-135M (30-layer Llama, GQA, tied, bf16) end-to-end | logits match numpy `1.4e-6` |
| **Generates REAL text** — HF tokenizer + greedy decode | *"The capital of France is the capital of the country."* |
| **Model families** — BitNet/PrismML (ternary), Liquid LFM2 (conv1d), EBM (Langevin), JEPA/V-JEPA2 | all validated |
| **Runs a CURRENT flagship** — Qwen3.6-27B (2026 GDN-hybrid: 48 gated-delta-net + 16 full-attn, Q4_K_M) on the OpenAI server | coherent (*"…Tokyo … Senso-ji Temple"*) |
| **Speech recognition** — NVIDIA Parakeet, Conformer encoder with both CTC and RNN-T decoders, native **and in a browser tab** | full LibriSpeech test-clean (2620 utts, 52,576 words): **2.07% WER** ctc-1.1b Q8_0, **1.77% WER** unified-0.6b f16. Browser transcript identical to native. Encode is fully on the GPU: 5.86 s of audio in **392 ms** (ctc-1.1b, 14.9x realtime). Browser costs FEWER joules than native (19.5 J vs 26.0 J per transcription) |
| **Structured output** — in-runtime constrained JSON (schema: required/optional, int `min`/`max`, `maxLength`, typed/bounded arrays, enum), native + browser/WebGPU | schema-conformant on Qwen3.6-27B |

## Crates
- [`ferric-core`](crates/ferric-core) — L0/L1: the `wgpu` `Context` + the cross-fabric kernel set + CPU references.
- [`ferric-tensor`](crates/ferric-tensor) — L2: the general N-D tensor runtime (strided views, broadcasting, reductions, batched matmul) + reverse-mode autograd for training.
- [`ferric-onnx`](crates/ferric-onnx) — L3: a pure-Rust ONNX importer that runs graphs on Ferric tensor ops.
- [`ferric-load`](crates/ferric-load) — safetensors reader (fp16/bf16 dequant) — how real checkpoints enter.
- [`ferric-llama`](crates/ferric-llama) — maps a Llama/SmolLM safetensors checkpoint onto the kernels and runs it.
- [`ferric-web`](crates/ferric-web) — the same core compiled to WASM, running on browser WebGPU.
- [`ferric-cli`](crates/ferric-cli) — the `ferric` command line: run, chat, pull, list, show, ps, stop, rm, bench.

## Command line
```bash
cargo build --release -p ferric-serve -p ferric-cli && export PATH="$PWD/target/release:$PATH"
ferric pull Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q8_0       # a GGUF from Hugging Face into ~/.cache/ferric/hub
ferric run qwen2.5-0.5b-instruct-q8_0 "What is the capital of France?" --verbose   # + joules, J/token
ferric run qwen2.5-0.5b-instruct-q8_0                  # chat (starts ferric-serve in the background)
ferric list · ferric show <model> · ferric ps · ferric stop <model> · ferric bench <model>
```
An Ollama-style client of `ferric-serve` on `127.0.0.1:11435`; `FERRIC_HOST=127.0.0.1:11434` drives a
real Ollama. Details: [`crates/ferric-cli`](crates/ferric-cli/README.md).

## Distances out of a picture
```bash
ferric-serve DepthPro2-S --name depth --port 11435          # the folder as its makers publish it
curl http://127.0.0.1:11435/v1/images/depth -F image=@photo.jpg -F response_format=png -o near-is-white.png
curl http://127.0.0.1:11435/v1/images/depth -F image=@photo.jpg -F focal_35mm=26 -F response_format=npy -o metres.npy
```
The values are metres when the lens is known: `focal_35mm` or `focal_px`, or what the camera wrote into the photo.
Without it they say what is nearer and by how much, not how far. Several `image` fields are one clip, whose frames look
at one another. The reader is Apache-2.0 like the rest; **the makers' weights are for research only, not for commercial
use** (Apple Machine Learning Research Model licence).

## Speech out of text
```bash
ferric-serve caramel-2 --name caramel --port 11435          # the folder as its maker publishes it (naklecha/caramel-2)
curl http://127.0.0.1:11435/v1/audio/speech -d '{"input": "Hello there. <p:500> How was your day?"}' -o hello.wav
curl http://127.0.0.1:11435/v1/audio/speech -d '{"input": "We won!", "voice": "caramel-2-male", "tone": "excited", "seed": 7}' -o won.wav
curl -N http://127.0.0.1:11435/v1/audio/speech -d '{"input": "A long story.", "stream": true, "response_format": "pcm"}' -o story.pcm
```
Two voices, `caramel-2-female` and `caramel-2-male`, six tones, mono at 48 kHz; `<p:200>`, `<p:500>` and `<p:900>` in the text
are pauses. The model is **Caramel-2 by [Cloudy](https://cloudy.so)** (Copyright 2026 Cloudy Softwares Inc., Apache
License 2.0), distilled from VoxCPM2 by OpenBMB (Apache License 2.0).

## Quickstart
```bash
# Speech recognition, and the WER that backs the claim above. Downloads test-clean from OpenSLR;
# scores CORPUS WER (total edits / total reference words) against the corpus's own .trans.txt files.
cargo run -p ferric-llama --release --example librispeech_wer -- \
    parakeet-ctc-1.1b.gguf /path/to/LibriSpeech/test-clean

# The same model in a browser tab — WebGPU, no server in the inference path:
#   ./web/build.sh && ln -sf /path/to/parakeet-ctc-1.1b.gguf web/speech.gguf && ./web/serve.sh
#   then open http://localhost:8770/speech.html and record, or drop in a file

# a full multi-layer transformer LM forward pass, on your GPU, vs a CPU reference
cargo run --release -p ferric-core --example tiny_llm

# KV-cache autoregressive generation
cargo run --release -p ferric-core --example generate

# load a Llama/SmolLM-layout safetensors checkpoint and run it
cargo run --release -p ferric-llama --example run_llama

# real ONNX (incl. SmolVLA components) matching onnxruntime
cargo run --release -p ferric-onnx --example run_projectors

# the SAME kernel in the browser (WASM + WebGPU)
cd crates/ferric-web && wasm-pack build --release --target web --out-dir pkg
#   then serve the crate dir and open index.html
```

## Self-reliance
Ferric depends on no external project at runtime: strategic crates (`wgpu`, `naga`) are **forked**
in-tree under [`forks/`](forks) and wired via `[patch.crates-io]`, and the full dependency tree can be
vendored for hermetic, offline builds.

**Offline builds:** run `cargo vendor` once to populate `vendor/` and print the `[source]` stanza for
`.cargo/config.toml`; thereafter `cargo build --offline` uses only in-repo source. (`vendor/` is not
committed — it's reconstructible.)

## License
Apache-2.0. From the [Institute for Physical AI](https://physicalai-bmi.org).
