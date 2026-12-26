//! **Inkling 2 logits on exact token ids**: the ferric side of `scripts/inkling2_vs_reference.sh`.
//!
//!   inkling2_logits <model.gguf> <id,id,...> <out.bin> [--gen N] [--chunk K] [--pos P]
//!
//! `--pos P` feeds the ids at positions P.. from an empty cache (the reference side:
//! `refgen/inkling2_trace --pos P`): the full-attention layers scale Q and R by
//! `1 + alpha * ln((pos + 1) / floor)` past `attention.log_scale_floor` (8192), which no short
//! prompt at position 0 reaches.
//!
//! Writes what the reference's `dumplogits` writes: float32 logits, `n_vocab` per row, one row per
//! prompt position, then one row per generated step (the last generated id is not fed back, so
//! `--gen N` adds N-1 rows). Prints `n_vocab=.. n=..` and `gen=<ids>`.
//!
//! `--chunk K` feeds the prompt K ids at a time through one cache instead of in one pass
//! (`--chunk 1` is decode-by-one). The rows must not depend on K beyond float noise.
//!
//! The weight multiplies run on the device (`Inkling2::load_on`). `FERRIC_INKLING2_HOST=1` runs
//! everything on the host instead and opens no GPU; so does `FERRIC_INKLING2_REF_EMU=1`, which
//! imitates the rounding ggml's CPU kernels apply to activations (see `Inkling2::ref_emulation`).
//! Prints the time of the prompt and of each generated token on stderr.
use ferric_gguf::GgufFile;
use ferric_llama::inkling2::{Cache, Inkling2};
use std::io::Write;
use std::sync::Arc;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: inkling2_logits <model.gguf> <id,id,...> <out.bin> [--gen N] [--chunk K] [--pos P]");
        std::process::exit(2);
    }
    let ids: Vec<u32> = a[2].split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse().expect("token id")).collect();
    let (mut n_gen, mut chunk, mut pos0) = (0usize, ids.len(), 0usize);
    let mut i = 4;
    while i < a.len() {
        match a[i].as_str() {
            "--gen" => { n_gen = a[i + 1].parse().expect("--gen N"); i += 1; }
            "--chunk" => { chunk = a[i + 1].parse::<usize>().expect("--chunk K").max(1); i += 1; }
            "--pos" => { pos0 = a[i + 1].parse().expect("--pos P"); i += 1; }
            other => { eprintln!("unknown argument {other}"); std::process::exit(2); }
        }
        i += 1;
    }
    let t0 = std::time::Instant::now();
    let g = GgufFile::open(&a[1]).expect("open");
    let host = ["FERRIC_INKLING2_HOST", "FERRIC_INKLING2_REF_EMU"].iter()
        .any(|k| std::env::var(k).is_ok_and(|v| v == "1" || v == "2"));
    let m = if host { Inkling2::load(&g) } else {
        let ctx = Arc::new(pollster::block_on(ferric_core::Context::new()).expect("no GPU (FERRIC_INKLING2_HOST=1 runs on the host)"));
        Inkling2::load_on(&ctx, &g)
    }.expect("load");
    eprintln!("loaded in {:.1}s ({}, ref_emulation {})", t0.elapsed().as_secs_f32(),
              if m.on_device() { "device" } else { "host" }, m.ref_emulation);
    let nv = m.cfg.n_vocab;
    let mut cache = Cache::new(&m.cfg);
    cache.pos = pos0;
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[3]).expect("create out"));
    let mut write = |rows: &[f32]| {
        let bytes: Vec<u8> = rows.iter().flat_map(|x| x.to_le_bytes()).collect();
        f.write_all(&bytes).expect("write");
    };
    let argmax = |r: &[f32]| -> u32 {
        let mut best = 0usize;
        for (j, &v) in r.iter().enumerate() { if v > r[best] { best = j; } }
        best as u32
    };
    let prof = std::env::var("FERRIC_INKLING2_PROF").is_ok_and(|v| v == "1");
    // Where the time went, per fed id: the round trips to the device, the head, and the rest (host).
    let report = |what: &str, n: usize| {
        let p = ferric_llama::inkling2::prof_take();
        if !prof || n == 0 { return; }
        let parts: Vec<String> = ferric_llama::inkling2::PROF_NAMES.iter().zip(p).take(5)
            .map(|(k, v)| format!("{k} {:.1}", v * 1e3 / n as f64)).collect();
        eprintln!("{what} ms per id: {} · host rest {:.1}", parts.join(" · "), (p[5] - p[0] - p[1] - p[2] - p[3]) * 1e3 / n as f64);
    };
    let _ = ferric_llama::inkling2::prof_take();
    let t1 = std::time::Instant::now();
    let mut last: Vec<f32> = Vec::new();
    for c in ids.chunks(chunk) {
        let lg = m.forward(c, &mut cache).expect("forward");
        // Metal can drop buffer contents in a large allocation burst and read them back as zeros with
        // no error (`Context::flush`): that is not a model output and must not reach a comparison.
        if lg.iter().all(|&x| x == 0.0) {
            eprintln!("ALL-ZERO logits ({} values): a dropped device buffer, not a model output; rerun", lg.len());
            std::process::exit(3);
        }
        write(&lg);
        last = lg[lg.len() - nv..].to_vec();
    }
    let dt = t1.elapsed().as_secs_f32();
    eprintln!("prompt: {} ids in {:.2}s ({:.1} ids/s, logits for every row)", ids.len(), dt, ids.len() as f32 / dt);
    report("prompt", ids.len());
    let t2 = std::time::Instant::now();
    let mut out = Vec::new();
    for s in 0..n_gen {
        let best = argmax(&last);
        out.push(best);
        if s + 1 == n_gen { break; }
        last = m.forward_last(&[best], &mut cache).expect("forward");
        write(&last);
    }
    if n_gen > 1 {
        let per = t2.elapsed().as_secs_f32() / (n_gen - 1) as f32;
        eprintln!("decode: {:.3}s per token ({:.1} tokens/s)", per, 1.0 / per);
        report("decode", n_gen - 1);
    }
    println!("n_vocab={nv} n={}", ids.len());
    if n_gen > 0 { println!("gen={}", out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")); }
}
