//! **Inkling 2 logits on exact token ids**: the ferric side of `scripts/inkling2_vs_reference.sh`.
//!
//!   inkling2_logits <model.gguf> <id,id,...> <out.bin> [--gen N] [--chunk K] [--pos P] [--record F] [--impose F]
//!   inkling2_logits <model.gguf> --jobs <file>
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
//! `--record F` writes every routing decision to F, `--impose F` takes the experts from such a file
//! (see `inkling2::Routes`; the reference writes one with `refgen/inkling2_trace --router`).
//!
//! `--jobs <file>` runs many cases on one load of the model. A line is `<prefix> <file of ids>` and
//! then the options above; its three outputs are `<prefix>.bin`, `<prefix>.out` and `<prefix>.err`.
//!
//! The forward pass runs on the device (`Inkling2::load_on`). `FERRIC_INKLING2_HOST=1` runs
//! everything on the host instead and opens no GPU; so does `FERRIC_INKLING2_REF_EMU=1`, which
//! imitates the rounding ggml's CPU kernels apply to activations (see `Inkling2::ref_emulation`).
//! Prints the time of the prompt and of each generated token on stderr; `FERRIC_INKLING2_PROF=1|2`
//! adds where it went.
use ferric_gguf::GgufFile;
use ferric_llama::inkling2::{prof_take, Cache, Inkling2, PROF_NAMES};
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::Arc;

struct Job { ids: Vec<u32>, out: String, n_gen: usize, chunk: usize, pos: usize, record: Option<String>, impose: Option<String> }

fn ids_of(s: &str) -> Vec<u32> {
    s.split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse().expect("token id")).collect()
}

fn job(ids: Vec<u32>, out: String, opts: &[String]) -> Job {
    let mut j = Job { chunk: ids.len().max(1), ids, out, n_gen: 0, pos: 0, record: None, impose: None };
    let mut o = opts.iter();
    while let Some(k) = o.next() {
        let v = o.next().unwrap_or_else(|| { eprintln!("{k} needs a value"); std::process::exit(2) });
        match k.as_str() {
            "--gen" => j.n_gen = v.parse().expect("--gen N"),
            "--chunk" => j.chunk = v.parse::<usize>().expect("--chunk K").max(1),
            "--pos" => j.pos = v.parse().expect("--pos P"),
            "--record" => j.record = Some(v.clone()),
            "--impose" => j.impose = Some(v.clone()),
            other => { eprintln!("unknown argument {other}"); std::process::exit(2); }
        }
    }
    j
}

/// Where the time went, per fed id. `1`: encoding, waiting for the device (with the number of round
/// trips), experts on the host. `2`: the device's time by stage, each stage waited for on its own.
fn report(m: &Inkling2, what: &str, n: usize, err: &mut String) {
    let (p, stages) = (prof_take(), m.take_stages());
    let (disp, subs) = ferric_tensor::op_counters();
    ferric_tensor::reset_op_counters();
    if !std::env::var("FERRIC_INKLING2_PROF").is_ok_and(|v| v == "1" || v == "2") || n == 0 { return; }
    let per = 1.0 / n as f64;
    let parts: Vec<String> = PROF_NAMES.iter().zip(p).map(|(k, (s, c))| format!("{k} {:.2} ms ({:.2}x)", s * 1e3 * per, c as f64 * per)).collect();
    writeln!(err, "{what} per id: {} · {:.1} dispatches in {:.2} submissions", parts.join(" · "), disp as f64 * per, subs as f64 * per).unwrap();
    for (k, c, s) in stages { writeln!(err, "  stage {k:<9} {:>8.3} ms per id, {:.2} runs, {:.1} us each", s * 1e3 * per, c as f64 * per, s * 1e6 / c as f64).unwrap(); }
}

/// (stdout, stderr) of one case.
fn run(m: &mut Inkling2, j: &Job) -> (String, String) {
    let (mut said, mut err) = (String::new(), String::new());
    m.set_routes(j.record.as_deref(), j.impose.as_deref()).expect("routing file");
    let nv = m.cfg.n_vocab;
    let mut cache = Cache::new(&m.cfg);
    cache.pos = j.pos;
    let mut f = std::io::BufWriter::new(std::fs::File::create(&j.out).expect("create out"));
    let mut write = |rows: &[f32]| {
        let bytes: Vec<u8> = rows.iter().flat_map(|x| x.to_le_bytes()).collect();
        f.write_all(&bytes).expect("write");
    };
    let argmax = |r: &[f32]| -> u32 {
        let mut best = 0usize;
        for (j, &v) in r.iter().enumerate() { if v > r[best] { best = j; } }
        best as u32
    };
    report(m, "before", 0, &mut err); // what loading and the case before cost is not this one's
    let mut secs = 0f32;
    let mut last: Vec<f32> = Vec::new();
    for c in j.ids.chunks(j.chunk) {
        let t = std::time::Instant::now();
        let lg = m.forward(c, &mut cache).expect("forward");
        secs += t.elapsed().as_secs_f32();
        // Metal can drop buffer contents in a large allocation burst and read them back as zeros with
        // no error (`Context::flush`): that is not a model output and must not reach a comparison.
        if lg.iter().all(|&x| x == 0.0) {
            eprintln!("ALL-ZERO logits ({} values): a dropped device buffer, not a model output; rerun", lg.len());
            std::process::exit(3);
        }
        write(&lg);
        last = lg[lg.len() - nv..].to_vec();
    }
    writeln!(err, "prompt: {} ids in {secs:.2}s ({:.1} ids/s, logits for every row)", j.ids.len(), j.ids.len() as f32 / secs).unwrap();
    report(m, "prompt", j.ids.len(), &mut err);
    let mut secs = 0f32;
    let mut out = Vec::new();
    for s in 0..j.n_gen {
        let best = argmax(&last);
        out.push(best);
        if s + 1 == j.n_gen { break; }
        let t = std::time::Instant::now();
        last = m.forward_last(&[best], &mut cache).expect("forward");
        secs += t.elapsed().as_secs_f32();
        write(&last);
    }
    if j.n_gen > 1 {
        let per = secs / (j.n_gen - 1) as f32;
        writeln!(err, "decode: {:.4}s per token ({:.1} tokens/s)", per, 1.0 / per).unwrap();
        report(m, "decode", j.n_gen - 1, &mut err);
    }
    m.set_routes(None, None).expect("no routing file");
    writeln!(said, "n_vocab={nv} n={}", j.ids.len()).unwrap();
    if j.n_gen > 0 { writeln!(said, "gen={}", out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")).unwrap(); }
    (said, err)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: inkling2_logits <model.gguf> <id,id,...> <out.bin> [--gen N] [--chunk K] [--pos P] [--record F] [--impose F]\n       \
                   inkling2_logits <model.gguf> --jobs <file>");
        std::process::exit(2);
    }
    let t0 = std::time::Instant::now();
    let g = GgufFile::open(&a[1]).expect("open");
    let host = ["FERRIC_INKLING2_HOST", "FERRIC_INKLING2_REF_EMU"].iter()
        .any(|k| std::env::var(k).is_ok_and(|v| v == "1" || v == "2"));
    let mut m = if host { Inkling2::load(&g) } else {
        let ctx = Arc::new(pollster::block_on(ferric_core::Context::new()).expect("no GPU (FERRIC_INKLING2_HOST=1 runs on the host)"));
        Inkling2::load_on(&ctx, &g)
    }.expect("load");
    let loaded = format!("loaded in {:.1}s ({}, ref_emulation {})\n", t0.elapsed().as_secs_f32(),
                         if m.on_device() { "device" } else { "host" }, m.ref_emulation);
    eprint!("{loaded}");
    if a[2] != "--jobs" {
        // Routing files named in the environment were opened by the load; the options win over them.
        let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let mut j = job(ids_of(&a[2]), a[3].clone(), &a[4..]);
        j.record = j.record.or_else(|| env("FERRIC_INKLING2_ROUTER"));
        j.impose = j.impose.or_else(|| env("FERRIC_INKLING2_ROUTES_FROM"));
        let (said, err) = run(&mut m, &j);
        eprint!("{err}");
        print!("{said}");
        return;
    }
    for line in std::fs::read_to_string(&a[3]).expect("the job file").lines().filter(|l| !l.trim().is_empty()) {
        let w: Vec<String> = line.split_whitespace().map(String::from).collect();
        let ids = ids_of(&std::fs::read_to_string(&w[1]).unwrap_or_else(|e| panic!("{}: {e}", w[1])));
        let t = std::time::Instant::now();
        let (said, err) = run(&mut m, &job(ids, format!("{}.bin", w[0]), &w[2..]));
        std::fs::write(format!("{}.out", w[0]), said).expect("write .out");
        std::fs::write(format!("{}.err", w[0]), loaded.clone() + &err).expect("write .err");
        eprintln!("{} ({:.1}s)", line, t.elapsed().as_secs_f32());
    }
}
