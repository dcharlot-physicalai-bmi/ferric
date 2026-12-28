//! **Mixture-of-experts weights that stay in the model file**, checked and measured on Qwen4
//! (`qwen4exp`): 256 experts a block, 8 of them used per token.
//!
//!   file_experts <model-00001-of-0000N.gguf> check [first block] [blocks]
//!       every expert of every block, both ways: packed (read, repacked, uploaded) and as spans of the
//!       file. Same input in, every output bit compared: `[gate | up]` and, through the packed
//!       path's own activation, the down projection; at 1 row and at 16.
//!
//!   file_experts <model> bind [blocks]
//!       what to bind. For 8 experts of a block whose pages were pushed out first: one span per
//!       expert, against one span over each of the block's three expert tensors. Time, and how
//!       much of the file each holds in memory while its buffers live.
//!
//!   file_experts <model> idle
//!       how long a buffer keeps its pages after its last use: one block's 8 experts are used once,
//!       their buffers stay alive, and after a pause the system is asked for the pages back.
//!
//!   file_experts <model> gen [n] [--packed] [--budget MB] [--evict] [--short] [--prompts K]
//!       load, then n greedy tokens on each of three prompts (the ones in
//!       scripts/qwen4exp_vs_reference.sh). Prints the text, the times, what the process is charged
//!       and what was held, and one number over the BITS of every logits row produced, so two runs
//!       compare to the last bit without keeping the rows. `--evict` pushes every weight page out
//!       before the first token. `--short` does that too, and before every token pushes out the pages
//!       of every span let go since: each token then starts with only what the budget holds in
//!       memory, which is the state of a machine that has no room for the rest.
//!
//! `scripts/file_experts_check.sh` runs the lot and compares.
use ferric_core::Context;
use ferric_gguf::{GgufFile, GgufSource, Meta};
use ferric_llama::qwen35::{file_weights_page_out, file_weights_resident, set_file_weights};
use ferric_llama::qwen4exp::{Cache, Cfg, Qwen4Exp};
use ferric_tensor::filew::{self, footprint, storage_read, FileMap};
use ferric_tensor::Tensor;
use std::sync::Arc;
use std::time::Instant;

fn gb(b: u64) -> f64 { b as f64 / (1u64 << 30) as f64 }
fn ms(t: Instant) -> f64 { t.elapsed().as_secs_f64() * 1e3 }
fn host(t: &Tensor) -> Vec<f32> { pollster::block_on(t.to_vec()) }
fn median(v: &[f64]) -> f64 { let mut v = v.to_vec(); v.sort_by(f64::total_cmp); if v.is_empty() { 0.0 } else { v[v.len() / 2] } }

/// Fixed pseudo-random activations in [-1, 1): the same on every machine, every run.
fn input(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    (0..rows * cols).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0 }).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 { eprintln!("usage: {} model check|bind|gen ...", a[0]); std::process::exit(2); }
    let ctx = Arc::new(pollster::block_on(Context::new()).expect("gpu"));
    let g = GgufFile::open(&a[1]).expect("open");
    match a[2].as_str() {
        "check" => check(&ctx, &g, &a[3..]),
        "bind" => bind(&ctx, &g, &a[3..]),
        "idle" => idle(&ctx, &g),
        "gen" => generate(&ctx, &g, &a[3..]),
        o => { eprintln!("unknown command {o}"); std::process::exit(2) }
    }
}

fn check(ctx: &Arc<Context>, g: &GgufFile, a: &[String]) {
    let cfg = Cfg::from_gguf(g).expect("config");
    let first: usize = a.first().and_then(|s| s.parse().ok()).unwrap_or(0);
    // The trunk's blocks and the draft block after them: every expert tensor in the file.
    let count: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(cfg.n_layer + cfg.n_nextn - first);
    let (d, eff) = (cfg.d, cfg.expert_ff);
    let (mut outputs, mut differ, mut spans) = (0u64, 0u64, 0usize);
    let t0 = Instant::now();
    for il in first..first + count {
        set_file_weights("off");
        let packed = Qwen4Exp::load_experts(ctx, g, il, &cfg).expect("packed experts");
        set_file_weights("on");
        let filed = Qwen4Exp::load_experts(ctx, g, il, &cfg).expect("file experts");
        let of_file = filed.iter().map(|e| e.file_spans().count()).sum::<usize>();
        assert_eq!(of_file, 3 * cfg.n_expert, "block {il}: these experts are not read from the file");
        assert_eq!(packed.iter().map(|e| e.file_spans().count()).sum::<usize>(), 0, "block {il}: the packed side is not packed");
        spans += of_file;
        let mut bad = 0u64;
        for rows in [1usize, 16] {
            let x = Tensor::from_vec(ctx, &input(rows, d, (il * 64 + rows) as u64), &[rows, d]);
            for (p, f) in packed.iter().zip(&filed) {
                let (gp, gf) = (x.matmul_q(&p.gate_up), x.matmul_q(&f.gate_up));
                // the down projections read the SAME activations, so a difference is that kernel's own
                let mid = gp.swiglu(eff);
                let both = gp.cat(&mid.matmul_q(&p.down), 1).cat(&gf.cat(&mid.matmul_q(&f.down), 1), 1);
                let v = host(&both);
                let w = 2 * eff + d;
                for r in v.chunks_exact(2 * w) {
                    bad += r[..w].iter().zip(&r[w..]).filter(|(p, q)| p.to_bits() != q.to_bits()).count() as u64;
                    outputs += w as u64;
                }
                if v.iter().all(|&x| x == 0.0) { eprintln!("block {il}: all zeros: a dropped buffer, not a comparison"); std::process::exit(3); }
            }
        }
        if bad > 0 { println!("  block {il}: {bad} outputs differ"); }
        differ += bad;
        ctx.flush();
    }
    println!("  blocks {first}..{}: {spans} expert spans; outputs compared {outputs}, differing in any bit {differ}   ({:.0} s)", first + count, t0.elapsed().as_secs_f64());
    if differ > 0 { eprintln!("FAIL: file-backed experts differ from the packed ones"); std::process::exit(1); }
    println!("  PASS: every expert is bit-identical to the packed path");
}

fn bind(ctx: &Arc<Context>, g: &GgufFile, a: &[String]) {
    let cfg = Cfg::from_gguf(g).expect("config");
    let n: usize = a.first().and_then(|s| s.parse().ok()).unwrap_or(12).min(cfg.n_layer);
    let (d, eff, ne) = (cfg.d, cfg.expert_ff, cfg.n_expert);
    let mut maps: Vec<(std::path::PathBuf, Arc<FileMap>)> = Vec::new();
    // rows of [cold ms, MB read from the drive, MB in memory after, MB still there after asking for
    // them back with the buffers alive, again ms, adopt-warm ms]
    let mut got: [Vec<[f64; 6]>; 3] = Default::default();
    let x = Tensor::from_vec(ctx, &input(1, d, 5), &[1, d]);
    let m = Tensor::from_vec(ctx, &input(1, eff, 6), &[1, eff]);
    for i in 0..n {
        // blocks spread over the file, the three arms taken in a different order each time
        let il = i * cfg.n_layer / n;
        let parts: Vec<(Arc<FileMap>, u64, usize, u32, usize, usize)> = [("gate", eff, d), ("up", eff, d), ("down", d, eff)].iter().map(|&(s, rows, cols)| {
            let name = format!("blk.{il}.ffn_{s}_exps.weight");
            let (path, off, len) = g.tensor_file_range(&name).expect("file range");
            let map = match maps.iter().find(|(p, _)| *p == path) { Some((_, m)) => m.clone(), None => { let m = FileMap::open(&path).expect("map"); maps.push((path, m.clone())); m } };
            assert!(cols.is_multiple_of(256));
            (map, off, len as usize, g.tensor(&name).expect("tensor").ggml_type, rows, len as usize / ne)
        }).collect();
        let picks: Vec<usize> = (0..8).map(|j| (j * 37 + il * 11 + 3) % ne).collect();
        let resident = || parts.iter().map(|(m, off, len, ..)| m.resident(*off, *len)).sum::<usize>() as f64 / 1048576.0;
        for k in 0..3 {
            let arm = (i + k) % 3;
            // The pages of the arm before go once the device has destroyed its buffers: ask until they do.
            let mut before = f64::MAX;
            for _ in 0..40 {
                ferric_tensor::device_sync(ctx);
                for (map, off, len, ..) in &parts { map.page_out(*off, *len); }
                before = resident();
                if before < 1.0 { break; }
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            assert!(before < 1.0, "{before:.1} MB of block {il} would not leave memory: nothing here would be read from the drive");
            let disk = storage_read().unwrap_or(0);
            let make = || -> Vec<(ferric_tensor::filew::Span, u64)> {
                parts.iter().flat_map(|(map, off, len, _, _, per)| {
                    if arm == 0 { vec![(filew::span(ctx, map, *off, *len), 0)] }
                    else { picks.iter().map(|&e| (filew::span(ctx, map, *off + (e * per) as u64, *per), 0)).collect() }
                }).collect()
            };
            let go = |spans: &[(ferric_tensor::filew::Span, u64)]| {
                let mut all: Option<Tensor> = None;
                for (pi, (_, _, _, ty, rows, per)) in parts.iter().enumerate() {
                    let x = if pi == 2 { &m } else { &x };
                    for (j, &e) in picks.iter().enumerate() {
                        let (s, at) = if arm == 0 { (&spans[pi].0, e * per) } else { (&spans[pi * 8 + j].0, 0) };
                        let y = x.matmul_q_bound(&s.buf, s.base + at as u32, *ty, *rows);
                        // one short tensor to read back, so the wait is for the kernels and not a copy
                        let y = y.narrow(1, 0, 256).contiguous();
                        all = Some(match all { None => y, Some(a) => a.add(&y) });
                    }
                }
                host(&all.expect("ran"))
            };
            let t = Instant::now();
            if arm == 2 {
                std::thread::scope(|s| for (map, off, _, _, _, per) in &parts { for &e in &picks { s.spawn(move || map.read_in(*off + (e * per) as u64, *per)); } });
            }
            let spans = make();
            assert!(spans.iter().all(|s| s.0.in_place), "this fabric does not adopt the file's pages");
            let v0 = go(&spans);
            let cold = ms(t);
            let (read, inside) = ((storage_read().unwrap_or(0) - disk) as f64 / 1048576.0, resident());
            // Ask for everything back while the buffers live: what stays is what they hold.
            for (map, off, len, ..) in &parts { map.page_out(*off, *len); }
            std::thread::sleep(std::time::Duration::from_millis(25));
            let held = resident();
            let again = median(&(0..9).map(|_| { let t = Instant::now(); let v = go(&spans); assert!(v == v0, "the same bytes gave other numbers"); ms(t) }).collect::<Vec<_>>());
            drop(spans);
            ferric_tensor::device_sync(ctx);
            // Bytes in the file cache, buffers gone: what adopting costs when nothing has to be read.
            for (map, off, _, _, _, per) in &parts { for &e in &picks { map.read_in(*off + (e * per) as u64, *per); } }
            if arm == 0 { for (map, off, len, ..) in &parts { map.read_in(*off, *len); } }
            let t = Instant::now();
            let spans = make();
            let v = go(&spans);
            let adopt = ms(t);
            assert!(v == v0, "the same bytes gave other numbers");
            got[arm].push([cold, read, inside, held, again, adopt]);
            drop(spans);
            ferric_tensor::device_sync(ctx);
        }
    }
    println!("  8 experts (gate, up, down) of one block, {n} blocks, medians ({:.1} MB of weights are used):", 8.0 * parts_mb(&cfg, g));
    println!("  {:<42}{:>12}{:>11}{:>13}{:>16}{:>13}{:>13}", "", "from drive", "read (MB)", "brought in", "kept if asked", "from cache", "all held");
    for (arm, label) in [(0, "one span over each whole expert tensor"), (1, "one span per expert"), (2, "one span per expert, read together first")] {
        let c = |j: usize| median(&got[arm].iter().map(|r| r[j]).collect::<Vec<_>>());
        println!("  {label:<42}{:>9.1} ms{:>11.1}{:>13.1}{:>16.1}{:>10.2} ms{:>10.2} ms", c(0), c(1), c(2), c(3), c(5), c(4));
    }
}

fn idle(ctx: &Arc<Context>, g: &GgufFile) {
    let cfg = Cfg::from_gguf(g).expect("config");
    let (d, eff, ne) = (cfg.d, cfg.expert_ff, cfg.n_expert);
    let (path, off, len) = g.tensor_file_range("blk.7.ffn_down_exps.weight").expect("range");
    let ty = g.tensor("blk.7.ffn_down_exps.weight").expect("tensor").ggml_type;
    let (map, per) = (FileMap::open(&path).expect("map"), len as usize / ne);
    let x = Tensor::from_vec(ctx, &input(1, eff, 6), &[1, eff]);
    let whole = |e: usize| (off + (e * per) as u64, per);
    let mb = |b: usize| b as f64 / 1048576.0;
    println!("  8 spans of {:.2} MB, used once, buffers alive; asked for the pages after a pause:", mb(per));
    for pause in [0u64, 50, 100, 200, 400, 800, 1600, 3200] {
        let mut kept = Vec::new();
        for round in 0..3 {
            let picks: Vec<usize> = (0..8).map(|j| (j * 29 + round * 7 + pause as usize) % ne).collect();
            for &e in &picks { let (o, n) = whole(e); map.page_out(o, n); }
            let spans: Vec<_> = picks.iter().map(|&e| filew::span(ctx, &map, whole(e).0, per)).collect();
            for s in &spans { host(&x.matmul_q_bound(&s.buf, s.base, ty, d)); }
            std::thread::sleep(std::time::Duration::from_millis(pause));
            for &e in &picks { let (o, n) = whole(e); map.page_out(o, n); }
            kept.push(picks.iter().map(|&e| map.resident(whole(e).0, per)).sum::<usize>() as f64);
        }
        println!("    after {pause:>4} ms: {:>5.2} MB of {:.2} MB still in memory", mb(median(&kept) as usize), mb(8 * per));
    }
}

/// One expert's gate, up and down, in MB.
fn parts_mb(cfg: &Cfg, g: &GgufFile) -> f64 {
    ["gate", "up", "down"].iter().map(|s| g.tensor_file_range(&format!("blk.0.ffn_{s}_exps.weight")).expect("range").2).sum::<u64>() as f64 / cfg.n_expert as f64 / 1048576.0
}

fn generate(ctx: &Arc<Context>, g: &GgufFile, a: &[String]) {
    let flag = |s: &str| a.iter().any(|x| x == s);
    let opt = |s: &str| a.iter().position(|x| x == s).and_then(|i| a.get(i + 1)).cloned();
    let n: usize = a.first().and_then(|s| s.parse().ok()).unwrap_or(32);
    let (packed, evict, short) = (flag("--packed"), flag("--evict"), flag("--short"));
    let budget: Option<u64> = opt("--budget").map(|s| s.parse::<u64>().expect("--budget MB") << 20);
    set_file_weights(if packed { "off" } else { "on" });
    if budget.is_some() { filew::set_budget(budget); }

    let strings = |k: &str| -> Vec<String> { match g.metadata.get(k) { Some(Meta::Arr(a)) => a.iter().map(|m| if let Meta::Str(s) = m { s.clone() } else { String::new() }).collect(), _ => panic!("no {k}") } };
    let vocab = strings("tokenizer.ggml.tokens").into_iter().enumerate().map(|(i, t)| (t, i as u32)).collect();
    let merges: Vec<(String, String)> = strings("tokenizer.ggml.merges").iter().filter_map(|s| s.split_once(' ').map(|(x, y)| (x.into(), y.into()))).collect();
    let pre = match g.metadata.get("tokenizer.ggml.pre") { Some(Meta::Str(s)) => Some(s.as_str()), _ => None };
    let bpe = ferric_tokenizer::Bpe::new_with_pre(vocab, &merges, ferric_tokenizer::Pre::from_gguf(pre));
    let p2 = "Water is made of two hydrogen atoms and one oxygen atom. When it freezes it expands, which is why ice floats. The boiling point at sea level is one hundred degrees Celsius, and it falls as you climb a mountain because";
    let p3: String = (1..=7).map(|i| format!(" {p2} A river starts as rain or melting snow, gathers in streams, and runs downhill to a lake or the sea. Number {i}.")).collect();
    let prompts = ["The capital of France is", p2, &p3];
    let prompts = &prompts[..opt("--prompts").map_or(3, |s| s.parse::<usize>().expect("--prompts").clamp(1, 3))];

    let f0 = footprint().unwrap_or(0);
    let t = Instant::now();
    let m = Qwen4Exp::load(ctx, g).expect("load");
    ferric_tensor::device_sync(ctx);
    println!("  loaded in {:.3} s; charged {:.2} GB", t.elapsed().as_secs_f64(), gb(footprint().unwrap_or(0).saturating_sub(f0)));
    let show = |what: &str| if !packed { let (r, total) = file_weights_resident(); println!("  {what}: {:.2} GB of the {:.2} GB of model files in memory", gb(r as u64), gb(total as u64)); };
    if evict || short {
        // a request the system carries out in its own time: ask, wait, look
        filew::release_all(ctx);
        file_weights_page_out();
        std::thread::sleep(std::time::Duration::from_millis(500));
        filew::hand_back(ctx);
        show("pushed out");
    }
    let nv = m.cfg.n_vocab;
    let argmax = |row: &[f32]| { let mut b = 0; for j in 1..nv { if row[j] > row[b] { b = j; } } b as u32 };
    let mut hash = 0xcbf29ce484222325u64;
    let mut all_ids: Vec<Vec<u32>> = Vec::new();
    let mut started: Vec<f64> = Vec::new();
    for (pi, prompt) in prompts.iter().enumerate() {
        let ids = bpe.encode(prompt);
        let mut cache = Cache::new(&m.cfg);
        let mut step = |tokens: &[u32], cache: &mut Cache| -> (Vec<f32>, f64) {
            if short { filew::hand_back(ctx); started.push(file_weights_resident().0 as f64); }
            let t = Instant::now();
            let row = host(&m.forward_last(tokens, cache));
            let took = ms(t);
            for v in &row { hash = (hash ^ v.to_bits() as u64).wrapping_mul(0x100000001b3); }
            if row.iter().all(|&x| x == 0.0) { eprintln!("all-zero logits: a dropped buffer, not a model output"); std::process::exit(3); }
            (row, took)
        };
        let (s0, d0) = (filew::held_stats(), storage_read().unwrap_or(0));
        let (mut row, prefill) = step(&ids, &mut cache);
        let (s1, d1) = (filew::held_stats(), storage_read().unwrap_or(0));
        let (mut out, mut times) = (vec![argmax(&row)], Vec::new());
        while out.len() < n {
            let (r, took) = step(&out[out.len() - 1..], &mut cache);
            row = r;
            times.push(took);
            out.push(argmax(&row));
        }
        let (s2, d2) = (filew::held_stats(), storage_read().unwrap_or(0));
        let total: f64 = times.iter().sum();
        println!("  prompt {}: {} ids in {prefill:.0} ms; {} tokens at {:.2} tokens/s (median {:.1} ms)", pi + 1, ids.len(), times.len(), times.len() as f64 / total * 1e3, median(&times));
        if short { println!("    each token started with {:.2} GB of the model files in memory (median)", gb(median(&started) as u64)); started.clear(); }
        if !packed {
            let per = |a: u64, b: u64| (b - a) as f64 / times.len().max(1) as f64;
            println!("    prompt: {} expert spans used, {} adopted, {:.2} GB read from the drive; then per token: {:.0} used, {:.1} adopted ({:.1} MB), {:.1} MB read",
                     s1.chosen_uses - s0.chosen_uses, s1.chosen_adopted - s0.chosen_adopted, gb(d1 - d0), per(s1.chosen_uses, s2.chosen_uses),
                     per(s1.chosen_adopted, s2.chosen_adopted), per(s1.chosen_adopted_bytes, s2.chosen_adopted_bytes) / 1048576.0, per(d1, d2) / 1048576.0);
        }
        println!("    text: {:?}", bpe.decode(&out));
        all_ids.push(out);
    }
    let h = filew::held_stats();
    println!("  charged now {:.2} GB; file-backed weights held {:.2} GB in {} spans ({:.2} GB for good), {} let go", gb(footprint().unwrap_or(0)), gb(h.bytes), h.spans, gb(h.pinned_bytes), h.let_go);
    show("at the end");
    println!("logits-bits={hash:016x}");
    println!("ids={}", all_ids.iter().map(|v| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")).collect::<Vec<_>>().join(";"));
}
