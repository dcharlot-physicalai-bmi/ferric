//! **How long does one submission run, as the prompt grows?** A driver kills a submission past its limit
//! (amdgpu on Linux 7.0: 2,000 ms, then a ring reset and zeros where the results should be), so the
//! longest one decides how many rows a model may be fed at once on that card.
//!
//!   submit_times <model.gguf> [--rows 1,4,8,16,32] [--limit-ms 2000] [--separate] [--last]
//!
//! Feeds synthetic prompts of growing length, waits for every submission, and prints the longest by the
//! kernels in it, with what a straight line from the last two lengths says about longer prompts. SAFE BY
//! CONSTRUCTION: a submission past a quarter of the limit ends the process, and a length whose longest
//! submission is predicted to pass half of it is not started.
//!   --separate  every dispatch its own submission: which kernel is it?
//!   --last      head only the last row, where the runtime can (what a server does)
//!   --compare   instead: the same prompts timed without waiting for each submission, three ways: bounded (the
//!               default outside Metal), unbounded, and bounded with every weight matmul on the `splitk`
//!               kernels; with the logits of the last two compared to the first's. The unbounded way is tried
//!               only where the WHOLE bounded prompt took under half the limit, so that no part of it can
//!               pass the limit. (It once took a row count from the command line instead, and 3 rows of a
//!               27B, 2.4 s in one submission, reset a card.)
use ferric_core::Context;
use ferric_gguf::{GgufFile, Meta};
use ferric_llama::{qwen3, qwen35, qwen4exp};
use std::collections::BTreeMap;
use std::sync::Arc;

enum M { Dense(Box<qwen3::Qwen3>), Hybrid(Box<qwen35::Qwen35>), Qwen4(Box<qwen4exp::Qwen4Exp>) }

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned());
    let has = |k: &str| a.iter().any(|x| x == k);
    let path = a.first().expect("usage: submit_times model.gguf [--rows 1,4,8] [--limit-ms 2000] [--separate] [--last]");
    let rows: Vec<usize> = opt("--rows").unwrap_or("1,4,8,16,32".into()).split(',').map(|x| x.parse().unwrap()).collect();
    let limit: f64 = opt("--limit-ms").map(|x| x.parse().unwrap()).unwrap_or(2000.0);
    let ctx = Arc::new(pollster::block_on(Context::new()).expect("gpu"));
    println!("adapter: {} [{:?}]; limit {limit:.0} ms, stop at {:.0}", ctx.adapter_name, ctx.backend, limit / 4.0);
    let g = GgufFile::open(path).expect("open");
    let arch = match g.metadata.get("general.architecture") { Some(Meta::Str(s)) => s.clone(), _ => String::new() };
    let t = std::time::Instant::now();
    let m = match ferric_llama::arch::resolve(&arch).expect("arch").runtime {
        ferric_llama::arch::Runtime::Hybrid => M::Hybrid(Box::new(qwen35::Qwen35::load(&ctx, &g).expect("load"))),
        ferric_llama::arch::Runtime::Qwen4 => M::Qwen4(Box::new(qwen4exp::Qwen4Exp::load(&ctx, &g).expect("load"))),
        ferric_llama::arch::Runtime::Dense => M::Dense(Box::new(qwen3::Qwen3::load(&ctx, &g).expect("load"))),
        r => panic!("{} is not handled here", r.label()),
    };
    println!("{arch} loaded in {:.1}s", t.elapsed().as_secs_f64());
    let feed = |ids: &[u32]| -> Vec<f32> {
        let out = match &m {
            M::Dense(m) => { let mut c = qwen3::Cache::new(&m.cfg); if has("--last") { m.forward_cached_last(ids, &mut c) } else { m.forward_cached(ids, &mut c) } }
            M::Hybrid(m) => { let mut c = qwen35::Cache::new(&m.cfg); m.forward_cached(ids, &mut c, m.cfg.n_layer) }
            M::Qwen4(m) => { let mut c = qwen4exp::Cache::new(&m.cfg); if has("--last") { m.forward_last(ids, &mut c) } else { m.forward(ids, &mut c) } }
        };
        pollster::block_on(out.to_vec())
    };
    if has("--compare") {
        let nv = match g.metadata.get("tokenizer.ggml.tokens") { Some(Meta::Arr(a)) => a.len(), _ => panic!("no vocabulary") };
        for &n in &rows {
            let ids: Vec<u32> = (0..n as u32).map(|i| 1000 + i * 37 % 5000).collect();
            let timed = || { let _ = feed(&ids); let mut best = f64::MAX; let mut v = Vec::new(); for _ in 0..2 { let t = std::time::Instant::now(); v = feed(&ids); best = best.min(t.elapsed().as_secs_f64()); } (v, best) };
            let against = |a: &[f32], b: &[f32]| -> String {
                let same = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                if same == 0 { return "every logit bit-identical".into(); }
                let top = |v: &[f32]| (0..v.len()).max_by(|&i, &j| v[i].total_cmp(&v[j])).unwrap();
                let rows = a.len() / nv;
                let agree = (0..rows).filter(|r| top(&a[r * nv..(r + 1) * nv]) == top(&b[r * nv..(r + 1) * nv])).count();
                format!("max |logit diff| {:.1e} on |logit| up to {:.1}, top token equal on {agree}/{rows} rows",
                        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())), a.iter().fold(0f32, |m, x| m.max(x.abs())))
            };
            let (v, t) = timed();
            println!("{n} rows: bounded {t:.3}s");
            if t * 1000.0 < limit / 2.0 {
                ferric_tensor::set_submission_budget_ms(Some(0.0));
                let (u, tu) = timed();
                ferric_tensor::set_submission_budget_ms(None);
                println!("    unbounded {tu:.3}s ({:+.1}% for bounding); {}", (t / tu - 1.0) * 100.0, against(&v, &u));
            }
            // read at every call, and nothing else runs in this process
            unsafe { std::env::set_var("FERRIC_Q2_0_KERNEL", "splitk"); }
            let (k, tk) = timed();
            unsafe { std::env::remove_var("FERRIC_Q2_0_KERNEL"); }
            println!("    splitk everywhere {tk:.3}s ({:.1}x as fast); {}", t / tk, against(&v, &k));
        }
        return;
    }
    ferric_tensor::submit_log(limit / 4.0, has("--separate"));
    let mut worst: Vec<(usize, f64)> = Vec::new();
    for &n in &rows {
        // two points make the line; one point is taken as proportional
        let next = match worst[..] {
            [] => 0.0,
            [(r, w)] => w * n as f64 / r as f64,
            [.., (r0, w0), (r1, w1)] => w1 + (w1 - w0).max(0.0) / (r1 - r0) as f64 * (n - r1) as f64,
        };
        if next > limit / 2.0 { println!("{n} rows: NOT RUN, the longest submission would take about {next:.0} ms"); break; }
        let ids: Vec<u32> = (0..n as u32).map(|i| 1000 + i * 37 % 5000).collect();
        let t = std::time::Instant::now();
        let v = feed(&ids);
        assert!(v.iter().any(|x| *x != 0.0), "all-zero logits: a job was lost");
        let log = ferric_tensor::submit_log_take();
        let mut by: BTreeMap<String, (usize, f64, f64)> = BTreeMap::new();
        for s in &log {
            let k = if s.kernels.len() == 1 { s.kernels[0].clone() } else { format!("[{} dispatches, last {}]", s.kernels.len(), s.kernels.last().map(String::as_str).unwrap_or("-")) };
            let e = by.entry(k).or_default();
            *e = (e.0 + 1, e.1.max(s.ms), e.2 + s.ms);
        }
        let mut top: Vec<_> = by.into_iter().collect();
        top.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
        let max = log.iter().map(|s| s.ms).fold(0.0, f64::max);
        println!("{n} rows: {:.2}s, {} submissions, longest {max:.1} ms", t.elapsed().as_secs_f64(), log.len());
        for (k, (c, m, sum)) in top.iter().take(6) { println!("    {m:8.2} ms at most  {:9.1} ms in {c:5}  {k}", sum); }
        worst.push((n, max));
    }
    if let [.., (r0, w0), (r1, w1)] = worst[..] {
        let slope = (w1 - w0) / (r1 - r0) as f64;
        println!("a straight line from {r0} and {r1} rows: 131 rows {:.0} ms, 512 rows {:.0} ms; {limit:.0} ms at {:.0} rows",
                 w1 + slope * (131.0 - r1 as f64), w1 + slope * (512.0 - r1 as f64), r1 as f64 + (limit - w1) / slope);
    }
}
