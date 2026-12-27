//! How fast is a language model here, and where does the time go? Fed as `ferric-serve` feeds it: the prompt in one call
//! with the last row's logits read, then greedy steps of one token.
//!
//!   lm_speed <model.gguf> <ids file: one prompt a line, comma-separated ids> [--gen 32] [--reps 2] [--kernels]
//!
//! For every prompt: dispatches, submissions, readbacks, the time the host waited in a readback, and the ids chosen. The
//! first repetition compiles kernels; the last is printed. `--kernels` (with `FERRIC_GPUPROF=1`) repeats the prompt and
//! four steps with every dispatch timed on the device's own clock and prints the sums by kernel: shares, not a speed.
//! `scripts/lm_speed.sh` puts a llama.cpp server's numbers beside them. (`qwen4exp_speed` is this for Qwen4 and pictures.)
use ferric_core::Context;
use ferric_gguf::{GgufFile, GgufSource, Meta};
use ferric_llama::arch::Runtime;
use ferric_llama::{qwen3, qwen35};
use std::time::Instant;

fn argmax(v: &[f32]) -> u32 { (0..v.len()).fold(0, |b, j| if v[j] > v[b] { j } else { b }) as u32 }

struct Cost { s: f64, dispatches: u64, submits: u64, reads: u64, read_s: f64, host: [f64; 4] }
fn measured<R>(f: impl FnOnce() -> R) -> (R, Cost) {
    ferric_tensor::reset_op_counters();
    ferric_tensor::reset_host_ns();
    let t = Instant::now();
    let r = f();
    let s = t.elapsed().as_secs_f64();
    let ((dispatches, submits), (reads, ns)) = (ferric_tensor::op_counters(), ferric_tensor::read_counters());
    let (a, b, c, d) = ferric_tensor::host_ns();
    (r, Cost { s, dispatches, submits, reads, read_s: ns as f64 / 1e9, host: [a, b, c, d].map(|x| x as f64 / 1e6) })
}

enum M { Dense(Box<qwen3::Qwen3>), Hybrid(Box<qwen35::Qwen35>) }
enum C { Dense(qwen3::Cache), Hybrid(qwen35::Cache) }
impl M {
    fn cache(&self) -> C { match self { M::Dense(m) => C::Dense(qwen3::Cache::new(&m.cfg)), M::Hybrid(m) => C::Hybrid(qwen35::Cache::new(&m.cfg)) } }
    /// The last row's logits.
    fn feed(&self, ids: &[u32], c: &mut C) -> Vec<f32> {
        match (self, c) {
            (M::Dense(m), C::Dense(c)) => m.forward_cached_last_host(ids, c),
            (M::Hybrid(m), C::Hybrid(c)) => {
                let nv = m.cfg.n_vocab;
                let full = m.forward_cached(ids, c, m.cfg.n_layer);
                pollster::block_on(full.reshape(&[ids.len(), nv]).narrow(0, ids.len() - 1, 1).contiguous().to_vec())
            }
            _ => unreachable!(),
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str, d: usize| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).map_or(d, |v| v.parse().expect(k));
    let (Some(model), Some(ids)) = (a.first(), a.get(1)) else { eprintln!("usage: lm_speed <model.gguf> <ids file> [--gen N] [--reps N] [--kernels]"); std::process::exit(2) };
    let (n_gen, reps, kernels) = (opt("--gen", 32), opt("--reps", 2), a.iter().any(|x| x == "--kernels"));
    let ctx = std::sync::Arc::new(pollster::block_on(Context::new()).expect("gpu"));
    let t = Instant::now();
    let g = GgufFile::open(model).expect("open");
    let opened = t.elapsed().as_secs_f64();
    let Some(Meta::Str(arch)) = g.metadata().get("general.architecture") else { panic!("no architecture") };
    let m = match ferric_llama::arch::resolve(arch).expect("arch").runtime {
        Runtime::Dense => M::Dense(Box::new(qwen3::Qwen3::load(&ctx, &g).expect("load"))),
        Runtime::Hybrid => M::Hybrid(Box::new(qwen35::Qwen35::load(&ctx, &g).expect("load"))),
        r => panic!("{} is not handled here", r.label()),
    };
    println!("ferric on {} [{:?}]: {arch} loaded in {:.1}s ({opened:.1}s of it the header)", ctx.adapter_name, ctx.backend, t.elapsed().as_secs_f64());
    let show = |what: &str, per: f64| {
        let v = ferric_tensor::gpu_prof_take();
        println!("    {what}: {:.1} ms on the device's clock", v.iter().map(|x| x.2).sum::<f64>() / per);
        for (k, n, ms) in v.iter().take(24) { println!("      {:9.2} ms in {:6.0}  {k}", ms / per, *n as f64 / per); }
    };
    for line in std::fs::read_to_string(ids).expect("ids file").lines().filter(|l| !l.trim().is_empty()) {
        let ids: Vec<u32> = line.split(',').map(|x| x.trim().parse().expect("id")).collect();
        for rep in 0..reps {
            let mut c = m.cache();
            let (mut last, p) = measured(|| m.feed(&ids, &mut c));
            assert!(last.iter().any(|x| *x != 0.0), "all-zero logits: a job was lost");
            let mut out = vec![argmax(&last)];
            let (_, d) = measured(|| while out.len() < n_gen { last = m.feed(&[*out.last().unwrap()], &mut c); out.push(argmax(&last)); });
            if rep + 1 < reps { continue; }
            let n = (n_gen - 1).max(1) as u64;
            println!("  {} ids: prompt {:.0} ms ({:.0}/s), {} dispatches in {} submissions, {} readbacks, {:.0} ms waiting in them",
                     ids.len(), p.s * 1e3, ids.len() as f64 / p.s, p.dispatches, p.submits, p.reads, p.read_s * 1e3);
            println!("    decode {:.1}/s ({:.1} ms a token): {} dispatches in {} submissions, {} readbacks, {:.1} ms waiting in them",
                     n as f64 / d.s, d.s * 1e3 / n as f64, d.dispatches / n, d.submits / n, d.reads / n, d.read_s * 1e3 / n as f64);
            println!("    host: {:.1} ms finding pipelines, {:.1} binding, {:.1} recording, {:.1} on small buffers, a token", d.host[0] / n as f64, d.host[1] / n as f64, d.host[2] / n as f64, d.host[3] / n as f64);
            println!("    gen={}", out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        }
        if kernels {
            let mut c = m.cache();
            if !ferric_tensor::gpu_prof_start(&ctx) { println!("    no device clock (FERRIC_GPUPROF=1 not set, or no timestamp queries here)"); continue; }
            let mut tok = argmax(&m.feed(&ids, &mut c));
            show("prompt by kernel", 1.0);
            ferric_tensor::gpu_prof_start(&ctx);
            for _ in 0..4 { tok = argmax(&m.feed(&[tok], &mut c)); }
            show("one token by kernel", 4.0);
        }
    }
}
