//! How fast is Qwen4 (`qwen4exp`) here, and where does the time go?
//!
//!   qwen4exp_speed <model-00001-of-0000N.gguf> <ids file: one prompt a line, comma-separated ids> [--gen 32] [--kernels] [--reps 2]
//!                  [--mmproj projector.gguf --picture picture.ppm]
//!
//! For every prompt: the prompt in one call, then greedy steps, each with the dispatches, submissions and
//! readbacks it took, the time the host waited in a readback, and the ids chosen. The first repetition compiles
//! kernels; the last is printed. With the experts copied as they are picked (`FERRIC_FILE_WEIGHTS=experts`, bounded by
//! `FERRIC_FILE_BUDGET_MB`), also how many had to be, and what was read from the drive. `--kernels` (with `FERRIC_GPUPROF=1`) repeats the prompt and four steps with every
//! dispatch timed on the device's own clock and prints the sums by kernel: read those as shares, not as a speed.
//! `scripts/qwen4exp_speed.sh` puts the reference server's numbers beside them.
use ferric_core::Context;
use ferric_gguf::GgufFile;
use ferric_llama::qwen3vl_image::{preprocess, PreprocCfg, KEYS_DEFAULT};
use ferric_llama::qwen3vl_vision::VisionTower;
use ferric_llama::qwen4exp::{Cache, Picture, Qwen4Exp};
use ferric_tensor::{image::read_ppm, Tensor};
use std::time::Instant;

fn argmax(v: &[f32]) -> u32 { (0..v.len()).fold(0, |b, j| if v[j] > v[b] { j } else { b }) as u32 }

struct Cost { s: f64, dispatches: u64, submits: u64, reads: u64, read_s: f64, /** Picks, those that were copied first, their bytes, and bytes read from the drive. */ picks: [f64; 4] }
impl Cost {
    /// For `n` tokens, a line about the experts when any were picked on the host.
    fn say_picks(&self, n: f64) {
        let [picks, copied, bytes, drive] = self.picks;
        if picks > 0.0 { println!("    experts: {:.0} picked a token (each once a pass), {:.1}% copied first, {:.0} MB a token; {:.0} MB a token from the drive", picks / n, 100.0 * copied / picks, bytes / n / 1e6, drive / n / 1e6); }
    }
}
fn picks() -> [f64; 4] {
    let h = ferric_tensor::filew::held_stats();
    [h.chosen_uses as f64, h.chosen_adopted as f64, h.chosen_adopted_bytes as f64, ferric_tensor::filew::storage_read().unwrap_or(0) as f64]
}
fn measured<R>(f: impl FnOnce() -> R) -> (R, Cost) {
    ferric_tensor::reset_op_counters();
    let before = picks();
    let t = Instant::now();
    let r = f();
    let s = t.elapsed().as_secs_f64();
    let ((dispatches, submits), (reads, ns)) = (ferric_tensor::op_counters(), ferric_tensor::read_counters());
    let after = picks();
    (r, Cost { s, dispatches, submits, reads, read_s: ns as f64 / 1e9, picks: std::array::from_fn(|i| after[i] - before[i]) })
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str, d: usize| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).map_or(d, |v| v.parse().expect(k));
    let (Some(model), Some(ids)) = (a.first(), a.get(1)) else { eprintln!("usage: qwen4exp_speed <model.gguf> <ids file> [--gen N] [--reps N] [--kernels]"); std::process::exit(2) };
    let (n_gen, reps, kernels) = (opt("--gen", 32), opt("--reps", 2), a.iter().any(|x| x == "--kernels"));
    let ctx = std::sync::Arc::new(pollster::block_on(Context::new()).expect("gpu"));
    let g = GgufFile::open(model).expect("open");
    let t = Instant::now();
    let m = Qwen4Exp::load(&ctx, &g).expect("load");
    println!("ferric on {} [{:?}]: loaded in {:.1}s", ctx.adapter_name, ctx.backend, t.elapsed().as_secs_f64());
    let show = |what: &str, per: f64| {
        let v = ferric_tensor::gpu_prof_take();
        println!("    {what}: {:.1} ms on the device's clock", v.iter().map(|x| x.2).sum::<f64>() / per);
        for (k, n, ms) in v.iter().take(24) { println!("      {:9.2} ms in {:6.0}  {k}", ms / per, *n as f64 / per); }
    };
    let text = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1));
    if let (Some(p), Some(pic)) = (text("--mmproj"), text("--picture")) {
        let t = Instant::now();
        let proj = GgufFile::open(p).expect("open projector");
        let pcfg = PreprocCfg::from_gguf(&proj.metadata).expect("projector constants");
        let tower = VisionTower::load_gguf(&ctx, &proj).expect("load tower");
        println!("  tower loaded in {:.1}s", t.elapsed().as_secs_f64());
        let img = read_ppm(&std::fs::read(pic).expect("picture")).expect("P6");
        for rep in 0..reps {
            let t = Instant::now();
            let (px, pl) = preprocess(&img, &pcfg, KEYS_DEFAULT).expect("preprocess");
            let pre = t.elapsed().as_secs_f64();
            let px = Tensor::from_vec(&ctx, &px, &[pl.patches(), 3 * pcfg.temporal_patch * pcfg.patch * pcfg.patch]);
            let encode = || { let (rows, _, _) = tower.encode_patches(&px, pl.grid_h, pl.grid_w).expect("encode"); let v = pollster::block_on(rows.to_vec()); (rows, v) };
            let ((rows, v), e) = measured(encode);
            let n = pl.tokens(pcfg.merge);
            let ids = vec![1000u32; n + 40];
            let mut c = Cache::new(&m.cfg);
            let picture = Picture { start: 20, rows: &rows, lines: pl.grid_h / pcfg.merge, cols: pl.grid_w / pcfg.merge };
            let (_, l) = measured(|| { let h = m.forward_pictures(&ids, &[picture], &mut c).expect("feed"); pollster::block_on(m.logits(&h.narrow(0, ids.len() - 1, 1).contiguous()).to_vec()) });
            if rep + 1 == reps {
                println!("  a picture of {} patches, {n} tokens: preprocessing {:.0} ms, tower {:.0} ms ({} dispatches in {} submissions), {} rows of prompt {:.0} ms; tower rows' sum {:.4}",
                         pl.patches(), pre * 1e3, e.s * 1e3, e.dispatches, e.submits, ids.len(), l.s * 1e3, v.iter().map(|x| *x as f64).sum::<f64>());
            }
        }
        if kernels && ferric_tensor::gpu_prof_start(&ctx) {
            let (px, pl) = preprocess(&img, &pcfg, KEYS_DEFAULT).expect("preprocess");
            let px = Tensor::from_vec(&ctx, &px, &[pl.patches(), 3 * pcfg.temporal_patch * pcfg.patch * pcfg.patch]);
            let _ = pollster::block_on(tower.encode_patches(&px, pl.grid_h, pl.grid_w).expect("encode").0.to_vec());
            show("tower by kernel", 1.0);
        }
    }
    for line in std::fs::read_to_string(ids).expect("ids file").lines().filter(|l| !l.trim().is_empty()) {
        let ids: Vec<u32> = line.split(',').map(|x| x.trim().parse().expect("id")).collect();
        for rep in 0..reps {
            let mut c = Cache::new(&m.cfg);
            let (mut last, p) = measured(|| pollster::block_on(m.forward_last(&ids, &mut c).to_vec()));
            assert!(last.iter().any(|x| *x != 0.0), "all-zero logits: a job was lost");
            let mut out = vec![argmax(&last)];
            let (_, d) = measured(|| while out.len() < n_gen { last = pollster::block_on(m.forward_last(&[*out.last().unwrap()], &mut c).to_vec()); out.push(argmax(&last)); });
            if rep + 1 < reps { continue; }
            let n = (n_gen - 1).max(1) as u64;
            println!("  {} ids: prompt {:.0} ms ({:.0}/s), {} dispatches in {} submissions, {} readbacks, {:.0} ms waiting in them",
                     ids.len(), p.s * 1e3, ids.len() as f64 / p.s, p.dispatches, p.submits, p.reads, p.read_s * 1e3);
            p.say_picks(ids.len() as f64);
            println!("    decode {:.1}/s ({:.1} ms a token): {} dispatches in {} submissions, {} readbacks, {:.1} ms waiting in them",
                     n as f64 / d.s, d.s * 1e3 / n as f64, d.dispatches / n, d.submits / n, d.reads / n, d.read_s * 1e3 / n as f64);
            d.say_picks(n as f64);
            println!("    gen={}", out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        }
        if kernels {
            let mut c = Cache::new(&m.cfg);
            if !ferric_tensor::gpu_prof_start(&ctx) { println!("    no device clock (FERRIC_GPUPROF=1 not set, or no timestamp queries here)"); continue; }
            let mut tok = argmax(&pollster::block_on(m.forward_last(&ids, &mut c).to_vec()));
            show("prompt by kernel", 1.0);
            ferric_tensor::gpu_prof_start(&ctx);
            for _ in 0..4 { tok = argmax(&pollster::block_on(m.forward_last(&[tok], &mut c).to_vec())); }
            show("one token by kernel", 4.0);
        }
    }
}
