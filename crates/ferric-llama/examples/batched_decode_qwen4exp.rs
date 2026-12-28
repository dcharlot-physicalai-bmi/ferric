//! **Batched decode on Qwen4 (`qwen4exp`)**: every sequence of a batch against the same sequence
//! decoded alone.
//!
//! `Qwen4Exp::forward_batch` advances N sequences by one token each in one pass. Three things in
//! this model belong to one sequence and must not reach another: the gated delta net's state and
//! conv window, the attention cells with their position and the selector's pooled block keys, and
//! the per-layer embedding's token history and conv window. A batched path that mixed them would
//! still print fluent text, so the check is on numbers: each sequence is decoded alone from a copy
//! of the same prefilled cache, and the greedy token ids must be identical, step for step.
//!
//! The sequences have different lengths and different content, so every row sits at its own
//! position with its own history. `--long` adds a batch in which two sequences are past the
//! selector's budget (more than 512 complete blocks, 2,052 tokens) and one is far short of it, so
//! the selector drops blocks for some rows and not for others, from different pooled keys.
//!
//! The logits are compared too. They are not expected to be equal to the last digit: a row
//! computed among N rows goes through the many-row kernels, alone through the one-row kernels,
//! and this model routes every row to 8 of 256 experts, so a difference in the sixth digit can
//! change one row's experts where two router probabilities are that close (see the module docs of
//! `qwen4exp` and `scripts/qwen4exp_vs_reference.sh`). The largest and the median difference are
//! printed for each batch.
//!
//!   cargo run -q -p ferric-llama --example batched_decode_qwen4exp --release -- <model-00001-of-0000N.gguf> [steps] [--long]
use ferric_core::Context;
use ferric_gguf::GgufFile;
use ferric_llama::qwen4exp::{Cache, Qwen4Exp};
use std::sync::Arc;

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for j in 1..row.len() { if row[j] > row[best] { best = j; } }
    best as u32
}

/// The gap between the best and the second-best logit of a row.
fn top_gap(row: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &x in row { if x > a { b = a; a = x; } else if x > b { b = x; } }
    a - b
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(path) = args.get(1) else {
        eprintln!("usage: batched_decode_qwen4exp <model-00001-of-0000N.gguf> [steps] [--long]");
        std::process::exit(2);
    };
    let steps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(24);
    let long = args.iter().any(|a| a == "--long");
    println!("model: {path}\nsteps: {steps}");
    let ctx = Arc::new(pollster::block_on(Context::new()).expect("gpu"));
    let g = GgufFile::open(path).expect("open");
    let m = Qwen4Exp::load(&ctx, &g).expect("load");
    let vn = m.cfg.n_vocab;

    // Different content per sequence: ordinary vocabulary ids, a different stride for each.
    let prompt = |i: usize, len: usize| -> Vec<u32> {
        (0..len).map(|j| ((1000 + 7919 * j + 104_729 * i + 31 * i * j) % 150_000) as u32).collect()
    };
    let mut batches: Vec<Vec<usize>> = vec![vec![6, 19], vec![6, 19, 41], vec![6, 19, 41, 77]];
    if long { batches.push(vec![2060, 33, 2075]); }

    let mut failed = false;
    for lens in &batches {
        let n = lens.len();
        // Prefill each sequence once; the solo and the batched decode start from copies of it.
        let mut start: Vec<(Cache, u32)> = Vec::new();
        for (i, &len) in lens.iter().enumerate() {
            let mut c = Cache::new(&m.cfg);
            let l = pollster::block_on(m.forward_last(&prompt(i, len), &mut c).to_vec());
            start.push((c, argmax(&l)));
        }
        let before = m.selector_stats();

        // each sequence alone
        let mut solo_ids: Vec<Vec<u32>> = Vec::new();
        let mut solo_rows: Vec<Vec<Vec<f32>>> = Vec::new();
        let t0 = std::time::Instant::now();
        for (c, first) in &start {
            let (mut c, mut tok) = (c.clone(), *first);
            let (mut ids, mut rows) = (vec![tok], Vec::new());
            for _ in 1..steps {
                let l = pollster::block_on(m.forward_last(&[tok], &mut c).to_vec());
                tok = argmax(&l);
                ids.push(tok);
                rows.push(l);
            }
            solo_ids.push(ids);
            solo_rows.push(rows);
        }
        let t_solo = t0.elapsed().as_secs_f64();
        let mid = m.selector_stats();

        // the same sequences in one batch
        let mut caches: Vec<Cache> = start.iter().map(|(c, _)| c.clone()).collect();
        let mut next: Vec<u32> = start.iter().map(|(_, t)| *t).collect();
        let mut bat_ids: Vec<Vec<u32>> = next.iter().map(|&t| vec![t]).collect();
        let mut diffs: Vec<f32> = Vec::new();
        // per sequence: the first step whose top token differs, with the solo run's top-two gap there
        let mut split: Vec<Option<(usize, f32, f32)>> = vec![None; n];
        let t1 = std::time::Instant::now();
        for s in 1..steps {
            let mut refs: Vec<&mut Cache> = caches.iter_mut().collect();
            let logits = pollster::block_on(m.forward_batch(&next, &mut refs).to_vec());
            assert_eq!(logits.len(), n * vn, "forward_batch must return one row per sequence");
            for i in 0..n {
                let row = &logits[i * vn..(i + 1) * vn];
                next[i] = argmax(row);
                bat_ids[i].push(next[i]);
                // comparable only while this sequence was fed the same tokens in both runs
                if split[i].is_some() { continue; }
                let d = row.iter().zip(&solo_rows[i][s - 1]).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                diffs.push(d);
                if next[i] != solo_ids[i][s] { split[i] = Some((s, top_gap(&solo_rows[i][s - 1]), d)); }
            }
        }
        let t_bat = t1.elapsed().as_secs_f64();
        let after = m.selector_stats();

        diffs.sort_by(|a, b| a.total_cmp(b));
        let same = (0..n).filter(|&i| solo_ids[i] == bat_ids[i]).count();
        println!("lengths {lens:?}: {same} of {n} sequences have the same {steps} ids batched as alone; \
                  |logit difference| median {:.1e}, max {:.1e} over {} rows; decode {t_solo:.1}s alone, {t_bat:.1}s batched ({:.2}x)",
                 diffs[diffs.len() / 2], diffs[diffs.len() - 1], diffs.len(), t_solo / t_bat);
        if after.queries > before.queries {
            println!("  selector: {} queries dropped blocks alone, {} batched", mid.queries - before.queries, after.queries - mid.queries);
            if mid.queries - before.queries != after.queries - mid.queries { failed = true; println!("  FAIL: the two counts differ"); }
        }
        for i in 0..n {
            if let Some((s, gap, d)) = split[i] {
                failed = true;
                println!("  FAIL: sequence {i} (length {}) parts at step {s}: alone {} batched {}; alone, the top two logits are {gap:.3e} apart, and the row differs by {d:.3e}",
                         lens[i], solo_ids[i][s], bat_ids[i][s]);
            }
        }
    }
    if failed { std::process::exit(1); }
    println!("PASS: every sequence decodes to the same ids in a batch as alone");
}
