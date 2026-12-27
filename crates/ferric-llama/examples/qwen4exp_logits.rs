//! Dump Qwen4 (`qwen4exp`) logits on EXACT token ids, in the format of the reference tool
//! (`dumplogits`, built from llama.cpp): float32, `n_vocab` per row, one row per prompt position,
//! then one row per greedy step.
//!
//!   qwen4exp_logits <model-00001-of-0000N.gguf> <id,id,...|@file> <out.bin> [--gen N] [--step] [--chunk N] [--tail K] [--from K] [--against dump.bin] [--bound-gb N]
//!
//! `--step` feeds the prompt one token at a time (the cached decode path) instead of one prefill;
//! `--chunk N` feeds it N tokens at a time (a prefill against a filled cache), and `--tail K`
//! then feeds the last K ids singly. `--from K` writes
//! only the prompt rows from position K on (a long prompt's dump is otherwise gigabytes); the
//! greedy rows are always written. `--against` compares every row written with the same row of an earlier dump
//! (two ways through the model on one file) and prints the largest and the median difference; when the greedy ids
//! part, the rows after that are left out. `--bound-gb N` keeps the process within N GB while it runs, as the server's
//! `--fit-gb` does after its plan; for a model that stays in its file (`FERRIC_FILE_WEIGHTS`).
use ferric_core::Context;
use ferric_gguf::GgufFile;
use ferric_llama::qwen4exp::{Cache, Qwen4Exp};
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 { eprintln!("usage: {} model ids|@file out.bin [--gen N] [--step] [--chunk N] [--tail K] [--from K]", a[0]); std::process::exit(2); }
    let id_text = match a[2].strip_prefix('@') { Some(p) => std::fs::read_to_string(p).expect("ids file"), None => a[2].clone() };
    let ids: Vec<u32> = id_text.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).map(|s| s.parse().expect("id")).collect();
    let (mut n_gen, mut chunk, mut from, mut tail, mut against, mut bound) = (0usize, 0usize, 0usize, 0usize, None, 0f64);
    let mut i = 4;
    while i < a.len() {
        match a[i].as_str() {
            "--gen" => { i += 1; n_gen = a[i].parse().unwrap(); }
            "--step" => chunk = 1,
            "--chunk" => { i += 1; chunk = a[i].parse().unwrap(); }
            "--from" => { i += 1; from = a[i].parse().unwrap(); }
            "--against" => { i += 1; against = Some(a[i].clone()); }
            "--bound-gb" => { i += 1; bound = a[i].parse().unwrap(); }
            "--tail" => { i += 1; tail = a[i].parse().unwrap(); }
            o => panic!("unknown {o}"),
        }
        i += 1;
    }
    let ctx = std::sync::Arc::new(pollster::block_on(Context::new()).expect("gpu"));
    let gb = (1u64 << 30) as f64;
    if bound > 0.0 {
        ferric_tensor::filew::watch(&ctx);
        ferric_tensor::bound::ask((bound * gb) as u64);
    }
    let g = GgufFile::open(&a[1]).expect("open");
    if bound > 0.0 {
        // What it settles at is counted as the server counts it.
        let before = ferric_tensor::filew::footprint().unwrap_or(0);
        let (m, need) = ferric_llama::fit::survey(&g, |dry| Qwen4Exp::load(&ctx, dry)).expect("load");
        let settled = before + ferric_llama::fit::stays(&need, m.cfg.n_vocab);
        assert!(ferric_tensor::bound::set(Some(ferric_tensor::bound::Bound { total: (bound * gb) as u64, work: 512 << 20, settled })), "this system does not say what a process takes");
    }
    let t0 = std::time::Instant::now();
    let m = Qwen4Exp::load(&ctx, &g).expect("load");
    eprintln!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
    let nv = m.cfg.n_vocab;
    let mut cache = Cache::new(&m.cfg);
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[3]).expect("out"));
    let mut old = against.map(|p| std::io::BufReader::new(std::fs::File::open(p).expect("the dump to compare with")));
    // per row: largest difference, whether every bit is equal, whether the top token is
    let mut diffs: Vec<(f32, bool, bool)> = Vec::new();
    let mut put = |v: &[f32]| {
        for x in v { f.write_all(&x.to_le_bytes()).unwrap(); }
        for row in v.chunks_exact(nv) {
            let Some(r) = &mut old else { return };
            let mut b = vec![0u8; 4 * nv];
            if std::io::Read::read_exact(r, &mut b).is_err() { old = None; return; }
            let o: Vec<f32> = b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            let top = |v: &[f32]| (0..nv).fold(0, |b, j| if v[j] > v[b] { j } else { b });
            let same = top(row) == top(&o);
            diffs.push((row.iter().zip(&o).fold(0f32, |m, (a, b)| m.max((a - b).abs())), row.iter().zip(&o).all(|(a, b)| a.to_bits() == b.to_bits()), same));
            // from the prompt's last row on, another top token means other tokens are fed
            if !same && diffs.len() >= ids.len() - from.min(ids.len() - 1) { old = None; }
        }
    };
    let mut last: Vec<f32> = Vec::new();
    let step = if chunk == 0 { ids.len() } else { chunk };
    let t1 = std::time::Instant::now();
    let mut done = 0usize;
    let head = ids.len() - tail.min(ids.len() - 1);
    for piece in ids[..head].chunks(step).chain(ids[head..].chunks(1)) {
        // the head runs only on the rows that are written (and on the prompt's last row)
        let h = m.forward_hidden_cached(piece, &mut cache);
        let n = piece.len();
        let skip = from.saturating_sub(done).min(n);
        done += n;
        let keep = if skip < n { skip } else if done == ids.len() { n - 1 } else { continue };
        let rows = pollster::block_on(m.logits(&h.narrow(0, keep, n - keep).contiguous()).to_vec());
        if skip < n { put(&rows); }
        last = rows[rows.len() - nv..].to_vec();
    }
    eprintln!("prompt of {} ids in {:.1}s", ids.len(), t1.elapsed().as_secs_f64());
    if last.iter().all(|&x| x == 0.0) {
        eprintln!("the device returned ALL-ZERO logits: a dropped buffer, not a model output; rerun on a quieter device");
        std::process::exit(3);
    }
    let t2 = std::time::Instant::now();
    let mut out = Vec::new();
    for gi in 0..n_gen {
        let mut best = 0; for j in 1..nv { if last[j] > last[best] { best = j; } }
        out.push(best as u32);
        if gi + 1 == n_gen { break; }
        last = pollster::block_on(m.forward_last(&[best as u32], &mut cache).to_vec());
        put(&last);
    }
    if n_gen > 1 { eprintln!("{} decode steps in {:.1}s", n_gen - 1, t2.elapsed().as_secs_f64()); }
    if !diffs.is_empty() {
        let mut d: Vec<f32> = diffs.iter().map(|x| x.0).collect();
        d.sort_by(f32::total_cmp);
        println!("against the dump: {} rows, |logit difference| median {:.1e}, max {:.1e}; {} rows bit for bit, same top token {}",
                 d.len(), d[d.len() / 2], d[d.len() - 1], diffs.iter().filter(|x| x.1).count(), diffs.iter().filter(|x| x.2).count());
    }
    let st = m.selector_stats();
    if st.queries > 0 {
        eprintln!("selector: {} queries past the budget, {} of {} scored blocks dropped, {} queries with a tie at the cut",
                  st.queries, st.dropped, st.scored, st.ties_at_cut);
    }
    if bound > 0.0 { println!("at most {:.2} GB of the {bound} allowed; weights held now {:.2}", ferric_tensor::bound::peak() as f64 / gb, ferric_tensor::filew::held().0 as f64 / gb); }
    println!("n_vocab={nv} n={}", ids.len());
    if n_gen > 0 { println!("gen={}", out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")); }
}
