//! Dump LFM2/LFM3 logits on EXACT token ids, in the format of the reference tool
//! (`dumplogits`, built from llama.cpp): float32, `n_vocab` per row, one row per prompt position,
//! then one row per greedy step.
//!
//!   lfm3_logits <model.gguf> <id,id,...> <out.bin> [--gen N] [--step]
//!
//! `--step` feeds the prompt one token at a time (the cached decode path) instead of one prefill, so
//! the two paths can be compared with each other as well as with the reference.
use ferric_core::Context;
use ferric_gguf::GgufFile;
use ferric_llama::lfm2::{Cache, Lfm2};
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 { eprintln!("usage: {} model ids out.bin [--gen N] [--step]", a[0]); std::process::exit(2); }
    let ids: Vec<u32> = a[2].split(',').map(|s| s.trim().parse().expect("id")).collect();
    let mut n_gen = 0usize; let mut step = false;
    let mut i = 4;
    while i < a.len() {
        match a[i].as_str() { "--gen" => { i += 1; n_gen = a[i].parse().unwrap(); } "--step" => step = true, o => panic!("unknown {o}") }
        i += 1;
    }
    let ctx = std::sync::Arc::new(pollster::block_on(Context::new()).expect("gpu"));
    let g = GgufFile::open(&a[1]).expect("open");
    let m = Lfm2::load(&ctx, &g).expect("load");
    let nv = m.cfg.n_vocab;
    let mut cache = Cache::new(&m.cfg);
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[3]).expect("out"));
    let mut put = |v: &[f32]| { for x in v { f.write_all(&x.to_le_bytes()).unwrap(); } };
    let mut last: Vec<f32>;
    if step {
        last = Vec::new();
        for t in &ids { last = pollster::block_on(m.forward(&[*t], &mut cache).to_vec()); put(&last); }
    } else {
        let all = pollster::block_on(m.forward(&ids, &mut cache).to_vec());
        put(&all);
        last = all[all.len() - nv..].to_vec();
    }
    let mut out = Vec::new();
    for gi in 0..n_gen {
        let mut best = 0; for j in 1..nv { if last[j] > last[best] { best = j; } }
        out.push(best as u32);
        if gi + 1 == n_gen { break; }
        last = pollster::block_on(m.forward(&[best as u32], &mut cache).to_vec());
        put(&last);
    }
    println!("n_vocab={nv} n={}", ids.len());
    if n_gen > 0 { println!("gen={}", out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")); }
}
