//! **The weights do not need to be in memory.** Generate, push every weight page out of memory,
//! generate again from the drive, and require the same tokens.
//!
//!     FERRIC_FILE_WEIGHTS=1 cargo run --release -p ferric-llama --example file_weights_evict -- <qwen3.gguf> [n]
//!
//! With file-backed weights (`ferric_tensor::filew`) a weight is a span of the mapped model file.
//! This asks the system to page all of them out between two greedy runs of the same prompt and
//! reports how much of the file was in memory before, after the push, and after the second run.
//! The second run must produce exactly the first run's tokens: where the bytes were served from may
//! change the time and never the result.
use ferric_core::Context;
use ferric_gguf::{GgufFile, Meta};
use ferric_llama::qwen3::{self, Qwen3};
use ferric_llama::qwen35::{self, file_weights_page_out, file_weights_resident, Qwen35};
use ferric_tokenizer::Bpe;
use std::collections::HashMap;
use std::sync::Arc;

fn gb(b: usize) -> f64 { b as f64 / (1u64 << 30) as f64 }

/// Either loader, behind one step: the dense Qwen3 family, or the gated-delta-net hybrids (the
/// Ternary Bonsai 2 line among them).
enum Model { Dense(Qwen3), Hybrid(Qwen35) }
enum Kept { Dense(qwen3::Cache), Hybrid(qwen35::Cache) }
impl Model {
    fn n_vocab(&self) -> usize { match self { Model::Dense(m) => m.cfg.n_vocab, Model::Hybrid(m) => m.cfg.n_vocab } }
    fn fresh(&self) -> Kept { match self { Model::Dense(m) => Kept::Dense(qwen3::Cache::new(&m.cfg)), Model::Hybrid(m) => Kept::Hybrid(qwen35::Cache::new(&m.cfg)) } }
    fn step(&self, tokens: &[u32], kept: &mut Kept) -> ferric_tensor::Tensor {
        match (self, kept) {
            (Model::Dense(m), Kept::Dense(c)) => m.forward_cached(tokens, c),
            (Model::Hybrid(m), Kept::Hybrid(c)) => m.forward_cached(tokens, c, m.layers.len()),
            _ => unreachable!("a cache made by the other loader"),
        }
    }
}

fn main() { pollster::block_on(run()); }
async fn run() {
    assert!(std::env::var_os("FERRIC_FILE_WEIGHTS").is_some(), "set FERRIC_FILE_WEIGHTS=1: this checks the file-backed mode");
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: file_weights_evict <model.gguf> [n]");
    let n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(24);
    let ctx = Arc::new(Context::new().await.unwrap());
    let g = GgufFile::open(path).unwrap();
    let tokens: Vec<String> = match g.metadata.get("tokenizer.ggml.tokens") {
        Some(Meta::Arr(a)) => a.iter().map(|m| if let Meta::Str(s) = m { s.clone() } else { String::new() }).collect(),
        _ => panic!("no tokens"),
    };
    let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
    let merges: Vec<(String, String)> = match g.metadata.get("tokenizer.ggml.merges") {
        Some(Meta::Arr(a)) => a.iter().filter_map(|m| if let Meta::Str(s) = m {
            s.split_once(' ').map(|(x, y)| (x.to_string(), y.to_string()))
        } else { None }).collect(),
        _ => panic!("no merges"),
    };
    let bpe = Bpe::new(vocab, &merges);
    let t0 = std::time::Instant::now();
    let arch = match g.metadata.get("general.architecture") { Some(Meta::Str(a)) => a.clone(), _ => String::new() };
    let m = if arch.starts_with("qwen35") || arch.contains("hadamard") { Model::Hybrid(Qwen35::load(&ctx, &g).unwrap()) }
            else { Model::Dense(Qwen3::load(&ctx, &g).unwrap()) };
    let n_vocab = m.n_vocab();
    let bos_id = match g.metadata.get("tokenizer.ggml.bos_token_id") { Some(Meta::U(v)) => Some(*v as u32), _ => None };
    let add_bos = match g.metadata.get("tokenizer.ggml.add_bos_token") { Some(Meta::Bool(b)) => *b, _ => bos_id.is_some() };
    let mut ids = bpe.encode("The capital of France is");
    if add_bos { if let Some(b) = bos_id { ids.insert(0, b); } }
    let (r, total) = file_weights_resident();
    println!("{path}\n  loaded in {:?}; weights served from the file: {:.2} GB; in memory now: {:.2} GB", t0.elapsed(), gb(total), gb(r));
    assert!(total > 0, "no weight is file-backed: nothing to check");

    let argmax = |row: &[f32]| (0..n_vocab).max_by(|&a, &b| row[a].partial_cmp(&row[b]).unwrap()).unwrap() as u32;
    let generate = |label: &'static str| {
        let (m, ids) = (&m, &ids);
        async move {
            let mut cache = m.fresh();
            let mut seq = ids.clone();
            let t = std::time::Instant::now();
            let mut first = 0.0;
            for step in 0..n {
                let logits = if step == 0 { m.step(ids, &mut cache) } else { m.step(&seq[seq.len() - 1..], &mut cache) };
                let v = logits.to_vec().await;
                seq.push(argmax(&v[v.len() - n_vocab..]));
                if step == 0 { first = t.elapsed().as_secs_f64() * 1e3; }
            }
            let per = (t.elapsed().as_secs_f64() * 1e3 - first) / (n - 1).max(1) as f64;
            let (r, _) = file_weights_resident();
            println!("  {label}: first token {first:.0} ms, then {per:.1} ms a token; in memory after: {:.2} GB", gb(r));
            seq
        }
    };
    let a = generate("run 1, as loaded        ").await;
    // A Metal buffer over file pages keeps them in memory while it lives, so first let the
    // buffers go (they are re-adopted on the next use), then ask for the pages back.
    let (held_before, _) = ferric_tensor::filew::held();
    ferric_tensor::filew::release_all(&ctx);
    println!("  device buffers let go: {:.2} GB were held", gb(held_before as usize));
    let took = file_weights_page_out();
    // The push is a request; give the system a moment, then read what it actually did.
    std::thread::sleep(std::time::Duration::from_millis(500));
    let (r, _) = file_weights_resident();
    println!("  pushed out of memory (request {}): in memory now: {:.2} GB of {:.2} GB",
             if took { "taken" } else { "refused" }, gb(r), gb(total));
    let b = generate("run 2, from the drive   ").await;
    let c2 = generate("run 3, back in memory   ").await;
    // The same again under a bound: at most `budget` of weights held as device buffers at once.
    let budget: u64 = std::env::var("EVICT_BUDGET_MB").ok().and_then(|s| s.parse().ok()).unwrap_or(1024);
    ferric_tensor::filew::set_budget(Some(budget << 20));
    ferric_tensor::filew::release_all(&ctx);
    let d = generate("run 4, bounded          ").await;
    let (held_now, let_go) = ferric_tensor::filew::held();
    println!("  bound {budget} MB: held now {:.2} GB; spans let go and re-adopted so far: {let_go}", gb(held_now as usize));
    if a != d { eprintln!("\nFAIL: the tokens changed under a memory bound"); std::process::exit(1); }
    if a != b || a != c2 {
        eprintln!("\nFAIL: the tokens changed with where the weights were served from");
        std::process::exit(1);
    }
    println!("\nPASS: {} tokens identical in all four runs", a.len() - ids.len());
}
