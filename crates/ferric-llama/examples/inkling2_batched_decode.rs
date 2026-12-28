//! **Inkling 2 batched decode: N sequences advanced by one token in one pass, checked against each
//! sequence decoded alone.**
//!
//!   inkling2_batched_decode <Inkling-2-*.gguf> [steps]
//!
//! A sequence carries 48 cache slots (24 layers, the 12 core ones visited three times), each with its
//! own K/V rows and four short-convolution histories, and the full-attention layers scale by the
//! absolute position. Any of those crossing between rows gives fluent text, finite logits and no
//! error, so every sequence is run again ALONE through `Inkling2::forward` and compared: the token ids
//! must be identical and the whole logits row is compared at every step.
//!
//! What makes this able to fail (the same rules as `lfm2_batched_decode.rs`):
//! - real text, so the model sits on live decisions instead of a repeated token (a sequence that
//!   only repeats one token is rejected below);
//! - prompts of different lengths, so every row is at a different position; from n = 3 up the last
//!   two sequences have the SAME length and different text, so only their own state tells them apart;
//! - the logits row, not only its argmax.
//!
//! The forward pass runs on the device unless `FERRIC_INKLING2_HOST=1`. On the host a row's arithmetic does
//! not depend on the rows beside it, so the difference must be exactly 0. The device's kernels keep the same
//! rule, and 0 is what they give for a file whose projections are Q8_0; other types go through the generic
//! packed multiplies, where a `[N, d]` multiply may add in another order than a `[1, d]` one, so the bound
//! there is 1e-3 on logits of magnitude ~30 (the bound the reference comparison uses). The measured value is
//! printed.
use ferric_gguf::{GgufFile, Meta};
use ferric_llama::inkling2::{Cache, Inkling2};
use std::sync::Arc;

const TEXTS: [&str; 8] = [
    "The capital of France is Paris, and the capital city of Germany is Berlin, which sits on the river Spree in the north east.",
    "In 1969 a crew of three astronauts travelled to the Moon, and two of them walked on its surface while the third stayed in orbit above.",
    "Water boils at one hundred degrees Celsius at sea level, but on a high mountain the lower pressure means it boils at a cooler temperature.",
    "A short convolution keeps a rolling window of the previous timesteps, so the cost of one more token does not grow with how long the sequence already is.",
    "The library was quiet that afternoon, and the only sound came from the rain against the tall windows facing the garden and the old stone wall.",
    "To make bread you need flour, water, salt and yeast, and the most important ingredient after those four is simply enough time for the dough to rise.",
    "Every ship that leaves the harbour carries a log book, and the first entry of each voyage records the weather, the tide and the names of the crew.",
    "Electric motors turn current into torque, and the interesting engineering question is not peak power at all but how many joules the whole task costs.",
];

fn main() {
    // The model path comes from argv and nowhere else: a default would test another file silently.
    let path = std::env::args().nth(1).expect("usage: inkling2_batched_decode <model.gguf> [steps]");
    let steps: usize = std::env::args().nth(2).map(|s| s.parse().expect("steps")).unwrap_or(16);
    println!("model: {path}");
    let g = GgufFile::open(&path).expect("open");
    let host = std::env::var("FERRIC_INKLING2_HOST").is_ok_and(|v| v == "1");
    let m = if host { Inkling2::load(&g) } else {
        let ctx = Arc::new(pollster::block_on(ferric_core::Context::new()).expect("no GPU (FERRIC_INKLING2_HOST=1 runs on the host)"));
        Inkling2::load_on(&ctx, &g)
    }.expect("load");
    let tol: f32 = if m.on_device() { 1e-3 } else { 0.0 };
    println!("Inkling 2 on the {} · {} layers, {} cache slots · d={} · vocab={} · bound on a logit {tol:e}",
             if m.on_device() { "device" } else { "host" }, m.cfg.n_layer, m.cfg.n_slot, m.cfg.d, m.cfg.n_vocab);

    let toks: Vec<String> = match g.metadata.get("tokenizer.ggml.tokens") {
        Some(Meta::Arr(v)) => v.iter().map(|x| if let Meta::Str(s) = x { s.clone() } else { String::new() }).collect(),
        _ => panic!("no tokenizer.ggml.tokens"),
    };
    let vocab: std::collections::HashMap<String, u32> = toks.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
    let merges: Vec<(String, String)> = match g.metadata.get("tokenizer.ggml.merges") {
        Some(Meta::Arr(v)) => v.iter().filter_map(|x| if let Meta::Str(s) = x {
            s.split_once(' ').map(|(p, q)| (p.into(), q.into())) } else { None }).collect(),
        _ => Vec::new(),
    };
    let pre = match g.metadata.get("tokenizer.ggml.pre") { Some(Meta::Str(s)) => Some(s.as_str()), _ => None };
    let bpe = ferric_tokenizer::Bpe::new_with_pre(vocab, &merges, ferric_tokenizer::Pre::from_gguf(pre));
    let full: Vec<Vec<u32>> = TEXTS.iter().map(|t| {
        let ids = bpe.encode(t);
        assert!(ids.len() >= 23, "text tokenises to {} ids, the longest prompt needs 23: {t:?}", ids.len());
        ids
    }).collect();

    let vn = m.cfg.n_vocab;
    let am = |row: &[f32]| row.iter().enumerate().fold((0usize, f32::MIN), |a, (i, &x)| if x > a.1 { (i, x) } else { a }).0 as u32;
    let mut worst = 0f32;
    let mut failed = false;
    let sizes: Vec<usize> = std::env::var("INKLING2_BATCH_SIZES").ok()
        .map(|s| s.split(',').map(|x| x.parse().expect("batch size")).collect()).unwrap_or_else(|| vec![2, 3, 4, 8]);
    for &n in &sizes {
        // Different lengths, except that from n = 3 the last sequence has the length of the one before it.
        let plen = |i: usize| if n >= 3 && i + 1 == n { 5 + 3 * (i - 1) } else { 5 + 3 * i };
        let prompts: Vec<Vec<u32>> = (0..n).map(|i| full[i][..plen(i)].to_vec()).collect();

        // Each sequence alone.
        let t0 = std::time::Instant::now();
        let mut solo_tok: Vec<Vec<u32>> = Vec::new();
        let mut solo_lg: Vec<Vec<Vec<f32>>> = Vec::new();
        for p in &prompts {
            let mut c = Cache::new(&m.cfg);
            let mut tok = am(&m.forward_last(p, &mut c).expect("forward"));
            let (mut out, mut lgs) = (vec![tok], Vec::new());
            for _ in 1..steps {
                let l = m.forward_last(&[tok], &mut c).expect("forward");
                tok = am(&l);
                out.push(tok);
                lgs.push(l);
            }
            solo_tok.push(out);
            solo_lg.push(lgs);
        }
        let solo_s = t0.elapsed().as_secs_f32();
        // The same sequences, one pass per step for all of them. The prompts go in one by one (their
        // lengths differ); the decode steps are what repeats.
        let mut caches: Vec<Cache> = Vec::new();
        let mut next: Vec<u32> = Vec::new();
        for p in &prompts {
            let mut c = Cache::new(&m.cfg);
            next.push(am(&m.forward_last(p, &mut c).expect("forward")));
            caches.push(c);
        }
        let mut bat_tok: Vec<Vec<u32>> = next.iter().map(|&t| vec![t]).collect();
        let mut dmax = 0f32;
        let t1 = std::time::Instant::now();
        for s in 1..steps {
            let mut refs: Vec<&mut Cache> = caches.iter_mut().collect();
            let logits = m.forward_batch(&next, &mut refs).expect("forward_batch");
            for i in 0..n {
                let row = &logits[i * vn..(i + 1) * vn];
                // Compared while the two runs still share a context: after a token differs they are
                // different texts, and the token check below reports that.
                if bat_tok[i][..] == solo_tok[i][..s] {
                    for (a, b) in row.iter().zip(&solo_lg[i][s - 1]) { dmax = dmax.max((a - b).abs()); }
                }
                next[i] = am(row);
                bat_tok[i].push(next[i]);
            }
        }
        let bat_s = t1.elapsed().as_secs_f32();
        let same = (0..n).all(|i| bat_tok[i] == solo_tok[i]);
        // A sequence that only repeats one token cannot show a wrong state.
        let distinct: Vec<usize> = solo_tok.iter().map(|s| s.iter().copied().collect::<std::collections::BTreeSet<u32>>().len()).collect();
        let live = distinct.iter().all(|&k| k > 2);
        worst = worst.max(dmax);
        let ok = same && live && dmax <= tol;
        failed |= !ok;
        println!("n={n}: prompt lengths {:?}, {} steps: token ids {} · max |logit difference| {dmax:.3e} · distinct tokens per sequence {distinct:?} · \
                  batched {:.2} tokens/s over the {n} sequences ({:.3}s per step) · {}",
                 (0..n).map(plen).collect::<Vec<_>>(), steps - 1, if same { "identical" } else { "DIFFER" },
                 (n * (steps - 1)) as f32 / bat_s, bat_s / (steps - 1) as f32, if ok { "ok" } else { "FAIL" });
        if !same {
            for i in 0..n { if bat_tok[i] != solo_tok[i] { println!("  sequence {i}: alone {:?}\n              batched {:?}", solo_tok[i], bat_tok[i]); } }
        }
        if !live { println!("  a sequence repeats one or two tokens: this run could not have shown a wrong state"); }
        let _ = solo_s;
    }
    println!("worst |logit difference| over all batch sizes: {worst:.3e} (bound {tol:e})");
    if failed { println!("FAIL"); std::process::exit(1); }
    println!("PASS: every sequence of every batch decodes to the same token ids as it does alone");
}
