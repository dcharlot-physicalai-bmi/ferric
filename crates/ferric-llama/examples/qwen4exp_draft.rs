//! Qwen4's next-N draft block (`blk.<n_layer>`, `nextn.*`; the reference calls it MTP), two ways.
//!
//! **Its numbers**, in the format of `examples/refgen/qwen4exp_mtp.cpp` (the reference's draft
//! context, fed as its speculative driver feeds it), so the two dumps compare row for row:
//!
//!   qwen4exp_draft <model-00001-of-0000N.gguf> <id,id,...|@file> <out.bin> [--draft K] [--h-from trunk_h.bin] [--hd draft_h.bin] [--step]
//!
//! float32, `n_vocab` per row: the block's logits at every prompt position (token `p` paired with
//! the trunk's wide residual of `p - 1`, zeros for the first), then a draft chain of K steps from
//! the trunk's greedy token after the prompt. `--h-from` takes the trunk residuals from a file
//! (the reference's, `--h` of its tool) instead of this runtime's own trunk, so the block is
//! compared on identical inputs; `--hd` writes the block's own wide residual of every row;
//! `--step` feeds the catch-up pairs one at a time instead of in one pass.
//!
//! **What drafting does to generation**:
//!
//!   qwen4exp_draft <model-00001-of-0000N.gguf> <id,id,...|@file> --spec N [--k K[,K...]]
//!
//! generates N tokens greedily one token per pass, then again with the block drafting K tokens
//! per pass (once for each K given) (every emitted token is still the trunk's own choice at a position whose inputs were
//! all confirmed; the drafts only decide how many positions one trunk pass covers), and prints
//! whether the ids are identical, how many drafts were accepted, and both times.
use ferric_core::Context;
use ferric_gguf::GgufFile;
use ferric_llama::qwen4exp::{Cache, DraftCache, Qwen4Exp};
use ferric_tensor::Tensor;
use std::io::Write;
use std::sync::Arc;

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for j in 1..row.len() { if row[j] > row[best] { best = j; } }
    best as u32
}

fn read_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 { eprintln!("usage: {} model ids|@file out.bin [--draft K] [--h-from f] [--hd f] [--step]\n       {} model ids|@file --spec N [--k K]", a[0], a[0]); std::process::exit(2); }
    let id_text = match a[2].strip_prefix('@') { Some(p) => std::fs::read_to_string(p).expect("ids file"), None => a[2].clone() };
    let ids: Vec<u32> = id_text.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).map(|s| s.parse().expect("id")).collect();
    let opt = |name: &str| a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).cloned();
    let ctx = Arc::new(pollster::block_on(Context::new()).expect("gpu"));
    let g = GgufFile::open(&a[1]).expect("open");
    let m = Qwen4Exp::load_with(&ctx, &g, true).expect("load");
    let (nv, hcd, n) = (m.cfg.n_vocab, m.cfg.hc * m.cfg.d, ids.len());
    let row = |t: &Tensor, i: usize| t.narrow(0, i, 1).contiguous();
    let host = |t: Tensor| pollster::block_on(t.to_vec());

    if a[3] == "--spec" {
        let n_gen: usize = a.get(4).and_then(|s| s.parse().ok()).expect("--spec N");
        let ks: Vec<usize> = opt("--k").unwrap_or_else(|| "1".into()).split(',').map(|s| s.parse::<usize>().expect("--k").max(1)).collect();
        let mut cache0 = Cache::new(&m.cfg);
        let wide = m.forward_wide(&ids, &mut cache0);
        let first = argmax(&host(m.logits(&m.head(&row(&wide, n - 1)))));

        // one token per pass
        let t0 = std::time::Instant::now();
        let (mut c, mut tok, mut plain) = (cache0.clone(), first, vec![first]);
        while plain.len() < n_gen {
            tok = argmax(&host(m.forward_last(&[tok], &mut c)));
            plain.push(tok);
        }
        let t_plain = t0.elapsed().as_secs_f64();
        println!("prompt {n} ids, {n_gen} greedy tokens");
        println!("plain: {t_plain:.2}s ({:.2} tok/s)", (n_gen - 1) as f64 / t_plain);
        println!("gen={}", plain.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));

        let mut all_same = true;
        for k_draft in ks {
        // drafting: the same start
        let mut cache = cache0.clone();
        let t1 = std::time::Instant::now();
        let mut dc = DraftCache::default();
        // the prompt's pairs: token p with the residual of p - 1, zeros before the first
        m.draft_start(&ids, &wide, &mut dc);
        let mut spec = vec![first];
        let mut unfed = vec![first];            // chosen tokens the trunk has not been fed
        let mut ptoks = vec![first];            // confirmed pairs the draft block has not been fed
        let mut phid = row(&wide, n - 1);
        let (mut drafted, mut accepted, mut passes) = (0usize, 0usize, 0usize);
        while spec.len() < n_gen {
            // draft K tokens: the confirmed pairs go into the block's cache, the guesses into a copy
            let wd = m.draft_wide(&ptoks, &phid, &mut dc);
            let mut hcur = row(&wd, ptoks.len() - 1);
            let mut probe = dc.clone();
            let mut drafts = Vec::with_capacity(k_draft);
            for j in 0..k_draft {
                if j > 0 { hcur = m.draft_wide(&[drafts[j - 1]], &hcur, &mut probe); }
                drafts.push(argmax(&host(m.draft_logits(&hcur))));
            }
            // verify: one trunk pass over the unfed tokens and the drafts
            let snap = cache.clone();
            let k = unfed.len();
            let toks: Vec<u32> = unfed.iter().copied().chain(drafts.iter().copied()).collect();
            let w = m.forward_wide(&toks, &mut cache);
            passes += 1;
            let lg = host(m.logits(&m.head(&w.narrow(0, k - 1, k_draft + 1).contiguous())));
            drafted += k_draft;
            let mut acc = 0;
            let mut last = 0u32;
            for j in 0..=k_draft {
                last = argmax(&lg[j * nv..(j + 1) * nv]);
                spec.push(last);
                if spec.len() >= n_gen || j == k_draft || last != drafts[j] { break; }
                acc += 1;
            }
            accepted += acc;
            if spec.len() >= n_gen { break; }
            // rows k-1 .. k-1+acc saw only confirmed tokens: they pair with the accepted drafts and `last`
            ptoks = drafts[..acc].iter().copied().chain([last]).collect();
            phid = w.narrow(0, k - 1, acc + 1).contiguous();
            if acc == k_draft {
                unfed = vec![last];
            } else {
                // a wrong guess is in the cache: back to before this pass, and feed the confirmed ones next time
                cache = snap;
                unfed.extend(drafts[..acc].iter().copied());
                unfed.push(last);
            }
        }
        let t_spec = t1.elapsed().as_secs_f64();
        let same = plain == spec;
        let at = plain.iter().zip(&spec).position(|(x, y)| x != y);
        println!("{k_draft} draft(s) per pass: {t_spec:.2}s ({:.2} tok/s), {passes} trunk passes, {accepted} of {drafted} drafts accepted; ids {}",
                 (n_gen - 1) as f64 / t_spec,
                 if same { "identical to plain".to_string() } else { format!("DIFFER from generated token {}", at.unwrap_or(plain.len().min(spec.len()))) });
        if !same { println!("gen_draft={}", spec.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")); all_same = false; }
        }
        if !all_same { std::process::exit(1); }
        return;
    }

    let n_draft: usize = opt("--draft").and_then(|s| s.parse().ok()).unwrap_or(4);
    let step = a.iter().any(|x| x == "--step");
    let mut cache = Cache::new(&m.cfg);
    let own = m.forward_wide(&ids, &mut cache);
    let id_last = argmax(&host(m.logits(&m.head(&row(&own, n - 1)))));
    let wide = match opt("--h-from") {
        Some(p) => {
            let v = read_f32(&p);
            assert_eq!(v.len(), n * hcd, "{p}: {} floats, expected {n} rows of {hcd}", v.len());
            let o = host(own.clone());
            let d = v.iter().zip(&o).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            let big = v.iter().fold(0f32, |a, x| a.max(x.abs()));
            eprintln!("trunk residual, own vs {p}: max |difference| {d:.3e}, max |value| {big:.3e}");
            Tensor::from_vec(&ctx, &v, &[n, hcd])
        }
        None => own,
    };
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[3]).expect("out"));
    let mut fd = opt("--hd").map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("hd out")));
    let mut put = |w: &mut dyn Write, v: &[f32]| { for x in v { w.write_all(&x.to_le_bytes()).unwrap(); } };
    let mut dc = DraftCache::default();
    let shifted = if n > 1 { Tensor::zeros(&ctx, &[1, hcd]).cat(&wide.narrow(0, 0, n - 1), 0) } else { Tensor::zeros(&ctx, &[1, hcd]) };
    let pieces: Vec<(usize, usize)> = if step { (0..n).map(|i| (i, 1)).collect() } else { vec![(0, n)] };
    for (at, len) in pieces {
        let w = m.draft_wide(&ids[at..at + len], &shifted.narrow(0, at, len).contiguous(), &mut dc);
        for i in 0..len {
            put(&mut f, &host(m.draft_logits(&row(&w, i))));
        }
        if let Some(fd) = fd.as_mut() { put(fd, &host(w)); }
    }
    let (mut tok, mut hcur, mut drafts) = (id_last, row(&wide, n - 1), Vec::new());
    for _ in 0..n_draft {
        hcur = m.draft_wide(&[tok], &hcur, &mut dc);
        let lg = host(m.draft_logits(&hcur));
        put(&mut f, &lg);
        if let Some(fd) = fd.as_mut() { put(fd, &host(hcur.clone())); }
        tok = argmax(&lg);
        drafts.push(tok);
    }
    println!("n_vocab={nv} n={n} n_h={hcd}");
    println!("id_last={id_last}");
    println!("draft={}", drafts.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
}
