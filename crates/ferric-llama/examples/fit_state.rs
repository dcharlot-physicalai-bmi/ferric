//! **What a sequence is charged for, against what its family says** (`state_bytes`, which `--fit-gb`
//! chooses a context by).
//!
//!     cargo run --release -p ferric-llama --example fit_state -- <model.gguf> [tokens, default 2048]
//!
//! Feeds made-up token ids in passes of 128, the last ones singly, under a memory bound wide enough to
//! bind nothing but working memory, and prints what the process is charged for beyond what it was before the
//! sequence began. A first sequence of the same length is run and dropped, so that everything is compiled.
//!
//! ⚠ Apple's driver keeps small buffers in heaps of 16 MB, about twenty of them, which it makes and gives back
//! as it sees fit: a state of many small parts disappears in them, and the figure moves by up to some 320 MB
//! that are no sequence's. So this fails when a sequence takes more than its family says and that much, which
//! means something at a length where the state is several times larger. macOS: the figure is the system's.
use ferric_core::Context;
use ferric_gguf::{GgufFile, Meta};
use ferric_llama::{inkling2, lfm2, qwen35, qwen4exp};
use ferric_tensor::{bound, filew::footprint};
use std::sync::Arc;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: fit_state <model.gguf> [tokens]");
    let n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let ctx = Arc::new(pollster::block_on(Context::new()).expect("a device"));
    let g = GgufFile::open(path).expect("open");
    let arch = match g.metadata.get("general.architecture") { Some(Meta::Str(s)) => s.clone(), _ => String::new() };
    qwen35::set_file_weights("on");
    assert!(bound::set(Some(bound::Bound { total: 200 << 30, work: 256 << 20, settled: 0 })), "this system does not say what a process is charged for");
    let ids: Vec<u32> = (0..n as u32).map(|i| 1000 + i * 7919 % 50_000).collect();

    // Feed `ids` to one sequence and say what is charged when the device is idle.
    fn run<C>(ids: &[u32], mut c: C, mut feed: impl FnMut(&[u32], &mut C)) -> (C, u64) {
        let (long, single) = ids.split_at(ids.len() - 8);
        for part in long.chunks(128) { feed(part, &mut c); }
        for t in single.chunks(1) { feed(t, &mut c); }
        (c, footprint().expect("asked above"))
    }
    macro_rules! measure {
        ($m:expr_2021, $new:expr_2021, $feed:expr_2021) => {{
            let m = $m;
            drop(run(&ids, $new(&m), |t, c| $feed(&m, t, c)));
            let _ = $feed(&m, &ids[..1], &mut $new(&m));
            let before = footprint().expect("asked above");
            let (kept, after) = run(&ids, $new(&m), |t, c| $feed(&m, t, c));
            drop(kept);
            (m.state_bytes(n), after.saturating_sub(before))
        }};
    }
    let read = |t: ferric_tensor::Tensor| { pollster::block_on(t.to_vec()); };
    let (said, took) = match arch.as_str() {
        "qwen4exp" => measure!(qwen4exp::Qwen4Exp::load(&ctx, &g).expect("load"), |m: &qwen4exp::Qwen4Exp| qwen4exp::Cache::new(&m.cfg),
                               |m: &qwen4exp::Qwen4Exp, t: &[u32], c: &mut qwen4exp::Cache| read(m.forward_last(t, c))),
        "inkling2_loop" => measure!(inkling2::Inkling2::load_on(&ctx, &g).expect("load"), |m: &inkling2::Inkling2| inkling2::Cache::new(&m.cfg),
                               |m: &inkling2::Inkling2, t: &[u32], c: &mut inkling2::Cache| { m.forward_last(t, c).expect("forward"); }),
        a if a.starts_with("lfm") => measure!(lfm2::Lfm2::load(&ctx, &g).expect("load"), |m: &lfm2::Lfm2| lfm2::Cache::new(&m.cfg),
                               |m: &lfm2::Lfm2, t: &[u32], c: &mut lfm2::Cache| read(m.forward_hidden_cached(t, c))),
        a if a.starts_with("qwen35") => measure!(qwen35::Qwen35::load(&ctx, &g).expect("load"), |m: &qwen35::Qwen35| qwen35::Cache::new(&m.cfg),
                               |m: &qwen35::Qwen35, t: &[u32], c: &mut qwen35::Cache| read(m.forward_hidden_cached(t, c, m.cfg.n_layer))),
        a => panic!("no sequence of {a} is made here"),
    };
    let mb = |b: u64| b as f64 / (1u64 << 20) as f64;
    let ok = took <= said + (320 << 20);
    println!("{arch}: {n} tokens: said {:.0} MB, charged {:.0} MB ({:.0} bytes a token): {}", mb(said), mb(took), took as f64 / n as f64, if ok { "ok" } else { "NOT SO" });
    std::process::exit(!ok as i32);
}
