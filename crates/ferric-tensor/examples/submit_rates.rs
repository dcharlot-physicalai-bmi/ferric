//! **How fast is each heavy kernel at its slowest?** The rates behind `estimated_ms` (ferric-tensor
//! `lib.rs`), which decide how much work one submission is given.
//!
//!   submit_rates [type,type,... | other]
//!
//! For every packed format, a hidden layer's shape (8,192 x 2,048) and a LM head's (32,768 x 2,048, where
//! the K-quants and Q8_0 change kernel past two rows), with the prompt growing until a submission takes
//! 40 ms; then plain matmuls, attention and the delta net. Prints the slowest rate each kernel showed and
//! the rate at the last length. SAFE: a length predicted to take over 300 ms is not run, and a submission
//! past 500 ms ends the process.
use ferric_core::Context;
use ferric_tensor::{set_submission_budget_ms, submit_log, submit_log_take, QMatrix, Tensor};
use std::collections::BTreeMap;
use std::sync::Arc;

type Slow = BTreeMap<String, (f64, String)>;

/// Grow `n` through `ns`; `f(n)` prepares the inputs and returns the kernel and its multiply-adds.
fn ramp(name: &str, ns: &[usize], slow: &mut Slow, mut f: impl FnMut(usize) -> (Box<dyn Fn() -> Tensor>, usize)) {
    let mut per_mac = 0f64;
    for &n in ns {
        let (op, macs) = f(n);
        if per_mac * macs as f64 > 300.0 { break; }
        let _ = op(); // weights resident, clocks up
        submit_log_take();
        let _y = op();
        let log = submit_log_take();
        let top = log.iter().max_by(|a, b| a.ms.total_cmp(&b.ms)).expect("a kernel ran");
        per_mac = top.ms / macs as f64;
        let rate = 1.0 / per_mac / 1e6;
        let line = format!("{name}, {n} rows: {rate:.1} GMAC/s, {:.2} ms", top.ms);
        // a dispatch of a fraction of a millisecond measures the submission, not the kernel
        if top.ms > 2.0 {
            let e = slow.entry(top.kernels.join(" ")).or_insert((f64::MAX, String::new()));
            if rate < e.0 { *e = (rate, line.clone()); }
        }
        println!("  {line}  {}", top.kernels.join(" "));
        if top.ms > 40.0 { break; }
    }
}

fn main() {
    let arg = std::env::args().nth(1);
    let types: Vec<u32> = match arg.as_deref() {
        Some("other") => Vec::new(),
        Some(a) => a.split(',').map(|x| x.parse().unwrap()).collect(),
        None => vec![1, 30, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 20, 23, 39, 40, 42, 43, 16, 18, 17, 19, 21, 22, 29],
    };
    let ctx = Arc::new(pollster::block_on(Context::new()).expect("gpu"));
    println!("adapter: {} [{:?}]", ctx.adapter_name, ctx.backend);
    set_submission_budget_ms(Some(0.0));
    submit_log(500.0, true);
    let mut slow = Slow::new();
    let fill = |n: usize| -> Vec<f32> { (0..n).map(|i| (i % 7) as f32 - 3.0).collect() };
    for ty in types {
        let Some((bv, bb)) = QMatrix::block_bytes(ty) else { continue };
        for (shape, n_out) in [("hidden", 8192usize), ("head", 32768)] {
            let inn = 2048usize;
            let bytes: Vec<u8> = (0..n_out * inn / bv * bb).map(|i| (i as u32).wrapping_mul(2654435761).rotate_left(9) as u8 & 0x3b).collect();
            let w = Arc::new(QMatrix::from_bytes(&ctx, &bytes, ty, n_out, inn).expect("weights"));
            ramp(&format!("type {ty} {shape}"), &[1, 3, 8, 16, 32, 64, 128, 256, 512, 1024], &mut slow, |rows| {
                let (x, w) = (Tensor::from_vec(&ctx, &fill(rows * inn), &[rows, inn]), w.clone());
                (Box::new(move || x.matmul_q(&w)), rows * n_out * inn)
            });
        }
        if [12, 13, 14].contains(&ty) {
            let bytes: Vec<u8> = (0..8192 * 2048 / bv * bb).map(|i| (i as u32).wrapping_mul(2654435761).rotate_left(9) as u8 & 0x3b).collect();
            let w = Arc::new(QMatrix::from_bytes(&ctx, &bytes, ty, 8192, 2048).expect("weights"));
            ramp(&format!("type {ty} swiglu"), &[1, 3, 8, 16, 32, 64, 128, 256, 512, 1024], &mut slow, |rows| {
                let (x, w) = (Tensor::from_vec(&ctx, &fill(rows * 2048), &[rows, 2048]), w.clone());
                (Box::new(move || x.try_matmul_swiglu(&w).expect("fused")), rows * 8192 * 2048)
            });
        }
    }
    if arg.is_none() || arg.as_deref() == Some("other") {
        let lens = [16usize, 32, 64, 128, 256, 512, 1024, 2048, 4096];
        ramp("bmm, 16 heads of 64, T x T scores", &lens, &mut slow, |t| {
            let (a, b) = (Tensor::from_vec(&ctx, &fill(16 * t * 64), &[16, t, 64]), Tensor::from_vec(&ctx, &fill(16 * t * 64), &[16, 64, t]));
            (Box::new(move || a.matmul(&b)), 16 * t * t * 64)
        });
        ramp("bmm, 16 heads, scores x values of 64", &lens, &mut slow, |t| {
            let (a, b) = (Tensor::from_vec(&ctx, &fill(16 * t * t), &[16, t, t]), Tensor::from_vec(&ctx, &fill(16 * t * 64), &[16, t, 64]));
            (Box::new(move || a.matmul(&b)), 16 * t * t * 64)
        });
        let wt = Tensor::from_vec(&ctx, &fill(1152 * 4304), &[1152, 4304]);
        ramp("bmm, T x 1152 by 1152 x 4304", &lens, &mut slow, |t| {
            let (a, b) = (Tensor::from_vec(&ctx, &fill(t * 1152), &[t, 1152]), wt.clone());
            (Box::new(move || a.matmul(&b)), t * 1152 * 4304)
        });
        let wb = Tensor::from_vec(&ctx, &fill(8192 * 2048), &[8192, 2048]);
        ramp("matmul_bt, 8192 x 2048", &lens, &mut slow, |t| {
            let (a, b) = (Tensor::from_vec(&ctx, &fill(t * 2048), &[t, 2048]), wb.clone());
            (Box::new(move || a.matmul_bt(&b)), t * 8192 * 2048)
        });
        ramp("flash attention, 16 heads of 128, 2 kv", &lens, &mut slow, |t| {
            let (q, k) = (Tensor::from_vec(&ctx, &fill(t * 2048), &[t, 2048]), Tensor::from_vec(&ctx, &fill(t * 256), &[t, 256]));
            (Box::new(move || q.flash_attention_prefill(&k, &k, 16, 2, 128)), 2 * 2048 * t * (t / 2 + 1))
        });
        ramp("one query, 16 heads of 128, S keys", &[1024, 4096, 16384, 65536, 262144], &mut slow, |s| {
            let (q, k) = (Tensor::from_vec(&ctx, &fill(2048), &[1, 2048]), Tensor::from_vec(&ctx, &fill(s * 256), &[s, 256]));
            (Box::new(move || q.fused_decode_attention(&k, &k, 16, 2, 128)), 2 * 2048 * s)
        });
        ramp("delta net, 32 heads, 128 x 128", &lens, &mut slow, |t| {
            let q = Tensor::from_vec(&ctx, &fill(t * 32 * 128), &[t, 32, 128]);
            let g = Tensor::from_vec(&ctx, &vec![0.01; t * 64], &[t, 64]);
            (Box::new(move || q.gated_delta_rule(&q, &q, &g, 32, 128, 128)), 3 * t * 32 * 128 * 128)
        });
    }
    println!("\nslowest rate of each kernel (dispatches over 2 ms):");
    let mut v: Vec<_> = slow.into_iter().collect();
    v.sort_by(|a, b| a.1.0.total_cmp(&b.1.0));
    for (k, (r, line)) in v { println!("  {r:8.1} GMAC/s  {k:28} {line}"); }
}
