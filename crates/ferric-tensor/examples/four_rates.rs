//! **The heavy steps of a picture network, by the general kernels and four numbers at a time.**
//!
//! `cargo run --release -p ferric-tensor --example four_rates`: a convolution, a matrix product and an attention of the
//! sizes a depth model has on a photo of 1920x1440, in milliseconds (the best of five) and in multiply-adds a second.
use ferric_core::Context;
use ferric_tensor::{Tensor, nn};
use std::sync::Arc;
use std::time::Instant;

fn some(ctx: &Arc<Context>, mut s: u32, shape: &[usize]) -> Tensor {
    let v: Vec<f32> = (0..shape.iter().product())
        .map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0 }).collect();
    Tensor::from_vec(ctx, &v, shape)
}
/// The last value is read back, so that the work is done when the clock stops.
fn time(what: &str, macs: usize, f: impl Fn() -> Tensor) {
    let best = (0..5).map(|_| {
        let t = Instant::now();
        let y = f();
        let y = y.reshape(&[y.shape.iter().product()]);
        pollster::block_on(y.narrow(0, y.shape[0] - 1, 1).to_vec());
        t.elapsed().as_secs_f64()
    }).fold(f64::MAX, f64::min);
    println!("{:9.1} ms {:7.0} G/s  {what}", best * 1e3, macs as f64 / best / 1e9);
}

fn main() {
    let ctx = Arc::new(pollster::block_on(Context::new()).expect("gpu"));
    let (h, w, c) = (360, 480, 64);
    let (x, k) = (some(&ctx, 1, &[1, h, w, c]), some(&ctx, 2, &[3, 3, c, c]));
    time("convolution, 3x3, 480x360, 64 to 64", h * w * c * c * 9, || x.conv2d(&k, (1, 1), (1, 1)));
    let (n, d, o) = (10_805, 384, 1536);
    let (x, m) = (some(&ctx, 1, &[n, d]), some(&ctx, 2, &[d, o]));
    time("product, plain", n * d * o, || x.matmul(&m));
    time("product, four at a time", n * d * o, || x.matmul_and_bias(&m, None));
    let (q, k, v) = (some(&ctx, 1, &[n, d]), some(&ctx, 2, &[n, d]), some(&ctx, 3, &[n, d]));
    time("attention, composed, the first 2,048 of the queries", 2 * 2048 * n * d, || nn::full_attention_kv(&q.narrow(0, 0, 2048).contiguous(), &k, &v, 6, 6));
    time("attention, in one kernel", 2 * n * n * d, || nn::look_at_all(&q, &k, &v, 6));
}
