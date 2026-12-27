//! Products of a few rows with BF16 matrices of a file, as a speech model's flow makes them thousands of times a second:
//! how long one takes, and how far it is from the same product in f64. `FERRIC_MLX_PORTABLE=1` measures the WGSL route
//! on a Mac whose tensor units would be used. A shape's products go through some 200 MB of matrices in turn, as a model's
//! do: over a single one the times are a cache's.
use ferric_core::Context;
use ferric_tensor::dtype::ink2::{read, upload};
use ferric_tensor::filew::FileMap;
use ferric_tensor::mlxq::{stack::{rows_of, Shop, Then}, tensor_units, FileMat};
use std::{sync::Arc, time::Instant};

fn main() {
    let ctx = Arc::new(pollster::block_on(Context::new()).expect("a graphics device"));
    println!("{:?}, tensor units {}", ctx.backend, if tensor_units(&ctx) { "in use" } else { "not used" });
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut unit = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s % 2_000_001) as f32 / 1e6 - 1.0 };
    let shop = Shop::new(&ctx);
    for (m, rows, cols) in [(1, 3072, 2048), (4, 3072, 2048), (5, 4096, 1024), (20, 4096, 1024), (22, 4096, 1024), (22, 256, 1024), (88, 4096, 1024), (88, 1024, 4096), (300, 3072, 2048)] {
        let (size, mats) = (rows * cols, (200e6 / (2 * rows * cols) as f64).ceil().clamp(2.0, 40.0) as usize);
        let half: Vec<u16> = (0..mats * size).map(|_| ((0.3 * unit()).to_bits() >> 16) as u16).collect();
        let path = std::env::temp_dir().join(format!("ferric-few-rows-{}", std::process::id()));
        std::fs::write(&path, bytemuck::cast_slice(&half)).unwrap();
        let map = FileMap::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let mats: Vec<FileMat> = (0..mats).map(|i| FileMat::bf16(&ctx, &map, (i * size * 2) as u64, None, rows, cols)).collect();
        let x: Vec<f32> = (0..m * cols).map(|_| unit()).collect();
        let exact = |i: usize, r: usize, n: usize| (0..cols).map(|k| x[r * cols + k] as f64 * f32::from_bits((half[(i * rows + n) * cols + k] as u32) << 16) as f64).sum::<f64>();
        let (xb, out) = (rows_of(&ctx, m, cols), rows_of(&ctx, m, rows));
        upload(&ctx, &xb, 0, &x);
        for (what, per) in [("product", 1), ("gated", 2)] {
            // The first is made last, and looked at.
            let ops: Vec<_> = mats.chunks_exact(per).rev().map(|m2| shop.product(&m2[0], &xb, m, if per == 2 { Then::SwiGlu(&m2[1]) } else { Then::Nothing }, &out)).collect();
            let mut best = f64::INFINITY;
            for _ in 0..8 {
                let t = Instant::now();
                ferric_tensor::batch(&ctx, || for op in &ops { op.go(&ctx); });
                ferric_tensor::device_sync(&ctx);
                best = best.min(t.elapsed().as_secs_f64() / ops.len() as f64);
            }
            let got = read(&ctx, &out, m * rows);
            // Every 7th output of the first and the last row.
            let (mut off, mut all) = (0f64, 0f64);
            for r in [0, m - 1] { for n in (0..rows).step_by(7) {
                let y = exact(0, r, n);
                let y = if what == "gated" { y / (1.0 + (-y).exp()) * exact(1, r, n) } else { y };
                off += (got[r * rows + n] as f64 - y).powi(2); all += y * y;
            } }
            println!("{m:>4} x [{rows}, {cols}] {what:<8} {:7.1} us {:7.0} G/s, {:4.0} GB/s of weights, off by {:.1e}", best * 1e6, (m * per * size) as f64 / best / 1e9, (2 * per * size) as f64 / best / 1e9, (off / all).sqrt());
        }
    }
}
