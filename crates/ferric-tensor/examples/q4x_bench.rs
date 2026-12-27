//! **How fast is each multiply of the Qwen4 device path**, in its form for few rows and for many, against the
//! generic packed kernel of the same format. Every shape is one the model has.
//!
//!   FERRIC_GPUPROF=1 q4x_bench [rows,rows,...] [outputs a thread, 1,2,4] [lanes share a row: 0,1] [name]
//!
//! Times are the device's own clock, the best of five. The two forms must give the same bits, and both must be
//! within 1e-4 (relative) of the generic kernel. SAFE on a card with a submission limit: a run that would take
//! over 100 ms at the rate just seen is left out.
use ferric_core::Context;
use ferric_tensor::dtype::q4x::{self, Mat, Mul, Pipes, Shape};
use ferric_tensor::{batch, gpu_prof_start, gpu_prof_take, QMatrix, Tensor};
use std::sync::Arc;

// `old` is the kernel each format had to itself, `any` what every family's `matmul_q` runs on this device now.

/// f32s copied between two measurements.
const FAR: usize = 32 << 20;

fn main() {
    let ts: Vec<usize> = std::env::args().nth(1).unwrap_or("1,16,512".into()).split(',').map(|x| x.parse().unwrap()).collect();
    let eachs: Vec<usize> = std::env::args().nth(2).unwrap_or("1,2,4".into()).split(',').map(|x| x.parse().unwrap()).collect();
    let shares: Vec<bool> = std::env::args().nth(3).unwrap_or("0,1".into()).split(',').map(|x| x == "1").collect();
    let only = std::env::args().nth(4);
    let ctx = Arc::new(pollster::block_on(Context::new()).expect("gpu"));
    println!("adapter: {} [{:?}]", ctx.adapter_name, ctx.backend);
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 40) as u32 };
    let pipes = Pipes::default();
    let far = [q4x::work(&ctx, FAR), q4x::work(&ctx, FAR)];
    for (what, ty, rows, cols) in [("qkvz", 8u32, 12352usize, 2048usize), ("ssm_out", 8, 2048, 4096), ("hc_up", 8, 8192, 256), ("hc_down", 8, 260, 8192), ("shexp_down", 8, 2048, 512),
                                   ("router", 0, 256, 2048), ("ple", 30, 10240, 2048), ("q4k", 12, 1024, 2048), ("q5k", 13, 1024, 2048), ("q5k", 13, 2048, 512), ("q6k", 14, 2048, 512), ("iq4xs", 23, 1024, 2048),
                                   ("q2 gate_up", 42, 34816, 5120), ("q2 down", 42, 5120, 17408), ("q2 qkvz", 42, 20480, 5120), ("q2 out", 42, 5120, 6144), ("ab", 0, 96, 5120),
                                   ("head q8", 8, 248320, 2048), ("head q6k", 14, 248320, 2048)] {
        if only.as_ref().is_some_and(|o| !o.split(',').any(|x| what.contains(x))) { continue; }
        // sane blocks: random codes, scales near 2^-9
        let (bv, bb) = if ty == 0 { (1, 4) } else { QMatrix::block_bytes(ty).unwrap() };
        let mut bytes = vec![0u8; rows * cols / bv * bb];
        for b in bytes.as_chunks_mut::<4>().0 { b.copy_from_slice(&rnd().wrapping_mul(2654435761).to_le_bytes()); }
        let half = 0x1c00u16.to_le_bytes();
        match ty {
            42 => for b in bytes.as_chunks_mut::<34>().0 { b[..2].copy_from_slice(&half); for c in &mut b[2..] { let h = *c & 0x55; *c = h | (!(h << 1) & *c & 0xaa); } },
            0 => for b in bytes.as_chunks_mut::<4>().0 { b.copy_from_slice(&((rnd() as f32 / (1u32 << 23) as f32 - 1.0) * 0.1).to_le_bytes()); },
            30 => for b in bytes.as_chunks_mut::<2>().0 { let v = ((rnd() as f32 / (1u32 << 23) as f32 - 1.0) * 0.1).to_bits() >> 16; b.copy_from_slice(&(v as u16).to_le_bytes()); },
            14 => for b in bytes.as_chunks_mut::<210>().0 { b[208..210].copy_from_slice(&half); },
            12 | 13 => for b in bytes.chunks_exact_mut(bb) { b[..2].copy_from_slice(&half); b[2..4].copy_from_slice(&half); },
            _ => for b in bytes.chunks_exact_mut(bb) { b[..2].copy_from_slice(&half); },
        }
        // scales that are no powers of two
        let mut scale = |b: &mut [u8]| b.copy_from_slice(&(0x1c00u16 + (rnd() & 0x3ff) as u16).to_le_bytes());
        match ty {
            42 | 8 => for b in bytes.chunks_exact_mut(34) { scale(&mut b[..2]); },
            14 => for b in bytes.chunks_exact_mut(210) { scale(&mut b[208..210]); },
            12 | 13 => for b in bytes.chunks_exact_mut(bb) { scale(&mut b[..2]); scale(&mut b[2..4]); },
            23 => for b in bytes.chunks_exact_mut(bb) { scale(&mut b[..2]); },
            _ => {}
        }
        let old = (ty != 0).then(|| QMatrix::from_bytes(&ctx, &bytes, ty, rows, cols).unwrap());
        let w = match q4x::Fmt::of_file(ty) { Some(_) => Mat::from_file_bytes(&ctx, &bytes, ty, rows, cols), None => old.as_ref().and_then(Mat::of) }.expect("a format of these kernels");
        for &t in &ts {
            if t * rows > 1 << 26 { continue; }
            for &share in &shares { for &each in &eachs {
            let x: Vec<f32> = (0..t.next_multiple_of(8) * cols).map(|_| rnd() as f32 / (1u32 << 23) as f32 - 1.0).collect();
            let (xb, out, g) = (q4x::weights(&ctx, &x), q4x::work(&ctx, t * rows), q4x::uniform(&ctx, &[t as u32, 0, 0, 0]));
            let m = Mul::new(&ctx, &pipes, "mul", &w, [&Shape { share, ..Shape::plain(cols, rows, each) }; 3], q4x::LargeFrom { rows: 0, threads: 0 }, &xb, &out, &g, &[]);
            let macs = (t * rows * cols) as f64;
            let xt = Tensor::from_vec(&ctx, &x[..t * cols], &[t, cols]);
            let mut line = format!("{what:10} {:5} {rows:6} x {cols:4}, {t:3} rows, {each} each{}:", w.fmt.label(), if share { ", shared" } else { "" });
            let mut best_of: Vec<Option<Vec<f32>>> = Vec::new();
            for f in 0..5 {
                if f == 4 && m.forms() < 4 { continue; }
                if (f == 2 || f == 3) && (old.is_none() || each != eachs[0] || share != shares[0] || t * rows > 200000 && what.starts_with("head")) { continue; }
                let mut best = f64::MAX;
                for _ in 0..5 {
                    if best < f64::MAX && best > 100.0 { break; }
                    // push the weights out of the caches, as the rest of a model does between two uses
                    q4x::copy_to(&ctx, &far[0], &far[1], 0, FAR);
                    q4x::each_its_own(f == 2);
                    if f == 3 { let _ = xt.matmul_q(old.as_ref().unwrap()); } // times itself once
                    assert!(gpu_prof_start(&ctx), "run with FERRIC_GPUPROF=1 on a device with timestamps");
                    let mut y = None;
                    batch(&ctx, || match f { 0 | 1 => m.go_as(&ctx, t, f), 4 => m.go_as(&ctx, t, 3), _ => y = Some(xt.matmul_q(old.as_ref().unwrap())) });
                    best = best.min(gpu_prof_take().iter().map(|x| x.2).sum());
                    if best_of.len() <= f { best_of.resize(f + 1, None); }
                    if best_of[f].is_none() { best_of[f] = Some(match y { Some(y) => pollster::block_on(y.to_vec()), None => q4x::read(&ctx, &out, t * rows) }); }
                }
                line += &format!("  {} {best:8.3} ms {:6.0} GMAC/s", ["few", "many", "old", "any", "units"][f], macs / best / 1e6);
            }
            let res = |f: usize| best_of.get(f).and_then(|v| v.as_ref());
            let few = res(0).unwrap();
            let off = |o: &Vec<f32>| { let (d, m) = few.iter().zip(o).fold((0f32, 0f32), |(d, m), (a, b)| (d.max((a - b).abs()).max(if b.is_nan() { f32::INFINITY } else { 0.0 }), m.max(b.abs()))); d / m };
            let same = few.iter().zip(res(1).unwrap()).all(|(a, b)| a.to_bits() == b.to_bits());
            line += if same { "  same bits" } else { "  FORMS DIFFER" };
            if let Some(o) = res(2) { line += &format!(", {:.1e} from the old{}", off(o), if off(o) > 1e-4 { "  WRONG" } else { "" }); }
            if let Some(o) = res(3) { line += if o.iter().zip(few).all(|(a, b)| a.to_bits() == b.to_bits()) { ", any the same bits" } else { ", ANY DIFFERS" }; }
            if let Some(o) = res(4) { line += &format!(", units {:.1e} from few{}", off(o), if off(o) > 3e-5 { "  WRONG" } else { "" }); }
            println!("{line}");
            } }
        }
    }
}
