//! **Depth Pro 2 on pictures, for a comparison with the authors' code.**
//!
//! `depthpro2_run <folder> <out-prefix> <a.ppm> [b.ppm ...] [--taps] [--each]`: the pictures as one clip, or with
//! `--each` one by one. Writes `<out-prefix>.<i>.f32` (values row by row) and, with `--taps`, `<out-prefix>.tap<k>.f32`
//! for the first picture. Prints the size and the times. `FERRIC_GPUPROF=1`: also where the device's time goes.
use ferric_llama::depthpro2::DepthPro2;
use std::sync::Arc;
use std::time::Instant;

fn main() { pollster::block_on(run()); }

fn write(path: &str, v: &[f32]) {
    std::fs::write(path, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).expect("write");
}

async fn run() {
    let (flags, args): (Vec<String>, Vec<String>) = std::env::args().skip(1).partition(|a| a.starts_with("--"));
    let [dir, out, pics @ ..] = args.as_slice() else { panic!("usage: depthpro2_run <folder> <out-prefix> <ppm...> [--taps] [--each]") };
    let has = |f: &str| flags.iter().any(|x| x == f);
    let ctx = Arc::new(ferric_core::Context::new().await.expect("gpu"));
    let t = Instant::now();
    let m = DepthPro2::open(&ctx, dir).expect("load");
    println!("loaded in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let pics: Vec<_> = pics.iter()
        .map(|p| ferric_tensor::image::read_ppm(&std::fs::read(p).expect("read")).expect("ppm")).collect();
    if has("--taps") {
        for (k, v) in m.taps(&pics[0]).await.iter().enumerate() { write(&format!("{out}.tap{k}.f32"), v); }
    }
    let mut all = Vec::new();
    for turn in 0..3 {
        let t = Instant::now();
        all.clear();
        if has("--each") {
            for p in &pics { all.extend(m.infer(&[p]).await.expect("infer")); }
        } else {
            all = m.infer(&pics.iter().collect::<Vec<_>>()).await.expect("infer");
        }
        println!("run {turn}: {} pictures of {}x{} in {:.0} ms", pics.len(), pics[0].w, pics[0].h, t.elapsed().as_secs_f64() * 1e3);
    }
    if ferric_tensor::gpu_prof_start(&ctx) {
        m.infer(&pics.iter().collect::<Vec<_>>()).await.expect("infer");
        let by = ferric_tensor::gpu_prof_take();
        println!("on the device: {:.0} ms", by.iter().map(|k| k.2).sum::<f64>());
        for (kernel, n, ms) in by.iter().take(16) { println!("  {ms:8.1} ms  {n:5} x {kernel}"); }
    }
    for (i, v) in all.iter().enumerate() { write(&format!("{out}.{i}.f32"), v); }
}
