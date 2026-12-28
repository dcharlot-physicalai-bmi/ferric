//! **File-backed weights, checked against the copying path on a real model.**
//!
//!     cargo run --release -p ferric-llama --example file_weights -- <model.gguf> [max tensors]
//!
//! For every matrix in the file whose format has a file-backed kernel (Q2_0, Q4_K, Q5_K, Q6_K, Q8_0) it builds the weight both ways — today's
//! read → repack → upload (`QMatrix::from_bytes`) and the file's own pages
//! (`filew::QFile`) — multiplies the same input through both at decode shape (1 row) and a prefill
//! shape (16 rows), and compares every output **bit for bit**. Then it reports what each way costs:
//! time to make the weights ready, time per multiply, and what the process is charged for.
//!
//! The comparison is the gate. A difference of one bit anywhere is a failure, not a tolerance.

use ferric_core::Context;
use ferric_gguf::{GgufFile, GgufSource};
use ferric_tensor::filew::{footprint, FileMap, QFile};
use ferric_tensor::{QMatrix, Tensor};
use std::sync::Arc;
use std::time::Instant;

fn input(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    // Fixed pseudo-random activations in [-1, 1): same on every machine, every run.
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    (0..rows * cols).map(|_| {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }).collect()
}
fn mb(b: u64) -> f64 { b as f64 / 1048576.0 }

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: file_weights <model.gguf> [max tensors]");
    let max: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    let ctx = Arc::new(pollster::block_on(Context::new()).expect("no device"));
    let g = GgufFile::open(path).expect("open gguf");
    // PrismML files refuse reads of their rotated tensors until a runtime that applies the rotation
    // vouches for it. This program multiplies the SAME stored weights both ways, so the comparison
    // holds whatever basis they are in; unlock so those tensors are checked too.
    let _ = g.unlock_prism_hadamard();
    {
        let mut all = std::collections::BTreeMap::new();
        for t in g.tensors.iter().filter(|t| t.dims.len() == 2) { *all.entry(t.ggml_type).or_insert(0usize) += 1; }
        println!("  matrices in the file by ggml type: {all:?}");
    }
    // One mapping per FILE: a sharded model keeps its tensors in several.
    let mut maps: Vec<(std::path::PathBuf, Arc<FileMap>)> = Vec::new();
    let mut map_of = |p: &std::path::Path| -> Arc<FileMap> {
        if let Some((_, m)) = maps.iter().find(|(q, _)| q == p) { return m.clone(); }
        let m = FileMap::open(p).expect("map file"); maps.push((p.to_path_buf(), m.clone())); m
    };
    let map = map_of(std::path::Path::new(path));

    let per = |ty: u32| -> usize { match ty { 1 | 30 => 4, 8 => 32, 42 | 2042 => 128, _ => 256 } };
    // Today's path for a tensor: the packed buffers, through the lossless carrier where the format
    // has no packed kernel of its own (mainline Q2_0 rides the group-128 one).
    let packed = |g: &GgufFile, n: &str, ty: u32, r: usize, c: usize| -> QMatrix {
        let raw = g.raw(n).expect("raw");
        match ferric_gguf::prism::as_q2_0_g128(ty, &raw, c).expect("carrier") {
            Some(b) => QMatrix::from_bytes(&ctx, &b, 42, r, c).expect("packed"),
            None => QMatrix::from_bytes(&ctx, &raw, ty, r, c).expect("packed"),
        }
    };
    let names: Vec<(String, usize, usize, u32, u64)> = g.tensors.iter()
        .filter(|t| QFile::supports(t.ggml_type) && t.dims.len() == 2 && t.dims[0] as usize % per(t.ggml_type) == 0)
        .filter_map(|t| g.tensor_file_range(&t.name).map(|(_, _, n)| (t.name.clone(), t.dims[1] as usize, t.dims[0] as usize, t.ggml_type, n)))
        .take(max).collect();
    assert!(!names.is_empty(), "no tensors with a file-backed kernel in this file");
    let total: u64 = names.iter().map(|n| n.4).sum();
    let all_2d: u64 = g.tensors.iter().filter(|t| t.dims.len() == 2)
        .filter_map(|t| g.tensor_file_range(&t.name).map(|(_, _, n)| n)).sum();
    let mut kinds = std::collections::BTreeMap::new();
    for n in &names { *kinds.entry(n.3).or_insert(0usize) += 1; }
    println!("{path}\n  {} tensors with a file-backed kernel (ggml type: count {:?}), {:.1} MB of {:.1} MB of matrices, file {:.1} MB, page {} bytes",
             names.len(), kinds, mb(total), mb(all_2d), mb(map.len() as u64), map.page());

    let f0 = footprint();
    // ---- file-backed: make every weight ready, and keep them all ----
    let t = Instant::now();
    let filed: Vec<QFile> = names.iter().map(|(n, r, c, ty, _)| {
        let (p, off, _) = g.tensor_file_range(n).expect("file range");
        QFile::new(&ctx, &map_of(&p), off, *ty, *r, *c).expect("supported")
    }).collect();
    let ready_file = t.elapsed();
    let in_place = filed.iter().filter(|w| w.in_place()).count();
    let f1 = footprint();

    // ---- bit-for-bit, one tensor at a time (the copying weight is dropped after its check) ----
    let (mut bad, mut checked, mut ready_copy) = (0usize, 0usize, std::time::Duration::ZERO);
    let mut worst: Option<(String, usize)> = None;
    for (i, (n, r, c, ty, _)) in names.iter().enumerate() {
        let t = Instant::now();
        let old = packed(&g, n, *ty, *r, *c);
        ready_copy += t.elapsed();
        for rows in [1usize, 16] {
            let x = Tensor::from_vec(&ctx, &input(rows, *c, i as u64 * 31 + rows as u64), &[rows, *c]);
            let a = pollster::block_on(x.matmul_q(&old).to_vec());
            let b = pollster::block_on(x.matmul_q_file(&filed[i]).to_vec());
            assert_eq!(a.len(), b.len());
            let d = a.iter().zip(&b).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            checked += a.len();
            if d > 0 { bad += d; if worst.as_ref().map_or(true, |w| d > w.1) { worst = Some((n.clone(), d)); } }
        }
    }
    println!("\n  in place (the file's own pages): {in_place} of {} tensors", filed.len());
    if let Some(why) = ferric_tensor::filew::adoption_refused() { println!("  not adopted here, one copy taken instead: {why}"); }
    println!("  outputs compared: {checked}   differing in any bit: {bad}");
    if let Some((n, d)) = &worst { println!("  worst tensor: {n} ({d} outputs differ)"); }

    // ---- what it costs ----
    println!("\n  ready to run, all tensors:   copying {:>9.1} ms    file-backed {:>9.3} ms",
             ready_copy.as_secs_f64() * 1e3, ready_file.as_secs_f64() * 1e3);
    // One multiply at decode shape, on the largest tensor of each format, three ways, taken in turn
    // so that drift on a shared machine falls on all three alike:
    //   packed     today's repacked buffers and kernel
    //   file/copy  the file's block layout, bytes copied once into an ordinary buffer
    //   file       the file's block layout on the file's own pages
    // packed against file/copy is the cost of the layout; file/copy against file is the cost of the pages.
    println!("  one multiply (1 row), largest tensor of each format, median of 60 taken in turn:");
    let mut types: Vec<u32> = names.iter().map(|n| n.3).collect(); types.sort(); types.dedup();
    for ty in types {
        let big = names.iter().enumerate().filter(|(_, n)| n.3 == ty).max_by_key(|(_, n)| n.4).map(|(i, _)| i).unwrap();
        let (n, r, c, _, _) = &names[big];
        let (p, off, _) = g.tensor_file_range(n).unwrap();
        let old = packed(&g, n, ty, *r, *c);
        let copied = QFile::new_copied(&ctx, &map_of(&p), off, ty, *r, *c).unwrap();
        let x = Tensor::from_vec(&ctx, &input(1, *c, 7), &[1, *c]);
        let once = |f: &dyn Fn() -> Tensor| -> f64 { let t = Instant::now(); pollster::block_on(f().to_vec()); t.elapsed().as_secs_f64() * 1e3 };
        // Two more arms on the file's own pages, for where the layout's cost comes from: the offset
        // read once per kernel instead of once per block (`hoist`), and written into the kernel
        // text (`const`). The switch is read at each multiply; nothing else runs in this process.
        let arm = |v: &str, f: &dyn Fn() -> Tensor| -> f64 {
            unsafe { if v.is_empty() { std::env::remove_var("FERRIC_FILE_VARIANT") } else { std::env::set_var("FERRIC_FILE_VARIANT", v) } };
            let t = once(f);
            unsafe { std::env::remove_var("FERRIC_FILE_VARIANT") };
            t
        };
        let (mut a, mut b, mut d, mut h, mut k) = (vec![], vec![], vec![], vec![], vec![]);
        for i in 0..66 {
            let (p, q, s) = (once(&|| x.matmul_q(&old)), once(&|| x.matmul_q_file(&copied)), once(&|| x.matmul_q_file(&filed[big])));
            let (hh, kk) = (arm("hoist", &|| x.matmul_q_file(&filed[big])), arm("const", &|| x.matmul_q_file(&filed[big])));
            if i >= 6 { a.push(p); b.push(q); d.push(s); h.push(hh); k.push(kk); }
        }
        let med = |v: &mut Vec<f64>| { v.sort_by(|p, q| p.partial_cmp(q).unwrap()); v[v.len() / 2] };
        println!("    type {ty:>2}  {n} ({r}x{c}):   packed {:.3} ms    file/copy {:.3} ms    file {:.3} ms    file+hoist {:.3} ms    file+const {:.3} ms",
                 med(&mut a), med(&mut b), med(&mut d), med(&mut h), med(&mut k));
    }

    if let (Some(f0), Some(f1)) = (f0, f1) {
        // The copying path, all tensors held at once, for the memory comparison.
        let all: Vec<QMatrix> = names.iter().map(|(n, r, c, ty, _)| packed(&g, n, *ty, *r, *c)).collect();
        let x1 = Tensor::from_vec(&ctx, &input(1, names[0].2, 1), &[1, names[0].2]);
        pollster::block_on(x1.matmul_q(&all[0]).to_vec());
        let f2 = footprint().unwrap_or(0);
        println!("\n  charged to this process for the weights:");
        println!("    file-backed, all tensors held:  {:>10.1} MB", mb(f1.saturating_sub(f0)));
        println!("    copying, all tensors held:      {:>10.1} MB   (on top of the above)", mb(f2.saturating_sub(f1)));
    }
    let res: usize = names.iter().map(|n| {
        let (p, off, len) = g.tensor_file_range(&n.0).unwrap();
        map_of(&p).resident(off, len as usize)
    }).sum();
    println!("  weight pages in memory right now (the system may drop them at will): {:.1} MB of {:.1} MB", mb(res as u64), mb(total));

    if bad > 0 { eprintln!("\nFAIL: file-backed results differ from the copying path"); std::process::exit(1); }
    println!("\nPASS: file-backed weights are bit-identical to the copying path on every tensor checked");
}
