//! Cohere Transcribe 2.0, looked at from inside. The other half of `scripts/cohere_asr_reference.py`, which writes the
//! same files from the published implementation; `scripts/cohere_asr_compare.py` sets the two beside each other.
//!
//! ```text
//! cohere_asr_stages <folder> <16 kHz mono 16-bit wav> <out-dir> <language> [clean] [ids=<ids.json>]
//! cohere_asr_stages <folder> <wav,wav,..> - <language> [clean]         three timed runs of each, no files
//! ```
//! With `ids=` the decoder is fed those tokens and not its own.
use ferric_core::Context;
use ferric_llama::cohere_asr::CohereAsr;
use ferric_tensor::Tensor;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn wav(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut i = 12;
    while i + 8 <= b.len() {
        let len = u32::from_le_bytes(b[i + 4..i + 8].try_into().unwrap()) as usize;
        let d = &b[i + 8..(i + 8 + len).min(b.len())];
        if &b[i..i + 4] == b"fmt " { assert_eq!((d[0], d[2], u32::from_le_bytes(d[4..8].try_into().unwrap()), d[14]), (1, 1, 16000, 16), "{path}: 16 kHz mono 16-bit PCM is read"); }
        if &b[i..i + 4] == b"data" { return d.as_chunks::<2>().0.iter().map(|c| i16::from_le_bytes(*c) as f32 / 32768.0).collect(); }
        i += 8 + len + (len & 1);
    }
    panic!("{path}: no data")
}

fn npy(path: &Path, v: &[f32], rows: usize) {
    let mut h = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {}), }}", v.len() / rows);
    while !(h.len() + 11).is_multiple_of(64) { h.push(' '); }
    h.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend((h.len() as u16).to_le_bytes());
    b.extend(h.as_bytes());
    b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
    std::fs::write(path, b).unwrap();
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [folder, sound, out, language, rest @ ..] = &a[..] else { panic!("<folder> <wav> <out-dir|-> <language> [clean] [ids=<ids.json>]") };
    let mode = if rest.iter().any(|r| r == "clean") { "clean" } else { "verbatim" };
    let t = Instant::now();
    let ctx = Arc::new(pollster::block_on(Context::new()).unwrap());
    ferric_tensor::bound::limit_work(&ctx, 1 << 30);
    let m = CohereAsr::open(&ctx, Path::new(folder)).unwrap_or_else(|e| panic!("{e}"));
    let (side, file, in_place) = m.weights();
    println!("load {:.2}s on {}, tensor units {}: {:.1} MB held beside {:.1} MB of the file{}", t.elapsed().as_secs_f64(), ctx.adapter_name,
             ferric_tensor::mlxq::tensor_units(&ctx), side as f64 / 1e6, file as f64 / 1e6, if in_place { ", used in its own pages" } else { ", copied once" });
    if out == "-" {
        for p in sound.split(',') {
            let s = wav(p);
            let secs = s.len() as f64 / 16000.0;
            let mut line = format!("{p}: {secs:.2}s");
            let mut text = String::new();
            for _ in 0..3 {
                let (t, mut first) = (Instant::now(), None);
                let r = m.transcribe(&s, language, mode, |_| { first.get_or_insert_with(|| t.elapsed().as_secs_f64()); }).unwrap();
                let dt = t.elapsed().as_secs_f64();
                line += &format!(" | {dt:.3}s = {:.1}x, first words {:.3}s, {} tokens in {} pieces", secs / dt, first.unwrap_or(dt), r.segments.iter().map(|s| s.tokens.len()).sum::<usize>(), r.segments.len());
                text = r.text;
            }
            println!("{line}\nTEXT {text}");
            // Where the time goes, for the first piece, waiting for the device after each part.
            let part = &s[..s.len().min(m.cfg.piece_s * m.cfg.sample_rate)];
            // With FERRIC_GPUPROF=1, kernel by kernel too.
            let table = |of: &str| for (k, n, ms) in ferric_tensor::gpu_prof_take() { println!("  {of} {k:22} {n:5} x {:7.1} us = {ms:7.2} ms", ms * 1e3 / n as f64); };
            let by_kernel = ferric_tensor::gpu_prof_start(&ctx);
            let t = Instant::now();
            let (mel, frames) = m.mel(part);
            let heard = t.elapsed();
            let memory = m.encode(&mel, frames, |_, _| {});
            pollster::block_on(memory.narrow(0, 0, 1).to_vec());
            let encoded = t.elapsed();
            if by_kernel { table("encoder"); ferric_tensor::gpu_prof_start(&ctx); }
            m.begin(&memory);
            for id in m.prompt(language, mode).unwrap() { m.feed(id); }
            let begun = t.elapsed();
            ferric_tensor::reset_op_counters();
            for _ in 0..100 { m.feed(1000); }
            let (kernels, waited) = (ferric_tensor::op_counters().0 / 100, ferric_tensor::read_counters().1 as f64 / 1e8);
            println!("PARTS mel {:.1} ms, encoder {:.1} ms, prompt {:.1} ms, {:.2} ms a token by itself ({kernels} kernels, {waited:.2} ms of it waiting for the device)", heard.as_secs_f64() * 1e3, (encoded - heard).as_secs_f64() * 1e3,
                     (begun - encoded).as_secs_f64() * 1e3, (t.elapsed() - begun).as_secs_f64() * 10.0);
            if by_kernel { table("decoder"); }
        }
        println!("footprint {:.2} GB", ferric_tensor::filew::footprint().unwrap_or(0) as f64 / 1e9);
        return;
    }
    let dir = Path::new(out);
    std::fs::create_dir_all(dir).unwrap();
    let s = wav(sound);
    let whole = m.transcribe(&s, language, mode, |_| {}).unwrap();
    let first = &whole.segments[0];
    let piece = &s[(first.start * 16000.0).round() as usize..(first.end * 16000.0).round() as usize];
    let (mel, frames) = m.mel(piece);
    npy(&dir.join("mel.npy"), &mel, frames);
    let keep = |name: &str, x: &Tensor| {
        if ["sub", "enc", "mem", "block0", "block1", "block11", "block23", "block35", "block47"].contains(&name) {
            npy(&dir.join(format!("{name}.npy")), &pollster::block_on(x.to_vec()), x.shape[0]);
        }
    };
    let memory = m.encode(&mel, frames, keep);
    let forced = rest.iter().find_map(|r| r.strip_prefix("ids=")).map(|p| -> Vec<u32> {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap();
        v["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect()
    });
    let prompt = m.prompt(language, mode).unwrap();
    m.begin(&memory);
    let scores: Vec<f32> = prompt.iter().chain(forced.as_ref().unwrap_or(&first.tokens)).flat_map(|id| m.feed(*id)).collect();
    npy(&dir.join("logits.npy"), &scores, scores.len() / m.cfg.vocab);
    let ids = serde_json::json!({"prompt": prompt, "tokens": first.tokens, "frames": frames, "T": memory.shape[0], "text": whole.text,
                                 "pieces": whole.segments.iter().map(|s| [s.start, s.end]).collect::<Vec<_>>()});
    std::fs::write(dir.join("ids.json"), ids.to_string()).unwrap();
    println!("{}", whole.text);
}
