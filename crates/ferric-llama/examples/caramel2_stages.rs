//! Caramel 2, looked at from inside. The other half of `scripts/caramel2_reference.py`, which writes the same files from
//! its makers' code; `scripts/caramel2_compare.py` sets the two beside each other.
//!
//! ```text
//! caramel2_stages stages <folder> <out-dir> <voice> <tone> <seed> <steps> <text> [follow=<the reference's out-dir>]
//! caramel2_stages time <folder> <voice,..> <file of sentences> [best=N] [steps=N] [stream]
//! caramel2_stages ids <folder> <file of texts>          the token ids of every line
//! ```
//! With `follow=` every patch starts from the reference's noise, and what comes after it from the reference's patch.
use ferric_core::Context;
use ferric_llama::caramel2::{Ask, Caramel2, MOST_TAKES, SEED, STEPS, STEPS_LIVE};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

fn npy(path: PathBuf, v: &[f32], shape: &[usize]) {
    let shape = shape.iter().map(|n| format!("{n},")).collect::<String>();
    let mut h = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({shape}), }}");
    while !(h.len() + 11).is_multiple_of(64) { h.push(' '); }
    h.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend((h.len() as u16).to_le_bytes());
    b.extend(h.as_bytes());
    b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
    std::fs::write(path, b).unwrap();
}
fn floats(path: PathBuf) -> Vec<f32> {
    let b = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let at = 10 + u16::from_le_bytes([b[8], b[9]]) as usize;
    assert!(String::from_utf8_lossy(&b[10..at]).contains("'<f4'"), "{}: float32 is read", path.display());
    b[at..].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let flag = |k: &str| a.iter().find_map(|a| a.strip_prefix(k)).map(String::from);
    let number = |k: &str, or: usize| flag(k).map_or(or, |v| v.parse().unwrap());
    let ctx = Arc::new(pollster::block_on(Context::new()).unwrap());
    let t = Instant::now();
    let m = Caramel2::open(&ctx, Path::new(&a[1])).unwrap_or_else(|e| panic!("{e}"));
    let (side, file, in_place) = m.weights();
    eprintln!("load {:.2}s on {}, tensor units {}: {:.0} MB held beside {:.0} MB of the file{}", t.elapsed().as_secs_f64(), ctx.adapter_name,
              ferric_tensor::mlxq::tensor_units(&ctx), side as f64 / 1e6, file as f64 / 1e6, if in_place { ", used in its own pages" } else { ", copied once" });
    let lines = |p: &str| -> Vec<String> { std::fs::read_to_string(p).unwrap().lines().filter(|l| !l.trim().is_empty()).map(String::from).collect() };
    match &a[0][..] {
        "stages" => {
            let [out, voice, tone, seed, steps, text] = &a[2..8] else { panic!("<out-dir> <voice> <tone> <seed> <steps> <text>") };
            let out = Path::new(out);
            std::fs::create_dir_all(out).unwrap();
            let ask = Ask { text, voice, tone, seed: seed.parse().unwrap(), steps: steps.parse().unwrap(), best_of: 1 };
            let given = flag("follow=").map(|d| [floats(Path::new(&d).join("noise.npy")), floats(Path::new(&d).join("patch.npy"))]);
            let t = m.trace(&ask, given.as_ref().map(|[n, p]| (&n[..], &p[..]))).unwrap_or_else(|e| panic!("{e}"));
            let (n, w, l) = (t.patch.len() / 256, m.cfg.width, t.ids.len());
            for (name, v, shape) in [("text", &t.text, vec![l, w]), ("text_res", &t.text_res, vec![l, w]), ("times", &t.times, vec![ask.steps, m.cfg.small[0]]), ("noise", &t.noise, vec![n, 4, 64]),
                                     ("lm", &t.lm, vec![n, w]), ("res", &t.res, vec![n, w]), ("stop", &t.stop, vec![n, 2]), ("vel", &t.vel, vec![n, t.vel.len() / n / 512, 2, 4, 64]),
                                     ("patch", &t.patch, vec![n, 4, 64]), ("heard", &t.heard, vec![n, w]), ("wave", &t.wave, vec![t.wave.len()]), ("stream", &t.stream, vec![t.stream.len()]),
                                     ("master", &t.master, vec![t.master.len()])] { npy(out.join(format!("{name}.npy")), v, &shape); }
            std::fs::write(out.join("about.json"), format!("{{\"ids\": {:?}, \"patches\": {n}, \"stopped\": {}, \"on\": {:?}}}", t.ids, t.ended, ctx.adapter_name)).unwrap();
            println!("{l} ids, {n} patches, {}", if given.is_some() { "following" } else if t.ended { "ended by itself" } else { "cut" });
        }
        "ids" => for l in lines(&a[2]) { println!("{:?}", m.read(&l).unwrap()); },
        "time" => {
            let (stream, voices, lines) = (a.iter().any(|a| a == "stream"), a[2].split(','), lines(&a[3]));
            let ask = |text, voice| Ask { text, voice, tone: "normal", seed: SEED, steps: number("steps=", if stream { STEPS_LIVE } else { STEPS }), best_of: number("best=", if stream { 1 } else { MOST_TAKES }) };
            m.say(&ask("Warm up.", m.voices()[0])).unwrap();
            // With FERRIC_GPUPROF=1, what the device spent its time on.
            let profiled = ferric_tensor::gpu_prof_start(&ctx);
            let rate = m.cfg.rate as f64;
            let (mut spent, mut spoken) = (0.0, 0.0);
            for v in voices {
                for (i, l) in lines.iter().enumerate() {
                    let (t, mut first, mut n) = (Instant::now(), None, 0);
                    let what = if stream {
                        let ended = m.stream(&ask(l, v), &mut |s| { first.get_or_insert_with(|| t.elapsed().as_secs_f64()); n += s.len(); true }).unwrap();
                        format!("first sound {:.0} ms{}", 1e3 * first.unwrap_or_default(), if ended { "" } else { ", cut" })
                    } else {
                        let s = m.say(&ask(l, v)).unwrap();
                        n = s.sound.len();
                        format!("take {} of {} patches{}", s.take, s.patches, if s.ended { "" } else { ", cut" })
                    };
                    let (d, s) = (n as f64 / rate, t.elapsed().as_secs_f64());
                    println!("{v} {i}: {what}, {d:.2}s of speech in {s:.3}s");
                    spent += s;
                    spoken += d;
                }
            }
            println!("all: {spoken:.1}s of speech in {spent:.1}s, {:.3} s a second", spent / spoken);
            if profiled { for (label, n, ms) in ferric_tensor::gpu_prof_take() { println!("{label:>28} {n:>7} {ms:>9.1} ms"); } }
        }
        w => panic!("{w:?}: stages, time or ids"),
    }
}
