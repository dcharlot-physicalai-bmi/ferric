//! **Inkling 2 pictures against the reference, stage by stage**: the ferric side of
//! `scripts/inkling2_vision_vs_reference.sh`.
//!
//!   inkling2_vision <mmproj.gguf> <refdir> [--model <model.gguf>] [--gen N] <name>=<picture.ppm> ...
//!
//! `refdir` holds what `refgen/inkling2_vision_ref` wrote for the same pictures and prompts. Per picture:
//!
//! 1. the prepared pixels, which must be EQUAL to the reference's;
//! 2. every tower stage: the largest difference, the largest reference value, and the RMS of the
//!    difference over the RMS of the reference. Twice: as ferric runs, and (the columns with a `*`)
//!    with the pixels first rounded to half precision. The reference's patch convolution does that to
//!    them (`ggml_conv_2d` lays the patches out as f16) and ferric does not, so the second is the like
//!    for like comparison and the one judged tightly; the first shows what that rounding alone does;
//! 3. what the last stage does when the picture is blank, when its 40 px squares are shuffled, and when
//!    it is another picture: these must be far from the reference, or the check above proves nothing;
//! 4. with `--model`: the logits of the whole prompt, every position, and N greedy steps from ferric's
//!    own rows, again with the rounded pixels (judged) and as ferric runs (printed); the prompt from the
//!    reference's rows (the text model alone); the prompt fed in three pieces (before, picture, after),
//!    which must not change a bit; and the blank and swapped picture.
//!
//! Exits 1 if the pixels differ, a stage is off by more than `STAGE_TOL` like for like or `OWN_TOL` as
//! ferric runs (relative RMS), a logit by more than `LOGIT_TOL`, a top token or a greedy id differs like
//! for like, or a control does NOT move the numbers.
use ferric_gguf::GgufFile;
use ferric_llama::inkling2::{Cache, Inkling2};
use ferric_llama::inkling2_vision::{preprocess, Pixels, VisionTower};
use ferric_tensor::image::read_ppm;
use ferric_tensor::Tensor;
use std::sync::Arc;

const STAGE_TOL: f64 = 1e-4;
const OWN_TOL: f64 = 3e-2;
const LOGIT_TOL: f64 = 5e-2;

fn f32s(path: &str) -> Vec<f32> {
    std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}")).as_chunks::<4>().0.iter()
        .map(|b| f32::from_le_bytes(*b)).collect()
}
fn read(t: &Tensor) -> Vec<f32> { pollster::block_on(t.contiguous().to_vec()) }

/// (max |a - b|, max |a|, rms(a - b) / rms(a)); `a` is the reference.
fn diff(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    assert_eq!(a.len(), b.len(), "sizes differ");
    let (mut d, mut m, mut sd, mut sa) = (0f64, 0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let e = (x as f64 - y as f64).abs();
        d = d.max(e); m = m.max((x as f64).abs()); sd += e * e; sa += (x as f64).powi(2);
    }
    (d, m, (sd / sa).sqrt())
}
fn argmax(r: &[f32]) -> u32 { let mut b = 0; for (j, &v) in r.iter().enumerate() { if v > r[b] { b = j; } } b as u32 }

/// The picture with its 40 px squares in another order: the same pixels, no picture.
fn shuffled(p: &Pixels, a: usize) -> Pixels {
    let (tw, th) = (p.w / a, p.h / a);
    let mut order: Vec<usize> = (0..tw * th).collect();
    let mut s = 0x2545_F491u64;
    for i in (1..order.len()).rev() { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); order.swap(i, (s >> 33) as usize % (i + 1)); }
    let mut px = vec![0f32; p.px.len()];
    for (to, &from) in order.iter().enumerate() {
        for y in 0..a {
            let at = |t: usize| ((t / tw * a + y) * p.w + t % tw * a) * 3;
            px[at(to)..at(to) + a * 3].copy_from_slice(&p.px[at(from)..at(from) + a * 3]);
        }
    }
    Pixels { w: p.w, h: p.h, px }
}

/// `rows` as ferric runs, `like` from the pixels rounded as the reference rounds them.
struct Job { name: String, px: Pixels, rows: Vec<f32>, like: Vec<f32> }

fn main() {
    let (mut pos, mut model, mut n_gen) = (Vec::new(), None, 0usize);
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--model" => model = Some(it.next().expect("--model FILE")),
            "--gen" => n_gen = it.next().expect("--gen N").parse().expect("--gen N"),
            _ => pos.push(a),
        }
    }
    if pos.len() < 3 { eprintln!("usage: inkling2_vision <mmproj.gguf> <refdir> [--model <model.gguf>] [--gen N] <name>=<picture.ppm> ..."); std::process::exit(2); }
    let ctx = Arc::new(pollster::block_on(ferric_core::Context::new()).expect("no GPU"));
    let t0 = std::time::Instant::now();
    let tower = VisionTower::load(&ctx, &pos[0]).expect("projector");
    eprintln!("projector loaded in {:.1} s: {:?}", t0.elapsed().as_secs_f32(), tower.cfg);
    let bad = std::cell::RefCell::new(Vec::<String>::new());
    let mut jobs: Vec<Job> = Vec::new();

    for spec in &pos[2..] {
        let (name, file) = spec.split_once('=').expect("name=picture.ppm");
        let refd = |stage: &str| f32s(&format!("{}/{name}.{stage}.f32", pos[1]));
        let img = read_ppm(&std::fs::read(file).unwrap_or_else(|e| panic!("{file}: {e}"))).expect("P6 ppm");
        let px = preprocess(&img, &tower.cfg).expect("preprocess");
        println!("\n== {name}: {}x{} -> {}x{}, {} rows", img.w, img.h, px.w, px.h, px.tokens(&tower.cfg));

        // The reference holds the pixels channels first.
        let chw = refd("inp_raw");
        let n = px.w * px.h;
        if chw.len() != 3 * n { println!("  pixels       SIZE DIFFERS: {} values against {}", chw.len(), 3 * n); bad.borrow_mut().push(format!("{name}: picture size")); continue; }
        let hwc: Vec<f32> = (0..3 * n).map(|i| chw[(i % 3) * n + i / 3]).collect();
        let (d, _, _) = diff(&hwc, &px.px);
        println!("  pixels       max|d| {d:.1e} over {} values", 3 * n);
        if d != 0.0 { bad.borrow_mut().push(format!("{name}: pixels differ by {d:.1e}")); }

        let half = Pixels { px: px.px.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect(), ..px.clone() };
        let run = |p: &Pixels| {
            let mut out: Vec<(String, (f64, f64, f64))> = Vec::new();
            let t = std::time::Instant::now();
            let rows = read(&tower.encode_taps(p, &mut |stage, x| out.push((stage.to_string(), diff(&refd(stage), &read(x))))).expect("tower"));
            (rows, out, t.elapsed().as_secs_f32())
        };
        let (rows, own, _) = run(&px);
        let (like, emu, _) = run(&half);
        println!("  {:<14} {:>10} {:>10} {:>10}   {:>10} {:>10}", "stage", "max|d|", "max|ref|", "rel rms", "max|d| *", "rel rms *");
        let last = tower.cfg.n_layer - 1;
        for ((s, a), (_, b)) in own.iter().zip(&emu) {
            // Every sixth block and the last are printed; all of them are judged.
            if s.strip_prefix("layer_out-").and_then(|i| i.parse::<usize>().ok()).is_some_and(|i| !i.is_multiple_of(6) && i != last) { continue; }
            println!("  {s:<14} {:>10.2e} {:>10.2e} {:>10.2e}   {:>10.2e} {:>10.2e}", a.0, a.1, a.2, b.0, b.2);
        }
        for (what, stages, tol) in [("as ferric runs", &own, OWN_TOL), ("like for like", &emu, STAGE_TOL)] {
            if let Some((s, e)) = stages.iter().find(|(_, e)| e.2.is_nan() || e.2 > tol) { bad.borrow_mut().push(format!("{name}: {what}, {s} is the first stage more than {tol:.0e} off: {:.2e}", e.2)); }
        }
        let t = std::time::Instant::now();
        let again = tower.encode_host(&px).expect("tower");
        println!("  one picture through the tower: {:.2} s; run to run {}", t.elapsed().as_secs_f32(), if again == rows { "identical" } else { "DIFFERENT" });

        let want = refd("projected");
        let blank = Pixels { px: vec![1.0; px.px.len()], ..px.clone() };
        let mut controls = vec![("blank picture", blank), ("shuffled", shuffled(&px, tower.cfg.align()))];
        if let Some(o) = jobs.iter().find(|j| (j.px.w, j.px.h) == (px.w, px.h)) { controls.push(("another picture", o.px.clone())); }
        for (what, p) in controls {
            let e = diff(&want, &tower.encode_host(&p).expect("tower"));
            println!("  control, {what:<16} rel rms {:.2}", e.2);
            if e.2 < 0.05 { bad.borrow_mut().push(format!("{name}: control '{what}' did not move the rows")); }
        }
        jobs.push(Job { name: name.to_string(), px, rows, like });
    }

    if let Some(path) = model {
        let t = std::time::Instant::now();
        let m = Inkling2::load_on(&ctx, &GgufFile::open(&path).expect("open")).expect("load");
        eprintln!("text model loaded in {:.1} s", t.elapsed().as_secs_f32());
        let (nv, d) = (m.cfg.n_vocab, m.cfg.d);
        assert_eq!(d, tower.cfg.proj_dim, "the projector was made for another text model");
        for (j, job) in jobs.iter().enumerate() {
            let read_ids = |ext: &str| -> Vec<i64> {
                std::fs::read_to_string(format!("{}/{}.{ext}", pos[1], job.name)).expect("ids").trim().split(',').map(|s| s.parse().expect("id")).collect()
            };
            let ids = read_ids("ids");
            let at = ids.iter().position(|&i| i < 0).expect("a picture in the prompt");
            let n_img = ids.iter().filter(|&&i| i < 0).count();
            assert_eq!(n_img * d, job.rows.len(), "the prompt keeps another number of places than the picture has rows");
            let toks: Vec<u32> = ids.iter().map(|&i| i.max(0) as u32).collect();
            let all = |rows: &[f32]| { let mut c = Cache::new(&m.cfg); (m.head(&m.forward_hidden_spliced(&toks, &[(at, rows)], &mut c).expect("forward")), c) };
            let greedy = |lg: &[f32], c: &mut Cache, mut each: Option<&mut Vec<f32>>| {
                let mut out = vec![argmax(&lg[lg.len() - nv..])];
                while out.len() < n_gen {
                    let r = m.forward_last(&[*out.last().unwrap()], c).expect("forward");
                    out.push(argmax(&r));
                    if let Some(e) = each.as_deref_mut() { e.extend(&r); }
                }
                out
            };
            let want = f32s(&format!("{}/{}.logits.f32", pos[1], job.name));
            let want_gen: Vec<u32> = read_ids("gen").iter().map(|&i| i as u32).collect();
            println!("\n== {}: prompt {} ids, picture rows {at}..{}", job.name, ids.len(), at + n_img);
            let report = |what: &str, lg: &[f32], judged: bool| {
                let n = lg.len().min(want.len()) / nv;
                let rows: Vec<f64> = (0..n).map(|r| diff(&want[r * nv..(r + 1) * nv], &lg[r * nv..(r + 1) * nv]).0).collect();
                let same = (0..n).filter(|r| argmax(&want[r * nv..(r + 1) * nv]) == argmax(&lg[r * nv..(r + 1) * nv])).count();
                let worst = (0..n).max_by(|&a, &b| rows[a].total_cmp(&rows[b])).unwrap();
                let mut sorted = rows.clone(); sorted.sort_by(f64::total_cmp);
                println!("  {what:<34} rows {n:4}  max|d| {:.2e} (row {worst})  median row {:.2e}  top token {same}/{n}", rows[worst], sorted[n / 2]);
                if judged && (rows[worst].is_nan() || rows[worst] > LOGIT_TOL || same != n) { bad.borrow_mut().push(format!("{}: {what}: max|d| {:.2e}, top token {same}/{n}", job.name, rows[worst])); }
            };
            let t = std::time::Instant::now();
            let (prompt, _) = all(&job.rows);
            println!("  the prompt in one pass: {:.1} s", t.elapsed().as_secs_f32());
            for (what, rows, judged) in [("like for like", &job.like, true), ("as ferric runs", &job.rows, false)] {
                let (mut lg, mut c) = all(rows);
                let mut steps = Vec::new();
                let r#gen = greedy(&lg, &mut c, Some(&mut steps));
                let same = r#gen.iter().zip(&want_gen).take_while(|(a, b)| a == b).count();
                // Past the first other id the two continue different texts: those rows are not compared.
                lg.extend(&steps[..same.min(steps.len() / nv) * nv]);
                report(&format!("{what}, prompt + greedy"), &lg, judged);
                println!("    greedy ids: {same}/{} the same", want_gen.len());
                if judged && r#gen != want_gen { bad.borrow_mut().push(format!("{}: greedy ids differ", job.name)); }
            }
            report("the reference's rows, prompt", &all(&f32s(&format!("{}/{}.rows.f32", pos[1], job.name))).0, true);
            if j == 0 {
                let mut c = Cache::new(&m.cfg);
                let mut lg3 = m.forward(&toks[..at], &mut c).expect("forward");
                lg3.extend(m.head(&m.forward_hidden_spliced(&toks[at..at + n_img], &[(0, &job.rows)], &mut c).expect("forward")));
                lg3.extend(m.forward(&toks[at + n_img..], &mut c).expect("forward"));
                let e = diff(&prompt, &lg3).0; // `prompt` is ferric's own rows
                println!("  fed in three pieces instead of one  max|d| {e:.1e}");
                if e > 1e-6 { bad.borrow_mut().push(format!("{}: three pieces differ from one by {e:.1e}", job.name)); }
            }
            // The controls: the same question about nothing, and about another picture of the set, cut or
            // repeated to this picture's number of rows.
            let blank = tower.encode_host(&Pixels { px: vec![1.0; job.px.px.len()], ..job.px.clone() }).expect("tower");
            let other = &jobs[(j + 1) % jobs.len()].rows;
            let other: Vec<f32> = other.iter().cycle().take(job.rows.len()).copied().collect();
            for (what, rows) in [("control: blank picture", &blank), ("control: another picture's rows", &other)] {
                let (lc, mut c) = all(rows);
                report(what, &lc, false);
                let g = greedy(&lc, &mut c, None);
                println!("    answers {}", if g == want_gen { "THE SAME" } else { "differently" });
                if g == want_gen { bad.borrow_mut().push(format!("{}: {what} changed nothing", job.name)); }
            }
        }
    }
    println!();
    let bad = bad.into_inner();
    if bad.is_empty() { println!("PASS"); } else { for b in &bad { println!("FAIL {b}"); } std::process::exit(1); }
}
