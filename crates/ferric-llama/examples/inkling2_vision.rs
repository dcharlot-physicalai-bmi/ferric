//! **Inkling 2 pictures against the reference, stage by stage**: the ferric side of
//! `scripts/inkling2_vision_vs_reference.sh`.
//!
//!   inkling2_vision <mmproj.gguf> <refdir> [--model <model.gguf>] <name>=<picture.ppm> ...
//!
//! `refdir` holds what `refgen/inkling2_vision_ref` wrote for the same pictures and prompts. Per picture:
//!
//! 1. the prepared pixels, which must be EQUAL to the reference's;
//! 2. every tower stage: the largest difference, the largest reference value, and the RMS of the
//!    difference over the RMS of the reference. Twice: as ferric runs (judged), and, in the columns
//!    with a `*`, without rounding the pixels to half precision (`VisionTower::round_pixels`), which
//!    shows what that rounding alone is worth;
//! 3. what the last stage does when the picture is blank, when its 40 px squares are shuffled, and when
//!    it is another picture: these must be far from the reference, or the check above proves nothing;
//! 4. with `--model`: the logits of the whole prompt, every position, and as many greedy steps as the
//!    reference took, from ferric's own rows; the prompt from the reference's rows (the text model alone), and how far those logits
//!    move when the rows are nudged by 1e-5, in ferric alone; the prompt fed in three pieces (before, picture, after),
//!    which must not change a bit; and the blank and swapped picture. A prompt over 600 ids gets no
//!    controls. Where the reference's routing was recorded (`<name>.rt`), the logits are judged with it
//!    imposed, against what nudging alone does to them; by itself ferric must still give the same top
//!    token at every position outside the picture and the same greedy ids. What it would have chosen
//!    goes to `<name>.rt.ferric`.
//!
//! Exits 1 if the pixels differ, a stage is off by more than `STAGE_TOL` (relative RMS), a logit by more
//! than `LOGIT_TOL` (median row `MEDIAN_TOL`), a top token or a greedy id differs, or a control does NOT
//! move the numbers and change the answer.
use ferric_gguf::GgufFile;
use ferric_llama::inkling2::{Cache, Inkling2};
use ferric_llama::inkling2_vision::{preprocess, Pixels, VisionTower};
use ferric_tensor::image::read_ppm;
use ferric_tensor::Tensor;
use std::sync::Arc;

const STAGE_TOL: f64 = 1e-4;
/// Worst row of logits. Loose because the text model amplifies: moving the rows by 1e-5 moves its
/// own worst logit by as much (printed). The median row and the top tokens are what is held tight.
const LOGIT_TOL: f64 = 0.5;
const MEDIAN_TOL: f64 = 5e-3;
/// Worst row from the reference's own rows, where nothing differs but the text model's arithmetic.
const LM_TOL: f64 = 5e-3;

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

/// One comparison of logits, row by row: the worst and the median row's largest difference, how many rows
/// have another top token, and how many of those are not inside the picture.
#[derive(Clone, Copy)]
struct Rows { worst: f64, median: f64, others: usize, others_used: usize }

struct Job { name: String, px: Pixels, rows: Vec<f32> }

fn main() {
    let (mut pos, mut model) = (Vec::new(), None);
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--model" => model = Some(it.next().expect("--model FILE")),
            _ => pos.push(a),
        }
    }
    if pos.len() < 3 { eprintln!("usage: inkling2_vision <mmproj.gguf> <refdir> [--model <model.gguf>] <name>=<picture.ppm> ..."); std::process::exit(2); }
    let ctx = Arc::new(pollster::block_on(ferric_core::Context::new()).expect("no GPU"));
    let t0 = std::time::Instant::now();
    let mut tower = VisionTower::load(&ctx, &pos[0]).expect("projector");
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

        let run = |tower: &VisionTower| {
            let mut out: Vec<(String, (f64, f64, f64))> = Vec::new();
            let rows = read(&tower.encode_taps(&px, &mut |stage, x| out.push((stage.to_string(), diff(&refd(stage), &read(x))))).expect("tower"));
            (rows, out)
        };
        let (rows, own) = run(&tower);
        tower.round_pixels = false;
        let (_, plain) = run(&tower);
        tower.round_pixels = true;
        println!("  {:<14} {:>10} {:>10} {:>10}   {:>10} {:>10}", "stage", "max|d|", "max|ref|", "rel rms", "max|d| *", "rel rms *");
        let last = tower.cfg.n_layer - 1;
        for ((s, a), (_, b)) in own.iter().zip(&plain) {
            // Every sixth block and the last are printed; all of them are judged.
            if s.strip_prefix("layer_out-").and_then(|i| i.parse::<usize>().ok()).is_some_and(|i| !i.is_multiple_of(6) && i != last) { continue; }
            println!("  {s:<14} {:>10.2e} {:>10.2e} {:>10.2e}   {:>10.2e} {:>10.2e}", a.0, a.1, a.2, b.0, b.2);
        }
        if let Some((s, e)) = own.iter().find(|(_, e)| e.2.is_nan() || e.2 > STAGE_TOL) { bad.borrow_mut().push(format!("{name}: {s} is the first stage more than {STAGE_TOL:.0e} off: {:.2e}", e.2)); }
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
        jobs.push(Job { name: name.to_string(), px, rows });
    }

    if let Some(path) = model {
        let t = std::time::Instant::now();
        let mut m = Inkling2::load_on(&ctx, &GgufFile::open(&path).expect("open")).expect("load");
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
            let want_gen: Vec<u32> = read_ids("gen").iter().map(|&i| i as u32).collect();
            let n_gen = want_gen.len();
            // With the reference's routing on file, two questions are asked apart: the arithmetic (here, its
            // experts imposed) and what ferric chooses by itself (below), where one near-tie among 48
            // visits x every position sends that row, and all that read it, another way.
            let rt = format!("{}/{}.rt", pos[1], job.name);
            let imposed = std::path::Path::new(&rt).is_file().then(|| {
                m.set_routes(Some(&format!("{rt}.ferric")), Some(&rt)).expect("routes");
                let mut c = Cache::new(&m.cfg);
                let mut lg = m.head(&m.forward_hidden_spliced(&toks, &[(at, &job.rows)], &mut c).expect("forward"));
                for &id in &want_gen[..n_gen - 1] { lg.extend(m.forward_last(&[id], &mut c).expect("forward")); }
                m.set_routes(None, None).expect("routes");
                lg
            });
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
            println!("\n== {}: prompt {} ids, picture rows {at}..{}", job.name, ids.len(), at + n_img);
            // Per row against `want`: how far, and whether the top token is the same. What the model
            // would say next in the middle of a picture is used by nobody, so those rows are counted apart.
            let report = |what: &str, want: &[f32], lg: &[f32]| -> Rows {
                let n = lg.len().min(want.len()) / nv;
                let row = |x: &[f32], r: usize| x[r * nv..(r + 1) * nv].to_vec();
                let rows: Vec<f64> = (0..n).map(|r| diff(&row(want, r), &row(lg, r)).0).collect();
                let same: Vec<bool> = (0..n).map(|r| argmax(&row(want, r)) == argmax(&row(lg, r))).collect();
                let used = |r: &usize| *r < at || *r + 1 >= at + n_img; // the last picture row predicts the text after it
                let (nu, su) = ((0..n).filter(used).count(), (0..n).filter(used).filter(|&r| same[r]).count());
                let all_same = same.iter().filter(|&&x| x).count();
                let worst = (0..n).max_by(|&a, &b| rows[a].total_cmp(&rows[b])).unwrap();
                let mut sorted = rows.clone(); sorted.sort_by(f64::total_cmp);
                let median = sorted[n / 2];
                println!("  {what:<34} rows {n:4}  max|d| {:.2e} (row {worst})  median row {median:.2e}  top token {all_same}/{n} (outside the picture {su}/{nu})", rows[worst]);
                Rows { worst: rows[worst], median, others: n - all_same, others_used: nu - su }
            };
            let t = std::time::Instant::now();
            let (mut lg, mut c) = all(&job.rows);
            println!("  the prompt in one pass: {:.1} s", t.elapsed().as_secs_f32());
            let prompt = lg.clone();
            let mut steps = Vec::new();
            let r#gen = greedy(&lg, &mut c, Some(&mut steps));
            let same = r#gen.iter().zip(&want_gen).take_while(|(a, b)| a == b).count();
            // Past the first other id the two continue different texts: those rows are not compared.
            lg.extend(&steps[..same.min(steps.len() / nv) * nv]);
            let own = report("ferric's rows, prompt + greedy", &want, &lg);
            println!("    greedy ids: {same}/{n_gen} the same");
            if r#gen != want_gen { bad.borrow_mut().push(format!("{}: greedy ids differ", job.name)); }
            let own = match &imposed {
                None => own,
                Some(lg) => {
                    if own.others_used > 0 { bad.borrow_mut().push(format!("{}: a top token outside the picture differs", job.name)); }
                    report("  the same, its experts imposed", &want, lg)
                }
            };
            let refrows = f32s(&format!("{}/{}.rows.f32", pos[1], job.name));
            let from_ref = all(&refrows).0;
            let lm = report("the reference's rows, prompt", &want, &from_ref);
            // How much of that is the text model's own amplification: the same rows, each value moved by
            // 1e-5 of the rows' RMS one way or the other, against the same rows untouched, in ferric alone.
            let rms = (refrows.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / refrows.len() as f64).sqrt() as f32;
            let (mut own_max, mut lm_max, mut others_max) = (LOGIT_TOL, LM_TOL, 0);
            for seed in 1..=4u64 {
                let mut s = seed;
                let nudged: Vec<f32> = refrows.iter().map(|&x| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); x + if s >> 63 == 0 { 1e-5 } else { -1e-5 } * rms }).collect();
                let e = report(&format!("  those nudged by 1e-5, {seed}, vs self"), &from_ref, &all(&nudged).0);
                // Only where the routing was recorded: a long picture has rows at which this model answers a
                // nudge of 1e-5 with whole logits, and there no implementation can be held to less.
                if imposed.is_some() { (own_max, lm_max, others_max) = (own_max.max(e.worst), lm_max.max(e.worst), others_max.max(e.others)); }
            }
            for (what, r, tol) in [("ferric's rows", own, own_max), ("the reference's rows", lm, lm_max)] {
                if r.worst.is_nan() || r.worst > tol || r.median > MEDIAN_TOL || r.others > others_max || r.others_used > 0 {
                    bad.borrow_mut().push(format!("{}: {what}: worst row {:.2e} (bound {tol:.1e}), median {:.2e} (bound {MEDIAN_TOL:.0e}), other top tokens {} (bound {others_max}), {} of them outside the picture",
                                                  job.name, r.worst, r.median, r.others, r.others_used));
                }
            }
            if ids.len() > 600 { println!("  (a long prompt: no controls)"); continue; }
            if j == 0 {
                let mut c = Cache::new(&m.cfg);
                let mut lg3 = m.forward(&toks[..at], &mut c).expect("forward");
                lg3.extend(m.head(&m.forward_hidden_spliced(&toks[at..at + n_img], &[(0, &job.rows)], &mut c).expect("forward")));
                lg3.extend(m.forward(&toks[at + n_img..], &mut c).expect("forward"));
                let e = diff(&prompt, &lg3).0;
                println!("  fed in three pieces instead of one  max|d| {e:.1e}");
                if e > 1e-6 { bad.borrow_mut().push(format!("{}: three pieces differ from one by {e:.1e}", job.name)); }
            }
            // The controls: the same question about nothing, and about another picture of the set, cut or
            // repeated to this picture's number of rows. All N steps, because every answer opens with the
            // same words ("The user is asking about ..."): the first eight ids alone are often the same.
            let blank = tower.encode_host(&Pixels { px: vec![1.0; job.px.px.len()], ..job.px.clone() }).expect("tower");
            let other: Vec<f32> = jobs[(j + 1) % jobs.len()].rows.iter().cycle().take(job.rows.len()).copied().collect();
            for (what, rows) in [("control: blank picture", &blank), ("control: another picture's rows", &other)] {
                let (lc, mut c) = all(rows);
                report(what, &want, &lc);
                let same = greedy(&lc, &mut c, None) == want_gen;
                println!("    answers {}", if same { "THE SAME" } else { "differently" });
                let moved = diff(&want[(at + n_img) * nv..ids.len() * nv], &lc[(at + n_img) * nv..]).0;
                if moved < 1.0 { bad.borrow_mut().push(format!("{}: {what} moved no logit of the question by more than {moved:.1e}", job.name)); }
                if same { bad.borrow_mut().push(format!("{}: {what} did not change the answer", job.name)); }
            }
        }
    }
    println!();
    let bad = bad.into_inner();
    if bad.is_empty() { println!("PASS"); } else { for b in &bad { println!("FAIL {b}"); } std::process::exit(1); }
}
