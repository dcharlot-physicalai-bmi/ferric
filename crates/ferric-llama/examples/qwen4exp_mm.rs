//! **Qwen4 (`qwen4exp`) on pictures, against the reference, stage by stage**: the preprocessed
//! picture, the tower's rows, the rotary positions, the logits of the whole prompt, the greedy answer.
//!
//!   qwen4exp_mm <model.gguf> <mmproj.gguf> [options] <picture.ppm> <prefix> [<picture.ppm> <prefix> ...]
//!
//! `<prefix>.*` are the files examples/refgen/qwen4exp_mm.cpp wrote for the same picture (its header
//! lists them). Options:
//!   --tower-only        stop after the tower's rows; writes ferric's to <prefix>.own, and each control's
//!                       to <prefix>.control-<name>. With `-` for the projector a later run reads those files
//!                       instead of running the tower, so the two halves can be on different machines and
//!                       only a few megabytes of rows travel
//!   --positions-only    compare the rotary positions and nothing else: reads the model's header, opens no device
//!   --control <a.ppm>   after each case, the SAME prompt with this picture in place of its own (it is
//!                       preprocessed to the case's grid), ferric routing for itself: how far the last row
//!                       moves from its own picture's routed the same way, and the answer. Repeatable.
//!   --free              also let ferric route for itself (the reference's routing is imposed otherwise,
//!                       when <prefix>.routes exists)
//!   --router            write every routing decision of ferric's to <prefix>.imposed.rt (what it would have
//!                       picked) and <prefix>.free.rt, for scripts/qwen4exp_router.py against <prefix>.rt
//!   --other <suffix>    a second reference run of the same cases, at <prefix><suffix>.*: printed beside
//!                       ferric's numbers, the size of "the reference against itself"
//!
//! What is compared with what:
//!   pixels    ferric's own preprocessing of the picture file, in 1/255 levels
//!   tower     ferric's tower on ferric's pixels. The reference computes the merger's GELU by the tanh
//!             formula where the authors' code (and ferric) has the exact one, so the tower is run both
//!             ways: the tanh rows are held to the reference, the exact ones show what that choice moves
//!   logits    ferric's language side on the REFERENCE's rows, so a difference is the language side's;
//!             then on ferric's own (exact GELU) rows, which is what the server does
//!
//! `<prefix>.authors` (examples/refgen/qwen4exp_vision_ref.py), when it is there, is the authors' own tower
//! on the same weights: what ferric's rows are really held to.
//!
//! Exit 1, naming each reason, when: a pixel is off by more than one level; the tower is further than 1e-3
//! (relative) from the authors' or its tanh form further than 2e-2 from the reference's; a position differs;
//! on the reference's rows and routing the median row differs by more than 0.02 logits, a top token differs
//! by more than twice that row's difference, or the greedy ids differ; a control moves the last row by less
//! than one logit. The logit limits are the text comparison's (scripts/qwen4exp_compare.py).
use ferric_core::Context;
use ferric_gguf::GgufFile;
use ferric_llama::qwen3vl_image::{patchify, preprocess, PreprocCfg, KEYS_DEFAULT};
use ferric_llama::qwen3vl_vision::VisionTower;
use ferric_llama::qwen4exp::{impose_routes, log_router, Cache, Cfg, Picture, Qwen4Exp};
use ferric_tensor::image::{read_ppm, Rgb8};
use ferric_tensor::Tensor;
use std::sync::Arc;

fn f32s(path: &str) -> Vec<f32> {
    std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}")).as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}
fn ids(path: &str) -> Vec<u32> {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}")).trim().split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect()
}
fn host(t: &Tensor) -> Vec<f32> { pollster::block_on(t.to_vec()) }
fn argmax(v: &[f32]) -> usize { let mut b = 0; for (i, x) in v.iter().enumerate() { if *x > v[b] { b = i; } } b }
fn max_diff(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) }

/// `got` against `want`, both `[n, d]`: max |diff| and |x|, the whole difference relative to the whole
/// tensor (returned), and the least cosine of a row.
fn rows_line(label: &str, got: &[f32], want: &[f32], d: usize) -> f64 {
    assert_eq!(got.len(), want.len(), "{label}: {} values against {}", got.len(), want.len());
    let (mut dd, mut ww, mut worst_cos) = (0f64, 0f64, 1f64);
    for (g, w) in got.chunks_exact(d).zip(want.chunks_exact(d)) {
        let (mut gw, mut g2, mut w2) = (0f64, 0f64, 0f64);
        for (a, b) in g.iter().zip(w) {
            let (a, b) = (*a as f64, *b as f64);
            gw += a * b; g2 += a * a; w2 += b * b; dd += (a - b) * (a - b);
        }
        ww += w2;
        worst_cos = worst_cos.min(gw / (g2.sqrt() * w2.sqrt()).max(1e-30));
    }
    println!("  {label:<46} max|diff| {:.3e} on |x| up to {:.2}   relative {:.2e}   least row cosine {worst_cos:.7}",
             max_diff(got, want), want.iter().fold(0f32, |m, x| m.max(x.abs())), (dd / ww).sqrt());
    (dd / ww).sqrt()
}

/// Logit rows against the reference's: the prompt before, in and after the picture, and greedy steps.
/// Returns the median over all rows of a row's worst difference, and the rows whose top tokens differ by
/// more than the two runs do there.
fn logit_line(label: &str, got: &[Vec<f32>], want: &[f32], nv: usize, (start, n, prompt): (usize, usize, usize)) -> (f32, Vec<usize>) {
    let rows = got.len().min(want.len() / nv);
    let per: Vec<(f32, bool)> = (0..rows).map(|i| { let w = &want[i * nv..(i + 1) * nv]; (max_diff(&got[i], w), argmax(&got[i]) == argmax(w)) }).collect();
    let part = |name: &str, a: usize, b: usize| -> String {
        let b = b.min(rows);
        if a >= b { return String::new(); }
        let mut v: Vec<f32> = per[a..b].iter().map(|p| p.0).collect();
        v.sort_by(f32::total_cmp);
        format!("   {name}: worst {:.2e} median {:.1e} top {}/{}", v[v.len() - 1], v[v.len() / 2], per[a..b].iter().filter(|p| p.1).count(), b - a)
    };
    let big = want.iter().fold(0f32, |m, x| m.max(x.abs()));
    println!("  {label:<46}{}{}{}{}   (|logit| up to {big:.1})", part("before", 0, start), part("picture", start, start + n), part("after", start + n, prompt), part("greedy", prompt, rows));
    let mut all: Vec<f32> = per.iter().map(|p| p.0).collect();
    all.sort_by(f32::total_cmp);
    let apart = (0..rows).filter(|&i| {
        let w = &want[i * nv..(i + 1) * nv];
        w[argmax(w)] - w[argmax(&got[i])] > 2.0 * per[i].0
    }).collect();
    (all[all.len() / 2], apart)
}

/// The tower's half: ferric's preprocessing and tower on every picture, against the reference's files, and the
/// rows of every case and control written beside them.
fn towers(ctx: &Arc<Context>, pos: &[String], controls: &[String], other: Option<&str>, bad: &mut Vec<String>, put: &dyn Fn(&str, &[f32]), control: &dyn Fn(&str, &str) -> String) {
    let proj = GgufFile::open(&pos[1]).expect("open projector");
    let pcfg = PreprocCfg::from_gguf(&proj.metadata).expect("projector constants");
    let mut tower = VisionTower::load_gguf(ctx, &proj).expect("load tower");
    println!("tower: {} blocks, hidden {}, {} heads, out {}, patch {}, budget {}..{} pixels", tower.cfg.depth, tower.cfg.hidden, tower.cfg.heads, tower.cfg.out_hidden, pcfg.patch, pcfg.min_pixels, pcfg.max_pixels);
    let d = tower.cfg.out_hidden;
    let row_w = 3 * pcfg.temporal_patch * pcfg.patch * pcfg.patch;
    let picture = |p: &str| -> Rgb8 { read_ppm(&std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"))).expect("P6") };
    for c in pos[2..].as_chunks::<2>().0 {
        let (img, pre) = (picture(&c[0]), &c[1]);
        let (px, pl) = preprocess(&img, &pcfg, KEYS_DEFAULT).expect("preprocess");
        println!("\n{} ({}x{}) -> {}x{}, {} tokens", c[0], img.w, img.h, pl.out_w, pl.out_h, pl.tokens(pcfg.merge));
        let grid: Vec<usize> = std::fs::read_to_string(format!("{pre}.grid")).expect("grid").split_whitespace().map(|x| x.parse().unwrap()).collect();
        assert_eq!([pl.grid_w / pcfg.merge, pl.grid_h / pcfg.merge], grid[..], "the two sides planned different grids");
        // The reference's picture is planar; look every value of ferric's rows up in it.
        let want = f32s(&format!("{pre}.px"));
        assert_eq!(want.len(), 3 * pl.out_w * pl.out_h);
        let planar = Rgb8 { w: pl.out_w, h: pl.out_h, px: (0..want.len()).map(|i| {
            let (y, x, c) = (i / (pl.out_w * 3), (i / 3) % pl.out_w, i % 3);
            ((want[(c * pl.out_h + y) * pl.out_w + x] * pcfg.std[c] + pcfg.mean[c]) * 255.0).round() as u8
        }).collect() };
        let refpx = patchify(&planar, &pl, &pcfg).expect("patchify");
        let levels: Vec<f32> = px.iter().zip(&refpx).map(|(a, b)| ((a - b) * pcfg.std[0] * 255.0).abs()).collect();
        let off = levels.iter().fold(0f32, |m, x| m.max(*x));
        println!("  pixels: {} of {} values differ from the reference's, by at most {off:.2} levels of 255", levels.iter().filter(|x| **x > 0.01).count(), levels.len());
        if off > 1.01 { bad.push(format!("{pre}: a pixel is off by {off:.1} levels")); }
        let t = std::time::Instant::now();
        let pxt = Tensor::from_vec(ctx, &px, &[pl.patches(), row_w]);
        let exact = host(&tower.encode_patches(&pxt, pl.grid_h, pl.grid_w).expect("encode").0);
        println!("  tower: {} patches in {:.2}s", pl.patches(), t.elapsed().as_secs_f64());
        tower.merger_tanh = true;
        let tanh = host(&tower.encode_patches(&pxt, pl.grid_h, pl.grid_w).expect("encode").0);
        tower.merger_tanh = false;
        let want = f32s(&format!("{pre}.rows"));
        let rel = rows_line("ferric, tanh merger, vs reference", &tanh, &want, d);
        if rel > 2e-2 { bad.push(format!("{pre}: tower rows {rel:.1e} from the reference's")); }
        rows_line("ferric, exact merger, vs reference", &exact, &want, d);
        if let Some(o) = other { rows_line("(second reference run vs reference)", &f32s(&format!("{pre}{o}.rows")), &want, d); }
        let authors = format!("{pre}.authors");
        if std::path::Path::new(&authors).exists() {
            let a = f32s(&authors);
            let rel = rows_line("ferric, exact merger, vs the authors' tower", &exact, &a, d);
            if rel > 1e-3 { bad.push(format!("{pre}: tower rows {rel:.1e} from the authors'")); }
            rows_line("(reference vs the authors' tower)", &want, &a, d);
        }
        put(&format!("{pre}.own"), &exact);
        for q in controls {
            // The other picture at this case's grid: same ids, same positions, only the rows differ.
            let img = picture(q);
            let px = patchify(&ferric_llama::qwen3vl_image::resize_rgb8_u8(&img, pl.out_h, pl.out_w, KEYS_DEFAULT), &pl, &pcfg).expect("patchify");
            put(&control(pre, q), &host(&tower.encode_patches(&Tensor::from_vec(ctx, &px, &[pl.patches(), row_w]), pl.grid_h, pl.grid_w).expect("encode").0));
        }
    }
}

/// The verdict.
fn finish(bad: &[String]) -> ! {
    for b in bad { println!("FAIL {b}"); }
    if bad.is_empty() { println!("PASS"); }
    std::process::exit(i32::from(!bad.is_empty()))
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (mut pos, mut controls, mut tower_only, mut positions_only, mut free, mut router, mut other) = (Vec::new(), Vec::new(), false, false, false, false, None);
    let mut bad: Vec<String> = Vec::new();
    let mut i = 0;
    while i < a.len() {
        match a[i].as_str() {
            "--tower-only" => tower_only = true,
            "--positions-only" => positions_only = true,
            "--free" => free = true,
            "--router" => router = true,
            "--control" => { i += 1; controls.push(a[i].clone()); }
            "--other" => { i += 1; other = Some(a[i].clone()); }
            s => pos.push(s.to_string()),
        }
        i += 1;
    }
    assert!(pos.len() >= 4 && pos.len() % 2 == 0, "usage: qwen4exp_mm model mmproj [--tower-only] [--free] [--control a.ppm] [--other suffix] picture.ppm prefix [...]");
    // The positions a prompt's cells get, from the cache's own rule, against the reference's.
    let positions = |cfg: &Cfg, pre: &str| -> usize {
        let prompt = ids(&format!("{pre}.ids"));
        let start = prompt.iter().position(|&t| Some(t) == cfg.ple.as_ref().map(|p| p.image_token)).expect("no picture tokens in the ids");
        let grid: Vec<usize> = std::fs::read_to_string(format!("{pre}.grid")).expect("grid").split_whitespace().map(|x| x.parse().unwrap()).collect();
        let laid = Cache::with_picture(cfg, start, grid[1], grid[0]);
        let want: Vec<[u32; 3]> = std::fs::read_to_string(format!("{pre}.pos")).expect("pos").lines()
            .map(|l| { let v: Vec<u32> = l.split_whitespace().map(|x| x.parse().unwrap()).collect(); [v[0], v[1], v[2]] }).collect();
        assert_eq!(want.len(), prompt.len());
        let off = (0..prompt.len()).filter(|&i| laid.rope_pos(i) != want[i]).count();
        println!("  {pre}: rotary positions: {off} of {} differ from the reference's (picture {} rows of {} at {start})", want.len(), grid[1], grid[0]);
        off
    };
    if positions_only {
        let cfg = Cfg::from_gguf(&GgufFile::open(&pos[0]).expect("open model")).expect("header");
        let off: usize = pos[2..].as_chunks::<2>().0.iter().map(|c| positions(&cfg, &c[1])).sum();
        std::process::exit(i32::from(off > 0));
    }
    let ctx = Arc::new(pollster::block_on(Context::new()).expect("gpu"));
    println!("adapter: {} [{:?}]", ctx.adapter_name, ctx.backend);
    let put = |path: &str, v: &[f32]| std::fs::write(path, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap_or_else(|e| panic!("{path}: {e}"));
    let control = |pre: &str, q: &str| format!("{pre}.control-{}", std::path::Path::new(q).file_stem().expect("a file name").to_string_lossy());
    if pos[1] != "-" { towers(&ctx, &pos, &controls, other.as_deref(), &mut bad, &put, &control); }
    if tower_only { finish(&bad); }

    let g = GgufFile::open(&pos[0]).expect("open model");
    let t = std::time::Instant::now();
    let m = Qwen4Exp::load(&ctx, &g).expect("load model");
    eprintln!("model loaded in {:.1}s", t.elapsed().as_secs_f64());
    let toks: Vec<String> = match g.metadata.get("tokenizer.ggml.tokens") { Some(ferric_gguf::Meta::Arr(a)) => a.iter().map(|m| if let ferric_gguf::Meta::Str(s) = m { s.clone() } else { String::new() }).collect(), _ => Vec::new() };
    let say = |ids: &[u32]| ids.iter().map(|&t| toks[t as usize].replace('Ġ', " ").replace('Ċ', "\\n")).collect::<String>();
    let (nv, d) = (m.cfg.n_vocab, m.cfg.d);
    // The prompt in one call, then greedy steps; every row.
    let run = |prompt: &[u32], rows: &[f32], start: usize, (lines, cols): (usize, usize), n_gen: usize| -> (Vec<Vec<f32>>, Vec<u32>) {
        let mut cache = Cache::new(&m.cfg);
        let rt = Tensor::from_vec(&ctx, rows, &[lines * cols, d]);
        let h = m.forward_pictures(prompt, &[Picture { start, rows: &rt, lines, cols }], &mut cache).expect("forward");
        let mut out: Vec<Vec<f32>> = Vec::new();
        for i in (0..prompt.len()).step_by(256) {
            let n = 256.min(prompt.len() - i);
            out.extend(host(&m.logits(&h.narrow(0, i, n).contiguous())).chunks_exact(nv).map(|r| r.to_vec()));
        }
        assert!(out.last().unwrap().iter().any(|x| *x != 0.0), "the device returned all-zero logits: a dropped buffer, not a model output");
        let mut got = Vec::new();
        for k in 0..n_gen {
            got.push(argmax(out.last().unwrap()) as u32);
            if k + 1 == n_gen { break; }
            out.push(host(&m.forward_last(&[*got.last().unwrap()], &mut cache)));
        }
        (out, got)
    };
    for c in pos[2..].as_chunks::<2>().0 {
        let pre = &c[1];
        let prompt = ids(&format!("{pre}.ids"));
        let want = f32s(&format!("{pre}.bin"));
        let gen_ref = ids(&format!("{pre}.gen"));
        let ple = m.cfg.ple.as_ref().map(|p| p.image_token).expect("ple");
        let start = prompt.iter().position(|&t| t == ple).expect("no picture tokens in the ids");
        let grid: Vec<usize> = std::fs::read_to_string(format!("{pre}.grid")).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
        let (cols, lines) = (grid[0], grid[1]);
        let n = cols * lines;
        let at = (start, n, prompt.len());
        println!("\n{pre}: {} ids, the picture's {n} ({lines} rows of {cols}) at {start}", prompt.len());
        if positions(&m.cfg, pre) > 0 { bad.push(format!("{pre}: rotary positions differ")); }
        let routes = format!("{pre}.routes");
        let have = std::path::Path::new(&routes).exists();
        impose_routes(have.then_some(routes.as_str()));
        let how = if have { "its routing imposed" } else { "own routing" };
        let (refrows, own) = (f32s(&format!("{pre}.rows")), f32s(&format!("{pre}.own")));
        let same = |g: &[u32]| match g.iter().zip(&gen_ref).position(|(a, b)| a != b) { None => "identical ids".to_string(), Some(i) => format!("same for {i} ids, then {:?} for {:?}", say(&g[i..=i]), say(&gen_ref[i..=i])) };
        let cut = |rows: Vec<Vec<f32>>, g: &[u32]| -> Vec<Vec<f32>> {
            // a greedy row is comparable only while both runs were fed the same ids
            let agree = g.iter().zip(&gen_ref).take_while(|(a, b)| a == b).count();
            let keep = (prompt.len() + agree).min(rows.len());
            rows.into_iter().take(keep).collect()
        };
        let log = |name: &str| if router { let f = format!("{pre}.{name}.rt"); std::fs::remove_file(&f).ok(); log_router(Some(&f)); };
        log("imposed");
        let t = std::time::Instant::now();
        let (rows, g1) = run(&prompt, &refrows, start, (lines, cols), gen_ref.len());
        eprintln!("  prompt and {} steps in {:.1}s", gen_ref.len(), t.elapsed().as_secs_f64());
        let (median, apart) = logit_line(&format!("reference's rows, {how}"), &cut(rows, &g1), &want, nv, at);
        if median > 0.02 { bad.push(format!("{pre}: the median row differs by {median:.1e} logits")); }
        if !apart.is_empty() { bad.push(format!("{pre}: top tokens differ beyond the runs' difference at rows {apart:?}")); }
        if g1 != gen_ref { bad.push(format!("{pre}: greedy ids differ")); }
        println!("  answer: {:?}  ({})", say(&g1), same(&g1));
        log_router(None);
        if own == refrows { println!("  (both runtimes were given ferric's own rows)"); } else {
            let (rows, g2) = run(&prompt, &own, start, (lines, cols), gen_ref.len());
            logit_line(&format!("ferric's own rows, {how}"), &cut(rows, &g2), &want, nv, at);
            println!("  answer: {:?}  ({})", say(&g2), same(&g2));
        }
        if let Some(o) = &other && std::path::Path::new(&format!("{pre}{o}.bin")).exists() {
            let (w, g) = (f32s(&format!("{pre}{o}.bin")), ids(&format!("{pre}{o}.gen")));
            logit_line("(second reference run vs reference)", &cut(w.chunks_exact(nv).map(|r| r.to_vec()).collect(), &g), &want, nv, at);
            println!("  (its answer: {:?}, {})", say(&g), same(&g));
        }
        impose_routes(None);
        let mut base = Vec::new();
        if have && (free || !controls.is_empty()) {
            log("free");
            // The choices can only be held to the reference's where both had the same rows to choose on.
            if own != refrows {
                let (rows, g) = run(&prompt, &refrows, start, (lines, cols), gen_ref.len());
                log_router(None);
                logit_line("reference's rows, own routing", &cut(rows, &g), &want, nv, at);
                println!("  answer: {:?}  ({})", say(&g), same(&g));
            }
            let (rows, g) = run(&prompt, &own, start, (lines, cols), gen_ref.len());
            log_router(None);
            base = rows[prompt.len() - 1].clone();
            logit_line("ferric's own rows and routing", &cut(rows, &g), &want, nv, at);
            println!("  answer: {:?}  ({})", say(&g), same(&g));
        }
        for q in &controls {
            let r = f32s(&control(pre, q));
            let (rows, g) = run(&prompt, &r, start, (lines, cols), gen_ref.len());
            let by = max_diff(&rows[prompt.len() - 1], &base);
            println!("  CONTROL {q}: last prompt row moves by {by:.2}; answer: {:?}", say(&g));
            // the case's own picture as a control must move nothing
            if q == &c[0] && by != 0.0 { bad.push(format!("{pre}: its own picture as a control moves the last row by {by:.2}")); }
            if by < 1.0 && q != &c[0] { bad.push(format!("{pre}: {q} in place of the picture moves the last row by only {by:.2}")); }
        }
    }
    finish(&bad)
}
