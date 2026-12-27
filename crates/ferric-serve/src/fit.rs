//! **`--fit-gb N`: a model larger than the memory that is free.**
//!
//! Everything this server is charged for, plus the weights it holds, is kept within N GB (1 GB = 2^30
//! bytes). The weights stay in the model file (`--file-weights`, implied) and only as many are held as there
//! is room for; the context, and how many requests run at once, are limited to what the rest can carry.
//! A machine that cannot read the file's pages in place (Vulkan) copies weights, and there it is a mixture's experts
//! that stay in the file and are copied as a router picks them; everything else is in memory.
//! `ferric_tensor::bound` does the keeping while the model runs. This module decides beforehand:
//!
//! - what the model's own loader would copy into memory and what it leaves in the file
//!   (`ferric_llama::fit::survey` runs the loader without loading), whether this machine reads the file's
//!   pages in place (tried on the file's first page), and what a sequence takes at a given length;
//! - whether that can be done within N at all. If not, the server ends with status [`EXIT`] before
//!   anything is loaded, and one sentence says why and how much it would take.
use crate::Model;
use ferric_gguf::{GgufFile, GgufSource};
use ferric_llama::fit::{stays, survey, Need, LEAST_WORK, RUNTIME};
use ferric_llama::qwen4exp::{hold, Held};
use ferric_tensor::bound::{self, margin};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

/// The status `ferric-serve` ends with when the model it was started with cannot be held within `--fit-gb`.
/// Nothing else in this program ends with it.
pub const EXIT: i32 = 3;

const GB: f64 = (1u64 << 30) as f64;
const MB: u64 = 1 << 20;

/// N in bytes; 0 = no `--fit-gb`.
static BOUND: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicBool = AtomicBool::new(false);

/// The least working memory a forward pass is given, and the most. More of it does not make one faster
/// (16 MB to 256 were tried on a small model, 64 to 800 on a 27B); it only lets a long prompt go through in
/// longer passes.
const WORK: (u64, u64) = (LEAST_WORK, 768 * MB);
/// A context shorter than this is not worth serving.
const SHORTEST: usize = 1024;

/// `n` bytes in GB, two decimals at most.
fn gb(n: u64) -> f64 { (n as f64 / GB * 100.0).round() / 100.0 }

pub(crate) fn on() -> bool { BOUND.load(Relaxed) > 0 }
pub(crate) fn refused() -> bool { REFUSED.load(Relaxed) }
/// N in bytes, where one was given.
pub(crate) fn asked() -> Option<u64> { Some(BOUND.load(Relaxed)).filter(|n| *n > 0) }

/// A model that is held whole or not at all, now that it is loaded: `taken` is what the system charges the process,
/// `work` what a request may have waiting to be freed. An error, and with it [`EXIT`], when that is more than `n`.
pub(crate) fn whole(name: &str, n: u64, taken: Option<u64>, work: u64) -> Result<(), String> {
    let Some(taken) = taken else {
        eprintln!("ferric-serve: this system does not say what a process and its device buffers take, so --fit-gb {} is not checked", gb(n));
        return Ok(());
    };
    if taken + work <= n { return Ok(()); }
    REFUSED.store(true, Relaxed);
    Err(format!("{name} cannot be held within {} GB: it takes {:.1} GB, and {:.1} to work in", gb(n), taken as f64 / GB, work as f64 / GB))
}

/// `--fit-gb <N | auto>` or FERRIC_FIT_GB.
pub(crate) fn set(v: &str) -> Result<(), String> {
    let n = match v.trim() {
        "auto" => {
            let (free, all) = bound::memory().ok_or("--fit-gb auto: this system does not say how much memory is available; give a number")?;
            let keep = bound::for_others(all);
            let n = free.saturating_sub(keep);
            eprintln!("ferric-serve: --fit-gb auto: {:.1} GB of {:.0} are available, {:.1} are left to others: N = {:.1}",
                      free as f64 / GB, all as f64 / GB, keep as f64 / GB, n as f64 / GB);
            n.max(1)
        }
        s => match s.parse::<f64>() {
            Ok(g) if g > 0.0 && g.is_finite() => (g * GB) as u64,
            _ => return Err(format!("--fit-gb {s:?}: expected a number of GB, or auto")),
        },
    };
    BOUND.store(n, Relaxed);
    bound::ask(n);
    ferric_llama::qwen35::set_file_weights("on");
    Ok(())
}

/// How a model is to be run within the bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Plan {
    /// The context served, and how many sequences run at once.
    pub context: usize,
    pub sequences: usize,
    /// How many finished sequences are kept for the next prompt that begins like them.
    pub kept: usize,
    /// The most prompt tokens fed in one pass, and in one that computes every token's logits.
    pub rows: usize,
    pub logit_rows: usize,
    /// Bytes: the most weights held, all the weights there are, working memory.
    held: u64,
    weights: u64,
    work: u64,
    /// And what everything else takes once the model runs, sequences aside.
    fixed: u64,
}

/// What is known about a model before it is loaded.
struct Facts<'a> {
    need: Need,
    /// Why weights are copied into memory, where it is not the loader's doing.
    copies: Option<String>,
    /// Bytes charged for before the model, the picture tower included.
    before: u64,
    n_vocab: usize,
    d: usize,
    /// The model's context, or less where `--ctx-size` asks for less.
    wanted: usize,
    /// Its passes work in buffers made when it was loaded, which `need` counts.
    own_work: bool,
    state: &'a dyn Fn(usize) -> u64,
}

/// `Err`: why it cannot be done within `total` bytes, and how many it would take.
fn decide(f: &Facts, total: u64, asked: Option<usize>, most: usize) -> Result<Plan, (String, u64)> {
    // What can be given out: `bound` leaves the rest alone.
    let n = total.saturating_sub(margin(total));
    let fixed = f.before + stays(&f.need, f.n_vocab);
    // A multiply needs its whole matrix; an eighth of the room is left for what is on its way out.
    let least_weights = f.need.filed.min((f.need.largest_filed / 7 * 8).max(128 * MB));
    let shortest = f.wanted.min(SHORTEST);
    // Copying a weight into place has it in memory twice for a moment.
    let least = fixed + (WORK.0.max(f.need.largest_copied.min(f.need.copied)) + least_weights + (f.state)(shortest)).max(2 * f.need.largest_copied);
    if least > n {
        let all = |b: u64| format!("{:.1} GB", b as f64 / GB);
        let copied = all(f.need.copied);
        let why = match &f.copies {
            Some(why) => format!("{why}, so all {copied} of its weights would be in memory"),
            None if f.need.copied > f.need.weights() / 4 =>
                format!("its loader still packs {copied} of its {} of weights into memory instead of reading them from the file", all(f.need.weights())),
            None => format!("the runtime, {}{} and a context of {shortest} tokens take more than that",
                            if f.need.copied > GB as u64 / 10 { format!("the {copied} of weights its loader packs, ") } else { String::new() },
                            if f.need.filed > 0 && f.need.filed == f.need.filed_experts { "the experts of one token" } else { "one matrix at a time" }),
        };
        // The total that leaves this much once its own margin is taken: a 64th of it and something fixed.
        return Err((why, (least + margin(0)).div_ceil(63) * 64));
    }
    let pass = (n / 12).clamp(WORK.0, WORK.1).min(n - least + WORK.0);
    let work = if f.own_work { WORK.0 } else { pass };
    let state = (n - fixed - work).saturating_sub(least_weights);
    // The longest context `seqs` sequences can all reach.
    let longest = |seqs: usize| longest(f.wanted, state / seqs as u64, f.state);
    let mut seqs = asked.unwrap_or(1).max(1);
    while seqs > 1 && longest(seqs) < shortest { seqs -= 1; }
    let context = longest(seqs).max(shortest);
    let room = (state / (f.state)(context).max(1)).min(64) as usize;
    let sequences = seqs.max(room.min(asked.unwrap_or(most)));
    Ok(Plan {
        context, sequences, kept: room.saturating_sub(sequences).min(8),
        // A row's widest tensors are the feed-forward's, some twelve times the model's width, and its logits.
        rows: ((pass / 4) as usize / (4 * 12 * f.d.max(1))).clamp(32, 512),
        logit_rows: ((pass / 4) as usize / (4 * f.n_vocab.max(1))).clamp(16, 512),
        held: f.need.copied + f.need.filed.min(n - fixed - work), weights: f.need.weights(), work, fixed,
    })
}

/// Look at the model at `path`, decide how it can be run within the bound, and set the bound. `Ok(None)`:
/// there is none. `asked`: how many sequences at once the command line asks for; `most`: the default.
pub(crate) fn plan(ctx: &Arc<ferric_core::Context>, path: &str, name: &str, asked: Option<usize>, most: usize) -> Result<Option<Plan>, String> {
    let n = BOUND.load(Relaxed);
    if n == 0 { return Ok(None); }
    ferric_tensor::filew::watch(ctx);
    let before = ferric_tensor::filew::footprint().unwrap_or(0);
    let refuse = |(why, least): (String, u64)| {
        REFUSED.store(true, Relaxed);
        format!("{name} cannot be held within {} GB: {why}; it needs about {} GB", gb(n), (least as f64 / GB * 10.0).ceil() / 10.0)
    };
    if std::path::Path::new(path).is_dir() {
        // A vision checkpoint is loaded whole, from safetensors; what a sequence takes is known once it is.
        let bytes = crate::models::model_bytes(std::path::Path::new(path));
        let need = Need { copied: bytes, largest_copied: 0, ..Need::default() };
        let f = Facts { need, copies: Some("a checkpoint directory is loaded whole".into()), before, n_vocab: 160_000, d: 4096, wanted: SHORTEST, own_work: false, state: &|_| 256 * MB };
        let p = decide(&f, n, asked, most).map_err(refuse)?;
        begin(ctx, n, &p);
        return Ok(None);
    }
    let g = GgufFile::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let (arch, runtime) = crate::runtime_of(&g, path)?;
    // `on`: the weights stay in the file; `off`: none do; `experts`: a mixture's experts do.
    let run = |file: &str| -> Result<(Model, Need), String> {
        ferric_llama::qwen35::set_file_weights(file);
        let r = survey(&g, |dry| Model::build(runtime, ctx, dry));
        ferric_llama::qwen35::set_file_weights("on");
        r
    };
    let of_qwen4 = |m: &Model| if let Model::Qwen4(m) = m { Some(m.held()) } else { None };
    let trained = crate::trained_context(&g, &arch);
    let words = crate::vision::image_words(&g);
    let weigh = |model: &Model, need: Need, copies: Option<String>| -> Result<Result<Plan, (String, u64)>, String> {
        let (tower, made) = ferric_tensor::survey::survey(|| crate::vision::projector(ctx, model, &words));
        tower.map_err(|e| format!("load the projector: {e}"))?;
        Ok(decide(&Facts { need, copies, before: before + made.copied, n_vocab: model.n_vocab(), d: model.n_embd(), wanted: crate::ctx_cap(trained),
                           // A picture tower's passes do not.
                           own_work: made.copied == 0 && of_qwen4(model).is_some_and(|h| matches!(h, Held::Whole | Held::Experts)),
                           state: &|n| model.state_bytes(n) }, n, asked, most))
    };
    // Asked for below where it is needed; another model may have been loaded with it.
    ferric_llama::inkling2::leave_experts_in_file(false);
    hold(None);
    let (mut model, mut need) = run("on")?;
    let (mut copies, mut mode) = (None, "on");
    // Qwen4's loader has decided for itself (`Qwen4Exp::choose`), and copies its experts where it must.
    if !in_place(ctx, &g) && of_qwen4(&model) != Some(Held::Experts) {
        // This machine would copy every weight it is told to read from the file, so it had better pack them.
        if need.filed > 0 { (model, need) = run("off")?; }
        copies = Some(format!("{:?} on this machine copies weights and cannot read them from the file in place", ctx.backend));
    }
    let mut p = weigh(&model, need, copies.clone())?;
    if copies.is_none() && let Some(first) = of_qwen4(&model) {
        // With its picture tower beside it, it may not fit after all.
        // And with its experts copied it may have room for a shorter conversation than somebody asked for by name; left in the
        // file it is slower and has more.
        let named = std::env::var_os("FERRIC_CTX_SIZE").is_some() && first == Held::Experts && in_place(ctx, &g);
        for held in [Held::Experts, Held::File].into_iter().skip_while(|_| first == Held::File || first == Held::Host).filter(|h| *h != first) {
            if p.as_ref().is_ok_and(|p| !named || p.context >= crate::ctx_cap(trained)) { break; }
            hold(Some(held));
            (model, need) = run("on")?;
            p = weigh(&model, need, None)?;
        }
    }
    if p.is_err() && copies.is_none() && matches!(model, Model::Inkling2(..)) {
        // Its experts are twice as fast packed, so they stay in the file only where they must.
        ferric_llama::inkling2::leave_experts_in_file(true);
        (model, need) = run("on")?;
        p = weigh(&model, need, None)?;
    }
    if let (Err((why, _)), Some(_)) = (&mut p, &copies) {
        // All of it does not fit. A mixture's experts can still be copied as they are picked, where the system says
        // what the process and its device buffers take: a bound that cannot be looked at is none.
        let (m, some) = run("experts")?;
        if some.filed_experts == 0 {
            let mixture = matches!(g.metadata().get(&format!("{arch}.expert_count")), Some(ferric_gguf::Meta::U(n)) if *n > 1);
            why.push_str(if mixture { ", since its runtime here takes a mixture's experts together" } else { ", since a dense model needs every one of them for every token" });
        } else if ferric_tensor::filew::footprint().is_none() {
            why.push_str(", since this system does not say what a process and its device buffers take");
        } else {
            (model, need, mode) = (m, some, "experts");
            p = weigh(&model, need, None)?;
        }
    }
    let p = p.map_err(refuse)?;
    ferric_llama::qwen35::set_file_weights(if need.filed == 0 { "off" } else { mode });
    hold(of_qwen4(&model));
    begin(ctx, n, &p);
    drop(model);
    // A mixture leaves most of its weights alone; a dense model wants every one of them for every token.
    let rest = if need.filed_experts == 0 && p.held < p.weights { format!(", the other {:.1} read again for every token", (p.weights - p.held) as f64 / GB) } else { String::new() };
    eprintln!("ferric-serve: holding at most {:.1} of {:.1} GB of weights{rest}; context {}{}, {} (--fit-gb {})",
              p.held as f64 / GB, p.weights as f64 / GB, p.context,
              if p.context < trained { format!(" of the model's {trained}") } else { String::new() },
              match p.sequences { 1 => "one request at a time".to_string(), k => format!("up to {k} requests at once") }, gb(n));
    if std::env::var_os("FERRIC_FILE_STATS").is_some() { eprintln!("ferric-serve: {need:?}; {p:?}"); }
    Ok(Some(p))
}

/// Whether this machine reads the model file's pages where they lie.
fn in_place(ctx: &Arc<ferric_core::Context>, g: &GgufFile) -> bool {
    g.tensors.first().and_then(|t| g.tensor_file_range(&t.name))
        .and_then(|(p, _, _)| ferric_tensor::filew::FileMap::open(p).ok())
        .is_some_and(|m| ferric_tensor::filew::adopts(ctx, &m))
}

/// [`Plan::rows`] and [`Plan::logit_rows`] of the model loaded last; no limit without a bound.
static ROWS: [AtomicUsize; 2] = [const { AtomicUsize::new(usize::MAX) }; 2];
pub(crate) fn rows() -> usize { ROWS[0].load(Relaxed) }
pub(crate) fn logit_rows() -> usize { ROWS[1].load(Relaxed) }
/// Between two passes of a long prompt: see what the sequence has grown to before the next.
pub(crate) fn between_passes() { if let Some(c) = CTX.get() { bound::settle(c); } }
static CTX: std::sync::OnceLock<Arc<ferric_core::Context>> = std::sync::OnceLock::new();

fn begin(ctx: &Arc<ferric_core::Context>, n: u64, p: &Plan) {
    let _ = CTX.set(ctx.clone()); // the server has one
    bound::set(Some(bound::Bound { total: n, work: p.work, settled: p.fixed }));
    ROWS[0].store(p.rows, Relaxed);
    ROWS[1].store(p.logit_rows, Relaxed);
}

/// The context a model that has been loaded whole can serve beside what is already charged for: `wanted`,
/// or less.
pub(crate) fn context_beside(wanted: usize, state: impl Fn(usize) -> u64) -> usize {
    if !on() { return wanted; }
    let room = BOUND.load(Relaxed).saturating_sub(ferric_tensor::filew::footprint().unwrap_or(0) + RUNTIME + WORK.0);
    let n = longest(wanted, room, state).max(1);
    if n < wanted { eprintln!("ferric-serve: context {n} of the model's {wanted} (--fit-gb)"); }
    n
}

/// The most tokens up to `wanted` whose state takes no more than `room` bytes.
fn longest(wanted: usize, room: u64, state: impl Fn(usize) -> u64) -> usize {
    if state(wanted) <= room { return wanted; }
    let (mut lo, mut hi) = (0, wanted);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if state(mid) <= room { lo = mid } else { hi = mid }
    }
    if lo > 512 { lo / 256 * 256 } else { lo }
}

/// What this process is charged for and holds, for `/metrics`.
pub(crate) fn metrics() -> String {
    let Some(now) = ferric_tensor::filew::footprint() else { return String::new() };
    let gauge = |name: &str, help: &str, v: u64| format!("# HELP {name} {help}\n# TYPE {name} gauge\n{name} {v}\n");
    gauge("ferric_memory_charged_bytes", "What the system charges this process for (weights read from the model file are not in it).", now)
        + &gauge("ferric_weights_held_bytes", "Weights of the model file held as device buffers.", ferric_tensor::filew::held().0)
        + &gauge("ferric_memory_peak_bytes", "The most those two came to together so far.", bound::peak())
        + &if on() { gauge("ferric_memory_bound_bytes", "What they are kept within (--fit-gb).", BOUND.load(Relaxed)) } else { String::new() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_model_that_takes_more_than_the_limit_is_refused() {
        assert!(whole("m", 2 << 30, Some(1 << 30), 1 << 29).is_ok());
        assert!(whole("m", 2 << 30, None, 1 << 29).is_ok(), "nothing to look at");
        assert!(!refused());
        assert!(whole("m", 2 << 30, Some(7 << 28), 1 << 29).unwrap_err().contains("within 2 GB: it takes 1.8 GB, and 0.5 to work in"));
        assert!(refused());
        REFUSED.store(false, Relaxed);
    }

    const G: u64 = 1 << 30;
    /// 50 KB a token, and something that does not grow.
    fn state(n: usize) -> u64 { 20 * MB + 50_000 * n as u64 }
    /// About Qwen4-35B-A3B: 21.6 GB of weights, nearly all of it left in the file.
    fn mixture() -> Facts<'static> {
        Facts { need: Need { copied: 90 * MB, filed: 21 * G + G / 2, filed_experts: 19 * G, largest_filed: 520 * MB, largest_copied: 2 * MB, driver: 0 },
                copies: None, before: 60 * MB, n_vocab: 248_320, d: 2048, wanted: 1 << 20, own_work: false, state: &state }
    }

    /// Whatever is decided adds up to no more than N: what is there anyway, working memory, every sequence at
    /// the end of its context and the largest matrix.
    #[test]
    fn a_plan_adds_up_to_n_at_most() {
        // The runtime alone takes a gigabyte off macOS.
        for gb in [if RUNTIME < 512 * MB { 2 } else { 3 }, 4, 8, 16, 24, 64, 200] {
            for asked in [None, Some(1), Some(4)] {
                let f = mixture();
                let p = decide(&f, gb * G, asked, 8).unwrap_or_else(|e| panic!("{gb} GB: {e:?}"));
                let states = (p.sequences + p.kept) as u64 * state(p.context);
                assert!(p.fixed + p.work + states + 520 * MB <= gb * G, "{gb} GB, {asked:?}: {p:?}");
                assert!(p.context >= SHORTEST && p.context <= f.wanted && p.sequences >= 1 && p.sequences <= asked.unwrap_or(8), "{gb} GB, {asked:?}: {p:?}");
                assert!(p.held <= p.weights && p.fixed + p.work + p.held <= gb * G + f.need.copied, "{gb} GB: {p:?}");
            }
        }
    }

    /// One sequence gets the long context; more at once are asked for by name, or run where all of them fit.
    #[test]
    fn the_context_goes_before_the_number_of_requests() {
        let one = decide(&mixture(), 8 * G, None, 8).expect("8 GB");
        assert_eq!(one.sequences, 1);
        let four = decide(&mixture(), 8 * G, Some(4), 8).expect("8 GB, four at once");
        assert_eq!(four.sequences, 4);
        assert!(four.context < one.context / 3, "{} against {}", four.context, one.context);
        let short = decide(&Facts { wanted: 4096, ..mixture() }, 8 * G, None, 8).expect("8 GB, --ctx-size 4096");
        assert_eq!((short.context, short.sequences), (4096, 8));
        let roomy = decide(&mixture(), 200 * G, None, 2).expect("room for all of it");
        assert_eq!((roomy.context, roomy.sequences, roomy.held), (1 << 20, 2, roomy.weights));
    }

    /// Each reason a model cannot be held within N, and that what it is said to need would do.
    #[test]
    fn what_cannot_be_held_is_refused_with_the_reason_and_the_size() {
        let packed = Need { copied: 15 * G, largest_copied: 300 * MB, ..Need::default() };
        let cases = [
            (Facts { need: packed, ..mixture() }, "still packs 15.0 GB of its 15.0 GB"),
            (Facts { need: packed, copies: Some("Vulkan on this machine copies weights".into()), ..mixture() }, "Vulkan on this machine copies weights, so all 15.0 GB"),
            (Facts { before: 9 * G, ..mixture() }, "one matrix at a time"),
        ];
        for (f, words) in cases {
            let (why, least) = decide(&f, 8 * G, None, 8).expect_err(words);
            assert!(why.contains(words), "{why}");
            assert!(least > 8 * G);
            assert!(decide(&f, least - 4096, None, 8).is_err());
            decide(&f, least, None, 8).unwrap_or_else(|e| panic!("said to need {least} and refused at that: {e:?}"));
        }
    }

    #[test]
    fn the_longest_context_is_found_to_the_token_when_short_and_by_256s_after() {
        let per = |n: usize| 100 * n as u64;
        assert_eq!(longest(1000, 100_000, per), 1000);
        assert_eq!(longest(1000, 49_950, per), 499);
        assert_eq!(longest(1_000_000, 1_000_000, per), 9984);
        assert_eq!(longest(1000, 50, per), 0);
    }

    #[test]
    fn a_bound_is_a_number_of_gb_or_auto() {
        for bad in ["", "-3", "0", "lots", "nan"] { assert!(set(bad).is_err(), "{bad:?}"); }
        assert!(!on(), "what was refused sets nothing");
    }
}
