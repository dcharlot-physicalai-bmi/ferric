//! A folder of the published form with small made-up weights, run on whatever device there is, against the published
//! arithmetic said once more in f64; and the rules that need no device, against numbers from `caramel.py`.
use super::*;
use serde_json::json;
use std::io::Write;

const W: usize = 128;
const FF: usize = 192;
const SMALL: usize = 64;
const SMALL_FF: usize = 128;
const LEVELS: usize = 64;
const DH: usize = 128;
const HEADS: usize = 2;
const VOICES: [(&str, usize); 2] = [("deep", 3), ("high", 5)];
const RATES: [usize; 2] = [2, 3];

/// What the folder holds, as numbers.
struct Plain { w: HashMap<String, Vec<f64>>, stretch: Vec<f64> }

struct Made { dir: std::path::PathBuf, plain: Plain }
impl Drop for Made { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.dir); } }

fn made(name: &str) -> Made {
    let dir = std::env::temp_dir().join(format!("ferric-caramel2-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tokens = text::tests::small();
    let vocab = tokens["model"]["vocab"].as_object().unwrap().len();
    let stretch: Vec<f64> = (0..DH / 2).map(|i| (1.0 + 0.3 * i as f64) as f32 as f64).collect();
    let small = json!({"hidden_size": SMALL, "intermediate_size": SMALL_FF, "num_layers": 2, "num_heads": HEADS, "head_dim": DH});
    let config = json!({"model": MODEL, "sample_rate": 48000, "patch_size": 4, "feat_dim": 64, "max_length": 256, "fsq_dim": LEVELS, "fsq_scale": 9, "encoder": small, "flow": small, "vocoder_rates": RATES,
        "backbone": {"vocab_size": vocab, "hidden_size": W, "intermediate_size": FF, "num_layers": 2, "num_heads": HEADS, "num_kv_heads": 1, "head_dim": DH, "rms_eps": 1e-5, "rope_theta": 10000, "max_pos": 256,
                     "rope_orig_max_pos": 256, "rope_short_factor": stretch, "residual_layers": 1, "residual_no_rope": true}});
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    std::fs::write(dir.join("tokenizer.json"), tokens.to_string()).unwrap();

    let (mut seed, mut head, mut body, mut w) = (7u32, serde_json::Map::new(), Vec::new(), HashMap::new());
    // Around `middle`, as far as `by` either side; half precision for the matrices the file gives in it.
    let mut put = |name: String, shape: &[usize], half: bool, middle: f32, by: f32| {
        let v: Vec<f32> = (0..shape.iter().product()).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = middle + by * ((seed >> 8) as f32 / (1u32 << 23) as f32 - 1.0);
            if half { f32::from_bits(v.to_bits() & 0xffff_0000) } else { v }
        }).collect();
        let at = body.len();
        for v in &v { let b = v.to_le_bytes(); body.extend_from_slice(if half { &b[2..] } else { &b }); }
        head.insert(name.clone(), json!({"dtype": if half { "BF16" } else { "F32" }, "shape": shape, "data_offsets": [at, body.len()]}));
        w.insert(name, v.iter().map(|v| *v as f64).collect::<Vec<f64>>());
    };
    let q = HEADS * DH;
    for (at, layers, w, ff) in [("base_lm", 2, W, FF), ("residual_lm", 1, W, FF), ("feat_encoder.encoder", 2, SMALL, SMALL_FF), ("feat_decoder.estimator.decoder", 2, SMALL, SMALL_FF)] {
        for i in 0..layers {
            for n in ["input_layernorm", "post_attention_layernorm"] { put(format!("{at}.layers.{i}.{n}.weight"), &[w], true, 1.0, 0.4); }
            for (n, rows, cols) in [("self_attn.q", q, w), ("self_attn.k", DH, w), ("self_attn.v", DH, w), ("self_attn.o", w, q), ("mlp.gate", ff, w), ("mlp.up", ff, w), ("mlp.down", w, ff)] {
                put(format!("{at}.layers.{i}.{n}_proj.weight"), &[rows, cols], true, 0.0, 2.0 / (cols as f32).sqrt());
            }
        }
        put(format!("{at}.norm.weight"), &[w], true, 1.0, 0.4);
    }
    put("base_lm.embed_tokens.weight".into(), &[vocab, W], true, 0.0, 1.0);
    put("feat_encoder.special_token".into(), &[1, 1, 1, SMALL], true, 0.0, 1.0);
    let e = "feat_decoder.estimator";
    for (n, rows, cols) in [(format!("{e}.in_proj"), SMALL, 64), (format!("{e}.cond_proj"), SMALL, 64), (format!("{e}.out_proj"), 64, SMALL), (format!("{e}.time_mlp.linear_1"), SMALL, SMALL),
                            (format!("{e}.time_mlp.linear_2"), SMALL, SMALL), (format!("{e}.delta_time_mlp.linear_1"), SMALL, SMALL), (format!("{e}.delta_time_mlp.linear_2"), SMALL, SMALL),
                            ("feat_encoder.in_proj".into(), SMALL, 64), ("enc_to_lm_proj".into(), W, SMALL), ("lm_to_dit_proj".into(), SMALL, W), ("res_to_dit_proj".into(), SMALL, W),
                            ("fusion_concat_proj".into(), W, 2 * W), ("fsq_layer.in_proj".into(), LEVELS, W), ("fsq_layer.out_proj".into(), W, LEVELS), ("stop_proj".into(), W, W)] {
        put(format!("{n}.weight"), &[rows, cols], true, 0.0, 2.0 / (cols as f32).sqrt());
        put(format!("{n}.bias"), &[rows], true, 0.0, 0.2);
    }
    put("stop_head.weight".into(), &[2, W], true, 0.0, 0.2);
    for (v, rows) in VOICES {
        for (n, layers) in [("bk", 2), ("bv", 2), ("rk", 1), ("rv", 1)] { put(format!("{v}.{n}"), &[layers, 1, 1, rows, DH], true, 0.0, 1.0); }
        put(format!("{v}.vec"), &[64], false, 0.0, 1.0);
    }
    let mut c = 16;
    put("in0.w".into(), &[64, 7, 1], false, 0.0, 0.4);
    put("in0.b".into(), &[64], false, 0.0, 0.1);
    put("in1.w".into(), &[c, 1, 64], false, 0.0, 0.2);
    put("in1.b".into(), &[c], false, 0.0, 0.1);
    for (i, s) in RATES.into_iter().enumerate() {
        let o = c / 2;
        for (n, middle) in [("sr_scale", 1.0), ("sr_bias", 0.0), ("up_a", 0.9)] { put(format!("b{i}.{n}"), &[1, 1, c], false, middle, 0.5); }
        put(format!("b{i}.up_w"), &[o, 2 * s, c], false, 0.0, 0.4);
        put(format!("b{i}.up_b"), &[o], false, 0.0, 0.1);
        for j in 0..3 {
            for n in ["a0", "a2"] { put(format!("b{i}.r{j}.{n}"), &[1, 1, o], false, 0.9, 0.5); }
            put(format!("b{i}.r{j}.w1"), &[o, 7, 1], false, 0.0, 0.4);
            put(format!("b{i}.r{j}.w3"), &[o, 1, o], false, 0.0, 0.4);
            for n in ["b1", "b3"] { put(format!("b{i}.r{j}.{n}"), &[o], false, 0.0, 0.1); }
        }
        c = o;
    }
    put("out.a".into(), &[1, 1, c], false, 0.9, 0.5);
    put("out.w".into(), &[1, 7, c], false, 0.0, 0.2);
    put("out.b".into(), &[1], false, 0.0, 0.1);
    let mut head = Value::Object(head).to_string().into_bytes();
    head.resize(head.len().next_multiple_of(8), b' ');
    let mut f = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    for b in [&(head.len() as u64).to_le_bytes()[..], &head, &body] { f.write_all(b).unwrap(); }
    Made { dir, plain: Plain { w, stretch } }
}

fn silu(v: f64) -> f64 { v / (1.0 + (-v).exp()) }
type Kept = Vec<[Vec<f64>; 2]>;
impl Plain {
    fn times(&self, name: &str, x: &[f64]) -> Vec<f64> {
        let (w, b) = (&self.w[&format!("{name}.weight")], self.w.get(&format!("{name}.bias")));
        let cols = if name == "stop_head" { W } else { w.len() / b.map_or_else(|| self.rows(name), |b| b.len()) };
        x.chunks(cols).flat_map(|r| w.chunks(cols).enumerate().map(move |(i, w)| b.map_or(0.0, |b| b[i]) + r.iter().zip(w).map(|(a, b)| a * b).sum::<f64>())).collect()
    }
    fn rows(&self, name: &str) -> usize {
        let small = name.starts_with("feat_");
        match name.rsplit('.').next().unwrap() { "q_proj" => HEADS * DH, "k_proj" | "v_proj" => DH, "gate_proj" | "up_proj" => if small { SMALL_FF } else { FF }, _ => if small { SMALL } else { W } }
    }
    fn norm(&self, name: &str, x: &[f64]) -> Vec<f64> {
        let w = &self.w[&format!("{name}.weight")];
        x.chunks(w.len()).flat_map(|r| { let by = (r.iter().map(|v| v * v).sum::<f64>() / w.len() as f64 + 1e-5).sqrt(); r.iter().zip(w).map(move |(v, w)| v / by * w) }).collect()
    }
    fn turn(&self, v: &mut [f64], place: usize) {
        for i in 0..DH / 2 {
            let (s, c) = (place as f64 / self.stretch[i] * 10000f64.powf(-2.0 * i as f64 / DH as f64)).sin_cos();
            let (a, b) = (v[i], v[i + DH / 2]);
            (v[i], v[i + DH / 2]) = (a * c - b * s, b * c + a * s);
        }
    }
    /// The blocks over `x`, which come behind what `kept` holds and are added to it. `whole`: every row sees all of them.
    fn blocks(&self, at: &str, mut x: Vec<f64>, kept: &mut Kept, whole: bool, turned: bool) -> Vec<f64> {
        for (i, kept) in kept.iter_mut().enumerate() {
            let at = format!("{at}.layers.{i}");
            let y = self.norm(&format!("{at}.input_layernorm"), &x);
            let [mut q, mut k, v] = ["q", "k", "v"].map(|n| self.times(&format!("{at}.self_attn.{n}_proj"), &y));
            let behind = kept[0].len() / DH;
            if turned {
                for (r, k) in k.chunks_mut(DH).enumerate() { self.turn(k, behind + r); }
                for (r, q) in q.chunks_mut(DH).enumerate() { self.turn(q, behind + r / HEADS); }
            }
            kept[0].extend(k);
            kept[1].extend(v);
            let seen: Vec<f64> = q.chunks(DH).enumerate().flat_map(|(r, q)| {
                let n = if whole { kept[0].len() / DH } else { behind + r / HEADS + 1 };
                let score: Vec<f64> = kept[0].chunks(DH).take(n).map(|k| q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / (DH as f64).sqrt()).collect();
                let most = score.iter().fold(f64::MIN, |m, v| m.max(*v));
                let e: Vec<f64> = score.iter().map(|s| (s - most).exp()).collect();
                let all: f64 = e.iter().sum();
                (0..DH).map(|c| e.iter().zip(kept[1].chunks(DH)).map(|(e, v)| e * v[c]).sum::<f64>() / all).collect::<Vec<_>>()
            }).collect();
            for (x, y) in x.iter_mut().zip(self.times(&format!("{at}.self_attn.o_proj"), &seen)) { *x += y; }
            let y = self.norm(&format!("{at}.post_attention_layernorm"), &x);
            let inner: Vec<f64> = self.times(&format!("{at}.mlp.gate_proj"), &y).iter().zip(self.times(&format!("{at}.mlp.up_proj"), &y)).map(|(g, u)| silu(*g) * u).collect();
            for (x, y) in x.iter_mut().zip(self.times(&format!("{at}.mlp.down_proj"), &inner)) { *x += y; }
        }
        self.norm(&format!("{at}.norm"), &x)
    }
    fn within(&self, at: &str, x: Vec<f64>) -> Vec<f64> { self.blocks(at, x, &mut vec![Default::default(); 2], true, true) }
    fn time(&self, name: &str, t: f64) -> Vec<f64> {
        let half = SMALL / 2;
        let at: Vec<f64> = (0..half).map(|i| 1000.0 * t * (-(10000f64.ln()) * i as f64 / (half - 1) as f64).exp()).collect();
        let x: Vec<f64> = at.iter().map(|a| a.sin()).chain(at.iter().map(|a| a.cos())).collect();
        self.times(&format!("{name}.linear_2"), &self.times(&format!("{name}.linear_1"), &x).into_iter().map(silu).collect::<Vec<_>>())
    }

    /// `trace` as it should come out for these ids and this noise.
    fn trace(&self, ids: &[u32], voice: &str, steps: usize, noise: &[f32]) -> [(&'static str, Vec<f64>); 9] {
        let e = "feat_decoder.estimator";
        let keep = |k: &str, v: &str, layers: usize| -> Kept { (0..layers).map(|l| [k, v].map(|n| { let v = &self.w[&format!("{voice}.{n}")]; let one = v.len() / layers; v[l * one..][..one].to_vec() })).collect() };
        let (mut base, mut after) = (keep("bk", "bv", 2), keep("rk", "rv", 1));
        let embed = &self.w["base_lm.embed_tokens.weight"];
        let text = self.blocks("base_lm", ids.iter().flat_map(|i| embed[*i as usize * W..][..W].to_vec()).collect(), &mut base, false, true);
        let fuse = |a: &[f64], b: &[f64]| self.times("fusion_concat_proj", &a.chunks(W).zip(b.chunks(W)).flat_map(|(a, b)| [a, b].concat()).collect::<Vec<_>>());
        let text_res = self.blocks("residual_lm", fuse(&text, &vec![0.0; text.len()]), &mut after, false, false);
        let (t, first, guide) = pace(steps);
        let still = self.time(&format!("{e}.delta_time_mlp"), 0.0);
        let times: Vec<Vec<f64>> = t[..steps].iter().map(|t| self.time(&format!("{e}.time_mlp"), *t as f64).iter().zip(&still).map(|(a, b)| a + b).collect()).collect();
        let (mut lm, mut res, mut before) = (text[text.len() - W..].to_vec(), text_res[text_res.len() - W..].to_vec(), vec![0.0; 256]);
        let mut out = [("lm", vec![]), ("res", vec![]), ("stop", vec![]), ("vel", vec![]), ("patch", vec![]), ("heard", vec![])];
        for (i, noise) in noise.chunks(256).enumerate() {
            out[0].1.extend(&lm);
            out[1].1.extend(&res);
            let stop = self.times("stop_head", &self.times("stop_proj", &lm).into_iter().map(silu).collect::<Vec<_>>());
            // What the text alone says of an end is not asked for.
            out[2].1.extend(if i == 0 { vec![0.0; 2] } else { stop });
            let (a, b, cond) = (self.times("lm_to_dit_proj", &lm), self.times("res_to_dit_proj", &res), self.times(&format!("{e}.cond_proj"), &before));
            let mut x: Vec<f64> = noise.iter().map(|v| *v as f64).collect();
            for j in first..steps {
                let lifted = self.times(&format!("{e}.in_proj"), &x);
                let velocity = |told: f64| -> Vec<f64> {
                    let rows = [a.iter().chain(&b).map(|v| v * told).collect(), times[j].clone(), cond.clone(), lifted.clone()].concat();
                    self.times(&format!("{e}.out_proj"), &self.within(&format!("{e}.decoder"), rows)[7 * SMALL..])
                };
                let (p, n) = (velocity(1.0), velocity(0.0));
                let along = p.iter().zip(&n).map(|(p, n)| p * n).sum::<f64>() / (n.iter().map(|n| n * n).sum::<f64>() + 1e-8);
                for i in 0..256 { let base = n[i] * along; x[i] -= (t[j] - t[j + 1]) as f64 * (base + guide[j] as f64 * (p[i] - base)); }
                out[3].1.extend(p);
                out[3].1.extend(n);
            }
            let read = self.within("feat_encoder.encoder", [&self.w["feat_encoder.special_token"][..], &self.times("feat_encoder.in_proj", &x)].concat());
            let heard = self.times("enc_to_lm_proj", &read[..SMALL]);
            let stands = self.blocks("base_lm", heard.clone(), &mut base, false, true);
            lm = self.times("fsq_layer.out_proj", &self.times("fsq_layer.in_proj", &stands).iter().map(|v| (v.tanh() * 9.0).round_ties_even() / 9.0).collect::<Vec<_>>());
            res = self.blocks("residual_lm", fuse(&lm, &heard), &mut after, false, false);
            out[4].1.extend(&x);
            out[5].1.extend(&heard);
            before = x;
        }
        let wave = vocoder::plainly(&|n| self.w[n].clone(), &RATES, &out[4].1);
        let [a, b, c, d, e, f] = out;
        [("text", text), ("text_res", text_res), a, b, c, d, e, f, ("wave", wave)]
    }
}

fn close(what: &str, got: &[f32], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}");
    let size = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let off = got.iter().zip(want).map(|(g, w)| (*g as f64 - w).abs()).fold(0f64, f64::max);
    assert!(size > 0.0 && off < 3e-5 * size, "{what}: off by {off:.2e} of {size:.2e}");
}

fn ctx() -> Option<Arc<Context>> { pollster::block_on(Context::new()).ok().map(Arc::new) }

#[test]
fn every_stage_is_the_published_arithmetic() {
    let Some(ctx) = ctx() else { return };
    let made = made("stages");
    let m = Caramel2::open(&ctx, &made.dir).unwrap();
    assert_eq!(m.voices(), ["deep", "high"]);
    let noise = mlx_random::normal(mlx_random::key(3), 5 * 256);
    for (voice, text, steps) in [("deep", "ab c", 4), ("high", "abc a", 2)] {
        let ids = m.read(text).unwrap();
        let want = made.plain.trace(&ids, voice, steps, &noise);
        let given: Vec<f32> = want.iter().find(|w| w.0 == "patch").unwrap().1.iter().map(|v| *v as f32).collect();
        let ask = Ask { text, voice, tone: "normal", seed: 1, steps, best_of: 1 };
        let t = m.trace(&ask, Some((&noise, &given))).unwrap();
        for ((name, want), got) in want.iter().zip([&t.text, &t.text_res, &t.lm, &t.res, &t.stop, &t.vel, &t.patch, &t.heard, &t.wave]) { close(&format!("{voice}, {name}"), got, want); }
        close("in pieces", &t.stream, &t.wave.iter().map(|v| *v as f64).collect::<Vec<_>>());
    }
}

#[test]
fn takes_made_together_are_the_takes_made_alone() {
    let Some(ctx) = ctx() else { return };
    let made = made("takes");
    let m = Caramel2::open(&ctx, &made.dir).unwrap();
    let ask = |seed, best_of| Ask { text: "ab c", voice: "high", tone: "normal", seed, steps: 3, best_of };
    let many = m.say(&ask(40, 3)).unwrap();
    let alone = m.trace(&ask(40 + many.take as u64, 1), None).unwrap();
    let n = many.sound.len();
    assert!(n > 0 && n <= alone.master.len());
    // The others may have ended this one early.
    if n == alone.master.len() { close("the take that was kept", &many.sound, &alone.master.iter().map(|v| *v as f64).collect::<Vec<_>>()); }
    let mut live = Vec::new();
    let ended = m.stream(&ask(40, 1), &mut |s| { live.extend_from_slice(s); true }).unwrap();
    let alone = m.trace(&ask(40, 1), None).unwrap();
    assert_eq!(ended, alone.ended);
    close("live", &live, &alone.wave.iter().map(|v| *v as f64).collect::<Vec<_>>());
    let mut parts = 0;
    m.stream(&ask(40, 1), &mut |_| { parts += 1; false }).unwrap();
    assert_eq!(parts, 1, "nobody listens any more");
}

#[test]
fn what_it_cannot_do_it_says() {
    let Some(ctx) = ctx() else { return };
    let made = made("words");
    let m = Caramel2::open(&ctx, &made.dir).unwrap();
    let ask = Ask { text: "ab", voice: "high", tone: "normal", seed: 1, steps: 2, best_of: 1 };
    let long = "c a ".repeat(200);
    for (ask, says) in [(Ask { voice: "me", ..ask }, "deep and high"), (Ask { tone: "sad", ..ask }, "thinking, happy"), (Ask { text: " \n", ..ask }, "no text"), (Ask { steps: 1, ..ask }, "2 to 100"),
                        (Ask { best_of: 5, ..ask }, "1 to 4"), (Ask { text: &long, ..ask }, "send it in parts")] {
        let e = m.say(&ask).err().unwrap();
        assert!(e.contains(says), "{e}");
    }
    let config: Value = serde_json::from_slice(&std::fs::read(made.dir.join("config.json")).unwrap()).unwrap();
    for (at, to, says) in [("/patch_size", json!(2), "patch_size is 2"), ("/backbone/max_pos", json!(9), "max_pos is 9"), ("/flow/num_layers", json!(3), "num_layers is 2"), ("/backbone/head_dim", json!(64), "head_dim")] {
        let mut c = config.clone();
        *c.pointer_mut(at).unwrap() = to;
        let e = Cfg::read(&c).unwrap_err();
        assert!(e.contains(says), "{e}");
    }
}

/// `_guidance_schedule(steps)`.
#[test]
fn the_steps_of_the_flow_are_the_makers() {
    for (steps, t_want, w_want) in PACES {
        let (t, first, w) = pace(*steps);
        assert_eq!((t.len(), w.len(), first), (steps + 1, *steps, 1));
        for (i, v) in t_want.iter() { assert!((t[*i] - v).abs() < 3e-7, "{steps} steps, time {i}: {} for {v}", t[*i]); }
        for (i, v) in w_want.iter() { assert!((w[*i] - v).abs() < 3e-7, "{steps} steps, guidance {i}: {} for {v}", w[*i]); }
    }
}
type Numbers = &'static [(usize, f32)];
const PACES: &[(usize, Numbers, Numbers)] = &[(16, &[(0, 1.0), (1, 0.97301716), (8, 0.70710677), (15, 0.12018472), (16, 0.0)], &[(0, 0.0), (1, 1.25), (8, 1.525), (15, 1.8)]),
    (7, &[(0, 1.0), (1, 0.93680656), (3, 0.76634693), (6, 0.2606422), (7, 0.0)], &[(0, 0.0), (1, 1.25), (3, 1.4400203), (6, 1.8)]),
    (2, &[(0, 1.0), (1, 0.70710677), (2, 0.0)], &[(0, 0.0), (1, 1.25)])];

#[test]
fn takes_end_as_the_makers_end_them() {
    // The patch at which each of four says it is over, the room there is; the last patch made and each take's length.
    for (says, room, made, ends) in [
        (vec![5, 9, 7, 6], 40, 9, vec![Some(6), Some(10), Some(8), Some(7)]),
        // Two are over, 21 and 30 long: a third more than the 25.5 between them, and four, is 38.
        (vec![20, 29, 99, 99], 90, 37, vec![Some(21), Some(30), None, None]),
        (vec![20, 29, 99, 99], 34, 33, vec![Some(21), Some(30), None, None]),
        (vec![99], 12, 11, vec![None]),
        // Said too soon.
        (vec![0], 12, 3, vec![Some(4)]),
    ] {
        let mut e = Ends::new(says.len(), room);
        let mut i = 0;
        while e.on(i, &says.iter().map(|s| i >= *s).collect::<Vec<_>>()) { i += 1; }
        assert_eq!((i, &e.at), (made, &ends), "{says:?}");
    }
}
