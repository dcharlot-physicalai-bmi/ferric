"""Caramel 2 by its maker's own code (caramel.py in the model's folder, MLX), looked at from inside: the stages of one
speech, in the files `caramel2_stages` writes too; or whole speeches, with their times.

usage: caramel2_reference.py stages <folder> <out-dir> <voice> <tone> <seed> <steps> <text> [f32] [cpu] [most=N] [follow=<dir>]
       caramel2_reference.py say <folder> <out-dir> <voice,..> <file of sentences> [plain] [best=N] [steps=N] [seed=N] [stream]
       caramel2_reference.py ids <folder> - <file of texts>          the token ids of every line
`f32` runs the same weights in single precision (as published they run in BF16) with the same noise; `cpu` computes on
the processor; `most=N` ends after N patches; `follow=` starts every patch from the noise of an earlier run and goes on
from its patch, not from its own. `say` writes `<voice>-<line>.wav` for every line; `plain` leaves out the
Opus round trip the maker's mastering makes when it finds ffmpeg, which ferric does not do; `stream` measures the time
to the first sound.
Needs the folder's requirements.txt in a virtual environment. Nothing is written to the folder."""
import importlib.util, json, math, os, sys, time
sys.dont_write_bytecode = True
from pathlib import Path
import mlx.core as mx, numpy as np

what, folder, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
flags = [a for a in sys.argv[4:] if a in ("f32", "cpu", "plain", "stream") or a.split("=")[0] in ("most", "best", "steps", "seed", "follow")]
args = [a for a in sys.argv[4:] if a not in flags]
given = dict(f.split("=") for f in flags if "=" in f)
if what != "ids": out.mkdir(parents=True, exist_ok=True)
if "cpu" in flags: mx.set_default_device(mx.cpu)
spec = importlib.util.spec_from_file_location("caramel", folder / "caramel.py"); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
c.OUT_DIR = out
if what == "ids":
    t = c.CaramelTokenizer(folder / "tokenizer.json")
    for l in open(args[0]).read().split("\n"):
        if l.strip(): print(t.encode(l) + [c.AUDIO_START_ID])
    sys.exit()
if "plain" in flags or what == "stages":
    # Without ffmpeg the maker's mastering goes on without it.
    c.shutil = type("none", (), {"which": staticmethod(lambda _: None)})
    exists = Path.exists; Path.exists = lambda p: False if p.name == "ffmpeg" else exists(p)
class Single:
    """`mx` in which half precision is single precision."""
    def __getattr__(self, n): return mx.float32 if n == "bfloat16" else getattr(mx, n)
half = mx.bfloat16
if "f32" in flags: c.mx = Single()
t = time.perf_counter(); e = c.CaramelEngine(folder); print("load %.2fs" % (time.perf_counter() - t))
if "cpu" in flags or what == "stages": mx.set_memory_limit(24 * 1024**3)

if what == "say":
    voices, lines = args[0].split(","), [l.strip() for l in open(args[1]) if l.strip()]
    best, steps, seed = int(given.get("best", 4)), int(given.get("steps", 16)), int(given.get("seed", 697))
    e.generate("Warm up.", best_of=best, steps=steps, output=out / "warm.wav"); (out / "warm.wav").unlink()
    mx.reset_peak_memory(); spent = spoken = 0
    for v in voices:
        for i, l in enumerate(lines):
            if "stream" in flags:
                t = time.perf_counter(); first = None; n = 0
                for part in e.stream(l, v): first = first or time.perf_counter() - t; n += len(part)
                d, s = n / 48000, time.perf_counter() - t; print(f"{v} {i}: first sound {first * 1e3:.0f} ms, {d:.2f}s of speech in {s:.2f}s")
            else:
                _, d, s = e.generate(l, voice=v, seed=seed, best_of=best, steps=steps, output=out / f"{v}-{i}.wav"); print(f"{v} {i}: {d:.2f}s of speech in {s:.2f}s")
            spent += s; spoken += d
    print(f"all: {spoken:.1f}s of speech in {spent:.1f}s, {spent / spoken:.3f} s a second; peak {mx.get_peak_memory() / 1e9:.2f} GB")
    sys.exit()

voice, tone, seed, steps, text = args[0], args[1], int(args[2]), int(args[3]), args[4]
m, est = e.model, e.model.estimator
save = lambda k, x: np.save(out / f"{k}.npy", (np.array(x.astype(mx.float32)) if isinstance(x, mx.array) else x).astype(np.float32))
prompt = f"({c.STYLES[tone]}){text}" if c.STYLES[tone] else text
ids = e.tokenizer.encode(prompt) + [c.AUDIO_START_ID]
lm, res, cond, caches, at, cap, room = e._prepare_prefix(text, voice, tone, "cosine125_180")
v = e.voices[voice]; past = int(v["bk"].shape[3])
hidden, _ = m.base_lm(m.base_lm.embed_tokens(mx.array([ids])), causal=True, past_kvs=(v["bk"], v["bv"]), pos_offset=past)
fused, _ = m.residual_lm(m.fusion_concat_proj(mx.concatenate([hidden, mx.zeros_like(hidden)], axis=-1)), causal=True, past_kvs=(v["rk"], v["rv"]), pos_offset=past)
save("text", hidden[0]); save("text_res", fused[0])
mx.random.seed(seed); dts, ws, times, zero = e._get_schedule(steps)
noise = mx.random.normal((cap, 1, 4, 64), dtype=half); mx.eval(noise)
save("times", times.reshape(steps, -1))
# The step the maker compiles, as it stands in the file, with the velocity shown.
def flow(x, mu, t, cd, w, dt):
    vel = est.velocity(x, mu, t, cd); p, n = vel[:1], vel[1:]
    pf, nf = p.astype(mx.float32).reshape(1, -1), n.astype(mx.float32).reshape(1, -1)
    st = mx.sum(pf * nf, axis=1, keepdims=True) / (mx.sum(nf * nf, axis=1, keepdims=True) + 1e-8)
    base = n * st.reshape(1, 1, 1).astype(p.dtype)
    return x - dt.astype(x.dtype) * (base + (w * (p - base).astype(mx.float32)).astype(p.dtype)), vel
ar = e._get_ar_step(room, 1); keep = {k: [] for k in ("lm", "res", "vel", "patch", "stop", "heard")}; done = False
lead = [mx.array(np.load(Path(given["follow"]) / f"{k}.npy")).reshape(-1, 1, 4, 64) for k in ("noise", "patch")] if "follow" in given else None
if lead: noise = lead[0]
for i in range(min(cap, int(given.get("most", len(noise))))):
    mu = mx.concatenate([m.lm_to_dit_proj(lm), m.res_to_dit_proj(res)], axis=-1).reshape(1, 2, -1)
    mu2, cp = mx.concatenate([mu, mx.zeros_like(mu)]), est.cond_proj(cond); cd2 = mx.concatenate([cp, cp])
    keep["lm"].append(lm[0]); keep["res"].append(res[0]); keep["stop"].append(m.stop_head(c.nn.silu(m.stop_proj(lm)))[0])
    x = noise[i].astype(cond.dtype); vs = []
    for j in range(zero, steps): x, vel = flow(x, mu2, times[j], cd2, ws[j], dts[j]); vs.append(vel)
    keep["vel"].append(mx.stack(vs)); keep["patch"].append(x[0]); keep["heard"].append(m.enc_to_lm_proj(m.feat_encoder(x[:, None]))[0, 0])
    if lead: x = lead[1][i].astype(x.dtype)
    o = ar(lm, x, mx.array(at + i, dtype=mx.int32), *caches); stop, lm, res, caches = o[0], o[1], o[2], o[3:]; cond = x
    mx.eval(stop, x, lm, res, *caches, *[k[-1] for k in keep.values()])
    if not lead and i > 2 and int(stop[0].item()) == 1: done = True; break
n = len(keep["patch"]); save("noise", noise[:n, 0])
for k, x in keep.items(): save(k, mx.stack(x))
if lead: keep["patch"] = [x[0] for x in lead[1][:n]]
wave = e.vocoder.decode(mx.stack(keep["patch"]).reshape(1, 4 * n, 64)); save("wave", wave); save("master", c._master_audio(wave))
state, parts = {}, []
for i in range(0, n, 2): parts.append(e.vocoder.decode(mx.stack(keep["patch"][i:i + 2]).reshape(1, -1, 64), state))
save("stream", np.concatenate(parts))
json.dump({"ids": ids, "patches": n, "stopped": done, "prefix": at, "cap": cap, "zero": zero, "voice": voice, "tone": tone, "seed": seed, "steps": steps, "text": text}, open(out / "about.json", "w"))
print(f"{len(ids)} ids, {n} patches, {'ended by itself' if done else 'cut'}; {len(wave) / 48000:.2f}s")
