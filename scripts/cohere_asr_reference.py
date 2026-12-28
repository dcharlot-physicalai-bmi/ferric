"""Cohere Transcribe 2.0 as published for MLX (mlx-audio 0.6.13), looked at from inside: the stages of a WAV's first
piece, in the files `cohere_asr_stages` writes too.

usage: cohere_asr_reference.py <folder> <wav> <out-dir> <language> [f32] [cpu] [clean]
       cohere_asr_reference.py <folder> <wav,wav,..> - <language> [clean]      three timed runs of each, no files
`f32` runs the same weights in single precision; as published they run in BF16. `cpu` computes on the processor: on an
Apple GPU with tensor units (M5 Max, mlx 0.33.0) MLX's `f32` products of 8-bit matrices come out 0.06 % small, against
the same product in double precision; the processor's do not.
Needs mlx-audio in a virtual environment; opens nothing but the folder."""
import json, os, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
from pathlib import Path
import mlx.core as mx, numpy as np
from mlx.utils import tree_map
from mlx_audio.stt.utils import load_audio, load_model

folder, wavs, out, lang = sys.argv[1:5]
if "cpu" in sys.argv[5:]: mx.set_default_device(mx.cpu)
mode = "clean" if "clean" in sys.argv[5:] else "verbatim"
t = time.perf_counter(); m = load_model(Path(folder)); mx.eval(m.parameters()); print("load %.2fs" % (time.perf_counter() - t))
if "f32" in sys.argv[5:]:
    m.update(tree_map(lambda x: x.astype(mx.float32) if x.dtype == mx.bfloat16 else x, m.parameters())); mx.eval(m.parameters())
if out == "-":
    for w in wavs.split(","):
        pcm = load_audio(w, sr=16000); n = pcm.shape[0] / 16000; line = "%s: %.2fs" % (w, n)
        for _ in range(3):
            t = time.perf_counter(); r = m.generate(pcm, language=lang, transcript_mode=mode); dt = time.perf_counter() - t
            line += " | %.3fs = %.1fx, %d tokens in %d pieces" % (dt, n / dt, r.generation_tokens, len(r.segments))
        print(line); print("TEXT", r.text)
    print("peak %.2f GB" % (mx.get_peak_memory() / 1e9)); sys.exit()

os.makedirs(out, exist_ok=True)
pcm = load_audio(wavs, sr=16000); r = m.generate(pcm, language=lang, transcript_mode=mode)
s = r.segments[0]; feats, lens = m._frontend([pcm[int(round(s["start"] * 16000)):int(round(s["end"] * 16000))]])
save = lambda k, x: np.save(f"{out}/{k}.npy", np.array(x.astype(mx.float32)))
L = int(lens[0].item()); save("mel", feats[0, :L])
e, d = m.model["encoder"], m.model["decoder"]
x, ln = e.subsampler(feats.astype(e.subsampler.layers[0].weight.dtype), lens); T = int(ln[0].item()); save("sub", x[0, :T])
valid = mx.arange(x.shape[1])[None, :] < ln[:, None]
for i, l in enumerate(e.layers):
    x = l(x, valid); mx.eval(x)
    if i in (0, 1, 11, 23, 35, 47): save(f"block{i}", x[0, :T])
enc = e.out_norm(x); save("enc", enc[0, :T]); mem = d.proj(enc); save("mem", mem[0, :T])
prompt = m.prompt_tokens(lang, mode); cache = m.make_cache(); ids = []; rows = []; feed = mx.array([prompt])
while True:
    rows.append(np.array(m.decode(feed, mem, valid, cache)[0].astype(mx.float32)))
    t = int(np.argmax(rows[-1][-1]))
    if t == m.config.eos_token_id or len(ids) >= 1024: break
    ids.append(t); feed = mx.array([[t]])
np.save(f"{out}/logits.npy", np.concatenate(rows))
json.dump({"prompt": prompt, "tokens": ids, "frames": L, "T": T, "text": r.text, "pieces": [[s["start"], s["end"]] for s in r.segments]}, open(f"{out}/ids.json", "w"))
print(r.text)
