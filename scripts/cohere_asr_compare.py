"""Two directories of stages (`cohere_asr_reference.py`, `cohere_asr_stages`) beside each other.
usage: cohere_asr_compare.py <reference-dir> <ferric-dir>    exits 1 when ids, text or cuts differ"""
import json, sys
import numpy as np
a, b = sys.argv[1:3]
ja, jb = (json.load(open(f"{d}/ids.json")) for d in (a, b))
for k in ("mel", "sub", "block0", "block1", "block11", "block23", "block35", "block47", "enc", "mem", "logits"):
    x, y = (np.load(f"{d}/{k}.npy").astype(np.float64) for d in (a, b))
    if x.shape != y.shape: print(f"{k:8} shapes differ: {x.shape} {y.shape}"); sys.exit(1)
    row = np.linalg.norm(x - y, axis=1) / np.maximum(np.linalg.norm(x, axis=1), 1e-30)
    line = f"{k:8} {str(x.shape):14} off by {np.linalg.norm(x - y) / np.linalg.norm(x):.2e} of its length, worst row {row.max():.2e}, worst number {np.abs(x - y).max():.2e} of {np.abs(x).max():.3g}"
    if k == "logits":
        # The prompt's own rows but the last are never used to choose.
        n = len(ja["prompt"]) - 1; top = np.sort(x[n:], axis=1)
        line += f"; the same first choice on {int((x[n:].argmax(1) == y[n:].argmax(1)).sum())} of {len(x) - n} rows, whose smallest lead is {(top[:, -1] - top[:, -2]).min():.3g}"
    print(line)
same = {k: ja.get(k) == jb.get(k) for k in ("prompt", "tokens", "text") + (("pieces",) if "pieces" in ja else ())}
print("same:", same)
sys.exit(not all(same.values()))
