"""Caramel 2 in two places: what `caramel2_reference.py stages` and `caramel2_stages stages` wrote, set beside each other.

usage: caramel2_compare.py <the one that is right> <another> [<another> ...]
For every stage the relative difference |a - b| / |a| of each row (a token, a patch, a step of the flow in a patch, a
hundredth of a second of sound): the median, the worst, and that of the whole. The others should have followed the first
(`follow=`), or an early difference is counted again in everything after it.
The first patch's `stop` is not compared: ferric does not ask what the text alone says of an end."""
import json, sys
from pathlib import Path
import numpy as np

right, others = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
load = lambda d, k: np.load(d / f"{k}.npy").astype(np.float64)
ids = [json.load(open(d / "about.json"))["ids"] for d in [right, *others]]
print(f"{len(ids[0])} ids, " + ("the same everywhere" if all(i == ids[0] for i in ids) else "NOT the same") + f"; {len(load(right, 'patch'))} patches")
print(f"{'':>9}" + "".join(f" | {d.name[-32:]:>32}" for d in others))
print(f"{'':>9}" + " |     median      worst      whole" * len(others))
for k in ("noise", "text", "text_res", "times", "lm", "res", "stop", "vel", "patch", "heard", "wave", "stream", "master"):
    line = f"{k:>9}"
    for d in others:
        a, b = load(right, k), load(d, k)
        n = min(len(a), len(b)); a, b = a[:n], b[:n]
        if k == "stop": a, b = a[1:], b[1:]
        if k in ("wave", "stream", "master"): a, b = (x[:n // 480 * 480].reshape(-1, 480) for x in (a, b))
        elif k == "vel": a, b = (x.reshape(x.shape[0] * x.shape[1], -1) for x in (a, b))
        else: a, b = (x.reshape(n if k != "stop" else n - 1, -1) for x in (a, b))
        size, off = np.linalg.norm(a, axis=1), np.linalg.norm(a - b, axis=1)
        # Silence has no size to compare with: a hundredth of the usual one is the least that counts.
        r = off / np.maximum(size, max(1e-2 * np.median(size), 1e-30))
        line += f" | {np.median(r):>10.1e} {r.max():>10.1e} {np.linalg.norm(off) / np.linalg.norm(size):>10.1e}"
    print(line)
