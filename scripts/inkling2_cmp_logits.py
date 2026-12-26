#!/usr/bin/env python3
"""Compare two logit dumps (float32, n_vocab per row): prompt rows, then greedy-step rows.

  inkling2_cmp_logits.py A.bin B.bin n_vocab [label] [--prompt N --gen-a ids --gen-b ids] [--rows out.tsv] [--tol X] [-v]

Per row: max |A - B|, max |A|, argmax equal. With --prompt and the two greedy id lists, rows after the
first step where the continuations differ are left out (they belong to different texts), and the
top-2 margin of both sides at that step is printed, to show whether it was a near tie.
--tol X exits 1 if max |A - B| exceeds X, an argmax differs, or the greedy lists differ.
"""
import sys
import numpy as np

def opt(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

a = np.fromfile(sys.argv[1], dtype=np.float32)
b = np.fromfile(sys.argv[2], dtype=np.float32)
nv = int(sys.argv[3])
lab = sys.argv[4] if len(sys.argv) > 4 and not sys.argv[4].startswith("-") else ""
n = min(len(a), len(b)) // nv
note = ""
if len(a) != len(b):
    note = f" (row counts differ: {len(a) // nv} vs {len(b) // nv})"
n_prompt = int(opt("--prompt", n))
ga = [int(x) for x in opt("--gen-a", "").split(",") if x]
gb = [int(x) for x in opt("--gen-b", "").split(",") if x]
same = 0
while same < min(len(ga), len(gb)) and ga[same] == gb[same]:
    same += 1
greedy = ""
if ga or gb:
    if same == len(ga) == len(gb):
        greedy = f"  greedy {same}/{len(ga)} identical"
    else:
        # generated id k is the argmax of row n_prompt - 1 + k; rows up to that one share a context
        n = min(n, n_prompt + same)
        r = n_prompt - 1 + same
        def top2(x):
            s = np.sort(x[r * nv:(r + 1) * nv])
            return s[-1] - s[-2]
        greedy = (f"  greedy identical for {same} of {max(len(ga), len(gb))} steps, then {ga[same] if same < len(ga) else '-'} vs "
                  f"{gb[same] if same < len(gb) else '-'} (top-2 margin there: {top2(a):.3f} vs {top2(b):.3f})")
a = a[:n * nv].reshape(n, nv)
b = b[:n * nv].reshape(n, nv)
d = np.abs(a - b).max(axis=1)
m = np.abs(a).max(axis=1)
am = a.argmax(axis=1) == b.argmax(axis=1)
print(f"{lab} rows {n}  max|d| {d.max():.3e} (row {d.argmax()})  mean of row max|d| {d.mean():.3e}  "
      f"max|logit| {m.max():.2f}  argmax equal {am.sum()}/{n}{greedy}{note}")
rows = opt("--rows")
if rows:
    with open(rows, "w") as f:
        f.write("row\tmax_abs_diff\tmax_abs_logit\targmax_a\targmax_b\n")
        for i in range(n):
            f.write(f"{i}\t{d[i]:.6e}\t{m[i]:.4f}\t{a[i].argmax()}\t{b[i].argmax()}\n")
tol = opt("--tol")
if tol is not None:
    bad = []
    if d.max() > float(tol): bad.append(f"max|d| {d.max():.3e} > {tol} ({(d > float(tol)).sum()} of {n} rows are over it; the median row is at {np.median(d):.1e})")
    if am.sum() != n: bad.append(f"argmax differs on {n - am.sum()} rows")
    if (ga or gb) and not (same == len(ga) == len(gb)): bad.append("greedy continuations differ")
    if bad:
        print(f"{lab} FAIL: " + "; ".join(bad))
        sys.exit(1)
if "-v" in sys.argv:
    for i in range(n):
        print(f"  row {i}: {d[i]:.3e} {m[i]:.2f} {'=' if am[i] else 'X'}")
