#!/usr/bin/env python3
"""Compare two logit dumps of a prompt plus a greedy continuation (float32, n_vocab per row).

  qwen4exp_compare.py <n_vocab> <ref.bin> <ours.bin> <prompt rows> [label]

Rows 0..P-1 are the prompt's positions; row P+j is the step after generated token j was fed. A
generated row is only comparable while the two runs fed the same tokens, so the comparison stops
at the first row from P-1 on where the two pick different top tokens (that row itself is still
comparable: its inputs were the same). For a row whose top tokens differ it prints how far apart
the reference's own logits for the two tokens are.

Prints: comparable rows, the worst |difference| and its row, the median over rows of each row's
worst |difference|, how many rows are over 0.05 (a mixture-of-experts model picks its experts by
top-k, so a difference in the sixth digit can flip a choice and move one row by whole units: the
median says how the two runs agree, the count how often that happened), the largest |logit|, and
how many rows pick the same top token.

Exit 0 when the median row difference is at most 0.02 and every comparable row either picks the
same top token or differs where the reference's own margin between the two tokens is within
twice that row's worst |difference|; else 1.
"""
import sys
nv = int(sys.argv[1]); P = int(sys.argv[4]); label = sys.argv[5] if len(sys.argv) > 5 else ""
MEDIAN_MAX = 0.02
try:
    import numpy as np
    r = np.fromfile(sys.argv[2], dtype=np.float32); o = np.fromfile(sys.argv[3], dtype=np.float32)
    rows = min(len(r), len(o)) // nv
    r = r[:rows * nv].reshape(rows, nv); o = o[:rows * nv].reshape(rows, nv)
    stats = []
    for i in range(rows):
        a, b = r[i], o[i]
        stats.append((float(np.abs(a - b).max()), float(np.abs(a).max()), int(a.argmax()), int(b.argmax()), int(np.isnan(b).sum())))
    margin = lambda i, x, y: float(r[i][x] - r[i][y])
except ImportError:
    import array
    def load(p):
        a = array.array('f'); b = open(p, 'rb').read(); a.frombytes(b[:len(b) // 4 * 4]); return a
    r, o = load(sys.argv[2]), load(sys.argv[3])
    rows = min(len(r), len(o)) // nv
    stats = []
    for i in range(rows):
        a = r[i * nv:(i + 1) * nv]; b = o[i * nv:(i + 1) * nv]
        d = max(abs(x - y) for x, y in zip(a, b))
        stats.append((d, max(abs(x) for x in a), max(range(nv), key=a.__getitem__), max(range(nv), key=b.__getitem__), sum(1 for y in b if y != y)))
    margin = lambda i, x, y: r[i * nv + x] - r[i * nv + y]

split = next((i for i in range(max(P - 1, 0), rows) if stats[i][2] != stats[i][3]), None)
n = rows if split is None else split + 1
worst_row = max(range(n), key=lambda i: stats[i][0]); worst = stats[worst_row][0]
big = max(s[1] for s in stats[:n]); nan = sum(s[4] for s in stats[:n])
diff_rows = [i for i in range(n) if stats[i][2] != stats[i][3]]
per_row = sorted(s[0] for s in stats[:n]); median = per_row[len(per_row) // 2]
loud = sum(1 for d in per_row if d > 0.05)
print(f"{label:30s} rows {n:4d} of {rows:4d}  max|diff| {worst:.3e} (row {worst_row})  median row {median:.1e}  rows over 0.05: {loud}  "
      f"max|logit| {big:.2f}  same top token {n - len(diff_rows)}/{n}  nan {nan}")
bad = nan > 0
for i in diff_rows:
    m = margin(i, stats[i][2], stats[i][3])
    tie = m <= 2 * stats[i][0]
    where = "prompt row" if i < P - 1 else f"greedy step {i - (P - 1)} (the runs feed different tokens after it)"
    print(f"{'':30s}   row {i}, {where}: reference prefers {stats[i][2]} to {stats[i][3]} by {m:.3e}, "
          f"|diff| on that row {stats[i][0]:.3e}: {'within the difference on that row' if tie else 'NOT within the difference on that row'}")
    bad = bad or not tie
if median > MEDIAN_MAX:
    print(f"{'':30s}   median row difference {median:.2e} is over {MEDIAN_MAX}")
    bad = True
sys.exit(1 if bad else 0)
