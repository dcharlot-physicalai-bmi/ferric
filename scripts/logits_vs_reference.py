#!/usr/bin/env python3
"""Compare two logit dumps (float32, n_vocab per row): reference first, ferric second.

  logits_vs_reference.py <n_vocab> <ref.bin> <ours.bin> [label]

Prints, over every row both files hold: the worst |difference|, the largest |logit|, how many rows
pick the same top token, and the worst row. Exit 1 if any row's top token differs.
"""
import array, sys
nv = int(sys.argv[1]); label = sys.argv[4] if len(sys.argv) > 4 else ""
def load(p):
    a = array.array('f'); b = open(p, 'rb').read(); a.frombytes(b[:len(b) // 4 * 4]); return a
r, o = load(sys.argv[2]), load(sys.argv[3])
rows = min(len(r), len(o)) // nv
if len(r) != len(o): print(f"  note: reference has {len(r)//nv} rows, ours {len(o)//nv}; comparing {rows}")
worst = 0.0; worst_row = -1; big = 0.0; same = 0; nan = 0
for i in range(rows):
    a = r[i*nv:(i+1)*nv]; b = o[i*nv:(i+1)*nv]
    d = 0.0; ba = 0; bb = 0; ma = a[0]; mb = b[0]
    for j in range(nv):
        x = a[j]; y = b[j]
        if y != y: nan += 1; continue
        e = x - y
        if e < 0: e = -e
        if e > d: d = e
        if x > ma: ma = x; ba = j
        if y > mb: mb = y; bb = j
        ax = x if x >= 0 else -x
        if ax > big: big = ax
    if d > worst: worst = d; worst_row = i
    same += ba == bb
print(f"{label:28s} rows {rows:4d}  max|diff| {worst:.3e} (row {worst_row})  max|logit| {big:.2f}  "
      f"relative {worst/big if big else 0:.2e}  same top token {same}/{rows}  nan {nan}")
sys.exit(0 if same == rows and nan == 0 else 1)
