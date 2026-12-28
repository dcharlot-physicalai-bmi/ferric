#!/usr/bin/env python3
"""Where two ferric runs of Qwen4 routed a position to different experts.

  qwen4exp_routes.py <routes-a.txt> <routes-b.txt>

Each file is written by `FERRIC_Q4_ROUTES=<file> qwen4exp_logits ...`: one line per block and
position with the chosen experts and the probability gap between the last expert chosen and the
first one left out (0 when the file comes from the reference, which does not record it). Prints
how many (block, position) decisions differ and, for the first positions where they do, the
first block and both gaps: a flip at a gap near zero is the top-k discontinuity, not an error
in either run.
"""
import sys
def load(p):
    d = {}
    for line in open(p):
        k, ids, gap = line.split('|')
        il, pos = map(int, k.split())
        d[(il, pos)] = (ids.split(), float(gap))
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
keys = sorted(set(a) & set(b), key=lambda k: (k[1], k[0]))
flips = [(k, a[k], b[k]) for k in keys if a[k][0] != b[k][0]]
print(f"{len(keys)} routing decisions in both files, {len(flips)} differ")
# the first difference at each position is the one that matters: later blocks of that position,
# and later positions, read a state the first flip already changed
seen = set(); first = []
for f in flips:
    if f[0][1] not in seen: seen.add(f[0][1]); first.append(f)
for (il, pos), (ia, ga), (ib, gb) in first[:12]:
    only_a = sorted(set(ia) - set(ib), key=int); only_b = sorted(set(ib) - set(ia), key=int)
    print(f"  position {pos}, first at block {il}: experts {','.join(only_a)} vs {','.join(only_b)}; gap to the next expert {ga:.2e} / {gb:.2e}")
if len(first) > 12: print(f"  ... and {len(first) - 12} more positions")
