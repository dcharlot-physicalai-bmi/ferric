#!/usr/bin/env python3
"""Where two runs of Qwen4 sent a position to different experts, and how close each call was.

  qwen4exp_router.py <run.bin> <reference.bin> [--upto POS] [--imposed] [--limit X] [--label S]
                     [--k 8] [--experts 256] [--what "router logit"] [--list N]

Each file holds one record per block and position (written by `FERRIC_Q4_ROUTER=<file>
qwen4exp_logits ...` or `QWEN4_ROUTER=<file> qwen4exp_layers ...`): block, position, the 8
experts the run's own router picked, and the router's 256 logits. Positions from POS on are left
out (the two runs fed different tokens there).

A decision DIFFERS when the two runs picked different sets. Its MARGIN is how far, in router
logits, a run preferred the weakest expert only it picked to the strongest expert only the other
picked (the larger of the two runs' margins is printed). The router logit DIFFERENCE of a decision
is the largest |difference| between the two runs' logits for any expert.

A block reads what the blocks before it wrote at this and earlier positions, so a decision is ON
MATCHING STATE when no decision differs at an earlier block of the same or an earlier position:
there the two runs made the same choices all the way up, and their logit difference is arithmetic
noise and nothing else. With --imposed (the run was made to use the reference's experts while
recording what it would have picked) every decision is on matching state.

Only decisions on matching state test anything. A decision that differs there must be a near-tie:
its margin can be no more than twice the logit difference at that decision (the two runs order
the same two experts oppositely), so what is checked is that the logit difference on matching
state is small everywhere. Decisions that differ after one upstream already did are the first
difference being inherited; their margins are printed for size only.

Exit 1 when a decision on matching state differs at a margin above X (default 0.02 router logits).

Inkling 2 uses this too (scripts/inkling2_vs_reference.sh): there a "block" is a layer VISIT, in the
order visits run, and the number per expert is the selection score its top-k ranks (sigmoid + bias),
which --what names. --list N prints the first N decisions that differ on matching state one by one.
"""
import sys
import numpy as np

args = sys.argv[1:]
def opt(name, default=None, flag=False):
    if name not in args: return default
    i = args.index(name)
    if flag: del args[i]; return True
    v = args[i + 1]; del args[i:i + 2]; return v
upto = opt('--upto'); imposed = opt('--imposed', False, True)
limit = float(opt('--limit', '0.02')); label = opt('--label', '')
K = int(opt('--k', '8')); NE = int(opt('--experts', '256'))
what = opt('--what', 'router logit'); n_list = int(opt('--list', '0'))
rec = np.dtype([('il', '<u4'), ('pos', '<u4'), ('ids', '<u4', (K,)), ('lg', '<f4', (NE,))])

def load(p):
    a = np.fromfile(p, dtype=rec)
    if len(a) == 0: sys.exit(f"{p}: no records")
    return a
a, b = load(args[0]), load(args[1])
L = int(max(a['il'].max(), b['il'].max())) + 1
npos = int(min(a['pos'].max(), b['pos'].max())) + 1
if upto is not None: npos = min(npos, int(upto))

def grid(x, name):
    x = x[x['pos'] < npos]
    key = x['pos'].astype(np.int64) * L + x['il']
    order = np.argsort(key, kind='stable'); x = x[order]; key = key[order]
    if len(key) != npos * L or not np.array_equal(key, np.arange(npos * L)):
        sys.exit(f"{name}: expected one record for each of {L} blocks at each of {npos} positions, found {len(key)}")
    return x
a, b = grid(a, args[0]), grid(b, args[1])
n = npos * L
la, lb = a['lg'], b['lg']
rows = np.arange(n)[:, None]
ma = np.zeros((n, NE), bool); ma[rows, a['ids']] = True
mb = np.zeros((n, NE), bool); mb[rows, b['ids']] = True
differ = (ma != mb).any(axis=1)
dl = np.abs(la - lb).max(axis=1)

def margin(lg, mine, theirs):
    lo = np.where(mine & ~theirs, lg, np.inf).min(axis=1)
    hi = np.where(theirs & ~mine, lg, -np.inf).max(axis=1)
    return lo - hi
idx = np.flatnonzero(differ)
mar = np.zeros(n, np.float32)
if len(idx):
    mar[idx] = np.maximum(margin(la[idx], ma[idx], mb[idx]), margin(lb[idx], mb[idx], ma[idx]))

if imposed:
    clean = np.ones(n, bool)
else:
    d2 = differ.reshape(npos, L)
    first_il = np.where(d2.any(axis=1), d2.argmax(axis=1), L)
    reach = np.minimum.accumulate(first_il)           # the lowest block that differs at this or an earlier position
    clean = (np.arange(L)[None, :] <= reach[:, None]).reshape(n)

top = -np.partition(-lb, K, axis=1)[:, :K + 1]
top.sort(axis=1)
gap = top[:, 1] - top[:, 0]                           # the reference's own 8th expert over its 9th
q = lambda v, p: float(np.quantile(v, p)) if len(v) else 0.0
root = differ & clean; late = differ & ~clean
pos_of = lambda i: (int(i) // L, int(i) % L)
head = f"{label}: " if label else ""
print(f"{head}{n} routing decisions ({npos} positions x {L} blocks), {int(differ.sum())} differ ({100.0 * differ.mean():.2f}%) at {len(np.unique(idx // L))} positions"
      + (f"; first at position {pos_of(idx[0])[0]}, block {pos_of(idx[0])[1]}" if len(idx) else ""))
c = dl[clean]
worst = int(np.flatnonzero(clean)[c.argmax()])
print(f"   on matching state, {int(clean.sum())} decisions: {what} difference median {q(c, .5):.1e}, 99.9% {q(c, .999):.1e}, max {float(c.max()):.1e} at position {pos_of(worst)[0]} block {pos_of(worst)[1]} "
      f"({what}s span {float(lb.min()):.1f}..{float(lb.max()):.1f}; the reference's 8th expert leads its 9th by median {q(gap, .5):.1e})")
if root.any():
    r = mar[root]
    at = int(np.flatnonzero(root)[r.argmax()])
    print(f"   on matching state, {int(root.sum())} differ: margin median {q(r, .5):.1e}, max {float(r.max()):.1e} at position {pos_of(at)[0]} block {pos_of(at)[1]} ({what} difference there {dl[at]:.1e}); "
          f"{100.0 * float((gap <= r.max()).mean()):.2f}% of all decisions are that close or closer")
else:
    print("   on matching state, none differ")
if late.any():
    r = mar[late]
    print(f"   after a difference upstream, {int(late.sum())} differ: margin median {q(r, .5):.1e}, max {float(r.max()):.1e}; "
          f"{what} difference there median {q(dl[late], .5):.1e}, max {float(dl[late].max()):.1e}")
for i in np.flatnonzero(root)[:n_list]:
    p, il = pos_of(i)
    print(f"      position {p}, block {il}: margin {mar[i]:.1e}, largest {what} difference of that decision {dl[i]:.1e}, "
          f"the reference's 8th over its 9th {gap[i]:.1e}; experts {sorted(set(a['ids'][i].tolist()) - set(b['ids'][i].tolist()))} vs {sorted(set(b['ids'][i].tolist()) - set(a['ids'][i].tolist()))}")
bad = np.flatnonzero(root & (mar > limit))
for i in bad[:8]:
    p, il = pos_of(i)
    print(f"   NOT A NEAR-TIE: position {p}, block {il}: margin {mar[i]:.3e}, {what} difference {dl[i]:.3e}; "
          f"experts {sorted(set(a['ids'][i].tolist()) - set(b['ids'][i].tolist()))} vs {sorted(set(b['ids'][i].tolist()) - set(a['ids'][i].tolist()))}")
if len(bad) > 8: print(f"   ... and {len(bad) - 8} more")
sys.exit(1 if len(bad) else 0)
