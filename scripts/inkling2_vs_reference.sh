#!/usr/bin/env bash
# Inkling 2 (inkling2_loop) on ferric against llama.cpp snapshot 4530d1c836d8, on identical token ids.
#
#   scripts/inkling2_vs_reference.sh <Inkling-2-*.gguf> [phase ...]
#
# Phases (default: all four, in this order):
#   ref      the reference tool `dumplogits --ngl 0` on four prompts (12, ~60, ~400 and ~1150 ids; the
#            last is longer than the 1024 sliding window), each with a 32-token greedy continuation,
#            once with its flash attention kernel and once with `--noflash`
#   ferric   the same ids through `examples/inkling2_logits`: one prefill + 32 greedy steps, and the
#            prompt again one id at a time (decode-by-one) through one cache
#   report   per prompt: ferric vs the reference, the reference's two kernels against each other,
#            and decode-by-one vs prefill. Per-row tables go to $OUT/<prompt>.rows.tsv
#   blocks   the block-by-block check, if INKLING2_TRACE names a built
#            crates/ferric-llama/examples/refgen/inkling2_trace: every one of the 48 layer visits
#            measured on the REFERENCE'S input to that visit (FERRIC_INKLING2_RESYNC), with the
#            reference's activation rounding imitated (FERRIC_INKLING2_REF_EMU=1)
#
# ⚠ How to read the numbers. The reference's host kernels round every activation to 8-bit blocks
# (Q8_0, or Q8_K for the K-quant experts) before a matmul with a quantized weight, to BF16 before a
# BF16 weight, and its flash attention kernel does the K.Q dot products in half precision. ferric
# does none of that: it multiplies the same dequantized weights by f32 activations. This model
# amplifies such rounding (48 layer visits, each routing 8 of 128 experts), so two runs that differ
# only in rounding end up 1-17 apart at the worst logit (of ~29.9) and pick a different argmax on
# up to 5% of rows. The reference shows this by itself: its flash and no-flash kernels disagree by
# that much. So the gate is NOT "max |d| < 1e-3, argmax and greedy identical"; no two runs of this
# file meet that, the reference against itself included. It is:
#   1. ferric is no further from the reference than the reference's two kernels are from each
#      other (max |d|, the mean over rows, and how often the argmax agrees);
#   2. where a greedy continuation parts, the top two logits are a near tie (margin printed);
#   3. decode-by-one, and uneven chunks, equal one prefill exactly (same arithmetic, other chunking);
#   4. block by block, with the rounding imitated and each visit fed the reference's input, a visit
#      agrees to 1e-7 until an 8-bit code flips inside it, and to ~1e-3 after.
#
# Measured 2026-12-25 on Inkling-2-Mini-UD-Q4_K_M (M3 Ultra; REF_HOST_ONLY=1, i.e. the reference
# entirely in ggml's host kernels). max |d| / mean of row max |d| / argmax equal:
#   ids    ferric vs ref           ferric vs ref --noflash   ref vs its --noflash     greedy (f/r, f/nf, r/nf)
#   12     1.88 / 0.74 / 22 of 23  2.57 / 0.78 / 43 of 43    1.84 / 0.70 / 22 of 23   11, 32, 11 of 32
#   54     1.70 / 0.74 / 77 of 80  1.86 / 0.73 / 77 of 80    2.28 / 0.85 / 83 of 85   26, 26, 32 of 32
#   443    5.33 / 1.18 / 425/443   5.32 / 1.34 / 438/462     5.03 / 1.30 / 420/443    0, 19, 0 of 32
#   1255   17.0 / 1.88 / 1258/1286 16.4 / 1.96 / 1253/1286   15.1 / 2.09 / 1252/1286  32, 32, 32 of 32
#   decode-by-one and chunks of 37 vs prefill: 0.000e+00 on all four.
#   blocks (rounding imitated), relative error of a layer visit, median / worst of 48:
#     12 ids 3.7e-4 / 2.8e-3   54 ids 9.3e-4 / 4.7e-3   443 ids 1.3e-3 / 5.9e-3   1255 ids 1.8e-3 / 7.6e-3
#     (one id: 1.1e-7 / 1.7e-4); not imitated: 4.0e-3 .. 8.0e-3 / 1.5e-2 .. 2.9e-2
#   Each visit's Q, K, V, bias directions and attention output: ~2e-7 (per token, on both sides of
#   the 1024 window). Positions 20000.. (the log-scaled q and r): full-attention visits 1.4e-3,
#   against 1.4e-2 .. 2.5e-2 when the reference is left at position 0.
#
# Environment: REF_DIR (default ~/kiln-engines/llama-ref: dumplogits, llama-tokenize), OUT (default
# a temp dir), GEN (default 32), REF_HOST_ONLY (1 = take the reference from INKLING2_TRACE with no
# device instead of from dumplogits), GPU_LOCK (default ~/.local/bin/gpu-lock when it exists; the
# reference tool initialises the GPU even with --ngl 0, so the ref phase runs under it),
# GPU_LANE (default kiln-intelligence), INKLING2_TRACE, FERRIC_BIN (a built inkling2_logits).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
M="${1:-}"
[ -f "$M" ] || { echo "usage: $0 <Inkling-2-*.gguf> [ref|ferric|report|blocks ...]"; exit 2; }
shift
PHASES="${*:-ref ferric report blocks}"
REF_DIR="${REF_DIR:-$HOME/kiln-engines/llama-ref}"
OUT="${OUT:-$(mktemp -d)}"; mkdir -p "$OUT"
GEN="${GEN:-32}"
GPU_LOCK="${GPU_LOCK-$HOME/.local/bin/gpu-lock}"
CMP="$ROOT/scripts/inkling2_cmp_logits.py"
echo "model $M"; echo "out   $OUT"

# ---- the prompts -----------------------------------------------------------------------------
P1='What is the capital of France? Answer in one word.'
P2='The lighthouse keeper climbed the spiral stairs every evening at dusk, counting each of the ninety-three steps aloud, because his father had done so before him and because the sea, he said, respects a man who keeps his numbers straight.'
A='A river does not choose its course in a single season. It tests the ground for centuries, wearing a channel through soft clay, sliding around granite, and abandoning whole valleys when an earthquake tilts the plain by the width of a hand. Engineers who build beside one learn to read these old decisions in the gravel: a band of rounded stones ten metres above the present bank means the water once ran there, and may again. The bridge at the edge of town was set on piles driven through three such bands, and its builders left a brass plate that reads, in letters worn almost flat, that the river is patient and the town should be too.'
B='In the winter of 1887 the observatory received a wooden crate from Lisbon containing a brass sextant, two chronometers wrapped in wool, and a notebook whose first forty pages were filled with star positions measured from the deck of a ship that never reached port. The director, a careful woman named Ottilie Brandt, compared the figures against her own tables and found them accurate to within four seconds of arc, which was better than her instruments could manage on a still night. She wrote to the shipping company three times. Nobody could tell her who had made the measurements, only that the crate had been found floating, sealed with tar, 600 kilometres from the nearest shipping lane.'
C='To bake the bread, first dissolve 7 grams of yeast in 350 millilitres of warm water and leave it until the surface foams. Stir in 500 grams of strong flour and 10 grams of salt, then knead for twelve minutes; the dough should stretch thin enough to see light through it without tearing. Let it rise under a damp cloth for ninety minutes, fold it twice, and let it rise again for forty. Heat the oven to 240 degrees with a cast-iron pot inside. Turn the dough into the pot, cut a shallow cross on top, cover, and bake for 25 minutes, then uncover and bake 20 more until the crust is the colour of dark honey and sounds hollow when tapped.'
D='def merge_intervals(intervals): intervals.sort(key=lambda p: p[0]); merged = []; for start, end in intervals: if merged and start <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], end); else: merged.append([start, end]); return merged. The function above assumes closed intervals, mutates its argument by sorting it in place, and runs in O(n log n) time because of the sort; the single pass afterwards is linear. A caller who needs the input preserved should pass a copy, and a caller who has half-open intervals should change the comparison from <= to <, otherwise [1, 2) and [2, 3) are fused into one interval even though they share no point.'
E='The committee met on Thursday to settle the budget for the coming year. Of the 48,500 francs available, 19,200 were assigned to repairing the school roof, 8,750 to the new well, 6,300 to the road past the mill, and 4,000 to the library, which had asked for twice that. Madame Okonkwo objected that the well would serve only eleven households while the library served the whole valley, and proposed moving 2,000 francs from one to the other. The vote was five to four against her. She recorded her dissent in the minutes, in her own hand, and added underneath that she expected the question to return within a year, when the first dry summer arrived.'
PROMPTS="short mid long window"
text_of() {
  case "$1" in
    short)  printf '%s' "$P1" ;;
    mid)    printf '%s' "$P2" ;;
    long)   printf '%s %s %s' "$A" "$B" "$C" ;;
    window) printf '%s %s %s %s %s %s %s %s' "$A" "$B" "$C" "$D" "$E" "$B" "$D" "$A" ;;
  esac
}
ids_of() { # reference tokenization, cached
  [ -s "$OUT/$1.ids" ] || "$REF_DIR/llama-tokenize" -m "$M" -p "$(text_of "$1")" --no-bos --ids --log-disable 2>/dev/null \
    | tail -1 | tr -d '[] ' > "$OUT/$1.ids"
  cat "$OUT/$1.ids"
}
genline() { grep '^gen=' "$1" 2>/dev/null | tail -1 | cut -d= -f2; }

for ph in $PHASES; do case "$ph" in
ref)
  for p in $PROMPTS; do ids_of "$p" > /dev/null; done
  # REF_HOST_ONLY=1: the same loop from refgen/inkling2_trace with no device at all (--nooffload),
  # so every reference op runs in ggml's host kernels and no GPU is touched.
  if [ "${REF_HOST_ONLY:-0}" = 1 ]; then
    REFTOOL="${INKLING2_TRACE:-}"; REFARGS="--nooffload"; GPU_LOCK=""
    [ -x "$REFTOOL" ] || { echo "REF_HOST_ONLY=1 needs INKLING2_TRACE"; exit 2; }
  else
    REFTOOL="$REF_DIR/dumplogits"; REFARGS="--ngl 0"
    [ -x "$REFTOOL" ] || { echo "no $REFTOOL"; exit 2; }
  fi
  cat > "$OUT/ref.sh" <<EOS
set -u
for p in $PROMPTS; do
  "$REFTOOL" "$M" "\$(cat "$OUT/\$p.ids")" "$OUT/\$p.ref.bin" --gen $GEN $REFARGS > "$OUT/\$p.ref.out" 2> "$OUT/\$p.ref.err" || echo "reference failed on \$p"
  "$REFTOOL" "$M" "\$(cat "$OUT/\$p.ids")" "$OUT/\$p.refnf.bin" --gen $GEN $REFARGS --noflash > "$OUT/\$p.refnf.out" 2> "$OUT/\$p.refnf.err" || echo "reference (noflash) failed on \$p"
done
EOS
  if [ -n "$GPU_LOCK" ] && [ -x "$GPU_LOCK" ]; then
    "$GPU_LOCK" run --lane "${GPU_LANE:-kiln-intelligence}" --job inkling2-ref -- bash "$OUT/ref.sh"
  else
    bash "$OUT/ref.sh"
  fi
  ;;
ferric)
  BIN="${FERRIC_BIN:-}"
  if [ -z "$BIN" ]; then
    (cd "$ROOT" && cargo build -q --release -p ferric-llama --example inkling2_logits) || exit 2
    BIN="${CARGO_TARGET_DIR:-$ROOT/target}/release/examples/inkling2_logits"
  fi
  for p in $PROMPTS; do
    ids="$(ids_of "$p")"
    "$BIN" "$M" "$ids" "$OUT/$p.fer.bin" --gen "$GEN" > "$OUT/$p.fer.out" 2> "$OUT/$p.fer.err" || { echo "ferric failed on $p"; tail -3 "$OUT/$p.fer.err"; }
    "$BIN" "$M" "$ids" "$OUT/$p.dec.bin" --chunk 1 > "$OUT/$p.dec.out" 2> "$OUT/$p.dec.err" || echo "ferric decode-by-one failed on $p"
    # and in uneven chunks, so a chunk boundary falls inside the conv history and the window
    "$BIN" "$M" "$ids" "$OUT/$p.chk.bin" --chunk 37 > "$OUT/$p.chk.out" 2> "$OUT/$p.chk.err" || echo "ferric chunked failed on $p"
    echo "ferric $p: $(grep -E '^(prompt|decode)' "$OUT/$p.fer.err" | tr '\n' ' ') | by one: $(grep '^prompt' "$OUT/$p.dec.err")"
  done
  ;;
report)
  for p in $PROMPTS; do
    n="$(tr ',' '\n' < "$OUT/$p.ids" | wc -l | tr -d ' ')"
    nv="$(grep -o 'n_vocab=[0-9]*' "$OUT/$p.fer.out" | cut -d= -f2)"
    echo "== $p: $n ids"
    gf="$(genline "$OUT/$p.fer.out")"; gr="$(genline "$OUT/$p.ref.out")"; gn="$(genline "$OUT/$p.refnf.out")"
    if [ -s "$OUT/$p.ref.bin" ]; then
      python3 "$CMP" "$OUT/$p.fer.bin" "$OUT/$p.ref.bin" "$nv" "  ferric vs reference          " --prompt "$n" --gen-a "$gf" --gen-b "$gr" --rows "$OUT/$p.rows.tsv"
      python3 "$CMP" "$OUT/$p.fer.bin" "$OUT/$p.refnf.bin" "$nv" "  ferric vs reference --noflash" --prompt "$n" --gen-a "$gf" --gen-b "$gn"
      python3 "$CMP" "$OUT/$p.ref.bin" "$OUT/$p.refnf.bin" "$nv" "  reference vs its --noflash   " --prompt "$n" --gen-a "$gr" --gen-b "$gn"
    else
      echo "  (no reference output for $p: run the ref phase)"
    fi
    python3 "$CMP" "$OUT/$p.dec.bin" "$OUT/$p.fer.bin" "$nv" "  decode-by-one vs prefill     " --prompt "$n" | sed "s/rows [0-9]*/prompt rows/"
    python3 "$CMP" "$OUT/$p.chk.bin" "$OUT/$p.fer.bin" "$nv" "  chunks of 37 vs prefill      " --prompt "$n" | sed "s/rows [0-9]*/prompt rows/"
  done
  ;;
blocks)
  T="${INKLING2_TRACE:-}"
  [ -x "$T" ] || { echo "blocks: skipped (set INKLING2_TRACE to a built refgen/inkling2_trace)"; continue; }
  BIN="${FERRIC_BIN:-${CARGO_TARGET_DIR:-$ROOT/target}/release/examples/inkling2_logits}"
  for p in $PROMPTS; do
    ids="$(ids_of "$p")"
    d="$OUT/blocks.$p"; rm -rf "$d"; mkdir -p "$d/refd"
    (cd "$d" && "$T" "$M" "$ids" ref.bin --nooffload --noflash --dump --trace l_out > /dev/null 2>&1)
    for e in 1 0; do
      (cd "$d" && FERRIC_INKLING2_RESYNC=refd FERRIC_INKLING2_REF_EMU=$e "$BIN" "$M" "$ids" "fer$e.bin" 2>&1 | grep RESYNC > "rs$e.txt")
      python3 - "$d/rs$e.txt" "$p" "$e" <<'PY'
import sys
rows = [l.split() for l in open(sys.argv[1])]
rel = [float(r[4]) for r in rows]
if not rel:
    print(f"== blocks {sys.argv[2]}: no layer visits compared"); sys.exit(0)
worst = rows[rel.index(max(rel))][2]
print(f"== blocks {sys.argv[2]}, rounding imitated: {'yes' if sys.argv[3] == '1' else 'no '}  {len(rel)} layer visits on the reference's inputs: "
      f"relative error max {max(rel):.2e} (slot {worst}), median {sorted(rel)[len(rel) // 2]:.2e}; "
      f"under 1e-5: {sum(x < 1e-5 for x in rel)}, under 1e-3: {sum(x < 1e-3 for x in rel)}, under 1e-2: {sum(x < 1e-2 for x in rel)}")
PY
      nv="$(grep -o 'n_vocab=[0-9]*' "$OUT/$p.fer.out" 2>/dev/null | cut -d= -f2)"; nv="${nv:-200058}"
      python3 "$CMP" "$d/fer$e.bin" "$d/ref.bin" "$nv" "   logits from the reference's last block"
    done
  done
  ;;
*) echo "unknown phase $ph"; exit 2 ;;
esac; done
