#!/usr/bin/env bash
# Inkling 2 (inkling2_loop) on ferric against llama.cpp snapshot 4530d1c836d8, on identical token ids.
#
#   scripts/inkling2_vs_reference.sh <Inkling-2-*.gguf> [phase ...]
#
# Phases (default: ref ferric report):
#   ref      the reference tool `dumplogits` on four prompts (12, 54, 443 and 1255 ids; the last is
#            longer than the 1024 sliding window), each with a 32-token greedy continuation, with
#            REF_ARGS (default `--ngl 99 --ubatch 16`), once as is and once with `--noflash`
#            and, when INKLING2_TRACE names a built refgen/inkling2_trace, once more with every
#            routing decision recorded
#   ferric   the same ids through `examples/inkling2_logits`: one prefill + 32 greedy steps, the
#            prompt again one id at a time (decode-by-one), and again in chunks of 37; then with the
#            routing recorded, and with the reference's (or the host path's) routing imposed. The
#            forward pass runs on the device (under gpu-lock); FERRIC_INKLING2_HOST=1 keeps this
#            phase on the host
#   host     (on request) the same ids on the host, for `device vs host` in the report and as the
#            routing to impose when the reference's was not recorded
#   report   THE GATE, per prompt. Two separate questions, each held to max |d| <= 1e-3, the same
#            argmax on every row and the same 32 greedy ids:
#              routing imposed   ferric takes the reference's experts (its weights stay its own
#                                scores), so what is compared is arithmetic; and every choice it WOULD
#                                have made differently must be a near-tie (margin <= SCORE_TOL)
#              free-running      ferric takes its own experts, as it does in use
#            and decode-by-one and chunked vs prefill (<= DEC_TOL, default 1e-6). Exits 0 only if all
#            hold, 1 if the first (or decode-by-one) fails, 3 if only the free-running comparison
#            does. Per-row tables go to $OUT/<prompt>.rows.tsv
#
# WHY BOTH. Every layer visit sends every position to the 8 best of 128 experts. Two runs that agree to
# seven digits take different experts wherever two scores are closer than that; the row then differs in
# the second digit, and through the convolutions and the cache later rows do too. Which way such a tie
# falls says nothing about the arithmetic, so the two are measured apart, and both are reported.
#   blocks   (on request) the block-by-block check, if INKLING2_TRACE names a built
#            crates/ferric-llama/examples/refgen/inkling2_trace: every one of the 48 layer visits
#            measured on the REFERENCE'S input to that visit (FERRIC_INKLING2_RESYNC), with the
#            host kernels' activation rounding imitated (FERRIC_INKLING2_REF_EMU=1)
#
# ⚠ WHICH reference path, and why it matters. ferric multiplies the dequantized weights by f32
# activations. The reference does the same only in its GPU kernels at small micro-batches, which is
# what REF_ARGS selects. Its other paths round the activations first:
#   - host kernels (`--ngl 0`): to 8-bit blocks (Q8_0, Q8_K for the K-quant experts) before every
#     matmul with a quantized weight, to BF16 before a BF16 weight; and the flash attention kernel
#     does the K.Q dot products in half precision;
#   - GPU kernels at micro-batches of ~32 and more: the large-batch kernels.
# This model amplifies such rounding (48 layer visits, each routing 8 of 128 experts): two reference
# runs that differ only in it end up 2-17 apart at the worst logit (of ~29.9) and pick a different
# argmax on up to 5% of rows. So against those paths no implementation can meet the gate, the
# reference against itself included; `REF_ARGS="--ngl 0"` or REF_HOST_ONLY=1 show it (run report
# to see the numbers; it will say FAIL).
#
# Measured 2026-12-25 on Inkling-2-Mini-UD-Q4_K_M (M3 Ultra), all rows (prompt + 31 greedy steps):
#   ferric vs reference `--ngl 99 --ubatch 16`  max |d| / mean of row max |d| / argmax / greedy
#     12 ids    2.5e-5 / 1.3e-5 / 43 of 43     / 32 of 32
#     54 ids    2.1e-5 / 1.3e-5 / 85 of 85     / 32 of 32
#     443 ids   9.3e-5 / 1.6e-5 / 474 of 474   / 32 of 32      (`--ubatch 1`: 8.9e-5)
#     1255 ids  3.8e-4 / 2.3e-5 / 1286 of 1286 / 32 of 32
#   decode-by-one and chunks of 37 vs one prefill: 0.000e+00 on all four.
#   (Those are the HOST path, `FERRIC_INKLING2_HOST=1 ... ferric report`, which passes the gate.)
#
# Measured 2026-12-26, same file and machine, the DEVICE path (the default), exit status 0:
#   device vs reference `--ngl 99 --ubatch 16`  max |d| / mean of row max |d| / argmax / greedy
#     12 ids    2.2e-5 / 1.4e-5 / 43 of 43     / 32 of 32
#     54 ids    1.8e-5 / 1.2e-5 / 85 of 85     / 32 of 32
#     443 ids   1.1e-4 / 1.6e-5 / 474 of 474   / 32 of 32
#     1255 ids  9.9e-4 / 2.0e-5 / 1286 of 1286 / 32 of 32
#   Those are the free-running figures AND the ones with the reference's routing imposed: none of the
#   90,624 routing decisions differs, and then the two runs are the same bytes (which the gate checks).
#   Selection scores: median difference 1.6e-7 .. 2.4e-7, 99.9% 8.0e-7 .. 2.2e-5, largest 1.3e-4.
#   device vs host: 2.9e-5 / 1.7e-5 / 6.3e-5 / 9.1e-4. Decode-by-one and chunks of 37 vs one prefill: 0.
#
#   ⚠ 9.9e-4 AGAINST A BOUND OF 1e-3 IS NOT A MARGIN. It is row 989. The model magnifies rounding from
#   ~1e-7 in the first visits to 1e-4 in the scores at a handful of positions of that prompt (989, 1062,
#   880, 1084), the same ones for any two implementations (rank correlation 0.84 between the noise of
#   device vs reference and of host vs reference). The host path rebuilt with every sum and function in
#   f64 says how far each run is from exact over the first 1000 rows, mean row / row 989:
#     device 1.27e-5 / 5.6e-4    reference 1.38e-5 / 4.3e-4 (2.4e-4 with its routing recorded)
#     host 1.53e-5 / 3.7e-4      and the reference differs from its own recorded run by 3.8e-4 at row 880.
#   The device's error at 989 is an ordinary error in every single visit (2.0e-7 on the f64 run's
#   inputs; the host's is 2.5e-7) and it has the other sign than the reference's. So a rebuild that adds
#   in another order can land on either side of the bound there, and two did on the same day:
#     - one missed by 1.07e-3 on two rows, no routing decision different (exit 1);
#     - one sent position 932, visit 43 to expert 34 instead of 76: margin 1.3e-7, with 3.0e-7 of noise in
#       that decision's scores. Free-running 151 of 1286 rows were over the bound (1.0 at worst); with the
#       routing imposed the worst was 3.5e-4 (exit 3).
#   What moved the first of them was accuracy, not the bound: the GPU's own exp and tanh are off by up to
#   dozens of units in the last place (tanh near 0 by thousands), and the kernels now carry their own.
#
#   Speed, one GPU hold on a shared machine, the commit before this work -> after:
#     (load 6 of 32 cores; prompt figures include logits for every row)
#                        12 ids         54 ids         443 ids        1255 ids
#     prompt, ids/s      24.8 -> 71.7   44.7 -> 298    56.5 -> 373    57.3 -> 352
#     decode, tokens/s   6.9 -> 63.2    6.7 -> 62.1    6.2 -> 59.6    5.8 -> 57.4
#     8 sequences together, tokens/s over all: 26.7 -> 116 (examples/inkling2_batched_decode.rs)
#   A decoded token is one round trip (144 before) and 685 to 733 dispatches: 16 ms of device time, of which
#   the experts take 6, the projections 2.5, attention 1.3 and the head 0.8 (FERRIC_INKLING2_PROF=2).
#   The reference against itself, same file, same ids (max |d| / mean / argmax):
#     GPU one batch vs GPU micro-batch 16:   0 (12 ids) | 1.95 / 0.48 / 85 of 85 | 3.47 / 0.75 / 452 of 462 | 15.8 / 1.50 / 1266 of 1286
#     host flash vs host --noflash:          1.84 / 0.70 / 22 of 23 | 2.28 / 0.85 / 83 of 85 | 5.03 / 1.30 / 420 of 443 | 15.1 / 2.09 / 1252 of 1286
#   ferric vs the host kernels is the same size as those (1.9 / 1.7 / 5.3 / 17.0).
#   blocks (host rounding imitated), relative error of a layer visit, median / worst of 48:
#     1 id 1.1e-7 / 1.7e-4   12 ids 3.7e-4 / 2.8e-3   54 ids 9.3e-4 / 4.7e-3   443 ids 1.3e-3 / 5.9e-3
#     1255 ids 1.8e-3 / 7.6e-3 (a visit agrees to 1e-7 until an 8-bit code flips inside it); not
#     imitated: 4.0e-3 .. 8.0e-3 / 1.5e-2 .. 2.9e-2. Each visit's Q, K, V, bias directions and
#     attention output: ~2e-7 per token, on both sides of the 1024 window. Positions 20000.. (the
#     log-scaled q and r): full-attention visits 1.4e-3, against 1.4e-2 .. 2.5e-2 when the reference
#     is left at position 0.
#
# Measured 2026-12-27 on Inkling-2-Mini-IQ4_NL (M3 Ultra), the default path, four layers' Q8_0 experts now on the
# device and its other 20 expert layers (IQ4_NL) still on the host. Exit status 3:
#     routing imposed   12 / 54 / 443 / 1255 ids: 2.4e-5 / 1.7e-5 / 5.4e-4 / 5.4e-4, argmax on every row, greedy 32 of 32
#     free-running      the same for the first three; 1255 ids: 6.3e-1, 100 of 1286 rows over 1e-3 (argmax still on every
#                       row, greedy 32 of 32). One choice of 61,728 fell the other way on the same scores: position 1186,
#                       visit 36, margin 8.8e-6 with 1.7e-5 of noise in that decision's scores; 12 more followed from it.
#     And with those 20 on the device too, the same day: imposed 5.3e-4 at 443 and 1255 ids, free-running the same one
#     choice, 6.3e-1 and 100 rows; 61,728 choices on the reference's state, 1 other.
#   Decode-by-one and chunks of 37 vs one prefill: 0. UD-Q4_K_XL, the other file with Q8_0 experts, was not taken here.
#
# Environment: REF_DIR (default ~/kiln-engines/llama-ref: dumplogits, llama-tokenize,
# and inkling2_trace, which INKLING2_TRACE names when it is elsewhere), REF_ARGS,
# OUT (default a temp dir), GEN (default 32), REF_HOST_ONLY (1 = take the reference from
# INKLING2_TRACE with no device, host kernels only), GPU_LOCK (default ~/.local/bin/gpu-lock when
# it exists: the ref phase runs under it), GPU_LANE (default kiln-intelligence), INKLING2_TRACE,
# FERRIC_BIN (a built inkling2_logits), TOL (default 1e-3), DEC_TOL (default 1e-6), SCORE_TOL (default
# 1e-5, in selection scores: sigmoid + bias), PROMPTS (default
# all four), FERRIC_INKLING2_HOST (1 = the ferric phase on the host), FERRIC_INKLING2_PROF (1 = where
# the time went, in <prompt>.fer.err).
set -u -o pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
M="${1:-}"
[ -f "$M" ] || { echo "usage: $0 <Inkling-2-*.gguf> [ref|ferric|report|blocks ...]"; exit 2; }
shift
PHASES="${*:-ref ferric report}"
REF_DIR="${REF_DIR:-$HOME/kiln-engines/llama-ref}"
INKLING2_TRACE="${INKLING2_TRACE-$REF_DIR/inkling2_trace}"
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
PROMPTS="${PROMPTS:-short mid long window}"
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
# The routing imposed on ferric: the reference's when it was recorded, else the host path's, else none.
routes_of() { if [ -s "$OUT/$1.ref.rt" ]; then echo "$OUT/$1.ref.rt"; elif [ -s "$OUT/$1.host.rt" ]; then echo "$OUT/$1.host.rt"; fi; }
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
    REFTOOL="$REF_DIR/dumplogits"; REFARGS="${REF_ARGS:---ngl 99 --ubatch 16}"
    [ -x "$REFTOOL" ] || { echo "no $REFTOOL"; exit 2; }
  fi
  cat > "$OUT/ref.sh" <<EOS
set -u
for p in $PROMPTS; do
  "$REFTOOL" "$M" "\$(cat "$OUT/\$p.ids")" "$OUT/\$p.ref.bin" --gen $GEN $REFARGS > "$OUT/\$p.ref.out" 2> "$OUT/\$p.ref.err" || echo "reference failed on \$p"
  "$REFTOOL" "$M" "\$(cat "$OUT/\$p.ids")" "$OUT/\$p.refnf.bin" --gen $GEN $REFARGS --noflash > "$OUT/\$p.refnf.out" 2> "$OUT/\$p.refnf.err" || echo "reference (noflash) failed on \$p"
done
EOS
  # The same run once more with every routing decision recorded: what the arithmetic comparison imposes on
  # ferric. Reading the scores back splits the reference's graph, so fewer of its operations are fused and
  # its logits move a little (the report prints how much); this run's own logits go with its routing.
  if [ "${REF_HOST_ONLY:-0}" != 1 ] && [ -x "${INKLING2_TRACE:-}" ]; then
    cat >> "$OUT/ref.sh" <<EOS
for p in $PROMPTS; do
  "$INKLING2_TRACE" "$M" "\$(cat "$OUT/\$p.ids")" "$OUT/\$p.refrt.bin" --gen $GEN $REFARGS --router "$OUT/\$p.ref.rt" > "$OUT/\$p.refrt.out" 2> "$OUT/\$p.refrt.err" || echo "reference (routing recorded) failed on \$p"
done
EOS
  fi
  if [ -n "$GPU_LOCK" ] && [ -x "$GPU_LOCK" ]; then
    "$GPU_LOCK" run --lane "${GPU_LANE:-kiln-intelligence}" --job inkling2-ref -- bash "$OUT/ref.sh"
  else
    bash "$OUT/ref.sh"
  fi
  ;;
ferric|host)
  BIN="${FERRIC_BIN:-}"
  if [ -z "$BIN" ]; then
    (cd "$ROOT" && cargo build -q --release -p ferric-llama --example inkling2_logits) || exit 2
    BIN="${CARGO_TARGET_DIR:-$ROOT/target}/release/examples/inkling2_logits"
  fi
  for p in $PROMPTS; do ids_of "$p" > /dev/null; done
  if [ "$ph" = host ]; then
    # The same ids with the whole forward pass on the host, its routing recorded.
    for p in $PROMPTS; do echo "$OUT/$p.host $OUT/$p.ids --gen $GEN --record $OUT/$p.host.rt"; done > "$OUT/host.jobs"
    FERRIC_INKLING2_HOST=1 "$BIN" "$M" --jobs "$OUT/host.jobs" 2> "$OUT/host.log" || { echo "ferric (host) failed"; tail -3 "$OUT/host.log"; }
    for p in $PROMPTS; do echo "host   $p: $(grep -E '^(loaded|prompt:|decode:)' "$OUT/$p.host.err" | tr '\n' ' ')"; done
    continue
  fi
  # One load of the model for every case.
  for p in $PROMPTS; do
    rm -f "${OUT:?}/${p:?}.imp.bin"
    echo "$OUT/$p.fer $OUT/$p.ids --gen $GEN"
    echo "$OUT/$p.dec $OUT/$p.ids --chunk 1"
    # and in uneven chunks, so a chunk boundary falls inside the conv history and the window
    echo "$OUT/$p.chk $OUT/$p.ids --chunk 37"
    # once more with the routing recorded (which reads back every layer visit, so it is not the timed run)
    echo "$OUT/$p.rec $OUT/$p.ids --gen $GEN --record $OUT/$p.fer.rt"
    from="$(routes_of "$p")"
    [ -z "$from" ] || echo "$OUT/$p.imp $OUT/$p.ids --gen $GEN --impose $from --record $OUT/$p.imp.rt"
  done > "$OUT/fer.jobs"
  # The device path opens the GPU; FERRIC_INKLING2_HOST=1 does not.
  if [ "${FERRIC_INKLING2_HOST:-0}" != 1 ] && [ -n "$GPU_LOCK" ] && [ -x "$GPU_LOCK" ]; then
    "$GPU_LOCK" run --lane "${GPU_LANE:-kiln-intelligence}" --job inkling2-ferric -- "$BIN" "$M" --jobs "$OUT/fer.jobs" 2> "$OUT/fer.log"
  else
    "$BIN" "$M" --jobs "$OUT/fer.jobs" 2> "$OUT/fer.log"
  fi || { echo "ferric failed"; tail -3 "$OUT/fer.log"; }
  for p in $PROMPTS; do echo "ferric $p: $(grep -E '^(loaded|prompt|decode)' "$OUT/$p.fer.err" | tr '\n' ' ') | by one: $(grep '^prompt:' "$OUT/$p.dec.err")"; done
  ;;
report)
  FAILED=0; FREE=""; TOL="${TOL:-1e-3}"; DEC_TOL="${DEC_TOL:-1e-6}"; SCORE_TOL="${SCORE_TOL:-1e-5}"
  cmpl() { python3 "$CMP" "$@"; }
  # positions both runs fed the same token at: the prompt, then the greedy ids while they agree
  upto() { python3 -c 'import sys
a,b=sys.argv[1].split(","),sys.argv[2].split(",")
print(int(sys.argv[3])+next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b))-1))' "$1" "$2" "$3"; }
  RT() { python3 "$ROOT/scripts/qwen4exp_router.py" "$@" --k 8 --experts 128 --what "selection score" --limit "$SCORE_TOL" --list 12; }
  for p in $PROMPTS; do
    n="$(tr ',' '\n' < "$OUT/$p.ids" | wc -l | tr -d ' ')"
    nv="$(grep -o 'n_vocab=[0-9]*' "$OUT/$p.fer.out" | cut -d= -f2)"
    echo "== $p: $n ids"
    gf="$(genline "$OUT/$p.fer.out")"; gr="$(genline "$OUT/$p.ref.out")"; gn="$(genline "$OUT/$p.refnf.out")"
    if [ ! -s "$OUT/$p.ref.bin" ]; then echo "  FAIL: no reference output for $p (run the ref phase)"; FAILED=1; continue; fi
    echo " ferric routing for itself:"
    cmpl "$OUT/$p.fer.bin" "$OUT/$p.ref.bin" "$nv" "  ferric vs reference          " --prompt "$n" --gen-a "$gf" --gen-b "$gr" --rows "$OUT/$p.rows.tsv" --tol "$TOL" || FREE="$FREE $p"
    cmpl "$OUT/$p.fer.bin" "$OUT/$p.refnf.bin" "$nv" "  ferric vs reference --noflash" --prompt "$n" --gen-a "$gf" --gen-b "$gn" --tol "$TOL" || FREE="$FREE $p"
    if [ -s "$OUT/$p.host.bin" ]; then
      cmpl "$OUT/$p.fer.bin" "$OUT/$p.host.bin" "$nv" "  device vs host               " --prompt "$n" --gen-a "$gf" --gen-b "$(genline "$OUT/$p.host.out")" --tol "$TOL" || FREE="$FREE $p"
    fi
    cmpl "$OUT/$p.dec.bin" "$OUT/$p.fer.bin" "$nv" "  decode-by-one vs prefill     " --tol "$DEC_TOL" > "$OUT/$p.a" || FAILED=1; sed "s/ (row counts differ[^)]*)//" "$OUT/$p.a"
    cmpl "$OUT/$p.chk.bin" "$OUT/$p.fer.bin" "$nv" "  chunks of 37 vs prefill      " --tol "$DEC_TOL" > "$OUT/$p.a" || FAILED=1; sed "s/ (row counts differ[^)]*)//" "$OUT/$p.a"
    cmp "$OUT/$p.rec.bin" "$OUT/$p.fer.bin" || { echo "  FAIL: recording the routing changed ferric's logits"; FAILED=1; }
    from="$(routes_of "$p")"
    if [ -z "$from" ] || [ ! -s "$OUT/$p.imp.bin" ]; then
      echo "  FAIL: no routing was recorded to impose (INKLING2_TRACE in the ref phase, or the host phase)"; FAILED=1
    else
      case "$from" in *.ref.rt) who=reference; gw="$gr" ;; *) who="host path"; gw="$(genline "$OUT/$p.host.out")" ;; esac
      gi="$(genline "$OUT/$p.imp.out")"
      echo " the $who's routing imposed on ferric:"
      cmpl "$OUT/$p.imp.bin" "$OUT/$p.ref.bin" "$nv" "  ferric vs reference          " --prompt "$n" --gen-a "$gi" --gen-b "$gr" --tol "$TOL" || FAILED=1
      if [ -s "$OUT/$p.refrt.bin" ]; then
        gq="$(genline "$OUT/$p.refrt.out")"
        cmpl "$OUT/$p.imp.bin" "$OUT/$p.refrt.bin" "$nv" "  ferric vs the recorded run   " --prompt "$n" --gen-a "$gi" --gen-b "$gq" --tol "$TOL" || FAILED=1
      fi
      RT "$OUT/$p.imp.rt" "$from" --imposed --upto "$(upto "$gi" "$gw" "$n")" --label "  what ferric would have chosen on the $who's state" > "$OUT/$p.a" || FAILED=1; cat "$OUT/$p.a"
      # A choice ferric makes anyway is not touched by imposing it, so without a difference the two runs are one.
      if grep -q ' 0 differ ' "$OUT/$p.a"; then
        cmp "$OUT/$p.imp.bin" "$OUT/$p.fer.bin" && echo "  no choice differs, and the run with the routing imposed is the free-running one byte for byte" || { echo "  FAIL: imposing choices ferric makes anyway changed its logits"; FAILED=1; }
      fi
      echo " ferric's own routing against the $who's:"
      RT "$OUT/$p.fer.rt" "$from" --upto "$(upto "$gf" "$gw" "$n")" --label "  free-running" || FAILED=1
    fi
    echo " the reference against itself:"
    [ ! -s "$OUT/$p.refrt.bin" ] || cmpl "$OUT/$p.ref.bin" "$OUT/$p.refrt.bin" "$nv" "  reference vs its recorded run" --prompt "$n" --gen-a "$gr" --gen-b "$(genline "$OUT/$p.refrt.out")"
    cmpl "$OUT/$p.ref.bin" "$OUT/$p.refnf.bin" "$nv" "  reference vs its --noflash   " --prompt "$n" --gen-a "$gr" --gen-b "$gn"
  done
  FREE="$(printf '%s\n' $FREE | sort -u | tr '\n' ' ')"
  if [ "$FAILED" != 0 ]; then echo "FAIL (see above)"; exit 1; fi
  echo "PASS with the routing imposed: every row within $TOL of the reference, argmax and greedy ids identical; every expert choice ferric makes differently is a near-tie (margin <= $SCORE_TOL); decode-by-one equals prefill"
  if [ -n "${FREE// /}" ]; then
    echo "NOT A PASS free-running: routing for itself, ferric is NOT within $TOL of the reference on: $FREE(the rows are counted above; a near-tie went the other way there)"; exit 3
  fi
  echo "PASS free-running: the same bound holds on every prompt with ferric choosing its own experts"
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
