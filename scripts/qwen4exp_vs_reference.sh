#!/usr/bin/env bash
# Qwen4 (qwen4exp) on ferric vs the reference (llama.cpp built from the snapshot that knows
# qwen4exp), on identical token ids: every prompt position and a greedy continuation, full
# vocabulary rows.
#
#   scripts/qwen4exp_vs_reference.sh <Qwen4-*-00001-of-0000N.gguf> [qwen4exp_layers binary] [reference dir]
#
# The reference dir is ~/kiln-engines/llama-ref unless named, and qwen4exp_layers is looked for there.
# It is crates/ferric-llama/examples/refgen/qwen4exp_layers.cpp built
# against the reference's libraries (the build line is at the top of that file). It is the
# reference with a tensor callback that records which experts every block routed every position
# to, and it writes the logits of that same run.
#
# WHICH REFERENCE. The reference has three numerically different ways through the same model:
#   - GPU, one token per micro-batch (--ngl 99 --ubatch 1): matrix-vector kernels with float
#     activations, as ferric computes. THIS is the run ferric is held to ("ref GPU-1").
#   - GPU, the prompt as one batch (--ngl 99): its batched matmul kernels work in half precision.
#   - CPU (--ngl 0): every activation is quantised to 8 bits before a matmul with a quantised
#     weight (ggml's vec_dot_type: Q8_0 for Q8_0 weights, Q8_K for the K and IQ formats, BF16 for
#     BF16).
# The second and third are printed in brackets with their differences from the first, so the
# size of "the reference disagreeing with itself" is on the page next to ferric's difference.
#
# WHY THE ROUTING IS IMPOSED. Every block routes every position to the 8 best of 256 experts. That
# is a discontinuity: two runs that agree to six digits pick different experts wherever two router
# probabilities are that close, differ in the first digit on that row, and never meet again (the
# changed row is in every later row's state, and causes more flips). On a few hundred tokens it
# happens to any two runs, ferric's own prefill and one-token paths included. So the arithmetic is
# compared with the reference's routing imposed on ferric (FERRIC_Q4_ROUTES_FROM: the experts are
# given, the weights are still ferric's own router probabilities), which keeps the runs comparable
# to the last row and leaves everything but the choice under test.
#
# WHAT IS SAID ABOUT ROUTING ITSELF (scripts/qwen4exp_router.py, which explains the terms). Both
# sides record every decision's router logits and own pick. Three comparisons are printed:
#   - ferric with the reference's routing imposed, what it WOULD have picked: every decision is
#     made on the reference's state, so every pick that differs has to be a near-tie. A pick that
#     differs at a margin above 0.02 router logits FAILS the gate.
#   - ferric routing for itself against the reference: how many decisions differ, the ones made
#     before any upstream difference (also held to the 0.02 margin), the rest for size, and the
#     logit drift that results.
#   - the reference's batched GPU path against its one-token path: the same numbers, so the size
#     of the reference parting from itself is next to ferric's. Not a pass condition.
#
# Prompts: 6 ids, ~45 ids, ~500 ids, and (unless Q4_LONG=0) ~2,800 ids. The first three never
# hold more than 512 complete selector blocks, so attention is plain causal attention there on
# both sides; only the long one makes the selector drop blocks (from position 2,051 on). For each:
# ferric in one call (fed in passes of 1,024 rows) and ferric one token at a time (the long
# prompt: chunks of 1,000, then the last 60 ids singly, so the chunk shape and the decode shape
# both cross the selector). The long prompt's dumps keep rows from position 2,000 on.
#
# A generated row is compared only while both runs fed the same tokens (qwen4exp_compare.py).
# GPU steps go through gpu-lock when it is installed, one hold per prompt (Q4_HOLD=0 when the
# caller already holds it). Q4_ONLY="2 4" runs only those prompts; Q4_CPU=0 leaves out the
# reference's CPU run (slow on the long prompt); Q4_TMP names where the dumps go (the long
# prompt's are several GB).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
M="${1:-}"; REF="${3:-$HOME/kiln-engines/llama-ref}"; LAYERS="${2:-$REF/qwen4exp_layers}"
[ -f "$M" ] && [ -x "$LAYERS" ] && [ -x "$REF/dumplogits" ] || { echo "usage: $0 <model-00001-of-0000N.gguf> [qwen4exp_layers binary] [ref dir with dumplogits, llama-tokenize, qwen4exp_layers]"; exit 2; }
BIN="${CARGO_TARGET_DIR:-$ROOT/target}/release/examples/qwen4exp_logits"
[ -x "$BIN" ] || { echo "build first: cargo build --release -p ferric-llama --example qwen4exp_logits"; exit 2; }
T="$(mktemp -d "${Q4_TMP:-${TMPDIR:-/tmp}}/q4cmp.XXXXXX")" || exit 2
trap 'rm -rf "${T:?}"' EXIT
GPU=(); [ "${Q4_HOLD:-1}" = 1 ] && [ -x "$HOME/.local/bin/gpu-lock" ] && GPU=("$HOME/.local/bin/gpu-lock" run --lane kiln-intelligence --job qwen4-check --)
CMP="$ROOT/scripts/qwen4exp_compare.py"; ROUTES="$ROOT/scripts/qwen4exp_routes.py"; RT="$ROOT/scripts/qwen4exp_router.py"
P1="The capital of France is"
P2="Water is made of two hydrogen atoms and one oxygen atom. When it freezes it expands, which is why ice floats. The boiling point at sea level is one hundred degrees Celsius, and it falls as you climb a mountain because"
P3=""; for i in 1 2 3 4 5 6 7; do P3="$P3 $P2 A river starts as rain or melting snow, gathers in streams, and runs downhill to a lake or the sea. Number $i."; done
P4=""; for i in $(seq 1 38); do P4="$P4 $P2 A river starts as rain or melting snow, gathers in streams, and runs downhill to a lake or the sea. Number $i."; done
PROMPTS=("$P1" "$P2" "$P3"); [ "${Q4_LONG:-1}" = 0 ] || PROMPTS+=("$P4")
gen() { sed -n 's/^gen=//p' "$1"; }
same() { python3 -c 'import sys
a,b=sys.argv[1].split(","),sys.argv[2].split(",")
i=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
print("identical" if i is None and len(a)==len(b) else "identical for the first %d, then %s vs %s" % (i,a[i],b[i]))' "$1" "$2"; }
# positions both runs fed the same token at: the prompt, then the greedy ids while they agree
upto() { python3 -c 'import sys
a,b=sys.argv[1].split(","),sys.argv[2].split(",")
print(int(sys.argv[3])+next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b))-1))' "$1" "$2" "$N"; }
GEN=32; fail=0; k=0
for P in "${PROMPTS[@]}"; do
  k=$((k+1))
  case " ${Q4_ONLY:-1 2 3 4} " in *" $k "*) ;; *) continue ;; esac
  "$REF/llama-tokenize" -m "$M" -p "$P" --ids --log-disable 2>/dev/null | tail -1 | tr -d '[] ' > "$T/ids$k"
  IDS="$(cat "$T/ids$k")"
  N=$(tr ',' '\n' < "$T/ids$k" | grep -c .)
  [ "$N" -gt 0 ] || { echo "tokenize failed for prompt $k"; exit 2; }
  FROM=0; STEP="--step"; LONG=0
  [ "$N" -gt 2100 ] && { FROM=2000; STEP="--chunk 1000 --tail 60"; LONG=1; }
  rm -f "${T:?}"/routes-*.txt "${T:?}"/*.rt "${T:?}"/*.out "${T:?}"/*.err
  # one GPU hold: the reference (routing recorded), its batched path, then ferric with the
  # reference's routing imposed (prefill, stepped) and routing for itself (prefill, stepped)
  cat > "$T/gpu$k.sh" <<EOF
QWEN4_NGL=99 QWEN4_UBATCH=1 QWEN4_ROUTES="$T/routes-ref.txt" QWEN4_ROUTER="$T/router-ref.rt" "$LAYERS" "$M" "$IDS" --out "$T/refg.bin" --gen $GEN 2>/dev/null | tail -2 > "$T/refg.out"
QWEN4_NGL=99 QWEN4_ROUTER="$T/router-refp.rt" "$LAYERS" "$M" "$IDS" --out "$T/refp.bin" --gen $GEN 2>/dev/null | tail -2 > "$T/refp.out"
FERRIC_Q4_ROUTES_FROM="$T/routes-ref.txt" FERRIC_Q4_ROUTER="$T/router-a.rt" "$BIN" "$M" "@$T/ids$k" "$T/a.bin" --gen $GEN --from $FROM > "$T/a.out" 2> "$T/a.err"
FERRIC_Q4_ROUTES_FROM="$T/routes-ref.txt" "$BIN" "$M" "@$T/ids$k" "$T/b.bin" --gen $GEN --from $FROM $STEP > "$T/b.out" 2> "$T/b.err"
FERRIC_Q4_ROUTES="$T/routes-c.txt" FERRIC_Q4_ROUTER="$T/router-c.rt" "$BIN" "$M" "@$T/ids$k" "$T/c.bin" --gen $GEN --from $FROM > "$T/c.out" 2> "$T/c.err"
[ $LONG = 1 ] || FERRIC_Q4_ROUTES="$T/routes-d.txt" "$BIN" "$M" "@$T/ids$k" "$T/d.bin" --gen $GEN --from $FROM $STEP > "$T/d.out" 2> "$T/d.err"
EOF
  ${GPU[@]+"${GPU[@]}"} bash "$T/gpu$k.sh"
  [ "${Q4_CPU:-1}" = 0 ] || "$REF/dumplogits" "$M" "$IDS" "$T/refc.bin" --gen $GEN --ngl 0 2>/dev/null | tail -2 > "$T/refc.out"
  NV="$(sed -n 's/^n_vocab=\([0-9]*\).*/\1/p' "$T/refg.out")"
  RG="$(gen "$T/refg.out")"; A="$(gen "$T/a.out")"; B="$(gen "$T/b.out")"; C="$(gen "$T/c.out")"; RP="$(gen "$T/refp.out")"
  [ -n "$NV" ] && [ -n "$RG" ] && [ -s "$T/routes-ref.txt" ] || { echo "reference (GPU, one token per micro-batch, routing recorded) failed on prompt $k"; exit 2; }
  [ -n "$A" ] && [ -n "$B" ] && [ -n "$C" ] || { echo "ferric failed on prompt $k:"; tail -4 "$T/a.err" "$T/b.err" "$T/c.err"; exit 2; }
  if [ "$FROM" -gt 0 ]; then
    # the reference tools write every row: keep the rows ferric wrote
    for r in refg refp refc; do [ -f "$T/$r.bin" ] || continue; tail -c +$((FROM*NV*4+1)) "$T/$r.bin" > "$T/$r.cut" && mv "$T/$r.cut" "$T/$r.bin"; done
  fi
  PR=$((N-FROM))
  echo "prompt $k: $N ids (rows from position $FROM; ferric: $(grep -h 'ids in\|decode steps' "$T/a.err" | tr '\n' ' '))"
  grep -h '^selector:' "$T/a.err" | sed 's/^/ /'
  echo " the reference's routing imposed on ferric:"
  python3 "$CMP" "$NV" "$T/refg.bin" "$T/a.bin" $PR "  ferric prefill vs ref GPU-1" || fail=1
  python3 "$CMP" "$NV" "$T/refg.bin" "$T/b.bin" $PR "  ferric stepped vs ref GPU-1" || fail=1
  python3 "$CMP" "$NV" "$T/a.bin"    "$T/b.bin" $PR "  ferric stepped vs prefill" || fail=1
  g="$(same "$RG" "$A")"; echo "  greedy $GEN ids, ferric prefill vs ref GPU-1: $g"; [ "$g" = identical ] || fail=1
  g="$(same "$RG" "$B")"; echo "  greedy $GEN ids, ferric stepped vs ref GPU-1: $g"; [ "$g" = identical ] || fail=1
  python3 "$RT" "$T/router-a.rt" "$T/router-ref.rt" --imposed --upto $(upto "$RG" "$A") --label "  routing ferric would have chosen, vs ref GPU-1" || fail=1
  echo " ferric routing for itself (not a pass condition, see the head of this script):"
  python3 "$CMP" "$NV" "$T/refg.bin" "$T/c.bin" $PR "  ferric prefill vs ref GPU-1" || true
  python3 "$RT" "$T/router-c.rt" "$T/router-ref.rt" --upto $(upto "$RG" "$C") --label "  routing, ferric prefill vs ref GPU-1" || fail=1
  echo "  greedy $GEN ids, ferric prefill vs ref GPU-1: $(same "$RG" "$C")"
  if [ $LONG = 0 ]; then
    python3 "$CMP" "$NV" "$T/c.bin" "$T/d.bin" $PR "  ferric stepped vs prefill" || true
    echo "  expert routing, ferric stepped vs prefill: $(python3 "$ROUTES" "$T/routes-c.txt" "$T/routes-d.txt" | sed '2,$s/^/  /')"
    echo "  greedy $GEN ids, ferric stepped vs prefill: $(same "$C" "$(gen "$T/d.out")")"
  fi
  echo " the reference against itself:"
  python3 "$CMP" "$NV" "$T/refg.bin" "$T/refp.bin" $PR "  (ref GPU batch vs ref GPU-1)" || true
  [ "${Q4_CPU:-1}" = 0 ] || python3 "$CMP" "$NV" "$T/refg.bin" "$T/refc.bin" $PR "  (ref CPU vs ref GPU-1)" || true
  python3 "$RT" "$T/router-refp.rt" "$T/router-ref.rt" --upto $(upto "$RG" "$RP") --label "  (routing, ref GPU batch vs ref GPU-1)" || true
  echo "  (greedy $GEN ids, ref GPU batch vs ref GPU-1: $(same "$RG" "$RP"))"
  [ "${Q4_CPU:-1}" = 0 ] || echo "  (greedy $GEN ids, ref CPU vs ref GPU-1: $(same "$RG" "$(gen "$T/refc.out")"))"
  rm -f "${T:?}"/*.bin
done
[ $fail = 0 ] && echo "PASS (ferric, the reference's routing imposed, vs the reference's GPU backend fed one token per micro-batch; every routing decision ferric makes differently on matching state is a near-tie)" || echo "FAIL"
exit $fail
