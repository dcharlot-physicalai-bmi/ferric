#!/usr/bin/env bash
# LFM3 on ferric vs the reference (llama.cpp built from the snapshot that knows lfm3), on identical
# token ids: every prompt position and a greedy continuation, full vocabulary rows.
#
#   scripts/lfm3_vs_reference.sh <LFM3-*.gguf> [reference dir, default ~/kiln-engines/llama-ref]
#
# Three prompts: 6 ids, ~60 ids, and ~420 ids (longer than the 256-token window, so the windowed
# layers really mask). For each: reference on Metal (and on CPU, as a yardstick), ferric in one prefill, ferric one token at a time.
# GPU steps go through gpu-lock when it is installed.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
M="${1:-}"; REF="${2:-$HOME/kiln-engines/llama-ref}"
[ -f "$M" ] && [ -x "$REF/dumplogits" ] || { echo "usage: $0 <model.gguf> [ref dir with dumplogits, llama-tokenize]"; exit 2; }
BIN="${CARGO_TARGET_DIR:-$ROOT/target}/release/examples/lfm3_logits"
[ -x "$BIN" ] || { echo "build first: cargo build --release -p ferric-llama --example lfm3_logits"; exit 2; }
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
GPU=(); [ -x "$HOME/.local/bin/gpu-lock" ] && GPU=("$HOME/.local/bin/gpu-lock" run --lane kiln-intelligence --job lfm3-check --)
P1="The capital of France is"
P2="Water is made of two hydrogen atoms and one oxygen atom. When it freezes it expands, which is why ice floats. The boiling point at sea level is one hundred degrees Celsius, and it falls as you climb a mountain because"
P3=""; for i in 1 2 3 4 5 6 7; do P3="$P3 $P2 A river starts as rain or melting snow, gathers in streams, and runs downhill to a lake or the sea. Number $i."; done
GEN=32; fail=0; k=0
for P in "$P1" "$P2" "$P3"; do
  k=$((k+1))
  IDS="$("$REF/llama-tokenize" -m "$M" -p "$P" --ids --log-disable 2>/dev/null | tail -1 | tr -d '[] ')"
  N=$(echo "$IDS" | tr ',' '\n' | grep -c .)
  [ "$N" -gt 0 ] || { echo "tokenize failed for prompt $k"; exit 2; }
  # The reference on Metal multiplies f32 activations by the dequantised weights, as ferric does.
  # Its CPU path first rounds every activation to 8 bits (ggml's vec_dot for K-quants), so on a
  # quantised file CPU-vs-Metal is the reference's own spread: printed as the yardstick.
  "$REF/dumplogits" "$M" "$IDS" "$T/cpu$k.bin" --gen $GEN --ngl 0 >/dev/null 2>&1
  R="$("${GPU[@]}" "$REF/dumplogits" "$M" "$IDS" "$T/ref$k.bin" --gen $GEN --ngl 99 --ubatch 1 2>/dev/null | tail -2)"
  NV="$(echo "$R" | sed -n 's/^n_vocab=\([0-9]*\).*/\1/p')"; RG="$(echo "$R" | sed -n 's/^gen=//p')"
  [ -n "$NV" ] || { echo "reference failed on prompt $k"; exit 2; }
  A="$("${GPU[@]}" "$BIN" "$M" "$IDS" "$T/a$k.bin" --gen $GEN | sed -n 's/^gen=//p')"
  B="$("${GPU[@]}" "$BIN" "$M" "$IDS" "$T/b$k.bin" --gen $GEN --step | sed -n 's/^gen=//p')"
  echo "prompt $k: $N ids"
  python3 "$ROOT/scripts/logits_vs_reference.py" "$NV" "$T/ref$k.bin" "$T/cpu$k.bin" "  reference CPU vs its Metal " || true
  python3 "$ROOT/scripts/logits_vs_reference.py" "$NV" "$T/ref$k.bin" "$T/a$k.bin" "  ferric prefill vs reference" || fail=1
  python3 "$ROOT/scripts/logits_vs_reference.py" "$NV" "$T/ref$k.bin" "$T/b$k.bin" "  ferric stepped vs reference" || fail=1
  python3 "$ROOT/scripts/logits_vs_reference.py" "$NV" "$T/a$k.bin"   "$T/b$k.bin" "  ferric stepped vs prefill"   || fail=1
  [ "$A" = "$RG" ] && echo "  greedy $GEN ids: prefill run identical to reference" || { echo "  greedy differs: ref $RG"; echo "                 ours $A"; fail=1; }
  [ "$B" = "$RG" ] && echo "  greedy $GEN ids: stepped run identical to reference" || { echo "  greedy differs (stepped): $B"; fail=1; }
done
[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
