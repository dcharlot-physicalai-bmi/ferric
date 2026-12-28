#!/usr/bin/env bash
# Qwen4's next-N draft block (blk.40, nextn.*) on ferric vs the reference's draft ("MTP") context,
# on identical token ids, and what drafting does to ferric's own greedy output.
#
#   scripts/qwen4exp_draft_vs_reference.sh <Qwen4-*-00001-of-0000N.gguf> <qwen4exp_mtp binary> [reference dir, default ~/kiln-engines/llama-ref]
#
# <qwen4exp_mtp binary> is crates/ferric-llama/examples/refgen/qwen4exp_mtp.cpp built against the
# reference's libraries. It runs the trunk and the draft context on the GPU backend fed one token
# per micro-batch, feeds the draft context the way the reference's speculative driver does
# (token p with the trunk's wide residual of p - 1), and writes the draft block's logits at every
# prompt position, then a chain of 4 draft steps, and the trunk residuals it used.
#
# For each prompt (6, ~45, ~500 ids):
#   1. ferric's draft block on the REFERENCE's trunk residuals: the block alone, on identical
#      inputs. This is the comparison the block is held to.
#   2. ferric's draft block on ferric's own trunk, pairs fed one at a time: the whole path. The
#      trunk routes for itself here, so on a long prompt its residuals drift from the reference's
#      as scripts/qwen4exp_vs_reference.sh describes, and the block inherits that.
#   3. (the two longer prompts) 96 greedy tokens without drafting and with 1, 2 and 3 drafts per
#      pass: the ids must be identical; prints how many drafts were accepted and both speeds.
# GPU steps go through gpu-lock when it is installed, one hold for everything (set Q4_HOLD=0 when
# the caller already holds it). Q4_TMP names where the dumps go.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
M="${1:-}"; MTP="${2:-}"; REF="${3:-$HOME/kiln-engines/llama-ref}"
[ -f "$M" ] && [ -x "$MTP" ] && [ -x "$REF/llama-tokenize" ] || { echo "usage: $0 <model-00001-of-0000N.gguf> <qwen4exp_mtp binary> [ref dir with llama-tokenize]"; exit 2; }
BIN="${CARGO_TARGET_DIR:-$ROOT/target}/release/examples/qwen4exp_draft"
[ -x "$BIN" ] || { echo "build first: cargo build --release -p ferric-llama --example qwen4exp_draft"; exit 2; }
T="$(mktemp -d "${Q4_TMP:-${TMPDIR:-/tmp}}/q4draft.XXXXXX")" || exit 2
trap 'rm -rf "${T:?}"' EXIT
GPU=(); [ "${Q4_HOLD:-1}" = 1 ] && [ -x "$HOME/.local/bin/gpu-lock" ] && GPU=("$HOME/.local/bin/gpu-lock" run --lane kiln-intelligence --job qwen4-draft --)
CMP="$ROOT/scripts/qwen4exp_compare.py"
P1="The capital of France is"
P2="Water is made of two hydrogen atoms and one oxygen atom. When it freezes it expands, which is why ice floats. The boiling point at sea level is one hundred degrees Celsius, and it falls as you climb a mountain because"
P3=""; for i in 1 2 3 4 5 6 7; do P3="$P3 $P2 A river starts as rain or melting snow, gathers in streams, and runs downhill to a lake or the sea. Number $i."; done
PROMPTS=("$P1" "$P2" "$P3")
K=4; k=0
: > "$T/gpu.sh"
for P in "${PROMPTS[@]}"; do
  k=$((k+1))
  "$REF/llama-tokenize" -m "$M" -p "$P" --ids --log-disable 2>/dev/null | tail -1 | tr -d '[] ' > "$T/ids$k"
  [ -s "$T/ids$k" ] || { echo "tokenize failed for prompt $k"; exit 2; }
  {
    echo "\"$MTP\" \"$M\" \"\$(cat \"$T/ids$k\")\" \"$T/ref$k.bin\" --draft $K --h \"$T/h$k.bin\" 2>/dev/null | tail -3 > \"$T/ref$k.out\""
    echo "\"$BIN\" \"$M\" \"@$T/ids$k\" \"$T/a$k.bin\" --draft $K --h-from \"$T/h$k.bin\" > \"$T/a$k.out\" 2> \"$T/a$k.err\""
    echo "\"$BIN\" \"$M\" \"@$T/ids$k\" \"$T/b$k.bin\" --draft $K --step > \"$T/b$k.out\" 2> \"$T/b$k.err\""
    [ $k = 1 ] || echo "\"$BIN\" \"$M\" \"@$T/ids$k\" --spec 96 --k 1,2,3 > \"$T/s$k.out\" 2> \"$T/s$k.err\"; echo \$? > \"$T/s$k.rc\""
  } >> "$T/gpu.sh"
done
${GPU[@]+"${GPU[@]}"} bash "$T/gpu.sh"
fail=0; k=0
val() { sed -n "s/^$1=//p" "$2"; }
for P in "${PROMPTS[@]}"; do
  k=$((k+1))
  N=$(tr ',' '\n' < "$T/ids$k" | grep -c .)
  NV="$(sed -n 's/^n_vocab=\([0-9]*\).*/\1/p' "$T/ref$k.out")"
  [ -n "$NV" ] || { echo "the reference's draft context failed on prompt $k"; exit 2; }
  [ -n "$(val draft "$T/a$k.out")" ] && [ -n "$(val draft "$T/b$k.out")" ] || { echo "ferric failed on prompt $k:"; tail -4 "$T/a$k.err" "$T/b$k.err"; exit 2; }
  echo "prompt $k: $N ids; rows: the draft block at each of $N prompt positions, then a chain of $K"
  echo " ferric's draft block on the reference's trunk residuals:"
  grep -h '^trunk residual' "$T/a$k.err" | sed 's/^/  (ferric /; s/$/)/'
  python3 "$CMP" "$NV" "$T/ref$k.bin" "$T/a$k.bin" $((N+1)) "  draft block vs ref GPU-1" || fail=1
  d="$(val draft "$T/ref$k.out")"; a="$(val draft "$T/a$k.out")"
  echo "  the trunk's token after the prompt: ref $(val id_last "$T/ref$k.out"), ferric $(val id_last "$T/a$k.out"); draft chain: ref $d, ferric $a: $([ "$d" = "$a" ] && echo identical || echo DIFFERENT)"
  [ "$d" = "$a" ] && [ "$(val id_last "$T/ref$k.out")" = "$(val id_last "$T/a$k.out")" ] || fail=1
  echo " ferric's draft block on ferric's own trunk, pairs fed one at a time (not a pass condition on its own):"
  python3 "$CMP" "$NV" "$T/ref$k.bin" "$T/b$k.bin" $((N+1)) "  draft block vs ref GPU-1" || true
  echo "  draft chain: ref $d, ferric $(val draft "$T/b$k.out")"
  if [ -f "$T/s$k.rc" ]; then
    echo " generation, without and with drafting:"
    grep -v '^gen' "$T/s$k.out" | sed 's/^/  /'
    [ "$(cat "$T/s$k.rc")" = 0 ] || { fail=1; tail -3 "$T/s$k.err"; }
  fi
done
[ $fail = 0 ] && echo "PASS (ferric's draft block on the reference's trunk residuals vs the reference's draft context; greedy ids with drafting identical to without)" || echo "FAIL"
exit $fail
