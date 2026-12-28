#!/usr/bin/env bash
# Mixture-of-experts weights that stay in the model file, against the packed path, on Qwen4
# (qwen4exp). Everything is compared to the last bit.
#
#   scripts/file_experts_check.sh <Qwen4-*-00001-of-0000N.gguf> [budget MB, default 6144] [tokens, default 48]
#
# 1. Every expert of every block, both ways, 1 row and 16 (FE_CHECK=0 leaves it out).
# 2. The whole model on three prompts, greedy, one process per way of holding the weights:
#      packed          read, repacked, uploaded: what a run without --file-weights does
#      file            spans of the file, no bound
#      file, evicted   the same, every weight page pushed out of memory before the first token
#      bounded         at most <budget> MB held as device buffers
#      bounded, short  the same, everything pushed out first, and the pages of whatever is let go pushed
#                      out before the next token, so it is read from the drive again: a machine with no
#                      room for more than the bound
#    Each prints the text, its speed, and what the process is charged. All five must give the same
#    ids and the same bits in every logits row.
#
# BOTH TAKE THE HOST PATH (FERRIC_Q4_HOST=1, set below). Without it a run takes the path its weights call for: from
# the device when they all fit in memory, from the host when they stay in the file. Those two paths sum in a
# different order and differ in the last digits, so packed and in-file weights are the same to the bit only on one
# path. How far the two paths are apart is measured elsewhere (scripts/qwen4exp_vs_reference.sh holds both to the
# reference).
#
# The arms run one after the other in one hold of the GPU lock where that is installed (FE_HOLD=0
# when the caller holds it already). Exit 0 when everything is identical.
set -u
export FERRIC_Q4_HOST=1
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
M="${1:-}"; BUDGET="${2:-6144}"; N="${3:-48}"
BIN="${FE_BIN:-${CARGO_TARGET_DIR:-$ROOT/target}/release/examples/file_experts}"
[ -f "$M" ] && [ -x "$BIN" ] || { echo "usage: $0 <model-00001-of-0000N.gguf> [budget MB] [tokens]   (build first: cargo build --release -p ferric-llama --example file_experts)"; exit 2; }
if [ "${FE_HOLD:-1}" = 1 ] && [ -x "$HOME/.local/bin/gpu-lock" ]; then
  FE_HOLD=0 exec "$HOME/.local/bin/gpu-lock" run --lane kiln-intelligence --job file-experts -- bash "$0" "$@"
fi
T="$(mktemp -d "${TMPDIR:-/tmp}/fileexp.XXXXXX")" || exit 2
trap 'rm -rf "${T:?}"' EXIT
fail=0
if [ "${FE_CHECK:-1}" = 1 ]; then echo "every expert, packed against in the file:"; "$BIN" "$M" check || fail=1; fi
arm() { # $1 label, rest: arguments
  local label="$1"; shift
  echo "$label:"
  "$BIN" "$M" gen "$N" "$@" > "$T/$label.txt" 2>&1 || { echo "  this run failed:"; tail -5 "$T/$label.txt"; fail=1; return; }
  if [ "$label" = packed ]; then grep '^  ' "$T/$label.txt"; else grep '^  ' "$T/$label.txt" | grep -v '^    text:'; fi
}
arm packed --packed
arm file
arm evicted --evict
arm bounded --budget "$BUDGET"
arm short --budget "$BUDGET" --short
echo "against the packed run:"
for a in file evicted bounded short; do
  for what in "ids" "logits-bits"; do
    p="$(sed -n "s/^$what=//p" "$T/packed.txt")"; q="$(sed -n "s/^$what=//p" "$T/$a.txt" 2>/dev/null)"
    if [ -n "$p" ] && [ "$p" = "$q" ]; then echo "  $a: $what identical"; else echo "  $a: $what DIFFER"; fail=1; fi
  done
done
[ $fail = 0 ] && echo PASS || echo FAIL
exit $fail
