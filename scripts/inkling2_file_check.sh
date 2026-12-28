#!/usr/bin/env bash
# Inkling 2's experts read from the model file, against the packed path: every logits row of every prompt
# position and generated step, byte for byte, and what each way takes.
#
#   scripts/inkling2_file_check.sh <Inkling-2-Mini-*.gguf> [budget MB, default 4096]
#
# Prompts of 12, 58 and 420 ids, 48 greedy tokens each (the example is examples/inkling2_logits.rs), packed, from
# the file with no bound, and held to <budget> MB of weights. Exit 0 when all are identical. Run it under gpu-lock.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
M="${1:-}"; BUDGET="${2:-4096}"
BIN="${INK_BIN:-${CARGO_TARGET_DIR:-$ROOT/target}/release/examples/inkling2_logits}"
[ -f "$M" ] && [ -x "$BIN" ] || { echo "usage: $0 <model.gguf> [budget MB]   (build first: cargo build --release -p ferric-llama --example inkling2_logits)"; exit 2; }
T="$(mktemp -d "${TMPDIR:-/tmp}/inkfile.XXXXXX")" || exit 2
trap 'rm -rf "${T:?}"' EXIT
seq -s, 1000 31 1341 | sed 's/,$//' > "$T/12"; seq -s, 1000 7 1400 | sed 's/,$//' > "$T/58"; seq -s, 2000 11 6609 | sed 's/,$//' > "$T/420"
run() { # $1 label, rest: environment
  local label="$1"; shift; mkdir "$T/$label"
  for p in 12 58 420; do echo "$T/$label/$p $T/$p --gen 48"; done > "$T/$label/jobs"
  env FERRIC_INKLING2_PROF=1 "$@" "$BIN" "$M" --jobs "$T/$label/jobs" > "$T/$label/log" 2>&1 || { echo "$label: this run failed:"; tail -5 "$T/$label/log"; exit 1; }
  for p in 12 58 420; do echo "  $label, $(grep -h '^prompt:' "$T/$label/$p.err"); $(grep -h '^decode:' "$T/$label/$p.err")"; done
}
run packed FERRIC_FILE_WEIGHTS=off
run file FERRIC_FILE_WEIGHTS=on FERRIC_INKLING2_FILE=1
run held FERRIC_FILE_WEIGHTS=on FERRIC_INKLING2_FILE=1 FERRIC_FILE_BUDGET_MB="$BUDGET"
fail=0
for a in file held; do for p in 12 58 420; do
  [ -s "$T/packed/$p.bin" ] && cmp -s "$T/packed/$p.bin" "$T/$a/$p.bin" && echo "  $a: $p ids, $(($(wc -c < "$T/packed/$p.bin") / 4)) logits identical" || { echo "  $a: $p ids: DIFFERENT"; fail=1; }
done; done
[ $fail = 0 ] && echo PASS || echo FAIL
exit $fail
