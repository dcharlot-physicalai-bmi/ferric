#!/usr/bin/env bash
# How fast a language model is on this machine: ferric beside a llama.cpp server, on the same prompts and the same file.
#
#   scripts/lm_speed.sh <model.gguf> <llama-server | -> [ids file] [greedy steps, default 32]
#
# Prompts of 5, 45 and 504 ids (tests/fixtures/qwen4exp_speed/ids.txt, or the file named: ids of the model's own
# vocabulary). ferric prints its dispatches, submissions, readbacks and the time waited in them; FERRIC_GPUPROF=1 adds the
# device's own time by kernel. The ids are printed on both sides, but need not agree: the server's batched kernels work in
# half precision. GPU: run it under gpu-lock; it takes no lock itself. The server is stopped by its process id.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ $# -ge 2 ] || { sed -n 2,5p "$0"; exit 2; }
M="$1"; LL="$2"; IDS="${3:-$ROOT/crates/ferric-llama/tests/fixtures/qwen4exp_speed/ids.txt}"; N="${4:-32}"
BIN="${CARGO_TARGET_DIR:-$ROOT/target}/release/examples/lm_speed"
[ -x "$BIN" ] || { echo "build first: cargo build --release -p ferric-llama --example lm_speed"; exit 2; }
T="$(mktemp -d "${TMPDIR:-/tmp}/lmspeed.XXXXXX")" || exit 2
PID=""; trap '[ -n "$PID" ] && kill "$PID" 2>/dev/null && wait "$PID" 2>/dev/null; rm -rf "${T:?}"' EXIT
uptime
ARGS=(--gen "$N"); [ -n "${FERRIC_GPUPROF:-}" ] && ARGS+=(--kernels)
[ -n "${LM_SPEED_REF_ONLY:-}" ] || "$BIN" "$M" "$IDS" "${ARGS[@]}" || exit 1
[ "$LL" = "-" ] && exit 0
PORT=$((20000 + RANDOM % 20000)); t0=$(date +%s)
"$LL" -m "$M" --port $PORT -ngl 99 -c 8192 -np 1 > "$T/ll.log" 2>&1 & PID=$!
for _ in $(seq 1 600); do kill -0 "$PID" 2>/dev/null || { tail -5 "$T/ll.log"; exit 1; }; curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break; sleep 1; done
echo "llama.cpp server up after $(( $(date +%s) - t0 ))s"
python3 - "$PORT" "$IDS" "$N" <<'PY'
import json, sys, urllib.request
port, ids, n = sys.argv[1:4]
for line in filter(str.strip, open(ids)):
    a = [int(x) for x in line.split(",")]
    body = {"prompt": a, "n_predict": int(n), "temperature": 0, "cache_prompt": False, "ignore_eos": True, "return_tokens": True}
    for _ in range(2):
        q = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(q, timeout=900))
    t = r["timings"]
    print(f"  {len(a)} ids: prompt {t['prompt_ms']:.0f} ms ({t['prompt_per_second']:.0f}/s)\n    decode {t['predicted_per_second']:.1f}/s\n    gen={','.join(map(str, r.get('tokens', [])))}")
PY
