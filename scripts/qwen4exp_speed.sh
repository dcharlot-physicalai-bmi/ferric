#!/usr/bin/env bash
# How fast Qwen4 (qwen4exp) is on this machine: ferric beside the reference's llama-server, on the same prompts and file.
#
#   scripts/qwen4exp_speed.sh <Qwen4-*-00001-of-0000N.gguf> <mmproj.gguf | -> <llama-server | -> [ids file]
#
# Prompts of 5, 45 and 504 ids (tests/fixtures/qwen4exp_speed/ids.txt, or the file named) with 32 greedy steps each, and,
# with a projector, a drawn picture. ferric prints its dispatches, submissions, readbacks and the time waited in them;
# FERRIC_GPUPROF=1 adds the device's own time by kernel. The ids are printed on both sides, but need not agree: the
# reference's batched kernels work in half precision (scripts/qwen4exp_vs_reference.sh compares answers, this one times).
# GPU: run it under gpu-lock (--quiet for numbers to quote); the server is stopped by its process id. It takes no lock itself.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ $# -ge 3 ] || { sed -n 2,5p "$0"; exit 2; }
M="$1"; P="$2"; LL="$3"; IDS="${4:-$ROOT/crates/ferric-llama/tests/fixtures/qwen4exp_speed/ids.txt}"
BIN="${CARGO_TARGET_DIR:-$ROOT/target}/release/examples/qwen4exp_speed"
[ -x "$BIN" ] || { echo "build first: cargo build --release -p ferric-llama --example qwen4exp_speed"; exit 2; }
T="$(mktemp -d "${TMPDIR:-/tmp}/q4speed.XXXXXX")" || exit 2
PID=""; trap '[ -n "$PID" ] && kill "$PID" 2>/dev/null && wait "$PID" 2>/dev/null; rm -rf "${T:?}"' EXIT
uptime
ARGS=(); [ -n "${FERRIC_GPUPROF:-}" ] && ARGS+=(--kernels)
if [ "$P" != "-" ]; then python3 "$ROOT/crates/ferric-llama/tests/fixtures/qwen4exp_mm/make.py" "$T"; ARGS+=(--mmproj "$P" --picture "$T/circle.ppm"); fi
"$BIN" "$M" "$IDS" ${ARGS[@]+"${ARGS[@]}"} || exit 1
[ "$LL" = "-" ] && exit 0
PORT=$((20000 + RANDOM % 20000)); t0=$(date +%s)
MM=(); [ "$P" != "-" ] && MM=(--mmproj "$P")
"$LL" -m "$M" ${MM[@]+"${MM[@]}"} --port $PORT -ngl 99 -c 8192 -np 1 --jinja > "$T/ll.log" 2>&1 & PID=$!
for _ in $(seq 1 600); do kill -0 "$PID" 2>/dev/null || { tail -5 "$T/ll.log"; exit 1; }; curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break; sleep 1; done
echo "reference server up after $(( $(date +%s) - t0 ))s"
python3 - "$PORT" "$IDS" "$([ "$P" != "-" ] && echo "$T/circle.png")" <<'PY'
import base64, json, sys, time, urllib.request
port, ids, pic = sys.argv[1:4]
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=900))
for line in filter(str.strip, open(ids)):
    a = [int(x) for x in line.split(",")]
    for _ in range(2): r = post("/completion", {"prompt": a, "n_predict": 32, "temperature": 0, "cache_prompt": False, "ignore_eos": True, "return_tokens": True})
    t = r["timings"]
    print(f"  {len(a)} ids: prompt {t['prompt_ms']:.0f} ms ({t['prompt_per_second']:.0f}/s)\n    decode {t['predicted_per_second']:.1f}/s\n    gen={','.join(map(str, r.get('tokens', [])))}")
if pic:
    url = "data:image/png;base64," + base64.b64encode(open(pic, "rb").read()).decode()
    ask = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "What shape is in this picture, and what colour is it? Answer in one short sentence."}]
    for _ in range(2):
        t = time.time()
        r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": ask}], "temperature": 0, "max_tokens": 60, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}})
    print(f"  a picture question: {time.time() - t:.2f}s, prompt {r['usage']['prompt_tokens']} tokens, {r['usage']['completion_tokens']} out")
PY
