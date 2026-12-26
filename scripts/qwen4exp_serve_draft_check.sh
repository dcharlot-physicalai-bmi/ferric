#!/usr/bin/env bash
# ferric-serve on Qwen4 must answer the same with its next-N draft block on as with it off.
#
#   scripts/qwen4exp_serve_draft_check.sh <ferric-serve> <Qwen4-*-00001-of-0000N.gguf> [drafts per pass, default 2] [port]
#
# Starts the server twice on the same file, without FERRIC_Q4_DRAFT and with FERRIC_Q4_DRAFT=<K>,
# sends the same three chat requests to each (temperature 0, 160 tokens), and compares what a
# client reads: content, reasoning, finish reason and token counts. Prints the server's own count
# of accepted drafts. Exit 0 when every answer is identical.
set -u
S="${1:-}"; M="${2:-}"; K="${3:-2}"; P="${4:-18473}"
[ -x "$S" ] && [ -f "$M" ] || { echo "usage: $0 <ferric-serve> <model-00001-of-0000N.gguf> [K] [port]"; exit 2; }
curl -s -m 2 "http://127.0.0.1:$P/v1/models" >/dev/null 2>&1 && { echo "port $P already answers"; exit 2; }
T="$(mktemp -d)" || exit 2
PID=""
trap '[ -n "$PID" ] && kill $PID 2>/dev/null; wait 2>/dev/null; rm -rf "${T:?}"' EXIT
ASK=(
  'What is the capital of France? Answer in one word.'
  'Explain in three sentences why the sky is blue.'
  'Write a Python function that returns the n-th Fibonacci number, with a one-line docstring.'
)
run() { # run <tag> [env assignment]
  local tag="$1"; shift
  env "$@" FERRIC_SPEC_TRACE=1 "$S" "$M" --name check --host 127.0.0.1 --port "$P" >"$T/$tag.log" 2>&1 & PID=$!
  for i in $(seq 1 900); do
    curl -s -m 2 "http://127.0.0.1:$P/v1/models" >/dev/null 2>&1 && break
    kill -0 $PID 2>/dev/null || { tail -5 "$T/$tag.log"; echo "server died ($tag)"; exit 1; }
    sleep 1
  done
  local i=0
  for q in "${ASK[@]}"; do
    i=$((i+1))
    python3 -c 'import json,sys; print(json.dumps({"model":"check","max_tokens":160,"temperature":0,"messages":[{"role":"user","content":sys.argv[1]}]}))' "$q" > "$T/req$i.json"
    curl -s -m 900 "http://127.0.0.1:$P/v1/chat/completions" -H 'content-type: application/json' -d @"$T/req$i.json" > "$T/$tag.$i.json"
  done
  kill $PID 2>/dev/null; wait $PID 2>/dev/null; PID=""
}
run plain FERRIC_Q4_DRAFT=0
run draft FERRIC_Q4_DRAFT="$K"
grep -h '^qwen4 draft:' "$T/draft.log" | sed 's/^/  /'
grep -q '^qwen4 draft:' "$T/plain.log" && { echo "FAIL: the server drafted with FERRIC_Q4_DRAFT=0"; exit 1; }
python3 - "$T" "${#ASK[@]}" "$K" <<'PY'
import json, sys
t, n, k = sys.argv[1], int(sys.argv[2]), sys.argv[3]
bad = 0
for i in range(1, n + 1):
    a, b = (json.load(open(f"{t}/{tag}.{i}.json")) for tag in ("plain", "draft"))
    pick = lambda v: (v["choices"][0]["message"].get("content"), v["choices"][0]["message"].get("reasoning_content"),
                      v["choices"][0]["finish_reason"], v["usage"]["prompt_tokens"], v["usage"]["completion_tokens"])
    pa, pb = pick(a), pick(b)
    same = pa == pb
    bad += not same
    text = (pa[0] or pa[1] or "").strip().replace("\n", " ")
    print(f"  request {i}: {pa[4]} tokens, finish {pa[2]}: {'identical' if same else 'DIFFERENT'}; plain answer starts: {text[:70]!r}")
    if not same:
        for name, x, y in zip(("content", "reasoning", "finish", "prompt tokens", "completion tokens"), pa, pb):
            if x != y: print(f"     {name}: plain {str(x)[:120]!r}\n     {name}: draft {str(y)[:120]!r}")
print(("PASS" if not bad else "FAIL") + f" (ferric-serve, FERRIC_Q4_DRAFT={k} against off, {n} chat requests)")
sys.exit(1 if bad else 0)
PY
