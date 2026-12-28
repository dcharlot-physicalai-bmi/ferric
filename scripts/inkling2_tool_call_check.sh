#!/usr/bin/env bash
# Inkling 2 tool calls: one request that offers one tool, answered by ferric-serve and, when a
# reference llama-server is given, by that too; the parsed calls are compared (name and arguments).
#
#   scripts/inkling2_tool_call_check.sh <ferric-serve> <Inkling-2-*.gguf> [<llama-server>]
#
# The model writes a call as its own block of the reply:
#   <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
# and both servers must turn that into OpenAI `tool_calls` with finish_reason "tool_calls".
# Both servers open the GPU: run this under gpu-lock on a shared host. Ports: FERRIC_PORT (18473),
# REF_PORT (18474). REF_ARGS (default `-ngl 99 -c 8192`: without a
# limit the reference sizes its cache for the model's 1M context and takes all the memory there is). Exits 1 if ferric returns no call, or the reference
# was asked for and its call differs.
set -u
S="$1"; M="$2"; R="${3:-}"
FP="${FERRIC_PORT:-18473}"; RP="${REF_PORT:-18474}"
REQ='{"model":"check","max_tokens":300,"temperature":0,"messages":[{"role":"user","content":"What is the weather in Paris right now? Use the tool."}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get the current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string","description":"The name of the city"}},"required":["city"]}}}]}'
D="$(mktemp -d)"
PIDS=""
trap 'for p in $PIDS; do kill $p 2>/dev/null; wait $p 2>/dev/null; done; rm -rf "$D"' EXIT
up() { # port pid log: /health answers 200 once the model is loaded (llama-server says 503 while it loads)
  for i in $(seq 1 900); do
    [ "$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$1/health" 2>/dev/null)" = 200 ] && return 0
    kill -0 "$2" 2>/dev/null || { tail -5 "$3"; echo "server on port $1 died"; return 1; }
    sleep 1
  done
  echo "server on port $1 did not come up"; return 1
}
ask() { curl -s -m 900 "http://127.0.0.1:$1/v1/chat/completions" -H 'content-type: application/json' -d "$REQ"; }
for p in $FP $RP; do curl -s -m 2 "http://127.0.0.1:$p/v1/models" >/dev/null 2>&1 && { echo "port $p already answers"; exit 2; }; done

"$S" "$M" --name check --host 127.0.0.1 --port "$FP" >"$D/ferric.log" 2>&1 & FPID=$!; PIDS="$FPID"
up "$FP" "$FPID" "$D/ferric.log" || exit 1
ask "$FP" > "$D/ferric.json"
kill "$FPID" 2>/dev/null; wait "$FPID" 2>/dev/null; PIDS=""
if [ -n "$R" ]; then
  "$R" -m "$M" --alias check --host 127.0.0.1 --port "$RP" --jinja ${REF_ARGS:--ngl 99 -c 8192} >"$D/ref.log" 2>&1 & RPID=$!; PIDS="$RPID"
  up "$RP" "$RPID" "$D/ref.log" || exit 1
  ask "$RP" > "$D/ref.json"
  kill "$RPID" 2>/dev/null; wait "$RPID" 2>/dev/null; PIDS=""
fi
python3 - "$D/ferric.json" "${R:+$D/ref.json}" <<'PY'
import json, sys
def calls(path):
    raw = open(path).read()
    try:
        m = json.loads(raw)["choices"][0]
    except Exception:
        print("  not a chat completion:", raw[:400]); return None, None
    msg = m["message"]
    out = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in (msg.get("tool_calls") or [])]
    print(f"  finish_reason {m.get('finish_reason')!r}  content {msg.get('content')!r}  reasoning {(msg.get('reasoning_content') or '')[:120]!r}")
    print(f"  tool_calls {json.dumps(msg.get('tool_calls'))}")
    tm = json.loads(raw).get("timings") or {}
    if tm: print(f"  its own timings: prompt {tm.get('prompt_per_second', 0):.1f} tokens/s, generation {tm.get('predicted_per_second', 0):.1f} tokens/s")
    return out, m.get("finish_reason")
print("ferric-serve:")
f, ff = calls(sys.argv[1])
ok = bool(f) and ff == "tool_calls"
if not ok: print("FAIL: ferric-serve returned no tool call (or the wrong finish_reason)")
if len(sys.argv) > 2 and sys.argv[2]:
    print("reference llama-server:")
    r, rf = calls(sys.argv[2])
    if f != r or ff != rf:
        ok = False; print(f"FAIL: the calls differ: ferric {f} ({ff}), reference {r} ({rf})")
    elif ok:
        print(f"PASS: both parse the same call: {f}")
elif ok:
    print(f"PASS (no reference given): {f}")
sys.exit(0 if ok else 1)
PY
