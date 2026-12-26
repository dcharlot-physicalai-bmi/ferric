#!/usr/bin/env bash
# Start ferric-serve on a model, ask one chat question, print the answer, stop the server.
#   scripts/serve_chat_check.sh <ferric-serve> <model.gguf> [port]
set -u
S="$1"; M="$2"; P="${3:-18471}"
curl -s -m 2 "http://127.0.0.1:$P/v1/models" >/dev/null 2>&1 && { echo "port $P already answers"; exit 2; }
L="$(mktemp)"; "$S" "$M" --name check --host 127.0.0.1 --port "$P" >"$L" 2>&1 & PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null; rm -f "$L"' EXIT
for i in $(seq 1 300); do curl -s -m 2 "http://127.0.0.1:$P/v1/models" >/dev/null 2>&1 && break; kill -0 $PID 2>/dev/null || { tail -5 "$L"; echo "server died"; exit 1; }; sleep 1; done
curl -s -m 600 "http://127.0.0.1:$P/v1/chat/completions" -H 'content-type: application/json' \
  -d '{"model":"check","max_tokens":200,"temperature":0,"messages":[{"role":"user","content":"What is the capital of France? Answer in one word."}]}'
echo
