#!/bin/sh
# File-backed weights through the SERVER, against the packed path: same model, same prompt,
# temperature 0. Prints both answers, whether they are the same text, and for each mode the time
# to ready, the time for the answer, and what the server process was charged at its peak.
#
#   scripts/file_weights_serve_check.sh <ferric-serve binary> <model.gguf> [budget MB]
#
# Exit 0 when the two answers are identical, 1 when they differ, 2 when a server did not come up.
BIN=$1; MODEL=$2; BUDGET=$3
[ -x "$BIN" ] && [ -f "$MODEL" ] || { echo "usage: $0 <ferric-serve> <model.gguf> [budget MB]"; exit 2; }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
BODY='{"model":"m","temperature":0,"seed":1,"max_tokens":48,"messages":[{"role":"user","content":"Name the capital of France and one river that runs through it."}]}'
ask() { # $1 label, $2 port, rest: extra server args
  label=$1; port=$2; shift 2
  /usr/bin/time -l "$BIN" "$MODEL" --name m --host 127.0.0.1 --port "$port" "$@" > "$T/$label.log" 2> "$T/$label.err" &
  pid=$!; t0=$(date +%s)
  i=0; until curl -sf "http://127.0.0.1:$port/health" > /dev/null 2>&1; do
    i=$((i+1)); [ $i -gt 600 ] && { echo "$label: server did not come up"; tail -5 "$T/$label.log" "$T/$label.err"; kill $pid 2>/dev/null; return 2; }
    kill -0 $pid 2>/dev/null || { echo "$label: server exited"; tail -8 "$T/$label.log" "$T/$label.err"; return 2; }
    sleep 0.5
  done
  t1=$(date +%s)
  curl -s -m 600 -w '\n%{time_total}\n' "http://127.0.0.1:$port/v1/chat/completions" -H 'content-type: application/json' -d "$BODY" > "$T/$label.out"
  python3 - "$T/$label.out" "$T/$label.txt" <<'PY'
import json,sys
raw=open(sys.argv[1]).read().rstrip('\n').rsplit('\n',1)
try: text=json.loads(raw[0])['choices'][0]['message']['content']
except Exception as e: text='<<no answer: %s>> %s' % (e, raw[0][:300])
open(sys.argv[2],'w').write(text)
print('  answer in', raw[-1], 's')
PY
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "  $label: ready after about $((t1-t0)) s; peak charged $(awk '/peak memory footprint/{printf "%.2f GB", $1/1073741824}' "$T/$label.err")$(awk '/maximum resident set size/{printf "; peak resident %.2f GB", $1/1073741824}' "$T/$label.err")"
  echo "  $label says: $(cat "$T/$label.txt" | head -c 400)"
}
echo "$MODEL"
ask packed 18431 --file-weights off || exit 2
ask file 18432 --file-weights on || exit 2
if [ -n "$BUDGET" ]; then ask "bound-${BUDGET}MB" 18433 --file-weights on --file-budget-mb "$BUDGET" || exit 2; fi
st=0
cmp -s "$T/packed.txt" "$T/file.txt" && echo "  SAME TEXT: packed and file-backed" || { echo "  DIFFERENT TEXT: packed and file-backed"; st=1; }
if [ -n "$BUDGET" ]; then cmp -s "$T/packed.txt" "$T/bound-${BUDGET}MB.txt" && echo "  SAME TEXT: packed and bounded" || { echo "  DIFFERENT TEXT: packed and bounded"; st=1; }; fi
exit $st
