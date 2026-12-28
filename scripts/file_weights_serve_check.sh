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
T=$(mktemp -d)
BODY='{"model":"m","temperature":0,"seed":1,"max_tokens":48,"messages":[{"role":"user","content":"Name the capital of France and one river that runs through it."}]}'
PIDS=""
cleanup() { for p in $PIDS; do kill "$p" 2>/dev/null; done; rm -rf "$T"; }
trap cleanup EXIT INT TERM
ask() { # $1 label, rest: extra server args
  label=$1; shift
  # A port nothing answers on: an earlier server still listening would answer for this one, and
  # every "result" after it would be that server's. (It happened: three models, one sentence.)
  port=$((20000 + $$ % 20000 + N)); N=$((N + 1))
  if curl -s -m 2 "http://127.0.0.1:$port/health" > /dev/null 2>&1; then echo "$label: port $port is already answering; refusing to measure someone else's server"; return 2; fi
  FERRIC_FILE_STATS=1 "$BIN" "$MODEL" --name m --host 127.0.0.1 --port "$port" "$@" > "$T/$label.log" 2> "$T/$label.err" &
  pid=$!; PIDS="$PIDS $pid"; t0=$(date +%s)
  i=0; until curl -sf -m 2 "http://127.0.0.1:$port/health" > /dev/null 2>&1; do
    i=$((i+1)); [ $i -gt 900 ] && { echo "$label: server did not come up"; tail -5 "$T/$label.log" "$T/$label.err"; kill $pid 2>/dev/null; return 2; }
    kill -0 $pid 2>/dev/null || { echo "$label: server exited before it was ready:"; tail -6 "$T/$label.log" "$T/$label.err" | cut -c1-300; return 2; }
    sleep 0.5
  done
  t1=$(date +%s)
  curl -s -m 900 -w '\n%{time_total}\n' "http://127.0.0.1:$port/v1/chat/completions" -H 'content-type: application/json' -d "$BODY" > "$T/$label.out"
  # The same question again: the first answer pays for bringing the weights in, the second does not.
  curl -s -m 900 -o /dev/null -w '%{time_total}\n' "http://127.0.0.1:$port/v1/chat/completions" -H 'content-type: application/json' -d "$BODY" > "$T/$label.second"
  python3 - "$T/$label.out" "$T/$label.txt" <<'PY'
import json,sys
raw=open(sys.argv[1]).read().rstrip('\n').rsplit('\n',1)
try:
    j=json.loads(raw[0]); m=j['choices'][0]['message']; n=j.get('usage',{}).get('completion_tokens','?')
    # a model that thinks first may spend all 48 tokens there: that text counts too
    text=(m.get('reasoning_content') or '')+(m.get('content') or '')
except Exception as e: text='<<no answer: %s>> %s' % (e, raw[0][:300]); n='?'
open(sys.argv[2],'w').write(text)
print('  first answer in', raw[-1], 's,', n, 'tokens')
PY
  # What the process is charged for (Activity Monitor's Memory) while it still holds the model.
  charged=$(footprint "$pid" 2>/dev/null | awk '/phys_footprint:/{print $2, $3; exit}')
  [ -n "$charged" ] || charged="$(ps -o rss= -p $pid | awk '{printf "%.2f GB resident", $1/1048576}')"
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "  $label: ready after about $((t1-t0)) s; second answer in $(cat "$T/$label.second") s; charged $charged"
  grep -h "file weights:" "$T/$label.err" "$T/$label.log" 2>/dev/null | tail -1
  echo "  $label says: $(head -c 300 "$T/$label.txt")"
}
N=0
echo "$MODEL"
ask packed --file-weights off || exit 2
ask file --file-weights on || exit 2
if [ -n "$BUDGET" ]; then ask "bound-${BUDGET}MB" --file-weights on --file-budget-mb "$BUDGET" || exit 2; fi
st=0
# Two empty answers are the same file and no comparison.
[ -s "$T/packed.txt" ] || { echo "  NOTHING TO COMPARE: the packed answer is empty"; exit 1; }
cmp -s "$T/packed.txt" "$T/file.txt" && echo "  SAME TEXT: packed and file-backed" || { echo "  DIFFERENT TEXT: packed and file-backed"; st=1; }
if [ -n "$BUDGET" ]; then cmp -s "$T/packed.txt" "$T/bound-${BUDGET}MB.txt" && echo "  SAME TEXT: packed and bounded" || { echo "  DIFFERENT TEXT: packed and bounded"; st=1; }; fi
exit $st
