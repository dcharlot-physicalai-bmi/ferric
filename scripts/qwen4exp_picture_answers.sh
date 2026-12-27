#!/usr/bin/env bash
# A picture and a question through ferric-serve, the whole path: a PNG or JPEG in a chat request, the
# projector named with --mmproj, the answer. With a llama-server of the snapshot that knows qwen4exp the
# same requests go to it too, one server at a time.
#
#   scripts/qwen4exp_picture_answers.sh <ferric-serve> <model-00001-of-0000N.gguf> <mmproj.gguf> <llama-server | -> [<picture.png|jpg> <question> <word the answer must hold> ...]
#
# Asks about the two drawn pictures of tests/fixtures/qwen4exp_mm/make.py and any named after. Thinking is
# off and temperature 0; then about several of them in one conversation. FAILS when an answer of ferric-serve lacks its word, when a prompt is not
# as long as the reference server's, or when a text question after the pictures is not answered.
# GPU: run it under gpu-lock; each server runs only inside the hold, and is stopped by its process id.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ $# -ge 4 ] || { sed -n 2,8p "$0"; exit 2; }
SERVE="$1"; M="$2"; P="$3"; LL="$4"; shift 4
T="$(mktemp -d "${TMPDIR:-/tmp}/q4pic.XXXXXX")" || exit 2
PID=""; trap '[ -n "$PID" ] && kill "$PID" 2>/dev/null; rm -rf "${T:?}"' EXIT
python3 "$ROOT/crates/ferric-llama/tests/fixtures/qwen4exp_mm/make.py" "$T"
set -- "$T/circle.png" "What shape is in this picture, and what colour is it? Answer in one short sentence." "red" \
       "$T/words.png" "What words are written in this picture? Answer with the words only." "KILN" "$@"
PORT=$((20000 + RANDOM % 20000))
cat > "$T/ask.py" <<'PY'
import base64, json, sys, time, urllib.request, urllib.error
port, who, out = sys.argv[1], sys.argv[2], sys.argv[3]
def post(content, n=60, before=()):
    body = {"model": "check", "messages": [*before, {"role": "user", "content": content}], "temperature": 0, "max_tokens": n, "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try: return json.load(urllib.request.urlopen(r, timeout=900))
    except urllib.error.HTTPError as e: return {"error": e.read().decode()[:300]}
def part(path):
    kind = "png" if path.endswith("png") else "jpeg"
    return {"type": "image_url", "image_url": {"url": f"data:image/{kind};base64," + base64.b64encode(open(path, "rb").read()).decode()}}
rows, bad = [], 0
cases = sys.argv[4:]
def told(name, r, t, words):
    global bad
    if "error" in r: print(f"{who} {name}: ERROR {r['error']}"); bad = 1; rows.append([0, ""]); return
    a, n = r["choices"][0]["message"]["content"], r["usage"]["prompt_tokens"]
    lacks = [w for w in words if w.lower() not in a.lower()]
    print(f"{who} {name}: prompt {n} tokens, {time.time() - t:.1f}s: {a!r}" + (f"   LACKS {lacks}" if lacks else ""))
    bad |= bool(lacks); rows.append([n, a])
for i in range(0, len(cases), 3):
    pic, q, word = cases[i:i + 3]
    t = time.time(); told(pic.rsplit('/', 1)[-1], post([part(pic), {"type": "text", "text": q}]), t, [word])
# Several pictures: beside each other in both orders, in turn, and with words between them.
circle, page = part(cases[0]), part(cases[3])
text = lambda s: {"type": "text", "text": s}
which = text("Which of these two pictures has words in it, the first or the second? Answer with one word.")
for name, content, before, words in [
        ("circle, words", [circle, page, which], (), ["second"]), ("words, circle", [page, circle, which], (), ["first"]),
        ("one picture a turn", [page, text("And what words are in this one? Then say again what colour the shape in the picture before it was.")],
         ({"role": "user", "content": [circle, text("What is this?")]}, {"role": "assistant", "content": "A shape."}), ["KILN", "red"]),
        ("words between three", [text("Picture A:"), circle, text("Picture B:"), page, text("Picture C:"), circle, text("Which two of A, B and C are the same? Answer with the two letters.")], (), ["A", "C"])]:
    t = time.time(); told(name, post(content, before=before), t, words)
if who == "ferric":
    r = post("What is the capital of France? Answer in one word.")
    a = r.get("choices", [{}])[0].get("message", {}).get("content", str(r)); print(f"{who} text after the pictures: {a!r}"); bad |= "paris" not in a.lower()
json.dump(rows, open(out, "w")); sys.exit(bad)
PY
up() { for _ in $(seq 1 600); do kill -0 "$PID" 2>/dev/null || return 1; curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && return 0; sleep 1; done; return 1; }
"$SERVE" "$M" --mmproj "$P" --port $PORT --name check > "$T/ferric.log" 2>&1 & PID=$!
up || { echo "ferric-serve did not come up:"; tail -5 "$T/ferric.log"; exit 1; }
grep -h "reads images\|loaded" "$T/ferric.log" | tail -1
fail=0; python3 "$T/ask.py" $PORT ferric "$T/ferric.json" "$@" || fail=1
kill "$PID"; wait "$PID" 2>/dev/null; PID=""
if [ "$LL" != "-" ]; then
  "$LL" -m "$M" --mmproj "$P" --port $PORT -ngl 99 -c 8192 -np 1 --jinja > "$T/ll.log" 2>&1 & PID=$!
  up || { echo "the reference server did not come up:"; tail -5 "$T/ll.log"; exit 1; }
  python3 "$T/ask.py" $PORT reference "$T/ll.json" "$@" || echo "(an answer of the reference lacks its word)"
  kill "$PID"; wait "$PID" 2>/dev/null; PID=""
  python3 - "$T/ferric.json" "$T/ll.json" <<'PY' || fail=1
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
same = sum(x[1] == y[1] for x, y in zip(a, b)); lens = all(x[0] == y[0] for x, y in zip(a, b))
print(f"answers word for word the reference server's: {same}/{len(a)}; prompt lengths {'equal' if lens else 'DIFFER: ' + str([(x[0], y[0]) for x, y in zip(a, b)])}")
sys.exit(not lens)
PY
fi
[ $fail = 0 ] && echo PASS || echo FAIL
exit $fail
