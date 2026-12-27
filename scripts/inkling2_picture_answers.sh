#!/usr/bin/env bash
# Inkling 2 pictures through the servers: one question about each picture, asked of ferric-serve and, when
# a reference llama-server is given, of that too, over /v1/chat/completions with the picture as a data: URL.
#
#   scripts/inkling2_picture_answers.sh <ferric-serve> <Inkling-2-*.gguf> <mmproj-Inkling-2-*.gguf> [<llama-server>]
#
# Asks at temperature 0 with thinking off, then the first picture once more with the model's default
# effort (the model thinks briefly either way). Prints both answers, the prompt lengths (they must agree: same template, same picture rows) and
# whether the texts are the same. Exits 1 if a prompt length or an answer differs, if ferric gives two
# pictures the same answer, or if a word that must be in an answer is not.
# Both servers open the GPU: run this under gpu-lock on a shared host. Ports: FERRIC_PORT (18475), REF_PORT
# (18476). REF_ARGS: default `-ngl 99 -ub 16 --mmproj-device BLAS`, the paths that keep activations in
# float32 (see scripts/inkling2_vs_reference.sh). OUT: a folder to keep the replies in. ASK: which of
# circle page photo large circle-thinking text to ask (`large` is the photograph at 2240x1400, over the cap:
# 1000 rows, about half a minute of prompt on each side).
set -u
S="$1"; M="$2"; P="$3"; R="${4:-}"
cd "$(dirname "$0")/.."
FP="${FERRIC_PORT:-18475}"; RP="${REF_PORT:-18476}"
D="$(mktemp -d)"; O="${OUT:-$D}"; mkdir -p "$O"
ASK="${ASK:-circle page photo large circle-thinking text two two-turned three-turns}"
PIDS=""
trap 'for p in $PIDS; do kill $p 2>/dev/null; wait $p 2>/dev/null; done; rm -rf "$D"' EXIT
up() { # port pid log: /health answers 200 once the model is loaded
  for i in $(seq 1 900); do
    [ "$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$1/health" 2>/dev/null)" = 200 ] && return 0
    kill -0 "$2" 2>/dev/null || { tail -5 "$3"; echo "server on port $1 died"; return 1; }
    sleep 1
  done
  echo "server on port $1 did not come up"; return 1
}
for p in $FP $RP; do curl -s -m 2 "http://127.0.0.1:$p/v1/models" >/dev/null 2>&1 && { echo "port $p already answers"; exit 2; }; done

python3 - crates/ferric-llama/tests/fixtures "$D" <<'PY'
import base64, io, json, sys
from PIL import Image
fx, out = sys.argv[1:]
jobs = [("circle", fx + "/inkling2_vision/red_circle.png", "What shape is in this picture, and what colour is it?", 80, "none"),
        ("page", fx + "/inkling2_vision/page.png", "What does this page say?", 80, "none"),
        ("photo", fx + "/qwen25vl/probe.ppm", "What is in this photograph? Answer in one or two sentences.", 300, "none"),
        ("large", fx + "/qwen25vl/probe.ppm", "What is in this photograph? Answer in one or two sentences.", 300, "none"),
        ("circle-thinking", fx + "/inkling2_vision/red_circle.png", "What shape is in this picture, and what colour is it?", 300, None)]
pics = {}
for name, path, q, n, effort in jobs:
    im = Image.open(path).convert("RGB")
    if name == "large": im = im.resize((2240, 1400), Image.BICUBIC)
    b = io.BytesIO(); im.save(b, "PNG")
    url = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
    r = {"model": "check", "max_tokens": n, "temperature": 0, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": q}]}]}
    if effort: r["chat_template_kwargs"] = {"reasoning_effort": effort}
    json.dump(r, open(f"{out}/{name}.req", "w"))
    if name == "circle":  # after the pictures, a question without one: nothing of them may be left
        json.dump({**r, "max_tokens": 80, "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}]}, open(f"{out}/text.req", "w"))
    if name in ("circle", "page"): pics[name] = r["messages"][0]["content"][0]
# Several pictures in one conversation: beside each other in both orders, and one a turn with words between.
which = {"type": "text", "text": "Which of these two pictures has words in it, the first or the second? Answer with one word."}
ask = lambda name, messages: json.dump({"model": "check", "max_tokens": 300, "temperature": 0, "chat_template_kwargs": {"reasoning_effort": "none"}, "messages": messages}, open(f"{out}/{name}.req", "w"))
ask("two", [{"role": "user", "content": [pics["circle"], pics["page"], which]}])
ask("two-turned", [{"role": "user", "content": [pics["page"], pics["circle"], which]}])
ask("three-turns", [{"role": "user", "content": [pics["circle"], {"type": "text", "text": "What is this?"}]}, {"role": "assistant", "content": "A shape."},
    {"role": "user", "content": [pics["page"], {"type": "text", "text": "On which day is the market here, and what colour was the shape in the picture before?"}]}])
PY
ask() { for q in $ASK; do
  curl -s -m 600 "http://127.0.0.1:$1/v1/chat/completions" -H 'content-type: application/json' -d @"$D/$q.req" > "$O/$q.$2.json"; done; }

"$S" "$M" --mmproj "$P" --name check --host 127.0.0.1 --port "$FP" >"$O/ferric.log" 2>&1 & FPID=$!; PIDS="$FPID"
up "$FP" "$FPID" "$O/ferric.log" || exit 1
ask "$FP" ferric
kill "$FPID" 2>/dev/null; wait "$FPID" 2>/dev/null; PIDS=""
if [ -n "$R" ]; then
  "$R" -m "$M" --mmproj "$P" --alias check --host 127.0.0.1 --port "$RP" --jinja -c 8192 -np 1 ${REF_ARGS:--ngl 99 -ub 16 --mmproj-device BLAS} >"$O/ref.log" 2>&1 & RPID=$!; PIDS="$RPID"
  up "$RP" "$RPID" "$O/ref.log" || exit 1
  ask "$RP" ref
  kill "$RPID" 2>/dev/null; wait "$RPID" 2>/dev/null; PIDS=""
fi
python3 - "$O" "${R:+ref}" "$ASK" <<'PY'
import json, sys
out, ref, asked = sys.argv[1:]
must = {"circle": ["red", "circle"], "page": ["market day", "saturday", "basket"], "photo": ["bed"], "large": ["bed"], "circle-thinking": ["red", "circle"], "text": ["paris"], "two": ["second"], "two-turned": ["first"], "three-turns": ["saturday", "red"]}
bad, seen = [], {}
def reply(name, who):
    raw = open(f"{out}/{name}.{who}.json").read()
    try:
        r = json.loads(raw); m = r["choices"][0]["message"]
        return (m.get("content") or "").strip(), (m.get("reasoning_content") or "").strip(), r["usage"]["prompt_tokens"], r["choices"][0]["finish_reason"]
    except Exception:
        return f"NOT A REPLY: {raw[:300]}", "", -1, ""
for name in asked.split():
    words = must[name]
    f = reply(name, "ferric")
    print(f"\n{name}\n  ferric     ({f[2]} prompt tokens, {f[3]}) {f[0]!r}" + (f"\n    thinking {f[1][:300]!r}" if f[1] else ""))
    miss = [w for w in words if w not in f[0].lower()]
    if miss: bad.append(f"{name}: ferric's answer lacks {miss}")
    if name in ("circle", "page", "photo"):
        if f[0] in seen: bad.append(f"{name}: the same answer as for {seen[f[0]]}")
        seen[f[0]] = name
    if ref:
        r = reply(name, "ref")
        print(f"  reference  ({r[2]} prompt tokens, {r[3]}) {r[0]!r}" + (f"\n    thinking {r[1][:300]!r}" if r[1] else ""))
        print(f"  same text: {f[0] == r[0]}, same thinking: {f[1] == r[1]}")
        if f[2] != r[2]: bad.append(f"{name}: prompt of {f[2]} tokens against {r[2]}")
        if f[0] != r[0]: bad.append(f"{name}: another answer than the reference")
print()
print("PASS" if not bad else "\n".join("FAIL " + b for b in bad))
sys.exit(bool(bad))
PY
