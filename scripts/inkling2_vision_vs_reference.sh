#!/usr/bin/env bash
# Inkling 2 pictures on ferric against llama.cpp snapshot 4530d1c836d8: from the picture's pixels to the
# greedy answer, stage by stage.
#
#   scripts/inkling2_vision_vs_reference.sh <Inkling-2-*.gguf> <mmproj-Inkling-2-*.gguf> [phase ...]
#
# Phases (default: pics tool ref ferric):
#   pics     the pictures as raw RGB, so both sides start from the same bytes: a red circle (320x240, a
#            whole number of 40 px squares), a page of printed words (530x350, padded), a photograph
#            (224x140, padded), blue and green shapes (640x640, where the position table is used as it
#            is) and, for the tower only, the photograph enlarged to 2240x1400 (over the cap, shrunk)
#   tool     build refgen/inkling2_vision_ref against the reference build in REF_BUILD / source REF_SRC
#   ref      every stage of the reference, its logits and 32 greedy steps
#   ferric   the same through examples/inkling2_vision, which compares and judges (see its header)
#
# Env: OUT (work folder, default $CARGO_TARGET_DIR/inkling2-vision), GPU (a command that takes the
# shared GPU, e.g. "gpu-lock run --lane L --job J --"), REF_DEV (blas), GEN (32), TOWER_ONLY=1.
# Needs python3 with Pillow for `pics`.
set -euo pipefail
M="$1"; P="$2"; shift 2
PH="${*:-pics tool ref ferric}"
cd "$(dirname "$0")/.."
T="${CARGO_TARGET_DIR:-target}"
OUT="${OUT:-$T/inkling2-vision}"; mkdir -p "$OUT"
FX=crates/ferric-llama/tests/fixtures
GEN="${GEN:-32}"
Q1='What is in this picture? Answer in one short sentence.'
prompt() { printf '%s' "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><__media__><|end_message|><|message_user|><|content_text|>$1<|end_message|>"; }
ASK="circle page photo shapes"
has() { case " $PH " in *" $1 "*) return 0;; esac; return 1; }

if has pics; then
  python3 - "$FX" "$OUT" <<'PY'
import sys
from PIL import Image
fx, out = sys.argv[1:]
v = fx + "/inkling2_vision/"
pics = {"circle": v + "red_circle.png", "page": v + "page.png", "photo": fx + "/qwen25vl/probe.ppm", "shapes": v + "shapes_640.png"}
for name, path in pics.items():
    Image.open(path).convert("RGB").save(f"{out}/{name}.ppm")
Image.open(pics["photo"]).convert("RGB").resize((2240, 1400), Image.BICUBIC).save(f"{out}/large.ppm")
PY
  for n in $ASK large; do prompt "$Q1" > "$OUT/$n.txt"; done
  prompt 'Read the words on this page aloud, exactly as printed.' > "$OUT/page.txt"
fi
if has tool; then
  LIBS="$(find "$REF_BUILD" -name '*.a' | tr '\n' ' ')"
  c++ -O2 -std=c++17 -Wno-deprecated-declarations -I"$REF_SRC/include" -I"$REF_SRC/ggml/include" -I"$REF_SRC/tools/mtmd" \
    crates/ferric-llama/examples/refgen/inkling2_vision_ref.cpp $LIBS $LIBS \
    -framework Accelerate -framework Metal -framework MetalKit -framework Foundation -lpthread -o "$OUT/inkling2_vision_ref"
fi
if has ref; then
  J=""; for n in $ASK; do J="$J $n=$OUT/$n.ppm=$OUT/$n.txt"; done
  R="$OUT/inkling2_vision_ref $M $P $OUT --dev ${REF_DEV:-blas}"
  $R --tower-only $([ -n "${TOWER_ONLY:-}" ] && echo "$J") "large=$OUT/large.ppm=$OUT/large.txt" 2>"$OUT/ref-large.log" || { tail -5 "$OUT/ref-large.log"; exit 1; }
  [ -n "${TOWER_ONLY:-}" ] || ${GPU:-} $R --gen "$GEN" $J 2>"$OUT/ref.log" || { tail -5 "$OUT/ref.log"; exit 1; }
fi
if has ferric; then
  cargo build --release -q -p ferric-llama --example inkling2_vision
  X="$T/release/examples/inkling2_vision"
  J=""; for n in $ASK; do J="$J $n=$OUT/$n.ppm"; done
  if [ -n "${TOWER_ONLY:-}" ]; then ${GPU:-} "$X" "$P" "$OUT" $J "large=$OUT/large.ppm"
  else
    ${GPU:-} "$X" "$P" "$OUT" "large=$OUT/large.ppm"
    ${GPU:-} "$X" "$P" "$OUT" --model "$M" --gen "$GEN" $J
  fi
fi
