#!/usr/bin/env bash
# Inkling 2 pictures on ferric against llama.cpp snapshot 4530d1c836d8: from the picture's pixels to the
# greedy answer, stage by stage.
#
#   scripts/inkling2_vision_vs_reference.sh <Inkling-2-*.gguf> <mmproj-Inkling-2-*.gguf> [phase ...]
#
# Phases (default: pics tool ref ferric large):
#   pics     the pictures as raw RGB, so both sides start from the same bytes: a red circle (320x240, a
#            whole number of 40 px squares), a page of printed words (530x350, padded), a photograph
#            enlarged to 448x280 (padded), blue and green shapes (640x640, where the position table is
#            used as it is) and the photograph at 2240x1400 (over the cap, shrunk to 1000 rows)
#   tool     build refgen/inkling2_vision_ref against the reference build in REF_BUILD / source REF_SRC
#   ref      every stage, the logits and 32 greedy steps of the reference on the first four
#   ferric   the same through examples/inkling2_vision, which compares and judges (see its header)
#   large    both sides on the large picture, 64 greedy steps, the reference's routing recorded and
#            imposed: a prompt past the 1024-token window (its logits take 0.9 GB of OUT)
#
# ⚠ The reference's BLAS device leaves a multiply with fewer than 32 rows to the host kernels, which
# round activations to 8 bits. A picture of fewer than 32 rows (the photograph at its own 224x140: 24)
# is then 6e-3 off in `projected` alone, 5e-6 in the stage before. Recomputed in float64 from the
# reference's own input, its result is 6.2e-3 from exact arithmetic and 3.6e-5 from arithmetic with that
# rounding. So every judged picture here has more than 32 rows.
# Between its own paths the reference's `projected` differs from itself by 2e-2 to 7e-2 (host kernels)
# and 1.2e-3 (GPU with flash attention), relative RMS against the BLAS path used here.
#
# Measured 2026-12-26, Inkling-2-Mini-UD-Q4_K_M + mmproj Q8_0, M3 Ultra, the text model on the device:
#              rows  `projected` rel. RMS  prompt+steps  max |d| logit  median row  top token   greedy
#     circle     48  6.7e-6                 76 + 31      4.1e-3         7.5e-5      107 / 107   32 / 32
#     page      126  5.5e-6                155 + 31      7.0e-4         4.4e-5      186 / 186   32 / 32
#     photo      84  5.7e-6                112 + 31      7.7e-4         4.9e-5      143 / 143   32 / 32
#     shapes    256  1.4e-5                284 + 31      8.8e-2         5.9e-4      315 / 315   32 / 32
#     large    1000  8.3e-6               1029 + 63      1.4e+1         2.3e-2     1086 / 1092  64 / 64
#       its routing imposed                              2.4e-1         2.7e-4     1091 / 1092
#   Pixels identical on all five. The six other top tokens of `large` are inside the picture, where nothing
#   reads them; 5 of 52416 routing decisions fell the other way, all at margins under 9e-5. Moving the
#   reference's rows by 1e-5 moves ferric's own logits there by up to 3.3 (median row 2.6e-4), which is
#   what `large` is held to; the four others are held to fixed bounds.
#   Without rounding the pixels to half precision (the text model then still partly on the host): `projected` 1.4e-4, 4.8e-4, 2.6e-3, 4.0e-4, 4.6e-3; the
#   same greedy ids on the first four, 280 of 315 top tokens on `shapes`, and through the server one clause
#   of the answer about `large` was another.
#
# Env: OUT (work folder, default $CARGO_TARGET_DIR/inkling2-vision), GPU (a command that takes the
# shared GPU, e.g. "gpu-lock run --lane L --job J --"), REF_DEV (blas), GEN (32),
# PREBUILT=1 (do not call cargo).
# Needs python3 with Pillow for `pics`.
set -euo pipefail
M="$1"; P="$2"; shift 2
PH="${*:-pics tool ref ferric large}"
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
    im = Image.open(path).convert("RGB")
    if name == "photo":
        im.resize((2240, 1400), Image.BICUBIC).save(f"{out}/large.ppm")
        im = im.resize((448, 280), Image.BICUBIC)
    im.save(f"{out}/{name}.ppm")
PY
  for n in $ASK large; do prompt "$Q1" > "$OUT/$n.txt"; done
  prompt 'What is in this photograph? Answer in one or two sentences.' > "$OUT/large.txt"
  prompt 'Read the words on this page aloud, exactly as printed.' > "$OUT/page.txt"
fi
if has tool; then
  LIBS="$(find "$REF_BUILD" -name '*.a' | tr '\n' ' ')"
  c++ -O2 -std=c++17 -Wno-deprecated-declarations -I"$REF_SRC/include" -I"$REF_SRC/ggml/include" -I"$REF_SRC/tools/mtmd" \
    crates/ferric-llama/examples/refgen/inkling2_vision_ref.cpp $LIBS $LIBS \
    -framework Accelerate -framework Metal -framework MetalKit -framework Foundation -lpthread -o "$OUT/inkling2_vision_ref"
fi
R="$OUT/inkling2_vision_ref $M $P $OUT --dev ${REF_DEV:-blas}"
ref() { ${GPU:-} $R --gen "$1" "${@:2}" 2>"$OUT/ref.log" || { tail -5 "$OUT/ref.log"; exit 1; }; }
X="$T/release/examples/inkling2_vision"
if { has ferric || has large; } && [ -z "${PREBUILT:-}" ]; then cargo build --release -q -p ferric-llama --example inkling2_vision; fi
job() { echo "$1=$OUT/$1.ppm=$OUT/$1.txt"; }
if has ref; then ref "$GEN" $(for n in $ASK; do job $n; done); fi
rc=0
if has ferric; then ${GPU:-} "$X" "$P" "$OUT" --model "$M" $(for n in $ASK; do echo "$n=$OUT/$n.ppm"; done) || rc=1; fi
if has large; then
  ref 64 --router "$(job large)"
  ${GPU:-} "$X" "$P" "$OUT" --model "$M" "large=$OUT/large.ppm" || rc=1
  # Every decision ferric would have made otherwise on the reference's state, with its margin.
  python3 scripts/qwen4exp_router.py "$OUT/large.rt.ferric" "$OUT/large.rt" --imposed --k 8 --experts 128 --what "selection score" --label "  what ferric would have chosen" --list 6 || true
fi
exit $rc
