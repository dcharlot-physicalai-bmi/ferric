#!/usr/bin/env bash
# Qwen4 (qwen4exp) with a picture: ferric against the reference (llama.cpp built from the snapshot that
# knows qwen4exp), stage by stage: preprocessed pixels, the tower's rows, rotary positions, the logits of
# the whole prompt, the greedy answer, and controls with another picture in its place.
#
#   scripts/qwen4exp_mm_vs_reference.sh <model-00001-of-0000N.gguf> <mmproj.gguf> <reference source dir> <work dir> [<picture.ppm> <question> ...]
#
# Without pictures it draws two (tests/fixtures/qwen4exp_mm/make.py: a red disc, 320x320; a page with
# printed words, 500x220). Any P6 file may be named, a photograph for one.
#
# Steps: build the reference with its picture code (out of the source tree, Vulkan on Linux, Metal on a
# Mac) and refgen/qwen4exp_mm.cpp against it; run it in single precision (the run ferric is held to, with
# its routing recorded) and as it ships (the size of the reference against itself); run the AUTHORS' tower
# on the CPU when MM_PYTHON names a Python with torch and transformers >= 5.19; run ferric; compare every
# routing decision (qwen4exp_router.py): ferric may part from the reference only at near-ties. Of the two halves
# the tower's can run elsewhere: see --tower-only and "-" in the tools' headers.
# MM_BUILD_ONLY=1 stops after building the reference (no GPU); MM_TOWER_ONLY=1 after the tower. GPU steps go through gpu-lock when it is installed.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ $# -ge 4 ] || { sed -n 2,9p "$0"; exit 2; }
PY="${PYTHON:-python3}"; "$PY" -c "import numpy" 2>/dev/null || { echo "$PY has no numpy, which the comparison of the routing needs: name one that has in PYTHON"; exit 2; }
M="$1"; P="$2"; SRC="$3"; T="$4"; shift 4
mkdir -p "$T"; T="$(cd "$T" && pwd)"
BIN="${CARGO_TARGET_DIR:-$ROOT/target}/release/examples/qwen4exp_mm"
[ -x "$BIN" ] || { echo "build first: cargo build --release -p ferric-llama --example qwen4exp_mm"; exit 2; }
GPU=(); [ -x "$HOME/.local/bin/gpu-lock" ] && GPU=("$HOME/.local/bin/gpu-lock" run --lane kiln-intelligence --job qwen4-mm --)
B="$T/ref-build"; X="$T/qwen4exp_mm"
if [ ! -x "$X" ]; then
  [ "$(uname)" = Darwin ] && VK=OFF || VK=ON
  cmake -S "$SRC" -B "$B" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_VULKAN=$VK -DLLAMA_BUILD_MTMD=ON -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF > "$T/ref-build.log"
  cmake --build "$B" --target mtmd llama -j "${CARGO_BUILD_JOBS:-8}" >> "$T/ref-build.log"
  if [ "$(uname)" = Darwin ]; then LIBS="-framework Accelerate -framework Metal -framework MetalKit -framework Foundation"
  else LIBS="-lvulkan $(ls /usr/lib/*/libshaderc_shared.so /usr/lib/*/libshaderc.so 2>/dev/null | head -1) -lgomp -ldl"; fi
  A="$(find "$B" -name '*.a')"
  # shellcheck disable=SC2086
  c++ -O2 -std=c++17 -I"$SRC/include" -I"$SRC/ggml/include" -I"$SRC/tools/mtmd" -I"$SRC/ggml/src" -I"$SRC/ggml/src/ggml-metal" "$ROOT/crates/ferric-llama/examples/refgen/qwen4exp_mm.cpp" $A $A $A $LIBS -lpthread -o "$X"
fi
[ -z "${MM_BUILD_ONLY:-}" ] || { ls -l "$X"; exit 0; }
python3 "$ROOT/crates/ferric-llama/tests/fixtures/qwen4exp_mm/make.py" "$T"
[ $# -gt 0 ] || set -- "$T/circle.ppm" "What shape is in this picture, and what colour is it? Answer in one short sentence." \
                       "$T/words.ppm" "What words are written in this picture? Answer with the words only."
REF=(); REF2=(); OURS=(); k=0
while [ $# -ge 2 ]; do
  k=$((k+1)); printf '<|im_start|>user\n<__media__>%s<|im_end|>\n<|im_start|>assistant\n<think></think>' "$2" > "$T/q$k.txt"
  REF+=("$1" "$T/q$k.txt" "$T/r$k"); REF2+=("$1" "$T/q$k.txt" "$T/r$k.half"); OURS+=("$1" "$T/r$k"); shift 2
done
MODE=(--gen 32); [ -n "${MM_TOWER_ONLY:-}" ] && MODE=(--tower-only)
env GGML_VK_DISABLE_F16=1 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 GGML_VK_DISABLE_MMVQ=1 QWEN4_FLOAT=1 QWEN4_MM_NOFLASH=1 QWEN4_ROUTES=1 \
  ${GPU[@]+"${GPU[@]}"} "$X" "$M" "$P" "${MODE[@]}" "${REF[@]}" 2> "$T/ref.err"
${GPU[@]+"${GPU[@]}"} "$X" "$M" "$P" "${MODE[@]}" "${REF2[@]}" 2> "$T/ref2.err"
[ -z "${MM_PYTHON:-}" ] || HF_HUB_OFFLINE=1 "$MM_PYTHON" "$ROOT/crates/ferric-llama/examples/refgen/qwen4exp_vision_ref.py" "$P" "${OURS[@]}"
# the page as a control is another picture for the disc; the blank one shows what the picture adds
CTL=(--free --router --control "$T/blank.ppm" --control "$T/words.ppm"); [ -n "${MM_TOWER_ONLY:-}" ] && CTL=(--tower-only)
fail=0; ${GPU[@]+"${GPU[@]}"} "$BIN" "$M" "$P" --other .half "${CTL[@]}" "${OURS[@]}" || fail=1
[ -z "${MM_TOWER_ONLY:-}" ] || exit $fail
for i in $(seq 1 $k); do
  n=$(tr ',' '\n' < "$T/r$i.ids" | grep -c .)
  "$PY" "$ROOT/scripts/qwen4exp_router.py" "$T/r$i.imposed.rt" "$T/r$i.rt" --imposed --upto $((n+31)) --label "picture $i, what ferric would have picked on the reference's state" || fail=1
  "$PY" "$ROOT/scripts/qwen4exp_router.py" "$T/r$i.free.rt" "$T/r$i.rt" --upto $n --label "picture $i, ferric routing for itself on the reference's rows" || fail=1
done
exit $fail
