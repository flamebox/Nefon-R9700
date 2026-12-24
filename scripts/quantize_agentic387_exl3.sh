#!/usr/bin/env bash
# Quantize nerkyor/Qwen4-35B-A3B-Agentic387 (HF BF16) to ExLlamaV3 EXL3 4.08bpw
# ("all_4_6" layout) so it can be served by the existing Nefon engine (nefon-serve).
#
# Stages (run all by default):
#   setup    create the venv (CPython 3.12 + torch + exllamav3 1.7.4) and pre-compile
#            the exllamav3 extension for the selected backend
#   stage    build the conversion input dir (symlinks to the BF16 shards + tokenizer files)
#   convert  run exllamav3 convert.py (this is the long part)
#   verify   compare the produced layout against the reference model in ./model
#
# Usage:
#   scripts/quantize_agentic387_exl3.sh [setup|stage|convert|verify|all]
#
# Backend selection (this machine has an R9700 and a 3080 Ti):
#   BACKEND=cuda   quantize on the NVIDIA card (upstream-tuned EXL3 encode kernels)
#   BACKEND=rocm   quantize on the R9700 (RDNA4 path of ExLlamaV3)
#
# Environment overrides:
#   SRC_DIR      BF16 source dir        (default models/agentic387-bf16/BF16)
#   OUT_DIR      EXL3 output dir        (default models/agentic387-exl3-4.08bpw)
#   WORK_DIR     conversion work dir    (default models/agentic387-exl3-work)
#   IN_DIR       staged input dir       (default models/agentic387-exl3-in)
#   VENV_DIR     python venv            (default .venv-exl3 / .venv-exl3-cu)
#   TORCH_WHEEL  torch wheel spec       (default backend specific)
#   TORCH_INDEX  torch wheel index      (default backend specific)
#   ROCM_HOME    ROCm root              (default /opt/rocm)
#   CUDA_HOME    CUDA root              (default /usr/local/cuda)
#   GFX_ARCH     AMD target arch        (default gfx1201)
#   CUDA_ARCH    NVIDIA target arch     (default 8.6, the 3080 Ti)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BACKEND="${BACKEND:-rocm}"
SRC_DIR="${SRC_DIR:-$ROOT/models/agentic387-bf16/BF16}"
OUT_DIR="${OUT_DIR:-$ROOT/models/agentic387-exl3-4.08bpw}"
WORK_DIR="${WORK_DIR:-$ROOT/models/agentic387-exl3-work}"
IN_DIR="${IN_DIR:-$ROOT/models/agentic387-exl3-in}"
TOOLS_DIR="$ROOT/models/tools"
RECIPE="$ROOT/scripts/exl3_all_4_6_recipe.yaml"
ROCM_HOME="${ROCM_HOME:-/opt/rocm}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
GFX_ARCH="${GFX_ARCH:-gfx1201}"
CUDA_ARCH="${CUDA_ARCH:-8.6}"
STAGE="${1:-all}"

case "$BACKEND" in
  rocm)
    VENV_DIR="${VENV_DIR:-$ROOT/.venv-exl3}"
    TORCH_WHEEL="${TORCH_WHEEL-torch==2.16.0+rocm10.1}"
    TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/rocm10.1}"
    ;;
  cuda)
    VENV_DIR="${VENV_DIR:-$ROOT/.venv-exl3-cu}"
    # empty TORCH_WHEEL = use the torch of the base environment (see BASE_PYTHON)
    TORCH_WHEEL="${TORCH_WHEEL-torch==2.16.0+cu132}"
    TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu132}"
    ;;
  *) echo " !! unknown BACKEND: $BACKEND (cuda|rocm)" >&2; exit 1 ;;
esac
# Optional: build the venv on top of an existing environment (inherits its torch).
#   BASE_PYTHON=/home/flamebox/env/nvidia/bin/python BACKEND=cuda ... setup
BASE_PYTHON="${BASE_PYTHON:-}"
# Optional: use an existing interpreter directly, no venv and no package installs.
#   PY_OVERRIDE=/home/flamebox/env/nvidia/bin/python BACKEND=cuda ... setup
PY_OVERRIDE="${PY_OVERRIDE:-}"

# backend-specific environment
if [[ "$BACKEND" == "rocm" ]]; then
  export ROCM_HOME ROCM_PATH="$ROCM_HOME"
  export PYTORCH_ROCM_ARCH="$GFX_ARCH"
  export PATH="$ROCM_HOME/bin:$HOME/.local/bin:$PATH"
else
  export CUDA_HOME
  export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
  export TORCH_CUDA_ARCH_LIST="$CUDA_ARCH"
fi
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MAX_JOBS="${MAX_JOBS:-$(nproc)}"

log() { printf '\n=== %s ===\n' "$*"; }
resolve_python() {
  if [ -n "$PY_OVERRIDE" ]; then echo "$PY_OVERRIDE";
  elif [ -x "$VENV_DIR/bin/python" ]; then echo "$VENV_DIR/bin/python";
  else echo ""; fi
}
die() { printf ' !! %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- setup ----
stage_setup() {
  command -v uv >/dev/null 2>&1 || die "uv not found (https://docs.astral.sh/uv/)"
  [ -d "$SRC_DIR" ] || die "missing BF16 source dir: $SRC_DIR"
  [ -f "$RECIPE" ] || die "missing recipe: $RECIPE"

  log "Backend: $BACKEND  (venv $VENV_DIR, torch ${TORCH_WHEEL:-<inherited>})"
  if [ -n "$PY_OVERRIDE" ]; then
    # Use an existing interpreter as-is (e.g. ~/env/nvidia, which already has a
    # working CUDA torch and the exllamav3 extension compiled for it).
    PY="$PY_OVERRIDE"
    log "Using interpreter: $PY"
  else
    if [ ! -x "$VENV_DIR/bin/python" ]; then
      if [ -n "$BASE_PYTHON" ]; then
        uv venv "$VENV_DIR" --python "$BASE_PYTHON" --system-site-packages
      else
        uv venv "$VENV_DIR" --python 3.12
      fi
    fi
    PY="$VENV_DIR/bin/python"

    if [ -n "$TORCH_WHEEL" ]; then
      log "Installing torch $TORCH_WHEEL"
      uv pip install --python "$PY" \
          --index-strategy unsafe-best-match \
          --extra-index-url "$TORCH_INDEX" \
          "$TORCH_WHEEL"
    else
      log "Reusing the torch of the base environment"
    fi

    log "Installing exllamav3 1.7.4"
    uv pip install --python "$PY" exllamav3==1.7.4
  fi

  log "Verifying the torch build"
  "$PY" - <<'PY'
import sys, torch
print("python  :", sys.version.split()[0])
print("torch   :", torch.__version__)
print("hip     :", torch.version.hip)
print("cuda    :", torch.version.cuda)
print("device  :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NOT VISIBLE")
arches = torch.cuda.get_arch_list() if torch.cuda.is_available() else []
print("archs   :", arches)
if not torch.cuda.is_available():
    raise SystemExit(" !! no GPU visible to torch")
if torch.version.hip:
    if "gfx1201" not in arches and "gfx1200" not in arches:
        raise SystemExit(" !! this torch build has no gfx1200/gfx1201 kernels (RDNA4)")
elif "sm_86" not in arches:
    print(" !! warning: sm_86 not in the arch list:", arches)
PY

  log "Pre-compiling the exllamav3 extension (this takes a while)"
  "$PY" - <<'PY'
import torch, exllamav3
from exllamav3.ext import exllamav3_ext
print(" exllamav3_ext loaded OK")
PY
}

# ---------------------------------------------------------------- stage ----
stage_stage() {
  [ -d "$SRC_DIR" ] || die "missing BF16 source dir: $SRC_DIR"
  [ -f "$TOOLS_DIR/fp8_tokenizer.json" ] || die "missing $TOOLS_DIR/fp8_tokenizer.json"

  log "Building staged input dir: $IN_DIR"
  rm -rf "$IN_DIR"
  mkdir -p "$IN_DIR"
  for f in "$SRC_DIR"/*.safetensors; do
    ln -s "$f" "$IN_DIR/$(basename "$f")"
  done
  for f in config.json configuration.json generation_config.json model.safetensors.index.json \
           preprocessor_config.json processor_config.json video_preprocessor_config.json \
           tokenizer_config.json tiktoken.model tokenization_qwen4.py encoding_qwen4.py \
           processing_qwen4.py qwen4_detector.py; do
    [ -f "$SRC_DIR/$f" ] && cp "$SRC_DIR/$f" "$IN_DIR/$f"
  done
  # exllamav3 needs a HF tokenizer.json for the calibration corpus; the repo ships it
  # in FP8/ (same tokenizer as the BF16 tree), and the chat template for the server.
  cp "$TOOLS_DIR/fp8_tokenizer.json" "$IN_DIR/tokenizer.json"
  cp "$TOOLS_DIR/fp8_chat_template.jinja" "$IN_DIR/chat_template.jinja"
  echo " staged $(ls -1 "$IN_DIR" | wc -l) files"
}

# -------------------------------------------------------------- convert ----
stage_convert() {
  [ -d "$IN_DIR" ] || die "missing staged input dir: $IN_DIR (run: $0 stage)"
  PY="$(resolve_python)"

  log "Quantizing: $IN_DIR -> $OUT_DIR"
  echo "    backend  : $BACKEND"
  echo "    work dir : $WORK_DIR"
  echo "    log      : $ROOT/models/agentic387-exl3-convert.log"
  mkdir -p "$WORK_DIR"

  set -x
  "$PY" -m exllamav3.conversion.convert_model \
      -i "$IN_DIR" \
      -o "$OUT_DIR" \
      -w "$WORK_DIR" \
      -b 4.08 \
      -hb 6 \
      -mb 4 \
      -hq \
      -rcp "$RECIPE" \
      -vb 16 \
      -ngb 4 \
      -cb mul1 \
      --out_scales auto \
      -cr 250 \
      -cc 2048 \
      -ss 8192 \
      -d 0 \
      2>&1 | tee "$ROOT/models/agentic387-exl3-convert.log"
  set +x

  log "Conversion finished"
}

# --------------------------------------------------------------- verify ----
stage_verify() {
  [ -d "$OUT_DIR" ] || die "missing output dir: $OUT_DIR"
  PY="$(resolve_python)"
  "$PY" "$ROOT/scripts/verify_exl3_layout.py" "$OUT_DIR" --ref "$ROOT/model"
}

case "$STAGE" in
  setup)   stage_setup ;;
  stage)   stage_stage ;;
  convert) stage_convert ;;
  verify)  stage_verify ;;
  all)     stage_setup; stage_stage; stage_convert; stage_verify ;;
  *)       die "unknown stage: $STAGE (setup|stage|convert|verify|all)" ;;
esac
