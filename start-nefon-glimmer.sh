#!/usr/bin/env bash
# One-click launcher for nefon-serve on Radeon AI PRO R9700 (gfx1201)
# Muse-Glimmer-1.5-30B (EXL3 4.0bpw safetensors) -> model/glimmer
#
# Engine: native MuseGlimmerEngine (52 layers: 39 SWA-2048 + 13 global NoPE),
# NOT the Qwen4 hyperfold path. Differences from start-nefon.sh:
#   - --model points at model/glimmer (Muse-Glimmer-1.5-30B)
#   - no --mtp/--draft-k: those drive the Qwen4 native MTP drafter. Muse uses
#     DFlash-2, whose GGUF drafter (dflash-*.gguf) sits next to the model and
#     is picked up automatically (--draft-model <path.gguf> overrides).
#   - no --photon <adapter.hfp>: Muse PHOTON-DSA is built into the engine
#     (no external adapter file); --prefill-profile photon-dsa enables it.
#   - --kv-cache int8 (not kvarn-k4v4): upstream's fastest Muse config
#     (144 vs 80 tok/s @32K). R9700 has 32 GiB, so 512K ctx costs ~23 GiB.
#   - no --temperature/--top-p/--top-k: the Muse HTTP layer hardcodes
#     temp=1.0 / top_p=0.95 / top_k=64 (== the model card) and ignores the
#     CLI sampling defaults.
#   - --default-max-tokens 65536 / --cap-max-tokens 131072: Muse HTTP defaults
#     to 64K output and accepts requests up to 128K (clamped to remaining
#     context). A safety think budget reserves room for the final answer.
#   - DFlash-2 depth comes from the drafter GGUF metadata: block_size=16
#     (15 draft tokens + anchor per verify step, B=16), 5 drafter layers,
#     3-branch top-2 tree drafting. NEFON_DF2_BLOCK can lower block_size (2..16).
#
# DFlash-2 drafter: model/glimmer/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
# (1.88 GB) is auto-detected. Set NEFON_MUSE_DFLASH2=0 to disable it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN=""
for _d in build-r9700 build-hip-r9700; do
  if [[ -x "$ROOT/nefon/$_d/nefon-serve" ]]; then
    BIN="$ROOT/nefon/$_d/nefon-serve"
    break
  fi
done
MODEL="$ROOT/model/glimmer"
MODEL_ID="muse-glimmer-1.5-30b"

# ffmpeg/ffprobe for image/video inference are installed under ~/.local/bin
export PATH="/home/flamebox/.local/bin:$PATH"

if [[ -z "$BIN" || ! -x "$BIN" ]]; then
  echo "Error: nefon-serve binary not found under nefon/build-r9700 or nefon/build-hip-r9700" >&2
  exit 1
fi
if [[ ! -f "$MODEL/config.json" ]]; then
  echo "Error: model directory is incomplete: $MODEL" >&2
  exit 1
fi

# Restart cleanly if an old instance is running
if pgrep -x nefon-serve >/dev/null 2>&1; then
  echo "Stopping existing nefon-serve..."
  pkill -x nefon-serve || true
  sleep 2
fi

echo "Starting nefon-serve in foreground; press Ctrl+C to stop."
echo "endpoint: http://0.0.0.0:1234/  (OpenAI /v1, Anthropic /v1/messages)"
echo "model   : $MODEL"
echo "model-id: $MODEL_ID"
exec "$BIN" \
  --model "$MODEL" \
  --model-id "$MODEL_ID" \
  --kv-cache int8 \
  --max-context 524288 \
  --prefill-chunk 2048 \
  --prefill-profile photon-dsa \
  --default-max-tokens 65536 \
  --cap-max-tokens 131072 \
  --host 0.0.0.0 --port 1234
