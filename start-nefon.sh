#!/usr/bin/env bash
# One-click launcher for nefon-serve on Radeon AI PRO R9700 (gfx1201)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$ROOT/nefon/build-hip-r9700/nefon-serve"
MODEL="$ROOT/model"

# ffmpeg/ffprobe for image/video inference are installed under ~/.local/bin
export PATH="/home/flamebox/.local/bin:$PATH"

if [[ ! -x "$BIN" ]]; then
  echo "Error: nefon-serve binary not found: $BIN" >&2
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
exec "$BIN" \
  --model "$MODEL" \
  --vram-arena-mib 30720 \
  --kv-cache kvarn-k4v4 \
  --max-context 1048576 \
  --prefix-ring-gib 16 \
  --prefill-chunk 4096 \
  --default-max-tokens 65536 \
  --cap-max-tokens 131072 \
  --mtp --draft-k 3 \
  --host 0.0.0.0 --port 1234
