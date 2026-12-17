#!/usr/bin/env bash
# Usage: bench_ctx.sh <approx_words> [max_tokens] [tag]
# Sends a unique long prompt (no prefix-cache hit) and prints the server's log line.
set -euo pipefail
N=${1:-20000}
MAXTOK=${2:-64}
TAG=${3:-ctx$N}
TMP=$(mktemp /tmp/bench_ctx_XXXX.json)
python3 - "$N" "$MAXTOK" "$TMP" <<'PY'
import json, random, sys
n = int(sys.argv[1]); max_tok = int(sys.argv[2]); out_path = sys.argv[3]
random.seed(n * 7919 + 13)
vocab = ["alpha","bravo","charlie","delta","echo","fox","golf","hotel","india","juliet",
         "kilo","lima","mike","november","oscar","papa","quebec","romeo","sierra","tango",
         "uniform","victor","whiskey","xray","yankee","zulu","vector","matrix","tensor","kernel"]
words = []
for i in range(n):
    words.append(random.choice(vocab))
    if i % 12 == 11:
        words.append(str(random.randint(1000, 999999)))
text = " ".join(words)
body = {"model": "swift-qwen4-35b-a3b-uncensored-heretic-exl3-4.08bpw",
        "messages": [{"role": "user", "content": text + "\n\nReply with exactly the number 7 and nothing else."}],
        "max_tokens": max_tok, "temperature": 0.0, "stream": False}
with open(out_path, "w") as f:
    json.dump(body, f)
PY
START=$(date +%s.%N)
RESP=$(curl -s -X POST http://127.0.0.1:1234/v1/chat/completions -H 'Content-Type: application/json' --data-binary "@$TMP")
END=$(date +%s.%N)
rm -f "$TMP"
echo "[$TAG] wall=$(echo "$END - $START" | bc)s"
echo "$RESP" | python3 -c "import json,sys; d=json.load(sys.stdin); print('usage:',d.get('usage',{})); print('out:',repr(d['choices'][0]['message']['content'])[:120])"
