#!/usr/bin/env python3
"""
Prose-first decode & prefill benchmark for DeepSeek-V4.1 (or any OpenAI-compatible nefon-serve).
Mirrors the prompt set of reports/rtx3090ti-tr-pro-5975wx/bench_nefon.py, running prose first.

Usage:
    python3 nefon/tools/bench_dsv41.py --url http://127.0.0.1:8941 --decode --nothink [--out out.json]
"""

import argparse
import glob
import json
import os
import random
import time
import urllib.request

PROMPTS = [
    ("prose_story", "Write a 900-word short story about a lighthouse keeper who discovers the light has been signaling to someone across the sea."),
    ("prose_essay", "Write a detailed essay (about 800 words) on why mixture-of-experts architectures changed local LLM inference economics."),
    ("prose_vi", "Viết một bài văn khoảng 700 chữ tiếng Việt kể về một buổi chợ quê ngày Tết."),
    ("code_lru", "Write a complete, production-quality Python implementation of an LRU cache with TTL expiry, thread safety, and full type hints, followed by pytest unit tests covering all edge cases."),
    ("code_rust", "Implement in Rust a generic binary search tree with insert, delete, in-order iterator, and height balance check. Include doc comments and a main() demo."),
    ("code_refactor", "Write a TypeScript Express REST API for a todo app with CRUD endpoints, zod validation, error middleware, and an in-memory repository class. Full code only."),
    ("code_cuda", "Write a CUDA C++ kernel for tiled matrix multiplication using shared memory, with host code that allocates, launches, times it with cudaEvent, and verifies against a CPU reference."),
]


def ask_stream(url, model, msgs, max_tokens, thinking, effort=None, api_key=""):
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
        "messages": msgs,
    }
    if not thinking:
        payload["reasoning_effort"] = "none"
    elif effort is not None:
        payload["reasoning_effort"] = effort
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        hdrs,
    )
    t0 = time.monotonic()
    first = None
    usage = None
    out = []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices") or []:
                dl = c.get("delta") or {}
                piece = dl.get("content") or dl.get("reasoning_content")
                if piece:
                    if first is None:
                        first = time.monotonic()
                    out.append(piece)
    end = time.monotonic()
    if first is None:
        first = end
    pt = (usage or {}).get("prompt_tokens", 0)
    ct = (usage or {}).get("completion_tokens", 0)
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    ttft = first - t0
    dec_s = max(1e-6, end - first)
    return {
        "in": pt,
        "cached": cached,
        "out": ct,
        "ttft": round(ttft, 3),
        "prefill": round(pt / max(1e-6, ttft), 1),
        "decode": round(max(0, ct - 1) / dec_s, 2),
        "text_head": "".join(out)[:240],
    }


def load_corpus(limit_chars=9_000_000):
    rng = random.Random(1)
    files = glob.glob("/usr/lib/python3*/*.py") + glob.glob("/usr/lib/python3*/*/*.py") + glob.glob("/usr/share/doc/*/copyright")
    rng.shuffle(files)
    parts = []
    total = 0
    for f in files:
        if total > limit_chars:
            break
        try:
            if os.path.getsize(f) < 400_000:
                txt = open(f, errors="ignore").read()
                parts.append(txt)
                total += len(txt)
        except OSError:
            pass
    return "\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8941")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--label", default="dsv41")
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--prefill", action="store_true")
    ap.add_argument("--nothink", action="store_true")
    ap.add_argument("--prose-only", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--prefill-lens", default="4000,8000,16000,32000,64000,128000,256000,500000")
    ap.add_argument("--api-key", default=os.environ.get("NEFON_API_KEY", ""))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model = args.model
    if model == "auto":
        with urllib.request.urlopen(f"{args.url.rstrip('/')}/health", timeout=15) as r:
            h = json.loads(r.read().decode("utf-8"))
        model = h.get("model") or h.get("model_id") or "deepseek-v4.1-flash"

    res = {"label": args.label, "model": model, "time": time.strftime("%F %T"), "decode": [], "prefill": []}
    if args.decode:
        modes = (False,) if args.nothink else (False, True)
        items = [x for x in PROMPTS if (not args.prose_only or x[0].startswith("prose_"))]
        for think in modes:
            for k, p in items:
                r = ask_stream(args.url, model, [{"role": "user", "content": p}], args.max_tokens, think, api_key=args.api_key)
                r["k"] = k
                r["think"] = think
                res["decode"].append(r)
                print(f"{'T' if think else '-'} {k:14s} {r['decode']:6.2f} t/s  out={r['out']:4d}  ttft={r['ttft']:.3f}s  cached={r['cached']}", flush=True)
    if args.prefill:
        corpus = load_corpus()
        off = 0
        for n in [int(x) for x in args.prefill_lens.split(",") if x.strip()]:
            chars = int(n * 3.3)
            txt = corpus[off:off + chars]
            off += chars
            if off > max(0, len(corpus) - 1_000_000):
                off = 0
            r = ask_stream(args.url, model, [{"role": "user", "content": f"[{args.label}-{n}-{time.time()}]\n{txt}\n\nIn one sentence, what kinds of documents are above?"}], 32, False, api_key=args.api_key)
            res["prefill"].append(r)
            print(f"prefill in={r['in']:7d} ttft={r['ttft']:7.2f}s  {r['prefill']:7.1f} t/s", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
