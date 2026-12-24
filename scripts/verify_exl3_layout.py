#!/usr/bin/env python3
"""
Structural check of an EXL3 model directory produced by ExLlamaV3.

Compares the quantized layout of a converted model against a reference model
(e.g. the Swift-Qwen4 EXL3 4.08bpw model in ./model) and prints a PASS/FAIL
report for the invariants the Nefon loader and its fast paths rely on:

  * routed MoE experts at 4 bpw (Nefon's 4-bit MoE kernels)
  * attention / GDN / shared experts / lm_head at 6 bpw
  * MTP head: fc_* at 5 bpw, attn + shared expert at 6 bpw, experts at 4 bpw
  * vision tower and token embedding kept in BF16
  * PLE n-gram table present as an EXL3 trellis table (K=4, mul1)

Usage:
  scripts/verify_exl3_layout.py <model_dir> [--ref <reference_model_dir>]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys

REQUIRED_FILES = [
    "config.json",
    "model.safetensors.index.json",
    "quantization_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tiktoken.model",
    "ngram_embedding.safetensors",
]


def read_safetensors_header(path: str) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


def collect_headers(model_dir: str) -> dict:
    tensors: dict[str, dict] = {}
    for name in sorted(os.listdir(model_dir)):
        if not name.endswith(".safetensors") or name == "ngram_embedding.safetensors":
            continue
        tensors.update(read_safetensors_header(os.path.join(model_dir, name)))
    return tensors


def trellis_bits(shape: list[int]) -> float | None:
    """EXL3 trellis layout: last dim is 16 * bpw (64 = 4 bpw, 80 = 5, 96 = 6)."""
    if not shape:
        return None
    bpw = shape[-1] / 16.0
    return int(bpw) if float(bpw).is_integer() else bpw


def classify(name: str) -> tuple[str, float | None]:
    """(class, bpw) for one EXL3 tensor name."""
    if not name.endswith(".trellis"):
        return ("non-quant", None)
    bits = None
    return (name, bits)


def summarize(model_dir: str) -> dict:
    tensors = collect_headers(model_dir)
    classes: dict[str, list[float]] = {}

    def add(cls: str, bpw: float):
        classes.setdefault(cls, []).append(bpw)

    for name, meta in tensors.items():
        if name.endswith(".trellis"):
            bpw = trellis_bits(meta["shape"])
        elif name.endswith((".suh", ".svh")):
            continue
        else:
            continue
        key = name[: -len(".trellis")]
        if key.startswith("mtp."):
            if ".mlp.experts." in key:
                cls = "mtp.experts"
            elif key.startswith("mtp.fc_"):
                cls = "mtp.fc"
            elif ".self_attn." in key:
                cls = "mtp.attn"
            elif ".shared_expert." in key:
                cls = "mtp.shared"
            else:
                cls = "mtp.other"
        elif key.startswith("lm_head"):
            cls = "lm_head"
        elif ".mlp.experts." in key:
            cls = "trunk.experts"
        elif ".linear_attn." in key:
            cls = "trunk.gdn"
        elif ".self_attn.indexer." in key:
            cls = "trunk.indexer"
        elif ".self_attn." in key:
            cls = "trunk.qsa"
        elif ".shared_expert." in key:
            cls = "trunk.shared"
        else:
            cls = "trunk.other"
        add(cls, bpw)

    # dtypes of the tensors that must stay unquantized
    dtypes = {}
    for name, meta in tensors.items():
        if name.endswith(".weight") and not name.endswith(".trellis"):
            if "embed_tokens" in name:
                dtypes["embed_tokens"] = meta["dtype"]
            elif "visual" in name:
                dtypes.setdefault("vision", meta["dtype"])
    return {"classes": classes, "dtypes": dtypes, "tensor_count": len(tensors)}


def ngram_info(model_dir: str) -> dict:
    path = os.path.join(model_dir, "ngram_embedding.safetensors")
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    meta = header.pop("__metadata__", {})
    shards = [k for k in header if k.endswith(".trellis")]
    rows = 0
    if shards:
        rows = header[shards[0]]["shape"][0] * len(shards)
    return {
        "metadata": meta,
        "shards": len(shards),
        "rows": rows,
        "size_gb": os.path.getsize(path) / 1024 ** 3,
    }


def bit_hist(bps: list[float]) -> dict:
    hist: dict[float, int] = {}
    for b in bps:
        hist[b] = hist.get(b, 0) + 1
    return dict(sorted(hist.items()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--ref", default=None, help="reference model dir to compare against")
    args = ap.parse_args()

    model_dir = os.path.abspath(args.model_dir)
    if not os.path.isdir(model_dir):
        print(f" !! not a directory: {model_dir}")
        return 2

    print(f"== model: {model_dir}")
    missing = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(model_dir, f))]
    for f in REQUIRED_FILES:
        mark = "ok " if os.path.exists(os.path.join(model_dir, f)) else "MISS"
        print(f"   [{mark}] {f}")
    if missing:
        print(f" !! missing files: {', '.join(missing)}")

    cfg_path = os.path.join(model_dir, "config.json")
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path))
        qcfg = cfg.get("quantization_config", {}) or {}
        print(f"   architectures : {cfg.get('architectures')}")
        print(f"   model_type    : {cfg.get('model_type')}")
        print(f"   quant config  : {json.dumps({k: v for k, v in qcfg.items() if k != 'tensor_storage'})}")
        print(f"   tie_word_emb  : {cfg.get('tie_word_embeddings')}")

    info = summarize(model_dir)
    print(f"   tensors       : {info['tensor_count']}")
    print("   bit layout (class: bpw -> count):")
    for cls in sorted(info["classes"]):
        print(f"      {cls:16s} {bit_hist(info['classes'][cls])}")
    print(f"   dtypes        : {info['dtypes']}")

    ng = ngram_info(model_dir)
    if ng:
        print(f"   ngram table   : {ng['shards']} shards, {ng['rows']:,} rows, {ng['size_gb']:.2f} GB")
        print(f"      metadata   : {json.dumps(ng['metadata'])}")

    failures = 0
    expect = {
        "trunk.experts": {4},
        "trunk.gdn": {6},
        "trunk.qsa": {6},
        "trunk.indexer": {6},
        "trunk.shared": {6},
        "lm_head": {6},
        "mtp.experts": {4},
        "mtp.fc": {5},
        "mtp.attn": {6},
        "mtp.shared": {6},
    }
    print("   expected layout:")
    for cls, bits in expect.items():
        got = set(bit_hist(info["classes"].get(cls, [])).keys())
        ok = got == bits
        failures += 0 if ok else 1
        print(f"      [{'ok ' if ok else 'BAD'}] {cls:16s} want {sorted(bits)} got {sorted(got)}")

    emb = info["dtypes"].get("embed_tokens")
    vis = info["dtypes"].get("vision")
    for label, val, want in (("embed_tokens", emb, "BF16"), ("vision", vis, "BF16")):
        ok = val == want
        failures += 0 if ok else 1
        print(f"      [{'ok ' if ok else 'BAD'}] {label:16s} want {want} got {val}")

    if ng:
        md = ng["metadata"]

        def as_int(v):
            try:
                return int(v)
            except (TypeError, ValueError):
                return v

        ok = (as_int(md.get("K")) == 4 and md.get("codebook") == "mul1"
              and as_int(md.get("row_dim")) == 128)
        failures += 0 if ok else 1
        print(f"      [{'ok ' if ok else 'BAD'}] ngram table    want K=4 mul1 row_dim=128 "
              f"got K={md.get('K')} codebook={md.get('codebook')} row_dim={md.get('row_dim')}")

    if args.ref:
        ref_dir = os.path.abspath(args.ref)
        if os.path.isdir(ref_dir):
            ref = summarize(ref_dir)
            print(f"== reference: {ref_dir}")
            for cls in sorted(ref["classes"]):
                mine = bit_hist(info["classes"].get(cls, []))
                theirs = bit_hist(ref["classes"].get(cls, []))
                same = mine == theirs
                failures += 0 if same else 1
                print(f"      [{'ok ' if same else 'BAD'}] {cls:16s} ref {theirs} vs new {mine}")
            print(f"   reference dtypes: {ref['dtypes']}")

    print(f"\n== {'PASS' if failures == 0 else f'{failures} CHECK(S) FAILED'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
