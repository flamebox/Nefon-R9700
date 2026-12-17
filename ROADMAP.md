# Nefon Inference Engine — Architecture Upgrades & Experiments Roadmap

Tracked engineering tasks and R&D experiments mapped against the **`v0.4.13`** codebase.
Want to pick up an item? Comment on its GitHub Issue to claim it and review [`CONTRIBUTING.md`](CONTRIBUTING.md) for our cross-backend (CUDA + ROCm/HIP) and quality-gate requirements (CTest parity, KL Divergence, Verbatim Copy-Context, and Live Tool-Call checks).

## Summary Index

| Issue | Priority | Baseline Status (`v0.4.13`) | Area / Labels | Title |
| :--- | :---: | :---: | :--- | :--- |
| [#24](https://github.com/catonooka/nefon/issues/24) | **P0** | PARTIAL in `v0.4.13` | `enhancement`, `photon`, `accuracy` | feat(photon): Implement Exact-Tail and Entropy-Gated PHOTON compression (dynamic 1:1 / 4:1 / 8:1 ratios) |
| [#25](https://github.com/catonooka/nefon/issues/25) | **P1** | TODO in `v0.4.13` | `enhancement`, `photon`, `tooling` | feat(photon): Add on-device CLI self-calibration tool for checkpoint-specific `.hfp` adapters |
| [#26](https://github.com/catonooka/nefon/issues/26) | **P0** | PARTIAL in `v0.4.13` | `enhancement`, `kernels`, `quantization` | feat(exl3): Support EXL3 `mul1` half-bit and per-module mixed-bitrate checkpoints |
| [#27](https://github.com/catonooka/nefon/issues/27) | **P0** | 90% DONE in `v0.4.13` | `performance`, `rocm`, `kernels` | perf(hip): Complete RDNA3/4 `sudot4` INT8 intrinsics, `gfx1200` RDNA4 verification, and `kvarn_kv` ROCm parity |
| [#28](https://github.com/catonooka/nefon/issues/28) | **P1** | PARTIAL in `v0.4.13` | `performance`, `kernels` | perf(kernels): Fuse 4-stream HyperConnections (gated residual) with block-scaled FP8 residual storage |
| [#29](https://github.com/catonooka/nefon/issues/29) | **P0** | 85% DONE in `v0.4.13` | `performance`, `cuda`, `rocm` | perf(runtime): Extend 40-layer CUDA/HIP Graph capture to `--mtp` draft loops, bucketed verify widths, and TPOT jitter metrics |
| [#30](https://github.com/catonooka/nefon/issues/30) | **P0** | PARTIAL in `v0.4.13` | `performance`, `memory` | perf(memory): Implement Layer-0 lookahead async `io_uring` NVMe prefetch for 20.5B/51B Engram (PLE) tables |
| [#31](https://github.com/catonooka/nefon/issues/31) | **P1** | PARTIAL / IN REVIEW in `v0.4.13` | `enhancement`, `memory`, `long-context` | feat(kv-cache): Decouple QSA Compressed Index Keys (L1 VRAM) from unselected Main KV (L2 Host RAM) for 512K–1M context |
| [#32](https://github.com/catonooka/nefon/issues/32) | **P2** | TODO in `v0.4.13` | `experiment`, `memory`, `prefix-cache` | feat(kv-cache): Experiment with Attention-Matching KV compaction for L2/L3 prefix spills |
| [#33](https://github.com/catonooka/nefon/issues/33) | **P1** | 75% DONE in `v0.4.13` | `enhancement`, `speculative-decoding` | feat(spec): Standalone EXL3 MTP quantizer/exporter, PrefixRing MTP catch-up, and drafter benchmark matrix |
| [#34](https://github.com/catonooka/nefon/issues/34) | **P1** | PARTIAL in `v0.4.13` | `experiment`, `speculative-decoding`, `performance` | perf(spec): Add recursive self-distillation drafter sweeps and expert-coalesced tree verification |
| [#35](https://github.com/catonooka/nefon/issues/35) | **P2** | PARTIAL in `v0.4.13` | `enhancement`, `serving`, `performance` | feat(serving): Add Copy-on-Write GDN state and refcounted paged QSA KV to continuous micro-batching (`B=2..8`) |
| [#36](https://github.com/catonooka/nefon/issues/36) | **P1** | TODO in `v0.4.13` | `enhancement`, `tool-calling`, `serving` | feat(serving): Integrate zero-overhead CPU-async FSM constrained decoding for JSON Schema and tool calls |
| [#37](https://github.com/catonooka/nefon/issues/37) | **P2** | PARTIAL in `v0.4.13` | `enhancement`, `offload`, `compatibility` | feat(offload): Support cold-expert CPU offloading for 16 GB GPUs and `config.json`-driven EXL3 model loading |
| [#38](https://github.com/catonooka/nefon/issues/38) | **P1** | PARTIAL in `v0.4.13` | `benchmark`, `ci`, `documentation` | bench(quality): Publish unified automated quality and latency matrix (`KLD, Perplexity, RULER, LongCodeBench`) |

## 1. PHOTON Prefill & Long-Context Fidelity

- [ ] **[#24](https://github.com/catonooka/nefon/issues/24) — [P0] feat(photon): Implement Exact-Tail and Entropy-Gated PHOTON compression (dynamic 1:1 / 4:1 / 8:1 ratios)** *(PARTIAL in `v0.4.13`)*
  - **Labels:** `P0`, `enhancement`, `photon`, `accuracy`
  - **Target:** Retain **>= 98%** variable-name and line-number accuracy vs. uncompressed lossless baseline on **LongCodeBench 128K** while sustaining **> 5,500 tok/s** cold prefill on a single 24 GB GPU.
- [ ] **[#25](https://github.com/catonooka/nefon/issues/25) — [P1] feat(photon): Add on-device CLI self-calibration tool for checkpoint-specific `.hfp` adapters** *(TODO in `v0.4.13`)*
  - **Labels:** `P1`, `enhancement`, `photon`, `tooling`
  - **Target:** Complete calibration in **< 10 minutes** on a single **24 GB GPU** (CUDA or ROCm) without BF16 base weights, eliminating distribution drift on community fine-tunes and quants (e.g., `MACaQ-R-EXL3`, `Heretic`, `Mia-AiLab`).

## 2. EXL3 Kernels, ROCm/HIP & Graph Execution

- [ ] **[#26](https://github.com/catonooka/nefon/issues/26) — [P0] feat(exl3): Support EXL3 `mul1` half-bit and per-module mixed-bitrate checkpoints** *(PARTIAL in `v0.4.13`)*
  - **Labels:** `P0`, `enhancement`, `kernels`, `quantization`
  - **Target:** Load community `mul1` mixed-bit quants (such as `5.12 bpw` mixed builds and `3.5 bpw`-expert builds) natively with lower KLD than MCG at equal VRAM footprint and **+10–15%** single-stream decode throughput when routed experts use lower bpw.
- [ ] **[#27](https://github.com/catonooka/nefon/issues/27) — [P0] perf(hip): Complete RDNA3/4 `sudot4` INT8 intrinsics, `gfx1200` RDNA4 verification, and `kvarn_kv` ROCm parity** *(90% DONE in `v0.4.13`)*
  - **Labels:** `P0`, `performance`, `rocm`, `kernels`
  - **Target:** Clean multi-arch HIP build across `gfx1100;gfx1150;gfx1200`, `0 B` register spill, `test_kvarn_kv` + all GPU parity tests green on ROCm without exclusions, and 100% live tool-calling + UTF-8 regression pass.
- [ ] **[#28](https://github.com/catonooka/nefon/issues/28) — [P1] perf(kernels): Fuse 4-stream HyperConnections (gated residual) with block-scaled FP8 residual storage** *(PARTIAL in `v0.4.13`)*
  - **Labels:** `P1`, `performance`, `kernels`
  - **Target:** Achieve **+8–12%** `batch=1` decode throughput improvement from reduced global-memory activation traffic while keeping **`mean_KL < 0.001`** against the FP32-stream baseline.
- [ ] **[#29](https://github.com/catonooka/nefon/issues/29) — [P0] perf(runtime): Extend 40-layer CUDA/HIP Graph capture to `--mtp` draft loops, bucketed verify widths, and TPOT jitter metrics** *(85% DONE in `v0.4.13`)*
  - **Labels:** `P0`, `performance`, `cuda`, `rocm`
  - **Target:** Eliminate remaining eager CPU launch gaps during `--mtp` and adaptive speculative decoding, demonstrably tightening `p99 - p50` token-to-token latency jitter and improving peak `batch=1` decode `tok/s`.

## 3. Hybrid Memory Tiering (GDN + QSA + Engram/PLE)

- [ ] **[#30](https://github.com/catonooka/nefon/issues/30) — [P0] perf(memory): Implement Layer-0 lookahead async `io_uring` NVMe prefetch for 20.5B/51B Engram (PLE) tables** *(PARTIAL in `v0.4.13`)*
  - **Labels:** `P0`, `performance`, `memory`
  - **Target:** Reduce Layer-2 PLE lookup stall to **~0 ms** (`< 0.15 ms` synchronization wait) even when running `--mmap-ngram` directly from cold NVMe storage.
- [ ] **[#31](https://github.com/catonooka/nefon/issues/31) — [P1] feat(kv-cache): Decouple QSA Compressed Index Keys (L1 VRAM) from unselected Main KV (L2 Host RAM) for 512K–1M context** *(PARTIAL / IN REVIEW in `v0.4.13`)*
  - **Labels:** `P1`, `enhancement`, `memory`, `long-context`
  - **Target:** Enable lossless **512K–1M** context execution on a single **24 GB GPU** (without lossy Mode B compaction) with **< 20%** decode throughput drop and 100% needle recall.
- [ ] **[#32](https://github.com/catonooka/nefon/issues/32) — [P2] feat(kv-cache): Experiment with Attention-Matching KV compaction for L2/L3 prefix spills** *(TODO in `v0.4.13`)*
  - **Labels:** `P2`, `experiment`, `memory`, `prefix-cache`
  - **Target:** Cut L2 RAM and L3 NVMe prefix spill footprint by **4–8x** while preserving RULER multi-needle retrieval scores within **< 1%** of uncompacted KVarN spills.

## 4. Speculative Decoding, Native MTP & Drafter Calibration

- [ ] **[#33](https://github.com/catonooka/nefon/issues/33) — [P1] feat(spec): Standalone EXL3 MTP quantizer/exporter, PrefixRing MTP catch-up, and drafter benchmark matrix** *(75% DONE in `v0.4.13`)*
  - **Labels:** `P1`, `enhancement`, `speculative-decoding`
  - **Target:** Load standalone `~430 MB` EXL3 MTP sidecars cleanly on any checkpoint and publish measured wall-clock `tok/s` + acceptance-rate gains across codegen and `<think>` workloads on CUDA & HIP.
- [ ] **[#34](https://github.com/catonooka/nefon/issues/34) — [P1] perf(spec): Add recursive self-distillation drafter sweeps and expert-coalesced tree verification** *(PARTIAL in `v0.4.13`)*
  - **Labels:** `P1`, `experiment`, `speculative-decoding`, `performance`
  - **Target:** Increase mean draft acceptance rate by **+10–15%** on quantized EXL3 checkpoints without increasing unique routed-expert weight reads per verification step, translating directly into net wall-clock `tok/s` gains.

## 5. Multi-Agent Serving, Partial Offload & Reproducible Benchmarks

- [ ] **[#35](https://github.com/catonooka/nefon/issues/35) — [P2] feat(serving): Add Copy-on-Write GDN state and refcounted paged QSA KV to continuous micro-batching (`B=2..8`)** *(PARTIAL in `v0.4.13`)*
  - **Labels:** `P2`, `enhancement`, `serving`, `performance`
  - **Target:** Achieve **>= 2.5x** aggregate decode throughput across **4 concurrent shared-prefix agent streams** compared to sequential `batch=1` execution while avoiding duplicate prefix VRAM allocation.
- [ ] **[#36](https://github.com/catonooka/nefon/issues/36) — [P1] feat(serving): Integrate zero-overhead CPU-async FSM constrained decoding for JSON Schema and tool calls** *(TODO in `v0.4.13`)*
  - **Labels:** `P1`, `enhancement`, `tool-calling`, `serving`
  - **Target:** Guarantee **100% strict JSON Schema conformance** on complex tool calls and structured outputs (`temperature=0.0` and `0.7`) with **0 ms** measurable decode latency overhead (`< 0.05 ms` delta).
- [ ] **[#37](https://github.com/catonooka/nefon/issues/37) — [P2] feat(offload): Support cold-expert CPU offloading for 16 GB GPUs and `config.json`-driven EXL3 model loading** *(PARTIAL in `v0.4.13`)*
  - **Labels:** `P2`, `enhancement`, `offload`, `compatibility`
  - **Target:** Run `Qwen4-35B-A3B` EXL3 4bpw smoothly within a **16 GB VRAM** budget (e.g., RTX 4060 Ti 16 GB / RTX 4080 / RX 7800 XT) and dynamically load compatible `config.json` variants without recompilation.
- [ ] **[#38](https://github.com/catonooka/nefon/issues/38) — [P1] bench(quality): Publish unified automated quality and latency matrix (`KLD, Perplexity, RULER, LongCodeBench`)** *(PARTIAL in `v0.4.13`)*
  - **Labels:** `P1`, `benchmark`, `ci`, `documentation`
  - **Target:** Any contributor or CI GPU runner can execute **one command** to verify `CONTRIBUTING.md` PR quality gates and generate a reproducible release benchmark table covering KLD, PPL, RULER up to 256K+, and LongCodeBench.

## 6. R9700 (`gfx1201`) Prefill 10K Campaign (Working Notes)

**Current verified baseline (32 GB Radeon AI PRO R9700, ROCm 10.1):**
`--kv-cache kvarn-k4v4 --prefix-ring-gib 16 --prefill-chunk 4096 --mtp --draft-k 3`
with FP16 predequantized dense 6-bit weights, QSA KVarN multi-query attention (`QG=4`), and split MoE `gate/up` projections (`TILE_M=128`).

- Steady 4091-token lossless prefill: **~5,900 tok/s (~690 ms)**; first request after startup ~4.3k tok/s (includes one-time rocBLAS batched-GEMM warmup ~250 ms).
- Decode: **~220 tok/s** on code prompts (`--mtp --draft-k 3`, MTP acceptance ~1.7–2.2).
- `kvarn-k4v4` KV pool: ~7.8 GiB -> 1,338,624 exact tokens; 1M context cap enforced.
- Model card 7900 XTX reference: lossless 5.5k tok/s @ 5K; target on R9700: **>= 10,000 tok/s prefill**.

Current time split (4091-token single chunk, approx.): QSA 165 ms, routed MoE 213 ms, GDN 162 ms, HyperConnections 107 ms, MTP/other ~50 ms. To reach 10K, total must drop to <=409 ms.

**Next experiments (priority order):**

1. **Unlock GPU power cap (system check first, no code change)**
   - `amd-smi static -l` shows `SOCKET_POWER_LIMIT: 210 W` while `MAX_POWER_LIMIT: 330 W`; prefill is already drawing 209 W and `THROTTLE_STATUS: THROTTLED`.
   - Try `sudo amd-smi set -g 0 -o 330 ppt0` and re-measure; expected +10–20% on compute-bound GEMM/WMMA stages.
2. **MoE routed prefill traffic / occupancy (~213 ms -> target <100 ms)**
   - Current gate/up `TILE_M=128` blocks re-read each token's `x_gate_rot`/`x_up_rot` 4x (once per 128-col N block); down re-reads `h_down_rot` 16x. This intermediate traffic dominates alongside 4-bit `mul1` decode.
   - Add `N_GROUPS=2` projection/down kernels: each warp owns two 16-col N tiles, shares one x operand load and accumulator budget, halves x traffic (grid.x halves). Evaluate `TILE_M=128, NG=2` (64+64 accum floats) vs `TILE_M=64`.
   - Consider fusing pre-WHT gather/rotate into the projection load or writing FP16 (not FP32) `gate_proj/up_proj` intermediates to halve intermediate traffic; re-check KL.
3. **QSA KVarN attention (~165 ms -> target <80 ms)**
   - `QG=4` already shares K/V dequant across 4 queries. Next: pair-pack two queries' 8 GQA heads into the 16 valid WMMA N columns (QG=8 = 4 pairs per CTA, 512/1024 threads), halving score/output WMMA and epilogue/softmax work per query.
   - Reuse existing `qsa_build_union8_kernel` for sparse union masks; dense groups use shared contiguous tiles.
   - Investigate `TILE_T=64` with QG=2/pair packing once shared-memory footprint (`<=64 KiB/block`) allows.
4. **GDN WY prefill (~70 ms) + out_proj/norm**
   - WY per layer at M=4091: prep 0.56 ms, kk_qk 0.30 ms, invert 0.53 ms, v/k solve 0.24 ms, recurrence/intra 0.74 ms. Optimize `gdn_wy_invert_tril_64x64_kernel` and `gdn_wy_state_recurrence_wmma_kernel` for RDNA4, and evaluate fusing out_proj + Sigmoid-GatedRMSNorm epilogue.
5. **HyperConnections (~107 ms)**
   - Per mix norm/inject is memory-bound (~0.6 ms × 80 mixes): streams FP32 read/write + 16–64 KiB weight re-reads per token. Fuse norm/residual into adjacent kernels or cache weights per multi-token CTA without regressing occupancy.
6. **Keep PrefixRing without 2048 chunk splitting**
   - Allow `--prefill-chunk 4096` to capture a 4096 boundary while retaining PrefixRing tail snapshots; compute skipped 2048 hash chain blocks for correct parent/child hash lineage, or optionally only capture 4096-aligned boundaries for >=8K sessions. Avoid 2048 split for single 4K prompt while retaining cross-turn restore.
7. **Prewarm hipBLAS batched-GEMM paths at engine init**
   - Removes the ~250 ms first-prefill rocBLAS init spike (4.3k -> 5.9k tok/s on first request).

**Quality / verification gates for every step:** CTest GPU parity (`hip_fused_parity`, `hip_qsa_parity`, `qsa_lora`, `ggml_quants`, `inkling2_moe`, `hip_primitives`), KL divergence vs current baseline, verbatim copy-context, live multi-turn tool-call, 1M-context capacity, and image inference.

### 6.1 DONE — Long-context decode throughput (MTP drafter KV window)

**Symptom (R9700, `Qwen4-35B-A3B` EXL3 4bpw, `--mtp --draft-k 3`):** decode ran at
**~220-240 tok/s** for short prompts but collapsed to **~100 tok/s** as soon as the prompt
passed ~16K tokens, and stayed there up to 300K+ tokens.

**Root cause:** the MTP drafter kept its own 1-layer QSA KV cache in a **hard-coded
16,384-token window** (`init_mtp_kv_cache(mtp_kv_, arena_, 16384)`). Past that mark the
drafter had no room left, `mtp_remaining_slots()` returned 0, the server's `spec_room`
went negative and **speculative decoding was switched off entirely** — the decode fell
back to plain M=1 stepping, i.e. roughly half the throughput (the MTP acceptance rate on
this model is ~2-3 accepted drafts per step).

**Fix:** the drafter window now scales with the context instead of being a fixed 16K cap
(`nefon/csrc/runtime/engine.cu`, `plan_mtp_kv_tokens()`):
- Auto size = the smaller of the requested `--max-context` and what the 10-layer main KV
  pool can still hold after the drafter takes its share; explicit override via
  `--mtp-kv-tokens <tok>`.
- The drafter KV is allocated *before* the main pool claims the remaining arena, so the
  main pool never loses the ability to hold the requested context.
- When the window does run out (context longer than the window), it now **restarts**
  instead of disabling speculation: RoPE is relative, so a fresh window stays numerically
  valid and the drafter merely degrades to "response-local" (acceptance ~2.0 instead of
  ~3.0) instead of dropping to M=1.
- The drafter KV window is kept contiguous (position-relative) in every decode path, which
  also fixes a stale-slot bug that hurt the acceptance rate after a prefix-cache restore.

**Measured on the R9700 (`--kv-cache kvarn-k4v4 --max-context 1048576`):**

| prompt tokens | decode before | decode after |
| ---: | ---: | ---: |
| 3,956 | 234 tok/s | 235 tok/s |
| 19,792 | 104 tok/s | **238 tok/s** |
| 49,325 | ~100 tok/s | **190 tok/s** |
| 98,603 | ~92 tok/s | **224 tok/s** |
| 296,273 | ~80 tok/s | **192 tok/s** |

Cost: the drafter window takes 1,152 MiB at 1M tokens (INT8 K/V + per-32-group scales +
indexer pool), leaving the main pool 6,694 MiB = 1,144,320 tokens (>= the 1M context).

**Follow-up (not done):** after a *prefix-cache hit* the drafter KV cannot be rebuilt
(the backbone's per-token hidden states are not in the ring), so the drafter runs
response-local there: acceptance ~2.0-2.3 instead of ~3.0, i.e. ~175-205 tok/s instead of
~240 tok/s. Storing the 1-layer drafter KV in the PrefixRing chunks (+~16% ring bytes)
would restore the full acceptance rate on cache-hit turns.
