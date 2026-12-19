# Nefon R9700

This is an improved fork of [catonooka/nefon](https://github.com/catonooka/nefon), aimed at adapting nefon to the **AMD Radeon AI PRO R9700 (gfx1201 / RDNA4, 32 GB)** and optimizing its performance.

Upstream Nefon is a standalone C++20 inference engine (`nefon-serve`) that runs on NVIDIA CUDA and AMD ROCm/HIP. It serves Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-Super4-4.08bpw (EXL3-v5 mixed-bit MoE), Qwen3.8-Flash-Next 176B GGUF, Inkling-2-Mini, and other models through OpenAI-compatible and Anthropic-compatible HTTP APIs.

This is not the official upstream repo. It is a separate fork focused on R9700 adaptation and performance optimization while staying close to upstream: model formats, server APIs, and decode paths are unchanged. Most work is in prefill kernels, PrefixRing snapshots, and the GDN / QSA / MoE / HyperConnections prefill paths.

- Chinese README: [README.md](README.md)
- English README: this file
- Upstream project: <https://github.com/catonooka/nefon>
- Full upstream CLI / model docs: [nefon/README.md](nefon/README.md)

## Test machine

- GPU: AMD Radeon AI PRO R9700, 32 GB VRAM, gfx1201, 64 CUs
- OS: Linux 6.14
- Software: ROCm 10.1 (`/opt/rocm` points to `core-10.1`), HIP 7.16.26385, AMD clang 24.0.0git
- CPU / RAM: AMD Ryzen 7 5700X, 62 GB RAM
- Model: Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-Super4-4.08bpw (EXL3-v5 mixed 3/4/5-bit MoE, ~30 GB)
  - Download: <https://hf-mirror.com/hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-Super4-4.08bpw>
  - Local directory name: `hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-Super4-4.08bpw`
- Launch flags:

```bash
./nefon/build-r9700/nefon-serve \
  --model ./model \
  --vram-arena-mib 30720 \
  --kv-cache kvarn-k4v4 \
  --max-context 1048576 \
  --prefix-ring-gib 16 \
  --prefill-chunk 4096 \
  --default-max-tokens 65536 \
  --cap-max-tokens 131072 \
  --mtp --draft-k 3 \
  --temperature 0.7 --top-p 0.95 --top-k 20 \
  --photon ./adapters/photon_qwen4_adapter_v3.hfp \
  --prefill-profile photon-dsa \
  --photon-lazy-bursts 0 \
  --host 0.0.0.0 --port 1234
```

## Measured results

Test prompt is a random 7702-token prompt with `max_tokens=2`. Prefill time is read from the server log. "Before" means the new QSA / MoE / GDN norm / HC up switches are turned off while keeping the bit-exact fixes. Same prompt, same machine, same launch command. Run-to-run noise is around 1-2%.

| Item | Before | After | Notes |
| :--- | ---: | ---: | :--- |
| 7702-token cold prefill, whole request | ~1443 ms | ~1345 ms | about 7% faster, ~5.7k tok/s including snapshots, MTP prefill, lm_head |
| One 4096-token forward chunk | ~659 ms | ~595-600 ms | ~6.8-6.9k tok/s steady state |
| MoE stage in 4096 chunk | ~204 ms | ~200 ms | 40 routed MoE layers |
| GDN stage in 4096 chunk | ~181 ms | ~146 ms | 30 GDN layers, WY + projections + norm/out |
| QSA stage in 4096 chunk | ~163 ms | ~144 ms | 10 QSA layers |
| Warm multi-turn cached prefix | — | ~47 ms to restore 7702 tokens | second turn with full history |

### BetterBench 0.6.0 results (R9700, new model)

Measured on an **AMD Radeon AI PRO R9700 (gfx1201, 210 W)** with **BetterBench 0.6.0**, model
`Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-Super4-4.08bpw`
(corpus v1.0, 20 passes/category, temperature 0.7, cold prefix cache, 1,048,576-token context, batch = 1).

- **Combined decode**: **213.8 t/s** (weighted across 8 categories)
- **Combined ITL 1% low**: **66.4 t/s**
- **Combined TTFT p50**: **67 ms**
- **Prefill @ 64,000 tok**: **8,796 t/s** (median)

Decode throughput by category (medians):

| Category | TTFT p50 (ms) | Decode (t/s) | ±IQR | CV |
| :--- | ---: | ---: | ---: | ---: |
| chat | 69.7 | 205.5 | 60.0 | 18.2% |
| code | 66.0 | 227.3 | 30.9 | 9.9% |
| file edit | 72.4 | 264.3 | 23.9 | 7.3% |
| json | 66.9 | 243.1 | 27.7 | 7.4% |
| math | 62.1 | 248.4 | 17.8 | 4.9% |
| prose | 64.1 | 162.1 | 13.4 | 9.7% |
| reasoning | 66.9 | 174.5 | 23.8 | 13.1% |
| summarization | 72.5 | 235.5 | 18.9 | 7.1% |
| **Combined (weighted)** | **67** | **213.8** | — | — |

Prefill sweep (cold prefix cache):

| Target depth | Prompt tokens median | TTFT p50 (ms) | PP median (t/s) | PP 1% low (t/s) | PP 99% high (t/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 1,526 | 263.9 | 5,788.5 | 5,748.2 | 5,812.5 |
| 8K | 5,904 | 1,051.2 | 5,613.5 | 5,604.5 | 5,640.2 |
| 16K | 11,812 | 2,219.8 | 5,322.1 | 5,309.7 | 5,331.3 |
| 32K | 23,560 | 3,952.1 | 5,960.8 | 2,608.6 | 6,002.4 |
| 64K | 47,026 | 5,351.9 | 8,795.9 | 8,708.0 | 8,987.4 |

Note: 69/160 runs (43%) were stopped at `max_tokens`; on a thinking model those runs measure the thinking phase rather than a complete answer. Percentiles marked † in the raw report had too few samples and should be read as worst-observed values.

### PHOTON-DSA comparison

Add the PHOTON v3 adapter and PHOTON-DSA on top of the same `--kv-cache kvarn-k4v4 --mtp --draft-k 3` configuration:

```bash
  --photon "$ROOT/adapters/photon_qwen4_adapter_v3.hfp" \
  --prefill-profile photon-dsa \
  --photon-lazy-bursts 0
```

Paired prompts measured on this R9700 (temperature 0, 256 output tokens, cold prefix cache); PHOTON compresses prefill only, decode still uses the existing MTP speculative decoding:

| Input length | Prefill without PHOTON | Prefill with PHOTON-DSA | Prefill speedup |
| ---: | ---: | ---: | ---: |
| 8K (below the 8192 threshold, no compression) | 4,753–5,699 t/s | 3,863–5,699 t/s | ~1.0× |
| 16K | 5,446 t/s | 5,458–5,963 t/s | ~1.0–1.1× |
| 32K | 5,132–5,314 t/s | 6,154–7,488 t/s | 1.2–1.4× |
| 64K | 5,085 t/s | 10,151–10,413 t/s | ~2.0× |

On multi-turn traffic, a PHOTON prompt writes its 2,048-token boundaries into PrefixRing; a 32K follow-up hit a 30,720-token prefix and needed about 0.5 s of prefill.

| Context | Decode without PHOTON (MTP accepted/step) | PHOTON-DSA decode (before fix) | PHOTON-DSA decode (after fix) |
| ---: | ---: | ---: | ---: |
| 16K | 184 t/s (1.77) | 172 t/s (1.50) | 185–191 t/s (1.84–1.97) |
| 32K | 199 t/s (2.04) | 153 t/s (1.25) | 150–190 t/s (1.26–1.90) |
| 64K | 188 t/s (2.07) | 158 t/s (1.45) | 151–170 t/s (1.36–1.61) |

Notes:

- A PHOTON compressed prefill never went through the per-token MTP KV feed path, so before the fix the MTP acceptance rate fell as context grew (2.04 → 1.25 at 32K) and decode clearly slowed down. After the fix the exact tail is fed back into the MTP drafter KV, and 16K/32K decode is back in the exact baseline range.
- MTP acceptance and decode numbers vary by roughly ±10–15% with prompt content (as the 32K post-fix range shows); the table lists ranges from paired runs.
- Below 8192 tokens PHOTON does not compress; the `photon-dsa` preset sets `HF_MOE_FUSED_GATHER=1`, which on HIP makes prefill around 8K slightly slower, so that tier is about flat or slightly below the no-PHOTON run.

## What changed

### EXL3-v5 mixed-bit MoE adaptation (v3 Super4 model)

The new `Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-Super4-4.08bpw` model uses EXL3-v5 quantization: routed MoE expert trellis bit-widths are no longer fixed at 4-bit and vary by layer:

- `layers 0–3, 36–39`: gate/up 4-bit, down **5-bit**
- `layers 12–15`: gate/up **3-bit**, down 4-bit
- Other layers: gate/up/down 4-bit; `mtp.layers.0` is 4-bit
- Shared expert / dense linears / `lm_head` stay 6-bit; `mtp.fc_hidden` / `mtp.fc_embedding` are 5-bit trellis and use the existing dense `rare_bits` dequant path

Adaptation work:

- **Loader**: `load_moe_block` infers each projection's bit-width from its trellis shape `[K/16, N/16, 16*bits]`, validates that all 256 experts in a layer agree and that gate/up match, allocates with `65536 * bits` u16 stride, and batch-loads once. The old all-4-bit model keeps its default path.
- **Template dispatch**: `MoEWeights` carries per-projection bits and strides. M=1 shared-first / zero-smem-splitk, CUDA dual-stream M=1, M=2..8 verify, gfx12 grouped prefill, and fallback/diagnostic paths dispatch on `K_BITS`; 4-bit branches keep the original prefetch, `dot2`, and WMMA implementations via `if constexpr`.
- **3/5-bit decode speedup**: added `KbitLaneMeta<K_BITS>`; all 8 states for a lane are extracted from 3 consecutive uint32 words (3 `__ldg` per tile instead of up to 12–16 in the generic path), bringing mixed-bit decode/prefill regression versus the old 4-bit model down to ~1% or less.
- **Safety guards**: bounded linear-probe iteration for the QSA sparse block union hash table, expanded the `QG=8` table to 8192 slots, and clamped `sel_cnts` / `union_cnts` to valid ranges to prevent runaway GPU loops from corrupted counts.
- **Tests**: added `test_exl3_kbit_parity` (bit-exact 3/4/5/6-bit trellis decode parity) and `test_exl3_kbit_moe_parity` (M=1 decode vs M=2 verify vs prefill M=1/M=37 parity for `(3,4)/(4,4)/(4,5)` bit combinations).

### QSA prefill

- Added `qsa_gqa8_prefill_kvarn_wmma_mq2_kernel`: packs two adjacent queries' 8 GQA heads into the 16 N columns of one WMMA, halving score and output WMMA instructions. Default QG=4; QG=8 and QG=2 are supported too.
- Added row stride + column chunk XOR swizzle for the V transpose LDS writes on RDNA4 to cut bank conflicts.
- Added dense / sparse / K4V2 / K4V4 GPU parity tests.

### MoE routed prefill

- Added `NG=2` mode to `moe_prefill_grouped_proj_t_kernel` and `moe_prefill_grouped_down_store_t_kernel`: 512 threads, 256 columns per block, cutting repeated x operand reads in half.
- Fused up projection with SwiGLU × down_suh × WHT128 in one epilogue, removing `up_proj_f32` write and re-read.
- Automatically uses `TILE_M=160` for M > 3072 to avoid 4-bit expert weight re-reads when a task splits at M=4096. `s_w` is single-buffered so 160-row tiles still keep 3 blocks resident.
- Added a synthetic-data MoE prefill parity test; NG=2 and fused path are bit-exact against the old path.
- Supports EXL3-v5 mixed-bit routed MoE (see "EXL3-v5 mixed-bit MoE adaptation" above).

### GDN prefill

- Rewrote the WY chunk-state recurrence kernel: full W / Q tiles load into shared memory once, K_end is transposed once, and barriers drop from about 25 per chunk to about 6.
- 64×64 lower-triangular inverse now uses 256 threads/CTA, halving entries per thread.
- Prep kernel precomputes shared `exp(g)` / `exp(g_last-g)`.
- Added a prefill-only 4-head/CTA RMSNorm+WHT kernel that keeps the exact legacy reduction and WHT order; bit-exact against the old kernel.

### HyperConnections prefill

- Added `gr_up_mma_prefill_fused_kernel<64>`: fuses the up projection and 4-head sigmoid weighted mean into one WMMA kernel, avoiding the `up_f16` write and re-read. Keeps the same FP16 rounding as the old path.
- Added a parity test for it.

### PrefixRing / prefill chunking

- On cold prefill with `--prefill-chunk 4096`, pairs of 2048-token ring blocks are merged into one 4096-token forward chunk. Skipped 2048 boundaries still get KV-only ring links so the hash chain stays intact.
- Added a persistent GPU staging buffer and a separate capture stream. Boundary and tail snapshot D2H copies are async and no longer block the compute stream. Restore, spill and clear wait on the capture event.
- Tail snapshot is captured at the real prompt end without an extra tiny forward pass. A real multi-turn chat test restores all 7702 tokens on the next turn (47 ms).
- Cleaned up old notes in `ROADMAP.md`.

### PHOTON-DSA and MTP speculative decoding

- Fixed the missing MTP drafter KV feed after a PHOTON compressed prefill: after the compressed prefix sweep the drafter KV switches to a position-relative window and is refilled from the exact tail. Probe/rollback forwards no longer feed the drafter KV or overwrite `d_prev_streams_`, and prefix/session restore paths reset the state consistently.
- Result: at 32K context decode recovers from about 153 tok/s to 150–190 tok/s (within the prompt-driven spread of the exact baseline), while keeping the PHOTON-DSA prefill speedup (about 1.2–1.4× at 32K, ~2× at 64K).

### GPU vision tower

- Added `nefon/csrc/multimodal/vision_tower_gpu.cu`: runs the Qwen4 vision tower patch embed, 27 transformer blocks, bidirectional attention and merger on GPU (BF16-pinned weights, cuBLAS/hipBLAS FP32 GEMMs, custom CUDA/HIP kernels for the rest).
- The vision tower is preloaded before the engine arena is frozen; GPU weights + scratch use about 1.3 GiB. Image/video visual encoding no longer uses CPU OpenMP.
- CPU fallback is preserved: set `NEFON_VISION_GPU=0` (or if GPU init fails) to use the original CPU path.
- On this R9700, a 448×448 still's `embed()` drops from ~3.7 s on CPU to ~105 ms on GPU; reference golden vs CPU max error is ~2e-6.

## Build

Requires ROCm (HIP), CMake >= 3.24, a C++20 compiler, `libpcre2-dev`, and `pkg-config`.

```bash
cd nefon-r9700

cmake -S nefon -B nefon/build-r9700 \
  -DCMAKE_BUILD_TYPE=Release \
  -DNEFON_USE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201

cmake --build nefon/build-r9700 -j$(nproc)
```

The binary is `nefon/build-r9700/nefon-serve`.

## Run

```bash
./start-nefon.sh
```

The script looks for `nefon/build-r9700/nefon-serve` first, then `nefon/build-hip-r9700/nefon-serve`. The model directory defaults to `model/` under the repo root. Endpoints:

- Web UI: `http://127.0.0.1:1234/`
- OpenAI: `http://127.0.0.1:1234/v1/chat/completions`
- Anthropic: `http://127.0.0.1:1234/v1/messages`

## Tests

```bash
# Non-model tests
ctest --test-dir nefon/build-r9700 --output-on-failure -LE model

# GPU parity tests
./nefon/build-r9700/test_hip_qsa_parity
./nefon/build-r9700/test_hip_fused_parity
./nefon/build-r9700/test_prefix_ring_cache
```

On this R9700, `ctest -LE model` passes 23/24. The one failure is the pre-existing `kvarn_kv` case: at D=256, `K_rel≈0.178` while the test requires `<0.12`. It is unrelated to these changes. `hip_qsa_parity`, `hip_fused_parity` (35/35), and `prefix_ring_cache` (167/167) all pass.

With the server running:

```bash
python3 quality_gates.py
```

It checks tool-call JSON validity, multi-turn follow-up recall, and verbatim copy-context output.

With 1M context configured, the QSA KV pool holds `1,131,008` tokens (>= 1,048,576). The vision tower loads normally at startup.

## Repository layout

- `nefon/`: upstream engine source; most kernel and runtime changes live here
- `nefon/csrc/attention/qsa_paged_int8.cu`: QSA / KVarN prefill attention
- `nefon/csrc/exl3_sm86/gemm_trellis_prefill.cu`: MoE prefill, EXL3 linear layers
- `nefon/csrc/attention/gated_deltanet_verify.cu`: GDN WY and norm
- `nefon/csrc/exl3_sm86/fused_hc_rmsnorm_wht128.cu`: HyperConnections
- `nefon/csrc/runtime/prefix_ring_cache.cu`, `engine.cu`: PrefixRing and prefill scheduling
- `nefon/tests/`: CTest / GPU parity tests
- `start-nefon.sh`: R9700 launcher script (local, not tracked in git)
- `quality_gates.py`: live tool-call / verbatim-copy check
- `bench_ctx.sh`: simple long-prompt benchmark helper

## Upstream and license

- Upstream: [catonooka/nefon](https://github.com/catonooka/nefon)
- This fork is based on upstream code after `v0.4.13` and keeps the original MIT License and copyright notice (Copyright (c) 2026 catonooka). New changes here are also released under MIT.
- For upstream model matrix, PHOTON, DFly2, MTP, LoRA, Qwen3.8-Flash-Next and other docs, see `nefon/README.md` and the upstream repo.
