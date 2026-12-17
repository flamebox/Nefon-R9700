# Nefon R9700

This is an optimization fork of [catonooka/nefon](https://github.com/catonooka/nefon) focused on one thing: faster **prefill on the AMD Radeon AI PRO R9700 (gfx1201 / RDNA4, 32 GB)**.

Upstream Nefon is a standalone C++20 inference engine (`nefon-serve`) that runs on NVIDIA CUDA and AMD ROCm/HIP. It serves Swift-Qwen4-35B-A3B-Uncensored-Heretic-EXL3-4.08bpw, Qwen3.8-Flash-Next 176B GGUF, Inkling-2-Mini, and other models through OpenAI-compatible and Anthropic-compatible HTTP APIs.

This is not the official upstream repo. It is a separate fork kept close to upstream: model formats, server APIs, and decode paths are unchanged. The work here is mostly in prefill kernels, PrefixRing snapshots, and the GDN / QSA / MoE / HyperConnections prefill paths.

- Chinese README: [README.md](README.md)
- English README: this file
- Upstream project: <https://github.com/catonooka/nefon>
- Full upstream CLI / model docs: [nefon/README.md](nefon/README.md)

## Test machine

- GPU: AMD Radeon AI PRO R9700, 32 GB VRAM, gfx1201, 64 CUs
- OS: Linux 6.14
- Software: ROCm 10.1 (`/opt/rocm` points to `core-10.1`), HIP 7.16.26385, AMD clang 24.0.0git
- CPU / RAM: AMD Ryzen 7 5700X, 62 GB RAM
- Model: Swift-Qwen4-35B-A3B-Uncensored-Heretic-EXL3-4.08bpw (~30 GB)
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

### Detailed BetterBench results (210 W R9700)

Measured on an **AMD Radeon AI PRO R9700 (gfx1201, 32 GB) limited to 210 W** with BetterBench 0.6.0 (model `Swift-Qwen4-35B-A3B-Uncensored-Heretic-EXL3-4.08bpw`, single-stream batch=1, 20 passes/category, temperature 0.7, cold prefix cache, 1,048,576-token context).

Summary: combined decode **199.4 t/s**, combined ITL 1% low **64.3 t/s**, combined TTFT p50 **52 ms**, 64K prefill **4,966 t/s**.

#### Decode (by category, single stream)

| Category | passes | TTFT p50 (ms) | TTFT p99 (ms) | ITL 1% low (t/s) | ITL med (t/s) | ITL 99% high (t/s) | decode med (t/s) | ±IQR | CV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| chat | 20 | 53.6 | 55.3† | 65.5 | 62,930.7 | 150,163.7 | 173.4 | 28.5 | 11.2% |
| code | 20 | 50.5 | 52.5† | 64.1 | 68,112.9 | 149,925.0 | 212.5 | 27.1 | 9.8% |
| file edit | 20 | 56.4 | 66.7† | 63.9 | 70,072.2 | 160,238.2 | 227.3 | 35.6 | 9.3% |
| json | 20 | 51.0 | 53.8† | 65.7 | 68,301.4 | 153,052.7 | 235.0 | 28.0 | 7.2% |
| math | 20 | 47.4 | 55.2† | 62.3 | 69,730.1 | 160,487.9 | 225.5 | 16.0 | 6.6% |
| prose | 20 | 48.7 | 51.0† | 64.9 | 112.3 | 151,722.0 | 153.8 | 16.2 | 5.5% |
| reasoning | 20 | 50.7 | 54.2† | 63.0 | 55,987.9 | 152,462.3 | 172.6 | 42.4 | 13.4% |
| summarization | 20 | 56.4 | 67.3† | 64.5 | 66,929.9 | 147,483.5 | 201.2 | 17.2 | 6.8% |

> † marks under-sampled percentiles (BetterBench's `n · tail ≥ 5` gate). ITL low/med/high are instantaneous token-rate percentiles.

#### Decode (reasoning/answer split, TTFA = time to first answer token)

| Category | runs w/ split | reasoning share (est) | TTFA p50 (ms) | never reached answer |
| :--- | ---: | ---: | ---: | ---: |
| chat | 20/20 | 97% | — | 18/20 |
| code | 20/20 | 67% | 925.0 | 7/20 |
| file edit | 20/20 | 94% | 584.4 | 10/20 |
| json | 20/20 | 46% | 215.3 | 5/20 |
| math | 20/20 | 64% | 786.0 | 2/20 |
| prose | 20/20 | 74% | 636.5 | 10/20 |
| reasoning | 20/20 | 85% | 495.8 | 9/20 |
| summarization | 20/20 | 23% | 166.3 | 1/20 |

#### Prefill (cold prefix cache, by input depth)

| Target depth (tokens) | Actual prompt tok median | TTFT p50 (ms) | PP 1% low (t/s) | PP median (t/s) | PP 99% high (t/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000 | 1,526 | 245.2 | 6,140.6† | 6,202.5 | 6,239.2† |
| 8,000 | 5,904 | 1,031.6 | 5,561.1† | 5,746.6 | 5,765.7† |
| 16,000 | 11,812 | 2,189.9 | 5,377.8† | 5,398.7 | 5,411.4† |
| 32,000 | 23,560 | 4,579.0 | 5,113.4† | 5,155.9 | 5,161.3† |
| 64,000 | 47,026 | 9,468.1 | 4,941.5† | 4,965.7 | 4,979.1† |

> BetterBench note: 112/160 runs (70%) hit `max_tokens`; on a thinking model a truncated run mostly measures the reasoning phase. Results are only comparable within the same corpus version.

The decode path is untouched. Three greedy prompts (short, medium, 4.8K) produce token-identical output before and after. On the 4.8K sparse prompt, upstream already has tiny run-to-run nondeterminism caused by union hash table ordering.

## What changed

### QSA prefill

- Added `qsa_gqa8_prefill_kvarn_wmma_mq2_kernel`: packs two adjacent queries' 8 GQA heads into the 16 N columns of one WMMA, halving score and output WMMA instructions. Default QG=4; QG=8 and QG=2 are supported too.
- Added row stride + column chunk XOR swizzle for the V transpose LDS writes on RDNA4 to cut bank conflicts.
- Added dense / sparse / K4V2 / K4V4 GPU parity tests.

### MoE routed prefill

- Added `NG=2` mode to `moe_prefill_grouped_proj_t_kernel` and `moe_prefill_grouped_down_store_t_kernel`: 512 threads, 256 columns per block, cutting repeated x operand reads in half.
- Fused up projection with SwiGLU × down_suh × WHT128 in one epilogue, removing `up_proj_f32` write and re-read.
- Automatically uses `TILE_M=160` for M > 3072 to avoid 4-bit expert weight re-reads when a task splits at M=4096. `s_w` is single-buffered so 160-row tiles still keep 3 blocks resident.
- Added a synthetic-data MoE prefill parity test; NG=2 and fused path are bit-exact against the old path.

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
