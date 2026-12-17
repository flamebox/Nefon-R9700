# Nefon R9700

这是一个基于 [catonooka/nefon](https://github.com/catonooka/nefon) 的改进分支，目标很直接：把 **AMD Radeon AI PRO R9700 (gfx1201 / RDNA4, 32 GB)** 上的 prefill 速度做上去。

上游项目 Nefon 是一个纯 C++20 的单文件推理引擎 `nefon-serve`，支持 NVIDIA CUDA 和 AMD ROCm/HIP，能跑 Swift-Qwen4-35B-A3B-Uncensored-Heretic-EXL3-4.08bpw、Qwen3.8-Flash-Next 176B GGUF、Inkling-2-Mini 等模型，并提供 OpenAI / Anthropic 兼容 HTTP 接口。

本仓库不是官方上游，而是专门面向 R9700 的 prefill 优化分支。模型格式、服务接口、decode 路径保持上游原样，主要改动都集中在 prefill 相关 kernel、PrefixRing 快照和 GDN / QSA / MoE / HyperConnections 上。

- 中文文档：当前文件
- English README: [README.en.md](README.en.md)
- 上游项目：<https://github.com/catonooka/nefon>
- 上游完整 CLI / 模型说明：[nefon/README.md](nefon/README.md)

## 这台机器上的实测环境

- 显卡：AMD Radeon AI PRO R9700，32 GB 显存，gfx1201，64 CU
- 系统：Linux 6.14
- 软件：ROCm 10.1（`/opt/rocm` 指向 `core-10.1`），HIP 7.16.26385，AMD clang 24.0.0git
- CPU / 内存：AMD Ryzen 7 5700X，62 GB 内存
- 模型：Swift-Qwen4-35B-A3B-Uncensored-Heretic-EXL3-4.08bpw（约 30 GB）
- 启动参数：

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

## 跑分结果

测试输入是 7702 个 token 的随机长 prompt，`max_tokens=2`，看服务端日志里的 prefill 时间。优化前 = 把本轮新增的 QSA / MoE / GDN norm / HC up 开关关掉，其他 bit-exact 修复保留；两边用同一个 prompt、同一台机器、同一条命令。连续跑时数字会有 1-2% 波动。

| 项目 | 优化前 | 优化后 | 说明 |
| :--- | ---: | ---: | :--- |
| 7702 token 冷 prefill 整请求 | ~1443 ms | ~1345 ms | 约快 7%，约 5.7k tok/s（含快照、MTP prefill、lm_head 等开销） |
| 4096 token 单个 forward chunk | ~659 ms | ~595-600 ms | 约 6.8-6.9k tok/s（稳态） |
| 4096 token chunk 里的 MoE 阶段 | ~204 ms | ~200 ms | 40 层 routed MoE |
| 4096 token chunk 里的 GDN 阶段 | ~181 ms | ~146 ms | 30 层 GDN，含 WY、投影、norm/out |
| 4096 token chunk 里的 QSA 阶段 | ~163 ms | ~144 ms | 10 层 QSA |
| 多轮对话缓存命中 | — | 7702 token 前缀恢复约 47 ms | 第二轮带完整历史时 |

### BetterBench 详细跑分（210 W R9700）

以下数据是在 **AMD Radeon AI PRO R9700（gfx1201，32 GB）功耗限制 210 W** 下用 BetterBench 0.6.0 测得的（模型 `Swift-Qwen4-35B-A3B-Uncensored-Heretic-EXL3-4.08bpw`，单流 batch=1，20 passes/category，temperature 0.7，冷 prefix cache，1,048,576 token context）。

汇总：combined decode **199.4 t/s**，combined ITL 1% low **64.3 t/s**，combined TTFT p50 **52 ms**，64K prefill **4,966 t/s**。

#### Decode（按类别，单流）

| 类别 | passes | TTFT p50 (ms) | TTFT p99 (ms) | ITL 1% low (t/s) | ITL med (t/s) | ITL 99% high (t/s) | decode med (t/s) | ±IQR | CV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| chat | 20 | 53.6 | 55.3† | 65.5 | 62,930.7 | 150,163.7 | 173.4 | 28.5 | 11.2% |
| code | 20 | 50.5 | 52.5† | 64.1 | 68,112.9 | 149,925.0 | 212.5 | 27.1 | 9.8% |
| file edit | 20 | 56.4 | 66.7† | 63.9 | 70,072.2 | 160,238.2 | 227.3 | 35.6 | 9.3% |
| json | 20 | 51.0 | 53.8† | 65.7 | 68,301.4 | 153,052.7 | 235.0 | 28.0 | 7.2% |
| math | 20 | 47.4 | 55.2† | 62.3 | 69,730.1 | 160,487.9 | 225.5 | 16.0 | 6.6% |
| prose | 20 | 48.7 | 51.0† | 64.9 | 112.3 | 151,722.0 | 153.8 | 16.2 | 5.5% |
| reasoning | 20 | 50.7 | 54.2† | 63.0 | 55,987.9 | 152,462.3 | 172.6 | 42.4 | 13.4% |
| summarization | 20 | 56.4 | 67.3† | 64.5 | 66,929.9 | 147,483.5 | 201.2 | 17.2 | 6.8% |

> † 表示样本数不足的近似分位数（BetterBench 的 `n · tail ≥ 5` 门限）。ITL low/med/high 是瞬时 token rate 分位。

#### Decode（推理/回答拆分，TTFA = 首个回答 token 时间）

| 类别 | runs w/ split | reasoning share (est) | TTFA p50 (ms) | never reached answer |
| :--- | ---: | ---: | ---: | ---: |
| chat | 20/20 | 97% | — | 18/20 |
| code | 20/20 | 67% | 925.0 | 7/20 |
| file edit | 20/20 | 94% | 584.4 | 10/20 |
| json | 20/20 | 46% | 215.3 | 5/20 |
| math | 20/20 | 64% | 786.0 | 2/20 |
| prose | 20/20 | 74% | 636.5 | 10/20 |
| reasoning | 20/20 | 85% | 495.8 | 9/20 |
| summarization | 20/20 | 23% | 166.3 | 1/20 |

#### Prefill（冷 prefix cache，按输入深度）

| 目标深度 (tokens) | 实际 prompt tok 中位数 | TTFT p50 (ms) | PP 1% low (t/s) | PP median (t/s) | PP 99% high (t/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000 | 1,526 | 245.2 | 6,140.6† | 6,202.5 | 6,239.2† |
| 8,000 | 5,904 | 1,031.6 | 5,561.1† | 5,746.6 | 5,765.7† |
| 16,000 | 11,812 | 2,189.9 | 5,377.8† | 5,398.7 | 5,411.4† |
| 32,000 | 23,560 | 4,579.0 | 5,113.4† | 5,155.9 | 5,161.3† |
| 64,000 | 47,026 | 9,468.1 | 4,941.5† | 4,965.7 | 4,979.1† |

> BetterBench 备注：160 次运行中 112 次触发 `max_tokens`（70%）；对 thinking 模型，被截断的运行主要测到推理阶段。结果只应在同一 corpus 版本内比较。

decode 路径没有改。短/中/4.8K 三个 greedy prompt 优化前后输出逐 token 一致；4.8K 长 prompt 的 sparse 路径在上游本来就会因为 union hash 表顺序有轻微非确定性。

## 具体改了什么

### QSA prefill

- 新增 `qsa_gqa8_prefill_kvarn_wmma_mq2_kernel`：把两个相邻 query 的 8 个 GQA head 打包进 WMMA 的 16 个 N 列，score 和 output 的 WMMA 指令数减半；默认 QG=4，也支持 QG=8 / QG=2。
- RDNA4 上给 V 转置的 shared memory 写入加了行 stride 和列 chunk XOR swizzle，减少 bank conflict。
- 新增 dense / sparse / K4V2 / K4V4 的 GPU parity 测试。

### MoE routed prefill

- `moe_prefill_grouped_proj_t_kernel` 和 `moe_prefill_grouped_down_store_t_kernel` 支持 `NG=2`：512 线程、一个 block 覆盖 256 列，x operand 的重复读取减半。
- up 投影和 SwiGLU × down_suh × WHT128 融进同一个 epilogue，去掉 `up_proj_f32` 的写回和重读。
- M > 3072 时自动用 `TILE_M=160`，减少 M=4096 时专家拆任务导致的 4-bit 权重重复读；`s_w` 改成单缓冲，让 160 tile 还能保持 3 个 block 的占用。
- 加了一个 MoE prefill 合成数据 parity 测试，NG=2 和融合路径与旧路径 bit-exact。

### GDN prefill

- 重写 WY chunk-state recurrence kernel：W / Q 整块搬进 shared，K_end 一次转置，循环里的 barrier 从每 chunk 约 25 次降到约 6 次。
- 64×64 下三角求逆改成 256 线程/CTA，每个线程算的条目少一半。
- prep kernel 预计算共享的 `exp(g)` / `exp(g_last-g)`。
- 新增 prefill 专用 4-head/CTA 的 RMSNorm+WHT kernel，严格保持旧 kernel 的 reduction 和 WHT 顺序，和旧 kernel bit-exact。

### HyperConnections prefill

- 新增 `gr_up_mma_prefill_fused_kernel<64>`：把 up 投影和 4-head sigmoid 加权平均融进一个 WMMA kernel，省掉 `up_f16` 的写回重读；输出前保留和旧路径一致的 FP16 舍入。
- 新增对应 parity 测试。

### PrefixRing / prefill 分块

- 冷 prefill 在 `--prefill-chunk 4096` 下把两个 2048 ring block 合并成一个 4096 forward chunk；被跳过的 2048 边界补写 KV-only ring link，保持 hash chain 完整。
- 新增持久 GPU staging 区 + 独立 capture stream，boundary / tail snapshot 的 D2H 改成异步，不再每次卡住 compute stream；restore / spill / clear 前等待 capture event。
- tail snapshot 直接在 prompt 末尾捕获，不再为了尾部快照额外跑一次很小的 forward；真实多轮对话下一轮可以恢复完整 7702 token。
- 修了 `ROADMAP.md` 里一些旧笔记；删除了之前不属于代码问题的功率条目。

## 编译

需要 ROCm（HIP）、CMake >= 3.24、C++20 编译器、`libpcre2-dev`、`pkg-config`。

```bash
cd nefon-r9700

cmake -S nefon -B nefon/build-r9700 \
  -DCMAKE_BUILD_TYPE=Release \
  -DNEFON_USE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201

cmake --build nefon/build-r9700 -j$(nproc)
```

生成的可执行文件是 `nefon/build-r9700/nefon-serve`。

## 启动

直接跑：

```bash
./start-nefon.sh
```

脚本默认找 `nefon/build-r9700/nefon-serve`，找不到会再试 `nefon/build-hip-r9700/nefon-serve`。模型目录默认是仓库根目录下的 `model/`。然后访问：

- Web UI：`http://127.0.0.1:1234/`
- OpenAI：`http://127.0.0.1:1234/v1/chat/completions`
- Anthropic：`http://127.0.0.1:1234/v1/messages`

## 测试和验证

```bash
# 非模型测试
ctest --test-dir nefon/build-r9700 --output-on-failure -LE model

# GPU parity（也可以单独跑）
./nefon/build-r9700/test_hip_qsa_parity
./nefon/build-r9700/test_hip_fused_parity
./nefon/build-r9700/test_prefix_ring_cache
```

当前这台 R9700 上 `ctest -LE model` 是 23/24 通过。唯一失败的是既有 `kvarn_kv` 用例：D=256 时 `K_rel≈0.178`，测试要求 `<0.12`，这个用例和本次改动无关。`hip_qsa_parity`、`hip_fused_parity`（35/35）、`prefix_ring_cache`（167/167）都通过。

服务跑起来后可以跑实时质量检查：

```bash
python3 quality_gates.py
```

它会检查 tool call 是否返回合法 JSON、多轮 follow-up 是否能带出 needle、复制上下文是否逐字正确。

1M context 配置下 QSA KV 池实际可用 `1,131,008` token（>= 1,048,576）；vision tower 在启动时正常加载。

## 目录说明

- `nefon/`：上游引擎源码，本项目主要在这里改 kernel 和 runtime
- `nefon/csrc/attention/qsa_paged_int8.cu`：QSA / KVarN prefill attention
- `nefon/csrc/exl3_sm86/gemm_trellis_prefill.cu`：MoE prefill、EXL3 线性层
- `nefon/csrc/attention/gated_deltanet_verify.cu`：GDN WY / norm
- `nefon/csrc/exl3_sm86/fused_hc_rmsnorm_wht128.cu`：HyperConnections
- `nefon/csrc/runtime/prefix_ring_cache.cu`、`engine.cu`：PrefixRing 和 prefill 调度
- `nefon/tests/`：CTest / GPU parity 测试
- `start-nefon.sh`：R9700 一键启动脚本（本地脚本，不提交到 git）
- `quality_gates.py`：实时 tool call / verbatim copy 检查
- `bench_ctx.sh`：发长 prompt 并看服务端日志的简单脚本

## 上游和许可

- 上游项目：[catonooka/nefon](https://github.com/catonooka/nefon)
- 本项目基于上游 `v0.4.13` 之后的内容修改，保留原来的 MIT License 和版权声明（Copyright (c) 2026 catonooka）。本项目新增修改同样按 MIT 发布。
- 上游完整模型矩阵、PHOTON、DFly2、MTP、LoRA、Qwen3.8-Flash-Next 等文档请看 `nefon/README.md` 和上游仓库。
