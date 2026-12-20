# Nefon R9700

这是一个基于 [catonooka/nefon](https://github.com/catonooka/nefon) 的改进分支，目标是让 nefon 适配 **AMD Radeon AI PRO R9700 (gfx1201 / RDNA4, 32 GB)** 并优化性能。

上游项目 Nefon 是一个纯 C++20 的单文件推理引擎 `nefon-serve`，支持 NVIDIA CUDA 和 AMD ROCm/HIP，能跑 Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-Super4-4.08bpw（EXL3-v5 混合位宽 MoE）、Qwen3.8-Flash-Next 176B GGUF、Inkling-2-Mini 等模型，并提供 OpenAI / Anthropic 兼容 HTTP 接口。

本仓库不是官方上游，而是专门面向 R9700 的适配与性能优化分支。模型格式、服务接口、decode 路径保持上游原样，主要改动都集中在 prefill 相关 kernel、PrefixRing 快照和 GDN / QSA / MoE / HyperConnections 上。

- 中文文档：当前文件
- English README: [README.en.md](README.en.md)
- 上游项目：<https://github.com/catonooka/nefon>
- 上游完整 CLI / 模型说明：[nefon/README.md](nefon/README.md)

## 这台机器上的实测环境

- 显卡：AMD Radeon AI PRO R9700，32 GB 显存，gfx1201，64 CU
- 系统：Linux 6.14
- 软件：ROCm 10.1（`/opt/rocm` 指向 `core-10.1`），HIP 7.16.26385，AMD clang 24.0.0git
- CPU / 内存：AMD Ryzen 7 5700X，62 GB 内存
- 模型：Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-Super4-4.08bpw（EXL3-v5 混合 3/4/5-bit MoE，约 30 GB）
  - 下载：<https://hf-mirror.com/hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-Super4-4.08bpw>
  - 本地目录名：`hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-Super4-4.08bpw`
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
  --temperature 0.7 --top-p 0.95 --top-k 20 \
  --photon ./adapters/photon_qwen4_adapter_v3.hfp \
  --prefill-profile photon-dsa \
  --photon-lazy-bursts 0 \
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

### BetterBench 0.6.0 跑分（R9700，新模型）

在 **AMD Radeon AI PRO R9700（gfx1201，210 W）** 下用 **BetterBench 0.6.0** 实测，模型：
`Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-Super4-4.08bpw`
（运行环境：corpus v1.0，20 passes/类别，temperature 0.7，冷前缀缓存，1,048,576 token 上下文，batch = 1）。

- **Combined decode**：**213.8 t/s**（8 类加权）
- **Combined ITL 1% low**：**66.4 t/s**
- **Combined TTFT p50**：**67 ms**
- **Prefill @ 64,000 tok**：**8,796 t/s**（中位数）

Decode throughput by category（中位数）：

| 类别 | TTFT p50 (ms) | Decode (t/s) | ±IQR | CV |
| :--- | ---: | ---: | ---: | ---: |
| chat | 69.7 | 205.5 | 60.0 | 18.2% |
| code | 66.0 | 227.3 | 30.9 | 9.9% |
| file edit | 72.4 | 264.3 | 23.9 | 7.3% |
| json | 66.9 | 243.1 | 27.7 | 7.4% |
| math | 62.1 | 248.4 | 17.8 | 4.9% |
| prose | 64.1 | 162.1 | 13.4 | 9.7% |
| reasoning | 66.9 | 174.5 | 23.8 | 13.1% |
| summarization | 72.5 | 235.5 | 18.9 | 7.1% |
| **综合（加权）** | **67** | **213.8** | — | — |

Prefill sweep（冷前缀缓存）：

| 目标深度 | Prompt tokens 中位数 | TTFT p50 (ms) | PP 中位数 (t/s) | PP 1% low (t/s) | PP 99% high (t/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 1,526 | 263.9 | 5,788.5 | 5,748.2 | 5,812.5 |
| 8K | 5,904 | 1,051.2 | 5,613.5 | 5,604.5 | 5,640.2 |
| 16K | 11,812 | 2,219.8 | 5,322.1 | 5,309.7 | 5,331.3 |
| 32K | 23,560 | 3,952.1 | 5,960.8 | 2,608.6 | 6,002.4 |
| 64K | 47,026 | 5,351.9 | 8,795.9 | 8,708.0 | 8,987.4 |

注：BetterBench 本次运行有 69/160 个样本被 `max_tokens` 截断（43%）；对 thinking 模型，截断样本测到的是思考阶段而非完整回答。带 † 的百分位样本数不足，视为最差观测值更合适。

### 加上 PHOTON-DSA 的对比

在同样的 `--kv-cache kvarn-k4v4 --mtp --draft-k 3` 配置上再启用 PHOTON v3 适配器与 PHOTON-DSA：

```bash
  --photon "$ROOT/adapters/photon_qwen4_adapter_v3.hfp" \
  --prefill-profile photon-dsa \
  --photon-lazy-bursts 0
```

以下为同一批配对 prompt（温度 0、输出 256 token、冷前缀缓存）在本机 R9700 上的实测；PHOTON 只压缩 prefill，decode 仍走原来的 MTP 投机解码：

| 输入长度 | 无 PHOTON prefill | PHOTON-DSA prefill | prefill 加速 |
| ---: | ---: | ---: | ---: |
| 8K（低于 8192 阈值，不触发压缩） | 4,753–5,699 t/s | 3,863–5,699 t/s | ~1.0× |
| 16K | 5,446 t/s | 5,458–5,963 t/s | ~1.0–1.1× |
| 32K | 5,132–5,314 t/s | 6,154–7,488 t/s | 1.2–1.4× |
| 64K | 5,085 t/s | 10,151–10,413 t/s | ~2.0× |

多轮场景下 PHOTON prompt 的 2,048-token 边界会写入 PrefixRing；32K 上下文的第二轮请求命中 30,720 token 前缀，prefill 只需约 0.5 s。

| 上下文 | 无 PHOTON decode（MTP 接受/步） | PHOTON-DSA decode（修复前） | PHOTON-DSA decode（修复后） |
| ---: | ---: | ---: | ---: |
| 16K | 184 t/s（1.77） | 172 t/s（1.50） | 185–191 t/s（1.84–1.97） |
| 32K | 199 t/s（2.04） | 153 t/s（1.25） | 150–190 t/s（1.26–1.90） |
| 64K | 188 t/s（2.07） | 158 t/s（1.45） | 151–170 t/s（1.36–1.61） |

说明：

- PHOTON 压缩 prefill 不经过逐 token 的 MTP KV 喂入路径，修复前上下文越长 MTP 接受率越低（32K 从 2.04 掉到 1.25），decode 明显变慢；修复后 exact tail 会重新喂入 MTP drafter KV，16K/32K 基本回到 exact 基线区间。
- MTP 接受率和 decode 数字随 prompt 内容有约 ±10–15% 波动（如 32K 修复后的范围所示），表中为多次配对测试的实测区间。
- 低于 8192 token 时 PHOTON 不触发压缩；`photon-dsa` profile 里 `HF_MOE_FUSED_GATHER=1` 在 HIP 上会让 8K 附近的 prefill 略慢，因此该档 prefill 与无 PHOTON 基本持平或略低。

## 具体改了什么

### EXL3-v5 混合位宽 MoE 适配（v3 Super4 新模型）

新模型 `Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-Super4-4.08bpw` 改为 EXL3-v5 量化，routed MoE 专家的 trellis 位宽不再固定为 4-bit，而是按层变化：

- `layers 0–3、36–39`：gate/up 4-bit，down **5-bit**
- `layers 12–15`：gate/up **3-bit**，down 4-bit
- 其余层：gate/up/down 4-bit；`mtp.layers.0` 为 4-bit
- shared expert / 稠密线性层 / `lm_head` 仍为 6-bit；`mtp.fc_hidden` / `mtp.fc_embedding` 为 5-bit trellis（走已有 dense `rare_bits` 反量化路径）

适配工作：

- **加载器**：`load_moe_block` 从每个投影的 trellis shape `[K/16, N/16, 16*bits]` 自动推导位宽，校验同层 256 个专家 shape 一致、gate/up 位宽一致，按 `65536 * bits` u16 步长分配和一次性批量加载；4-bit 旧模型保持原有默认路径。
- **模板分发**：`MoEWeights` 携带每投影位宽和步长；M=1 shared-first / zero-smem-splitk、CUDA 双流 M=1、M=2..8 verify、gfx12 grouped prefill 以及 fallback/诊断路径都按 `K_BITS` 模板分发；4-bit 分支通过 `if constexpr` 保留原预取、`dot2` 和 WMMA 实现。
- **3/5-bit 解码优化**：新增 `KbitLaneMeta<K_BITS>`，单 lane 的 8 个状态从 3 个连续 uint32 字提取（每 tile 3 次 `__ldg`，替代通用路径每 lane 最多 12–16 次），把混合位宽相对旧 4-bit 模型的 decode/prefill 退化收回到约 1% 以内。
- **稳定性防护**：QSA 稀疏块 union 的 hash 探测加容量上限、`QG=8` hash 表扩到 8192 槽，并对稀疏 `sel_cnts` / `union_cnts` 做范围钳制，避免异常计数导致 GPU 死循环。
- **测试**：新增 `test_exl3_kbit_parity`（3/4/5/6-bit trellis 逐位解码 parity）和 `test_exl3_kbit_moe_parity`（`(3,4)/(4,4)/(4,5)` MoE 位宽组合下 M=1 decode、M=2 verify、prefill M=1/M=37 交叉一致性）。

### QSA prefill

- 新增 `qsa_gqa8_prefill_kvarn_wmma_mq2_kernel`：把两个相邻 query 的 8 个 GQA head 打包进 WMMA 的 16 个 N 列，score 和 output 的 WMMA 指令数减半；默认 QG=4，也支持 QG=8 / QG=2。
- RDNA4 上给 V 转置的 shared memory 写入加了行 stride 和列 chunk XOR swizzle，减少 bank conflict。
- 新增 dense / sparse / K4V2 / K4V4 的 GPU parity 测试。

### MoE routed prefill

- `moe_prefill_grouped_proj_t_kernel` 和 `moe_prefill_grouped_down_store_t_kernel` 支持 `NG=2`：512 线程、一个 block 覆盖 256 列，x operand 的重复读取减半。
- up 投影和 SwiGLU × down_suh × WHT128 融进同一个 epilogue，去掉 `up_proj_f32` 的写回和重读。
- M > 3072 时自动用 `TILE_M=160`，减少 M=4096 时专家拆任务导致的 4-bit 权重重复读；`s_w` 改成单缓冲，让 160 tile 还能保持 3 个 block 的占用。
- 加了一个 MoE prefill 合成数据 parity 测试，NG=2 和融合路径与旧路径 bit-exact。
- 支持 EXL3-v5 混合位宽 routed MoE（详见上方“EXL3-v5 混合位宽 MoE 适配”）。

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

### PHOTON-DSA 与 MTP 投机解码

- 修复 PHOTON 压缩 prefill 后 MTP drafter KV 未喂入的问题：压缩前缀 sweep 结束后把 drafter KV 切换为相对位置窗口，用 exact tail 重新填充；对 probe/回滚类 forward 屏蔽 MTP 喂入与 `d_prev_streams_` 覆盖；前缀/会话恢复路径同步重置状态。
- 收益：32K 上下文 decode 从约 153 tok/s 恢复到 150–190 tok/s（与 exact 基线的 prompt 波动范围一致），同时保留 PHOTON-DSA 的 prefill 加速（32K 约 1.2–1.4×，64K 约 2×）。

### 多模态视觉塔 GPU 加速

- 新增 `nefon/csrc/multimodal/vision_tower_gpu.cu`：把 Qwen4 vision tower 的 patch embed、27 层 transformer、双向 attention 和 merger 搬到 GPU（权重以 BF16 存放，GEMM 用 cuBLAS/hipBLAS FP32 计算，其余为自定义 CUDA/HIP kernel）。
- 视觉塔现在在引擎 arena 冻结前预加载，GPU 权重 + scratch 约 1.3 GiB；图片/视频视觉编码不再占用 CPU OpenMP。
- 保留 CPU fallback：设置 `NEFON_VISION_GPU=0`（或 GPU 初始化失败）时自动使用原 CPU 实现。
- 本机 R9700 实测 448×448 单图 `embed()` 从 CPU 约 3.7 s 降到 GPU 约 105 ms；参考 golden 与 CPU 输出最大误差约 2e-6。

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

### 生成护栏（防止长输出自陷重复）

实测过的新模型在"精确几何 / 长串数字坐标"类任务上会不收敛：thinking 里反复重写同一份计划，
或把一小段坐标以 20-token 周期硬重复，直到撞上客户端的 `max_tokens`（实测烧满 65536 token / 约 4.7 分钟）。
解码本身是忠实的（已用 HF 原始 BF16 权重逐 tile 校验：6-bit 2.45% / 5-bit 4.29% / 4-bit 10.76% / 3-bit 19.35%，
随位宽单调 = 纯量化误差），`.hfp` 适配器与 PHOTON 在该场景根本没参与（复现时 prompt 只有 154 token）。

因此 `start-nefon.sh` / `start-nefon-model2.sh` 默认带上：

| 参数 | 默认 | 作用 |
|---|---|---|
| `--think-budget <tok>` | 8192 | 思考阶段上限；答案另有独立预算（256 token 预留） |
| `--loop-guard 0\|1` | 1 | 尾段出现"近精确周期"（≥4096 次比较、错配 ≤2%）时自动停止并记日志 |
| `--default-frequency-penalty <f>` | 0.2 | 客户端没传 `frequency_penalty` 时的服务端默认值；客户端传了则以客户端为准 |
| `--default-max-tokens` / `--cap-max-tokens` | 24576 / 32768 | 单次生成上限（客户端 `max_tokens` 会被 cap 截断） |

`frequency_penalty` / `presence_penalty` 现在**真正生效**（此前服务端会静默忽略这两个字段）：
按 OpenAI 语义对**已生成**token 的 logit 施加 `frequency_penalty × 出现次数`（`presence_penalty` 只罚一次）。
注意：惩罚值越大，模型越不容易重复，但输出也会明显变短（实测 0.3 时同一 prompt 的输出长度约减半），
并且**设定惩罚后本请求会关闭投机解码**（MTP）——verify 的无损性要求 target 与 drafter 同分布。

诊断开关（可选）：`NEFON_DEBUG_LOOP=/path/loop.jsonl` 会把每个请求的原始 body、采样参数、
尾部文本与 token id 落盘，`NEFON_LOOP_GUARD=1` 等价于 `--loop-guard 1`。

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
