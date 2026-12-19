# 路径规划：Nefon R9700 支持 EXL3-v5 混合位宽 MoE（Swift-Qwen4 v3 Super4）

状态：规划中（2026-12-19）
目标模型：`hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-Super4-4.08bpw`（本地 `model/`）
基线代码：`main @ c1ce559`（上游 `catonooka/nefon v0.4.13` + R9700 分叉优化）
约束：**保留现有 R9700 prefill/decode 优化与性能**，4-bit 路径行为与性能不回退；CUDA/HIP 双后端可编译，CUDA Graph 捕获安全。

---

## 1. 问题定位

新模型是 **EXL3-v5** 量化，MoE 路由专家的 trellis 位宽不再固定为 4-bit，而是按层整层变化：

| 范围 | gate_proj / up_proj | down_proj |
|---|---|---|
| 主模型 layers 0, 4–11, 16–35 | 4-bit `[128,32,64]` | 4-bit `[32,128,64]` |
| 主模型 layers 12, 13, 14, 15 | **3-bit** `[128,32,48]` | 4-bit |
| 主模型 layers 1, 2, 3, 36, 37, 38, 39 | 4-bit | **5-bit** `[32,128,80]` |
| MTP `mtp.layers.0` | 4-bit | **5-bit** |
| shared expert / 稠密线性层 / `lm_head` | 6-bit（现有 `load_exl3_linear` 已支持） | — |
| `mtp.fc_hidden` | 5-bit（现有 `rare_bits` 反量化稠密路径已支持） | — |

当前二进制启动时报错：

```
[FATAL] SafetensorsLoader: size mismatch for 'model.language_model.layers.0.mlp.experts.0.down_proj.trellis':
got 655360, expected 524288
```

原因：`nefon/csrc/runtime/model_weights.cu::load_moe_block` 把每个专家的 stride 写死为
`MoEWeights::EXPERT_TRELLIS_U16_STRIDE = 262,144 u16`（4-bit），所有 MoE 解码/预填充内核也写死
`TILE_U32 = 32` 与 `dq8_mul1_4bit_reg_mma_a`。

上游核查结论：`catonooka/nefon` 最新 v0.5.0（`c408da3`）仍不支持 Qwen4 混合位宽专家；`fcd3af8`
为 DeepSeek-V4.1 增加了通用 `dq8_mul1_kbit_ldg_mma_a<K_BITS>` / `exl3_tile_u32<K_BITS>()` 基础设施
（支持 1.5/2/2.5/3/3.5/4/5/6/7/8 bpw），但 Qwen4 MoE 加载器与内核未接入。因此本任务需在本地分叉内
自行实现，仅借鉴上游 codebook 解码函数，**不整体合并上游 v0.5.0**（避免引入 dsv41 大量改动干扰 R9700 性能路径）。

---

## 2. EXL3 trellis 布局与公式

- safetensors 中每个投影的 trellis：`int16`，形状 `[K/16, N/16, 16 * bits]`。
- 每 tile（16×16 权重）占用 `TILE_U32 = 8 * bits` 个 `uint32`（= `16 * bits` 个 `uint16`）。
- 对 gate/up（K=2048, N=512）与 down（K=512, N=2048）tile 总数都是 `128 * 32 = 4096`。
- 每专家 trellis 字节数：
  - `u32` 数：`4096 * 8 * bits = 32768 * bits`
  - `u16` 数：`65536 * bits`
  - 3-bit = 196,608 u16（384 KiB）；4-bit = 262,144 u16（512 KiB）；5-bit = 327,680 u16（640 KiB）。
- 关键不变量：**同一层同一投影内所有专家位宽一致**（当前模型满足，可在加载器中断言；若未来出现层内混用，
  再升级为按专家位宽表，见 §8 预留）。
- `quantization_config.json` 中每个张量带 `bits_per_weight` 与 `shape`，可用于加载期交叉校验。

---

## 3. 总体设计

原则：**4-bit 热路径零改动（编译期 `if constexpr`），非 4-bit 走通用 k-bit 解码**；按层（而非按专家）
分发模板，模板参数在 host 端由 `MoEWeights` 中的位宽字段决定，捕获/执行期间保持不变，无主机同步。

### 3.1 数据结构（`nefon/include/model_weights.cuh`）

在 `MoEWeights` 中新增（保留旧常量供 4-bit 兼容与测试）：

```cpp
int8_t gate_bits = 4, up_bits = 4, down_bits = 4;
uint32_t gate_stride_u16 = EXPERT_TRELLIS_U16_STRIDE; // = 65536 * bits
uint32_t up_stride_u16   = EXPERT_TRELLIS_U16_STRIDE;
uint32_t down_stride_u16 = EXPERT_TRELLIS_U16_STRIDE;
static constexpr size_t expert_trellis_u16_stride(int bits) { return static_cast<size_t>(65536) * bits; }
```

- 保持既有 `EXPERT_TRELLIS_U16_STRIDE` 常量 = 4-bit 值，避免触碰测试与旧路径语义。
- 布局仍为 `[E, stride]` 连续存放，零重排、单次 D2H/H2D 整块拷贝（与现加载方式一致）。

### 3.2 加载器（`nefon/csrc/runtime/model_weights.cu::load_moe_block`）

1. 对 `gate_proj/up_proj/down_proj` 分别读取 `experts.0.<proj>.trellis` 的 `info.shape`：
   - 校验 `shape.size()==3`、`shape[0/1]` 与投影维度匹配（gate/up: 128×32；down: 32×128）；
   - 由 `bits = shape[2] / 16` 得出位宽，校验 `shape[2] % 16 == 0` 且 `bits ∈ {2..8}` 或半数位宽度；
   - 遍历该层全部 256 个专家，断言 shape 与 `bits` 一致（不一致则抛出明确错误，见 §8）。
2. 分配 `E * stride_u16` 的 GPU buffer（arena），沿用现有 host 临时缓冲 + 单次 `cudaMemcpyAsync` 批量加载；
   每条 `copy_to_host(ep + ".trellis", dst + e*stride_u16, stride_u16*2)`。
3. 写入 `moe.gate_bits/up_bits/down_bits` 与对应 stride；模型加载日志打印各层位宽摘要（便于排查）。
4. `suh/svh` 不变（shape 与位宽无关）。
5. MTP 层通过同一 `load_moe_block("mtp.layers.0.mlp", ...)` 自动获得 `down_bits=5`；`mtp.fc_hidden` 5-bit 走现有
   `load_exl3_linear` 的 `rare_bits` 稠密反量化路径，无需改动（需在验证阶段确认）。
6. 显存预算：3-bit gate/up 减少 256 MiB，5-bit down 增加 256 MiB（含 MTP 后净增约 0），总占用与旧模型基本持平；
   仍需实测 `Arena` 分配 `30646 MiB / 32624 MiB` 不超限，必要时微调 `--vram-arena-mib` 并在启动脚本记录。

### 3.3 Codebook 与 k-bit 解码辅助（`nefon/csrc/exl3_sm86/mcg_codebook.cuh`）

移植上游 `fcd3af8` 的通用辅助（仅新增代码，不动现有 `dq8_mul1_4bit_*` / `dq8_mul1_6bit_*`）：

- `template <int K_ENC> constexpr int exl3_tile_u32()`；
- `template <int K_BITS> __device__ void dq8_mul1_kbit_ldg_mma_a(const uint32_t* tile_ptr, int lane_id, a0..a3)`：
  - `K_BITS == 4` → 走现有 `dq8_mul1_4bit_reg_mma_a(__ldg(tile_ptr+lane), ...)`；
  - `K_BITS == 6` → 走现有 6-bit；
  - `K_BITS == 3` / `5`（及 2/7/8/半整数，备用）→ 上游通用位提取 + `decode_mul1_2`。
- **性能要求**：4-bit 分支必须是编译期等价于现有代码（`if constexpr`），不新增寄存器/指令；
  3-bit/5-bit 路径后续若成为瓶颈，可再实现带预取的 register 版本（§8 风险与优化）。

### 3.4 Decode / Verify 内核（`nefon/csrc/exl3_sm86/moe_trellis_verify.cu`）

只改真正被调用的路由专家内核；`shared expert` 的 6-bit 分支保持原样。

| 内核 | 位置 | 改动 |
|---|---|---|
| `moe_gate_up_m1_shared_first_kernel` | L2418 | 增加模板 `<int K_BITS>`；tile 步长改 `8*K_BITS`；expert stride 改 `65536*K_BITS`；`if constexpr (K_BITS==4)` 保留现有 HIP `dot2` 预取循环，非 4-bit 走通用解码 + 同样的 `dot2`/warp reduce |
| `moe_down_m1_zero_smem_splitk_kernel` | L2611 | 同上，`<int K_BITS>`；down 5-bit 命中此路径（M=1 主解码与 MTP draft） |
| `moe_gate_up_verify_routed_4bit_kernel<K_GRID, X_PREFETCH>` | L3264 | 改为 `<int K_GRID, bool X_PREFETCH, int K_BITS>`；C==1 / C==2 / C>=3(WMMA) 三条分支中每个 `dq8_mul1_4bit_reg_mma_a` 调用点按 K_BITS 分支；tile 步长与 stride 使用 K_BITS |
| `moe_down_verify_routed_4bit_splitk_kernel<K_GRID, X_PREFETCH>` | L3644 | 同上 `<..., int K_BITS>`；覆盖 down 4/5-bit |
| `moe_gate_up_m1_routed_4bit_kernel` / `moe_down_m1_routed_4bit_kernel` | L1999 / L2132 | CUDA 双流 M=1 路径，同样模板化 K_BITS（保持 CUDA 兼容与双流正确性） |
| 其余 dead / 诊断内核（`moe_gate_up_zero_smem_splitk_kernel` 等） | — | 当前无调用点，不改或标注废弃 |

Host 分发（`launch_moe_decode_verify`）：

- 校验/读取 `moe.gate_bits == moe.up_bits`（当前模型恒成立；否则抛出不支持错误）。
- `switch (moe.gate_bits)` 选择 `K_BITS ∈ {3,4,5}` 的模板实例；down 同理按 `moe.down_bits`。
- 实例化集合保持最小：gate/up `{3,4,5}`，down `{4,5}`（3-bit down 当前不存在，可暂不实例化或一并支持）。
- 模板参数只在 host 端分发；内核参数/scratch 布局完全不变，**不影响 CUDA/HIP Graph 捕获**。

### 3.5 Prefill 内核（`nefon/csrc/exl3_sm86/gemm_trellis_prefill.cu`）

gfx1201 默认路径：`moe_tile_m=128`（`M>3072` 时 160）、`NG=2`、`moe_fuse=true`：

| 内核 | 位置 | 改动 |
|---|---|---|
| `moe_prefill_grouped_proj_t_kernel<TILE_M, NG>` | L1876 | 增加 `<..., int K_BITS>`；`TILE_U32=8*K_BITS`、stride `65536*K_BITS`；4-bit 分支保留现有 `dq8_mul1_4bit_reg_mma_a` 调度，非 4-bit 用通用解码 |
| `moe_prefill_grouped_up_swiglu_t_kernel<TILE_M, NG>` | L2033 | 同上（up 与 gate 同位宽） |
| `moe_prefill_grouped_down_store_t_kernel<TILE_M, NG>` | L2243 | 同上（down 4/5-bit） |
| 非 gfx12 / 旧路径：`moe_prefill_grouped_gate_up_swiglu_kernel`、`moe_prefill_grouped_down_store_kernel`、`moe_prefill_grouped_gate_up_swiglu_t_kernel<TILE_M>` | L2567 / L2850 / L1518 | 同样模板化或至少支持 3/4/5-bit，保证 `--tile-m 64`/CUDA 回退路径正确；非热点可接受运行时分支 |
| `launch_moe_prefill` 诊断分支（`g_hf_diag_moe_override != 0`） | L3310 | 传入对应位宽模板，保证诊断工具可用 |
| `run_moe_prefill_ng_parity_test` | L3680 | 适配变量 stride（默认 4-bit，可扩展覆盖 3/5-bit） |

Host 分发：按 `moe.gate_bits` / `moe.down_bits` 选择模板实例；`TILE_M` 现有 `{128,160}`（以及 64/192/256 等备用）
× `NG {1,2}` × `K_BITS {3,4,5}` 组合需控制实例化数量，避免编译时间/二进制膨胀：
- 仅实例化当前模型需要且实际可达的组合；
- 或对低频 `TILE_M` 仅保留运行期参数（非模板）以减少编译量。

### 3.6 调用点与外围

- `mk_weights.cu` 的共享/稠密 `load_exl3_linear` 已通过 `shape[2]/16` 推导 `w.bits`；6-bit 与 5-bit dense
  （`mtp.fc_hidden`）路径已有实现，只需回归验证。
- 全仓库 `grep EXPERT_TRELLIS_U16_STRIDE`：改为 `moe.gate_stride_u16/up_stride_u16/down_stride_u16`
  或模板常量 `expert_trellis_u16_stride(K_BITS)`；含测试与注释。
- 分叉未修改 `mcg_codebook.cuh` 的 4/6-bit 解码，可安全追加新函数。

---

## 4. 实施步骤与里程碑

| 阶段 | 内容 | 产出/验收 |
|---|---|---|
| M0 | 完成本规划文档与基线记录（旧二元性能基线：现服务日志/benchmark 数据采集，含 M=1 decode、verify M≥2、prefill 冷/热） | 基线数据存档（用于回归对比） |
| M1 | `MoEWeights` + 加载器改造、`mcg_codebook.cuh` 加入 k-bit 解码辅助、新增 CPU/GPU 单测：对随机 3/4/5-bit trellis 与参考 dequant 逐元素比对 | 新模型可完整加载进入内核调度阶段；单测通过 |
| M2 | Decode/Verify 内核模板化与 host 分发（M=1、M=2..8、MTP layer0） | 新模型可生成文本（greedy 冒烟），无图捕获错误 |
| M3 | Prefill 内核模板化与 host 分发（gfx12 热点路径优先，再补齐回退路径/诊断路径） | 长 prompt prefill 正确且速度接近基线 |
| M4 | 清理 `EXPERT_TRELLIS_U16_STRIDE` 残留、文档/README 更新、构建、CTest、完整验证 | CTest 全绿（`-LE model`）+ 模型级验证通过 |
| M5 | 启动服务并冒烟：/health、短对话、多轮工具调用、长上下文、MTP decode 速度对照 | 服务上线，性能不回退（见 §6 门槛） |

---

## 5. 构建与测试

```bash
# HIP 增量构建（现有 build-hip-r9700，gfx1201，Release）
cmake --build /home/flamebox/llm/source/nefon-r9700/nefon/build-hip-r9700 -j$(nproc)
ctest --test-dir /home/flamebox/llm/source/nefon-r9700/nefon/build-hip-r9700 --output-on-failure -LE model
```

新增测试建议（不放模型权重，可在 CTest 中跑）：
1. `test_exl3_kbit_parity.cu`：针对 `dq8_mul1_kbit_ldg_mma_a<3/4/5>` 解码结果与已知数学参考/CPU 实现逐位比对；
2. MoE 层小规模 GPU parity：构造 3/5-bit 合成 trellis（分层 256 专家的小张量）跑 `launch_moe_decode_verify`
   与 `launch_moe_prefill`，对比 `K_BITS` 模板与 4-bit 全 4-bit 参考路径的数值一致性；
3. CUDA Graph 捕获回归：确认 M=1/M=2..8/verify 与 prefill 路径在捕获后多次 replay 输出稳定。

模型级验证（按 CONTRIBUTING.md 要求）：
- 加载日志确认各层位宽摘要（layers 12–15 3-bit；down 1–3,36–39 + mtp 5-bit）；
- 短 prompt greedy 输出、Verbatim Copy-Context（冷/热切换）、Live Multi-Turn Tool-Call；
- 与备份的旧模型做 KL / top-1 对比（同架构、量化差异预期范围需评估，记录 `mean_KL`/`max_KL`/top-1 agree）；
- 结构/输出异常时保留旧模型 tar 可快速回滚（`backup_Swift-Qwen4-35B-A3B-Uncensored-Heretic_20261219.tar`）。

---

## 6. 性能保护策略与验收门槛

- **4-bit 路径零回退**：所有 `if constexpr (K_BITS == 4)` 分支必须保持与现有代码逐语句一致（含 HIP `dot2`
  预取循环、`mma_a_to_wmma_hv_lds_pp`、X_PREFETCH 逻辑）；可通过 `git diff` 人工审查 + 对比旧内核 SASS/寄存器数。
- **模板分发在 host 端固定**：不引入每 token 分支或同步；Graph 捕获后无额外开销。
- **受影响层性能测量**：
  - 3-bit gate/up（4 层）理论访存更少（0.75×），预期 decode 不明显变慢；5-bit down（8 层含 MTP）访存 +25%，
    预期整体 decode 影响 < ~1–2%，prefill 影响由模型权重总量决定（总量基本持平）。
  - 门槛：整体 decode tok/s 相对旧模型 ≥ 97%（同配置 `--mtp --draft-k 3`）；prefill tok/s ≥ 95%；
    若超标则进入非 4-bit 内核优化（见 §8）。
- **显存**：确认静态 arena 30,646 MiB 内可装载且仍能分配 KV/PrefixRing/MTP/scratch；否则调整启动参数并记录。
- **稳定性**：Graph 捕获（MTP drafter + decode）、多轮、长上下文、多并发请求无崩溃/超时。

---

## 7. 文件改动清单

- `nefon/include/model_weights.cuh`：`MoEWeights` 新增 bits/stride 字段与辅助常量函数。
- `nefon/csrc/runtime/model_weights.cu`：`load_moe_block` 按投影推导位宽/stride、校验并加载。
- `nefon/csrc/exl3_sm86/mcg_codebook.cuh`：移植 `exl3_tile_u32`、`dq8_mul1_kbit_ldg_mma_a`。
- `nefon/csrc/exl3_sm86/moe_trellis_verify.cu`：4 个热内核 + 2 个 CUDA 双流内核模板化；host 分发。
- `nefon/csrc/exl3_sm86/gemm_trellis_prefill.cu`：prefill 分组内核模板化；host 分发；测试桩适配。
- `nefon/tests/`：新增 k-bit/MoE parity 测试；`CMakeLists.txt` 注册 CTest。
- `docs/PLAN_EXL3_V5_MIXED_BITS.md`：本文件；实现完成后补充实测结果（位宽表、性能前后对比）。
- 可选：`start-nefon.sh` 注释/参数微调（仅当 arena 预算需调整时）。

---

## 8. 风险与备选方案

1. **通用 k-bit 解码性能**：上游 `dq8_mul1_kbit_ldg_mma_a<3/5>` 内部多次 `__ldg` 且用局部 `s[8]`，可能增加寄存器
   与访存延迟；若 5-bit down 层成为热点，再实现 3/5-bit 专用的寄存器预取/`dot2` 融合版本（参考现有 4-bit HIP 路径）。
2. **编译时间与二进制膨胀**：模板组合较多。仅实例化可达组合（bits {3,4,5}、TILE_M 热点 128/160 × NG=2），
   低频回退路径用运行时分支或复用 4-bit 实例化策略。
3. **层内专家位宽混用（未来模型）**：当前按「层内同投影统一位宽」设计并在加载器严格校验；若未来出现逐专家
   混用，需升级为按专家位宽表 + 每专家分支/分组（记为后续扩展，不在本次范围）。
4. **Graph 捕获**：所有分发在主机构建即可决定，不在执行期检查位宽或同步；新增模板内核参数表不变。
5. **5-bit 对齐/边界**：tile 每行 5-bit 非 2 的幂，需依赖上游实现并通过 M1 的逐元素 parity 单测验证；
   若上游实现与本地 trellis 布局（`mul1` codebook, int16）有差异，用 CPU 参考反推修正。
6. **旧模型回滚**：保留 `model/backup_Swift-Qwen4-35B-A3B-Uncensored-Heretic_20261219.tar`；若开发受阻可
   解包回旧模型临时恢复服务（需同时清理新模型文件，避免目录混杂）。

---

## 9. 立即执行项（下一步）

1. 采集旧模型性能基线（利用备份包或记录已有 bench 数据）。
2. 实施 M1：加载器 + 数据结构 + codebook 辅助 + parity 单测，先让新模型通过加载阶段。
3. 按 M2 → M3 推进内核模板化与 host 分发，期间保持 4-bit 路径 diff 最小。

---

## 10. 实施结果（2026-12-19 完成）

### 10.1 实际模型位宽（与 §1 表格的两处修正）
- 实测 `quantization_config.json` / safetensors 头：
  - 主模型 `layers 0,1,2,3,36,37,38,39` 的 `down_proj` 均为 **5-bit**（§1 表中 layers 0 应为 5-bit，不是 4-bit）；
  - `layers 12,13,14,15` 的 `gate/up_proj` 为 **3-bit**，`down_proj` 4-bit；
  - `mtp.layers.0.mlp` 的 `down_proj` 实际为 **4-bit**（不是 5-bit）；
  - `mtp.fc_hidden` / `mtp.fc_embedding` 为 5-bit trellis（走已有 dense `rare_bits` 反量化路径）；
  - shared expert / 稠密线性层 / `lm_head` 为 6-bit。
- 模型加载日志逐层打印 `gate/up=N-bit down=M-bit`，加载成功：
  `[Weights] Loaded Qwen4-35B-A3B (mtp=ON) into static GPU arena: 21196.14 MiB in 15.89s`。

### 10.2 代码改动
- `nefon/include/model_weights.cuh`：`MoEWeights` 新增 `gate/up/down_bits`、`*_stride_u16` 与 `expert_trellis_u16_stride(bits)`。
- `nefon/csrc/runtime/model_weights.cu`：`load_moe_block` 从 trellis shape 推导各投影位宽、校验层内 256 专家一致、按 `65536 * bits` 步长分配/批量加载。
- `nefon/csrc/exl3_sm86/mcg_codebook.cuh`：新增 `exl3_tile_u32<K_BITS>()`、`exl3_kbit_state<K_BITS>()`、`dq8_mul1_kbit_ldg_mma_a<K_BITS>`；4/6-bit 通过 `if constexpr` 走原实现。
- `nefon/csrc/exl3_sm86/moe_trellis_verify.cu`：M=1 shared-first / zero-smem-splitk、CUDA 双流 M=1、M=2..8 verify gate/up 与 down 内核全部模板化并 host 分发；4-bit 分支保留原预取/`dot2`/WMMA 调度。
- `nefon/csrc/exl3_sm86/gemm_trellis_prefill.cu`：gfx12 热点 `proj_t` / `up_swiglu_t` / `down_store_t` 模板化，tile64 / tile32 回退与诊断路径同样支持 3/4/5-bit。
- `nefon/tests/test_exl3_kbit_parity.cu`：3/4/5/6-bit trellis 解码与标量参考及原 4/6-bit fast path 逐位比对。
- `nefon/tests/test_exl3_kbit_moe_parity.cu`：合成 (3,4)/(4,4)/(4,5) 位宽 MoE，验证 M=1 decode == M=2 verify == prefill M=1/M=37。
- `nefon/CMakeLists.txt`：注册上述两个 CTest。

### 10.3 验证结果
- 新增单测：
  - `exl3_kbit_parity`：10/10 通过。
  - `exl3_kbit_moe_parity`：15/15 通过（三种位宽组合，误差 ≤ 5e-4 相对量级，来自 FP16 累加顺序差异）。
- 生产参数 `./start-nefon.sh`（gfx1201 / 30,646 MiB arena / PHOTON / MTP draft-k 3 / kvarn-k4v4）：
  - `/health`：status=ok，mtp_enabled=true，vram_weights=21196 MiB；
  - 短对话：`Hello from Nefon.`，decode 242.6 tok/s（MTP avg_accepted=2.60）；
  - 多轮工具调用：第 1 轮正确返回 `get_weather({"city":"Tokyo"})`，第 2 轮结合 tool result 回答 `Tokyo is currently 18°C with clear skies.`；
  - Verbatim Copy-Context（1567 token，冷/热两次）：均正确输出 `BLUE-ORCHID-7741`，prefill ≈5,800 tok/s，decode ≈237 tok/s；
  - 长上下文（9302 token，跨 4096 prefill chunk）：正确回忆开头标记 `BEGIN-MARKER-ALPHA-9931`，prefill ≈5,440 tok/s，decode ≈246 tok/s；
  - CUDA/HIP Graph 捕获：启动日志显示 MTP draft sparse=0/1 两个图均捕获成功，多次解码 replay 无错误。
- `ctest -LE model`：新增测试及原有 GPU/CPU 测试通过；`server_helpers` 中 1 项多模态默认值断言与 `kvarn_kv` 在本分支基线环境下同样失败（与本次 EXL3 改动无关，涉及 `serve_cli.hpp` / kvarn 既有代码）。
- 交叉后端：`build-cuda-check`（CUDA 13.3 / sm_86）成功编译 `nefon_core` 及两个新增测试对象；顺带补上 CUDA 侧 `dot2_f16_acc` fallback，并把 CUDA 回退 prefill 的 `TILE_M` 限制到 160 以符合 48 KiB 静态 shared memory 上限（HIP 仍支持 192/256）。

### 10.4 3/5-bit verify/decode 路径优化（后续提交）
- 新增 `KbitLaneMeta<K_BITS>`：由于单 lane 的 8 个权重窗口跨度仅 `7*K_BITS + 16 ≤ 51` bit，全部状态可从 3 个连续（含 tile 回绕）的 uint32 字提取；构造时一次算好 3 个字索引和起始 bit 偏移。
- 新增 `dq8_mul1_kbit_reg_mma_a`：每 tile 仅 3 次 `__ldg`（原通用路径每 lane 最多 12–16 次 `__ldg` + 多次 `% N_WORDS`），状态提取使用 `__funnelshift_r` + 3 路选择，再走 `decode_mul1_2`。
- 4-bit/6-bit 路径保持不变；3/5-bit 已通过 `exl3_kbit_parity` 与 `exl3_kbit_moe_parity` 全部用例。
- 优化后同条件无 MTP 基准（旧全 4-bit 模型 vs 新混合位宽模型）：
  - decode：短 117.2→116.8 tok/s、1.5K 114.5→114.9 tok/s、9.3K 105.0→105.1 tok/s（基本持平）；
  - prefill：1.5K 6,194→6,173 tok/s、9.3K 5,936→5,928 tok/s（约 -0.1%~-0.3%）；
  - 原先约 -1%～-2.5% 的 3/5-bit 通用解码退化基本收回。
