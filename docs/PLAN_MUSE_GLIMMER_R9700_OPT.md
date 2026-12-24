# 路径规划：Nefon R9700 Muse-Glimmer-1.5-30B 优化（参考 radiance 2.11.0）

状态：P0-A（接受率排查）、P0-C（gfx12 attention）、drafter bank-conflict 修复、EXL3 multi NT2 已完成；P0-B/P1 剩余项见 §5。2026-12-23，未提交，未合并上游 v0.5.12。
目标模型：Muse-Glimmer-1.5-30B（EXL3 4bpw + int8 KV + DFlash-2 drafter Q4_K INT4，本地 `model/glimmer`）。
基线：本地 `main`（`107a077` + 上游 v0.5.10 合并）。
对照：`/home/flamebox/llm/source/muse-glimmer-1.5-r9700-radiance`（radiance 2.11.0 + `my_build/radiance` 源码 @ `70457edd`）。注意本机 `radiance_bin/models/muse15-u5.rad` 是 **u5 5-bit trunk + i8 8-bit drafter**，不是 4-bit small trunk。

约束：CUDA/HIP 双后端可编译；gfx12 新路径挂 `NEFON_*` 回退开关；不破坏 CUDA Graph 捕获；`arena_.freeze()` 后零 GPU 分配；server 禁止 `fork/popen/system`；不动根 `README.md` 品牌；按 `CONTRIBUTING.md` 跑门禁。

---

## 1. 当前结论（2026-12-23 复核）

`tokens/s ≈ avg_acc / step_time`；同条件对拍后 **旧结论“真实任务接受率 2x 差距”不成立**：

- 本机同 prompt（"做一个功能超级完整的时钟动画"，temp=1.0/top_p=.95/top_k=64，6000 token）：
  - nefon 默认 tree：reasoning ~60.1 tok/s，content ~119.1 tok/s，整体 **68.5 tok/s**（step 47.5ms，avg_acc 3.30，draft 8.3ms，verify 39.7ms）。
  - nefon `NEFON_DF2_RESIDUAL=1`（q_temp=0.6）：reasoning 64.3，content 124.5，整体 **72.5 tok/s**（avg_acc 3.51）。
  - radiance 本机同 prompt seed1：整体 **62.8 tok/s**（avg_acc 3.18，step 50.65ms）；无 seed 57.3 tok/s。radiance 100–250 tok/s 是短时/不同轨迹峰值，不是该任务持续吞吐。
- 官方 panel（thinking off，8 条 code prompt，max_tokens 600；radiance 用 patched template + `enable_thinking:false`）：
  - t0 pooled：nefon **188.5**（median 193.0）vs radiance 178.1（196.2）。
  - t1 pooled：nefon **160.4**（median 168.0）vs radiance 158.1（173.6）。
  - 接受率：t0 与 radiance 持平；t1 仍差 ~7%，对应 radiance 的 coupled drafting + block verification（nefon residual 已实现但默认关）。
- 35.6K 长上下文：verify **38.1ms**（接入 gfx12 WMMA attention 前为 48.2ms）。
- 当前主要成本（短上下文 verify ~38.2–39.0ms）：EXL3 GEMM ~28–34ms（有效权重带宽 ~425–460 GB/s），drafter ~7–8ms；剩余提升需靠 GEMM 指令/访存改造、drafter 局部融合、或 3-bit MLP small trunk，而不是继续追“接受率 2x”。

---

## 2. 已落地改动

### 2.1 Prompt / 采样 / server 修复
- `Current date: YYYY-MM-DD.`（`NEFON_CHAT_CURRENT_DATE` 可覆盖）对齐官方 chat_template。
- `enable_thinking:false` 保持 `Reasoning strength: 512`（官方 patched template 行为）。
- seed 不再 `|1` 折叠相邻 seed（seed=0 用固定非零常量）。
- spec 路径 `return_logprobs` 补齐逐 token logprob（`sample_row` 传入 logprobs，`can_tree` 在 `return_logprobs` 时走 linear）。
- 修复推理→回答切换后回退 M=1（`accept_context` + `prefill_with_taps` 后回投机循环，greedy 逐字节一致）。
- 修复 PHOTON 压缩下 `commit_tree_slots` 破坏原始 `history_ids_`（改用原始尾部索引；长前缀缓存 5.03s → 0.28s）。

### 2.2 Drafter
- `ggml_quants.cu` gfx12 Q4_K kernel `s_B[4][16][64]` → `[4][16][72]`（消除 16-way LDS bank conflict）：draft/step **11.2 → 7.4ms**，greedy 逐字节一致。
- `NEFON_DF2_RESIDUAL=1` 保留为可选；selector Q 默认 `q_temp=0.6`（`NEFON_DF2_Q_TEMP` 覆盖）。残差接受在时钟任务 +5.8%，但混合 24 prompt 回退（89.9 vs 108.3），**默认关闭**。

### 2.3 gfx12 WMMA attention（P0-C）
- `muse_glimmer_kernels.cu` 新增 `mg_gqa_attention_d128_gqa16_wmma_gfx12_kernel`：512 threads/CTA，1 CTA/KV head、16 q head 各 1 warp、16 行 query 一次 bf16 WMMA；支持 int8/bf16/f16 KV、paged KV、sliding window、PHOTON/tree mask。
- 开关：`NEFON_NO_WMMA_ATTN=1` 回退原 br4；`NEFON_HIP_ATTN_SPLIT`（默认 32，clamp ≤32，`d_attn_partial_` 按 32 分配）。
- 效果：短 verify 40.2→38.7ms；35.6K verify 48.2→38.1ms。

### 2.4 EXL3 verify GEMM
- 新增 `exl3_multi_splitk_k4_nt2_gfx12_kernel`（multi 4-bit、M>1）：每 warp 两个相邻 16-col tile 复用 x fragment，`args.cta_off` 按 `out_n>>7` 构建，kernel 内保持相同累加顺序（greedy 逐字节一致）；panel +1–1.6%，verify ≈38.4→38.2ms；`NEFON_NO_EXL3_NT2=1` 回退。
- 已有 split-K 扫描开关 `NEFON_HIP_SPLITK_*` 保留（64 CU 最优仍为默认 640/768）。
- 带宽：现有 4-bit WMMA 权重有效带宽 ~425–460 GB/s（gate_up 461 / qkv 424 / wo+down 425，profiled），接近 radiance stock 区间 432–559 GB/s。

### 2.5 已尝试并回退（勿重复）
- EXL3 CTA 内 shared `s_x` 复用：额外 barrier/occupancy 下降，verify +1.2ms。
- 上游 v0.5.12 风格 drafter gfx12 direct-quant（bf16 WMMA、BN32/BK128、CTA 内 double-K、共享 x）：慢于现有 f16 split 路径，且 bf16 精度使接受率 3.68→2.91。
- transposed 单投影（wo/ffn_down）NT2：panel 略退（188.5→187.6）。

### 2.6 上游 v0.5.12 参考审查（仅参考，未合并）
- 多数改动是 IQ/Q2/Q3/Q8 量化、prefill INT8 WMMA、qwen4exp 路径，对 Muse EXL3 目标不直接适用：
  - `765f1c2` aux_stream fork-join：针对未融合的 IQ/Q4_K QKV/gate_up；我们的 EXL3 QKV/gate_up 已是单 fused kernel，不适用（drafter gate/up 才可能用，收益待测）。
  - `a9ee552`/`2b6c209`/`a2ab16a`/`f606123` 等 Q4_K/IQ direct-quant：gfx11 专用，gfx12 移植已试并回退（见 §2.5）。
  - `1638133` adaptive DFlash M=1 fallback：仅在 avg_acc < ~1.4 生效，时钟任务 avg_acc 2.3–3.6，不适用。
  - `27ca964` PHOTON dynamic unique_ratio、`5d51e50` kvarn 128-aligned SWA checkpoint、`c5187c2` chunk=2048/prefill scratch：偏 prefill/长前缀/kvarn，非当前 decode 瓶颈；`--prefill-chunk 2048` 启动脚本已设置。
  - `eec1f05`/`1f13e1b` 等 arena/prefill 改动主要服务非 EXL3/IQ 路径。
- 可以再参考的方向：`765f1c2` 的 aux_stream 思路若用于 drafter fused/并行 gate+up 需先验证 graph 多流收益；其余非当前优先级。

---

## 3. 当前基线与验证门禁（最终构建，R9700 gfx1201）

### 3.1 性能
| 项目 | 结果 |
|---|---:|
| 官方 panel thinking-off t0 | pooled **188.5** / median 193.0 tok/s；verify ~38.2–38.9ms；draft ~4.6–5.4ms |
| 官方 panel thinking-off t1 | pooled **160.4** / median 168.0 tok/s；verify ~38.6–39.0ms |
| 时钟 6000 token thinking-on seed1 | 整体 **68.5 tok/s**（reasoning 60.1 / content 119.1）；avg_acc 3.30；draft 8.3 / verify 39.7ms |
| 同上 `NEFON_DF2_RESIDUAL=1` | 整体 **72.5 tok/s**（reasoning 64.3 / content 124.5）；avg_acc 3.51；draft 8.6 / verify 39.4ms |
| 35.6K 长上下文 factorial | verify **38.1ms**，draft ~8.8ms |
| 混合 24 prompt（thinking off，t1，max300） | 默认 tree pooled **108.3** tok/s，median 112.5；residual pooled 89.9 |
| 同 prompt radiance 本机 6000 token | 62.8 tok/s（seed1）/57.3（无 seed）；step 50.65ms，avg_acc 3.18 |

注：时钟 6000 token 与混合 24 prompt 行在 EXL3 multi NT2 落地前测量；NT2 只使 verify -0.2~0.7ms（panel +1~1.6%），不改变结论。官方 panel 行为 multi NT2 后实测。

### 3.2 正确性 / 门禁
1. **CTest**：`ctest --test-dir nefon/build-hip-r9700 --output-on-failure -LE model -j1` → **42/42 passed**（含 `spec_residual`；`muse_glimmer` M=16 WMMA vs M=1 max_diff=0.000307）。
2. **KL（新 gfx12 attention vs `NEFON_NO_WMMA_ATTN=1`）**：3 prompt × 64 token、top-20 分布、130 对齐位置：**mean_KL=1.77e-5，max_KL=3.19e-4，top-1 agreement=1.0000**。
3. **Verbatim Copy-Context**：冷启动 2837 tokens（cached=0）两 needle 全中；warm-switch 同前缀 cached=2805 命中；另做过 10.3K 前缀 cached=10283 的 warm-switch 命中。
4. **Live Multi-Turn Tool-Call**：`/v1/chat/completions` 返回 `tool_calls`、`lookup_record({"id":"ALPHA-42"})` 合法 JSON；tool follow-up 含 `VIOLET-77`。
5. **回退/后端**：新 gfx12 路径均由 `NEFON_HIP_WMMA_GFX12` 门控并提供 `NEFON_NO_WMMA_ATTN`/`NEFON_NO_EXL3_NT2` 回退；未新增 freeze 后分配、未改 server fork/shell 约束（`no_fork_or_shell` 在 CTest 内）。

---

## 4. 关键代码位置 / 配置 / 开关

- 引擎/HTTP：`muse_glimmer_engine.cu`（`commit_tree_slots`、`prefill_with_taps`、`forward_layer_impl`）、`muse_glimmer_http_server.cpp`（`run_generation`、DF2 循环、think 切换、logprobs）、`muse_glimmer_dflash2.cu`（`draft_block`、selector walk、`accept_context`）。
- EXL3 verify：`nefon/csrc/exl3_sm86/moe_trellis_verify.cu`（`exl3_multi_splitk_k4_nt2_gfx12_kernel`、`exl3_multi_splitk_kbit_kernel`、`exl3_transposed_mma_fast_kernel`、`launch_exl3_multi_linear_kbit`、`get_hip_splitk_target_ctas`）、`mcg_codebook.cuh`、`fused_hc_rmsnorm_wht128.cu`、`gemm_trellis_prefill.cu`。
- attention：`muse_glimmer_kernels.cu`（`mg_gqa_attention_d128_gqa16_wmma_gfx12_kernel` 及 launch hooks）。
- 增量文件：`nefon/include/spec_residual.hpp`、`nefon/tests/test_spec_residual.cpp`、`nefon/CMakeLists.txt`（已注册）。
- 模型配置：H=6656、FF=19968、52 层（39 SWA 2048 + 13 global NoPE）、HQ=32/HKV=2、D=128、V=202048、`logit_scale=0.196116...`、`final_logit_softcapping=20`、tie=false；DFlash-2 5 层、block=16、selector top-16 bilinear、drafter `model/glimmer/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`。
- 常用开关：`NEFON_NO_WMMA_ATTN=1`、`NEFON_HIP_ATTN_SPLIT=<1..32>`、`NEFON_NO_EXL3_NT2=1`、`NEFON_DF2_RESIDUAL=1`、`NEFON_DF2_Q_TEMP=<float>`、`NEFON_DF2_DEBUG=1`、`NEFON_DF2_DIAG=1`、`NEFON_DF2_DUMP_PLANES=1`、`NEFON_NO_DF2_TREE=1`、`NEFON_NO_DF2_NGRAM=1`、`NEFON_NO_DF2_SELECTOR=1`、`NEFON_DF2_SEL_UNARY_MUL`、`NEFON_MUSE_PROFILE=1`（+`NEFON_MUSE_NO_GRAPH=1`）、`NEFON_PREFIX_DIFF_LOG=1`、`NEFON_HIP_SPLITK_*`、`NEFON_CHAT_CURRENT_DATE`、`NEFON_NO_DF2_GFX12_Q4K=1`。

---

## 5. 接下来怎么做（按优先级，精确到动作）

1. **Drafter 侧（预计 step −1~2ms，收益确定、风险低）**
   - 新增 gfx12 f16 WMMA fused gate/up+SiLU 路径（复用现有 `ggml_linear_wmma_gfx12_kernel` 的双 tile x 复用思路），替换 drafter query pass 的两次 `linear(gate/up)`+`silu_mul`；需保持 bf16/f16 精度与 greedy/KL 门禁。
   - 把 drafter 的 BF16 `attn_conv_proj`/`ffn_conv_proj`（当前每步 ~10 次 cublas，~0.56ms profiled）换成 gfx12 WMMA BF16 kernel，或至少让 `w_bf16_scratch` 容下整 N 避免 2-tile cublas 拆分；同时评估 `accept_context` 的 `fc` linear 对小 M_acc 的 split-K 目标（降低 partial 流量）。
   - 可选：参考 radiance 用更低位宽 draft head copy（2-bit/4-bit）替代 draft 路径对 target 6-bit lm_head 的整读（当前 verify+draft 各 ~1.6ms）；需先验证接受率损失与显存预算。
2. **接受率（temp=1）**
   - 现有 `NEFON_DF2_RESIDUAL=1` q_temp=0.6 在时钟任务 +5.8%，但混合 24 prompt 回退；先做 91-prompt（或至少 24 prompt × 3 seed）验证，再决定是否仅对 thinking-on 默认启用。
   - 若仍需提升：实现 radiance `rad_mtp_block.h` 的 block verification（基于现有 top-64 P / top-16 Q，host-only，FP64 归约），并与 token-wise residual A/B；需补 `spec_residual` 等价性测试。
3. **EXL3 verify GEMM（P0-B，收益大、风险中）**
   - 当前 multi 4-bit NT2 已落地（+1–2%），transposed NT2 已判退；下一步评估 gfx12 int8/fp8 WMMA 路径（可复用既有 trellis 解码 + 每 tile 量化 scale），必须先做 KL/top-1 parity 与 greedy/Copy-Context 门禁；不可行则只做 fp16 布局/微优化。
   - 更大收益：P2-1 3-bit MLP small trunk（参考 radiance docs：省约 2.77GB/步、step −7.8%，KL 0.0139→0.0242、top-1 97.1→96.2%）；需确认 EXL3 3-bit 重定量工具链、`dq8_mul1_kbit_ldg_mma_a`/`exl3_tile_u32` 支持，并重跑 KL。
4. **Attention 收尾**
   - 当前 split=32 已饱和 2 kvhead×32=64 CTA；可对短上下文按 `total_tiles` 动态降 split（减少空 partial/combine 成本），并补 f16 KV split 单测（`test_muse_glimmer` 目前覆盖 int8 M=16 与 f16 M=24/1）。
5. **长上下文/前缀缓存回归**
   - 回归 24K/63K 前缀命中、SWA clamp、int8 KV 页面回收、PHOTON 压缩区 `try_reuse_prefix_slot` 近似映射；监控长上下文 verify 是否保持 ~38ms。
6. **上游 v0.5.12 后续可抄点（仅参考，不合并）**
   - 可评估：`765f1c2` aux_stream 用于 drafter gate/up（先做 graph 多流 A/B，预期 <0.5ms，若负收益放弃）；`27ca964`/`c5187c2` 的 prefill/photon gate 改动仅在 prefill 场景需要时评估；其余 IQ/Q4K prefill 路径不适用于当前 EXL3 模型。
7. **按需项**
   - P2-2 OBLITERATED parser 兼容（`patches/0001-*.patch`/`0002-*.patch`；`muse_glimmer_chat.cpp` 当前要求 `to=`），仅 OBLITERATED 权重需要。

---

## 6. 验证与回归清单（每项改动必须）

1. 构建 + `ctest --test-dir nefon/build-hip-r9700 --output-on-failure -LE model -j1`（基线 42/42）。
2. 吞吐三组：官方 panel（thinking off，t0/t1）、时钟动画（thinking on，6000 token，seed1；报告 reasoning/content 分段吞吐、avg_acc、draft/verify ms）、混合 24 prompt（pooled/median）。改动接受语义/采样时用 `NEFON_DF2_DIAG=1`。
3. KL：对 `=0` 回退开关（如 `NEFON_NO_WMMA_ATTN=1` / `NEFON_NO_EXL3_NT2=1`）报 `mean_KL/max_KL/top-1`。
4. Copy-Context：冷/热切换多 span（含前缀命中 `cached_tokens`）。
5. Live Multi-Turn Tool-Call：`/v1/chat/completions` 合法 JSON + follow-up。
6. 性能改动保持 CUDA/HIP 双后端可编译、有运行时回退开关、Graph 捕获兼容、`arena_.freeze()` 后零分配；server 无 fork/popen/system。

---

## 7. 已排除结论（避免重做）

- 同条件对拍下 radiance 默认 seed 的时钟任务 avg_acc 3.18（62.8 tok/s），并非 8+；其 100–250 tok/s 是峰值/轨迹；不要以单次峰值作为基线。
- 官方 panel 差距不在 step_time（nefon 已不慢于 radiance），t1 接受率差 ~7% 主要来自 radiance coupled+block verification；residual 默认开会让混合 24 prompt 回退，需先解决验证矩阵。
- `NEFON_HIP_SPLITK_*` 默认 640/768 在 64 CU 最优；不要再扫默认值。
- `has_fused_moe_wmma`/`mg_q8in_available` 对 Muse EXL3 无收益；selector 主机端 bilinear walk 非瓶颈（关/开 draft 6.9/6.7ms）。
- 1024 候选 raw draft 宽平面比 selector top-16 差（期望接受 0.207 vs 0.344）；selector top-16 T=1 已最优。
- radiance 已试过且无收益：token-wise vs block 噪声级（在 ours 仍待验证）、减少 draft 数、drafter MLP 3-bit、adaptive draft window/hybrid、`RADIANCE_AQL_CHAIN=1`、过度小算子融合；`verify width 8 vs 16` 同耗时，保持 15 drafts。
