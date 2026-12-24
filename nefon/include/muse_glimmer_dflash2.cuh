#pragma once

#include "arena_allocator.cuh"
#include "gguf_loader.hpp"
#include "muse_glimmer_engine.hpp"

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <string>
#include <vector>

namespace hf {
namespace muse_glimmer {

// 5-layer 2.8B DFlash-2 block-diffusion speculative drafter for Muse-Glimmer-1.5-30B
// (loads dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf).
class MuseGlimmerDFlash2 {
public:
    MuseGlimmerDFlash2() = default;
    ~MuseGlimmerDFlash2();

    MuseGlimmerDFlash2(const MuseGlimmerDFlash2&) = delete;
    MuseGlimmerDFlash2& operator=(const MuseGlimmerDFlash2&) = delete;

    void init(const std::string& gguf_path, MuseGlimmerEngine& target_engine);
    void release();
    void reset();
    void save_checkpoint(int pos);
    bool restore_checkpoint(int pos);

    // Update DFlash2's context KV cache with `M_acc` newly accepted tokens whose
    // 5-layer target taps `[5, taps_stride, H]` reside in `d_taps_buf_` (from verify_block).
    void accept_context(int past_len, int M_acc, const float* d_taps, int taps_stride = -1);

    // Draft `block_size_ - 1` (15) tokens after `anchor_tok` at `past_len`.
    // Writes `[anchor_tok, d1, ..., d15]` into `out_block` (`block_size_` elements).
    // If `mtp1_override >= 0`, `out_block[1]` is overridden with `mtp1_override`.
    //
    // Optional draft-distribution export (speculative-sampling contract, see
    // spec_residual.hpp): when `out_dq_ids`/`out_dq_scores` are non-null,
    // writes the per-row top-16 candidate ids and scores (selector score =
    // unary-scaled logit + bilinear dot, or raw draft logits on the
    // non-selector EXL3 path) for rows 0..B-2. When `sample_drafts` is true
    // (requires `rng_state`), each row's token is DRAWN from
    // softmax(scores, T=1) instead of taking the argmax, so the exported
    // scores define the proposal distribution Q used by the residual
    // acceptance test. Default (argmax) behavior is unchanged.
    //
    // Extended-plane export: when `out_all_ids`/`out_all_scores` are non-null,
    // writes the full raw draft candidate plane `(B-1) * 1024` entries (64
    // vocab-slice top-16 blocks from the draft lm_head, scaled to the same
    // logit units as the target's candidate logits). Used as a wider Q
    // support when kDraftPlaneWide is enabled.
    static constexpr int kDraftBlk = 64;
    static constexpr int kDraftPerBlk = 16;
    static constexpr int kDraftWide = kDraftBlk * kDraftPerBlk;

    void draft_block(int64_t anchor_tok, int past_len, int64_t* out_block, int64_t mtp1_override = -1, int64_t* out_top2_01 = nullptr,
                     int32_t* out_dq_ids = nullptr, float* out_dq_scores = nullptr,
                     bool sample_drafts = false, uint64_t* rng_state = nullptr,
                     int32_t* out_all_ids = nullptr, float* out_all_scores = nullptr);

    // True when the draft distribution can be exported (selector path or
    // EXL3 top-16 candidate kernel). The residual acceptance path must not
    // be enabled when this is false.
    bool draft_probs_supported() const { return selector_ready_ || (target_ != nullptr && target_->is_exl3()); }

    bool is_initialized() const { return initialized_; }
    int block_size() const { return block_size_; }
    float* taps_buffer() const { return d_taps_buf_; }
    size_t vram_bytes() const { return arena_.capacity(); }

private:
    struct QuantWeight {
        void* ptr     = nullptr;
        uint32_t type = 0;
        int rows      = 0;
        int cols      = 0;
        bool is_q4k_t16 = false;
        bool is_q4k_t16_kmaj = false;
    };

    struct LayerWeights {
        float* attn_norm      = nullptr;
        float* ffn_norm       = nullptr;
        float* q_norm         = nullptr;
        float* k_norm         = nullptr;
        float* attn_conv_base = nullptr; // [4, H]
        float* ffn_conv_base  = nullptr; // [4, H]
        QuantWeight attn_conv_proj;
        QuantWeight ffn_conv_proj;
        QuantWeight wq, wk, wv, wo;
        QuantWeight ffn_gate, ffn_up, ffn_down;
        __half* k_cache = nullptr;       // [RING_CAP, HKV, D]
        __half* v_cache = nullptr;       // [RING_CAP, HKV, D]
    };

    QuantWeight upload_tensor(const std::string& name, int rows, int cols);
    float* upload_f32(const std::string& name, size_t expected_elems);
    void linear(const QuantWeight& w, const float* x, float* y, int M, cudaStream_t stream);

    GgufLoader gguf_;
    StaticGpuArena arena_;
    MuseGlimmerEngine* target_ = nullptr;
    bool initialized_ = false;

    int num_layers_  = 5;
    int block_size_  = 16;
    int hidden_size_ = 6656;
    int ff_size_     = 19968;
    int n_q_heads_   = 32;
    int n_kv_heads_  = 8;
    int head_dim_    = 128;
    int conv_group_  = 16;
    int swa_window_  = 2048;
    int ring_cap_    = 2080;
    float rope_theta_ = 500000.0f;
    float rms_eps_    = 1e-5f;
    int64_t mask_id_  = 201818;
    int ctx_pos_      = 0;
    struct Df2Checkpoint {
        int pos = 0;
        std::vector<uint8_t> buf;
    };
    static constexpr int kMaxDf2Checkpoints = 4;
    std::vector<Df2Checkpoint> ckpts_;

    QuantWeight w_fc_;
    float* w_enc_norm_ = nullptr;
    float* w_out_norm_ = nullptr;
    std::vector<LayerWeights> layers_;

    float* d_taps_buf_   = nullptr; // [5, 16, H]
    float* d_taps_cat_   = nullptr; // [16, 5*H]
    float* d_ctx_x_      = nullptr; // [16, H]
    float* d_mask_embd_  = nullptr; // [H]
    int32_t* d_tok_      = nullptr; // [16]
    int32_t* d_past_len_ = nullptr; // [1]
    cudaGraphExec_t draft_graph_ = nullptr;
    float* d_x_          = nullptr; // [16, H]
    float* d_x_norm_     = nullptr; // [16, H]
    float* d_dyn_        = nullptr; // [16, 1664]
    float* d_conv_       = nullptr; // [16, H]
    float* d_q_          = nullptr; // [16, 4096]
    float* d_k_          = nullptr; // [16, 1024]
    float* d_v_          = nullptr; // [16, 1024]
    float* d_attn_out_   = nullptr; // [16, 4096]
    float* d_attn_partial_ = nullptr; // [16, 32, 4, 130] split-K=4 partial buffer
    float* d_res_        = nullptr; // [16, H]
    float* d_ffn_gate_   = nullptr; // [16, 19968]
    float* d_ffn_up_     = nullptr; // [16, 19968]
    float* d_logits_     = nullptr; // [15, vocab_size]
    int32_t* d_argmax_   = nullptr; // [15]
    int32_t* d_top2_     = nullptr; // [4] (row0_top1, row0_top2, row1_top1, row1_top2)
    int8_t* d_x_i8_      = nullptr; // [16, max(H, QD, FF)]
    int8_t* d_y_i8_      = nullptr; // [16, FF]
    float* d_x_scale_    = nullptr; // [16, max(H, QD, FF)/32]
    float* d_x_sum_      = nullptr; // [16, max(H, QD, FF)/32]
    float* d_y_scale_    = nullptr; // [16, FF/32]
    float* d_y_sum_      = nullptr; // [16, FF/32]
    float* d_proj_partials_ = nullptr; // gfx12 Q4_K WMMA split-K partials
    __half* d_x_f16_        = nullptr; // gfx12 Q4_K WMMA FP16 activation scratch

    // DFlash-2 candidate selector (bilinear lattice walk over top-16 candidates)
    QuantWeight sel_hidden_;
    const uint16_t* h_sel_pred_ = nullptr; // [vocab, 256] BF16 mmap rows
    const uint16_t* h_sel_succ_ = nullptr; // [vocab, 256] BF16 mmap rows
    int sel_rank_ = 256;
    int sel_top_k_ = 16;
    int sel_vocab_ = 0;
    bool selector_ready_ = false;
    float* d_sel_h_ = nullptr;             // [B-1, 256]
    int32_t* d_cand_ids_ = nullptr;        // [B-1, 16]
    float* d_cand_vals_ = nullptr;         // [B-1, 16]
    int32_t* d_topk_blk_ids_ = nullptr;    // [B-1, 64, 16]
    float* d_topk_blk_vals_ = nullptr;     // [B-1, 64, 16]

    size_t w_bf16_elems_     = 0;
    size_t x_bf16_elems_     = 0;
    __nv_bfloat16* d_x_bf16_ = nullptr;
    __nv_bfloat16* d_y_bf16_ = nullptr;
    __nv_bfloat16* d_w_bf16_ = nullptr;
};

} // namespace muse_glimmer
} // namespace hf
