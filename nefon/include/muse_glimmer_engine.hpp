#pragma once

#include "arena_allocator.cuh"
#include "gguf_loader.hpp"
#include "kvarn_kv.cuh"
#include "model_weights.cuh"
#include "muse_glimmer_config.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <functional>
#include <string>
#include <vector>

namespace hf {
namespace muse_glimmer {

struct MuseGlimmerInitOptions {
    int device_id          = 0;
    int max_seq_len        = 32768;
    int prefill_chunk      = 1024;
    bool enable_photon     = false;
    bool enable_photon_dsa = false;
    int photon_compress    = 0; // 0 = auto (4 for <16K, 8 for >=16K)
    int photon_min_tokens  = 4096;
    int photon_head_tokens = 512;
    int photon_tail_tokens = 512;
    bool kv_int8           = false;
    hf::kvarn::KVarNMode kvarn_mode = hf::kvarn::KVarNMode::OFF;
    int max_batch_slots    = 1;
    size_t reserve_vram_mib = 256;
    size_t prefix_ring_bytes = 0;
    std::string prefix_spill_dir;
    size_t prefix_spill_bytes = 0;
    std::string lora_dir;
    float lora_scale       = 1.0f;
};

// Standalone GPU-resident inference engine for Muse-Glimmer-1.5-30B-GGUF
// (general.architecture = "muse-glimmer": 52 layers, 3:1 SWA-2048 + RoPE / Global NoPE,
// gated attention, per-head Q/K RMSNorm, pre+post RMSNorm, SwiGLU, logit_scale + softcapping).
class MuseGlimmerEngine {
public:
    MuseGlimmerEngine() = default;
    ~MuseGlimmerEngine();

    MuseGlimmerEngine(const MuseGlimmerEngine&) = delete;
    MuseGlimmerEngine& operator=(const MuseGlimmerEngine&) = delete;

    void init(const std::string& model_path, const MuseGlimmerInitOptions& opt = {});
    void release();
    void reset();

    void set_cancel_check(std::function<bool()> fn) { cancel_check_ = std::move(fn); }

    // Rewind or reuse prefix of `history_ids_` up to `new_pos`.
    // Returns true if prefix up to `new_pos` was safely preserved without reset.
    bool try_reuse_prefix(int new_pos);
    void save_prefill_checkpoint();

    // O(1) lossless rewind within the 16-token speculative slack window.
    void rewind_to(int new_pos);

    // Prefill `num_tokens` starting at `cur_pos_`.
    // If `h_logits_out != nullptr`, writes the final token's vocab_size FP32 logits to host.
    // Returns greedy argmax token ID of the final token.
    int32_t prefill(const int64_t* h_tokens, int num_tokens, float* h_logits_out = nullptr);

    // Prefill with 5-layer tap callback per chunk (for DFlash-2 context KV population).
    int32_t prefill_with_taps(
        const int64_t* h_tokens,
        int num_tokens,
        float* d_taps_buf,
        const std::function<void(int past_len, int chunk_len, const float* d_taps)>& on_chunk,
        float* h_logits_out = nullptr);

    // Single-token decode at `cur_pos_`.
    int32_t decode_step(int64_t token_id, float* h_logits_out = nullptr);

    // Speculative verification of `B` tokens (`B <= 32`):
    // Runs one M=B forward pass, writes `B * vocab_size` FP32 logits to `h_logits_all` (if non-null)
    // and/or `B` greedy argmaxes to `h_argmax_all`, and writes 5-layer hidden taps `[5, B, H]` to `d_taps_out`.
    void verify_block(
        const int64_t* h_tokens,
        int B,
        int32_t* h_argmax_all,
        float* h_logits_all,
        float* d_taps_out);

    // Graphed verify_block returning exact Top-64 (id, logit) candidates per row (~8 KB D2H).
    void verify_block_topk64(
        const int64_t* h_tokens,
        int B,
        int32_t* h_argmax_all,
        int32_t* h_topk_ids,
        float* h_topk_vals,
        float* d_taps_out = nullptr);

    // 3-branch speculative tree verification support (B=16).
    void set_tree_mode(bool enabled);
    bool tree_mode() const { return tree_mode_; }
    void commit_tree_slots(
        int base_pos, const int* slots, int k_acc,
        const int64_t* accepted_tokens, float* d_taps, int taps_stride);

    // Multi-slot continuous-batching API (`max_batch_slots_ > 1`).
    int max_batch_slots() const { return max_batch_slots_; }
    int slot_pos(int slot) const { return (slot >= 0 && slot < max_batch_slots_) ? slot_pos_[size_t(slot)] : 0; }
    int num_global_pages() const { return num_global_pages_; }
    int free_global_pages() const { return static_cast<int>(free_global_pages_.size()); }
    int total_kv_capacity_tokens() const;
    int estimate_prefill_kv_tokens(int num_tokens) const;
    bool can_allocate_tokens(int total_tokens) const;
    void reset_slot(int slot);
    int32_t prefill_slot(int slot, const int64_t* h_tokens, int num_tokens, float* h_logits_out = nullptr);
    void batched_decode_step(
        const int* h_slots,
        const int64_t* h_tokens,
        int B,
        int32_t* h_argmax_out,
        float* h_logits_out = nullptr);

    const void* embed_ptr() const { return w_embd_.ptr; }
    const float* out_norm_ptr() const { return w_out_norm_; }
    const float* hidden_buffer() const { return d_x_; }
    uint32_t embed_type() const { return w_embd_.type; }
    bool embed_is_q4k_t16() const { return w_embd_.is_q4k_t16; }
    bool embed_is_q4k_t16_kmaj() const { return w_embd_.is_q4k_t16_kmaj; }
    const void* output_ptr() const { return w_output_.ptr; }
    uint32_t output_type() const { return w_output_.type; }
    bool output_is_q4k_t16() const { return w_output_.is_q4k_t16; }
    bool output_is_q4k_t16_kmaj() const { return w_output_.is_q4k_t16_kmaj; }
    cudaStream_t stream() const { return stream_; }
    cublasHandle_t cublas() const { return cublas_; }

    bool is_initialized() const { return initialized_; }
    bool is_exl3() const { return is_exl3_; }
    bool use_kvarn_global() const { return use_kvarn_global_; }
    int logits_stride() const { return (w_output_.rows > cfg_.vocab_size) ? w_output_.rows : cfg_.vocab_size; }
    void output_exl3_logits_to(const float* d_x_norm, float* d_logits_out, int B, cudaStream_t stream = nullptr);
    void output_exl3_logits_f16_to(const float* d_x_norm, __half* d_logits_out, int B, cudaStream_t stream = nullptr);
    const MuseGlimmerConfig& config() const { return cfg_; }
    const GgufLoader& gguf() const { return gguf_; }
    int device_id() const { return device_id_; }
    int cur_pos() const { return cur_pos_; }
    int max_seq_len() const { return max_seq_len_; }
    bool photon_enabled() const { return enable_photon_; }
    bool kv_cache_int8() const { return kv_int8_; }
    hf::kvarn::KVarNMode kvarn_mode() const { return kvarn_mode_; }
    int last_prefill_compressed_from() const { return last_prefill_compressed_from_; }
    int swa_ckpt_raw_pos() const { return swa_ckpt_raw_pos_; }
    int lora_rank() const { return lora_rank_; }
    int photon_min_tokens() const { return photon_min_tokens_; }
    bool try_reuse_prefix_slot(int slot, int new_pos);
    bool save_session(const std::string& path) const;
    bool load_session(const std::string& path);
    const std::vector<int64_t>& history_ids() const { return history_ids_; }
    const std::vector<int64_t>& slot_history(int slot) const { return slot_history_[size_t(slot)]; }
    size_t vram_bytes() const { return arena_.capacity(); }

private:
    struct QuantWeight {
        void* ptr     = nullptr;
        uint32_t type = 0;
        int rows      = 0;
        int cols      = 0;
        Exl3Linear exl3{};
        bool is_exl3  = false;
        bool is_q4k_t16 = false;
        bool is_q4k_t16_kmaj = false;
    };

    struct LoraProj {
        float* A    = nullptr; // [rank, in_dim]
        float* B    = nullptr; // [out_dim, rank]
        int rank    = 0;
        float scale = 0.0f;
    };

    struct LayerWeights {
        bool is_swa   = true;
        int cache_ord = 0;

        float* attn_norm      = nullptr;
        float* post_attn_norm = nullptr;
        float* ffn_norm       = nullptr;
        float* post_ffw_norm  = nullptr;
        float* q_norm         = nullptr;
        float* k_norm         = nullptr;

        QuantWeight wq, wk, wv, wgate, wo;
        QuantWeight ffn_gate, ffn_up, ffn_down;
        LoraProj lora_q, lora_k, lora_v, lora_o, lora_gate, lora_up, lora_down;
    };

    QuantWeight upload_tensor(const std::string& name, int rows, int cols);
    float* upload_f32_required(const std::string& name, size_t expected_elems);
    void linear_f32(const QuantWeight& w, const float* d_x, float* d_y, int M);
    void linear_bf16_in(const QuantWeight& w, const __nv_bfloat16* d_x_bf16, float* d_y, int M);
    void output_logits_f32(const float* d_x_norm, int B);
    void ensure_slot_pages(int slot_id, int needed_tokens);
    void run_layer_range(int l_begin, int l_end, int M, int past_len);
    void forward_layer_impl(int l, int M, int past_len, int slot_id, bool is_batched,
                            const int32_t* d_past_len, bool allow_splitk, bool ensure_pages,
                            bool do_prof = false,
                            cudaEvent_t ev0 = nullptr, cudaEvent_t ev1 = nullptr,
                            cudaEvent_t ev2 = nullptr, cudaEvent_t ev3 = nullptr,
                            cudaEvent_t ev4 = nullptr, cudaEvent_t ev5 = nullptr,
                            double* prof_qkv = nullptr, double* prof_attn = nullptr,
                            double* prof_wo = nullptr, double* prof_ffn_gu = nullptr,
                            double* prof_ffn_dn = nullptr);
    int32_t forward_chunk(const int64_t* h_tokens, int M, bool compute_logits, float* h_logits_out,
                          float* d_taps_out = nullptr, const int* tap_layers = nullptr, int num_taps = 0,
                          int slot_id = 0, const int* batch_slots = nullptr,
                          const int32_t* d_past_len = nullptr);
    void forward_photon_chunk(const int64_t* h_tokens, int M_out, int C, int slot_id = 0);

    GgufLoader gguf_;
    MuseGlimmerConfig cfg_;
    StaticGpuArena arena_;
    cudaStream_t stream_  = nullptr;
    cublasHandle_t cublas_ = nullptr;
    int device_id_        = 0;
    bool initialized_     = false;
    bool is_exl3_         = false;
    bool rope_neox_       = true;
    bool kv_int8_         = false;
    bool use_kvarn_global_ = false;
    int last_prefill_compressed_from_ = -1;
    hf::kvarn::KVarNMode kvarn_mode_ = hf::kvarn::KVarNMode::OFF;
    hf::kvarn::KVarNTileLayout kvarn_layout_{};

    QuantWeight w_embd_;
    QuantWeight w_output_;
    float* w_out_norm_ = nullptr;
    std::vector<LayerWeights> layers_;

    int max_seq_len_ = 32768;
    int max_chunk_   = 256;
    int swa_cap_     = 2048;
    int max_batch_slots_ = 1;
    int num_global_pages_ = 0;
    int max_pages_per_slot_ = 0;
    std::vector<int> slot_pos_;
    std::vector<std::vector<int64_t>> slot_history_;
    std::vector<int32_t> free_global_pages_;
    std::vector<std::vector<int32_t>> slot_page_tables_;
    int32_t* d_global_page_table_ = nullptr;
    int32_t* d_batch_slots_ = nullptr;
    int32_t* d_batch_pos_   = nullptr;

    // KV caches: SWA layers use a ring of `swa_cap_`, global layers use `max_seq_len_`.
    __half* d_swa_k_cache_       = nullptr;
    __half* d_swa_v_cache_       = nullptr;
    __half* d_global_k_cache_    = nullptr;
    __half* d_global_v_cache_    = nullptr;
    int8_t* d_swa_k_cache_i8_    = nullptr;
    int8_t* d_swa_v_cache_i8_    = nullptr;
    int8_t* d_global_k_cache_i8_ = nullptr;
    int8_t* d_global_v_cache_i8_ = nullptr;
    float* d_swa_k_scale_        = nullptr;
    float* d_swa_v_scale_        = nullptr;
    float* d_global_k_scale_     = nullptr;
    float* d_global_v_scale_     = nullptr;

    uint8_t* d_global_kvarn_tiles_ = nullptr;
    __half* d_global_kvarn_tail_k_ = nullptr;
    __half* d_global_kvarn_tail_v_ = nullptr;
    __half* d_kvarn_kv_f16_        = nullptr;
    float* d_kvarn_rot_scratch_    = nullptr;

    // Scratch buffers
    void verify_block_impl(
        const int64_t* h_tokens,
        int B,
        int32_t* h_argmax_all,
        float* h_logits_all,
        int32_t* h_topk_ids,
        float* h_topk_vals,
        float* d_taps_out);

    int32_t* d_tok_ids_     = nullptr;
    int32_t* d_argmax_      = nullptr;
    int32_t* d_topk_ids_    = nullptr;
    float* d_topk_vals_     = nullptr;
    int32_t* d_cur_pos_     = nullptr;
    uint32_t* d_tree_mask_  = nullptr;
    int32_t* d_tree_depth_  = nullptr;
    int32_t* d_tree_slots_  = nullptr;
    float* d_attn_partial_  = nullptr;
    float* d_x_             = nullptr;
    float* d_x_norm_      = nullptr;
    float* d_res_         = nullptr;
    float* d_q_           = nullptr;
    float* d_gate_        = nullptr;
    float* d_attn_out_    = nullptr;
    float* d_k_           = nullptr;
    float* d_v_           = nullptr;
    float* d_ffn_gate_    = nullptr;
    float* d_ffn_up_      = nullptr;
    float* d_logits_      = nullptr;

    size_t w_bf16_elems_        = 0;
    __nv_bfloat16* d_x_bf16_    = nullptr;
    __nv_bfloat16* d_y_bf16_    = nullptr;
    __nv_bfloat16* d_w_bf16_    = nullptr;
    __half* d_exl3_x_f16_       = nullptr;
    void*   d_exl3_scratch_     = nullptr;
    int8_t* d_x_i8_             = nullptr;
    int8_t* d_y_i8_             = nullptr;
    float* d_x_scale_           = nullptr;
    float* d_x_sum_             = nullptr;
    float* d_y_scale_           = nullptr;
    float* d_y_sum_             = nullptr;
    int lora_rank_              = 0;
    float* d_lora_tmp_          = nullptr;

    int cur_pos_ = 0;
    bool suppress_history_ = false;
    std::vector<int64_t> history_ids_;
    struct SwaCheckpoint {
        int pos = 0;
        int raw_pos = 0;
        std::vector<uint8_t> buf;
    };
    static constexpr int kMaxSwaCheckpoints = 4;
    std::vector<SwaCheckpoint> swa_ckpts_;
    int swa_ckpt_pos_ = 0;
    int swa_ckpt_raw_pos_ = 0;
    std::vector<uint8_t> swa_ckpt_buf_;
    void swa_slot0_copy(bool to_host, std::vector<uint8_t>& buf);
    std::function<bool()> cancel_check_;

    bool use_m1_graph_ = true;
    cudaGraphExec_t m1_graph_argmax_ = nullptr;
    cudaGraphExec_t m1_graph_logits_ = nullptr;
    cudaGraphExec_t verify_graph_      = nullptr;
    cudaGraphExec_t verify_topk_graph_ = nullptr;
    float* verify_graph_taps_          = nullptr;
    int verify_graph_b_                = 0;
    float* verify_topk_taps_           = nullptr;
    int verify_topk_b_                 = 0;
    cudaGraphExec_t verify_tree_graph_      = nullptr;
    cudaGraphExec_t verify_topk_tree_graph_ = nullptr;
    float* verify_tree_graph_taps_          = nullptr;
    int verify_tree_graph_b_                = 0;
    float* verify_topk_tree_taps_           = nullptr;
    int verify_topk_tree_b_                 = 0;
    bool tree_mode_                         = false;
    bool verify_tree_active_                = false;
    bool tree_tables_uploaded_              = false;
    cudaGraphExec_t batched_graphs_[17] = {};

    bool enable_photon_     = false;
    bool enable_photon_dsa_ = false;
    int photon_compress_    = 0;
    int photon_min_tokens_  = 4096;
    int photon_head_tokens_ = 512;
    int photon_tail_tokens_ = 512;
    std::vector<int> slot_photon_l02_pos_;
};

} // namespace muse_glimmer
} // namespace hf
