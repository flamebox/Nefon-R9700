// GPU unit test for the Windowed-MTP sliding sink+ring (NEFON_MTP_RING / NEFON_MTP_SINK).
//
// Uses synthetic EXL3 weights (no model directory required) and a small 256-token MTP KV cache
// with sink=64 to exercise real launch_mtp_single_step / launch_mtp_prefill_chunk paths:
//   1. pos < max_tokens: NEFON_MTP_RING=1 is bit-exact (max_abs_diff == 0.0f and KV bytes equal)
//      to NEFON_MTP_RING=0 on the same prefill-chunk + single-step sequence.
//   2. Continuous stepping 0 .. max_tokens*2+37 through prefill chunks and single steps crossing
//      wrap boundaries produces finite, bounded outputs with valid slot-tag mapping and intact sink.
//   3. Speculative rollback + re-draft (including a rejected future slot poisoned with extreme KV)
//      stays deterministic and finite (stale/future physical slots are never attended).
//
// Needs a CUDA/HIP GPU; exit code 0 = all checks passed, 1 = failure.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "arena_allocator.cuh"
#include "host_hugepage_dma.cuh"
#include "hyperfold_config.hpp"
#include "kernel_contract.cuh"
#include "model_weights.cuh"

namespace {

using namespace hf;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what.c_str());
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what.c_str());
    }
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

__global__ void fill_half_pattern_kernel(half* p, size_t n, float amp, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    const float v = (static_cast<float>(h & 0xFFFFu) / 32767.5f - 1.0f) * amp;
    p[i] = __float2half_rn(v);
}

__global__ void fill_f32_pattern_kernel(float* p, size_t n, float base, float amp, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    const float v = (static_cast<float>(h & 0xFFFFu) / 32767.5f - 1.0f) * amp;
    p[i] = base + v;
}

__global__ void fill_u16_pattern_kernel(uint16_t* p, size_t n, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u + salt * 97u + 0x9e3779b9u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15;
    p[i] = static_cast<uint16_t>(h >> 16);
}

struct TestBuffers {
    std::vector<void*> ptrs;

    ~TestBuffers() {
        for (void* p : ptrs) {
            if (p != nullptr) (void)cudaFree(p);
        }
    }

    void* alloc_bytes(size_t bytes, bool zero) {
        void* p = nullptr;
        const size_t n = (bytes == 0) ? 1 : bytes;
        HF_CUDA_CHECK(cudaMalloc(&p, n));
        if (zero && bytes != 0) HF_CUDA_CHECK(cudaMemset(p, 0, bytes));
        ptrs.push_back(p);
        return p;
    }

    template <typename T>
    T* alloc_typed(size_t n, bool zero) {
        return static_cast<T*>(alloc_bytes(n * sizeof(T), zero));
    }

    half* make_half(size_t n, float amp, uint32_t salt) {
        half* p = alloc_typed<half>(n, false);
        fill_half_pattern_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(p, n, amp, salt);
        return p;
    }

    float* make_f32(size_t n, float base, float amp, uint32_t salt) {
        float* p = alloc_typed<float>(n, false);
        fill_f32_pattern_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(p, n, base, amp, salt);
        return p;
    }

    uint16_t* make_u16(size_t n, uint32_t salt) {
        uint16_t* p = alloc_typed<uint16_t>(n, false);
        fill_u16_pattern_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(p, n, salt);
        return p;
    }
};

size_t exl3_trellis_words(int K, int N, int bits) {
    return static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) * static_cast<size_t>(16 * bits);
}

void setup_exl3(TestBuffers& b, Exl3Linear& lin, int K, int N, int bits, uint32_t salt) {
    lin.trellis = b.make_u16(exl3_trellis_words(K, N, bits), salt);
    lin.suh = b.make_half(static_cast<size_t>(K), 0.25f, salt + 1u);
    lin.svh = b.make_half(static_cast<size_t>(N), 0.25f, salt + 2u);
    lin.in_features = K;
    lin.out_features = N;
    lin.bits = bits;
}

GatedResidualWeights make_hc(TestBuffers& b, bool has_inject, uint32_t salt) {
    GatedResidualWeights gr{};
    gr.hc_norm_plus1 = b.make_half(static_cast<size_t>(ModelConfig::HC_FLAT_DIM), 0.05f, salt);
    // M=1 has_inject kernel reads HC_RANK + 4 down rows; allocate the max for both variants.
    gr.down = b.make_half(static_cast<size_t>(ModelConfig::HC_RANK + 4) * ModelConfig::HC_FLAT_DIM, 0.02f, salt + 1u);
    gr.up = b.make_half(static_cast<size_t>(ModelConfig::HC_RANK) * ModelConfig::HC_FLAT_DIM, 0.02f, salt + 2u);
    gr.has_inject = has_inject;
    gr.inject = has_inject ? b.make_half(static_cast<size_t>(ModelConfig::HC_MULT) * ModelConfig::HC_FLAT_DIM, 0.05f, salt + 3u) : nullptr;
    return gr;
}

void setup_synthetic_mtp_weights(Qwen4ModelWeights& w, TestBuffers& b) {
    const int D = ModelConfig::HIDDEN_SIZE;      // 2048
    const int HD = ModelConfig::HC_FLAT_DIM;     // 8192
    const int MID = ModelConfig::MOE_INTERMEDIATE; // 512

    w.mtp.loaded = true;
    w.mtp.pre_fc_norm_hidden_p1 = b.make_f32(static_cast<size_t>(HD), 1.0f, 0.05f, 11u);
    w.mtp.pre_fc_norm_embed_p1 = b.make_f32(static_cast<size_t>(D), 1.0f, 0.05f, 12u);
    setup_exl3(b, w.mtp.fc_hidden, D, D, 4, 13u);
    setup_exl3(b, w.mtp.fc_embedding, D, D, 4, 14u);

    LayerWeights& l0 = w.mtp.layer0;
    l0.is_qsa = true;
    QSAWeights& q = l0.qsa;
    setup_exl3(b, q.q_proj, D, ModelConfig::QSA_Q_OUT_DIM, 6, 21u);
    setup_exl3(b, q.k_proj, D, ModelConfig::QSA_KV_OUT_DIM, 6, 22u);
    setup_exl3(b, q.v_proj, D, ModelConfig::QSA_KV_OUT_DIM, 6, 23u);
    setup_exl3(b, q.o_proj, ModelConfig::QSA_O_IN_DIM, D, 6, 24u);
    setup_exl3(b, q.index_qk_proj, D, ModelConfig::QSA_IDX_OUT_DIM, 6, 25u);
    q.q_norm_p1 = b.make_f32(static_cast<size_t>(ModelConfig::QSA_HEAD_DIM), 1.0f, 0.05f, 26u);
    q.k_norm_p1 = b.make_f32(static_cast<size_t>(ModelConfig::QSA_HEAD_DIM), 1.0f, 0.05f, 27u);
    q.idx_q_norm_p1 = b.make_f32(static_cast<size_t>(ModelConfig::QSA_IDX_HEAD_DIM), 1.0f, 0.05f, 28u);
    q.idx_k_norm_p1 = b.make_f32(static_cast<size_t>(ModelConfig::QSA_IDX_HEAD_DIM), 1.0f, 0.05f, 29u);

    l0.attn_hc = make_hc(b, true, 31u);
    l0.mlp_hc = make_hc(b, true, 41u);
    w.mtp.final_mixer = make_hc(b, false, 51u);

    MoEWeights& moe = l0.moe;
    // Router logits tie -> deterministic top-8 ids 0..7, so only 8 expert slots are needed.
    moe.router_gate = b.alloc_typed<half>(static_cast<size_t>(ModelConfig::NUM_EXPERTS) * D, true);
    moe.shared_expert_gate = b.alloc_typed<half>(static_cast<size_t>(D), true);
    setup_exl3(b, moe.shared_gate, D, MID, 6, 61u);
    setup_exl3(b, moe.shared_up, D, MID, 6, 62u);
    setup_exl3(b, moe.shared_down, MID, D, 6, 63u);

    constexpr int kExperts = 8;
    const size_t expert_stride = MoEWeights::EXPERT_TRELLIS_U16_STRIDE;
    moe.gate_trellis = b.make_u16(expert_stride * kExperts, 71u);
    moe.up_trellis = b.make_u16(expert_stride * kExperts, 72u);
    moe.down_trellis = b.make_u16(expert_stride * kExperts, 73u);
    moe.gate_suh = b.make_half(static_cast<size_t>(kExperts) * D, 0.25f, 74u);
    moe.gate_svh = b.make_half(static_cast<size_t>(kExperts) * MID, 0.25f, 75u);
    moe.up_suh = b.make_half(static_cast<size_t>(kExperts) * D, 0.25f, 76u);
    moe.up_svh = b.make_half(static_cast<size_t>(kExperts) * MID, 0.25f, 77u);
    moe.down_suh = b.make_half(static_cast<size_t>(kExperts) * MID, 0.25f, 78u);
    moe.down_svh = b.make_half(static_cast<size_t>(kExperts) * D, 0.25f, 79u);

    // Keep test lightweight: lm_head writes only 256 logits into the full-vocab output buffer.
    setup_exl3(b, w.lm_head, D, 256, 6, 81u);

    HF_CUDA_CHECK(cudaDeviceSynchronize());
}

std::vector<float> read_f32(const float* d, size_t n) {
    std::vector<float> h(n);
    if (n != 0) HF_CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
}

std::vector<half> read_half(const half* d, size_t n) {
    std::vector<half> h(n);
    if (n != 0) HF_CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(half), cudaMemcpyDeviceToHost));
    return h;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e30f;
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e30f;
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

bool all_finite_bounded(const std::vector<float>& v, float bound) {
    for (float x : v) {
        if (!std::isfinite(x) || std::fabs(x) > bound) return false;
    }
    return true;
}

bool all_half_finite(const std::vector<half>& v) {
    for (half x : v) {
        if (!std::isfinite(static_cast<double>(__half2float(x)))) return false;
    }
    return true;
}

bool check_cache_finite(const QsaPagedKvCache& kv) {
    const int vram_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    return all_half_finite(read_half(kv.k_scale, static_cast<size_t>(kv.max_tokens) * 2 * 8)) &&
           all_half_finite(read_half(kv.v_scale, static_cast<size_t>(kv.max_tokens) * 2 * 8)) &&
           all_half_finite(read_half(kv.idx_pool, static_cast<size_t>(vram_blocks) * 128)) &&
           all_half_finite(read_half(kv.idx_raw, 4 * 128));
}

bool kv_bit_exact(const QsaPagedKvCache& a, const QsaPagedKvCache& b) {
    if (a.max_tokens != b.max_tokens || a.num_pages != b.num_pages) return false;
    const size_t kv_bytes = static_cast<size_t>(a.max_tokens) * 2 * 256;
    const size_t sc_bytes = static_cast<size_t>(a.max_tokens) * 2 * 8 * sizeof(half);
    const int blocks = a.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    const size_t idx_bytes = static_cast<size_t>(blocks) * 128 * sizeof(half);
    const size_t raw_bytes = 4 * 128 * sizeof(half);

    auto cmp = [](const void* pa, const void* pb, size_t bytes) -> bool {
        std::vector<uint8_t> ha(bytes), hb(bytes);
        HF_CUDA_CHECK(cudaMemcpy(ha.data(), pa, bytes, cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(hb.data(), pb, bytes, cudaMemcpyDeviceToHost));
        return std::memcmp(ha.data(), hb.data(), bytes) == 0;
    };
    return cmp(a.k_int8, b.k_int8, kv_bytes) &&
           cmp(a.v_int8, b.v_int8, kv_bytes) &&
           cmp(a.k_scale, b.k_scale, sc_bytes) &&
           cmp(a.v_scale, b.v_scale, sc_bytes) &&
           cmp(a.idx_pool, b.idx_pool, idx_bytes) &&
           cmp(a.idx_raw, b.idx_raw, raw_bytes);
}

int host_ring_phys(int logical, int max_tokens, int sink, int ring_len) {
    if (logical < sink) return logical;
    return sink + (logical - sink) % ring_len;
}
} // namespace

using namespace hf;

int main() {
    try {
        constexpr int kMaxTokensArg = 256;
        constexpr int kSink = 64;
        constexpr int kBoundTokens = kMaxTokensArg * 2 + 37; // last logical position exercised
        constexpr float kOutBound = 1e5f;

        std::printf("== test_mtp_window_ring ==\n");
        Qwen4ModelWeights weights{};
        TestBuffers buffers;
        setup_synthetic_mtp_weights(weights, buffers);

        StaticGpuArena arena;
        arena.init(0, 32ULL << 20);

        QsaPagedKvCache cache_ref{}, cache_ring{};
        set_env("NEFON_MTP_RING", "0");
        init_mtp_kv_cache(cache_ref, arena, kMaxTokensArg);
        set_env("NEFON_MTP_RING", "1");
        set_env("NEFON_MTP_SINK", "64");
        init_mtp_kv_cache(cache_ring, arena, kMaxTokensArg);

        check(cache_ref.max_tokens == kMaxTokensArg && !cache_ref.ring_enabled(),
              "NEFON_MTP_RING=0 keeps linear MTP cache disabled");
        check(cache_ring.max_tokens == kMaxTokensArg && cache_ring.ring_enabled() &&
              cache_ring.ring_sink == kSink && cache_ring.ring_len == kMaxTokensArg - kSink,
              "NEFON_MTP_RING=1 + NEFON_MTP_SINK=64 configures sink/ring inside same max_tokens");

        cudaStream_t stream = nullptr;
        HF_CUDA_CHECK(cudaStreamCreate(&stream));
        cublasHandle_t cublas = nullptr;
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate failed");

        constexpr int kRows = 128; // >= launch_mtp_prefill_chunk's 128-row MAX_SUB
        const size_t stream_row_elems = ModelConfig::HC_FLAT_DIM;
        TestBuffers runtime_bufs;
        float* d_in_streams = runtime_bufs.alloc_typed<float>(static_cast<size_t>(kRows) * stream_row_elems, false);
        fill_f32_pattern_kernel<<<static_cast<unsigned>((static_cast<size_t>(kRows) * stream_row_elems + 255) / 256), 256>>>(
            d_in_streams, static_cast<size_t>(kRows) * stream_row_elems, 0.05f, 0.2f, 91u);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        float* d_out_streams = runtime_bufs.alloc_typed<float>(stream_row_elems, false);
        float* d_out_logits = runtime_bufs.alloc_typed<float>(ModelConfig::VOCAB_SIZE, false);
        void* scratch = runtime_bufs.alloc_bytes(480ULL << 20, false);
        std::vector<int64_t> tokens(128);
        for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<int64_t>(100 + i * 17);
        HostHugePageDma host_dma; // default/uninitialized: mtp drafter null-embed zero fallback

        auto stream_row = [&](int pos) -> const float* {
            return d_in_streams + static_cast<size_t>(pos & 7) * stream_row_elems;
        };
        auto run_single = [&](QsaPagedKvCache& kv, int pos, int token_index, bool capture,
                              std::vector<float>* out_samples) {
            launch_mtp_single_step(
                stream_row(pos), tokens[static_cast<size_t>(token_index) % tokens.size()], pos,
                weights, host_dma, kv, d_out_streams, d_out_logits, scratch, cublas, stream);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (capture) {
                std::vector<float> streams = read_f32(d_out_streams, stream_row_elems);
                out_samples->insert(out_samples->end(), streams.begin(), streams.end());
                // Synthetic lm_head emits 256 logits; keep the full-vocab buffer API-compatible.
                std::vector<float> logits = read_f32(d_out_logits, 256);
                out_samples->insert(out_samples->end(), logits.begin(), logits.end());
            }
        };
        auto run_prefill = [&](QsaPagedKvCache& kv, int pos, int M) {
            launch_mtp_prefill_chunk(
                d_in_streams, tokens.data(), M, pos,
                weights, host_dma, kv, scratch, cublas, stream);
            kv.seq_len = pos + M;
        };

        // ---- 1. Pre-wrap bit-exact parity (pos < max_tokens) -----------------------
        std::printf("-- 1. pre-wrap bit-exact parity ring=1 vs ring=0 --\n");
        auto run_parity = [&](QsaPagedKvCache& kv) -> std::vector<float> {
            std::vector<float> samples;
            run_prefill(kv, 0, 96);
            run_prefill(kv, 96, 96);
            run_prefill(kv, 192, 56);
            for (int pos = 248; pos < kMaxTokensArg; ++pos) {
                run_single(kv, pos, pos, true, &samples);
                kv.seq_len = pos + 1;
            }
            return samples;
        };
        const std::vector<float> ref_samples = run_parity(cache_ref);
        const std::vector<float> ring_samples = run_parity(cache_ring);
        const float parity_diff = max_abs_diff(ref_samples, ring_samples);
        check(parity_diff == 0.0f,
              "pre-wrap single-step outputs max_abs_diff=" + std::to_string(parity_diff) + " (expect 0.0)");
        check(kv_bit_exact(cache_ref, cache_ring),
              "pre-wrap full MTP KV/indexer bytes are identical (ring=1 == ring=0)");

        // ---- 2. Continuous wrap-around stepping to max_tokens*2+37 ----------------
        std::printf("-- 2. continuous wrap-around stepping 0..%d --\n", kBoundTokens);
        cache_ring.reset();
        cache_ring.reset_ring(stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        int pos = 0;
        bool wrap_outputs_ok = true;
        auto do_prefill_segment = [&](int M) {
            run_prefill(cache_ring, pos, M);
            HF_CUDA_CHECK(cudaGetLastError());
            if (!check_cache_finite(cache_ring)) wrap_outputs_ok = false;
            pos += M;
        };
        auto do_single_segment = [&](int count) {
            for (int i = 0; i < count; ++i) {
                std::vector<float> samples;
                run_single(cache_ring, pos, pos, true, &samples);
                if (!all_finite_bounded(samples, kOutBound)) wrap_outputs_ok = false;
                if (!check_cache_finite(cache_ring)) wrap_outputs_ok = false;
                cache_ring.seq_len = pos + 1;
                ++pos;
            }
        };
        do_prefill_segment(64);   // 0..63
        do_prefill_segment(128);  // 64..191
        do_single_segment(1);     // 192
        do_prefill_segment(70);   // 193..262 (prefill chunk crosses max_tokens=256)
        do_single_segment(12);    // 263..274
        do_prefill_segment(100);  // 275..374
        do_single_segment(16);    // 375..390
        do_prefill_segment(122);  // 391..512 (crosses 2*max_tokens boundary)
        do_single_segment(18);    // 513..530
        do_prefill_segment(19);   // 531..549
        check(pos == kBoundTokens + 1,
              "stepped continuously through pos 0.." + std::to_string(kBoundTokens));
        check(wrap_outputs_ok, "wrap-around outputs and KV/indexer halves are finite and bounded");

        // Slot-tag invariant: sink slots unchanged, every tag maps back to its physical slot.
        std::vector<int32_t> tags(kMaxTokensArg);
        HF_CUDA_CHECK(cudaMemcpy(tags.data(), cache_ring.slot_logical_pos,
                                 static_cast<size_t>(kMaxTokensArg) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        bool tags_ok = true;
        bool sink_ok = true;
        for (int p = 0; p < kMaxTokensArg; ++p) {
            const int t = tags[p];
            if (t < -1 || t > pos - 1) tags_ok = false;
            if (p < kSink) {
                if (t != p) sink_ok = false;
            } else if (t >= 0) {
                if (host_ring_phys(t, kMaxTokensArg, kSink, kMaxTokensArg - kSink) != p) tags_ok = false;
            }
        }
        check(tags_ok, "all physical slot tags are in range and map bijectively to their slot");
        check(sink_ok, "sink slots [0..63] retain tags 0..63 after wrap-around");

        // ---- 3. Speculative rollback + re-draft -----------------------------------
        std::printf("-- 3. rollback + re-draft with rejected future-slot poisoning --\n");
        cache_ring.reset();
        cache_ring.reset_ring(stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        run_prefill(cache_ring, 0, 128);
        run_prefill(cache_ring, 128, 128); // seq_len 256 (pre-wrap full)
        run_prefill(cache_ring, 256, 2);   // seq_len 258 -> ring_mode latched across max_tokens boundary
        const int base = 258;              // base & 3 == 2 exercises tail slot cycling
        const size_t tail_bytes = 4 * 128 * sizeof(half);
        HF_CUDA_CHECK(cudaMemcpyAsync(cache_ring.idx_raw_saved, cache_ring.idx_raw,
                                      tail_bytes, cudaMemcpyDeviceToDevice, stream));
        // Draft 3 positions (base accepted pending + 2 rejected drafts).
        run_single(cache_ring, base + 0, base + 0, false, nullptr);
        run_single(cache_ring, base + 1, base + 1, false, nullptr);
        run_single(cache_ring, base + 2, base + 2, false, nullptr);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        auto restore_tail_prefix = [&]() {
            // Same accepted-prefix rule as engine decode_step_speculative_mtp.
            const int keep_slots = base & 3;
            for (int s = 0; s < keep_slots; ++s) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    cache_ring.idx_raw + static_cast<size_t>(s) * 128,
                    cache_ring.idx_raw_saved + static_cast<size_t>(s) * 128,
                    128 * sizeof(half), cudaMemcpyDeviceToDevice, stream));
            }
        };
        auto redraft_capture = [&](std::vector<float>& out) {
            restore_tail_prefix();
            cache_ring.seq_len = base + 1;
            run_single(cache_ring, base + 1, base + 1, true, &out);
        };

        std::vector<float> out_a, out_b;
        redraft_capture(out_a);

        // Poison the rejected future physical slot (logical base+2) with extreme KV keys/scales;
        // query at abs_pos=base+1 must mask it via its future slot tag in ring mode.
        const int poison_slot = host_ring_phys(base + 2, kMaxTokensArg, kSink, kMaxTokensArg - kSink);
        {
            std::vector<int8_t> k_ext(static_cast<size_t>(2) * 256, 127);
            std::vector<half> k_sc(static_cast<size_t>(2) * 8, __float2half(60000.0f));
            HF_CUDA_CHECK(cudaMemcpy(cache_ring.k_int8 + static_cast<size_t>(poison_slot) * 2 * 256,
                                     k_ext.data(), k_ext.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(cache_ring.k_scale + static_cast<size_t>(poison_slot) * 2 * 8,
                                     k_sc.data(), k_sc.size() * sizeof(half), cudaMemcpyHostToDevice));
        }
        redraft_capture(out_b);
        const float redraft_diff = max_abs_diff(out_a, out_b);
        check(redraft_diff == 0.0f,
              "re-draft is bit-identical after rollback (max_abs_diff=" + std::to_string(redraft_diff) + ")");
        check(all_finite_bounded(out_b, kOutBound),
              "re-draft output finite/bounded with poisoned future slot masked");

        bool post_rollback_ok = true;
        for (int p = base + 2; p <= base + 12; ++p) {
            std::vector<float> samples;
            run_single(cache_ring, p, p, true, &samples);
            if (!all_finite_bounded(samples, kOutBound)) post_rollback_ok = false;
            cache_ring.seq_len = p + 1;
        }
        check(post_rollback_ok && check_cache_finite(cache_ring),
              "post-rollback re-draft continues cleanly over overwritten rejected positions");

        (void)cublasDestroy(cublas);
        (void)cudaStreamDestroy(stream);
        std::printf("%s: pass=%d fail=%d\n", g_fail == 0 ? "ALL MTP WINDOW RING TESTS PASSED" : "MTP WINDOW RING TESTS FAILED",
                    g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("[FAIL] exception: %s\n", e.what());
        return 1;
    }
}
