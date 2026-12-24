#include "muse_glimmer_dflash2.cuh"
#include "spec_residual.hpp"
#include "ggml_quants.cuh"
#include "muse_glimmer_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace hf {
namespace muse_glimmer {

namespace {

// See mg_q8in_available(): q8_in kernels are compiled only on CUDA and HIP/gfx11.
inline bool df2_q8in_available() {
#if defined(__HIP_PLATFORM_AMD__) && !defined(NEFON_HIP_WMMA_GFX11)
    return false;
#else
    return true;
#endif
}

// gfx12 Q4_K block-major repack + FP16-WMMA fast path (RDNA4).
inline bool df2_gfx12_q4k_enabled() {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX12)
    const char* s = std::getenv("NEFON_NO_DF2_GFX12_Q4K");
    return !(s && s[0] == '1');
#else
    return false;
#endif
}

inline float host_bf16_bits_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// Gather [5, taps_stride, H] -> [M, 5*H]
__global__ __launch_bounds__(256)
void mg_df2_gather_taps_kernel(
    const float* __restrict__ taps,
    float* __restrict__ out,
    int M, int taps_stride, int H)
{
    const int m = int(blockIdx.x);
    if (m >= M) return;
    float* dst = out + size_t(m) * size_t(5 * H);
    for (int t = 0; t < 5; ++t) {
        const float* src = taps + (size_t(t) * size_t(taps_stride) + size_t(m)) * size_t(H);
        for (int d = int(threadIdx.x); d < H; d += 256) {
            dst[size_t(t) * size_t(H) + size_t(d)] = src[d];
        }
    }
}

// Fill x[0] = anchor_embd (already scaled by sqrt(H)), x[1..B-1] = mask_embd
__global__ __launch_bounds__(256)
void mg_df2_init_block_x_kernel(
    const float* __restrict__ anchor_embd,
    const float* __restrict__ mask_embd,
    float* __restrict__ x,
    int B, int H)
{
    const int b = int(blockIdx.x);
    if (b >= B) return;
    const float* src = (b == 0) ? anchor_embd : mask_embd;
    float* dst = x + size_t(b) * size_t(H);
    for (int d = int(threadIdx.x); d < H; d += 256) {
        dst[d] = src[d];
    }
}

// 2-tap group-16 dynamic causal pre-conv over B rows
__global__ __launch_bounds__(256)
void mg_df2_conv_pre_kernel(
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base, // [4, H]
    float* __restrict__ out,
    int B, int H, int group_size)
{
    const int r = int(blockIdx.x);
    if (r >= B) return;
    const int groups = H / group_size;
    const int dyn_dim = 4 * groups;
    const float* dr = dyn + size_t(r) * size_t(dyn_dim);
    const float* zr = z + size_t(r) * size_t(H);
    float* yr = out + size_t(r) * size_t(H);
    for (int c = int(threadIdx.x); c < H; c += 256) {
        const int g = c / group_size;
        float acc = (base[c] + dr[g]) * zr[c];
        if (r > 0) acc += (base[H + c] + dr[groups + g]) * zr[c - H];
        yr[c] = acc;
    }
}

// 2-tap group-16 dynamic causal post-conv + residual add into x[B, H]
__global__ __launch_bounds__(256)
void mg_df2_conv_post_add_kernel(
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base, // [4, H]
    float* __restrict__ x,
    int B, int H, int group_size)
{
    const int r = int(blockIdx.x);
    if (r >= B) return;
    const int groups = H / group_size;
    const int dyn_dim = 4 * groups;
    const float* dr = dyn + size_t(r) * size_t(dyn_dim) + 2 * groups;
    const float* b2 = base + 2 * H;
    const float* zr = z + size_t(r) * size_t(H);
    float* xr = x + size_t(r) * size_t(H);
    for (int c = int(threadIdx.x); c < H; c += 256) {
        const int g = c / group_size;
        float acc = (b2[c] + dr[g]) * zr[c];
        if (r > 0) acc += (b2[H + c] + dr[groups + g]) * zr[c - H];
        xr[c] += acc;
    }
}

// Non-causal block-B SWA-2048 GQA 32:8 attention over [ctx_kv[c0..past_len-1], block_kv[0..B-1]]
// 1 warp per (b, qh), 4 warps/CTA.
__global__ __launch_bounds__(128)
void mg_df2_block_attn_d128_kernel(
    const float* __restrict__ q,          // [B, 32, 128]
    const __half* __restrict__ ctx_k,     // [RING_CAP, 8, 128]
    const __half* __restrict__ ctx_v,     // [RING_CAP, 8, 128]
    float* __restrict__ out,              // [B, 32, 128]
    int past_len_arg, int B,
    int n_q_heads, int n_kv_heads,
    int swa_window, int ring_cap,
    const int32_t* __restrict__ d_past_len = nullptr)
{
    const int warp_global = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total = B * n_q_heads;
    if (warp_global >= total) return;

    const int b = warp_global / n_q_heads;
    const int qh = warp_global - b * n_q_heads;
    const int kvh = qh / (n_q_heads / n_kv_heads);

    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int q_pos = past_len + b;
    const int k_start = (swa_window > 0 && q_pos + 1 > swa_window)
                            ? (q_pos + 1 - swa_window)
                            : 0;
    const int k_end = past_len + B; // non-causal across the B draft block!

    constexpr float kScale = 0.08838834764831844f;
    float4 q4 = reinterpret_cast<const float4*>(q + size_t(warp_global) * 128)[lane];
    q4.x *= kScale; q4.y *= kScale; q4.z *= kScale; q4.w *= kScale;

    auto unpack_h4 = [](const uint2& u) -> float4 {
        const __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    };

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int kp = k_start; kp < k_end; ++kp) {
        const int slot = kp % ring_cap;
        const size_t kv_off = (size_t(slot) * size_t(n_kv_heads) + size_t(kvh)) * 128;
        const float4 k4 = unpack_h4(reinterpret_cast<const uint2*>(ctx_k + kv_off)[lane]);
        float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        const float score = __shfl_sync(0xFFFFFFFFu, dot, 0);

        const float new_max = fmaxf(m_max, score);
        const float alpha = __expf(m_max - new_max);
        const float p = __expf(score - new_max);
        l_sum = l_sum * alpha + p;
        const float4 v4 = unpack_h4(reinterpret_cast<const uint2*>(ctx_v + kv_off)[lane]);
        acc.x = acc.x * alpha + p * v4.x;
        acc.y = acc.y * alpha + p * v4.y;
        acc.z = acc.z * alpha + p * v4.z;
        acc.w = acc.w * alpha + p * v4.w;
        m_max = new_max;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
    reinterpret_cast<float4*>(out + size_t(warp_global) * 128)[lane] = acc;
}

__global__ __launch_bounds__(128)
void mg_df2_block_attn_gqa4_splitk_kernel(
    const float* __restrict__ q,          // [B, 32, 128]
    const __half* __restrict__ ctx_k,     // [RING_CAP, 8, 128]
    const __half* __restrict__ ctx_v,     // [RING_CAP, 8, 128]
    float* __restrict__ partial,          // [B, n_q_heads, split_k, 130]
    int past_len_arg, int B,
    int n_q_heads, int n_kv_heads,
    int swa_window, int ring_cap, int split_k,
    const int32_t* __restrict__ d_past_len = nullptr)
{
    const int b   = int(blockIdx.x);
    const int kvh = int(blockIdx.y);
    const int ks  = int(blockIdx.z);
    if (b >= B || kvh >= n_kv_heads || ks >= split_k) return;

    const int warp = threadIdx.x >> 5; // 0..3 -> 4 Q heads per KV head
    const int lane = threadIdx.x & 31;
    const int qh   = kvh * 4 + warp;

    const int past_len = d_past_len ? *d_past_len : past_len_arg;
    const int q_pos    = past_len + b;
    const int k_start  = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;
    const int k_end    = past_len + B;
    const int total_k  = (k_end > k_start) ? (k_end - k_start) : 0;
    const int k_per    = (total_k + split_k - 1) / split_k;
    const int ks_start = k_start + ks * k_per;
    const int ks_end   = min(k_end, ks_start + k_per);

    constexpr float kScale = 0.08838834764831844f;
    float4 q4 = reinterpret_cast<const float4*>(q + (size_t(b) * size_t(n_q_heads) + size_t(qh)) * 128)[lane];
    q4.x *= kScale; q4.y *= kScale; q4.z *= kScale; q4.w *= kScale;

    __shared__ float4 s_k[32];
    __shared__ float4 s_v[32];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int kp = ks_start; kp < ks_end; ++kp) {
        if (warp == 0) {
            const int slot = kp % ring_cap;
            const size_t kv_off = (size_t(slot) * size_t(n_kv_heads) + size_t(kvh)) * 128;
            const uint2 ku = reinterpret_cast<const uint2*>(ctx_k + kv_off)[lane];
            const uint2 vu = reinterpret_cast<const uint2*>(ctx_v + kv_off)[lane];
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
            s_k[lane] = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
            s_v[lane] = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
        }
        __syncthreads();

        const float4 k4 = s_k[lane];
        float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        const float score = __shfl_sync(0xFFFFFFFFu, dot, 0);
        const float new_max = fmaxf(m_max, score);
        const float alpha   = __expf(m_max - new_max);
        const float p       = __expf(score - new_max);
        l_sum = l_sum * alpha + p;
        const float4 v4 = s_v[lane];
        acc.x = acc.x * alpha + p * v4.x;
        acc.y = acc.y * alpha + p * v4.y;
        acc.z = acc.z * alpha + p * v4.z;
        acc.w = acc.w * alpha + p * v4.w;
        m_max = new_max;
        __syncthreads();
    }

    float* dst = partial + ((size_t(b) * size_t(n_q_heads) + size_t(qh)) * size_t(split_k) + size_t(ks)) * 130;
    reinterpret_cast<float4*>(dst)[lane] = acc;
    if (lane == 0) {
        dst[128] = m_max;
        dst[129] = l_sum;
    }
}

__global__ __launch_bounds__(32)
void mg_df2_block_attn_combine_kernel(
    const float* __restrict__ partial, // [B, n_q_heads, split_k, 130]
    float* __restrict__ out,           // [B, n_q_heads, 128]
    int B, int n_q_heads, int split_k)
{
    const int b  = int(blockIdx.x);
    const int qh = int(blockIdx.y);
    if (b >= B || qh >= n_q_heads) return;
    const int lane = threadIdx.x & 31;
    const float* base = partial + (size_t(b) * size_t(n_q_heads) + size_t(qh)) * size_t(split_k) * 130;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int ks = 0; ks < split_k; ++ks) {
        const float* p = base + size_t(ks) * 130;
        const float mk = p[128];
        const float lk = p[129];
        if (lk <= 0.0f) continue;
        const float4 vk = reinterpret_cast<const float4*>(p)[lane];
        const float new_max = fmaxf(m_max, mk);
        const float a = __expf(m_max - new_max);
        const float b_w = __expf(mk - new_max);
        l_sum = l_sum * a + lk * b_w;
        acc.x = acc.x * a + vk.x * b_w;
        acc.y = acc.y * a + vk.y * b_w;
        acc.z = acc.z * a + vk.z * b_w;
        acc.w = acc.w * a + vk.w * b_w;
        m_max = new_max;
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
    reinterpret_cast<float4*>(out + (size_t(b) * size_t(n_q_heads) + size_t(qh)) * 128)[lane] = acc;
}

__global__ __launch_bounds__(256)
void mg_df2_argmax_rows_kernel(
    const float* __restrict__ logits, // [M, V]
    int M, int V,
    int32_t* __restrict__ out)
{
    const int m = int(blockIdx.x);
    if (m >= M) return;
    const int tid = int(threadIdx.x);
    const float* row = logits + size_t(m) * size_t(V);
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < V; i += 256) {
        const float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) {
            s_val[tid] = s_val[tid + stride];
            s_idx[tid] = s_idx[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) out[m] = s_idx[0];
}

} // namespace

MuseGlimmerDFlash2::~MuseGlimmerDFlash2() {
    release();
}

void MuseGlimmerDFlash2::release() {
    if (draft_graph_ != nullptr) {
        (void)cudaGraphExecDestroy(draft_graph_);
        draft_graph_ = nullptr;
    }
    arena_.release();
    layers_.clear();
    target_ = nullptr;
    initialized_ = false;
    ctx_pos_ = 0;
    sel_hidden_ = QuantWeight{};
    h_sel_pred_ = nullptr;
    h_sel_succ_ = nullptr;
    sel_vocab_ = 0;
    selector_ready_ = false;
    d_sel_h_ = nullptr;
    d_cand_ids_ = nullptr;
    d_cand_vals_ = nullptr;
    d_topk_blk_ids_ = nullptr;
    d_topk_blk_vals_ = nullptr;
}

MuseGlimmerDFlash2::QuantWeight MuseGlimmerDFlash2::upload_tensor(const std::string& name, int rows, int cols) {
    if (!gguf_.has_tensor(name)) {
        throw std::runtime_error("MuseGlimmerDFlash2: missing tensor '" + name + "'");
    }
    const auto& ti = gguf_.get_tensor(name);
    void* dst = arena_.alloc(ti.nbytes, "df2_w", 256);
    if (df2_gfx12_q4k_enabled() &&
        ti.type == uint32_t(GgmlType::Q4_K) && (cols & 255) == 0 && rows > 0) {
        // Repack row-major Q4_K [rows][cols/256][144B] -> block-major
        // [cols/256][rows][144B] so a warp's 16 output rows are contiguous in
        // memory for the gfx12 FP16-WMMA Q4_K GEMM.
        const int nb = cols >> 8;
        const uint8_t* raw = static_cast<const uint8_t*>(gguf_.raw_ptr(name));
        std::vector<uint8_t> repack(ti.nbytes);
        const size_t row_bytes = size_t(nb) * 144;
        for (int b = 0; b < nb; ++b) {
            for (int r = 0; r < rows; ++r) {
                std::memcpy(&repack[(size_t(b) * size_t(rows) + size_t(r)) * 144],
                            raw + size_t(r) * row_bytes + size_t(b) * 144, 144);
            }
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(dst, repack.data(), ti.nbytes, cudaMemcpyHostToDevice, target_->stream()));
        return QuantWeight{dst, ti.type, rows, cols};
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(dst, gguf_.raw_ptr(name), ti.nbytes, cudaMemcpyHostToDevice, target_->stream()));
    return QuantWeight{dst, ti.type, rows, cols};
}

void MuseGlimmerDFlash2::linear(const QuantWeight& w, const float* x, float* y, int M, cudaStream_t stream) {
    if (df2_gfx12_q4k_enabled() &&
        w.type == uint32_t(GgmlType::Q4_K) && M >= 1 && w.rows > 0 && w.cols > 0 &&
        (w.cols & 255) == 0) {
        const int max_act = std::max({5 * hidden_size_, n_q_heads_ * head_dim_, ff_size_});
        bool ok = true;
        for (int m0 = 0; m0 < M && ok; m0 += 16) {
            const int mb = std::min(16, M - m0);
            ok = ggml_q::launch_ggml_q4k_linear_f16_gfx12(
                w.ptr, x + size_t(m0) * size_t(w.cols), y + size_t(m0) * size_t(w.rows),
                mb, w.rows, w.cols, stream,
                d_proj_partials_, 2000000, d_x_f16_, size_t(16) * size_t(max_act));
        }
        if (ok) return;
    }
    if (df2_gfx12_q4k_enabled() &&
        w.type == uint32_t(GgmlType::BF16) && M >= 1 && M <= 16 &&
        w.rows > 0 && w.cols > 0 && (w.cols & 63) == 0 &&
        std::getenv("NEFON_NO_DF2_GFX12_BF16") == nullptr) {
        if (ggml_q::launch_ggml_linear_bf16_gfx12(
                w.ptr, x, y, M, w.rows, w.cols, stream,
                d_proj_partials_, 2000000, d_x_bf16_, x_bf16_elems_)) return;
    }
    ggml_q::launch_ggml_linear(w.type, w.ptr, x, y, M, w.rows, w.cols,
                               d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_,
                               target_->cublas(), stream);
}

float* MuseGlimmerDFlash2::upload_f32(const std::string& name, size_t expected_elems) {
    if (!gguf_.has_tensor(name)) {
        throw std::runtime_error("MuseGlimmerDFlash2: missing F32 tensor '" + name + "'");
    }
    const auto& ti = gguf_.get_tensor(name);
    float* dst = arena_.alloc_typed<float>(expected_elems, "df2_f32", 256);
    if (ti.type == uint32_t(GgmlType::F32)) {
        HF_CUDA_CHECK(cudaMemcpyAsync(dst, gguf_.raw_ptr(name), expected_elems * sizeof(float),
                                      cudaMemcpyHostToDevice, target_->stream()));
    } else {
        std::vector<float> tmp(expected_elems);
        ggml_q::dequant_row_cpu(ti.type, gguf_.raw_ptr(name), tmp.data(), int(expected_elems));
        HF_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), expected_elems * sizeof(float), cudaMemcpyHostToDevice));
    }
    return dst;
}

void MuseGlimmerDFlash2::init(const std::string& gguf_path, MuseGlimmerEngine& target_engine) {
    release();
    target_ = &target_engine;
    HF_CUDA_CHECK(cudaSetDevice(target_->device_id()));

    gguf_.open(gguf_path);
    num_layers_  = int(gguf_.get_int("dflash.block_count", 5));
    block_size_  = int(gguf_.get_int("dflash.block_size", 16));
    if (const char* b_env = std::getenv("NEFON_DF2_BLOCK")) {
        const int b_ov = std::atoi(b_env);
        if (b_ov >= 2 && b_ov <= block_size_) block_size_ = b_ov;
    }
    hidden_size_ = int(gguf_.get_int("dflash.embedding_length", 6656));
    ff_size_     = int(gguf_.get_int("dflash.feed_forward_length", 19968));
    n_q_heads_   = int(gguf_.get_int("dflash.attention.head_count", 32));
    n_kv_heads_  = int(gguf_.get_int("dflash.attention.head_count_kv", 8));
    head_dim_    = int(gguf_.get_int("dflash.attention.key_length", 128));
    conv_group_  = int(gguf_.get_int("dflash.conv_group_size", 16));
    swa_window_  = int(gguf_.get_int("dflash.attention.sliding_window", 2048));
    ring_cap_    = swa_window_ + 32;
    rope_theta_  = float(gguf_.get_float("dflash.rope.freq_base", 500000.0));
    rms_eps_     = float(gguf_.get_float("dflash.attention.layer_norm_rms_epsilon", 1e-5));
    mask_id_     = gguf_.get_int("tokenizer.ggml.mask_token_id", 201818);

    size_t weight_bytes = 0;
    for (const auto& kv : gguf_.tensors()) {
        if (kv.first.rfind("selector_predecessor", 0) == 0 ||
            kv.first.rfind("selector_successor", 0) == 0) {
            continue; // host mmap codebooks (zero VRAM)
        }
        weight_bytes += std::max<size_t>(kv.second.nbytes, 4096) + 512;
    }

    const int H = hidden_size_;
    const int FF = ff_size_;
    const int B = block_size_;
    const int QD = n_q_heads_ * head_dim_;
    const int KVD = n_kv_heads_ * head_dim_;
    const int DYN = 4 * (H / conv_group_);
    const int V = target_->config().vocab_size;

    const int max_tap_m = 2048;
    const size_t kv_bytes = 2ULL * size_t(num_layers_) * size_t(ring_cap_) * size_t(KVD) * sizeof(__half);
    w_bf16_elems_ = 8ULL << 20;
    const int max_act = std::max({5 * H, QD, FF});
    size_t gfx12_scratch = 0;
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX12)
    gfx12_scratch = size_t(16) * size_t(max_act) * sizeof(__half) + 2000000ULL * sizeof(float) + 4096ULL;
#endif
    const size_t scratch_bytes =
        (5ULL * size_t(max_tap_m) * size_t(H) + size_t(max_tap_m) * size_t(5 * H + H) +
         size_t(B) * size_t(6 * H + 2 * QD + 2 * KVD + 2 * FF + DYN) +
         size_t(max_tap_m) * size_t(2 * KVD) +
         size_t(B - 1) * size_t(V) + size_t(H)) * sizeof(float) +
        size_t(B * 2) * sizeof(int32_t) +
        (2ULL * size_t(max_tap_m) * size_t(max_act) + w_bf16_elems_) * sizeof(__nv_bfloat16) +
        (size_t(B) * 256ULL * sizeof(float) +
         size_t(B) * 16ULL * (sizeof(int32_t) + sizeof(float)) +
         size_t(B) * 64ULL * 16ULL * (sizeof(int32_t) + sizeof(float)) + 4096ULL) +
        gfx12_scratch +
        (10ULL << 20);

    const size_t arena_bytes = ((weight_bytes + kv_bytes + scratch_bytes) + ((4ULL << 20) - 1)) & ~((4ULL << 20) - 1);
    std::fprintf(stderr, "[MuseGlimmerDFlash2] Initializing '%s': %d layers, block=%d, arena=%.2f GiB\n",
                 gguf_path.c_str(), num_layers_, block_size_, double(arena_bytes) / (1024.0 * 1024.0 * 1024.0));

    arena_.init(target_->device_id(), arena_bytes);

    w_fc_       = upload_tensor("fc.weight", H, 5 * H);
    w_enc_norm_ = upload_f32("enc.output_norm.weight", size_t(H));
    w_out_norm_ = upload_f32("output_norm.weight", size_t(H));

    selector_ready_ = false;
    sel_hidden_ = QuantWeight{};
    h_sel_pred_ = nullptr;
    h_sel_succ_ = nullptr;
    sel_vocab_ = 0;
    if (target_->is_exl3()) {
        const char* hn = gguf_.has_tensor("selector_hidden.weight") ? "selector_hidden.weight"
                        : (gguf_.has_tensor("selector_hidden") ? "selector_hidden" : nullptr);
        const char* pn = gguf_.has_tensor("selector_predecessor.weight") ? "selector_predecessor.weight"
                        : (gguf_.has_tensor("selector_predecessor") ? "selector_predecessor" : nullptr);
        const char* sn = gguf_.has_tensor("selector_successor.weight") ? "selector_successor.weight"
                        : (gguf_.has_tensor("selector_successor") ? "selector_successor" : nullptr);
        if (hn && pn && sn) {
            const auto& ti_p = gguf_.get_tensor(pn);
            const auto& ti_s = gguf_.get_tensor(sn);
            const int rank = (ti_p.dims.size() >= 2) ? int(ti_p.dims[0]) : 0;
            const int vocab = (ti_p.dims.size() >= 2) ? int(ti_p.dims[1]) : 0;
            const int topk = int(gguf_.get_int("dflash.selector_top_k", 16));
            const bool ok_shape = (rank == 256 && topk == 16 && vocab >= V &&
                                   ti_s.dims.size() >= 2 && int(ti_s.dims[0]) == rank &&
                                   int(ti_s.dims[1]) == vocab);
            if (ok_shape) {
                sel_rank_ = rank;
                sel_top_k_ = topk;
                sel_vocab_ = vocab;
                h_sel_pred_ = static_cast<const uint16_t*>(gguf_.raw_ptr(pn));
                h_sel_succ_ = static_cast<const uint16_t*>(gguf_.raw_ptr(sn));
                sel_hidden_ = upload_tensor(hn, sel_rank_, H);
                const char* no_sel = std::getenv("NEFON_NO_DF2_SELECTOR");
                selector_ready_ = !(no_sel && no_sel[0] == '1');
            }
        }
    }
    std::fprintf(stderr, "[MuseGlimmerDFlash2] candidate selector: %s\n",
                 selector_ready_ ? "enabled (top-16 bilinear lattice walk)" : "disabled");

    layers_.resize(size_t(num_layers_));
    for (int l = 0; l < num_layers_; ++l) {
        auto& lw = layers_[size_t(l)];
        const std::string p = "blk." + std::to_string(l) + ".";
        lw.attn_norm      = upload_f32(p + "attn_norm.weight", size_t(H));
        lw.ffn_norm       = upload_f32(p + "ffn_norm.weight", size_t(H));
        lw.q_norm         = upload_f32(p + "attn_q_norm.weight", size_t(head_dim_));
        lw.k_norm         = upload_f32(p + "attn_k_norm.weight", size_t(head_dim_));
        lw.attn_conv_base = upload_f32(p + "attn_conv_base", size_t(4) * size_t(H));
        lw.ffn_conv_base  = upload_f32(p + "ffn_conv_base", size_t(4) * size_t(H));

        lw.attn_conv_proj = upload_tensor(p + "attn_conv_proj.weight", DYN, H);
        lw.ffn_conv_proj  = upload_tensor(p + "ffn_conv_proj.weight", DYN, H);
        lw.wq             = upload_tensor(p + "attn_q.weight", QD, H);
        lw.wk             = upload_tensor(p + "attn_k.weight", KVD, H);
        lw.wv             = upload_tensor(p + "attn_v.weight", KVD, H);
        lw.wo             = upload_tensor(p + "attn_output.weight", H, QD);
        lw.ffn_gate       = upload_tensor(p + "ffn_gate.weight", FF, H);
        lw.ffn_up         = upload_tensor(p + "ffn_up.weight", FF, H);
        lw.ffn_down       = upload_tensor(p + "ffn_down.weight", H, FF);

        lw.k_cache = arena_.alloc_typed<__half>(size_t(ring_cap_) * size_t(KVD), "df2_k", 256);
        lw.v_cache = arena_.alloc_typed<__half>(size_t(ring_cap_) * size_t(KVD), "df2_v", 256);
    }

    d_taps_buf_  = arena_.alloc_typed<float>(size_t(5) * size_t(max_tap_m) * size_t(H), "df2_taps", 256);
    d_taps_cat_  = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(5 * H), "df2_tcat", 256);
    d_ctx_x_     = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(H), "df2_ctxx", 256);
    d_mask_embd_ = arena_.alloc_typed<float>(size_t(H), "df2_mask", 256);
    d_tok_       = arena_.alloc_typed<int32_t>(size_t(B), "df2_tok", 256);
    d_past_len_  = arena_.alloc_typed<int32_t>(1, "df2_plen", 256);
    d_x_         = arena_.alloc_typed<float>(size_t(B) * size_t(H), "df2_x", 256);
    d_x_norm_    = arena_.alloc_typed<float>(size_t(B) * size_t(H), "df2_xn", 256);
    d_dyn_       = arena_.alloc_typed<float>(size_t(B) * size_t(DYN), "df2_dyn", 256);
    d_conv_      = arena_.alloc_typed<float>(size_t(B) * size_t(H), "df2_conv", 256);
    d_q_         = arena_.alloc_typed<float>(size_t(B) * size_t(QD), "df2_q", 256);
    d_k_         = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(KVD), "df2_k", 256);
    d_v_         = arena_.alloc_typed<float>(size_t(max_tap_m) * size_t(KVD), "df2_v", 256);
    d_attn_out_  = arena_.alloc_typed<float>(size_t(B) * size_t(QD), "df2_ao", 256);
    d_attn_partial_ = arena_.alloc_typed<float>(size_t(B) * size_t(n_q_heads_) * 4ULL * 130ULL, "df2_apart", 256);
    d_res_       = arena_.alloc_typed<float>(size_t(B) * size_t(H), "df2_res", 256);
    d_ffn_gate_  = arena_.alloc_typed<float>(size_t(B) * size_t(FF), "df2_fg", 256);
    d_ffn_up_    = arena_.alloc_typed<float>(size_t(B) * size_t(FF), "df2_fu", 256);
    d_logits_    = arena_.alloc_typed<float>(size_t(B - 1) * size_t(target_->logits_stride()), "df2_log", 256);
    d_argmax_    = arena_.alloc_typed<int32_t>(size_t(B), "df2_arg", 256);
    d_top2_      = arena_.alloc_typed<int32_t>(4, "df2_top2", 256);
    d_sel_h_     = arena_.alloc_typed<float>(size_t(B) * 256ULL, "df2_selh", 256);
    d_cand_ids_  = arena_.alloc_typed<int32_t>(size_t(B) * 16ULL, "df2_cid", 256);
    d_cand_vals_ = arena_.alloc_typed<float>(size_t(B) * 16ULL, "df2_cval", 256);
    d_topk_blk_ids_  = arena_.alloc_typed<int32_t>(size_t(B) * 64ULL * 16ULL, "df2_tk1_i", 256);
    d_topk_blk_vals_ = arena_.alloc_typed<float>(size_t(B) * 64ULL * 16ULL, "df2_tk1_v", 256);

    d_x_bf16_    = arena_.alloc_typed<__nv_bfloat16>(size_t(max_tap_m) * size_t(max_act), "df2_xbf16", 256);
    x_bf16_elems_ = size_t(max_tap_m) * size_t(max_act);
    d_y_bf16_    = arena_.alloc_typed<__nv_bfloat16>(size_t(max_tap_m) * size_t(max_act), "df2_ybf16", 256);
    d_w_bf16_    = arena_.alloc_typed<__nv_bfloat16>(w_bf16_elems_, "df2_wbf16", 256);

    const int max_q8_act = std::max({5 * H, QD, FF});
    const int max_q8_blk = (max_q8_act + 31) / 32;
    const int ff_q8_blk  = (FF + 31) / 32;
    d_x_i8_      = arena_.alloc_typed<int8_t>(size_t(B) * size_t(max_q8_act), "df2_xi8", 256);
    d_y_i8_      = arena_.alloc_typed<int8_t>(size_t(B) * size_t(FF), "df2_yi8", 256);
    d_x_scale_   = arena_.alloc_typed<float>(size_t(B) * size_t(max_q8_blk), "df2_xsc", 256);
    d_x_sum_     = arena_.alloc_typed<float>(size_t(B) * size_t(max_q8_blk), "df2_xsu", 256);
    d_y_scale_   = arena_.alloc_typed<float>(size_t(B) * size_t(ff_q8_blk), "df2_ysc", 256);
    d_y_sum_     = arena_.alloc_typed<float>(size_t(B) * size_t(ff_q8_blk), "df2_ysu", 256);
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX12)
    d_proj_partials_ = arena_.alloc_typed<float>(2000000, "df2_partials", 256);
    d_x_f16_ = arena_.alloc_typed<__half>(size_t(16) * size_t(max_act), "df2_xf16", 256);
#endif

    // Precompute mask token embedding (weightless RMSNorm per MuseGlimmerTextNormedEmbedding)
    const int32_t m32 = static_cast<int32_t>(mask_id_);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_, &m32, sizeof(int32_t), cudaMemcpyHostToDevice, target_->stream()));
    if (target_->embed_is_q4k_t16()) {
        ggml_q::launch_ggml_q4k_t16_embed_lookup(target_->embed_ptr(), d_tok_, d_mask_embd_, 1, target_->config().vocab_size, H, target_->stream(), target_->embed_is_q4k_t16_kmaj());
    } else {
        ggml_q::launch_ggml_embed_lookup(target_->embed_type(), target_->embed_ptr(), d_tok_, d_mask_embd_, 1, H, target_->stream());
    }
    launch_mg_rmsnorm(d_mask_embd_, nullptr, d_mask_embd_, 1, H, rms_eps_, target_->stream());

    if (ggml_q::has_fused_moe_wmma() && std::getenv("NEFON_NO_Q4K_T16") == nullptr) {
        auto try_repack = [&](QuantWeight& w, bool kmaj) {
            if (w.ptr == nullptr || w.type != 12u || (w.rows & 15) != 0 || (w.cols & 255) != 0) return;
            const size_t rb = size_t(w.cols >> 8) * 144ULL;
            int chunk_rows = std::max(16, int((w_bf16_elems_ * sizeof(__nv_bfloat16)) / rb) & ~15);
            if (kmaj) {
                if (chunk_rows < 1024 && w.rows > chunk_rows) return;
                chunk_rows = std::min(1024, chunk_rows & ~1023);
                if (chunk_rows == 0) chunk_rows = w.rows;
            }
            for (int r0 = 0; r0 < w.rows; r0 += chunk_rows) {
                const int nr = std::min(chunk_rows, w.rows - r0);
                uint8_t* p = static_cast<uint8_t*>(w.ptr) + size_t(r0) * rb;
                HF_CUDA_CHECK(cudaMemcpyAsync(d_w_bf16_, p, size_t(nr) * rb, cudaMemcpyDeviceToDevice, target_->stream()));
                if (!ggml_q::launch_ggml_q4k_repack_t16(d_w_bf16_, p, nr, w.cols, target_->stream(), kmaj)) return;
            }
            w.is_q4k_t16 = true;
            w.is_q4k_t16_kmaj = kmaj;
        };
        const bool use_kmaj = (std::getenv("NEFON_NO_Q4K_KMAJ") == nullptr);
        try_repack(w_fc_, use_kmaj);
        for (auto& lw : layers_) {
            try_repack(lw.attn_conv_proj, use_kmaj);
            try_repack(lw.ffn_conv_proj, use_kmaj);
            try_repack(lw.wq, use_kmaj);
            try_repack(lw.wo, use_kmaj);
            try_repack(lw.ffn_gate, use_kmaj);
            try_repack(lw.ffn_up, use_kmaj);
            try_repack(lw.ffn_down, use_kmaj);
        }
    }

    arena_.freeze();
    HF_CUDA_CHECK(cudaStreamSynchronize(target_->stream()));
    initialized_ = true;
    reset();
}

void MuseGlimmerDFlash2::reset() {
    ctx_pos_ = 0;
}

void MuseGlimmerDFlash2::save_checkpoint(int pos) {
    if (!initialized_ || pos <= 0) return;
    cudaStream_t stream = target_->stream();
    const size_t KVD = size_t(n_kv_heads_) * size_t(head_dim_);
    const size_t per_layer_bytes = size_t(ring_cap_) * KVD * sizeof(__half);
    const size_t total_bytes = size_t(num_layers_) * 2ULL * per_layer_bytes;

    Df2Checkpoint* dst = nullptr;
    if (!ckpts_.empty() && std::abs(ckpts_.back().pos - pos) <= 32) {
        dst = &ckpts_.back();
    } else {
        if (static_cast<int>(ckpts_.size()) >= kMaxDf2Checkpoints) {
            ckpts_.erase(ckpts_.begin());
        }
        ckpts_.emplace_back();
        dst = &ckpts_.back();
    }
    dst->pos = pos;
    dst->buf.resize(total_bytes);
    size_t off = 0;
    for (int l = 0; l < num_layers_; ++l) {
        const auto& lw = layers_[size_t(l)];
        HF_CUDA_CHECK(cudaMemcpyAsync(dst->buf.data() + off, lw.k_cache, per_layer_bytes, cudaMemcpyDeviceToHost, stream));
        off += per_layer_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(dst->buf.data() + off, lw.v_cache, per_layer_bytes, cudaMemcpyDeviceToHost, stream));
        off += per_layer_bytes;
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
}

bool MuseGlimmerDFlash2::restore_checkpoint(int pos) {
    if (!initialized_ || pos <= 0) return false;
    for (int ci = static_cast<int>(ckpts_.size()) - 1; ci >= 0; --ci) {
        const auto& ck = ckpts_[size_t(ci)];
        if (ck.pos > 0 && pos <= ck.pos && (ck.pos - pos) <= 32) {
            cudaStream_t stream = target_->stream();
            const size_t KVD = size_t(n_kv_heads_) * size_t(head_dim_);
            const size_t per_layer_bytes = size_t(ring_cap_) * KVD * sizeof(__half);
            size_t off = 0;
            for (int l = 0; l < num_layers_; ++l) {
                const auto& lw = layers_[size_t(l)];
                HF_CUDA_CHECK(cudaMemcpyAsync(lw.k_cache, ck.buf.data() + off, per_layer_bytes, cudaMemcpyHostToDevice, stream));
                off += per_layer_bytes;
                HF_CUDA_CHECK(cudaMemcpyAsync(lw.v_cache, ck.buf.data() + off, per_layer_bytes, cudaMemcpyHostToDevice, stream));
                off += per_layer_bytes;
            }
            ctx_pos_ = pos;
            while (!ckpts_.empty() && ckpts_.back().pos > pos + 32) {
                ckpts_.pop_back();
            }
            return true;
        }
    }
    return false;
}

void MuseGlimmerDFlash2::accept_context(int past_len, int M_acc, const float* d_taps, int taps_stride) {
    if (M_acc <= 0 || !initialized_) return;
    if (taps_stride < M_acc) taps_stride = M_acc;
    cudaStream_t stream = target_->stream();
    cublasHandle_t cublas = target_->cublas();
    const int H = hidden_size_;
    const int KVD = n_kv_heads_ * head_dim_;

    mg_df2_gather_taps_kernel<<<M_acc, 256, 0, stream>>>(d_taps, d_taps_cat_, M_acc, taps_stride, H);
    const bool use_q8in = df2_q8in_available() && (M_acc >= 1 && M_acc <= 16 && (H & 255) == 0 && std::getenv("NEFON_NO_Q8IN") == nullptr);
    if (use_q8in && w_fc_.type == 12) {
        launch_mg_f32_to_i8(d_taps_cat_, d_x_i8_, d_x_scale_, d_x_sum_, M_acc, 5 * H, stream);
        if (w_fc_.is_q4k_t16) {
            ggml_q::launch_ggml_q4k_t16_linear_q8_in(w_fc_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ctx_x_, M_acc, H, 5 * H, stream, w_fc_.is_q4k_t16_kmaj);
        } else {
            ggml_q::launch_ggml_q4k_linear_q8_in(w_fc_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ctx_x_, M_acc, H, 5 * H, stream);
        }
    } else {
        linear(w_fc_, d_taps_cat_, d_ctx_x_, M_acc, stream);
    }
    launch_mg_rmsnorm(d_ctx_x_, w_enc_norm_, d_ctx_x_, M_acc, H, rms_eps_, stream);

    const bool use_q8_kv = (use_q8in && layers_[0].wk.type == 12 && layers_[0].wv.type == 12);
    if (use_q8_kv) {
        launch_mg_f32_to_i8(d_ctx_x_, d_x_i8_, d_x_scale_, d_x_sum_, M_acc, H, stream);
    }
    for (int l = 0; l < num_layers_; ++l) {
        const auto& lw = layers_[size_t(l)];
        if (use_q8_kv) {
            ggml_q::launch_ggml_q4k_pair_q8_in(lw.wk.ptr, lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                               d_k_, d_v_, M_acc, KVD, H, stream);
        } else {
            linear(lw.wk, d_ctx_x_, d_k_, M_acc, stream);
            linear(lw.wv, d_ctx_x_, d_v_, M_acc, stream);
        }
        launch_mg_kv_norm_rope_store(d_k_, d_v_, lw.k_norm, lw.k_cache, lw.v_cache,
                                     past_len, M_acc, n_kv_heads_, head_dim_, head_dim_,
                                     rope_theta_, rms_eps_, true, true, ring_cap_, stream);
    }
    ctx_pos_ = past_len + M_acc;
}

void MuseGlimmerDFlash2::draft_block(int64_t anchor_tok, int past_len, int64_t* out_block, int64_t mtp1_override, int64_t* out_top2_01,
                                     int32_t* out_dq_ids, float* out_dq_scores, bool sample_drafts, uint64_t* rng_state,
                                     int32_t* out_all_ids, float* out_all_scores) {
    out_block[0] = anchor_tok;
    cudaStream_t stream = target_->stream();
    cublasHandle_t cublas = target_->cublas();
    const int H = hidden_size_;
    const int FF = ff_size_;
    const int B = block_size_;
    const int QD = n_q_heads_ * head_dim_;
    const int KVD = n_kv_heads_ * head_dim_;
    const int DYN = 4 * (H / conv_group_);

    const int32_t a32 = static_cast<int32_t>(anchor_tok);
    const int32_t plen32 = static_cast<int32_t>(past_len);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_, &a32, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_past_len_, &plen32, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    const bool use_graph = (std::getenv("NEFON_MUSE_NO_GRAPH") == nullptr);
    auto finish_outputs = [&]() {
        const int nrow = B - 1;
        if (selector_ready_) {
            int32_t h_cids[16 * 16] = {};
            float h_cvals[16 * 16] = {};
            float h_hp[16 * 256] = {};
            HF_CUDA_CHECK(cudaMemcpyAsync(h_cids, d_cand_ids_, size_t(nrow) * 16ULL * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_cvals, d_cand_vals_, size_t(nrow) * 16ULL * sizeof(float), cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_hp, d_sel_h_, size_t(nrow) * 256ULL * sizeof(float), cudaMemcpyDeviceToHost, stream));
            const bool want_wide = (out_all_ids != nullptr && out_all_scores != nullptr);
            std::vector<int32_t> h_blk_ids;
            std::vector<float> h_blk_vals;
            if (want_wide) {
                h_blk_ids.resize(size_t(nrow) * size_t(kDraftWide));
                h_blk_vals.resize(size_t(nrow) * size_t(kDraftWide));
                HF_CUDA_CHECK(cudaMemcpyAsync(h_blk_ids.data(), d_topk_blk_ids_, size_t(nrow) * size_t(kDraftWide) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                HF_CUDA_CHECK(cudaMemcpyAsync(h_blk_vals.data(), d_topk_blk_vals_, size_t(nrow) * size_t(kDraftWide) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            }
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));

            // Bilinear lattice walk: score(e,c)=unary + <pred[prev]*hp[e], succ[cand]>
            const float cfg_ls = target_->config().logit_scale;
            float unary_mul = (cfg_ls > 0.0f) ? (1.0f / cfg_ls) : 1.0f;
            if (const char* um = std::getenv("NEFON_DF2_SEL_UNARY_MUL")) {
                unary_mul = static_cast<float>(std::atof(um));
            }
            if (want_wide) {
                for (size_t i = 0; i < h_blk_ids.size(); ++i) {
                    out_all_ids[i] = h_blk_ids[i];
                    out_all_scores[i] = h_blk_vals[i] * unary_mul;
                }
            }
            int64_t prev = anchor_tok;
            int64_t best_r0 = h_cids[0], alt_r0 = h_cids[1];
            int64_t best_r1 = (nrow >= 2) ? h_cids[16] : -1;
            int64_t alt_r1  = (nrow >= 2) ? h_cids[17] : -1;
            for (int e = 0; e < nrow; ++e) {
                int best_c = 0;
                int alt_c = -1;
                float best_sc = -1e30f;
                float alt_sc = -1e30f;
                float scores[16];
                for (int c = 0; c < 16; ++c) scores[c] = h_cvals[e * 16 + c] * unary_mul;
                if (h_sel_pred_ && h_sel_succ_ && prev >= 0 && prev < sel_vocab_) {
                    float pred_mul[256];
                    const uint16_t* prow = h_sel_pred_ + size_t(prev) * 256ULL;
                    const float* hp = h_hp + size_t(e) * 256ULL;
                    for (int r = 0; r < 256; ++r) {
                        pred_mul[r] = host_bf16_bits_to_f32(prow[r]) * hp[r];
                    }
                    for (int c = 0; c < 16; ++c) {
                        float sc = scores[c];
                        const int cid = h_cids[e * 16 + c];
                        if (cid >= 0 && cid < sel_vocab_) {
                            const uint16_t* srow = h_sel_succ_ + size_t(cid) * 256ULL;
                            float dot = 0.0f;
                            for (int r = 0; r < 256; ++r) {
                                dot += pred_mul[r] * host_bf16_bits_to_f32(srow[r]);
                            }
                            sc += dot;
                        }
                        scores[c] = sc;
                        if (sc > best_sc) {
                            alt_sc = best_sc; alt_c = best_c;
                            best_sc = sc; best_c = c;
                        } else if (sc > alt_sc) {
                            alt_sc = sc; alt_c = c;
                        }
                    }
                }
                if (sample_drafts) {
                    // Q temperature for the residual/draft distribution (radiance
                    // uses q_temp=0.6 on its DFlash2 selector edge scores).
                    float qtemp = 0.6f;
                    if (const char* qt = std::getenv("NEFON_DF2_Q_TEMP")) {
                        const float v = static_cast<float>(std::atof(qt));
                        if (v > 0.0f) qtemp = v;
                    }
                    if (qtemp != 1.0f) {
                        for (int c = 0; c < 16; ++c) scores[c] *= 1.0f / qtemp;
                    }
                }
                if (out_dq_ids != nullptr || out_dq_scores != nullptr) {
                    for (int c = 0; c < 16; ++c) {
                        if (out_dq_ids != nullptr) out_dq_ids[size_t(e) * 16ULL + size_t(c)] = h_cids[e * 16 + c];
                        if (out_dq_scores != nullptr) out_dq_scores[size_t(e) * 16ULL + size_t(c)] = scores[c];
                    }
                }
                int pick_c = best_c;
                if (sample_drafts && rng_state != nullptr) {
                    // Draw from softmax(scores, T=1): the proposal Q that
                    // the residual acceptance test divides by.
                    float smax = scores[0];
                    for (int c = 1; c < 16; ++c) smax = std::max(smax, scores[c]);
                    double sw = 0.0;
                    float w[16];
                    for (int c = 0; c < 16; ++c) {
                        w[c] = static_cast<float>(std::exp(static_cast<double>(scores[c] - smax)));
                        sw += w[c];
                    }
                    const double u = hf::spec_residual::next_uniform(*rng_state) * sw;
                    double acc = 0.0;
                    pick_c = 15;
                    for (int c = 0; c < 16; ++c) {
                        acc += w[c];
                        if (u < acc) { pick_c = c; break; }
                    }
                }
                const int64_t tok = h_cids[e * 16 + pick_c];
                out_block[e + 1] = tok;
                if (e == 0) {
                    best_r0 = tok;
                    alt_r0 = (alt_c >= 0) ? h_cids[alt_c] : h_cids[1];
                } else if (e == 1) {
                    best_r1 = tok;
                    alt_r1 = (alt_c >= 0) ? h_cids[16 + alt_c] : h_cids[17];
                }
                prev = tok;
            }
            if (out_top2_01 != nullptr) {
                out_top2_01[0] = best_r0;
                out_top2_01[1] = alt_r0;
                out_top2_01[2] = best_r1;
                out_top2_01[3] = alt_r1;
            }
        } else if (target_->is_exl3() && (out_dq_ids != nullptr || out_dq_scores != nullptr || sample_drafts ||
                                          (out_all_ids != nullptr && out_all_scores != nullptr))) {
            // EXL3 top-16 candidate plane (d_cand_* filled by
            // launch_mg_topk16_rows_f16 in the capture body below).
            int32_t h_cids[16 * 16] = {};
            float h_cvals[16 * 16] = {};
            HF_CUDA_CHECK(cudaMemcpyAsync(h_cids, d_cand_ids_, size_t(nrow) * 16ULL * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_cvals, d_cand_vals_, size_t(nrow) * 16ULL * sizeof(float), cudaMemcpyDeviceToHost, stream));
            const bool want_wide = (out_all_ids != nullptr && out_all_scores != nullptr);
            std::vector<int32_t> h_blk_ids;
            std::vector<float> h_blk_vals;
            if (want_wide) {
                h_blk_ids.resize(size_t(nrow) * size_t(kDraftWide));
                h_blk_vals.resize(size_t(nrow) * size_t(kDraftWide));
                HF_CUDA_CHECK(cudaMemcpyAsync(h_blk_ids.data(), d_topk_blk_ids_, size_t(nrow) * size_t(kDraftWide) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                HF_CUDA_CHECK(cudaMemcpyAsync(h_blk_vals.data(), d_topk_blk_vals_, size_t(nrow) * size_t(kDraftWide) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            }
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            const float cfg_ls = target_->config().logit_scale;
            const float unary_mul = (cfg_ls > 0.0f) ? (1.0f / cfg_ls) : 1.0f;
            if (want_wide) {
                for (size_t i = 0; i < h_blk_ids.size(); ++i) {
                    out_all_ids[i] = h_blk_ids[i];
                    out_all_scores[i] = h_blk_vals[i] * unary_mul;
                }
            }
            for (int e = 0; e < nrow; ++e) {
                if (out_dq_ids != nullptr || out_dq_scores != nullptr) {
                    for (int c = 0; c < 16; ++c) {
                        if (out_dq_ids != nullptr) out_dq_ids[size_t(e) * 16ULL + size_t(c)] = h_cids[e * 16 + c];
                        if (out_dq_scores != nullptr) out_dq_scores[size_t(e) * 16ULL + size_t(c)] = h_cvals[e * 16 + c];
                    }
                }
                int pick = 0;
                if (sample_drafts && rng_state != nullptr) {
                    float smax = h_cvals[e * 16];
                    for (int c = 1; c < 16; ++c) smax = std::max(smax, h_cvals[e * 16 + c]);
                    double sw = 0.0;
                    float w[16];
                    for (int c = 0; c < 16; ++c) {
                        w[c] = static_cast<float>(std::exp(static_cast<double>(h_cvals[e * 16 + c] - smax)));
                        sw += w[c];
                    }
                    const double u = hf::spec_residual::next_uniform(*rng_state) * sw;
                    double acc = 0.0;
                    pick = 15;
                    for (int c = 0; c < 16; ++c) {
                        acc += w[c];
                        if (u < acc) { pick = c; break; }
                    }
                }
                out_block[e + 1] = h_cids[e * 16 + pick];
            }
        } else {
            int32_t h_arg[32] = {};
            int32_t h_top2[4] = {-1, -1, -1, -1};
            HF_CUDA_CHECK(cudaMemcpyAsync(h_arg, d_argmax_, size_t(B - 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            if (out_top2_01 != nullptr) {
                HF_CUDA_CHECK(cudaMemcpyAsync(h_top2, d_top2_, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            }
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int i = 0; i < B - 1; ++i) out_block[i + 1] = h_arg[i];
            if (out_top2_01 != nullptr) {
                for (int i = 0; i < 4; ++i) out_top2_01[i] = h_top2[i];
            }
        }
        if (mtp1_override >= 0 && B >= 2) out_block[1] = mtp1_override;
    };

    if (use_graph && draft_graph_ != nullptr) {
        HF_CUDA_CHECK(cudaGraphLaunch(draft_graph_, stream));
        finish_outputs();
        return;
    }

    cudaGraph_t graph = nullptr;
    if (use_graph) {
        HF_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    }

    const bool use_q8in = df2_q8in_available() && (B >= 4 && B <= 16 && (H & 255) == 0 && std::getenv("NEFON_NO_Q8IN") == nullptr);
    const int32_t* d_plen_arg = use_graph ? d_past_len_ : nullptr;
    if (target_->embed_is_q4k_t16()) {
        ggml_q::launch_ggml_q4k_t16_embed_lookup(target_->embed_ptr(), d_tok_, d_res_, 1, target_->config().vocab_size, H, stream, target_->embed_is_q4k_t16_kmaj());
    } else {
        ggml_q::launch_ggml_embed_lookup(target_->embed_type(), target_->embed_ptr(), d_tok_, d_res_, 1, H, stream);
    }
    launch_mg_rmsnorm(d_res_, nullptr, d_res_, 1, H, rms_eps_, stream);
    mg_df2_init_block_x_kernel<<<B, 256, 0, stream>>>(d_res_, d_mask_embd_, d_x_, B, H);

    for (int l = 0; l < num_layers_; ++l) {
        const auto& lw = layers_[size_t(l)];

        if (use_q8in && lw.attn_conv_proj.type == 12) {
            launch_mg_rmsnorm_i8(d_x_, lw.attn_norm, d_x_i8_, d_x_scale_, d_x_sum_, B, H, rms_eps_, stream);
            const bool conv_ok = lw.attn_conv_proj.is_q4k_t16
                ? ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.attn_conv_proj.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                           d_dyn_, B, DYN, H, stream, lw.attn_conv_proj.is_q4k_t16_kmaj)
                : ggml_q::launch_ggml_q4k_linear_q8_in(lw.attn_conv_proj.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                       d_dyn_, B, DYN, H, stream);
            if (!conv_ok) {
                launch_mg_rmsnorm(d_x_, lw.attn_norm, d_x_norm_, B, H, rms_eps_, stream);
                linear(lw.attn_conv_proj, d_x_norm_, d_dyn_, B, stream);
            } else {
                launch_mg_rmsnorm(d_x_, lw.attn_norm, d_x_norm_, B, H, rms_eps_, stream);
            }
        } else {
            launch_mg_rmsnorm(d_x_, lw.attn_norm, d_x_norm_, B, H, rms_eps_, stream);
            linear(lw.attn_conv_proj, d_x_norm_, d_dyn_, B, stream);
        }
        mg_df2_conv_pre_kernel<<<B, 256, 0, stream>>>(d_x_norm_, d_dyn_, lw.attn_conv_base, d_conv_, B, H, conv_group_);

        if (use_q8in && lw.wq.type == 12 && lw.wk.type == 12 && lw.wv.type == 12) {
            launch_mg_f32_to_i8(d_conv_, d_x_i8_, d_x_scale_, d_x_sum_, B, H, stream);
            if (lw.wq.is_q4k_t16) {
                ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wq.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_q_, B, QD, H, stream, lw.wq.is_q4k_t16_kmaj);
            } else {
                ggml_q::launch_ggml_q4k_linear_q8_in(lw.wq.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_q_, B, QD, H, stream);
            }
            ggml_q::launch_ggml_q4k_pair_q8_in(lw.wk.ptr, lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                               d_k_, d_v_, B, KVD, H, stream);
        } else if (df2_q8in_available() && B >= 16 && lw.wq.type == 12 && lw.wk.type == 12 && lw.wv.type == 12 && (H & 63) == 0) {
            ggml_q::launch_f32_to_bf16(d_conv_, d_x_bf16_, size_t(B) * size_t(H), stream);
            ggml_q::launch_ggml_linear_bf16_in(lw.wq.type, lw.wq.ptr, d_x_bf16_, d_q_, B, QD, H,
                                               d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
            ggml_q::launch_ggml_linear_pair_bf16_in(lw.wk.type, lw.wk.ptr, lw.wv.type, lw.wv.ptr,
                                                    d_x_bf16_, d_k_, d_v_, B, KVD, H,
                                                    d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
        } else {
            linear(lw.wq, d_conv_, d_q_, B, stream);
            linear(lw.wk, d_conv_, d_k_, B, stream);
            linear(lw.wv, d_conv_, d_v_, B, stream);
        }

        launch_mg_q_norm_rope(d_q_, lw.q_norm, past_len, B, n_q_heads_, head_dim_, head_dim_,
                              rope_theta_, rms_eps_, true, true, stream, d_plen_arg);
        launch_mg_kv_norm_rope_store(d_k_, d_v_, lw.k_norm, lw.k_cache, lw.v_cache,
                                     past_len, B, n_kv_heads_, head_dim_, head_dim_,
                                     rope_theta_, rms_eps_, true, true, ring_cap_, stream, d_plen_arg);

        if (n_kv_heads_ > 0 && (n_q_heads_ / n_kv_heads_) == 4 && d_attn_partial_ != nullptr) {
            mg_df2_block_attn_gqa4_splitk_kernel<<<dim3(B, n_kv_heads_, 4), 128, 0, stream>>>(
                d_q_, lw.k_cache, lw.v_cache, d_attn_partial_, past_len, B, n_q_heads_, n_kv_heads_,
                swa_window_, ring_cap_, 4, d_plen_arg);
            mg_df2_block_attn_combine_kernel<<<dim3(B, n_q_heads_), 32, 0, stream>>>(
                d_attn_partial_, d_attn_out_, B, n_q_heads_, 4);
        } else {
            const int warps = B * n_q_heads_;
            mg_df2_block_attn_d128_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
                d_q_, lw.k_cache, lw.v_cache, d_attn_out_, past_len, B, n_q_heads_, n_kv_heads_, swa_window_, ring_cap_, d_plen_arg);
        }

        if (use_q8in && lw.wo.type == 12 && (QD & 255) == 0) {
            launch_mg_f32_to_i8(d_attn_out_, d_x_i8_, d_x_scale_, d_x_sum_, B, QD, stream);
            if (lw.wo.is_q4k_t16) {
                ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, B, H, QD, stream, lw.wo.is_q4k_t16_kmaj);
            } else {
                ggml_q::launch_ggml_q4k_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, B, H, QD, stream);
            }
        } else {
            linear(lw.wo, d_attn_out_, d_res_, B, stream);
        }
        mg_df2_conv_post_add_kernel<<<B, 256, 0, stream>>>(d_res_, d_dyn_, lw.attn_conv_base, d_x_, B, H, conv_group_);

        if (use_q8in && lw.ffn_conv_proj.type == 12) {
            launch_mg_rmsnorm_i8(d_x_, lw.ffn_norm, d_x_i8_, d_x_scale_, d_x_sum_, B, H, rms_eps_, stream);
            const bool fconv_ok = lw.ffn_conv_proj.is_q4k_t16
                ? ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.ffn_conv_proj.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                           d_dyn_, B, DYN, H, stream, lw.ffn_conv_proj.is_q4k_t16_kmaj)
                : ggml_q::launch_ggml_q4k_linear_q8_in(lw.ffn_conv_proj.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                       d_dyn_, B, DYN, H, stream);
            if (!fconv_ok) {
                launch_mg_rmsnorm(d_x_, lw.ffn_norm, d_x_norm_, B, H, rms_eps_, stream);
                linear(lw.ffn_conv_proj, d_x_norm_, d_dyn_, B, stream);
            } else {
                launch_mg_rmsnorm(d_x_, lw.ffn_norm, d_x_norm_, B, H, rms_eps_, stream);
            }
        } else {
            launch_mg_rmsnorm(d_x_, lw.ffn_norm, d_x_norm_, B, H, rms_eps_, stream);
            linear(lw.ffn_conv_proj, d_x_norm_, d_dyn_, B, stream);
        }
        mg_df2_conv_pre_kernel<<<B, 256, 0, stream>>>(d_x_norm_, d_dyn_, lw.ffn_conv_base, d_conv_, B, H, conv_group_);

        if (use_q8in && lw.ffn_gate.type == 12 && lw.ffn_up.type == 12 && lw.ffn_down.type == 12 && (FF & 255) == 0) {
            launch_mg_f32_to_i8(d_conv_, d_x_i8_, d_x_scale_, d_x_sum_, B, H, stream);
            if (lw.ffn_gate.is_q4k_t16 && lw.ffn_up.is_q4k_t16) {
                bool gus_ok = false;
                if (B <= 16 && lw.ffn_gate.is_q4k_t16_kmaj == lw.ffn_up.is_q4k_t16_kmaj) {
                    gus_ok = ggml_q::launch_ggml_q4k_t16_gate_up_silu_q8_in(
                        lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                        d_y_i8_, d_y_scale_, d_y_sum_, B, FF, H, stream, lw.ffn_gate.is_q4k_t16_kmaj);
                }
                if (!gus_ok) {
                    ggml_q::launch_ggml_q4k_t16_linear_q8_in(
                        lw.ffn_gate.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_gate_, B, FF, H, stream, lw.ffn_gate.is_q4k_t16_kmaj);
                    ggml_q::launch_ggml_q4k_t16_linear_q8_in(
                        lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_up_, B, FF, H, stream, lw.ffn_up.is_q4k_t16_kmaj);
                    launch_mg_silu_mul_i8(d_ffn_gate_, d_ffn_up_, d_y_i8_, d_y_scale_, d_y_sum_, B, FF, stream);
                }
            } else {
                ggml_q::launch_ggml_q4k_gate_up_silu_q8_in(lw.ffn_gate.ptr, lw.ffn_up.ptr,
                                                          d_x_i8_, d_x_scale_, d_x_sum_,
                                                          d_y_i8_, d_y_scale_, d_y_sum_, B, FF, H, stream);
            }
            if (lw.ffn_down.is_q4k_t16) {
                ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.ffn_down.ptr, d_y_i8_, d_y_scale_, d_y_sum_,
                                                         d_res_, B, H, FF, stream, lw.ffn_down.is_q4k_t16_kmaj);
            } else {
                ggml_q::launch_ggml_q4k_linear_q8_in(lw.ffn_down.ptr, d_y_i8_, d_y_scale_, d_y_sum_, d_res_, B, H, FF, stream);
            }
        } else if (df2_q8in_available() && B >= 9 && B <= 16 && lw.ffn_gate.type == 12 && lw.ffn_up.type == 12 && (H & 63) == 0) {
            ggml_q::launch_f32_to_bf16(d_conv_, d_x_bf16_, size_t(B) * size_t(H), stream);
            if (ggml_q::launch_ggml_q4k_gate_up_silu_wmma_bf16(
                    lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_bf16_, d_y_bf16_, B, FF, H, stream)) {
                ggml_q::launch_ggml_linear_bf16_in(lw.ffn_down.type, lw.ffn_down.ptr, d_y_bf16_, d_res_, B, H, FF,
                                                   d_w_bf16_, w_bf16_elems_, d_x_bf16_, cublas, stream);
            } else {
                linear(lw.ffn_gate, d_conv_, d_ffn_gate_, B, stream);
                linear(lw.ffn_up, d_conv_, d_ffn_up_, B, stream);
                launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(B) * size_t(FF), stream);
                linear(lw.ffn_down, d_ffn_gate_, d_res_, B, stream);
            }
        } else {
            bool gus_ok = false;
            if (df2_gfx12_q4k_enabled() &&
                lw.ffn_gate.type == 12 && lw.ffn_up.type == 12 &&
                !lw.ffn_gate.is_q4k_t16 && !lw.ffn_up.is_q4k_t16 &&
                lw.ffn_gate.rows == lw.ffn_up.rows && lw.ffn_gate.cols == lw.ffn_up.cols &&
                std::getenv("NEFON_NO_DF2_GFX12_GU_SILU") == nullptr) {
                const int max_act_gu = std::max({5 * H, QD, FF});
                gus_ok = ggml_q::launch_ggml_q4k_gate_up_silu_f16_gfx12(
                    lw.ffn_gate.ptr, lw.ffn_up.ptr, d_conv_, d_ffn_gate_,
                    B, FF, H, stream,
                    d_proj_partials_, 2000000, d_x_f16_, size_t(16) * size_t(max_act_gu));
            }
            if (gus_ok) {
                linear(lw.ffn_down, d_ffn_gate_, d_res_, B, stream);
            } else {
                linear(lw.ffn_gate, d_conv_, d_ffn_gate_, B, stream);
                linear(lw.ffn_up, d_conv_, d_ffn_up_, B, stream);
                launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(B) * size_t(FF), stream);
                linear(lw.ffn_down, d_ffn_gate_, d_res_, B, stream);
            }
        }
        mg_df2_conv_post_add_kernel<<<B, 256, 0, stream>>>(d_res_, d_dyn_, lw.ffn_conv_base, d_x_, B, H, conv_group_);
    }

    const int V = target_->config().vocab_size;
    const float ls = target_->config().logit_scale;
    const float ls_mult = (ls > 0.0f) ? ls : 1.0f;
    if (use_q8in && (B - 1) >= 4 && target_->output_type() == 12) {
        launch_mg_rmsnorm_i8(d_x_ + size_t(H), w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_, B - 1, H, rms_eps_, stream, ls_mult);
        if (target_->output_is_q4k_t16()) {
            ggml_q::launch_ggml_q4k_t16_linear_q8_in(target_->output_ptr(), d_x_i8_, d_x_scale_, d_x_sum_,
                                                     d_logits_, B - 1, V, H, stream, target_->output_is_q4k_t16_kmaj());
        } else {
            ggml_q::launch_ggml_q4k_linear_q8_in(target_->output_ptr(), d_x_i8_, d_x_scale_, d_x_sum_,
                                                 d_logits_, B - 1, V, H, stream);
        }
    } else {
        launch_mg_rmsnorm(d_x_ + size_t(H), w_out_norm_, d_x_norm_, B - 1, H, rms_eps_, stream);
        if (selector_ready_ && target_->is_exl3()) {
            linear(sel_hidden_, d_x_norm_, d_sel_h_, B - 1, stream);
        }
        if (ls != 1.0f && ls > 0.0f) {
            launch_mg_scale_f32(d_x_norm_, ls, size_t(B - 1) * size_t(H), stream);
        }
        if (target_->is_exl3()) {
            target_->output_exl3_logits_f16_to(d_x_norm_, reinterpret_cast<__half*>(d_logits_), B - 1, stream);
        } else if (target_->output_is_q4k_t16()) {
            ggml_q::launch_f32_to_bf16(d_x_norm_, d_x_bf16_, size_t(B - 1) * size_t(H), stream);
            ggml_q::launch_ggml_q4k_t16_linear_bf16_in(target_->output_ptr(), d_x_bf16_, d_logits_,
                                                       B - 1, V, H, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream, target_->output_is_q4k_t16_kmaj());
        } else {
            ggml_q::launch_ggml_linear(target_->output_type(), target_->output_ptr(), d_x_norm_, d_logits_,
                                       B - 1, V, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas, stream);
        }
    }
    if (target_->is_exl3()) {
        if (selector_ready_) {
            launch_mg_topk16_rows_f16(reinterpret_cast<const __half*>(d_logits_), B - 1, V, d_argmax_,
                                      d_cand_ids_, d_cand_vals_, d_topk_blk_ids_, d_topk_blk_vals_,
                                      stream, target_->logits_stride());
        } else {
            // Always fill the top-16 candidate plane here too: the
            // residual-acceptance path exports it as the draft proposal Q.
            // One extra cheap kernel per draft step, graph-capture safe.
            launch_mg_topk16_rows_f16(reinterpret_cast<const __half*>(d_logits_), B - 1, V, d_argmax_,
                                      d_cand_ids_, d_cand_vals_, d_topk_blk_ids_, d_topk_blk_vals_,
                                      stream, target_->logits_stride());
            launch_mg_top2_rows_f16(reinterpret_cast<const __half*>(d_logits_), std::min(2, B - 1), V, d_top2_, stream, target_->logits_stride());
        }
    } else {
        launch_mg_argmax_rows_f32(d_logits_, B - 1, V, d_argmax_, stream, target_->logits_stride());
        launch_mg_top2_rows_f32(d_logits_, std::min(2, B - 1), V, d_top2_, stream, target_->logits_stride());
    }

    if (use_graph) {
        HF_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        HF_CUDA_CHECK(cudaGraphInstantiate(&draft_graph_, graph, nullptr, nullptr, 0));
        HF_CUDA_CHECK(cudaGraphDestroy(graph));
        HF_CUDA_CHECK(cudaGraphLaunch(draft_graph_, stream));
    }

    finish_outputs();
}

} // namespace muse_glimmer
} // namespace hf
