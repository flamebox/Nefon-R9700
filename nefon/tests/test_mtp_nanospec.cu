// GPU unit test for Wave-3 W3-6: NanoSpec Sub-Vocab INT8 MTP LM-Head (arXiv:2605.26444).
//
// Uses synthetic EXL3 6-bpw weights (no model directory required) to verify:
//   1. NEFON_MTP_NANOSPEC=0 disabled noop + NEFON_MTP_NANOSPEC_CAP normalization/clamping.
//   2. W_eff chunked EXL3 dequant + rowwise symmetric INT8 quantization parity vs exact
//      launch_exl3_linear (6-bpw and 4-bpw) and VRAM footprint <= 6.05 MiB at cap=3072.
//   3. Static core seeding (0..255 + common tokens), O(1) dedup ingest_tokens, out-of-range
//      guarding, and FIFO ring eviction + wrap-around past cap while preserving [0..static_core).
//   4. launch_mtp_nanospec_argmax top-1 global token ID match vs CPU FP32 reference and exact
//      launch_exl3_linear across active_count=512, non-16-aligned active_count=523, and cap=3072
//      (including post-FIFO-eviction wrapped slots), plus clean destroy()/release().
//
// Needs a CUDA/HIP GPU; exit code 0 = all checks passed, 1 = failure.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "arena_allocator.cuh"
#include "hyperfold_config.hpp"
#include "kernel_contract.cuh"
#include "model_weights.cuh"
#include "mtp_nanospec.cuh"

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

inline uint32_t splitmix32(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

inline void wht128_cpu_inplace(float* v) {
    for (int len = 1; len < 128; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i) v[i] *= inv_sqrt128;
}

template <typename T>
struct GpuBuf {
    T* ptr = nullptr;
    size_t count = 0;

    explicit GpuBuf(size_t n) : count(n) {
        if (n > 0) {
            HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
        }
    }
    ~GpuBuf() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    }
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;

    void upload(const std::vector<T>& src, cudaStream_t stream) const {
        if (!src.empty()) {
            HF_CUDA_CHECK(cudaMemcpyAsync(ptr, src.data(), src.size() * sizeof(T),
                                          cudaMemcpyHostToDevice, stream));
        }
    }
    void download(std::vector<T>& dst, cudaStream_t stream) const {
        dst.resize(count);
        if (count > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(dst.data(), ptr, count * sizeof(T),
                                          cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
};

struct SyntheticExl3 {
    GpuBuf<uint16_t> trellis;
    GpuBuf<half>     suh;
    GpuBuf<half>     svh;
    std::vector<half> h_suh;
    std::vector<half> h_svh;
    Exl3Linear linear{};

    SyntheticExl3(int in_f, int out_f, int bits, uint32_t seed, cudaStream_t stream)
        : trellis(static_cast<size_t>(in_f / 16) * static_cast<size_t>(out_f / 16) * static_cast<size_t>(16 * bits)),
          suh(static_cast<size_t>(in_f)),
          svh(static_cast<size_t>(out_f)),
          h_suh(static_cast<size_t>(in_f)),
          h_svh(static_cast<size_t>(out_f))
    {
        std::vector<uint16_t> h_tr(trellis.count);
        for (size_t i = 0; i < h_tr.size(); ++i) {
            h_tr[i] = static_cast<uint16_t>(splitmix32(static_cast<uint32_t>(i) ^ (seed * 2654435761u)) >> 16);
        }
        for (int i = 0; i < in_f; ++i) {
            const uint32_t r = splitmix32(static_cast<uint32_t>(i) + seed * 97u);
            const float sign = (r & 1u) ? 1.0f : -1.0f;
            const float mag  = 0.5f + 0.5f * static_cast<float>((r >> 8) & 0xFFu) / 255.0f;
            h_suh[static_cast<size_t>(i)] = __float2half_rn(sign * mag);
        }
        for (int i = 0; i < out_f; ++i) {
            const uint32_t r = splitmix32(static_cast<uint32_t>(i) + seed * 193u + 17u);
            const float sign = (r & 1u) ? 1.0f : -1.0f;
            const float mag  = 0.25f + 0.75f * static_cast<float>((r >> 8) & 0xFFu) / 255.0f;
            h_svh[static_cast<size_t>(i)] = __float2half_rn(sign * mag);
        }

        trellis.upload(h_tr, stream);
        suh.upload(h_suh, stream);
        svh.upload(h_svh, stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        linear.trellis      = trellis.ptr;
        linear.suh          = suh.ptr;
        linear.svh          = svh.ptr;
        linear.in_features  = in_f;
        linear.out_features = out_f;
        linear.bits         = bits;
    }
};

// Compute CPU FP32 rotated input x_rot = WHT128(fp16(x) * fp16(suh)) matching GPU kernel.
std::vector<float> compute_cpu_x_rot(const std::vector<half>& h_x, const std::vector<half>& h_suh) {
    const int K = static_cast<int>(h_x.size());
    std::vector<float> x_rot(static_cast<size_t>(K));
    for (int i = 0; i < K; ++i) {
        const half prod = __float2half_rn(__half2float(h_x[static_cast<size_t>(i)]) *
                                          __half2float(h_suh[static_cast<size_t>(i)]));
        x_rot[static_cast<size_t>(i)] = __half2float(prod);
    }
    for (int b = 0; b < K; b += 128) {
        wht128_cpu_inplace(x_rot.data() + b);
    }
    return x_rot;
}

// Construct an FP16 input vector x such that WHT128(suh * x) strongly aligns with row `target_gid`
// of the quantized shadow table, giving a clean unambiguous top-1 winner for deterministic argmax tests.
std::vector<half> make_aligned_input_x(
    const MtpNanoSpecHead& head,
    const std::vector<half>& h_suh,
    int target_gid,
    uint32_t noise_seed
) {
    const int K = head.hidden_size;
    std::vector<float> target_rot(static_cast<size_t>(K));
    const int8_t* w_row = head.h_w_i8.data() + static_cast<size_t>(target_gid) * K;
    for (int k = 0; k < K; ++k) {
        const float noise = (static_cast<float>(splitmix32(static_cast<uint32_t>(k) ^ noise_seed) & 0xFFFFu)
                             / 32767.5f - 1.0f) * 0.05f;
        target_rot[static_cast<size_t>(k)] = static_cast<float>(w_row[k]) / 127.0f + noise;
    }
    // WHT-128 is its own inverse: x_pre = WHT128(target_rot), then x = x_pre / suh.
    for (int b = 0; b < K; b += 128) {
        wht128_cpu_inplace(target_rot.data() + b);
    }
    std::vector<half> h_x(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
        const float s = __half2float(h_suh[static_cast<size_t>(k)]);
        const float v = (std::fabs(s) > 1e-4f) ? (target_rot[static_cast<size_t>(k)] / s) : 0.0f;
        h_x[static_cast<size_t>(k)] = __float2half_rn(v);
    }
    return h_x;
}

std::vector<half> make_random_input_x(int K, uint32_t seed) {
    std::vector<half> h_x(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
        const uint32_t r = splitmix32(static_cast<uint32_t>(k) + seed * 1315423911u);
        const float v = (static_cast<float>(r & 0xFFFFu) / 32767.5f - 1.0f) * 0.8f;
        h_x[static_cast<size_t>(k)] = __float2half_rn(v);
    }
    return h_x;
}

int32_t cpu_fp32_active_argmax(
    const MtpNanoSpecHead& head,
    const std::vector<float>& x_rot,
    std::vector<float>* out_logits = nullptr
) {
    const int K = head.hidden_size;
    if (out_logits != nullptr) out_logits->resize(static_cast<size_t>(head.active_count));

    float best_v = -3.402823466e+38f;
    int32_t best_g = 0x7FFFFFFF;
    for (int slot = 0; slot < head.active_count; ++slot) {
        const int32_t gid = head.slot_to_global[static_cast<size_t>(slot)];
        const int8_t* w_row = head.h_w_i8.data() + static_cast<size_t>(gid) * K;
        const float sc = head.h_scales[static_cast<size_t>(gid)];
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
            acc += static_cast<double>(w_row[k]) * static_cast<double>(x_rot[static_cast<size_t>(k)]);
        }
        const float logit = static_cast<float>(acc * static_cast<double>(sc));
        if (out_logits != nullptr) (*out_logits)[static_cast<size_t>(slot)] = logit;
        if (logit > best_v || (logit == best_v && gid < best_g)) {
            best_v = logit;
            best_g = gid;
        }
    }
    return best_g;
}

bool verify_gpu_slots_match_host(const MtpNanoSpecHead& head, cudaStream_t stream) {
    const int n = head.active_count;
    const int K = head.hidden_size;
    std::vector<int32_t> g_a2g(static_cast<size_t>(n));
    std::vector<float>   g_sc(static_cast<size_t>(n));
    std::vector<int8_t>  g_w(static_cast<size_t>(n) * K);

    HF_CUDA_CHECK(cudaMemcpyAsync(g_a2g.data(), head.d_active_to_global,
                                  static_cast<size_t>(n) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(g_sc.data(), head.d_scales,
                                  static_cast<size_t>(n) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(g_w.data(), head.d_w_i8,
                                  static_cast<size_t>(n) * K * sizeof(int8_t),
                                  cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int s = 0; s < n; ++s) {
        const int32_t gid = head.slot_to_global[static_cast<size_t>(s)];
        if (gid < 0 || gid >= head.vocab_size) return false;
        if (head.global_to_slot[static_cast<size_t>(gid)] != s) return false;
        if (g_a2g[static_cast<size_t>(s)] != gid) return false;
        if (g_sc[static_cast<size_t>(s)] != head.h_scales[static_cast<size_t>(gid)]) return false;
        const int8_t* h_row = head.h_w_i8.data() + static_cast<size_t>(gid) * K;
        const int8_t* d_row = g_w.data() + static_cast<size_t>(s) * K;
        if (std::memcmp(h_row, d_row, static_cast<size_t>(K)) != 0) return false;
    }
    return true;
}

} // namespace

int main() {
    try {
        std::printf("== test_mtp_nanospec ==\n");

        // Ensure NEFON_MTP_NANOSPEC=0 is observed by the cached env toggle first!
        set_env("NEFON_MTP_NANOSPEC", "0");
        set_env("NEFON_MTP_NANOSPEC_CAP", "3072");

        cudaStream_t stream = nullptr;
        HF_CUDA_CHECK(cudaStreamCreate(&stream));

        constexpr int K = ModelConfig::HIDDEN_SIZE; // 2048
        constexpr int V = 4096;                     // > 3072 to test cap=3072 + FIFO wrap past cap
        constexpr int CAP = 3072;

        SyntheticExl3 synth_lm6(K, V, /*bits=*/6, /*seed=*/1337u, stream);
        GpuBuf<uint8_t> d_work(64ULL << 20);
        GpuBuf<float>   d_y_ref(V);
        GpuBuf<half>    d_x(K);
        GpuBuf<int32_t> d_out_tok(1);
        GpuBuf<float>   d_ns_scratch(MtpNanoSpecHead::SCRATCH_BYTES_MIN / sizeof(float));
        GpuBuf<float>   d_debug_logits(CAP);

        // ---- 1. NEFON_MTP_NANOSPEC=0 disabled noop + cap normalization ------------
        std::printf("-- 1. disabled noop & cap normalization --\n");
        {
            check(!mtp_nanospec_env_enabled(), "NEFON_MTP_NANOSPEC=0 env toggle defaults/reads disabled");
            check(mtp_nanospec_env_cap() == 3072, "NEFON_MTP_NANOSPEC_CAP default is 3072");
            check(mtp_nanospec_normalize_cap(0) == 3072 &&
                  mtp_nanospec_normalize_cap(-10) == 3072 &&
                  mtp_nanospec_normalize_cap(100) == 512 &&
                  mtp_nanospec_normalize_cap(512) == 512 &&
                  mtp_nanospec_normalize_cap(3000) == 2944 &&
                  mtp_nanospec_normalize_cap(3072) == 3072 &&
                  mtp_nanospec_normalize_cap(8192) == 8192 &&
                  mtp_nanospec_normalize_cap(99999) == 8192,
                  "cap normalization rounds to multiple of 128 and clamps [512, 8192]");

            MtpNanoSpecHead disabled_head;
            const bool built = build_mtp_nanospec_head(synth_lm6.linear, disabled_head, stream);
            const int64_t sample_ids[3] = {10, 20, 30};
            const int ingested = disabled_head.ingest_tokens(sample_ids, 3, stream);
            check(!built && !disabled_head.valid() &&
                  disabled_head.d_w_i8 == nullptr &&
                  disabled_head.d_scales == nullptr &&
                  disabled_head.d_active_to_global == nullptr &&
                  disabled_head.h_w_i8.empty() &&
                  disabled_head.gpu_vram_bytes() == 0 &&
                  ingested == 0,
                  "NEFON_MTP_NANOSPEC=0 build_mtp_nanospec_head is a zero-alloc noop");
        }

        // ---- 2. W_eff dequant + rowwise INT8 quant parity vs exact launch_exl3_linear ----
        std::printf("-- 2. W_eff dequant + INT8 parity vs launch_exl3_linear (6-bpw & 4-bpw) --\n");
        MtpNanoSpecHead head;
        const bool built_ok = build_mtp_nanospec_head(
            synth_lm6.linear, head, stream, /*cap_override=*/CAP, /*force_enable=*/true, /*core_override=*/512);
        check(built_ok && head.valid() && head.vocab_size == V && head.hidden_size == K && head.cap == CAP,
              "build_mtp_nanospec_head constructs valid head (V=4096, K=2048, cap=3072)");

        const size_t w_i8_bytes = static_cast<size_t>(head.cap) * static_cast<size_t>(head.hidden_size);
        check(w_i8_bytes == (6ULL << 20) && head.gpu_vram_bytes() <= (6ULL << 20) + 65536ULL,
              "active GPU sub-vocab weight table is 6.0 MiB at cap=3072 (<= 6.06 MiB total)");

        {
            const std::vector<half> h_x = make_random_input_x(K, 42u);
            d_x.upload(h_x, stream);
            launch_exl3_linear(d_x.ptr, d_work.ptr, synth_lm6.linear, d_y_ref.ptr, nullptr, 1, stream);
            std::vector<float> y_exl3;
            d_y_ref.download(y_exl3, stream);

            const std::vector<float> x_rot = compute_cpu_x_rot(h_x, synth_lm6.h_suh);
            double dot_xy = 0.0, norm_x = 0.0, norm_y = 0.0, sq_err = 0.0;
            for (int n = 0; n < V; ++n) {
                const int8_t* w_row = head.h_w_i8.data() + static_cast<size_t>(n) * K;
                const float sc = head.h_scales[static_cast<size_t>(n)];
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(w_row[k]) * static_cast<double>(x_rot[static_cast<size_t>(k)]);
                }
                const double y_q = acc * static_cast<double>(sc);
                const double y_r = static_cast<double>(y_exl3[static_cast<size_t>(n)]);
                dot_xy += y_q * y_r;
                norm_x += y_q * y_q;
                norm_y += y_r * y_r;
                const double diff = y_q - y_r;
                sq_err += diff * diff;
            }
            const double cos_sim  = dot_xy / (std::sqrt(norm_x) * std::sqrt(norm_y) + 1e-12);
            const double rel_rmse = std::sqrt(sq_err / (norm_y + 1e-12));
            std::printf("    6-bpw W_eff INT8 vs EXL3 exact: cos_sim=%.6f rel_rmse=%.5f\n", cos_sim, rel_rmse);
            check(cos_sim > 0.9995 && rel_rmse < 0.025,
                  "6-bpw W_eff dequant + INT8 shadow matches launch_exl3_linear (cos>0.9995, rel_rmse<0.025)");
        }

        // Also verify 4-bpw chunked dequant path parity on a compact synthetic matrix.
        {
            constexpr int V4 = 512;
            SyntheticExl3 synth_lm4(K, V4, /*bits=*/4, /*seed=*/2025u, stream);
            MtpNanoSpecHead head4;
            const bool ok4 = build_mtp_nanospec_head(
                synth_lm4.linear, head4, stream, /*cap_override=*/512, /*force_enable=*/true);
            const std::vector<half> h_x = make_random_input_x(K, 99u);
            d_x.upload(h_x, stream);
            GpuBuf<float> d_y4(V4);
            launch_exl3_linear(d_x.ptr, d_work.ptr, synth_lm4.linear, d_y4.ptr, nullptr, 1, stream);
            std::vector<float> y4;
            d_y4.download(y4, stream);
            const std::vector<float> x_rot = compute_cpu_x_rot(h_x, synth_lm4.h_suh);
            double dot_xy = 0.0, norm_x = 0.0, norm_y = 0.0;
            for (int n = 0; n < V4; ++n) {
                const int8_t* w_row = head4.h_w_i8.data() + static_cast<size_t>(n) * K;
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(w_row[k]) * static_cast<double>(x_rot[static_cast<size_t>(k)]);
                }
                const double y_q = acc * static_cast<double>(head4.h_scales[static_cast<size_t>(n)]);
                const double y_r = static_cast<double>(y4[static_cast<size_t>(n)]);
                dot_xy += y_q * y_r;
                norm_x += y_q * y_q;
                norm_y += y_r * y_r;
            }
            const double cos4 = dot_xy / (std::sqrt(norm_x) * std::sqrt(norm_y) + 1e-12);
            check(ok4 && cos4 > 0.9995, "4-bpw W_eff chunked dequant + INT8 shadow matches launch_exl3_linear");
            head4.destroy();
        }

        // ---- 3. Static core seeding + active_count=512 GPU argmax parity ----------
        std::printf("-- 3. static core seeding & active_count=512 argmax parity --\n");
        {
            check(head.static_core_count == 512 && head.active_count == 512 && head.fifo_cursor == 512,
                  "seed_static_core initializes 512 static core slots and fifo_cursor=512");
            bool core_ok = true;
            for (int t = 0; t < 256; ++t) {
                const int32_t slot = head.global_to_slot[static_cast<size_t>(t)];
                if (slot < 0 || slot >= 512 || head.slot_to_global[static_cast<size_t>(slot)] != t) {
                    core_ok = false;
                    break;
                }
            }
            check(core_ok && verify_gpu_slots_match_host(head, stream),
                  "0..255 byte/ASCII core tokens resident and GPU buffers match host shadow");

            // Test argmax at active_count = 512 with aligned core token (gid=197) + random x.
            const std::vector<half> h_x_core = make_aligned_input_x(head, synth_lm6.h_suh, /*target_gid=*/197, 77u);
            d_x.upload(h_x_core, stream);
            launch_mtp_nanospec_argmax(d_x.ptr, synth_lm6.linear, head, d_out_tok.ptr,
                                       d_ns_scratch.ptr, stream, d_debug_logits.ptr);
            std::vector<int32_t> gpu_tok;
            d_out_tok.download(gpu_tok, stream);
            std::vector<float> gpu_logits;
            d_debug_logits.download(gpu_logits, stream);

            const std::vector<float> x_rot_core = compute_cpu_x_rot(h_x_core, synth_lm6.h_suh);
            std::vector<float> cpu_logits;
            const int32_t cpu_tok = cpu_fp32_active_argmax(head, x_rot_core, &cpu_logits);

            launch_exl3_linear(d_x.ptr, d_work.ptr, synth_lm6.linear, d_y_ref.ptr, nullptr, 1, stream);
            std::vector<float> y_exl3;
            d_y_ref.download(y_exl3, stream);
            float exl3_best_v = -3.402823466e+38f;
            int32_t exl3_best_g = -1;
            for (int s = 0; s < head.active_count; ++s) {
                const int32_t g = head.slot_to_global[static_cast<size_t>(s)];
                if (y_exl3[static_cast<size_t>(g)] > exl3_best_v) {
                    exl3_best_v = y_exl3[static_cast<size_t>(g)];
                    exl3_best_g = g;
                }
            }
            double dot_lg = 0.0, n_g = 0.0, n_c = 0.0;
            for (int s = 0; s < head.active_count; ++s) {
                dot_lg += static_cast<double>(gpu_logits[static_cast<size_t>(s)]) * cpu_logits[static_cast<size_t>(s)];
                n_g    += static_cast<double>(gpu_logits[static_cast<size_t>(s)]) * gpu_logits[static_cast<size_t>(s)];
                n_c    += static_cast<double>(cpu_logits[static_cast<size_t>(s)]) * cpu_logits[static_cast<size_t>(s)];
            }
            const double cos_lg = dot_lg / (std::sqrt(n_g) * std::sqrt(n_c) + 1e-12);
            check(gpu_tok[0] == 197 && cpu_tok == 197 && exl3_best_g == 197 && cos_lg > 0.999,
                  "active_count=512 GPU argmax matches CPU FP32 & EXL3 exact top-1 (gid=197)");
        }

        // ---- 4. O(1) dedup, non-16-aligned tail, and FIFO eviction/wrap-around ----
        std::printf("-- 4. O(1) dedup, non-16-aligned tail, and FIFO eviction/wrap-around --\n");
        {
            // Out-of-range and already-present static core tokens -> 0 writes.
            const int64_t noop_ids[] = {-5, -1, 0, 42, 255, 511, V, V + 99};
            const int w0 = head.ingest_tokens(noop_ids, 8, stream);
            check(w0 == 0 && head.active_count == 512 && head.fifo_cursor == 512,
                  "ingest_tokens ignores invalid/cached tokens with 0 writes");

            // Batch with intra-call duplicates -> inserts exactly 11 new tokens (active_count = 523, non-multiple of 16!).
            const int64_t dup_ids[] = {1000, 1001, 1000, 1002, 42, 1003, 1004, 1005,
                                       1006, 1007, 1008, 1009, 1010, 1003, 1010};
            const int w1 = head.ingest_tokens(dup_ids, 15, stream);
            const int w2 = head.ingest_tokens(dup_ids, 15, stream);
            check(w1 == 11 && w2 == 0 && head.active_count == 523 && verify_gpu_slots_match_host(head, stream),
                  "ingest_tokens deduplicates intra-call & repeat batches (active_count=523)");

            // Verify non-16-aligned tail slot (slot 522 -> gid 1010) wins argmax cleanly!
            const std::vector<half> h_x_tail = make_aligned_input_x(head, synth_lm6.h_suh, /*target_gid=*/1010, 88u);
            d_x.upload(h_x_tail, stream);
            launch_mtp_nanospec_argmax(d_x.ptr, synth_lm6.linear, head, d_out_tok.ptr,
                                       d_ns_scratch.ptr, stream);
            std::vector<int32_t> gpu_tok;
            d_out_tok.download(gpu_tok, stream);
            const int32_t cpu_tok = cpu_fp32_active_argmax(head, compute_cpu_x_rot(h_x_tail, synth_lm6.h_suh));
            check(gpu_tok[0] == 1010 && cpu_tok == 1010,
                  "non-16-aligned active_count=523 tail slot (gid=1010) argmax matches CPU FP32");

            // Fill remaining dynamic slots up to cap=3072, then push 400 more unique tokens past cap!
            // Existing dynamic tokens are 1000..1010 (11 tokens). Dynamic capacity is 3072 - 512 = 2560.
            // Push tokens 1011 .. 3959 (2949 new tokens -> fills 2549 to reach cap, then evicts 400 oldest!).
            std::vector<int64_t> fill_and_evict;
            fill_and_evict.reserve(2949);
            for (int64_t t = 1011; t < 1011 + 2949; ++t) {
                fill_and_evict.push_back(t);
            }
            const int w3 = head.ingest_tokens(fill_and_evict.data(),
                                              static_cast<int>(fill_and_evict.size()), stream);
            check(w3 == 2949 && head.active_count == CAP && head.fifo_cursor == 512 + 400,
                  "FIFO ring fills to cap=3072 and advances fifo_cursor to 912 after 400 evictions");

            // Check static core [0..512) preserved intact!
            bool core_preserved = true;
            for (int s = 0; s < 512; ++s) {
                const int32_t gid = head.slot_to_global[static_cast<size_t>(s)];
                if (gid != s || head.global_to_slot[static_cast<size_t>(gid)] != s) {
                    core_preserved = false;
                    break;
                }
            }
            // Check oldest 400 dynamic tokens (1000..1399) were evicted!
            bool evicted_ok = true;
            for (int t = 1000; t < 1400; ++t) {
                if (head.global_to_slot[static_cast<size_t>(t)] != -1) {
                    evicted_ok = false;
                    break;
                }
            }
            // Check newest 400 dynamic tokens (3560..3959) occupy [512..912)!
            bool newest_ok = true;
            for (int i = 0; i < 400; ++i) {
                const int32_t expected_gid = 3560 + i;
                const int slot = 512 + i;
                if (head.slot_to_global[static_cast<size_t>(slot)] != expected_gid ||
                    head.global_to_slot[static_cast<size_t>(expected_gid)] != slot) {
                    newest_ok = false;
                    break;
                }
            }
            check(core_preserved && evicted_ok && newest_ok && verify_gpu_slots_match_host(head, stream),
                  "FIFO eviction preserves [0..512) static core, evicts 1000..1399, places 3560..3959 on GPU");

            // Exercise wrap-around across cap boundary in a single ingest_tokens call:
            // Advance cursor near end of ring, then ingest a batch that spans [cap-30 .. cap) + [512 .. 512+50).
            std::vector<int64_t> wrap_batch;
            // Re-insert evicted tokens 1000..1399 and remaining unused tokens 512..999 & 3960..4095!
            // First push enough unique evicted tokens to move fifo_cursor from 912 to 3042 (2130 tokens).
            // Available uncached tokens: 512..999 (488) + 1000..1399 (400) + 3960..4095 (136) = 1024 tokens;
            // pushing 1024 + another 1106 newly-evicted tokens moves fifo_cursor cleanly past 3072!
            for (int64_t t = 512; t < 1000; ++t) wrap_batch.push_back(t);       // 488
            for (int64_t t = 1000; t < 1400; ++t) wrap_batch.push_back(t);      // 400
            for (int64_t t = 3960; t < 4096; ++t) wrap_batch.push_back(t);      // 136 -> total 1024 -> cursor=1936
            const int w_mid = head.ingest_tokens(wrap_batch.data(), static_cast<int>(wrap_batch.size()), stream);
            check(w_mid == 1024 && head.fifo_cursor == 1936,
                  "mid-ring batch advances fifo_cursor to 1936");

            // Now tokens 1400..2423 were just evicted by the 1024 writes! Push 1200 tokens (1400..2599):
            // Note 1400..2423 (1024) are uncached, and as they insert they evict slots 1936..2959 (tokens 2424..3447),
            // so 2424..2599 (176) are ALSO evicted right before being re-inserted, wrapping cursor:
            // (1936 - 512 + 1200) % 2560 + 512 = 64 + 512 = 576!
            std::vector<int64_t> cross_wrap;
            cross_wrap.reserve(1200);
            for (int64_t t = 1400; t < 2600; ++t) cross_wrap.push_back(t);
            const int w_wrap = head.ingest_tokens(cross_wrap.data(), static_cast<int>(cross_wrap.size()), stream);
            check(w_wrap == 1200 && head.active_count == CAP && head.fifo_cursor == 576 &&
                  verify_gpu_slots_match_host(head, stream),
                  "single-call wrap-around across cap->static_core updates GPU & host identically (cursor=576)");
        }

        // ---- 5. cap=3072 GPU argmax parity vs CPU FP32 & exact EXL3 ---------------
        std::printf("-- 5. cap=3072 GPU argmax parity vs CPU FP32 & EXL3 --\n");
        {
            // Test 5a: aligned target in wrapped dynamic slot (slot 550 -> gid at slot_to_global[550])
            const int32_t target_dyn = head.slot_to_global[550];
            const std::vector<half> h_x_dyn = make_aligned_input_x(head, synth_lm6.h_suh, target_dyn, 314u);
            d_x.upload(h_x_dyn, stream);
            launch_mtp_nanospec_argmax(d_x.ptr, synth_lm6.linear, head, d_out_tok.ptr,
                                       d_ns_scratch.ptr, stream, d_debug_logits.ptr);
            std::vector<int32_t> gpu_tok;
            d_out_tok.download(gpu_tok, stream);
            std::vector<float> gpu_logits;
            d_debug_logits.download(gpu_logits, stream);

            const std::vector<float> x_rot_dyn = compute_cpu_x_rot(h_x_dyn, synth_lm6.h_suh);
            std::vector<float> cpu_logits;
            const int32_t cpu_tok = cpu_fp32_active_argmax(head, x_rot_dyn, &cpu_logits);

            launch_exl3_linear(d_x.ptr, d_work.ptr, synth_lm6.linear, d_y_ref.ptr, nullptr, 1, stream);
            std::vector<float> y_exl3;
            d_y_ref.download(y_exl3, stream);
            float exl3_best_v = -3.402823466e+38f;
            int32_t exl3_best_g = -1;
            for (int s = 0; s < head.active_count; ++s) {
                const int32_t g = head.slot_to_global[static_cast<size_t>(s)];
                if (y_exl3[static_cast<size_t>(g)] > exl3_best_v) {
                    exl3_best_v = y_exl3[static_cast<size_t>(g)];
                    exl3_best_g = g;
                }
            }

            check(gpu_tok[0] == target_dyn && cpu_tok == target_dyn && exl3_best_g == target_dyn,
                  "cap=3072 wrapped dynamic slot argmax matches CPU FP32 & EXL3 exact top-1");

            // Test 5b: aligned target in last slot (slot 3071)
            const int32_t target_last = head.slot_to_global[CAP - 1];
            const std::vector<half> h_x_last = make_aligned_input_x(head, synth_lm6.h_suh, target_last, 271u);
            d_x.upload(h_x_last, stream);
            launch_mtp_nanospec_argmax(d_x.ptr, synth_lm6.linear, head, d_out_tok.ptr,
                                       d_ns_scratch.ptr, stream);
            d_out_tok.download(gpu_tok, stream);
            const int32_t cpu_last = cpu_fp32_active_argmax(head, compute_cpu_x_rot(h_x_last, synth_lm6.h_suh));
            check(gpu_tok[0] == target_last && cpu_last == target_last,
                  "cap=3072 final slot (3071) argmax matches CPU FP32 top-1");

            // Test 5c: random x vectors — verify high logit correlation and top-1 agreement vs CPU FP32.
            int rand_agree = 0;
            int rand_clear = 0;
            double min_cos = 1.0;
            for (int trial = 0; trial < 8; ++trial) {
                const std::vector<half> h_xr = make_random_input_x(K, 500u + static_cast<uint32_t>(trial));
                d_x.upload(h_xr, stream);
                launch_mtp_nanospec_argmax(d_x.ptr, synth_lm6.linear, head, d_out_tok.ptr,
                                           d_ns_scratch.ptr, stream, d_debug_logits.ptr);
                d_out_tok.download(gpu_tok, stream);
                d_debug_logits.download(gpu_logits, stream);

                std::vector<float> cpu_lr;
                const int32_t cpu_r = cpu_fp32_active_argmax(head, compute_cpu_x_rot(h_xr, synth_lm6.h_suh), &cpu_lr);

                double d_gc = 0.0, ng = 0.0, nc = 0.0;
                float top1 = -3.402823466e+38f, top2 = -3.402823466e+38f;
                for (int s = 0; s < CAP; ++s) {
                    const float lg = gpu_logits[static_cast<size_t>(s)];
                    const float lc = cpu_lr[static_cast<size_t>(s)];
                    d_gc += static_cast<double>(lg) * lc;
                    ng   += static_cast<double>(lg) * lg;
                    nc   += static_cast<double>(lc) * lc;
                    if (lc > top1) { top2 = top1; top1 = lc; }
                    else if (lc > top2) { top2 = lc; }
                }
                const double c = d_gc / (std::sqrt(ng) * std::sqrt(nc) + 1e-12);
                if (c < min_cos) min_cos = c;
                if (top1 - top2 > 0.05f * std::fabs(top1)) {
                    ++rand_clear;
                    if (gpu_tok[0] == cpu_r) ++rand_agree;
                }
            }
            std::printf("    cap=3072 random x (8 trials): min_cos=%.6f clear_top1=%d/%d\n",
                        min_cos, rand_agree, rand_clear);
            check(min_cos > 0.999 && rand_agree == rand_clear,
                  "cap=3072 random inputs achieve cos>0.999 and 100% clear-margin top-1 match vs CPU FP32");
        }

        // ---- 6. Clean destroy()/release() idempotency -----------------------------
        std::printf("-- 6. destroy()/release() cleanup --\n");
        {
            head.destroy();
            head.release(); // idempotent second call
            check(!head.valid() && head.d_w_i8 == nullptr && head.d_scales == nullptr &&
                  head.d_active_to_global == nullptr && head.h_w_i8.empty() &&
                  head.h_scales.empty() && head.global_to_slot.empty() &&
                  head.slot_to_global.empty() && head.gpu_vram_bytes() == 0,
                  "destroy()/release() frees all host shadow & GPU buffers idempotently");
        }

        // ---- 7. Scaled default static core (cap=3072 -> 1536, cap=6144 -> 2048) ---
        std::printf("-- 7. scaled default static core seeding & argmax parity --\n");
        {
            check(mtp_nanospec_default_core(3072) == 1536 &&
                  mtp_nanospec_default_core(6144) == 2048,
                  "mtp_nanospec_default_core returns 1536 for cap=3072 and 2048 for cap=6144");
            MtpNanoSpecHead scaled_head;
            const bool scaled_ok = build_mtp_nanospec_head(
                synth_lm6.linear, scaled_head, stream, /*cap_override=*/3072,
                /*force_enable=*/true, /*core_override=*/-1);
            check(scaled_ok && scaled_head.valid() &&
                  scaled_head.static_core_count == 1536 &&
                  scaled_head.active_count == 1536 &&
                  scaled_head.fifo_cursor == 1536 &&
                  verify_gpu_slots_match_host(scaled_head, stream),
                  "default core_override=-1 at cap=3072 seeds 1536 static slots matching GPU/host");
            const std::vector<half> h_x_sc = make_aligned_input_x(scaled_head, synth_lm6.h_suh, /*target_gid=*/1400, 314u);
            d_x.upload(h_x_sc, stream);
            launch_mtp_nanospec_argmax(d_x.ptr, synth_lm6.linear, scaled_head, d_out_tok.ptr,
                                       d_ns_scratch.ptr, stream);
            std::vector<int32_t> gpu_tok;
            d_out_tok.download(gpu_tok, stream);
            const int32_t cpu_tok = cpu_fp32_active_argmax(scaled_head, compute_cpu_x_rot(h_x_sc, synth_lm6.h_suh));
            check(gpu_tok[0] == 1400 && cpu_tok == 1400,
                  "scaled core=1536 GPU argmax matches CPU FP32 for BPE merge token gid=1400");
            scaled_head.destroy();
        }

        HF_CUDA_CHECK(cudaStreamDestroy(stream));

        std::printf("== test_mtp_nanospec: %d passed, %d failed ==\n", g_pass, g_fail);
        return (g_fail == 0) ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_mtp_nanospec exception: %s\n", e.what());
        return 1;
    }
}
