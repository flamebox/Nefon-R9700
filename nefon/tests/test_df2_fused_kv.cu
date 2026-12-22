// Parity test for the fused DFlash2 Q8 K/V projection
// (k_q4df2_gemm_kv_q8_dp4a / Qwen4DFlash2::ingest_taps).
// Runs M = 1..8 through the production fused dispatch (one shared activation
// quant + one K/V GEMM launch) and compares against the baseline separate
// quant + gemm path for K and V: max_abs_diff < 1e-3.
#include "qwen4_dflash2.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using hf::Qwen4DFlash2;

constexpr int N = Qwen4DFlash2::H_KV * Qwen4DFlash2::HEAD_DIM; // 256
constexpr int K = Qwen4DFlash2::H;                              // 2048

uint16_t f32_to_bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

#define CHECK_CUDA(expr)                                                                      \
    do {                                                                                      \
        cudaError_t _e = (expr);                                                              \
        if (_e != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n", int(_e),                \
                         cudaGetErrorString(_e), __FILE__, __LINE__, #expr);                  \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

double max_abs_err(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    double err = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        err = std::max(err, std::fabs(double(bf16_bits_to_f32(a[i])) - double(bf16_bits_to_f32(b[i]))));
    }
    return err;
}

} // namespace

int main() {
    std::mt19937 rng(0xD2F0A5A1u);
    std::uniform_real_distribution<float> adist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> sdist(0.005f, 0.02f);
    std::uniform_int_distribution<int> wdist(-64, 64);

    constexpr int kMaxM = 8;
    const int k32 = K / 32;

    std::vector<uint16_t> h_a(size_t(kMaxM) * K);
    for (auto& x : h_a) x = f32_to_bf16_bits(adist(rng));

    std::vector<int8_t> h_wk(size_t(N) * K), h_wv(size_t(N) * K);
    std::vector<uint16_t> h_sk(size_t(N) * k32), h_sv(size_t(N) * k32);
    for (auto& x : h_wk) x = int8_t(wdist(rng));
    for (auto& x : h_wv) x = int8_t(wdist(rng));
    for (auto& x : h_sk) x = f32_to_bf16_bits(sdist(rng));
    for (auto& x : h_sv) x = f32_to_bf16_bits(sdist(rng));

    __nv_bfloat16* d_a = nullptr;
    int8_t* d_aq = nullptr;
    float* d_as = nullptr;
    int8_t* d_wk = nullptr;
    int8_t* d_wv = nullptr;
    __nv_bfloat16* d_sk = nullptr;
    __nv_bfloat16* d_sv = nullptr;
    __nv_bfloat16* d_ck_fused = nullptr;
    __nv_bfloat16* d_cv_fused = nullptr;
    __nv_bfloat16* d_ck_base = nullptr;
    __nv_bfloat16* d_cv_base = nullptr;

    CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_aq, size_t(kMaxM) * K * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&d_as, size_t(kMaxM) * k32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_wk, h_wk.size() * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&d_wv, h_wv.size() * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&d_sk, h_sk.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_sv, h_sv.size() * sizeof(__nv_bfloat16)));
    const size_t out_elems = size_t(kMaxM) * N;
    CHECK_CUDA(cudaMalloc(&d_ck_fused, out_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cv_fused, out_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ck_base, out_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cv_base, out_elems * sizeof(__nv_bfloat16)));

    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wk, h_wk.data(), h_wk.size() * sizeof(int8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wv, h_wv.data(), h_wv.size() * sizeof(int8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sk, h_sk.data(), h_sk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sv, h_sv.data(), h_sv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    bool ok = true;
    cudaStream_t stream = nullptr;
    for (int M = 1; M <= kMaxM; ++M) {
        CHECK_CUDA(cudaMemset(d_ck_fused, 0, out_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_cv_fused, 0, out_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_ck_base, 0, out_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_cv_base, 0, out_elems * sizeof(__nv_bfloat16)));

        hf::test_launch_df2_kv_q8(
            d_a, d_aq, d_as,
            d_wk, d_sk, d_ck_fused,
            d_wv, d_sv, d_cv_fused,
            M, N, K, true, stream);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());

        hf::test_launch_df2_kv_q8(
            d_a, d_aq, d_as,
            d_wk, d_sk, d_ck_base,
            d_wv, d_sv, d_cv_base,
            M, N, K, false, stream);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());

        const size_t elems = size_t(M) * N;
        std::vector<uint16_t> ck_f(elems), cv_f(elems), ck_b(elems), cv_b(elems);
        CHECK_CUDA(cudaMemcpy(ck_f.data(), d_ck_fused, elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(cv_f.data(), d_cv_fused, elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ck_b.data(), d_ck_base, elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(cv_b.data(), d_cv_base, elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        const double err_k = max_abs_err(ck_f, ck_b);
        const double err_v = max_abs_err(cv_f, cv_b);
        bool nonzero = false;
        for (size_t i = 0; i < elems; ++i) {
            if (bf16_bits_to_f32(ck_f[i]) != 0.0f || bf16_bits_to_f32(cv_f[i]) != 0.0f) {
                nonzero = true;
                break;
            }
        }
        const bool case_ok = err_k < 1e-3 && err_v < 1e-3 && nonzero;
        std::printf("  M=%d K max_abs_diff=%.3e V max_abs_diff=%.3e %s\n",
                    M, err_k, err_v, case_ok ? "ok" : "FAIL");
        ok &= case_ok;
    }

    CHECK_CUDA(cudaFree(d_a));
    CHECK_CUDA(cudaFree(d_aq));
    CHECK_CUDA(cudaFree(d_as));
    CHECK_CUDA(cudaFree(d_wk));
    CHECK_CUDA(cudaFree(d_wv));
    CHECK_CUDA(cudaFree(d_sk));
    CHECK_CUDA(cudaFree(d_sv));
    CHECK_CUDA(cudaFree(d_ck_fused));
    CHECK_CUDA(cudaFree(d_cv_fused));
    CHECK_CUDA(cudaFree(d_ck_base));
    CHECK_CUDA(cudaFree(d_cv_base));

    if (!ok) {
        std::fprintf(stderr, "FAIL: test_df2_fused_kv\n");
        return 1;
    }
    std::printf("PASS: test_df2_fused_kv\n");
    return 0;
}
