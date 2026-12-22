// Parity test for the fused PLE key/value projection decode kernel
// (ple_key_val_proj_decode_kernel<M> in csrc/attention/ple_engram.cu).
// Runs M = 1, 2, 4, 6, 7, 8 through the production dispatch and compares against
// an independent CPU FP32 reference: max_abs_err < 1e-3 for both key and value.
#include "kernel_contract.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

constexpr int K  = hf::ModelConfig::PLE_EMBED_DIM; // 2048
constexpr int NK = hf::ModelConfig::HC_FLAT_DIM;    // 8192 (key rows)
constexpr int NV = hf::ModelConfig::HIDDEN_SIZE;    // 2048 (value rows)

// Independent CPU reference: plain sequential FP32 dot products.
void reference_proj(const std::vector<half>& emb, const std::vector<half>& w,
                    int rows, int m, float* out) {
    for (int r = 0; r < rows; ++r) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += __half2float(emb[static_cast<size_t>(m) * K + k]) *
                   __half2float(w[static_cast<size_t>(r) * K + k]);
        }
        out[static_cast<size_t>(m) * rows + r] = acc;
    }
}

double max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    double err = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        err = std::max(err, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return err;
}

template <int M>
bool check_case(const std::vector<half>& h_key_w, const std::vector<half>& h_val_w,
                const half* d_key_w, const half* d_val_w, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<half> h_emb(static_cast<size_t>(M) * K);
    for (auto& x : h_emb) x = __float2half(dist(rng));

    std::vector<float> h_ref_k(static_cast<size_t>(M) * NK);
    std::vector<float> h_ref_v(static_cast<size_t>(M) * NV);
    for (int m = 0; m < M; ++m) {
        reference_proj(h_emb, h_key_w, NK, m, h_ref_k.data());
        reference_proj(h_emb, h_val_w, NV, m, h_ref_v.data());
    }

    half* d_emb = nullptr;
    float* d_key = nullptr;
    float* d_val = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_emb, h_emb.size() * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_key, h_ref_k.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_val, h_ref_v.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(half), cudaMemcpyHostToDevice));

    hf::test_launch_ple_key_val_proj_decode(d_emb, d_key_w, d_val_w, d_key, d_val, M, 0);
    HF_CUDA_CHECK(cudaGetLastError());
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_key(h_ref_k.size());
    std::vector<float> h_val(h_ref_v.size());
    HF_CUDA_CHECK(cudaMemcpy(h_key.data(), d_key, h_key.size() * sizeof(float), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_val.data(), d_val, h_val.size() * sizeof(float), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaFree(d_emb));
    HF_CUDA_CHECK(cudaFree(d_key));
    HF_CUDA_CHECK(cudaFree(d_val));

    const double err_k = max_abs_err(h_key, h_ref_k);
    const double err_v = max_abs_err(h_val, h_ref_v);
    const bool ok = err_k < 1e-3 && err_v < 1e-3;
    std::printf("  M=%d key max_abs_err=%.3e value max_abs_err=%.3e %s\n",
                M, err_k, err_v, ok ? "ok" : "FAIL");
    return ok;
}

} // namespace

int main() {
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<half> h_key_w(static_cast<size_t>(NK) * K);
    std::vector<half> h_val_w(static_cast<size_t>(NV) * K);
    for (auto& x : h_key_w) x = __float2half(dist(rng));
    for (auto& x : h_val_w) x = __float2half(dist(rng));

    half* d_key_w = nullptr;
    half* d_val_w = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_key_w, h_key_w.size() * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_val_w, h_val_w.size() * sizeof(half)));
    HF_CUDA_CHECK(cudaMemcpy(d_key_w, h_key_w.data(), h_key_w.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_val_w, h_val_w.data(), h_val_w.size() * sizeof(half), cudaMemcpyHostToDevice));

    bool ok = true;
    ok &= check_case<1>(h_key_w, h_val_w, d_key_w, d_val_w, rng);
    ok &= check_case<2>(h_key_w, h_val_w, d_key_w, d_val_w, rng);
    ok &= check_case<4>(h_key_w, h_val_w, d_key_w, d_val_w, rng);
    ok &= check_case<6>(h_key_w, h_val_w, d_key_w, d_val_w, rng);
    ok &= check_case<7>(h_key_w, h_val_w, d_key_w, d_val_w, rng);
    ok &= check_case<8>(h_key_w, h_val_w, d_key_w, d_val_w, rng);

    HF_CUDA_CHECK(cudaFree(d_key_w));
    HF_CUDA_CHECK(cudaFree(d_val_w));

    if (!ok) {
        std::fprintf(stderr, "FAIL: test_ple_decode_parity\n");
        return 1;
    }
    std::printf("PASS: test_ple_decode_parity\n");
    return 0;
}
