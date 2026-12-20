// Unit test for the repetition-penalty helpers (frequency_penalty / presence_penalty).
//
//   reset_token_counts -> all counts zero
//   bump_token_count   -> count of one token grows
//   apply_repetition_penalty -> logits of seen tokens are pushed down by
//        frequency_penalty * count + presence_penalty
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

#include "sampler_248k.cuh"

using namespace hf;

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char* label) {
    if (ok) { ++g_pass; std::printf("  [ok]   %s\n", label); }
    else    { ++g_fail; std::printf("  [FAIL] %s\n", label); }
}

int main() {
    constexpr int V = 1024;   // small vocab is enough for the helper semantics
    int32_t* d_counts = nullptr;
    float*    d_logits = nullptr;
    if (cudaMalloc(&d_counts, V * sizeof(int32_t)) != cudaSuccess) { std::printf("cudaMalloc failed\n"); return 1; }
    if (cudaMalloc(&d_logits, V * sizeof(float)) != cudaSuccess) { std::printf("cudaMalloc failed\n"); return 1; }

    // 1) reset
    cudaMemset(d_counts, 0x7f, V * sizeof(int32_t));
    launch_reset_token_counts(d_counts, V, 0);
    std::vector<int32_t> h_counts(V);
    cudaMemcpy(h_counts.data(), d_counts, V * sizeof(int32_t), cudaMemcpyDeviceToHost);
    int nonzero = 0;
    for (int i = 0; i < V; ++i) nonzero += (h_counts[i] != 0);
    check(nonzero == 0, "reset_token_counts clears the histogram");

    // 2) bump
    for (int i = 0; i < 3; ++i) launch_bump_token_count(d_counts, 42, 0);
    launch_bump_token_count(d_counts, 7, 0);
    cudaMemcpy(h_counts.data(), d_counts, V * sizeof(int32_t), cudaMemcpyDeviceToHost);
    check(h_counts[42] == 3, "bump_token_count counts every occurrence");
    check(h_counts[7] == 1, "bump_token_count counts other tokens too");
    check(h_counts[0] == 0, "untouched tokens stay at zero");

    // 3) apply the penalty
    std::vector<float> h_logits(V, 0.0f);
    cudaMemcpy(d_logits, h_logits.data(), V * sizeof(float), cudaMemcpyHostToDevice);
    launch_apply_repetition_penalty(d_logits, d_counts, 0.5f, 0.25f, V, 0);
    cudaMemcpy(h_logits.data(), d_logits, V * sizeof(float), cudaMemcpyDeviceToHost);
    const float tol = 1e-5f;
    check(std::abs(h_logits[42] - (-3.0f * 0.5f - 0.25f)) < tol, "frequency+presence penalty applied to a 3x token");
    check(std::abs(h_logits[7] - (-1.0f * 0.5f - 0.25f)) < tol, "penalty applied to a 1x token");
    check(std::abs(h_logits[0] - 0.0f) < tol, "unseen tokens are untouched");

    // 4) zero penalty must be a no-op
    cudaMemcpy(d_logits, h_logits.data(), V * sizeof(float), cudaMemcpyDeviceToHost);
    h_logits.assign(V, 0.0f);
    cudaMemcpy(d_logits, h_logits.data(), V * sizeof(float), cudaMemcpyHostToDevice);
    launch_apply_repetition_penalty(d_logits, d_counts, 0.0f, 0.0f, V, 0);
    cudaMemcpy(h_logits.data(), d_logits, V * sizeof(float), cudaMemcpyDeviceToHost);
    bool untouched = true;
    for (int i = 0; i < V; ++i) if (h_logits[i] != 0.0f) untouched = false;
    check(untouched, "zero penalty is a no-op");

    cudaFree(d_counts);
    cudaFree(d_logits);
    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
