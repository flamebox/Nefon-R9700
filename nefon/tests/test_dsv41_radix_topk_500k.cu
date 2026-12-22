#include "dsv41_kernels.cuh"
#include "hyperfold_config.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

using namespace hf::dsv41;

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char* msg) {
    if (ok) { ++g_pass; std::printf("[PASS] %s\n", msg); }
    else    { ++g_fail; std::printf("[FAIL] %s\n", msg); }
}

int main() {
    HF_CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t s = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&s));

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> ud(0.0f, 100.0f);

    // 1. Exact parity with lowest-index tie-breaking on random, heavy-ties, and masked scores
    struct Case { int tb; int clen; int K; bool heavy_ties; bool mask_half; };
    Case cases[] = {
        {4, 300, 512, false, false},
        {4, 4096, 512, false, false},
        {2, 16384, 512, true, false},
        {2, 16384, 512, false, true},
        {1, 65536, 512, true, true},
    };
    for (const auto& tc : cases) {
        const int nb = (tc.clen + 7) / 8;
        const int cstride = (((nb + 31) >> 5) * 4 + 31) & ~31;
        std::vector<float> hs(static_cast<size_t>(tc.tb) * tc.clen);
        for (int r = 0; r < tc.tb; ++r) {
            for (int i = 0; i < tc.clen; ++i) {
                float v = tc.heavy_ties ? static_cast<float>((i * 17 + r * 5) % 9) : ud(rng);
                if (tc.mask_half && (i & 1)) v = -1e30f;
                hs[static_cast<size_t>(r) * tc.clen + i] = v;
            }
        }
        float *ds, *dbmax;
        uint32_t *dscr;
        int32_t *dtk;
        uint8_t *dcand;
        HF_CUDA_CHECK(cudaMalloc(&ds, hs.size() * 4));
        HF_CUDA_CHECK(cudaMalloc(&dbmax, static_cast<size_t>(tc.tb) * nb * 4));
        HF_CUDA_CHECK(cudaMalloc(&dscr, static_cast<size_t>(tc.tb) * 512 * 4));
        HF_CUDA_CHECK(cudaMalloc(&dtk, static_cast<size_t>(tc.tb) * tc.K * 4));
        HF_CUDA_CHECK(cudaMalloc(&dcand, static_cast<size_t>(tc.tb) * cstride));
        HF_CUDA_CHECK(cudaMemcpy(ds, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));

        launch_dsv41_cand_and_topk_radix(ds, 0, tc.tb, tc.clen, tc.clen - 1, 1, tc.K,
                                         true, 2048, 8, dcand, cstride, dtk, dbmax, dscr, s);
        HF_CUDA_CHECK(cudaStreamSynchronize(s));

        std::vector<int32_t> got(static_cast<size_t>(tc.tb) * tc.K);
        HF_CUDA_CHECK(cudaMemcpy(got.data(), dtk, got.size() * 4, cudaMemcpyDeviceToHost));
        bool ok = true;
        for (int r = 0; r < tc.tb && ok; ++r) {
            std::vector<int32_t> ref_ids;
            for (int i = 0; i < tc.clen; ++i) {
                if (hs[static_cast<size_t>(r) * tc.clen + i] > -1e29f) ref_ids.push_back(i);
            }
            std::sort(ref_ids.begin(), ref_ids.end(), [&](int a, int b) {
                float va = hs[static_cast<size_t>(r) * tc.clen + a];
                float vb = hs[static_cast<size_t>(r) * tc.clen + b];
                if (va != vb) return va > vb;
                return a < b;
            });
            if (static_cast<int>(ref_ids.size()) > tc.K) ref_ids.resize(tc.K);
            while (static_cast<int>(ref_ids.size()) < tc.K) ref_ids.push_back(-1);
            std::sort(ref_ids.begin(), ref_ids.end());

            std::vector<int32_t> gr(got.begin() + r * tc.K, got.begin() + (r + 1) * tc.K);
            std::sort(gr.begin(), gr.end());
            if (gr != ref_ids) ok = false;
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg), "RadixTopK tb=%d clen=%d K=%d ties=%d mask=%d",
                      tc.tb, tc.clen, tc.K, (int)tc.heavy_ties, (int)tc.mask_half);
        check(ok, msg);
        cudaFree(ds); cudaFree(dbmax); cudaFree(dscr); cudaFree(dtk); cudaFree(dcand);
    }

    // 2. 500,000-element exact parity + latency benchmark
    {
        const int clen = 500000, K = 512, nb = (clen + 7) / 8;
        const int cstride = (((nb + 31) >> 5) * 4 + 31) & ~31;
        std::vector<float> hs(clen);
        for (int i = 0; i < clen; ++i) hs[i] = ud(rng);
        float *ds, *dbmax;
        uint32_t *dscr;
        int32_t *dtk;
        uint8_t *dcand;
        HF_CUDA_CHECK(cudaMalloc(&ds, clen * 4));
        HF_CUDA_CHECK(cudaMalloc(&dbmax, nb * 4));
        HF_CUDA_CHECK(cudaMalloc(&dscr, 512 * 4));
        HF_CUDA_CHECK(cudaMalloc(&dtk, K * 4));
        HF_CUDA_CHECK(cudaMalloc(&dcand, cstride));
        HF_CUDA_CHECK(cudaMemcpy(ds, hs.data(), clen * 4, cudaMemcpyHostToDevice));

        launch_dsv41_cand_and_topk_radix(ds, 0, 1, clen, clen - 1, 1, K, true, 2048, 8, dcand, cstride, dtk, dbmax, dscr, s);
        HF_CUDA_CHECK(cudaStreamSynchronize(s));

        std::vector<int32_t> got(K), ref(clen);
        HF_CUDA_CHECK(cudaMemcpy(got.data(), dtk, K * 4, cudaMemcpyDeviceToHost));
        std::iota(ref.begin(), ref.end(), 0);
        std::partial_sort(ref.begin(), ref.begin() + K, ref.end(), [&](int a, int b) {
            return hs[a] != hs[b] ? hs[a] > hs[b] : a < b;
        });
        ref.resize(K);
        std::sort(ref.begin(), ref.end());
        std::sort(got.begin(), got.end());
        check(got == ref, "RadixTopK 500,000 exact set parity (K=512)");

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0, s);
        for (int it = 0; it < 20; ++it) {
            launch_dsv41_cand_and_topk_radix(ds, 0, 1, clen, clen - 1, 1, K, true, 2048, 8, dcand, cstride, dtk, dbmax, dscr, s);
        }
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        std::printf("[BENCH] 500K RadixTopK (cand2048 + topk512) T=1: %.3f ms/call\n", ms / 20.0f);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(ds); cudaFree(dbmax); cudaFree(dscr); cudaFree(dtk); cudaFree(dcand);
    }

    cudaStreamDestroy(s);
    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
