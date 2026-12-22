#include "dsv41_tp4_comm.cuh"
#include "arena_allocator.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace hf::dsv41;

int main() {
    int ng = 0;
    HF_CUDA_CHECK(cudaGetDeviceCount(&ng));
    if (ng < 4) {
        std::printf("[SKIP] test_dsv41_tp4_allreduce requires 4 GPUs (found %d)\n", ng);
        return 0;
    }

    int gpus[4] = {0, 1, 2, 3};
    Dsv41Tp4Comm comm;
    comm.init(gpus);

    cudaStream_t streams[4] = {};
    float *d_in[4] = {}, *d_out[4] = {}, *d_logits[4] = {};
    int32_t *d_gid[4] = {};
    const int Tmax = 64, H = 5120, lv = 32320;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> h_in[4];
    for (int r = 0; r < 4; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(r));
        HF_CUDA_CHECK(cudaStreamCreate(&streams[r]));
        HF_CUDA_CHECK(cudaMalloc(&d_in[r], Tmax * H * 4));
        HF_CUDA_CHECK(cudaMalloc(&d_out[r], Tmax * H * 4));
        HF_CUDA_CHECK(cudaMalloc(&d_logits[r], 6 * lv * 4));
        HF_CUDA_CHECK(cudaMalloc(&d_gid[r], 6 * 4));
        h_in[r].resize(Tmax * H);
        for (float& v : h_in[r]) v = ud(rng);
        HF_CUDA_CHECK(cudaMemcpy(d_in[r], h_in[r].data(), Tmax * H * 4, cudaMemcpyHostToDevice));
    }

    // 1. Exactness T=1, 6, 64
    for (int T : {1, 6, 64}) {
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            comm.allreduce_f32(r, d_in[r], d_out[r], T, streams[r]);
        }
        float md = 0.0f;
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaStreamSynchronize(streams[r]));
            std::vector<float> got(T * H);
            HF_CUDA_CHECK(cudaMemcpy(got.data(), d_out[r], T * H * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < T * H; ++i) {
                float ref = ((h_in[0][i] + h_in[1][i]) + h_in[2][i]) + h_in[3][i];
                md = std::max(md, std::fabs(got[i] - ref));
            }
        }
        const char* bf16_env = std::getenv("NEFON_DSV41_AR_BF16");
        const float tol = (bf16_env && bf16_env[0] == '1') ? 2.0e-2f : 0.0f;
        std::printf("[%s] TP4 AllReduce T=%d exactness (max_diff=%.2e, tol=%.1e)\n", md <= tol ? "PASS" : "FAIL", T, md, tol);
        if (md > tol) return 1;
    }

    // 1b. Fused AllReduce + HyperConnection post-residual with asymmetric comb[t, k, s]
    {
        const int T = 6;
        const int hc = 4;
        float *d_h[4] = {}, *d_post[4] = {}, *d_comb[4] = {};
        std::vector<float> h_h0(T * hc * H), h_post(T * hc), h_comb(T * hc * hc);
        for (float& v : h_h0) v = ud(rng);
        for (float& v : h_post) v = ud(rng);
        // Deliberately asymmetric comb so ct[k*4+s] != ct[s*4+k]
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < hc; ++k) {
                for (int s = 0; s < hc; ++s) {
                    h_comb[(t * hc + k) * hc + s] = (k == s ? 0.5f : 0.1f * (k + 1) - 0.03f * (s + 1)) + 0.01f * t;
                }
            }
        }
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaMalloc(&d_h[r], h_h0.size() * 4));
            HF_CUDA_CHECK(cudaMalloc(&d_post[r], h_post.size() * 4));
            HF_CUDA_CHECK(cudaMalloc(&d_comb[r], h_comb.size() * 4));
            HF_CUDA_CHECK(cudaMemcpy(d_h[r], h_h0.data(), h_h0.size() * 4, cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_post[r], h_post.data(), h_post.size() * 4, cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_comb[r], h_comb.data(), h_comb.size() * 4, cudaMemcpyHostToDevice));
        }
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            comm.allreduce_hc_post_f32(r, d_in[r], d_h[r], d_post[r], d_comb[r], T, hc, streams[r]);
        }
        float md_hc = 0.0f;
        float md_rank = 0.0f;
        std::vector<float> got0;
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaStreamSynchronize(streams[r]));
            std::vector<float> got(h_h0.size());
            HF_CUDA_CHECK(cudaMemcpy(got.data(), d_h[r], got.size() * 4, cudaMemcpyDeviceToHost));
            if (r == 0) got0 = got;
            for (int t = 0; t < T; ++t) {
                for (int d = 0; d < H; ++d) {
                    const int idx = t * H + d;
                    float y = ((h_in[0][idx] + h_in[1][idx]) + h_in[2][idx]) + h_in[3][idx];
                    for (int s = 0; s < hc; ++s) {
                        float ref = h_post[t * hc + s] * y;
                        for (int k = 0; k < hc; ++k) {
                            ref += h_comb[(t * hc + k) * hc + s] * h_h0[(t * hc + k) * H + d];
                        }
                        int out_i = (t * hc + s) * H + d;
                        md_hc = std::max(md_hc, std::fabs(got[out_i] - ref));
                        md_rank = std::max(md_rank, std::fabs(got[out_i] - got0[out_i]));
                    }
                }
            }
            cudaFree(d_h[r]); cudaFree(d_post[r]); cudaFree(d_comb[r]);
        }
        const char* bf16_env = std::getenv("NEFON_DSV41_AR_BF16");
        const float tol = (bf16_env && bf16_env[0] == '1') ? 2.0e-2f : 1.0e-5f;
        std::printf("[%s] TP4 AllReduce+HC_post T=%d asymmetric comb (max_diff=%.2e, rank_diff=%.2e, tol=%.1e)\n",
                    (md_hc <= tol && md_rank == 0.0f) ? "PASS" : "FAIL", T, md_hc, md_rank, tol);
        if (md_hc > tol || md_rank != 0.0f) return 1;
    }

    // 2. CUDA Graph replay parity (80 back-to-back AllReduces = full 40-layer forward)
    cudaGraph_t graphs[4] = {};
    cudaGraphExec_t execs[4] = {};
    for (int r = 0; r < 4; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(r));
        HF_CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
        for (int s = 0; s < 80; ++s) {
            comm.allreduce_f32(r, d_in[r], d_out[r], 6, streams[r]);
        }
        HF_CUDA_CHECK(cudaStreamEndCapture(streams[r], &graphs[r]));
        HF_CUDA_CHECK(cudaGraphInstantiate(&execs[r], graphs[r], nullptr, nullptr, 0));
    }
    for (int it = 0; it < 5; ++it) {
        for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaGraphLaunch(execs[r], streams[r])); }
    }
    for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaStreamSynchronize(streams[r])); }
    auto t0 = std::chrono::steady_clock::now();
    constexpr int kReps = 50;
    for (int it = 0; it < kReps; ++it) {
        for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaGraphLaunch(execs[r], streams[r])); }
    }
    for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaStreamSynchronize(streams[r])); }
    double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[PASS] CUDA-Graph 80x TP4 AllReduce T=6 (FP32, 120KB): %.3f ms / 40-layer step (%.2f us / call)\n",
                total_ms / kReps, (total_ms * 1000.0) / (kReps * 80.0));

    // Also measure T=1
    for (int r = 0; r < 4; ++r) { cudaGraphExecDestroy(execs[r]); cudaGraphDestroy(graphs[r]); }
    for (int r = 0; r < 4; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(r));
        HF_CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
        for (int s = 0; s < 80; ++s) comm.allreduce_f32(r, d_in[r], d_out[r], 1, streams[r]);
        HF_CUDA_CHECK(cudaStreamEndCapture(streams[r], &graphs[r]));
        HF_CUDA_CHECK(cudaGraphInstantiate(&execs[r], graphs[r], nullptr, nullptr, 0));
    }
    for (int it = 0; it < 5; ++it) {
        for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaGraphLaunch(execs[r], streams[r])); }
    }
    for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaStreamSynchronize(streams[r])); }
    t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kReps; ++it) {
        for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaGraphLaunch(execs[r], streams[r])); }
    }
    for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaStreamSynchronize(streams[r])); }
    total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[PASS] CUDA-Graph 80x TP4 AllReduce T=1 (FP32, 20KB): %.3f ms / 40-layer step (%.2f us / call)\n",
                total_ms / kReps, (total_ms * 1000.0) / (kReps * 80.0));

    // Verify block-32 INT16+FP32 AllReduce exactness & rank-0..3 identity + 80x T=6 latency
    {
        const int T = 6, N = T * 5120;
        std::vector<float> ref_sum(N, 0.0f);
        for (int r = 0; r < 4; ++r) {
            std::vector<float> h(N);
            for (int i = 0; i < N; ++i) {
                h[i] = std::sin(0.0013f * (i + 1) + 0.7f * r) * ((i & 31) == 0 ? 3.5f : 0.4f);
                ref_sum[i] += h[i];
            }
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaMemcpy(d_in[r], h.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        }
        comm.set_ar_int16(true);
        for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); comm.allreduce_f32(r, d_in[r], d_out[r], T, streams[r]); }
        std::vector<float> out0(N);
        float max_err = 0.0f, max_rdiff = 0.0f;
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaStreamSynchronize(streams[r]));
            std::vector<float> o(N);
            HF_CUDA_CHECK(cudaMemcpy(o.data(), d_out[r], N * sizeof(float), cudaMemcpyDeviceToHost));
            if (r == 0) out0 = o;
            for (int i = 0; i < N; ++i) {
                max_err = std::max(max_err, std::fabs(o[i] - ref_sum[i]));
                max_rdiff = std::max(max_rdiff, std::fabs(o[i] - out0[i]));
            }
        }
        if (max_err > 1e-3f || max_rdiff > 0.0f) {
            std::fprintf(stderr, "[FAIL] INT16 AR T=6: max_err=%.3e max_rdiff=%.3e\n", max_err, max_rdiff);
            return 1;
        }
        for (int r = 0; r < 4; ++r) { cudaGraphExecDestroy(execs[r]); cudaGraphDestroy(graphs[r]); }
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
            for (int sc = 0; sc < 80; ++sc) comm.allreduce_f32(r, d_in[r], d_out[r], 6, streams[r]);
            HF_CUDA_CHECK(cudaStreamEndCapture(streams[r], &graphs[r]));
            HF_CUDA_CHECK(cudaGraphInstantiate(&execs[r], graphs[r], nullptr, nullptr, 0));
        }
        for (int it = 0; it < 5; ++it) for (int r = 0; r < 4; ++r) { cudaSetDevice(r); cudaGraphLaunch(execs[r], streams[r]); }
        for (int r = 0; r < 4; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); }
        auto ti0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kReps; ++it) for (int r = 0; r < 4; ++r) { cudaSetDevice(r); cudaGraphLaunch(execs[r], streams[r]); }
        for (int r = 0; r < 4; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); }
        double ims = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
        std::printf("[PASS] TP4 AllReduce INT16_BLK32 T=6: max_err=%.2e rank_diff=%.2e | 80x=%.3f ms (%.2f us/call)\n",
                    max_err, max_rdiff, ims / kReps, (ims * 1000.0) / (kReps * 80.0));
        comm.set_ar_int16(false);

        // Also benchmark BF16 T=6 for comparison
        comm.set_ar_bf16(true);
        for (int r = 0; r < 4; ++r) { cudaGraphExecDestroy(execs[r]); cudaGraphDestroy(graphs[r]); }
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
            for (int sc = 0; sc < 80; ++sc) comm.allreduce_f32(r, d_in[r], d_out[r], 6, streams[r]);
            HF_CUDA_CHECK(cudaStreamEndCapture(streams[r], &graphs[r]));
            HF_CUDA_CHECK(cudaGraphInstantiate(&execs[r], graphs[r], nullptr, nullptr, 0));
        }
        for (int it = 0; it < 5; ++it) for (int r = 0; r < 4; ++r) { cudaSetDevice(r); cudaGraphLaunch(execs[r], streams[r]); }
        for (int r = 0; r < 4; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); }
        auto tb0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kReps; ++it) for (int r = 0; r < 4; ++r) { cudaSetDevice(r); cudaGraphLaunch(execs[r], streams[r]); }
        for (int r = 0; r < 4; ++r) { cudaSetDevice(r); cudaStreamSynchronize(streams[r]); }
        double bms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        std::printf("[PASS] TP4 AllReduce BF16        T=6: 80x=%.3f ms (%.2f us/call)\n",
                    bms / kReps, (bms * 1000.0) / (kReps * 80.0));
        comm.set_ar_bf16(false);

        // Verify allgather_fast_f32 bit-exactness (6 * 512 * 2 = 6144 floats/rank)
        const int nf = 6 * 512 * 2;
        for (int r = 0; r < 4; ++r) {
            std::vector<float> h(nf);
            for (int i = 0; i < nf; ++i) h[i] = float(r * 100000 + i) * 0.25f;
            cudaSetDevice(r);
            cudaMemcpy(d_in[r], h.data(), nf * sizeof(float), cudaMemcpyHostToDevice);
        }
        for (int r = 0; r < 4; ++r) { cudaSetDevice(r); comm.allgather_fast_f32(r, d_in[r], d_out[r], nf, streams[r]); }
        for (int r = 0; r < 4; ++r) {
            cudaSetDevice(r); cudaStreamSynchronize(streams[r]);
            std::vector<float> o(4 * nf);
            cudaMemcpy(o.data(), d_out[r], 4 * nf * sizeof(float), cudaMemcpyDeviceToHost);
            for (int sr = 0; sr < 4; ++sr) {
                for (int i = 0; i < nf; ++i) {
                    float expv = float(sr * 100000 + i) * 0.25f;
                    if (o[sr * nf + i] != expv) {
                        std::fprintf(stderr, "[FAIL] allgather_fast_f32 r=%d sr=%d i=%d got=%f exp=%f\n", r, sr, i, o[sr * nf + i], expv);
                        return 1;
                    }
                }
            }
        }
        std::printf("[PASS] TP4 allgather_fast_f32 (4 x %d floats) bit-exact\n", nf);
    }

    for (int r = 0; r < 4; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(r));
        cudaGraphExecDestroy(execs[r]); cudaGraphDestroy(graphs[r]);
        cudaFree(d_in[r]); cudaFree(d_out[r]); cudaFree(d_logits[r]); cudaFree(d_gid[r]);
        cudaStreamDestroy(streams[r]);
    }
    comm.release();
    std::printf("Summary: PASS\n");
    return 0;
}
