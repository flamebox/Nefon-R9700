#include "kvarn_kv.cuh"
#include "muse_glimmer_kernels.cuh"
#include "muse_glimmer_mtp1.cuh"
#include "ggml_quants.cuh"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <vector>

using namespace hf::muse_glimmer;

namespace {

void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(err));
        std::exit(1);
    }
}

void cpu_rmsnorm(const float* x, const float* w, float* out, int M, int H, float eps) {
    for (int m = 0; m < M; ++m) {
        double sq = 0.0;
        for (int d = 0; d < H; ++d) {
            double v = x[m * H + d];
            sq += v * v;
        }
        float inv = 1.0f / std::sqrt(float(sq / double(H)) + eps);
        for (int d = 0; d < H; ++d) {
            out[m * H + d] = x[m * H + d] * inv * w[d];
        }
    }
}

void cpu_rope_neox(float* v, int pos, int rope_dim, float theta) {
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        float inv_freq = std::pow(theta, -2.0f * float(i) / float(rope_dim));
        float angle = float(pos) * inv_freq;
        float cs = std::cos(angle);
        float sn = std::sin(angle);
        float x0 = v[i];
        float x1 = v[i + half];
        v[i] = x0 * cs - x1 * sn;
        v[i + half] = x1 * cs + x0 * sn;
    }
}

} // namespace

int main() {
    check_cuda(cudaSetDevice(0), "setDevice");
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreate(&stream), "streamCreate");

    // 1. Test RMSNorm + Residual Add + SiLU + Sigmoid + Scale + Softcap
    {
        const int M = 3, H = 128;
        const float eps = 1e-5f;
        std::vector<float> h_x(M * H), h_w(H), h_res(M * H), h_ref(M * H);
        for (int i = 0; i < M * H; ++i) {
            h_x[i] = std::sin(0.13f * float(i)) * 0.7f;
            h_res[i] = std::cos(0.07f * float(i)) * 0.5f;
        }
        for (int d = 0; d < H; ++d) h_w[d] = 0.8f + 0.01f * float(d);

        cpu_rmsnorm(h_x.data(), h_w.data(), h_ref.data(), M, H, eps);

        float *d_x = nullptr, *d_w = nullptr, *d_out = nullptr, *d_res = nullptr;
        check_cuda(cudaMalloc(&d_x, M * H * sizeof(float)), "malloc x");
        check_cuda(cudaMalloc(&d_w, H * sizeof(float)), "malloc w");
        check_cuda(cudaMalloc(&d_out, M * H * sizeof(float)), "malloc out");
        check_cuda(cudaMalloc(&d_res, M * H * sizeof(float)), "malloc res");

        check_cuda(cudaMemcpy(d_x, h_x.data(), M * H * sizeof(float), cudaMemcpyHostToDevice), "cpy x");
        check_cuda(cudaMemcpy(d_w, h_w.data(), H * sizeof(float), cudaMemcpyHostToDevice), "cpy w");
        check_cuda(cudaMemcpy(d_res, h_res.data(), M * H * sizeof(float), cudaMemcpyHostToDevice), "cpy res");

        launch_mg_rmsnorm(d_x, d_w, d_out, M, H, eps, stream);
        launch_mg_rmsnorm_res_add(d_res, d_x, d_w, M, H, eps, stream);
        check_cuda(cudaStreamSynchronize(stream), "sync rmsnorm");

        std::vector<float> got_out(M * H), got_res(M * H);
        check_cuda(cudaMemcpy(got_out.data(), d_out, M * H * sizeof(float), cudaMemcpyDeviceToHost), "cpy out");
        check_cuda(cudaMemcpy(got_res.data(), d_res, M * H * sizeof(float), cudaMemcpyDeviceToHost), "cpy res");

        for (int i = 0; i < M * H; ++i) {
            assert(std::fabs(got_out[i] - h_ref[i]) < 1e-4f);
            assert(std::fabs(got_res[i] - (h_res[i] + h_ref[i])) < 1e-4f);
        }

        launch_mg_softcap_f32(d_out, 20.0f, M * H, stream);
        check_cuda(cudaStreamSynchronize(stream), "sync softcap");
        check_cuda(cudaMemcpy(got_out.data(), d_out, M * H * sizeof(float), cudaMemcpyDeviceToHost), "cpy softcap");
        for (int i = 0; i < M * H; ++i) {
            float exp_sc = 20.0f * std::tanh(h_ref[i] / 20.0f);
            assert(std::fabs(got_out[i] - exp_sc) < 1e-4f);
        }

        cudaFree(d_x);
        cudaFree(d_w);
        cudaFree(d_out);
        cudaFree(d_res);
    }

    // 2. Test Q/K Norm + RoPE (SWA=true) + Ring KV Cache + GQA Attention (sliding window=4)
    {
        const int HQ = 4, HKV = 2, D = 64;
        const int M = 6;
        const int swa = 4;
        const int cap = 4;
        const float eps = 1e-5f;
        const float theta = 500000.0f;

        std::vector<float> h_q(M * HQ * D), h_k(M * HKV * D), h_v(M * HKV * D);
        std::vector<float> h_qn(D, 1.5f), h_kn(D, 1.2f);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin(0.11f * float(i));
        for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = std::cos(0.17f * float(i));
        for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = std::sin(0.23f * float(i));

        // CPU reference
        std::vector<float> ref_q = h_q, ref_k = h_k;
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < HQ; ++h) {
                float* p = &ref_q[(m * HQ + h) * D];
                cpu_rmsnorm(p, h_qn.data(), p, 1, D, eps);
                cpu_rope_neox(p, m, D, theta);
            }
            for (int h = 0; h < HKV; ++h) {
                float* p = &ref_k[(m * HKV + h) * D];
                cpu_rmsnorm(p, h_kn.data(), p, 1, D, eps);
                cpu_rope_neox(p, m, D, theta);
            }
        }
        std::vector<float> ref_out(M * HQ * D, 0.0f);
        const int q_per_kv = HQ / HKV;
        const float scale = 1.0f / std::sqrt(float(D));
        for (int m = 0; m < M; ++m) {
            int ks = std::max(0, m + 1 - swa);
            for (int qh = 0; qh < HQ; ++qh) {
                int kvh = qh / q_per_kv;
                std::vector<float> scores(m + 1 - ks);
                float mx = -1e30f;
                for (int kp = ks; kp <= m; ++kp) {
                    float s = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        s += ref_q[(m * HQ + qh) * D + d] * ref_k[(kp * HKV + kvh) * D + d];
                    }
                    s *= scale;
                    scores[kp - ks] = s;
                    if (s > mx) mx = s;
                }
                float sum = 0.0f;
                for (float& s : scores) { s = std::exp(s - mx); sum += s; }
                for (int kp = ks; kp <= m; ++kp) {
                    float p = scores[kp - ks] / sum;
                    for (int d = 0; d < D; ++d) {
                        ref_out[(m * HQ + qh) * D + d] += p * h_v[(kp * HKV + kvh) * D + d];
                    }
                }
            }
        }

        float *d_q, *d_k, *d_v, *d_qn, *d_kn, *d_out;
        __half *d_kc, *d_vc;
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "malloc q");
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "malloc k");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "malloc v");
        check_cuda(cudaMalloc(&d_qn, D * sizeof(float)), "malloc qn");
        check_cuda(cudaMalloc(&d_kn, D * sizeof(float)), "malloc kn");
        check_cuda(cudaMalloc(&d_out, h_q.size() * sizeof(float)), "malloc out");
        check_cuda(cudaMalloc(&d_kc, size_t(cap) * HKV * D * sizeof(__half)), "malloc kc");
        check_cuda(cudaMalloc(&d_vc, size_t(cap) * HKV * D * sizeof(__half)), "malloc vc");

        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy q");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy k");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy v");
        check_cuda(cudaMemcpy(d_qn, h_qn.data(), D * sizeof(float), cudaMemcpyHostToDevice), "cpy qn");
        check_cuda(cudaMemcpy(d_kn, h_kn.data(), D * sizeof(float), cudaMemcpyHostToDevice), "cpy kn");

        // Run step-by-step for the last 2 tokens after prefilling 4 tokens to exercise ring wraparound!
        launch_mg_q_norm_rope(d_q, d_qn, 0, M, HQ, D, D, theta, eps, true, true, stream);
        for (int m = 0; m < M; ++m) {
            launch_mg_kv_norm_rope_store(d_k + m * HKV * D, d_v + m * HKV * D, d_kn,
                                         d_kc, d_vc, m, 1, HKV, D, D, theta, eps, true, true, cap, stream);
            launch_mg_gqa_attention(d_q + m * HQ * D, d_kc, d_vc, d_out + m * HQ * D,
                                    m, 1, HQ, HKV, D, swa, cap, stream);
        }
        check_cuda(cudaStreamSynchronize(stream), "sync attn");

        std::vector<float> got_out(M * HQ * D);
        check_cuda(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy got");
        for (size_t i = 0; i < got_out.size(); ++i) {
            assert(std::fabs(got_out[i] - ref_out[i]) < 2e-3f);
        }

        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
        cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_out);
        cudaFree(d_kc); cudaFree(d_vc);
    }

    // 3. Test D=128 warp-only kernels + Split-K FlashDecoding + fused sigmoid gate + d_past_len
    {
        const int HQ = 4, HKV = 2, D = 128;
        const int M = 160;
        const int cap = 256;
        const float eps = 1e-5f;
        const float theta = 500000.0f;

        std::vector<float> h_q(M * HQ * D), h_k(M * HKV * D), h_v(M * HKV * D), h_gate(HQ * D);
        std::vector<float> h_qn(D, 3.87f), h_kn(D, 1.0f);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin(0.05f * float(i));
        for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = std::cos(0.07f * float(i));
        for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = std::sin(0.09f * float(i));
        for (size_t i = 0; i < h_gate.size(); ++i) h_gate[i] = std::cos(0.13f * float(i));

        // CPU reference for final token m = M - 1 (global causal, interleaved RoPE=false)
        std::vector<float> ref_q = h_q, ref_k = h_k;
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < HQ; ++h) {
                cpu_rmsnorm(&ref_q[(m * HQ + h) * D], h_qn.data(), &ref_q[(m * HQ + h) * D], 1, D, eps);
            }
            for (int h = 0; h < HKV; ++h) {
                cpu_rmsnorm(&ref_k[(m * HKV + h) * D], h_kn.data(), &ref_k[(m * HKV + h) * D], 1, D, eps);
            }
        }
        std::vector<float> ref_out(HQ * D, 0.0f);
        const float scale = 1.0f / std::sqrt(float(D));
        for (int qh = 0; qh < HQ; ++qh) {
            int kvh = qh / (HQ / HKV);
            std::vector<float> scores(M);
            float mx = -1e30f;
            for (int kp = 0; kp < M; ++kp) {
                float s = 0.0f;
                for (int d = 0; d < D; ++d) {
                    s += ref_q[((M - 1) * HQ + qh) * D + d] * ref_k[(kp * HKV + kvh) * D + d];
                }
                s *= scale;
                scores[kp] = s;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (float& s : scores) { s = std::exp(s - mx); sum += s; }
            for (int kp = 0; kp < M; ++kp) {
                float p = scores[kp] / sum;
                for (int d = 0; d < D; ++d) {
                    ref_out[qh * D + d] += p * h_v[(kp * HKV + kvh) * D + d];
                }
            }
            for (int d = 0; d < D; ++d) {
                ref_out[qh * D + d] *= 1.0f / (1.0f + std::exp(-h_gate[qh * D + d]));
            }
        }

        float *d_q, *d_k, *d_v, *d_qn, *d_kn, *d_gate, *d_out, *d_partial;
        __half *d_kc, *d_vc;
        int32_t *d_pos;
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "malloc q128");
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "malloc k128");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "malloc v128");
        check_cuda(cudaMalloc(&d_qn, D * sizeof(float)), "malloc qn128");
        check_cuda(cudaMalloc(&d_kn, D * sizeof(float)), "malloc kn128");
        check_cuda(cudaMalloc(&d_gate, h_gate.size() * sizeof(float)), "malloc gate128");
        check_cuda(cudaMalloc(&d_out, HQ * D * sizeof(float)), "malloc out128");
        check_cuda(cudaMalloc(&d_partial, HQ * 16 * (D + 2) * sizeof(float)), "malloc partial128");
        check_cuda(cudaMalloc(&d_kc, size_t(cap) * HKV * D * sizeof(__half)), "malloc kc128");
        check_cuda(cudaMalloc(&d_vc, size_t(cap) * HKV * D * sizeof(__half)), "malloc vc128");
        check_cuda(cudaMalloc(&d_pos, sizeof(int32_t)), "malloc pos128");

        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy q128");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy k128");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy v128");
        check_cuda(cudaMemcpy(d_qn, h_qn.data(), D * sizeof(float), cudaMemcpyHostToDevice), "cpy qn128");
        check_cuda(cudaMemcpy(d_kn, h_kn.data(), D * sizeof(float), cudaMemcpyHostToDevice), "cpy kn128");
        check_cuda(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy gate128");
        int32_t pos_val = M - 1;
        check_cuda(cudaMemcpy(d_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice), "cpy pos128");

        launch_mg_q_norm_rope(d_q, d_qn, 0, M, HQ, D, D, theta, eps, false, false, stream);
        launch_mg_kv_norm_rope_store(d_k, d_v, d_kn, d_kc, d_vc, 0, M - 1, HKV, D, D, theta, eps, false, false, cap, stream);
        launch_mg_kv_norm_rope_store(d_k + (M - 1) * HKV * D, d_v + (M - 1) * HKV * D, d_kn,
                                     d_kc, d_vc, 0, 1, HKV, D, D, theta, eps, false, false, cap, stream, d_pos);
        launch_mg_gqa_attention(d_q + (M - 1) * HQ * D, d_kc, d_vc, d_out, 0, 1, HQ, HKV, D,
                                0, cap, stream, d_gate, d_partial, d_pos);
        check_cuda(cudaStreamSynchronize(stream), "sync splitk128");

        std::vector<float> got_out(HQ * D);
        check_cuda(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy got128");
        for (size_t i = 0; i < got_out.size(); ++i) {
            assert(std::fabs(got_out[i] - ref_out[i]) < 2e-3f);
        }

        // Also test GQA-16 tiled prefill (HQ=32, HKV=2, M=24)
        {
            const int HQ16 = 32, HKV16 = 2, M16 = 24;
            std::vector<float> h_q16(M16 * HQ16 * D), h_k16(M16 * HKV16 * D), h_v16(M16 * HKV16 * D), h_g16(M16 * HQ16 * D);
            for (size_t i = 0; i < h_q16.size(); ++i) {
                h_q16[i] = std::sin(0.03f * float(i));
                h_g16[i] = std::cos(0.04f * float(i));
            }
            for (size_t i = 0; i < h_k16.size(); ++i) {
                h_k16[i] = std::cos(0.05f * float(i));
                h_v16[i] = std::sin(0.06f * float(i));
            }
            float *dq16, *dk16, *dv16, *dg16, *do16;
            __half *dkc16, *dvc16;
            check_cuda(cudaMalloc(&dq16, h_q16.size() * sizeof(float)), "mq16");
            check_cuda(cudaMalloc(&dk16, h_k16.size() * sizeof(float)), "mk16");
            check_cuda(cudaMalloc(&dv16, h_v16.size() * sizeof(float)), "mv16");
            check_cuda(cudaMalloc(&dg16, h_g16.size() * sizeof(float)), "mg16");
            check_cuda(cudaMalloc(&do16, h_q16.size() * sizeof(float)), "mo16");
            check_cuda(cudaMalloc(&dkc16, M16 * HKV16 * D * sizeof(__half)), "mkc16");
            check_cuda(cudaMalloc(&dvc16, M16 * HKV16 * D * sizeof(__half)), "mvc16");
            check_cuda(cudaMemcpy(dq16, h_q16.data(), h_q16.size() * sizeof(float), cudaMemcpyHostToDevice), "cq16");
            check_cuda(cudaMemcpy(dk16, h_k16.data(), h_k16.size() * sizeof(float), cudaMemcpyHostToDevice), "ck16");
            check_cuda(cudaMemcpy(dv16, h_v16.data(), h_v16.size() * sizeof(float), cudaMemcpyHostToDevice), "cv16");
            check_cuda(cudaMemcpy(dg16, h_g16.data(), h_g16.size() * sizeof(float), cudaMemcpyHostToDevice), "cg16");

            launch_mg_kv_norm_rope_store(dk16, dv16, nullptr, dkc16, dvc16, 0, M16, HKV16, D, D, theta, eps, false, false, M16, stream);
            launch_mg_gqa_attention(dq16, dkc16, dvc16, do16, 0, M16, HQ16, HKV16, D, 0, M16, stream, dg16);
            check_cuda(cudaStreamSynchronize(stream), "sync gqa16");
            std::vector<float> got16(h_q16.size());
            check_cuda(cudaMemcpy(got16.data(), do16, got16.size() * sizeof(float), cudaMemcpyDeviceToHost), "cgot16");
            // Check last token m = M16 - 1, qh = 17 (kvh = 1)
            const int m_chk = M16 - 1, qh_chk = 17, kvh_chk = 1;
            std::vector<float> sc(M16);
            float mx = -1e30f;
            for (int kp = 0; kp < M16; ++kp) {
                float s = 0.0f;
                for (int d = 0; d < D; ++d) s += h_q16[(m_chk * HQ16 + qh_chk) * D + d] * h_k16[(kp * HKV16 + kvh_chk) * D + d];
                s *= scale;
                sc[kp] = s;
                if (s > mx) mx = s;
            }
            float sm = 0.0f;
            for (float& s : sc) { s = std::exp(s - mx); sm += s; }
            for (int d = 0; d < D; ++d) {
                float acc_ref = 0.0f;
                for (int kp = 0; kp < M16; ++kp) acc_ref += (sc[kp] / sm) * h_v16[(kp * HKV16 + kvh_chk) * D + d];
                acc_ref *= 1.0f / (1.0f + std::exp(-h_g16[(m_chk * HQ16 + qh_chk) * D + d]));
                assert(std::fabs(got16[(m_chk * HQ16 + qh_chk) * D + d] - acc_ref) < 2e-3f);
            }
            cudaFree(dq16); cudaFree(dk16); cudaFree(dv16); cudaFree(dg16); cudaFree(do16);
            cudaFree(dkc16); cudaFree(dvc16);
        }

        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
        cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_gate);
        cudaFree(d_out); cudaFree(d_partial);
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_pos);
    }

    // 4. Test coalesced Q4_K GEMV + fused Q4_K Gate+Up+SiLU vs ggml_q CPU reference
    {
        const int N = 16, K = 512;
        const size_t sb_bytes = 144;
        const size_t row_bytes = size_t(K / 256) * sb_bytes;
        std::vector<uint8_t> h_wg(size_t(N) * row_bytes), h_wu(size_t(N) * row_bytes);
        for (size_t i = 0; i < h_wg.size(); ++i) {
            h_wg[i] = uint8_t((i * 73 + 19) & 0xFF);
            h_wu[i] = uint8_t((i * 41 + 7) & 0xFF);
        }
        // Set valid FP16 d/dmin scales in each super-block header (0x3C00 = 1.0, 0x3800 = 0.5)
        for (int r = 0; r < N; ++r) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* bg = &h_wg[size_t(r) * row_bytes + size_t(sb) * sb_bytes];
                uint8_t* bu = &h_wu[size_t(r) * row_bytes + size_t(sb) * sb_bytes];
                bg[0] = 0x00; bg[1] = 0x3C; bg[2] = 0x00; bg[3] = 0x38;
                bu[0] = 0x00; bu[1] = 0x3C; bu[2] = 0x00; bu[3] = 0x34;
            }
        }
        std::vector<float> h_x(K);
        for (int k = 0; k < K; ++k) h_x[k] = std::sin(0.031f * float(k));

        std::vector<float> ref_g(N), ref_u(N);
        hf::ggml_q::gemv_cpu(uint32_t(hf::GgmlType::Q4_K), h_wg.data(), h_x.data(), ref_g.data(), N, K);
        hf::ggml_q::gemv_cpu(uint32_t(hf::GgmlType::Q4_K), h_wu.data(), h_x.data(), ref_u.data(), N, K);

        uint8_t *d_wg, *d_wu;
        float *d_x, *d_yg, *d_yf;
        check_cuda(cudaMalloc(&d_wg, h_wg.size()), "malloc wg");
        check_cuda(cudaMalloc(&d_wu, h_wu.size()), "malloc wu");
        check_cuda(cudaMalloc(&d_x, K * sizeof(float)), "malloc x4k");
        check_cuda(cudaMalloc(&d_yg, N * sizeof(float)), "malloc yg");
        check_cuda(cudaMalloc(&d_yf, N * sizeof(float)), "malloc yf");

        check_cuda(cudaMemcpy(d_wg, h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice), "cpy wg");
        check_cuda(cudaMemcpy(d_wu, h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice), "cpy wu");
        check_cuda(cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice), "cpy x4k");

        launch_mg_q4k_gemv(d_wg, d_x, d_yg, N, K, stream);
        launch_mg_q4k_gate_up_silu(d_wg, d_wu, d_x, d_yf, N, K, stream);
        check_cuda(cudaStreamSynchronize(stream), "sync q4k");

        std::vector<float> got_g(N), got_f(N);
        check_cuda(cudaMemcpy(got_g.data(), d_yg, N * sizeof(float), cudaMemcpyDeviceToHost), "cpy yg");
        check_cuda(cudaMemcpy(got_f.data(), d_yf, N * sizeof(float), cudaMemcpyDeviceToHost), "cpy yf");

        for (int r = 0; r < N; ++r) {
            assert(std::fabs(got_g[r] - ref_g[r]) < 1e-2f);
            float exp_f = (ref_g[r] / (1.0f + std::exp(-ref_g[r]))) * ref_u[r];
            assert(std::fabs(got_f[r] - exp_f) < 1e-2f);
        }

        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_x); cudaFree(d_yg); cudaFree(d_yf);
    }

    // 5. Test PHOTON 4->1 RMS-preserving pool
    {
        const int M4 = 4, H = 128;
        std::vector<float> h_x(M4 * 4 * H);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(0.11f * float(i)) * 2.0f;
        float *dx, *dy;
        check_cuda(cudaMalloc(&dx, h_x.size() * sizeof(float)), "mpx");
        check_cuda(cudaMalloc(&dy, M4 * H * sizeof(float)), "mpy");
        check_cuda(cudaMemcpy(dx, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpx");
        launch_mg_photon_pool_f32(dx, dy, M4, H, 4, stream);
        check_cuda(cudaStreamSynchronize(stream), "sync pool4");
        std::vector<float> got_y(M4 * H);
        check_cuda(cudaMemcpy(got_y.data(), dy, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy");
        for (int m = 0; m < M4; ++m) {
            double sq_y = 0.0, sq_mean = 0.0;
            for (int d = 0; d < H; ++d) {
                sq_y += double(got_y[m * H + d]) * double(got_y[m * H + d]);
                for (int k = 0; k < 4; ++k) {
                    double v = h_x[(m * 4 + k) * H + d];
                    sq_mean += 0.25 * v * v;
                }
            }
            assert(std::fabs(std::sqrt(sq_y / H) - std::sqrt(sq_mean / H)) < 1e-4);
        }
        cudaFree(dx); cudaFree(dy);
    }

    // 6. Test Unified Paged KV Pool parity (linear vs shuffled page_table, INT8 M=1/16/32)
    {
        const int HQ = 32, HKV = 2, D = 128, QD = HQ * D, KVD = HKV * D;
        const int cap = 512; // 4 pages of 128
        const int T = 300;   // > 2 pages (256)
        std::vector<int32_t> h_pt = {2, 0, 3, 1}; // shuffled physical pages

        std::vector<float> h_k(T * KVD), h_v(T * KVD);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = std::sin(0.03f * float(i)) * 0.7f;
            h_v[i] = std::cos(0.05f * float(i)) * 0.7f;
        }
        float *dk, *dv, *d_ks_lin, *d_vs_lin, *d_ks_pg, *d_vs_pg;
        int8_t *d_kc_lin, *d_vc_lin, *d_kc_pg, *d_vc_pg;
        int32_t *d_pt;
        check_cuda(cudaMalloc(&dk, h_k.size() * sizeof(float)), "pk");
        check_cuda(cudaMalloc(&dv, h_v.size() * sizeof(float)), "pv");
        check_cuda(cudaMalloc(&d_kc_lin, cap * KVD * sizeof(int8_t)), "pkcl");
        check_cuda(cudaMalloc(&d_vc_lin, cap * KVD * sizeof(int8_t)), "pvcl");
        check_cuda(cudaMalloc(&d_kc_pg,  cap * KVD * sizeof(int8_t)), "pkcp");
        check_cuda(cudaMalloc(&d_vc_pg,  cap * KVD * sizeof(int8_t)), "pvcp");
        check_cuda(cudaMalloc(&d_ks_lin, cap * HKV * sizeof(float)), "pksl");
        check_cuda(cudaMalloc(&d_vs_lin, cap * HKV * sizeof(float)), "pvsl");
        check_cuda(cudaMalloc(&d_ks_pg,  cap * HKV * sizeof(float)), "pksp");
        check_cuda(cudaMalloc(&d_vs_pg,  cap * HKV * sizeof(float)), "pvsp");
        check_cuda(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)), "ppt");

        check_cuda(cudaMemcpy(dk, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "cpk");
        check_cuda(cudaMemcpy(dv, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "cpv");
        check_cuda(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cppt");

        launch_mg_kv_norm_rope_store_i8(dk, dv, nullptr, d_kc_lin, d_vc_lin, d_ks_lin, d_vs_lin,
                                        0, T, HKV, D, D, 10000.0f, 1e-6f, false, true, cap, stream);
        launch_mg_kv_norm_rope_store_i8(dk, dv, nullptr, d_kc_pg, d_vc_pg, d_ks_pg, d_vs_pg,
                                        0, T, HKV, D, D, 10000.0f, 1e-6f, false, true, cap, stream,
                                        nullptr, d_pt);

        const int M_test = 16;
        std::vector<float> h_q(M_test * QD);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin(0.07f * float(i)) * 0.5f;
        float *dq, *d_out_lin, *d_out_pg, *d_part;
        check_cuda(cudaMalloc(&dq, h_q.size() * sizeof(float)), "pq");
        check_cuda(cudaMalloc(&d_out_lin, h_q.size() * sizeof(float)), "pol");
        check_cuda(cudaMalloc(&d_out_pg,  h_q.size() * sizeof(float)), "pop");
        check_cuda(cudaMalloc(&d_part, 16 * HQ * 32 * (D + 2) * sizeof(float)), "ppart");
        check_cuda(cudaMemcpy(dq, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "cpq");

        // Test M=16 Split-K
        launch_mg_gqa_attention_i8(dq, d_kc_lin, d_vc_lin, d_ks_lin, d_vs_lin, d_out_lin,
                                   T - M_test, M_test, HQ, HKV, D, 0, cap, stream, nullptr, d_part);
        launch_mg_gqa_attention_i8(dq, d_kc_pg, d_vc_pg, d_ks_pg, d_vs_pg, d_out_pg,
                                   T - M_test, M_test, HQ, HKV, D, 0, cap, stream, nullptr, d_part,
                                   nullptr, nullptr, d_pt);
        check_cuda(cudaStreamSynchronize(stream), "sync paged m16");

        std::vector<float> out_lin(h_q.size()), out_pg(h_q.size());
        check_cuda(cudaMemcpy(out_lin.data(), d_out_lin, out_lin.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpol");
        check_cuda(cudaMemcpy(out_pg.data(),  d_out_pg,  out_pg.size()  * sizeof(float), cudaMemcpyDeviceToHost), "cpop");
        for (size_t i = 0; i < out_lin.size(); ++i) {
            assert(std::fabs(out_lin[i] - out_pg[i]) < 1e-5f);
        }

        // Test M=1 Split-K
        launch_mg_gqa_attention_i8(dq, d_kc_lin, d_vc_lin, d_ks_lin, d_vs_lin, d_out_lin,
                                   T - 1, 1, HQ, HKV, D, 0, cap, stream, nullptr, d_part);
        launch_mg_gqa_attention_i8(dq, d_kc_pg, d_vc_pg, d_ks_pg, d_vs_pg, d_out_pg,
                                   T - 1, 1, HQ, HKV, D, 0, cap, stream, nullptr, d_part,
                                   nullptr, nullptr, d_pt);
        check_cuda(cudaStreamSynchronize(stream), "sync paged m1");
        check_cuda(cudaMemcpy(out_lin.data(), d_out_lin, QD * sizeof(float), cudaMemcpyDeviceToHost), "cpol1");
        check_cuda(cudaMemcpy(out_pg.data(),  d_out_pg,  QD * sizeof(float), cudaMemcpyDeviceToHost), "cpop1");
        for (int i = 0; i < QD; ++i) {
            assert(std::fabs(out_lin[i] - out_pg[i]) < 1e-5f);
        }

        // Test M=16 WMMA attention parity vs M=1 reference at last token (m=15 -> q_pos=T-1)
        launch_mg_gqa_attention_i8(dq, d_kc_lin, d_vc_lin, d_ks_lin, d_vs_lin, d_out_lin,
                                   T - M_test, M_test, HQ, HKV, D, 128, cap, stream, nullptr, d_part);
        launch_mg_gqa_attention_i8(dq + 15 * QD, d_kc_lin, d_vc_lin, d_ks_lin, d_vs_lin, d_out_pg,
                                   T - 1, 1, HQ, HKV, D, 128, cap, stream, nullptr, d_part);
        check_cuda(cudaStreamSynchronize(stream), "sync wmma m16 vs m1");
        check_cuda(cudaMemcpy(out_lin.data(), d_out_lin + 15 * QD, QD * sizeof(float), cudaMemcpyDeviceToHost), "cpwmma16");
        check_cuda(cudaMemcpy(out_pg.data(),  d_out_pg,            QD * sizeof(float), cudaMemcpyDeviceToHost), "cpwmma1");
        float max_diff = 0.0f;
        for (int i = 0; i < QD; ++i) {
            max_diff = std::fmax(max_diff, std::fabs(out_lin[i] - out_pg[i]));
        }
        std::printf("[test_muse_glimmer] WMMA M=16 vs M=1 max_diff=%.6f\n", max_diff);
        if (max_diff >= 2e-2f) {
            std::fprintf(stderr, "FAIL: WMMA M=16 vs M=1 max_diff=%.6f >= 0.02\n", max_diff);
            return 1;
        }

        cudaFree(dk); cudaFree(dv);
        cudaFree(d_kc_lin); cudaFree(d_vc_lin); cudaFree(d_kc_pg); cudaFree(d_vc_pg);
        cudaFree(d_ks_lin); cudaFree(d_vs_lin); cudaFree(d_ks_pg); cudaFree(d_vs_pg);
        cudaFree(d_pt); cudaFree(dq); cudaFree(d_out_lin); cudaFree(d_out_pg); cudaFree(d_part);
    }

    // 7. Test M>16 W4A8 BM=64 BK=256 prefill GEMM + pair + fused gate+up+silu parity
    {
        const int M = 96, N = 128, K = 512;
        const size_t sb_bytes = 144;
        const size_t row_bytes = (K / 256) * sb_bytes;
        std::vector<uint8_t> h_wg(N * row_bytes), h_wu(N * row_bytes);
        for (size_t i = 0; i < h_wg.size(); ++i) {
            h_wg[i] = uint8_t((i * 53 + 11) & 0xFF);
            h_wu[i] = uint8_t((i * 37 + 23) & 0xFF);
        }
        for (int r = 0; r < N; ++r) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* bg = &h_wg[size_t(r) * row_bytes + size_t(sb) * sb_bytes];
                uint8_t* bu = &h_wu[size_t(r) * row_bytes + size_t(sb) * sb_bytes];
                bg[0] = 0x00; bg[1] = 0x38; bg[2] = 0x00; bg[3] = 0x34;
                bu[0] = 0x00; bu[1] = 0x38; bu[2] = 0x00; bu[3] = 0x30;
                for (int b = 4; b < 16; ++b) { bg[b] &= 0x3F; bu[b] &= 0x3F; }
            }
        }
        std::vector<float> h_xf(M * K);
        std::vector<__nv_bfloat16> h_xb(M * K);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                float v = std::sin(0.023f * float(m * 17 + k)) * 0.5f;
                h_xb[m * K + k] = __float2bfloat16(v);
                h_xf[m * K + k] = __bfloat162float(h_xb[m * K + k]);
            }
        }
        std::vector<float> ref_g(M * N), ref_u(M * N);
        for (int m = 0; m < M; ++m) {
            hf::ggml_q::gemv_cpu(uint32_t(hf::GgmlType::Q4_K), h_wg.data(), &h_xf[m * K], &ref_g[m * N], N, K);
            hf::ggml_q::gemv_cpu(uint32_t(hf::GgmlType::Q4_K), h_wu.data(), &h_xf[m * K], &ref_u[m * N], N, K);
        }

        uint8_t *d_wg, *d_wu;
        __nv_bfloat16 *d_xb, *d_wb, *d_yb, *d_silu_b;
        float *d_yg, *d_yg2, *d_yu2;
        check_cuda(cudaMalloc(&d_wg, h_wg.size()), "w64g");
        check_cuda(cudaMalloc(&d_wu, h_wu.size()), "w64u");
        check_cuda(cudaMalloc(&d_xb, h_xb.size() * sizeof(__nv_bfloat16)), "xb64");
        check_cuda(cudaMalloc(&d_wb, N * K * sizeof(__nv_bfloat16)), "wb64");
        check_cuda(cudaMalloc(&d_yb, M * N * sizeof(__nv_bfloat16)), "yb64");
        check_cuda(cudaMalloc(&d_silu_b, M * N * sizeof(__nv_bfloat16)), "sb64");
        check_cuda(cudaMalloc(&d_yg,  M * N * sizeof(float)), "yg64");
        check_cuda(cudaMalloc(&d_yg2, M * N * sizeof(float)), "yg264");
        check_cuda(cudaMalloc(&d_yu2, M * N * sizeof(float)), "yu264");

        check_cuda(cudaMemcpy(d_wg, h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice), "cpwg64");
        check_cuda(cudaMemcpy(d_wu, h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice), "cpwu64");
        check_cuda(cudaMemcpy(d_xb, h_xb.data(), h_xb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "cpxb64");

        hf::ggml_q::launch_ggml_linear_bf16_in(uint32_t(hf::GgmlType::Q4_K), d_wg, d_xb, d_yg,
                                              M, N, K, d_wb, size_t(N * K), d_yb, nullptr, stream);
        hf::ggml_q::launch_ggml_linear_pair_bf16_in(uint32_t(hf::GgmlType::Q4_K), d_wg,
                                                   uint32_t(hf::GgmlType::Q4_K), d_wu,
                                                   d_xb, d_yg2, d_yu2, M, N, K,
                                                   d_wb, size_t(N * K), d_yb, nullptr, stream);
        const bool ok_silu = hf::ggml_q::launch_ggml_q4k_gate_up_silu_wmma_bf16(
            d_wg, d_wu, d_xb, d_silu_b, M, N, K, stream);
        assert(ok_silu);
        check_cuda(cudaStreamSynchronize(stream), "sync w4a8 bm64");

        std::vector<float> got_g(M * N), got_g2(M * N), got_u2(M * N);
        std::vector<__nv_bfloat16> got_sb(M * N);
        check_cuda(cudaMemcpy(got_g.data(),  d_yg,  got_g.size()  * sizeof(float), cudaMemcpyDeviceToHost), "cpyg64");
        check_cuda(cudaMemcpy(got_g2.data(), d_yg2, got_g2.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpyg264");
        check_cuda(cudaMemcpy(got_u2.data(), d_yu2, got_u2.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpyu264");
        check_cuda(cudaMemcpy(got_sb.data(), d_silu_b, got_sb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "cpsb64");

        for (int i = 0; i < M * N; ++i) {
            assert(std::fabs(got_g[i] - ref_g[i]) < 0.25f);
            assert(std::fabs(got_g2[i] - ref_g[i]) < 0.25f);
            assert(std::fabs(got_u2[i] - ref_u[i]) < 0.25f);
            float exp_s = (ref_g[i] / (1.0f + std::exp(-ref_g[i]))) * ref_u[i];
            assert(std::fabs(__bfloat162float(got_sb[i]) - exp_s) < 0.5f);
        }

        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_xb); cudaFree(d_wb);
        cudaFree(d_yb); cudaFree(d_silu_b); cudaFree(d_yg); cudaFree(d_yg2); cudaFree(d_yu2);
    }

    // 8. Test M=16 pre-quantized Q8_32 W4A8 BK=256 (single, pair, fused gate_up_silu) parity
    {
        const int M = 16, N = 128, K = 512;
        const size_t sb_bytes = 144;
        const size_t row_bytes = (K / 256) * sb_bytes;
        std::vector<uint8_t> h_wg(N * row_bytes), h_wu(N * row_bytes);
        for (size_t i = 0; i < h_wg.size(); ++i) {
            h_wg[i] = uint8_t((i * 61 + 13) & 0xFF);
            h_wu[i] = uint8_t((i * 29 + 31) & 0xFF);
        }
        for (int r = 0; r < N; ++r) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* bg = &h_wg[size_t(r) * row_bytes + size_t(sb) * sb_bytes];
                uint8_t* bu = &h_wu[size_t(r) * row_bytes + size_t(sb) * sb_bytes];
                bg[0] = 0x00; bg[1] = 0x38; bg[2] = 0x00; bg[3] = 0x34;
                bu[0] = 0x00; bu[1] = 0x38; bu[2] = 0x00; bu[3] = 0x30;
                for (int b = 4; b < 16; ++b) { bg[b] &= 0x3F; bu[b] &= 0x3F; }
            }
        }
        std::vector<float> h_xf(M * K);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) h_xf[m * K + k] = std::sin(0.019f * float(m * 13 + k)) * 0.5f;
        }
        std::vector<float> ref_g(M * N), ref_u(M * N);
        for (int m = 0; m < M; ++m) {
            hf::ggml_q::gemv_cpu(uint32_t(hf::GgmlType::Q4_K), h_wg.data(), &h_xf[m * K], &ref_g[m * N], N, K);
            hf::ggml_q::gemv_cpu(uint32_t(hf::GgmlType::Q4_K), h_wu.data(), &h_xf[m * K], &ref_u[m * N], N, K);
        }

        uint8_t *d_wg, *d_wu;
        float *d_xf, *d_xs, *d_xsum, *d_os, *d_osum, *d_yg, *d_yg2, *d_yu2;
        int8_t *d_xi8, *d_oi8;
        check_cuda(cudaMalloc(&d_wg, h_wg.size()), "q8wg");
        check_cuda(cudaMalloc(&d_wu, h_wu.size()), "q8wu");
        check_cuda(cudaMalloc(&d_xf, M * K * sizeof(float)), "q8xf");
        check_cuda(cudaMalloc(&d_xi8, M * K * sizeof(int8_t)), "q8xi");
        check_cuda(cudaMalloc(&d_xs, M * (K / 32) * sizeof(float)), "q8xs");
        check_cuda(cudaMalloc(&d_xsum, M * (K / 32) * sizeof(float)), "q8xsum");
        check_cuda(cudaMalloc(&d_oi8, M * N * sizeof(int8_t)), "q8oi");
        check_cuda(cudaMalloc(&d_os, M * (N / 32) * sizeof(float)), "q8os");
        check_cuda(cudaMalloc(&d_osum, M * (N / 32) * sizeof(float)), "q8osum");
        check_cuda(cudaMalloc(&d_yg, M * N * sizeof(float)), "q8yg");
        check_cuda(cudaMalloc(&d_yg2, M * N * sizeof(float)), "q8yg2");
        check_cuda(cudaMalloc(&d_yu2, M * N * sizeof(float)), "q8yu2");

        check_cuda(cudaMemcpy(d_wg, h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice), "cpq8wg");
        check_cuda(cudaMemcpy(d_wu, h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice), "cpq8wu");
        check_cuda(cudaMemcpy(d_xf, h_xf.data(), h_xf.size() * sizeof(float), cudaMemcpyHostToDevice), "cpq8xf");

        launch_mg_f32_to_i8(d_xf, d_xi8, d_xs, d_xsum, M, K, stream);
        const bool ok1 = hf::ggml_q::launch_ggml_q4k_linear_q8_in(d_wg, d_xi8, d_xs, d_xsum, d_yg, M, N, K, stream);
        const bool ok2 = hf::ggml_q::launch_ggml_q4k_pair_q8_in(d_wg, d_wu, d_xi8, d_xs, d_xsum, d_yg2, d_yu2, M, N, K, stream);
        const bool ok3 = hf::ggml_q::launch_ggml_q4k_gate_up_silu_q8_in(
            d_wg, d_wu, d_xi8, d_xs, d_xsum, d_oi8, d_os, d_osum, M, N, K, stream);
        if (!ok1 || !ok2 || !ok3) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(NEFON_HIP_WMMA_GFX11)
            // q8_in launchers are gfx11-only and cleanly return false on other HIP targets;
            // the non-q8_in paths are covered by the earlier sections.
            std::fprintf(stderr, "[test_muse_glimmer] q8_in skipped on non-gfx11 HIP target\n");
#else
            std::fprintf(stderr, "FAIL: q8_in launchers returned false\n");
            return 1;
#endif
        }
#if !defined(__HIP_PLATFORM_AMD__) || defined(NEFON_HIP_WMMA_GFX11)
        if (ok1 && ok2 && ok3) {
        check_cuda(cudaStreamSynchronize(stream), "sync q8in");

        std::vector<float> got_g(M * N), got_g2(M * N), got_u2(M * N), got_os(M * (N / 32));
        std::vector<int8_t> got_oi8(M * N);
        check_cuda(cudaMemcpy(got_g.data(), d_yg, got_g.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpq8g");
        check_cuda(cudaMemcpy(got_g2.data(), d_yg2, got_g2.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpq8g2");
        check_cuda(cudaMemcpy(got_u2.data(), d_yu2, got_u2.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpq8u2");
        check_cuda(cudaMemcpy(got_oi8.data(), d_oi8, got_oi8.size() * sizeof(int8_t), cudaMemcpyDeviceToHost), "cpq8oi");
        check_cuda(cudaMemcpy(got_os.data(), d_os, got_os.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpq8os");

        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                const int idx = m * N + n;
                if (std::fabs(got_g[idx] - ref_g[idx]) > 0.01f * std::fmax(200.0f, std::fabs(ref_g[idx])) ||
                    std::fabs(got_g2[idx] - ref_g[idx]) > 0.01f * std::fmax(200.0f, std::fabs(ref_g[idx])) ||
                    std::fabs(got_u2[idx] - ref_u[idx]) > 0.01f * std::fmax(200.0f, std::fabs(ref_u[idx]))) {
                    std::fprintf(stderr, "FAIL q8in linear mismatch at (%d,%d): got=%.4f g2=%.4f ref=%.4f u2=%.4f refu=%.4f\n",
                                 m, n, got_g[idx], got_g2[idx], ref_g[idx], got_u2[idx], ref_u[idx]);
                    return 1;
                }
                const float exp_s = (ref_g[idx] / (1.0f + std::exp(-ref_g[idx]))) * ref_u[idx];
                const float q_step = got_os[m * (N / 32) + (n / 32)];
                const float got_s = float(got_oi8[idx]) * q_step;
                if (std::fabs(got_s - exp_s) > 1.5f * q_step + 0.035f * std::fabs(exp_s)) {
                    std::fprintf(stderr, "FAIL q8in silu mismatch at (%d,%d): got=%.4f exp=%.4f\n", m, n, got_s, exp_s);
                    return 1;
                }
            }
        }

        } // if (ok1 && ok2 && ok3)
#endif
        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_xf); cudaFree(d_xi8);
        cudaFree(d_xs); cudaFree(d_xsum); cudaFree(d_oi8); cudaFree(d_os);
        cudaFree(d_osum); cudaFree(d_yg); cudaFree(d_yg2); cudaFree(d_yu2);
    }

    // 7. KVarN paged global KV (K4V4 & K4V2) parity vs FP16 reference (multi-page + partial tail + decode split-K)
    {
        const int T = 530; // 4 full 128-token pages + 18 tail tokens
        const int HQ = 32, HKV = 2, D = 128;
        const int KVD = HKV * D, QD = HQ * D;
        const int n_pages = (T + 127) / 128;
        std::vector<int32_t> h_pt(n_pages);
        for (int p = 0; p < n_pages; ++p) h_pt[p] = n_pages - 1 - p; // reversed page order to test indirection

        std::vector<float> h_k(T * KVD), h_v(T * KVD), h_kn(D, 1.0f);
        std::vector<float> h_q(T * QD), h_gate(T * QD, 0.5f), h_qd(QD), h_gd(QD, 0.5f);
        for (int t = 0; t < T; ++t) {
            for (int hk = 0; hk < HKV; ++hk) {
                for (int d = 0; d < D; ++d) {
                    const int idx = (t * HKV + hk) * D + d;
                    h_k[idx] = 0.5f * std::sin(0.11f * float(d) + 0.03f * float(t) + 0.7f * float(hk));
                    h_v[idx] = 0.5f * std::sin(3.71f * float(d * d + 17 * d) + 0.7f * float(hk)) +
                               0.15f * std::sin(0.73f * float(d) + 1.37f * float(t));
                }
            }
        }
        for (int i = 0; i < T * QD; ++i) h_q[i] = 0.4f * std::sin(0.11f * float(i % D) + 0.03f * float((i / QD) % 17));
        for (int h = 0; h < HQ; ++h) {
            for (int d = 0; d < D; ++d) {
                h_qd[h * D + d] = 1.2f * std::sin(0.11f * float(d) + 0.03f * float(100 + h * 7) + 0.7f * float(h / 16));
            }
        }

        float *dk = nullptr, *dv = nullptr, *dkn = nullptr, *dq = nullptr, *dg = nullptr;
        float *dqd = nullptr, *dgd = nullptr, *dout_ref = nullptr, *dout_kv = nullptr, *dpart = nullptr;
        __half *dk_ref = nullptr, *dv_ref = nullptr, *dk_tail = nullptr, *dv_tail = nullptr, *dkv_scr = nullptr;
        float *drot = nullptr;
        uint8_t *dtiles = nullptr;
        int32_t *dpt = nullptr;

        const size_t tile_bytes_max = size_t(hf::kvarn::KVarNTileLayout::make(128, 4, 4).tile_bytes);
        check_cuda(cudaMalloc(&dk, T * KVD * sizeof(float)), "kv_dk");
        check_cuda(cudaMalloc(&dv, T * KVD * sizeof(float)), "kv_dv");
        check_cuda(cudaMalloc(&dkn, D * sizeof(float)), "kv_dkn");
        check_cuda(cudaMalloc(&dq, T * QD * sizeof(float)), "kv_dq");
        check_cuda(cudaMalloc(&dg, T * QD * sizeof(float)), "kv_dg");
        check_cuda(cudaMalloc(&dqd, QD * sizeof(float)), "kv_dqd");
        check_cuda(cudaMalloc(&dgd, QD * sizeof(float)), "kv_dgd");
        check_cuda(cudaMalloc(&dout_ref, T * QD * sizeof(float)), "kv_oref");
        check_cuda(cudaMalloc(&dout_kv, T * QD * sizeof(float)), "kv_okv");
        check_cuda(cudaMalloc(&dpart, 16ULL * HQ * 32ULL * (D + 2) * sizeof(float)), "kv_part");
        check_cuda(cudaMalloc(&dk_ref, n_pages * 128 * KVD * sizeof(__half)), "kv_kref");
        check_cuda(cudaMalloc(&dv_ref, n_pages * 128 * KVD * sizeof(__half)), "kv_vref");
        check_cuda(cudaMalloc(&dk_tail, 128 * KVD * sizeof(__half)), "kv_kt");
        check_cuda(cudaMalloc(&dv_tail, 128 * KVD * sizeof(__half)), "kv_vt");
        check_cuda(cudaMalloc(&dkv_scr, 2ULL * T * KVD * sizeof(__half)), "kv_scr");
        check_cuda(cudaMalloc(&drot, HKV * 128 * D * sizeof(float)), "kv_rot");
        check_cuda(cudaMalloc(&dtiles, n_pages * HKV * tile_bytes_max), "kv_tiles");
        check_cuda(cudaMalloc(&dpt, n_pages * sizeof(int32_t)), "kv_pt");

        check_cuda(cudaMemcpy(dk, h_k.data(), T * KVD * sizeof(float), cudaMemcpyHostToDevice), "cp_dk");
        check_cuda(cudaMemcpy(dv, h_v.data(), T * KVD * sizeof(float), cudaMemcpyHostToDevice), "cp_dv");
        check_cuda(cudaMemcpy(dkn, h_kn.data(), D * sizeof(float), cudaMemcpyHostToDevice), "cp_dkn");
        check_cuda(cudaMemcpy(dq, h_q.data(), T * QD * sizeof(float), cudaMemcpyHostToDevice), "cp_dq");
        check_cuda(cudaMemcpy(dg, h_gate.data(), T * QD * sizeof(float), cudaMemcpyHostToDevice), "cp_dg");
        check_cuda(cudaMemcpy(dqd, h_qd.data(), QD * sizeof(float), cudaMemcpyHostToDevice), "cp_dqd");
        check_cuda(cudaMemcpy(dgd, h_gd.data(), QD * sizeof(float), cudaMemcpyHostToDevice), "cp_dgd");
        check_cuda(cudaMemcpy(dpt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice), "cp_dpt");

        launch_mg_kv_norm_rope_store(dk, dv, dkn, dk_ref, dv_ref, 0, T, HKV, D, D, 10000.0f, 1e-6f, false, true, n_pages * 128, stream, nullptr, dpt);
        launch_mg_gqa_attention(dqd, dk_ref, dv_ref, dout_ref, T - 1, 1, HQ, HKV, D, 0, n_pages * 128, stream, dgd, dpart, nullptr, nullptr, dpt);
        check_cuda(cudaStreamSynchronize(stream), "sync kv_ref");
        std::vector<float> ref_d(QD);
        check_cuda(cudaMemcpy(ref_d.data(), dout_ref, QD * sizeof(float), cudaMemcpyDeviceToHost), "cp_oref");

        launch_mg_gqa_attention(dq, dk_ref, dv_ref, dout_ref, T - 16, 16, HQ, HKV, D, 0, n_pages * 128, stream, dg, dpart, nullptr, nullptr, dpt);
        check_cuda(cudaStreamSynchronize(stream), "sync kv_ref_m16");
        std::vector<float> ref_m16(16 * QD);
        check_cuda(cudaMemcpy(ref_m16.data(), dout_ref, 16 * QD * sizeof(float), cudaMemcpyDeviceToHost), "cp_oref_m16");

        for (int v_bits : {4, 2}) {
            const size_t tb = size_t(hf::kvarn::KVarNTileLayout::make(128, 4, v_bits).tile_bytes);
            launch_mg_kv_store_kvarn(dk, dv, dkn, dk_tail, dv_tail, dkv_scr, drot, dtiles, tb, h_pt.data(), 0, T - 1, HKV, 1e-6f, v_bits, stream);
            launch_mg_kv_store_kvarn(dk + (T - 1) * KVD, dv + (T - 1) * KVD, dkn, dk_tail, dv_tail, dkv_scr, drot, dtiles, tb, h_pt.data(), T - 1, 1, HKV, 1e-6f, v_bits, stream);
            launch_mg_gqa_attention_kvarn(dqd, dtiles, tb, dk_tail, dv_tail, dpt, dout_kv, T - 1, 1, HQ, HKV, v_bits, stream, dgd, dpart);
            check_cuda(cudaStreamSynchronize(stream), "sync kv_kvarn");
            std::vector<float> got_d(QD);
            check_cuda(cudaMemcpy(got_d.data(), dout_kv, QD * sizeof(float), cudaMemcpyDeviceToHost), "cp_okv");

            double dot = 0.0, nr = 0.0, ng = 0.0;
            for (int i = 0; i < QD; ++i) {
                dot += double(ref_d[i]) * double(got_d[i]);
                nr  += double(ref_d[i]) * double(ref_d[i]);
                ng  += double(got_d[i]) * double(got_d[i]);
            }
            const double cos_sim = dot / (std::sqrt(nr * ng) + 1e-12);
            std::printf("[test_muse_glimmer] KVarN K4V%d decode parity cosine=%.6f\n", v_bits, cos_sim);
            const double min_cos = (v_bits == 4) ? 0.995 : 0.93;
            if (cos_sim < min_cos) {
                std::fprintf(stderr, "FAIL: KVarN K4V%d cosine %.6f < %.2f\n", v_bits, cos_sim, min_cos);
                return 1;
            }

            launch_mg_gqa_attention_kvarn(dq, dtiles, tb, dk_tail, dv_tail, dpt, dout_kv, T - 16, 16, HQ, HKV, v_bits, stream, dg, dpart);
            check_cuda(cudaStreamSynchronize(stream), "sync kv_kvarn_m16");
            std::vector<float> got_m16(16 * QD);
            check_cuda(cudaMemcpy(got_m16.data(), dout_kv, 16 * QD * sizeof(float), cudaMemcpyDeviceToHost), "cp_okv_m16");
            double dot16 = 0.0, nr16 = 0.0, ng16 = 0.0;
            for (int i = 0; i < 16 * QD; ++i) {
                dot16 += double(ref_m16[i]) * double(got_m16[i]);
                nr16  += double(ref_m16[i]) * double(ref_m16[i]);
                ng16  += double(got_m16[i]) * double(got_m16[i]);
            }
            const double cos16 = dot16 / (std::sqrt(nr16 * ng16) + 1e-12);
            std::printf("[test_muse_glimmer] KVarN K4V%d verify(M=16) parity cosine=%.6f\n", v_bits, cos16);
            if (cos16 < min_cos) {
                std::fprintf(stderr, "FAIL: KVarN K4V%d verify(M=16) cosine %.6f < %.2f\n", v_bits, cos16, min_cos);
                return 1;
            }
        }

        cudaFree(dk); cudaFree(dv); cudaFree(dkn); cudaFree(dq); cudaFree(dg);
        cudaFree(dqd); cudaFree(dgd); cudaFree(dout_ref); cudaFree(dout_kv); cudaFree(dpart);
        cudaFree(dk_ref); cudaFree(dv_ref); cudaFree(dk_tail); cudaFree(dv_tail); cudaFree(dkv_scr);
        cudaFree(drot); cudaFree(dtiles); cudaFree(dpt);
    }

    {
        const int H = 512;
        const float eps = 1e-6f;
        std::vector<float> h_emb(H), h_hid(H), h_we(H), h_wh(H), h_ref(2 * H), h_got(2 * H);
        double ss0 = 0.0, ss1 = 0.0;
        for (int i = 0; i < H; ++i) {
            h_emb[i] = 0.1f * std::sin(float(i) * 0.13f);
            h_hid[i] = 0.2f * std::cos(float(i) * 0.07f);
            h_we[i] = 0.9f + 0.01f * float(i % 7);
            h_wh[i] = 1.1f - 0.01f * float(i % 5);
            ss0 += double(h_emb[i]) * h_emb[i];
            ss1 += double(h_hid[i]) * h_hid[i];
        }
        const float inv0 = 1.0f / std::sqrt(float(ss0 / H) + eps);
        const float inv1 = 1.0f / std::sqrt(float(ss1 / H) + eps);
        for (int i = 0; i < H; ++i) {
            h_ref[i] = h_emb[i] * inv0 * h_we[i];
            h_ref[H + i] = h_hid[i] * inv1 * h_wh[i];
        }
        float *de = nullptr, *dh = nullptr, *dwe = nullptr, *dwh = nullptr, *dcat = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&de, H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dh, H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dwe, H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dwh, H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dcat, 2 * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(de, h_emb.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dh, h_hid.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dwe, h_we.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(dwh, h_wh.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        launch_mg_mtp1_rmsnorm_concat(de, dh, dwe, dwh, dcat, H, eps, stream);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_got.data(), dcat, 2 * H * sizeof(float), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        float max_err = 0.0f;
        for (int i = 0; i < 2 * H; ++i) max_err = std::max(max_err, std::fabs(h_got[i] - h_ref[i]));
        std::printf("[test_muse_glimmer] MTP-1 rmsnorm_concat max_err=%.2e\n", max_err);
        if (max_err > 1e-5f) {
            std::fprintf(stderr, "FAIL: MTP-1 rmsnorm_concat max_err=%.2e\n", max_err);
            return 1;
        }
        cudaFree(de); cudaFree(dh); cudaFree(dwe); cudaFree(dwh); cudaFree(dcat);
    }

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX12)
    // gfx12 BF16 WMMA linear + fused Q4_K gate/up+SiLU parity.
    {
        auto repack_block_major = [](const std::vector<uint8_t>& row_major, int N, int K) {
            const int nb = K / 256;
            const size_t rb = size_t(nb) * 144;
            std::vector<uint8_t> out(row_major.size());
            for (int b = 0; b < nb; ++b)
                for (int r = 0; r < N; ++r)
                    std::memcpy(&out[(size_t(b) * size_t(N) + size_t(r)) * 144],
                                row_major.data() + size_t(r) * rb + size_t(b) * 144, 144);
            return out;
        };
        for (int tc = 0; tc < 2; ++tc) {
            const int M = tc == 0 ? 16 : 15;
            const int N = tc == 0 ? 160 : 256;
            const int K = 512;
            std::vector<__nv_bfloat16> hw(size_t(N) * K), hx(size_t(M) * K);
            for (size_t i = 0; i < hw.size(); ++i) hw[i] = __float2bfloat16(0.02f * std::sin(0.011f * float(i) + 0.3f));
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2bfloat16(0.5f * std::cos(0.017f * float(i) + 0.3f));
            std::vector<float> xf(size_t(M) * K);
            for (size_t i = 0; i < xf.size(); ++i) xf[i] = __bfloat162float(hx[i]);
            std::vector<float> ref(size_t(M) * N, 0.0f);
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    double s = 0.0;
                    for (int k = 0; k < K; ++k)
                        s += double(__bfloat162float(hw[size_t(n) * K + k])) * double(xf[size_t(m) * K + k]);
                    ref[size_t(m) * N + n] = float(s);
                }
            __nv_bfloat16 *dw, *dxb;
            float *dx, *dy, *dpart;
            check_cuda(cudaMalloc(&dw, hw.size() * sizeof(__nv_bfloat16)), "gfx12bw");
            check_cuda(cudaMalloc(&dxb, hx.size() * sizeof(__nv_bfloat16)), "gfx12bxb");
            check_cuda(cudaMalloc(&dx, xf.size() * sizeof(float)), "gfx12bx");
            check_cuda(cudaMalloc(&dy, ref.size() * sizeof(float)), "gfx12by");
            check_cuda(cudaMalloc(&dpart, 100000 * sizeof(float)), "gfx12bp");
            check_cuda(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "gfx12bwcp");
            check_cuda(cudaMemcpy(dx, xf.data(), xf.size() * sizeof(float), cudaMemcpyHostToDevice), "gfx12bxcp");
            const bool ok = hf::ggml_q::launch_ggml_linear_bf16_gfx12(
                dw, dx, dy, M, N, K, stream, dpart, 100000, dxb, hx.size());
            assert(ok);
            check_cuda(cudaStreamSynchronize(stream), "gfx12 bf16 sync");
            std::vector<float> got(ref.size());
            check_cuda(cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "gfx12bycp");
            float md = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) md = std::max(md, std::fabs(got[i] - ref[i]));
            std::printf("[test_muse_glimmer] gfx12 BF16 WMMA M=%d N=%d max_diff=%.3e\n", M, N, md);
            if (md > 5e-3f) { std::fprintf(stderr, "FAIL: gfx12 BF16 WMMA max_diff=%.3e\n", md); return 1; }
            cudaFree(dw); cudaFree(dxb); cudaFree(dx); cudaFree(dy); cudaFree(dpart);
        }
        for (int tc = 0; tc < 2; ++tc) {
            const int M = tc == 0 ? 16 : 5;
            const int N = tc == 0 ? 160 : 96;
            const int K = 512;
            const int nb = K / 256;
            const size_t row_bytes = size_t(nb) * 144;
            std::vector<uint8_t> hwg(size_t(N) * row_bytes), hwu(size_t(N) * row_bytes);
            for (size_t i = 0; i < hwg.size(); ++i) {
                hwg[i] = uint8_t((i * 53 + 7) & 0xFF);
                hwu[i] = uint8_t((i * 29 + 19) & 0xFF);
            }
            for (int r = 0; r < N; ++r)
                for (int sb = 0; sb < nb; ++sb) {
                    uint8_t* bg = &hwg[size_t(r) * row_bytes + size_t(sb) * 144];
                    uint8_t* bu = &hwu[size_t(r) * row_bytes + size_t(sb) * 144];
                    bg[0] = 0x00; bg[1] = 0x38; bg[2] = 0x00; bg[3] = 0x34;
                    bu[0] = 0x00; bu[1] = 0x38; bu[2] = 0x00; bu[3] = 0x30;
                    for (int b = 4; b < 16; ++b) { bg[b] &= 0x3F; bu[b] &= 0x3F; }
                }
            std::vector<float> hx(size_t(M) * K);
            for (int m = 0; m < M; ++m)
                for (int k = 0; k < K; ++k)
                    hx[size_t(m) * K + k] = std::sin(0.021f * float(m * 13 + k)) * 0.5f;
            auto rmg = repack_block_major(hwg, N, K);
            auto rmu = repack_block_major(hwu, N, K);
            uint8_t *dwg, *dwu;
            float *dx, *dy, *dyg, *dyu, *dpart;
            __half* dxf;
            check_cuda(cudaMalloc(&dwg, rmg.size()), "gfx12qwg");
            check_cuda(cudaMalloc(&dwu, rmu.size()), "gfx12qwu");
            check_cuda(cudaMalloc(&dx, hx.size() * sizeof(float)), "gfx12qx");
            check_cuda(cudaMalloc(&dy, size_t(M) * N * sizeof(float)), "gfx12qy");
            check_cuda(cudaMalloc(&dyg, size_t(M) * N * sizeof(float)), "gfx12qyg");
            check_cuda(cudaMalloc(&dyu, size_t(M) * N * sizeof(float)), "gfx12qyu");
            check_cuda(cudaMalloc(&dpart, 100000 * sizeof(float)), "gfx12qp");
            check_cuda(cudaMalloc(&dxf, hx.size() * sizeof(__half)), "gfx12qxf");
            check_cuda(cudaMemcpy(dwg, rmg.data(), rmg.size(), cudaMemcpyHostToDevice), "gfx12qwgcp");
            check_cuda(cudaMemcpy(dwu, rmu.data(), rmu.size(), cudaMemcpyHostToDevice), "gfx12qwucp");
            check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "gfx12qxcp");
            const bool ok_sep = hf::ggml_q::launch_ggml_q4k_linear_f16_gfx12(
                dwg, dx, dyg, M, N, K, stream, dpart, 100000, dxf, hx.size());
            const bool ok_sep2 = hf::ggml_q::launch_ggml_q4k_linear_f16_gfx12(
                dwu, dx, dyu, M, N, K, stream, dpart, 100000, dxf, hx.size());
            const bool ok_f = hf::ggml_q::launch_ggml_q4k_gate_up_silu_f16_gfx12(
                dwg, dwu, dx, dy, M, N, K, stream, dpart, 100000, dxf, hx.size());
            assert(ok_sep && ok_sep2 && ok_f);
            check_cuda(cudaStreamSynchronize(stream), "gfx12 q4k sync");
            std::vector<float> got(size_t(M) * N), sg(size_t(M) * N), su(size_t(M) * N);
            check_cuda(cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "gfx12qycp");
            check_cuda(cudaMemcpy(sg.data(), dyg, sg.size() * sizeof(float), cudaMemcpyDeviceToHost), "gfx12qygcp");
            check_cuda(cudaMemcpy(su.data(), dyu, su.size() * sizeof(float), cudaMemcpyDeviceToHost), "gfx12qyucp");
            float md = 0.0f, mag = 0.0f;
            for (size_t i = 0; i < got.size(); ++i) {
                const float exp_s = (sg[i] / (1.0f + std::exp(-sg[i]))) * su[i];
                md = std::max(md, std::fabs(got[i] - exp_s));
                mag = std::max(mag, std::fabs(exp_s));
            }
            std::printf("[test_muse_glimmer] gfx12 fused Q4K gate/up+SiLU M=%d N=%d max_diff=%.3e (rel %.2e)\n",
                        M, N, md, mag > 0.0f ? md / mag : 0.0f);
            if (md > 1e-3f * (1.0f + mag)) { std::fprintf(stderr, "FAIL: gfx12 fused Q4K max_diff=%.3e\n", md); return 1; }
            cudaFree(dwg); cudaFree(dwu); cudaFree(dx); cudaFree(dy); cudaFree(dyg); cudaFree(dyu);
            cudaFree(dpart); cudaFree(dxf);
        }
    }
#endif

    cudaStreamDestroy(stream);
    std::printf("[test_muse_glimmer] ALL PASSED\n");
    return 0;
}
