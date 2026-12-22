#include "ggml_quants.cuh"
#include "qwen4exp_kernels.cuh"
#include "arena_allocator.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace hf;
using namespace hf::ggml_q;

__global__ void bench_raw_u4_read_kernel(const uint4* __restrict__ src, uint32_t* __restrict__ sink, size_t n_u4) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    uint32_t acc = 0;
    for (; idx < n_u4; idx += stride) {
        const uint4 v = src[idx];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if ((threadIdx.x & 31) == 0 && acc == 0xDEADBEEFu) sink[blockIdx.x] = acc;
}

static uint16_t f32_to_fp16_bits(float v) {
    __half h = __float2half(v);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

static uint16_t f32_to_bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return uint16_t(u >> 16);
}

static void fill_valid_quant_bytes(uint32_t type, std::vector<uint8_t>& buf, int N, int K, std::mt19937& rng) {
    const size_t rb = row_bytes(type, K);
    buf.resize(size_t(N) * rb);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> f_dist(-0.5f, 0.5f);
    for (auto& b : buf) b = uint8_t(byte_dist(rng));

    // Patch scale fields to finite, well-scaled fp16/bf16/f32 values so no NaN/Inf occurs
    const int bs = ggml_type_block_size(type);
    const int bb = ggml_type_block_bytes(type);
    const int nb = (K / bs);
    for (int r = 0; r < N; ++r) {
        uint8_t* row = buf.data() + size_t(r) * rb;
        if (type == uint32_t(GgmlType::F32)) {
            float* fp = reinterpret_cast<float*>(row);
            for (int i = 0; i < K; ++i) fp[i] = f_dist(rng);
        } else if (type == uint32_t(GgmlType::F16)) {
            for (int i = 0; i < K; ++i) {
                uint16_t h = f32_to_fp16_bits(f_dist(rng));
                std::memcpy(row + i * 2, &h, 2);
            }
        } else if (type == uint32_t(GgmlType::BF16)) {
            for (int i = 0; i < K; ++i) {
                uint16_t h = f32_to_bf16_bits(f_dist(rng));
                std::memcpy(row + i * 2, &h, 2);
            }
        } else {
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = row + size_t(b) * size_t(bb);
                const uint16_t d  = f32_to_fp16_bits(0.01f * (1.0f + f_dist(rng)));
                const uint16_t dm = f32_to_fp16_bits(0.005f * (1.0f + f_dist(rng)));
                if (type == uint32_t(GgmlType::Q6_K)) {
                    std::memcpy(blk + 208, &d, 2);
                } else if (type == uint32_t(GgmlType::Q2_K)) {
                    std::memcpy(blk + 80, &d, 2);
                    std::memcpy(blk + 82, &dm, 2);
                } else if (type == uint32_t(GgmlType::Q3_K)) {
                    std::memcpy(blk + 108, &d, 2);
                } else if (type == uint32_t(GgmlType::Q4_K) || type == uint32_t(GgmlType::Q5_K)) {
                    std::memcpy(blk + 0, &d, 2);
                    std::memcpy(blk + 2, &dm, 2);
                } else {
                    std::memcpy(blk + 0, &d, 2);
                }
            }
        }
    }
}

int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);

    const uint32_t types[] = {
        uint32_t(GgmlType::F32),
        uint32_t(GgmlType::F16),
        uint32_t(GgmlType::BF16),
        uint32_t(GgmlType::Q4_0),
        uint32_t(GgmlType::Q5_0),
        uint32_t(GgmlType::Q8_0),
        uint32_t(GgmlType::Q2_0),
        uint32_t(GgmlType::Q2_K),
        uint32_t(GgmlType::Q3_K),
        uint32_t(GgmlType::Q4_K),
        uint32_t(GgmlType::Q5_K),
        uint32_t(GgmlType::Q6_K),
        uint32_t(GgmlType::IQ4_NL),
        uint32_t(GgmlType::IQ4_XS),
        uint32_t(GgmlType::IQ3_XXS),
        uint32_t(GgmlType::IQ3_S),
        uint32_t(GgmlType::IQ2_XXS),
        uint32_t(GgmlType::IQ2_XS),
        uint32_t(GgmlType::IQ2_S),
    };

    const int N = 64, K = 512, M = 6;
    std::vector<float> h_x(M * K);
    for (auto& v : h_x) v = x_dist(rng);

    float *d_x = nullptr, *d_y = nullptr;
    __nv_bfloat16 *d_x_bf = nullptr, *d_w_bf = nullptr, *d_y_bf = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_x, M * K * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_y, M * N * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_x_bf, M * K * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_w_bf, N * K * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_y_bf, M * N * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    for (uint32_t t : types) {
        std::vector<uint8_t> h_w;
        fill_valid_quant_bytes(t, h_w, N, K, rng);

        void* d_w = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
        HF_CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

        // 1. M=1 GEMV GPU vs CPU
        std::vector<float> ref_y(N), gpu_y(N);
        gemv_cpu(t, h_w.data(), h_x.data(), ref_y.data(), N, K);
        launch_ggml_gemv_f32(t, d_w, d_x, d_y, N, K, nullptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        HF_CUDA_CHECK(cudaMemcpy(gpu_y.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));

        float max_diff_m1 = 0.0f, max_ref_m1 = 1.0f;
        for (int i = 0; i < N; ++i) {
            max_diff_m1 = std::max(max_diff_m1, std::fabs(ref_y[i] - gpu_y[i]));
            max_ref_m1  = std::max(max_ref_m1,  std::fabs(ref_y[i]));
        }
        const float rel_m1 = max_diff_m1 / max_ref_m1;

        // 2. M=6 linear (dequant BF16 + cublasGemmEx) vs CPU
        launch_ggml_linear(t, d_w, d_x, d_y, M, N, K, d_x_bf, d_w_bf, size_t(N) * K, d_y_bf, cublas, nullptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> gpu_ym(M * N);
        HF_CUDA_CHECK(cudaMemcpy(gpu_ym.data(), d_y, M * N * sizeof(float), cudaMemcpyDeviceToHost));
        float max_diff_m6 = 0.0f, max_ref_m6 = 1.0f;
        for (int m = 0; m < M; ++m) {
            gemv_cpu(t, h_w.data(), h_x.data() + m * K, ref_y.data(), N, K);
            for (int i = 0; i < N; ++i) {
                max_diff_m6 = std::max(max_diff_m6, std::fabs(ref_y[i] - gpu_ym[m * N + i]));
                max_ref_m6  = std::max(max_ref_m6,  std::fabs(ref_y[i]));
            }
        }
        const float rel_m6 = max_diff_m6 / max_ref_m6;

        std::printf("  %-8s (type %2u): M=1 rel_diff=%.2e, M=6(BF16) rel_diff=%.2e\n",
                    ggml_type_name(t), t, rel_m1, rel_m6);
        if (rel_m1 > 1e-5f || rel_m6 > 2e-2f || std::isnan(max_diff_m1) || std::isnan(max_diff_m6)) {
            std::fprintf(stderr, "FAIL on %s!\n", ggml_type_name(t));
            return 1;
        }
        (void)cudaFree(d_w);
    }

    // 3. MoE M=1 fused gate+up+SiLU + down accumulate (IQ2_XS gate/up + Q2_0 down, H=2560, FF=640, top_k=10)
    {
        const int H = 2560, FF = 640, E = 10;
        const uint32_t g_type = uint32_t(GgmlType::IQ2_XS);
        const uint32_t u_type = uint32_t(GgmlType::IQ2_XS);
        const uint32_t d_type = uint32_t(GgmlType::Q2_0);
        std::vector<float> x_moe(H), y_ref(H, 0.0f), y_gpu(H, 0.0f), w_e(E);
        for (auto& v : x_moe) v = x_dist(rng);
        for (int e = 0; e < E; ++e) w_e[e] = 0.05f + 0.01f * e;

        std::vector<std::vector<uint8_t>> hg(E), hu(E), hd(E);
        std::vector<void*> dg_ptrs(E), du_ptrs(E), dd_ptrs(E);
        for (int e = 0; e < E; ++e) {
            fill_valid_quant_bytes(g_type, hg[e], FF, H, rng);
            fill_valid_quant_bytes(u_type, hu[e], FF, H, rng);
            fill_valid_quant_bytes(d_type, hd[e], H, FF, rng);
            moe_expert_accum_cpu(g_type, hg[e].data(), u_type, hu[e].data(), d_type, hd[e].data(),
                                 x_moe.data(), y_ref.data(), w_e[e], H, FF);
            HF_CUDA_CHECK(cudaMalloc(&dg_ptrs[e], hg[e].size()));
            HF_CUDA_CHECK(cudaMalloc(&du_ptrs[e], hu[e].size()));
            HF_CUDA_CHECK(cudaMalloc(&dd_ptrs[e], hd[e].size()));
            HF_CUDA_CHECK(cudaMemcpy(dg_ptrs[e], hg[e].data(), hg[e].size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(du_ptrs[e], hu[e].data(), hu[e].size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dd_ptrs[e], hd[e].data(), hd[e].size(), cudaMemcpyHostToDevice));
        }
        void **d_g_arr = nullptr, **d_u_arr = nullptr, **d_d_arr = nullptr;
        float *d_x_m = nullptr, *d_inter = nullptr, *d_y_m = nullptr, *d_we = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_g_arr, E * sizeof(void*)));
        HF_CUDA_CHECK(cudaMalloc(&d_u_arr, E * sizeof(void*)));
        HF_CUDA_CHECK(cudaMalloc(&d_d_arr, E * sizeof(void*)));
        HF_CUDA_CHECK(cudaMalloc(&d_x_m, H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_inter, E * FF * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_y_m, H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_we, E * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(d_g_arr, dg_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_u_arr, du_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_d_arr, dd_ptrs.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_x_m, x_moe.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_we, w_e.data(), E * sizeof(float), cudaMemcpyHostToDevice));

        launch_ggml_moe_gate_up_silu_m1(g_type, u_type, d_g_arr, d_u_arr, d_x_m, d_inter, E, H, FF, nullptr);
        launch_ggml_moe_down_accum_m1(d_type, d_d_arr, d_we, d_inter, d_y_m, E, H, FF, false, nullptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        HF_CUDA_CHECK(cudaMemcpy(y_gpu.data(), d_y_m, H * sizeof(float), cudaMemcpyDeviceToHost));

        float max_diff = 0.0f;
        for (int i = 0; i < H; ++i) max_diff = std::max(max_diff, std::fabs(y_ref[i] - y_gpu[i]));
        std::printf("  MoE M=1 (10x IQ2_XS+Q2_0, H=2560, FF=640): max_diff=%.2e\n", max_diff);
        if (max_diff > 1e-4f || std::isnan(max_diff)) {
            std::fprintf(stderr, "FAIL on MoE M=1!\n");
            return 1;
        }

        // 4. Batched M=4 direct-quant MoE parity check (same weights, 4 tokens x 3 experts = 12 pairs)
        {
            const int MB = 4, KB = 3, NP = MB * KB;
            std::vector<float> xb(MB * H), yb_ref(MB * H, 0.0f), yb_gpu(MB * H, 0.0f);
            for (auto& v : xb) v = x_dist(rng);
            std::vector<void*> h_pg(NP), h_pu(NP), h_td(NP);
            std::vector<int32_t> h_pt(NP), h_tp(NP), h_toff(MB + 1);
            std::vector<float> h_tw(NP);
            int idx = 0;
            for (int m = 0; m < MB; ++m) {
                h_toff[m] = idx;
                for (int k = 0; k < KB; ++k) {
                    const int e = (m * 3 + k) % E;
                    h_pg[idx] = dg_ptrs[e];
                    h_pu[idx] = du_ptrs[e];
                    h_pt[idx] = m;
                    h_td[idx] = dd_ptrs[e];
                    h_tp[idx] = idx;
                    h_tw[idx] = w_e[e];
                    moe_expert_accum_cpu(g_type, hg[e].data(), u_type, hu[e].data(), d_type, hd[e].data(),
                                         xb.data() + size_t(m) * H, yb_ref.data() + size_t(m) * H, w_e[e], H, FF);
                    ++idx;
                }
            }
            h_toff[MB] = idx;

            void **d_pg = nullptr, **d_pu = nullptr, **d_td = nullptr;
            int32_t *d_pt = nullptr, *d_tp = nullptr, *d_toff = nullptr;
            float *d_xb = nullptr, *d_yb = nullptr, *d_ib = nullptr, *d_tw = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&d_pg, NP * sizeof(void*)));
            HF_CUDA_CHECK(cudaMalloc(&d_pu, NP * sizeof(void*)));
            HF_CUDA_CHECK(cudaMalloc(&d_td, NP * sizeof(void*)));
            HF_CUDA_CHECK(cudaMalloc(&d_pt, NP * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMalloc(&d_tp, NP * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMalloc(&d_toff, (MB + 1) * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMalloc(&d_xb, MB * H * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&d_yb, MB * H * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&d_ib, NP * FF * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&d_tw, NP * sizeof(float)));
            HF_CUDA_CHECK(cudaMemset(d_yb, 0, MB * H * sizeof(float)));
            HF_CUDA_CHECK(cudaMemcpy(d_pg, h_pg.data(), NP * sizeof(void*), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_pu, h_pu.data(), NP * sizeof(void*), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_td, h_td.data(), NP * sizeof(void*), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), NP * sizeof(int32_t), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_tp, h_tp.data(), NP * sizeof(int32_t), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_toff, h_toff.data(), (MB + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_xb, xb.data(), MB * H * sizeof(float), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_tw, h_tw.data(), NP * sizeof(float), cudaMemcpyHostToDevice));

            launch_ggml_moe_batched_gate_up_silu(g_type, u_type, d_pg, d_pu, d_pt, d_xb, d_ib, NP, H, FF, nullptr);
            launch_ggml_moe_batched_down_accum(d_type, d_td, d_tp, d_tw, d_toff, d_ib, d_yb, MB, H, FF, nullptr);
            HF_CUDA_CHECK(cudaDeviceSynchronize());
            HF_CUDA_CHECK(cudaMemcpy(yb_gpu.data(), d_yb, MB * H * sizeof(float), cudaMemcpyDeviceToHost));

            float bdiff = 0.0f;
            for (int i = 0; i < MB * H; ++i) bdiff = std::max(bdiff, std::fabs(yb_ref[i] - yb_gpu[i]));
            std::printf("  MoE Batched M=4 (12 pairs IQ2_XS+Q2_0): max_diff=%.2e\n", bdiff);
            if (bdiff > 1e-4f || std::isnan(bdiff)) {
                std::fprintf(stderr, "FAIL on MoE Batched M=4!\n");
                return 1;
            }

            // 5. Expert-Grouped TILE_T=8 M=6 parity check (multiple tokens sharing experts, cnt=1..6!)
            {
                const int MG = 6;
                std::vector<float> xg(MG * H), yg_ref(MG * H, 0.0f), yg_gpu(MG * H, 0.0f);
                for (auto& v : xg) v = x_dist(rng);
                std::vector<std::vector<int>> exp_toks(E);
                for (int m = 0; m < MG; ++m) {
                    exp_toks[0].push_back(m);           // cnt=6 (multi-token tile)
                    exp_toks[1 + (m % 2)].push_back(m); // cnt=3 (multi-token tile)
                    exp_toks[3 + m].push_back(m);       // cnt=1 (fast single-token tile)
                }
                std::vector<void*> h_tg, h_tu, h_td2;
                std::vector<int32_t> h_tpo, h_tcnt, h_ptok;
                std::vector<float> h_pw;
                int ntiles = 0, npairs = 0;
                for (int e = 0; e < E; ++e) {
                    if (exp_toks[e].empty()) continue;
                    h_tg.push_back(dg_ptrs[e]);
                    h_tu.push_back(du_ptrs[e]);
                    h_td2.push_back(dd_ptrs[e]);
                    h_tpo.push_back(npairs);
                    h_tcnt.push_back(int(exp_toks[e].size()));
                    ++ntiles;
                    for (int m : exp_toks[e]) {
                        h_ptok.push_back(m);
                        h_pw.push_back(w_e[e]);
                        moe_expert_accum_cpu(g_type, hg[e].data(), u_type, hu[e].data(), d_type, hd[e].data(),
                                             xg.data() + size_t(m) * H, yg_ref.data() + size_t(m) * H, w_e[e], H, FF);
                        ++npairs;
                    }
                }
                void **dtg = nullptr, **dtu = nullptr, **dtd = nullptr;
                int32_t *dtpo = nullptr, *dtcnt = nullptr, *dptok = nullptr;
                float *dxg = nullptr, *dyg = nullptr, *dig = nullptr, *dpw = nullptr;
                HF_CUDA_CHECK(cudaMalloc(&dtg, ntiles * sizeof(void*)));
                HF_CUDA_CHECK(cudaMalloc(&dtu, ntiles * sizeof(void*)));
                HF_CUDA_CHECK(cudaMalloc(&dtd, ntiles * sizeof(void*)));
                HF_CUDA_CHECK(cudaMalloc(&dtpo, ntiles * sizeof(int32_t)));
                HF_CUDA_CHECK(cudaMalloc(&dtcnt, ntiles * sizeof(int32_t)));
                HF_CUDA_CHECK(cudaMalloc(&dptok, npairs * sizeof(int32_t)));
                HF_CUDA_CHECK(cudaMalloc(&dpw, npairs * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dxg, MG * H * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dyg, MG * H * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dig, npairs * FF * sizeof(float)));
                HF_CUDA_CHECK(cudaMemset(dyg, 0, MG * H * sizeof(float)));
                HF_CUDA_CHECK(cudaMemcpy(dtg, h_tg.data(), ntiles * sizeof(void*), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dtu, h_tu.data(), ntiles * sizeof(void*), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dtd, h_td2.data(), ntiles * sizeof(void*), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dtpo, h_tpo.data(), ntiles * sizeof(int32_t), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dtcnt, h_tcnt.data(), ntiles * sizeof(int32_t), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dptok, h_ptok.data(), npairs * sizeof(int32_t), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dpw, h_pw.data(), npairs * sizeof(float), cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(dxg, xg.data(), MG * H * sizeof(float), cudaMemcpyHostToDevice));

                launch_ggml_moe_grouped_gate_up_silu(g_type, u_type, dtg, dtu, dtpo, dtcnt, dptok, dxg, dig, ntiles, H, FF, nullptr);
                launch_ggml_moe_grouped_down_accum(d_type, dtd, dtpo, dtcnt, dptok, dpw, dig, dyg, ntiles, H, FF, nullptr);
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                HF_CUDA_CHECK(cudaMemcpy(yg_gpu.data(), dyg, MG * H * sizeof(float), cudaMemcpyDeviceToHost));

                float gdiff = 0.0f;
                for (int i = 0; i < MG * H; ++i) gdiff = std::max(gdiff, std::fabs(yg_ref[i] - yg_gpu[i]));
                std::printf("  MoE Grouped TILE_T=8 M=6 (%d tiles, %d pairs): max_diff=%.2e\n", ntiles, npairs, gdiff);
                if (gdiff > 1e-4f || std::isnan(gdiff)) {
                    std::fprintf(stderr, "FAIL on MoE Grouped TILE_T=8!\n");
                    return 1;
                }

                // 6. Wave-Batched BF16 WMMA MoE parity check (B=3 experts, 24..32 pairs)
                {
                    const int MW = 20, BW = 3;
                    std::vector<float> xw(MW * H), yw_ref(MW * H, 0.0f), yw_gpu(MW * H, 0.0f);
                    for (auto& v : xw) v = x_dist(rng);
                    std::vector<void*> h_wg(BW), h_wu(BW), h_wd(BW);
                    std::vector<int> h_wpo(BW), h_wcnt(BW);
                    std::vector<int32_t> h_wtok;
                    std::vector<float> h_ww;
                    for (int b = 0; b < BW; ++b) {
                        h_wg[b] = dg_ptrs[b];
                        h_wu[b] = du_ptrs[b];
                        h_wd[b] = dd_ptrs[b];
                        h_wpo[b] = int(h_wtok.size());
                        h_wcnt[b] = MW;
                        for (int m = 0; m < MW; ++m) {
                            h_wtok.push_back(m);
                            h_ww.push_back(w_e[b]);
                            moe_expert_accum_cpu(g_type, hg[b].data(), u_type, hu[b].data(), d_type, hd[b].data(),
                                                 xw.data() + size_t(m) * H, yw_ref.data() + size_t(m) * H, w_e[b], H, FF);
                        }
                    }
                    const int tot_p = int(h_wtok.size());
                    void **dwg = nullptr, **dwu = nullptr, **dwd = nullptr;
                    int32_t* dwtok = nullptr;
                    float *dxw = nullptr, *dyw = nullptr, *dww = nullptr;
                    __nv_bfloat16* dscr = nullptr;
                    HF_CUDA_CHECK(cudaMalloc(&dwg, BW * sizeof(void*)));
                    HF_CUDA_CHECK(cudaMalloc(&dwu, BW * sizeof(void*)));
                    HF_CUDA_CHECK(cudaMalloc(&dwd, BW * sizeof(void*)));
                    HF_CUDA_CHECK(cudaMalloc(&dwtok, tot_p * sizeof(int32_t)));
                    HF_CUDA_CHECK(cudaMalloc(&dww, tot_p * sizeof(float)));
                    HF_CUDA_CHECK(cudaMalloc(&dxw, MW * H * sizeof(float)));
                    HF_CUDA_CHECK(cudaMalloc(&dyw, MW * H * sizeof(float)));
                    HF_CUDA_CHECK(cudaMalloc(&dscr, (16ULL << 20) * sizeof(__nv_bfloat16)));
                    HF_CUDA_CHECK(cudaMemset(dyw, 0, MW * H * sizeof(float)));
                    HF_CUDA_CHECK(cudaMemcpy(dwg, h_wg.data(), BW * sizeof(void*), cudaMemcpyHostToDevice));
                    HF_CUDA_CHECK(cudaMemcpy(dwu, h_wu.data(), BW * sizeof(void*), cudaMemcpyHostToDevice));
                    HF_CUDA_CHECK(cudaMemcpy(dwd, h_wd.data(), BW * sizeof(void*), cudaMemcpyHostToDevice));
                    HF_CUDA_CHECK(cudaMemcpy(dwtok, h_wtok.data(), tot_p * sizeof(int32_t), cudaMemcpyHostToDevice));
                    HF_CUDA_CHECK(cudaMemcpy(dww, h_ww.data(), tot_p * sizeof(float), cudaMemcpyHostToDevice));
                    HF_CUDA_CHECK(cudaMemcpy(dxw, xw.data(), MW * H * sizeof(float), cudaMemcpyHostToDevice));

                    launch_ggml_moe_batched_wmma(
                        g_type, u_type, d_type, dwg, dwu, dwd, h_wpo.data(), h_wcnt.data(),
                        BW, tot_p, dwtok, dww, dxw, dyw, H, FF, dscr, cublas, nullptr);
                    HF_CUDA_CHECK(cudaDeviceSynchronize());
                    HF_CUDA_CHECK(cudaMemcpy(yw_gpu.data(), dyw, MW * H * sizeof(float), cudaMemcpyDeviceToHost));

                    float wdiff = 0.0f, wref = 1.0f;
                    for (int i = 0; i < MW * H; ++i) {
                        wdiff = std::max(wdiff, std::fabs(yw_ref[i] - yw_gpu[i]));
                        wref  = std::max(wref,  std::fabs(yw_ref[i]));
                    }
                    const float wrel = wdiff / wref;
                    std::printf("  MoE Batched WMMA B=3 M=20 (%d pairs): rel_diff=%.2e\n", tot_p, wrel);
                    if (wrel > 2e-2f || std::isnan(wdiff)) {
                        std::fprintf(stderr, "FAIL on MoE Batched WMMA!\n");
                        return 1;
                    }

                    // 7. Fused Dequant-in-LDS Grouped BF16 WMMA MoE (gfx1100, exercises multi-tile cnt=72 > 64!)
                    if (has_fused_moe_wmma()) {
                        const int MF = 72;
                        std::vector<float> xf(MF * H), yf_ref(MF * H, 0.0f), yf_gpu(MF * H, 0.0f);
                        for (auto& v : xf) v = x_dist(rng);
                        std::vector<int32_t> h_fpo(BW), h_fcnt(BW), h_ftok;
                        std::vector<float> h_fw;
                        for (int b = 0; b < BW; ++b) {
                            const int cnt = (b == 0) ? 72 : (b == 1 ? 19 : 8);
                            h_fpo[b] = int32_t(h_ftok.size());
                            h_fcnt[b] = cnt;
                            for (int m = 0; m < cnt; ++m) {
                                h_ftok.push_back(m);
                                h_fw.push_back(w_e[b]);
                                moe_expert_accum_cpu(g_type, hg[b].data(), u_type, hu[b].data(), d_type, hd[b].data(),
                                                     xf.data() + size_t(m) * H, yf_ref.data() + size_t(m) * H, w_e[b], H, FF);
                            }
                        }
                        const int ftot = int(h_ftok.size());
                        int32_t *dfpo = nullptr, *dfcnt = nullptr, *dftok = nullptr;
                        float *dxf = nullptr, *dyf = nullptr, *dfw = nullptr;
                        __nv_bfloat16 *dxbf = nullptr, *dibf = nullptr;
                        HF_CUDA_CHECK(cudaMalloc(&dfpo, BW * sizeof(int32_t)));
                        HF_CUDA_CHECK(cudaMalloc(&dfcnt, BW * sizeof(int32_t)));
                        HF_CUDA_CHECK(cudaMalloc(&dftok, ftot * sizeof(int32_t)));
                        HF_CUDA_CHECK(cudaMalloc(&dfw, ftot * sizeof(float)));
                        HF_CUDA_CHECK(cudaMalloc(&dxf, MF * H * sizeof(float)));
                        HF_CUDA_CHECK(cudaMalloc(&dyf, MF * H * sizeof(float)));
                        HF_CUDA_CHECK(cudaMalloc(&dxbf, MF * H * sizeof(__nv_bfloat16)));
                        HF_CUDA_CHECK(cudaMalloc(&dibf, ftot * FF * sizeof(__nv_bfloat16)));
                        HF_CUDA_CHECK(cudaMemset(dyf, 0, MF * H * sizeof(float)));
                        HF_CUDA_CHECK(cudaMemcpy(dfpo, h_fpo.data(), BW * sizeof(int32_t), cudaMemcpyHostToDevice));
                        HF_CUDA_CHECK(cudaMemcpy(dfcnt, h_fcnt.data(), BW * sizeof(int32_t), cudaMemcpyHostToDevice));
                        HF_CUDA_CHECK(cudaMemcpy(dftok, h_ftok.data(), ftot * sizeof(int32_t), cudaMemcpyHostToDevice));
                        HF_CUDA_CHECK(cudaMemcpy(dfw, h_fw.data(), ftot * sizeof(float), cudaMemcpyHostToDevice));
                        HF_CUDA_CHECK(cudaMemcpy(dxf, xf.data(), MF * H * sizeof(float), cudaMemcpyHostToDevice));

                        launch_f32_to_bf16(dxf, dxbf, size_t(MF) * size_t(H), nullptr);
                        launch_ggml_moe_fused_wmma(
                            g_type, u_type, d_type, dwg, dwu, dwd, dfpo, dfcnt, BW,
                            dftok, dfw, dxbf, dibf, dyf, H, FF, nullptr);
                        HF_CUDA_CHECK(cudaDeviceSynchronize());
                        HF_CUDA_CHECK(cudaMemcpy(yf_gpu.data(), dyf, MF * H * sizeof(float), cudaMemcpyDeviceToHost));

                        float fdiff = 0.0f, fref = 1.0f;
                        for (int i = 0; i < MF * H; ++i) {
                            fdiff = std::max(fdiff, std::fabs(yf_ref[i] - yf_gpu[i]));
                            fref  = std::max(fref,  std::fabs(yf_ref[i]));
                        }
                        const float frel = fdiff / fref;
                        std::printf("  MoE Fused-LDS WMMA B=3 cnt=[72,19,8] (%d pairs): rel_diff=%.2e\n", ftot, frel);
                        if (frel > 2e-2f || std::isnan(fdiff)) {
                            std::fprintf(stderr, "FAIL on MoE Fused-LDS WMMA!\n");
                            return 1;
                        }
                        (void)cudaFree(dfpo); (void)cudaFree(dfcnt); (void)cudaFree(dftok);
                        (void)cudaFree(dfw); (void)cudaFree(dxf); (void)cudaFree(dyf);
                        (void)cudaFree(dxbf); (void)cudaFree(dibf);
                    }
                    (void)cudaFree(dwg); (void)cudaFree(dwu); (void)cudaFree(dwd);
                    (void)cudaFree(dwtok); (void)cudaFree(dww); (void)cudaFree(dxw);
                    (void)cudaFree(dyw); (void)cudaFree(dscr);
                }
                (void)cudaFree(dtg); (void)cudaFree(dtu); (void)cudaFree(dtd);
                (void)cudaFree(dtpo); (void)cudaFree(dtcnt); (void)cudaFree(dptok);
                (void)cudaFree(dpw); (void)cudaFree(dxg); (void)cudaFree(dyg); (void)cudaFree(dig);
            }
            (void)cudaFree(d_pg); (void)cudaFree(d_pu); (void)cudaFree(d_td);
            (void)cudaFree(d_pt); (void)cudaFree(d_tp); (void)cudaFree(d_toff);
            (void)cudaFree(d_xb); (void)cudaFree(d_yb); (void)cudaFree(d_ib); (void)cudaFree(d_tw);
        }

        for (int e = 0; e < E; ++e) { (void)cudaFree(dg_ptrs[e]); (void)cudaFree(du_ptrs[e]); (void)cudaFree(dd_ptrs[e]); }
        (void)cudaFree(d_g_arr); (void)cudaFree(d_u_arr); (void)cudaFree(d_d_arr);
        (void)cudaFree(d_x_m); (void)cudaFree(d_inter); (void)cudaFree(d_y_m); (void)cudaFree(d_we);
    }

    // 6. Chunkwise Parallel BF16 WMMA GDN Recurrence parity test (M=100 non-multiple of 32, K_HEADS=2, V_HEADS=4, D=128)
    {
        constexpr int MG = 100, KH = 2, VH = 4, D = 128;
        const int k_dim = KH * D, v_dim = VH * D, qkv_dim = 2 * k_dim + v_dim;
        std::vector<float> h_qkv(size_t(MG) * qkv_dim);
        std::vector<float> h_g(size_t(MG) * VH);
        std::vector<float> h_beta(size_t(MG) * VH);
        std::vector<float> h_state0(size_t(VH) * D * D);
        std::uniform_real_distribution<float> g_dist(-0.4f, -0.01f);
        std::uniform_real_distribution<float> b_dist(0.05f, 0.85f);
        for (auto& v : h_qkv)    v = x_dist(rng);
        for (auto& v : h_g)      v = g_dist(rng);
        for (auto& v : h_beta)   v = b_dist(rng);
        for (auto& v : h_state0) v = 0.25f * x_dist(rng);

        // Exact FP32 sequential CPU reference
        std::vector<float> ref_state = h_state0;
        std::vector<float> ref_out(size_t(MG) * v_dim, 0.0f);
        constexpr float Q_SCALE = 0.08838834764831845f;
        for (int t = 0; t < MG; ++t) {
            const float* row = h_qkv.data() + size_t(t) * qkv_dim;
            for (int vh = 0; vh < VH; ++vh) {
                const int kh = vh % KH;
                const float* q = row + kh * D;
                const float* k = row + k_dim + kh * D;
                const float* v = row + 2 * k_dim + vh * D;
                float qsq = 0.0f, ksq = 0.0f;
                for (int d = 0; d < D; ++d) { qsq += q[d] * q[d]; ksq += k[d] * k[d]; }
                const float iq = Q_SCALE / std::sqrt(qsq + 1e-6f);
                const float ik = 1.0f    / std::sqrt(ksq + 1e-6f);
                float qn[D], kn[D];
                for (int d = 0; d < D; ++d) { qn[d] = q[d] * iq; kn[d] = k[d] * ik; }
                const float ge = std::exp(h_g[t * VH + vh]);
                const float be = h_beta[t * VH + vh];
                float* S = ref_state.data() + size_t(vh) * D * D;
                float kv_mem[D] = {};
                for (int r = 0; r < D; ++r) {
                    for (int c = 0; c < D; ++c) {
                        S[r * D + c] *= ge;
                        kv_mem[c] += S[r * D + c] * kn[r];
                    }
                }
                float delta[D];
                for (int c = 0; c < D; ++c) delta[c] = (v[c] - kv_mem[c]) * be;
                float* o = ref_out.data() + (size_t(t) * VH + vh) * D;
                for (int c = 0; c < D; ++c) o[c] = 0.0f;
                for (int r = 0; r < D; ++r) {
                    for (int c = 0; c < D; ++c) {
                        S[r * D + c] += kn[r] * delta[c];
                        o[c] += S[r * D + c] * qn[r];
                    }
                }
            }
        }

        float *d_qkv = nullptr, *d_g = nullptr, *d_b = nullptr, *d_st = nullptr, *d_out = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_g,   h_g.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_b,   h_beta.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_st,  h_state0.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_out, ref_out.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_g,   h_g.data(),   h_g.size() * sizeof(float),   cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_b,   h_beta.data(),h_beta.size() * sizeof(float),cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_st,  h_state0.data(), h_state0.size() * sizeof(float), cudaMemcpyHostToDevice));

        hf::qwen4exp::launch_gdn_recurrence(d_qkv, d_g, d_b, d_st, d_out, MG, KH, VH, D, nullptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> gpu_out(ref_out.size()), gpu_state(ref_state.size());
        HF_CUDA_CHECK(cudaMemcpy(gpu_out.data(), d_out, ref_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(gpu_state.data(), d_st, ref_state.size() * sizeof(float), cudaMemcpyDeviceToHost));

        float odiff = 0.0f, oref = 1e-6f, sdiff = 0.0f, sref = 1e-6f;
        for (size_t i = 0; i < ref_out.size(); ++i) {
            odiff = std::max(odiff, std::fabs(ref_out[i] - gpu_out[i]));
            oref  = std::max(oref,  std::fabs(ref_out[i]));
        }
        for (size_t i = 0; i < ref_state.size(); ++i) {
            sdiff = std::max(sdiff, std::fabs(ref_state[i] - gpu_state[i]));
            sref  = std::max(sref,  std::fabs(ref_state[i]));
        }
        const float orel = odiff / oref, srel = sdiff / sref;
        std::printf("  GDN Pre-Norm Recurrence (M=%d): out_rel=%.2e state_rel=%.2e\n", MG, orel, srel);
        if (orel > 1e-4f || srel > 1e-4f || std::isnan(odiff) || std::isnan(sdiff)) {
            std::fprintf(stderr, "FAIL on GDN Pre-Norm Recurrence!\n");
            return 1;
        }
        (void)cudaFree(d_qkv); (void)cudaFree(d_g); (void)cudaFree(d_b); (void)cudaFree(d_st); (void)cudaFree(d_out);
    }

    // 7. Super-block-coalesced 8-lane LDS GEMV & Fused Greedy LM-Head Argmax parity test (N=300, K=2560, Q5_K & IQ4_XS)
    {
        constexpr int NA = 300, KA = 2560;
        std::vector<float> hx(KA), hy_ref(NA), hy_gpu(NA);
        for (auto& v : hx) v = x_dist(rng);
        for (uint32_t t : {uint32_t(GgmlType::Q5_K), uint32_t(GgmlType::IQ4_XS), uint32_t(GgmlType::Q6_K)}) {
            const size_t rb = row_bytes(t, KA);
            std::vector<uint8_t> hw(size_t(NA) * rb);
            fill_valid_quant_bytes(t, hw, NA, KA, rng);
            gemv_cpu(t, hw.data(), hx.data(), hy_ref.data(), NA, KA);
            int32_t ref_arg = 0;
            for (int r = 1; r < NA; ++r) if (hy_ref[r] > hy_ref[ref_arg]) ref_arg = r;

            void* dw = nullptr;
            float *dx = nullptr, *dy = nullptr;
            int32_t* darg = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dw, hw.size()));
            HF_CUDA_CHECK(cudaMalloc(&dx, KA * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dy, NA * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&darg, sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dx, hx.data(), KA * sizeof(float), cudaMemcpyHostToDevice));

            launch_ggml_gemv_f32(t, dw, dx, dy, NA, KA, nullptr);
            HF_CUDA_CHECK(cudaMemcpy(hy_gpu.data(), dy, NA * sizeof(float), cudaMemcpyDeviceToHost));
            float mdiff = 0.0f, mref = 1.0f;
            for (int r = 0; r < NA; ++r) {
                mdiff = std::max(mdiff, std::fabs(hy_ref[r] - hy_gpu[r]));
                mref  = std::max(mref,  std::fabs(hy_ref[r]));
            }

            launch_ggml_gemv_argmax_f32(t, dw, dx, dy, darg, NA, KA, nullptr);
            int32_t gpu_arg = -1;
            HF_CUDA_CHECK(cudaMemcpy(&gpu_arg, darg, sizeof(int32_t), cudaMemcpyDeviceToHost));
            std::printf("  SB8-LDS GEMV+Argmax (%-6s, N=%d K=%d): rel_diff=%.2e argmax=%d (ref=%d)\n",
                        ggml_type_name(t), NA, KA, mdiff / mref, gpu_arg, ref_arg);
            if (mdiff / mref > 1e-4f || gpu_arg != ref_arg) {
                std::fprintf(stderr, "FAIL on SB8-LDS GEMV+Argmax!\n");
                return 1;
            }
            (void)cudaFree(dw); (void)cudaFree(dx); (void)cudaFree(dy); (void)cudaFree(darg);
        }
    }

    // Parity test for Q4K_T32 (repack_t32, linear_q8_in, quad_q8_in, gate_up_silu_q8_in) vs Q4_K q8_in
    if (has_fused_moe_wmma()) {
        const int M = 16, K = 512, N0 = 128, N1 = 128, N2 = 64, N3 = 64;
        auto make_q4k_host = [&](int N) {
            const size_t rb = size_t(K / 256) * 144ULL;
            const size_t bytes = size_t(N) * rb;
            std::vector<uint8_t> buf(bytes);
            std::mt19937 rng(12345 + N);
            for (size_t i = 0; i < bytes; ++i) buf[i] = uint8_t(rng() & 0xFFu);
            for (int r = 0; r < N; ++r) {
                for (int sb = 0; sb < K / 256; ++sb) {
                    uint8_t* blk = buf.data() + size_t(r) * rb + size_t(sb) * 144;
                    // Valid small fp16 d=0.25 (0x3400), dmin=0.125 (0x3000)
                    blk[0] = 0x00; blk[1] = 0x34;
                    blk[2] = 0x00; blk[3] = 0x30;
                }
            }
            return buf;
        };
        auto h_w0 = make_q4k_host(N0), h_w1 = make_q4k_host(N1), h_w2 = make_q4k_host(N2), h_w3 = make_q4k_host(N3);
        const int ng = K >> 5, ng_out = N0 >> 5;
        std::vector<int8_t> h_xi8(size_t(M) * K);
        std::vector<float> h_xs(size_t(M) * ng), h_xsum(size_t(M) * ng);
        std::mt19937 rng_x(777);
        for (int m = 0; m < M; ++m) {
            for (int g = 0; g < ng; ++g) {
                float xs = 0.02f + 0.005f * float((m + g) % 5);
                int s = 0;
                for (int k = 0; k < 32; ++k) {
                    int8_t q = int8_t(int(rng_x() % 121) - 60);
                    h_xi8[size_t(m) * K + g * 32 + k] = q;
                    s += int(q);
                }
                h_xs[size_t(m) * ng + g] = xs;
                h_xsum[size_t(m) * ng + g] = float(s) * xs;
            }
        }
        int8_t *d_xi8 = nullptr, *d_oi8_ref = nullptr, *d_oi8_t32 = nullptr;
        float *d_xs = nullptr, *d_xsum = nullptr;
        float *d_os_ref = nullptr, *d_osum_ref = nullptr, *d_os_t32 = nullptr, *d_osum_t32 = nullptr;
        void *dw0 = nullptr, *dw1 = nullptr, *dw2 = nullptr, *dw3 = nullptr;
        void *dt0 = nullptr, *dt1 = nullptr, *dt2 = nullptr, *dt3 = nullptr;
        float *dy0_r = nullptr, *dy1_r = nullptr, *dy2_r = nullptr, *dy3_r = nullptr;
        float *dy0_t = nullptr, *dy1_t = nullptr, *dy2_t = nullptr, *dy3_t = nullptr;

        HF_CUDA_CHECK(cudaMalloc(&d_xi8, h_xi8.size()));
        HF_CUDA_CHECK(cudaMalloc(&d_xs, h_xs.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_xsum, h_xsum.size() * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(d_xi8, h_xi8.data(), h_xi8.size(), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_xsum, h_xsum.data(), h_xsum.size() * sizeof(float), cudaMemcpyHostToDevice));

        auto alloc_w = [&](const std::vector<uint8_t>& hw, void*& dw, void*& dt, int N) {
            HF_CUDA_CHECK(cudaMalloc(&dw, hw.size()));
            HF_CUDA_CHECK(cudaMalloc(&dt, hw.size()));
            HF_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
            if (!launch_ggml_q4k_repack_t32(dw, dt, N, K, nullptr)) {
                std::fprintf(stderr, "FAIL repack_t32\n"); std::exit(1);
            }
        };
        alloc_w(h_w0, dw0, dt0, N0); alloc_w(h_w1, dw1, dt1, N1);
        alloc_w(h_w2, dw2, dt2, N2); alloc_w(h_w3, dw3, dt3, N3);

        HF_CUDA_CHECK(cudaMalloc(&dy0_r, size_t(M) * N0 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy1_r, size_t(M) * N1 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy2_r, size_t(M) * N2 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy3_r, size_t(M) * N3 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy0_t, size_t(M) * N0 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy1_t, size_t(M) * N1 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy2_t, size_t(M) * N2 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&dy3_t, size_t(M) * N3 * sizeof(float)));

        bool ok_r = launch_ggml_q4k_quad_q8_in(dw0, dw1, dw2, dw3, d_xi8, d_xs, d_xsum,
                                               dy0_r, dy1_r, dy2_r, dy3_r, M, N0, N1, N2, N3, K, nullptr);
        bool ok_t = launch_ggml_q4k_t32_quad_q8_in(dt0, dt1, dt2, dt3, d_xi8, d_xs, d_xsum,
                                                   dy0_t, dy1_t, dy2_t, dy3_t, M, N0, N1, N2, N3, K, nullptr);
        bool ok_l = launch_ggml_q4k_t32_linear_q8_in(dt0, d_xi8, d_xs, d_xsum, dy0_t, M, N0, K, nullptr);
        if (!ok_r || !ok_t || !ok_l) {
            std::fprintf(stderr, "FAIL launching Q4K_T32 quad/linear\n");
            return 1;
        }
        auto check_vec = [&](const char* lbl, float* dr, float* dt, int N) {
            std::vector<float> hr(size_t(M) * N), ht(size_t(M) * N);
            HF_CUDA_CHECK(cudaMemcpy(hr.data(), dr, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(ht.data(), dt, ht.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float md = 0.0f;
            for (size_t i = 0; i < hr.size(); ++i) md = std::max(md, std::fabs(hr[i] - ht[i]));
            std::printf("  Q4K_T32 %s (M=%d N=%d K=%d): max_diff=%.2e\n", lbl, M, N, K, md);
            if (md > 1e-4f) { std::fprintf(stderr, "FAIL Q4K_T32 %s parity!\n", lbl); std::exit(1); }
        };
        check_vec("quad[0]/linear", dy0_r, dy0_t, N0);
        check_vec("quad[1]", dy1_r, dy1_t, N1);
        check_vec("quad[2]", dy2_r, dy2_t, N2);
        check_vec("quad[3]", dy3_r, dy3_t, N3);

        {
            const int Mb = 32;
            std::vector<float> hx(size_t(Mb) * K), hy_r(size_t(Mb) * N0), hy_t(size_t(Mb) * N0);
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = float(int(rng_x() % 21) - 10) * 0.1f;
            float *dxb = nullptr, *dyr = nullptr, *dyt = nullptr;
            __nv_bfloat16 *dx_bf = nullptr, *dw_bf_s = nullptr, *dy_bf_s = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dxb, hx.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dyr, hy_r.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dyt, hy_t.size() * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dx_bf, size_t(Mb) * K * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dw_bf_s, size_t(N0) * K * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&dy_bf_s, size_t(Mb) * N0 * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMemcpy(dxb, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
            launch_f32_to_bf16(dxb, dx_bf, size_t(Mb) * K, nullptr);
            launch_ggml_linear_bf16_in(uint32_t(GgmlType::Q4_K), dw0, dx_bf, dyr, Mb, N0, K, dw_bf_s, size_t(N0) * K, dy_bf_s, cublas, nullptr);
            launch_ggml_q4k_t32_linear_bf16_in(dt0, dx_bf, dyt, Mb, N0, K, dw_bf_s, size_t(N0) * K, dy_bf_s, cublas, nullptr);
            HF_CUDA_CHECK(cudaMemcpy(hy_r.data(), dyr, hy_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(hy_t.data(), dyt, hy_t.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float mdb = 0.0f, mref = 1.0f;
            for (size_t i = 0; i < hy_r.size(); ++i) {
                mdb = std::max(mdb, std::fabs(hy_r[i] - hy_t[i]));
                mref = std::max(mref, std::fabs(hy_r[i]));
            }
            std::printf("  Q4K_T32 linear_bf16_in (M=%d N=%d K=%d): max_diff=%.2e rel=%.2e\n", Mb, N0, K, mdb, mdb / mref);
            if (mdb / mref > 1e-2f) { std::fprintf(stderr, "FAIL Q4K_T32 linear_bf16_in!\n"); return 1; }
            (void)cudaFree(dxb); (void)cudaFree(dyr); (void)cudaFree(dyt);
            (void)cudaFree(dx_bf); (void)cudaFree(dw_bf_s); (void)cudaFree(dy_bf_s);
        }

        HF_CUDA_CHECK(cudaMalloc(&d_oi8_ref, size_t(M) * N0));
        HF_CUDA_CHECK(cudaMalloc(&d_oi8_t32, size_t(M) * N0));
        HF_CUDA_CHECK(cudaMalloc(&d_os_ref, size_t(M) * ng_out * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_osum_ref, size_t(M) * ng_out * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_os_t32, size_t(M) * ng_out * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_osum_t32, size_t(M) * ng_out * sizeof(float)));
        bool ok_gu_r = launch_ggml_q4k_gate_up_silu_q8_in(dw0, dw1, d_xi8, d_xs, d_xsum,
                                                         d_oi8_ref, d_os_ref, d_osum_ref, M, N0, K, nullptr);
        bool ok_gu_t = launch_ggml_q4k_t32_gate_up_silu_q8_in(dt0, dt1, d_xi8, d_xs, d_xsum,
                                                             d_oi8_t32, d_os_t32, d_osum_t32, M, N0, K, nullptr);
        if (!ok_gu_r || !ok_gu_t) {
            std::fprintf(stderr, "FAIL launching Q4K_T32 gate_up_silu\n");
            return 1;
        }
        std::vector<int8_t> ho_r(size_t(M) * N0), ho_t(size_t(M) * N0);
        HF_CUDA_CHECK(cudaMemcpy(ho_r.data(), d_oi8_ref, ho_r.size(), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(ho_t.data(), d_oi8_t32, ho_t.size(), cudaMemcpyDeviceToHost));
        int max_idiff = 0;
        for (size_t i = 0; i < ho_r.size(); ++i) max_idiff = std::max(max_idiff, std::abs(int(ho_r[i]) - int(ho_t[i])));
        std::printf("  Q4K_T32 gate_up_silu_q8_in (M=%d N=%d K=%d): max_i8_diff=%d\n", M, N0, K, max_idiff);
        if (max_idiff > 1) { std::fprintf(stderr, "FAIL Q4K_T32 gate_up_silu parity!\n"); return 1; }

        // Parity check for Q4K_T16 quad + gate_up_silu
        {
            void *dt16_0 = nullptr, *dt16_1 = nullptr, *dt16_2 = nullptr, *dt16_3 = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dt16_0, h_w0.size()));
            HF_CUDA_CHECK(cudaMalloc(&dt16_1, h_w1.size()));
            HF_CUDA_CHECK(cudaMalloc(&dt16_2, h_w2.size()));
            HF_CUDA_CHECK(cudaMalloc(&dt16_3, h_w3.size()));
            launch_ggml_q4k_repack_t16(dw0, dt16_0, N0, K, nullptr);
            launch_ggml_q4k_repack_t16(dw1, dt16_1, N1, K, nullptr);
            launch_ggml_q4k_repack_t16(dw2, dt16_2, N2, K, nullptr);
            launch_ggml_q4k_repack_t16(dw3, dt16_3, N3, K, nullptr);
            launch_ggml_q4k_t16_quad_q8_in(dt16_0, dt16_1, dt16_2, dt16_3, d_xi8, d_xs, d_xsum,
                                           dy0_t, dy1_t, dy2_t, dy3_t, M, N0, N1, N2, N3, K, nullptr);
            check_vec("T16_quad[0]", dy0_r, dy0_t, N0);
            check_vec("T16_quad[1]", dy1_r, dy1_t, N1);
            check_vec("T16_quad[2]", dy2_r, dy2_t, N2);
            check_vec("T16_quad[3]", dy3_r, dy3_t, N3);
            launch_ggml_q4k_t16_gate_up_silu_q8_in(dt16_0, dt16_1, d_xi8, d_xs, d_xsum,
                                                   d_oi8_t32, d_os_t32, d_osum_t32, M, N0, K, nullptr);
            HF_CUDA_CHECK(cudaMemcpy(ho_r.data(), d_oi8_ref, ho_r.size(), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(ho_t.data(), d_oi8_t32, ho_t.size(), cudaMemcpyDeviceToHost));
            int md16 = 0;
            for (size_t i = 0; i < ho_r.size(); ++i) md16 = std::max(md16, std::abs(int(ho_r[i]) - int(ho_t[i])));
            std::printf("  Q4K_T16 gate_up_silu_q8_in: max_i8_diff=%d\n", md16);
            if (md16 > 1) { std::fprintf(stderr, "FAIL Q4K_T16 gate_up_silu!\n"); return 1; }
            // Also test M=1 and multi-tile linear_bf16_in (n0 > 0)
            launch_ggml_q4k_t16_linear_q8_in(dt16_0, d_xi8, d_xs, d_xsum, dy0_t, 1, N0, K, nullptr);
            {
                std::vector<float> hr1(N0), ht1(N0);
                HF_CUDA_CHECK(cudaMemcpy(hr1.data(), dy0_r, N0 * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(ht1.data(), dy0_t, N0 * sizeof(float), cudaMemcpyDeviceToHost));
                float md1 = 0.0f;
                for (int i = 0; i < N0; ++i) md1 = std::max(md1, std::fabs(hr1[i] - ht1[i]));
                std::printf("  Q4K_T16 M=1 (N=%d K=%d): max_diff=%.2e\n", N0, K, md1);
                if (md1 > 1e-4f) { std::fprintf(stderr, "FAIL Q4K_T16 M=1!\n"); return 1; }
            }
            {
                const int Mb = 32;
                std::vector<float> hx(size_t(Mb) * K), hy_r(size_t(Mb) * N0), hy_t(size_t(Mb) * N0);
                for (size_t i = 0; i < hx.size(); ++i) hx[i] = float(int(rng_x() % 21) - 10) * 0.1f;
                float *dxb = nullptr, *dyr = nullptr, *dyt = nullptr;
                __nv_bfloat16 *dx_bf = nullptr, *dw_bf_s = nullptr, *dy_bf_s = nullptr;
                HF_CUDA_CHECK(cudaMalloc(&dxb, hx.size() * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dyr, hy_r.size() * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dyt, hy_t.size() * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&dx_bf, size_t(Mb) * K * sizeof(__nv_bfloat16)));
                HF_CUDA_CHECK(cudaMalloc(&dw_bf_s, size_t(64) * K * sizeof(__nv_bfloat16)));
                HF_CUDA_CHECK(cudaMalloc(&dy_bf_s, size_t(Mb) * N0 * sizeof(__nv_bfloat16)));
                HF_CUDA_CHECK(cudaMemcpy(dxb, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
                launch_f32_to_bf16(dxb, dx_bf, size_t(Mb) * K, nullptr);
                launch_ggml_linear_bf16_in(uint32_t(GgmlType::Q4_K), dw0, dx_bf, dyr, Mb, N0, K, dw_bf_s, size_t(64) * K, dy_bf_s, cublas, nullptr);
                launch_ggml_q4k_t16_linear_bf16_in(dt16_0, dx_bf, dyt, Mb, N0, K, dw_bf_s, size_t(64) * K, dy_bf_s, cublas, nullptr);
                HF_CUDA_CHECK(cudaMemcpy(hy_r.data(), dyr, hy_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(hy_t.data(), dyt, hy_t.size() * sizeof(float), cudaMemcpyDeviceToHost));
                float mdb = 0.0f, mref = 1.0f;
                for (size_t i = 0; i < hy_r.size(); ++i) {
                    mdb = std::max(mdb, std::fabs(hy_r[i] - hy_t[i]));
                    mref = std::max(mref, std::fabs(hy_r[i]));
                }
                std::printf("  Q4K_T16 linear_bf16_in multi-tile (M=%d N=%d K=%d): rel=%.2e\n", Mb, N0, K, mdb / mref);
                if (mdb / mref > 1e-2f) { std::fprintf(stderr, "FAIL Q4K_T16 linear_bf16_in!\n"); return 1; }
                (void)cudaFree(dxb); (void)cudaFree(dyr); (void)cudaFree(dyt);
                (void)cudaFree(dx_bf); (void)cudaFree(dw_bf_s); (void)cudaFree(dy_bf_s);
            }
            (void)cudaFree(dt16_0); (void)cudaFree(dt16_1); (void)cudaFree(dt16_2); (void)cudaFree(dt16_3);
        }

        (void)cudaFree(d_xi8); (void)cudaFree(d_xs); (void)cudaFree(d_xsum);
        (void)cudaFree(dw0); (void)cudaFree(dw1); (void)cudaFree(dw2); (void)cudaFree(dw3);
        (void)cudaFree(dt0); (void)cudaFree(dt1); (void)cudaFree(dt2); (void)cudaFree(dt3);
        (void)cudaFree(dy0_r); (void)cudaFree(dy1_r); (void)cudaFree(dy2_r); (void)cudaFree(dy3_r);
        (void)cudaFree(dy0_t); (void)cudaFree(dy1_t); (void)cudaFree(dy2_t); (void)cudaFree(dy3_t);
        (void)cudaFree(d_oi8_ref); (void)cudaFree(d_oi8_t32);
        (void)cudaFree(d_os_ref); (void)cudaFree(d_osum_ref);
        (void)cudaFree(d_os_t32); (void)cudaFree(d_osum_t32);

        // Microbenchmark Q4_K vs Q4K_T16 (BN=64, 256T) at Muse-Glimmer FFN shape (M=16, N=19968, K=6656)
        {
            const int Mb = 16, Nb = 19968, Kb = 6656;
            const size_t w_bytes = size_t(Nb) * size_t(Kb >> 8) * 144ULL;
            void *dw_q4k = nullptr, *dw_t16 = nullptr;
            int8_t* dxb_i8 = nullptr;
            float *dxb_s = nullptr, *dxb_sum = nullptr, *dyb = nullptr;
            HF_CUDA_CHECK(cudaMalloc(&dw_q4k, w_bytes));
            HF_CUDA_CHECK(cudaMalloc(&dw_t16, w_bytes));
            HF_CUDA_CHECK(cudaMalloc(&dxb_i8, size_t(Mb) * Kb));
            HF_CUDA_CHECK(cudaMalloc(&dxb_s, size_t(Mb) * (Kb >> 5) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dxb_sum, size_t(Mb) * (Kb >> 5) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&dyb, size_t(Mb) * Nb * sizeof(float)));
            HF_CUDA_CHECK(cudaMemset(dw_q4k, 0x11, w_bytes));
            HF_CUDA_CHECK(cudaMemset(dxb_i8, 1, size_t(Mb) * Kb));
            launch_ggml_q4k_repack_t16(dw_q4k, dw_t16, Nb, Kb, nullptr);
            HF_CUDA_CHECK(cudaDeviceSynchronize());

            auto bench_fn = [&](const char* name, auto fn) {
                for (int i = 0; i < 5; ++i) fn();
                cudaEvent_t e0, e1;
                HF_CUDA_CHECK(cudaEventCreate(&e0)); HF_CUDA_CHECK(cudaEventCreate(&e1));
                HF_CUDA_CHECK(cudaEventRecord(e0));
                for (int i = 0; i < 52; ++i) fn();
                HF_CUDA_CHECK(cudaEventRecord(e1));
                HF_CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                HF_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                const double gb = (52.0 * double(w_bytes)) / 1e9;
                std::printf("  BENCH %-12s (52x M=16 N=%d K=%d): %.2f ms (%.1f GB/s)\n",
                            name, Nb, Kb, ms, gb / (ms * 1e-3));
                HF_CUDA_CHECK(cudaEventDestroy(e0)); HF_CUDA_CHECK(cudaEventDestroy(e1));
            };
            bench_fn("Q4_K_q8in", [&]() {
                launch_ggml_q4k_linear_q8_in(dw_q4k, dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr);
            });
            bench_fn("Q4K_T16_BN64", [&]() {
                launch_ggml_q4k_t16_linear_q8_in(dw_t16, dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr);
            });
            // Verify parity at N=19968, K=6656!
            {
                std::vector<float> hy_q(size_t(Mb) * Nb), hy_t(size_t(Mb) * Nb);
                launch_ggml_q4k_linear_q8_in(dw_q4k, dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr);
                HF_CUDA_CHECK(cudaMemcpy(hy_q.data(), dyb, hy_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
                launch_ggml_q4k_t16_linear_q8_in(dw_t16, dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr);
                HF_CUDA_CHECK(cudaMemcpy(hy_t.data(), dyb, hy_t.size() * sizeof(float), cudaMemcpyDeviceToHost));
                float md = 0.0f;
                for (size_t i = 0; i < hy_q.size(); ++i) md = std::max(md, std::fabs(hy_q[i] - hy_t[i]));
                std::printf("  PARITY Q4K_T16 (M=%d N=%d K=%d): max_diff=%.2e\n", Mb, Nb, Kb, md);
            }
            bench_fn("Q4_K_wo", [&]() {
                launch_ggml_q4k_linear_q8_in(dw_q4k, dxb_i8, dxb_s, dxb_sum, dyb, Mb, 6656, 4096, nullptr);
            });
            bench_fn("Q4K_T16_wo", [&]() {
                launch_ggml_q4k_t16_linear_q8_in(dw_t16, dxb_i8, dxb_s, dxb_sum, dyb, Mb, 6656, 4096, nullptr);
            });
            if (std::getenv("NEFON_BENCH_COLD") != nullptr) {
                const int n_cold = 8; // 8 * 74.76 MB = 598 MB >> 96 MB Infinity Cache
                std::vector<void*> cold_q(n_cold), cold_t(n_cold);
                for (int i = 0; i < n_cold; ++i) {
                    HF_CUDA_CHECK(cudaMalloc(&cold_q[i], w_bytes));
                    HF_CUDA_CHECK(cudaMalloc(&cold_t[i], w_bytes));
                    HF_CUDA_CHECK(cudaMemset(cold_q[i], 0x11 + i, w_bytes));
                    launch_ggml_q4k_repack_t16(cold_q[i], cold_t[i], Nb, Kb, nullptr);
                }
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                auto bench_cold = [&](const char* cname, auto fn) {
                    for (int i = 0; i < n_cold; ++i) fn(i);
                    cudaEvent_t e0, e1;
                    HF_CUDA_CHECK(cudaEventCreate(&e0)); HF_CUDA_CHECK(cudaEventCreate(&e1));
                    HF_CUDA_CHECK(cudaEventRecord(e0));
                    for (int r = 0; r < 52; ++r) fn(r % n_cold);
                    HF_CUDA_CHECK(cudaEventRecord(e1));
                    HF_CUDA_CHECK(cudaEventSynchronize(e1));
                    float ms = 0.0f;
                    HF_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                    const double gb = (52.0 * double(w_bytes)) / 1e9;
                    std::printf("  COLD  %-12s (52x M=16 N=%d K=%d): %.2f ms (%.1f GB/s)\n",
                                cname, Nb, Kb, ms, gb / (ms * 1e-3));
                    HF_CUDA_CHECK(cudaEventDestroy(e0)); HF_CUDA_CHECK(cudaEventDestroy(e1));
                };
                bench_cold("Q4_K_q8in", [&](int idx) {
                    launch_ggml_q4k_linear_q8_in(cold_q[idx], dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr);
                });
                bench_cold("Q4K_T16_BN32", [&](int idx) {
                    launch_ggml_q4k_t16_linear_q8_in(cold_t[idx], dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr, false);
                });
                // Repack cold_t with kmaj=true (1024-row bands) and verify parity + cold bandwidth
                for (int i = 0; i < n_cold; ++i) {
                    launch_ggml_q4k_repack_t16(cold_q[i], cold_t[i], Nb, Kb, nullptr, true);
                }
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                {
                    std::vector<float> hy_q(size_t(Mb) * Nb), hy_k(size_t(Mb) * Nb);
                    launch_ggml_q4k_linear_q8_in(cold_q[0], dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr);
                    HF_CUDA_CHECK(cudaMemcpy(hy_q.data(), dyb, hy_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    launch_ggml_q4k_t16_linear_q8_in(cold_t[0], dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr, true);
                    HF_CUDA_CHECK(cudaMemcpy(hy_k.data(), dyb, hy_k.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    float md = 0.0f;
                    for (size_t i = 0; i < hy_q.size(); ++i) md = std::max(md, std::fabs(hy_q[i] - hy_k[i]));
                    std::printf("  PARITY T16_KMAJ (M=%d N=%d K=%d): max_diff=%.2e\n", Mb, Nb, Kb, md);
                    if (md > 1e-3f) { std::fprintf(stderr, "FAIL T16_KMAJ!\n"); return 1; }
                }
                {
                    std::vector<float> hy_q1(Nb), hy_k1(Nb);
                    launch_ggml_q4k_linear_q8_in(cold_q[0], dxb_i8, dxb_s, dxb_sum, dyb, 1, Nb, Kb, nullptr);
                    HF_CUDA_CHECK(cudaMemcpy(hy_q1.data(), dyb, hy_q1.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    launch_ggml_q4k_t16_linear_q8_in(cold_t[0], dxb_i8, dxb_s, dxb_sum, dyb, 1, Nb, Kb, nullptr, true);
                    HF_CUDA_CHECK(cudaMemcpy(hy_k1.data(), dyb, hy_k1.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    float md1 = 0.0f;
                    for (size_t i = 0; i < hy_q1.size(); ++i) md1 = std::max(md1, std::fabs(hy_q1[i] - hy_k1[i]));
                    std::printf("  PARITY T16_KMAJ (M=1 N=%d K=%d): max_diff=%.2e\n", Nb, Kb, md1);
                    if (md1 > 1e-3f) { std::fprintf(stderr, "FAIL T16_KMAJ M=1!\n"); return 1; }
                }
                bench_cold("T16_KMAJ_1024", [&](int idx) {
                    launch_ggml_q4k_t16_linear_q8_in(cold_t[idx], dxb_i8, dxb_s, dxb_sum, dyb, Mb, Nb, Kb, nullptr, true);
                });
                bench_cold("T16_M8_KMAJ", [&](int idx) {
                    launch_ggml_q4k_t16_linear_q8_in(cold_t[idx], dxb_i8, dxb_s, dxb_sum, dyb, 8, Nb, Kb, nullptr, true);
                });
                int8_t* d_gus_i8 = nullptr;
                float *d_gus_s = nullptr, *d_gus_sum = nullptr;
                HF_CUDA_CHECK(cudaMalloc(&d_gus_i8, size_t(Mb) * Nb));
                HF_CUDA_CHECK(cudaMalloc(&d_gus_s, size_t(Mb) * (Nb >> 5) * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&d_gus_sum, size_t(Mb) * (Nb >> 5) * sizeof(float)));
                {
                    std::vector<int8_t> h_ref(size_t(8) * Nb), h_got(size_t(8) * Nb);
                    launch_ggml_q4k_gate_up_silu_q8_in(cold_q[0], cold_q[1], dxb_i8, dxb_s, dxb_sum,
                                                       d_gus_i8, d_gus_s, d_gus_sum, 8, Nb, Kb, nullptr);
                    HF_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_gus_i8, h_ref.size(), cudaMemcpyDeviceToHost));
                    launch_ggml_q4k_t16_gate_up_silu_q8_in(cold_t[0], cold_t[1], dxb_i8, dxb_s, dxb_sum,
                                                           d_gus_i8, d_gus_s, d_gus_sum, 8, Nb, Kb, nullptr, true);
                    HF_CUDA_CHECK(cudaMemcpy(h_got.data(), d_gus_i8, h_got.size(), cudaMemcpyDeviceToHost));
                    int md_g = 0;
                    for (size_t i = 0; i < h_ref.size(); ++i) md_g = std::max(md_g, std::abs(int(h_ref[i]) - int(h_got[i])));
                    std::printf("  PARITY T16_GUS_M8 (M=8 N=%d K=%d): max_i8_diff=%d\n", Nb, Kb, md_g);
                    if (md_g > 1) { std::fprintf(stderr, "FAIL T16_GUS_M8!\n"); return 1; }
                }
                {
                    std::vector<int8_t> h_ref16(size_t(16) * Nb), h_got16(size_t(16) * Nb);
                    launch_ggml_q4k_gate_up_silu_q8_in(cold_q[0], cold_q[1], dxb_i8, dxb_s, dxb_sum,
                                                       d_gus_i8, d_gus_s, d_gus_sum, 16, Nb, Kb, nullptr);
                    HF_CUDA_CHECK(cudaMemcpy(h_ref16.data(), d_gus_i8, h_ref16.size(), cudaMemcpyDeviceToHost));
                    launch_ggml_q4k_t16_gate_up_silu_q8_in(cold_t[0], cold_t[1], dxb_i8, dxb_s, dxb_sum,
                                                           d_gus_i8, d_gus_s, d_gus_sum, 16, Nb, Kb, nullptr, true);
                    HF_CUDA_CHECK(cudaMemcpy(h_got16.data(), d_gus_i8, h_got16.size(), cudaMemcpyDeviceToHost));
                    int md_g16 = 0;
                    for (size_t i = 0; i < h_ref16.size(); ++i) md_g16 = std::max(md_g16, std::abs(int(h_ref16[i]) - int(h_got16[i])));
                    std::printf("  PARITY T16_GUS_M16 (M=16 N=%d K=%d): max_i8_diff=%d\n", Nb, Kb, md_g16);
                    if (md_g16 > 1) { std::fprintf(stderr, "FAIL T16_GUS_M16!\n"); return 1; }
                    bench_cold("T16_GUS_M16", [&](int idx) {
                        const int j = (idx * 2) % n_cold;
                        launch_ggml_q4k_t16_gate_up_silu_q8_in(cold_t[j], cold_t[(j + 1) % n_cold],
                                                               dxb_i8, dxb_s, dxb_sum,
                                                               d_gus_i8, d_gus_s, d_gus_sum, 16, Nb, Kb, nullptr, true);
                    });
                }
                bench_cold("T16_GUS_M8", [&](int idx) {
                    launch_ggml_q4k_t16_gate_up_silu_q8_in(
                        cold_t[idx], cold_t[(idx + 1) % n_cold], dxb_i8, dxb_s, dxb_sum,
                        d_gus_i8, d_gus_s, d_gus_sum, 8, Nb, Kb, nullptr, true);
                });
                bench_cold("Q4K_T16_GUS", [&](int idx) {
                    launch_ggml_q4k_t16_gate_up_silu_q8_in(
                        cold_t[idx], cold_t[(idx + 1) % n_cold], dxb_i8, dxb_s, dxb_sum,
                        d_gus_i8, d_gus_s, d_gus_sum, Mb, Nb, Kb, nullptr, true);
                });
                bench_cold("RAW_U4_READ", [&](int idx) {
                    bench_raw_u4_read_kernel<<<624, 256>>>(
                        reinterpret_cast<const uint4*>(cold_t[idx]),
                        reinterpret_cast<uint32_t*>(dyb),
                        w_bytes / sizeof(uint4));
                });
                bench_cold("Q4_K_ffndn", [&](int idx) {
                    launch_ggml_q4k_linear_q8_in(cold_q[idx], d_gus_i8, d_gus_s, d_gus_sum, dyb, Mb, 6656, 19968, nullptr);
                });
                bench_cold("T16_ffndn", [&](int idx) {
                    launch_ggml_q4k_t16_linear_q8_in(cold_t[idx], d_gus_i8, d_gus_s, d_gus_sum, dyb, Mb, 6656, 19968, nullptr);
                });
                (void)cudaFree(d_gus_i8); (void)cudaFree(d_gus_s); (void)cudaFree(d_gus_sum);
                for (int i = 0; i < n_cold; ++i) {
                    (void)cudaFree(cold_q[i]);
                    (void)cudaFree(cold_t[i]);
                }
            }
            (void)cudaFree(dw_q4k); (void)cudaFree(dw_t16);
            (void)cudaFree(dxb_i8); (void)cudaFree(dxb_s); (void)cudaFree(dxb_sum); (void)cudaFree(dyb);
        }
    }

    cublasDestroy(cublas);
    (void)cudaFree(d_x); (void)cudaFree(d_y); (void)cudaFree(d_x_bf); (void)cudaFree(d_w_bf); (void)cudaFree(d_y_bf);
    std::printf("[test_ggml_quants] ALL 19 GGML TYPES + MoE M=1 PASSED!\n");
    return 0;
}
