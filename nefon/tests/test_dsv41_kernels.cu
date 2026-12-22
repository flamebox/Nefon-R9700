#include "dsv41_kernels.cuh"
#include "dsv41_tokenizer.hpp"
#include "dsv41_weights.cuh"
#include "kernel_contract.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace hf;
using namespace hf::dsv41;
#define HF_CUBLAS_CHECK(c) do { if ((c) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublas error"); } while (0)

static int g_pass = 0, g_fail = 0;

static void check(bool ok, const char* msg) {
    if (ok) {
        std::printf("  [ok]   %s\n", msg);
        ++g_pass;
    } else {
        std::printf("  [FAIL] %s\n", msg);
        ++g_fail;
    }
    std::fflush(stdout);
}

static double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

__global__ static void k_transpose_slices_f16(const half* __restrict__ src, half* __restrict__ dst, int G, int T, int S) {
    const int t = blockIdx.y;
    const int g = blockIdx.z;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T && g < G && c < S) {
        dst[(static_cast<size_t>(t) * G + g) * S + c] = src[(static_cast<size_t>(g) * T + t) * S + c];
    }
}

int main(int argc, char** argv) {
    std::string model_dir = (argc > 1) ? argv[1]
        : "/home/aisever/models/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw";
    bool eg_only = false, l1_diag = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--eg-only") == 0) eg_only = true;
        if (std::strcmp(argv[i], "--l1-diag") == 0) l1_diag = true;
    }
    if (eg_only && std::filesystem::exists("/tmp/ref_dsv41_eg1.bin")) {
        std::ifstream ef("/tmp/ref_dsv41_eg1.bin", std::ios::binary);
        int32_t eT=0, ehc=0, eH=0;
        ef.read((char*)&eT, 4); ef.read((char*)&ehc, 4); ef.read((char*)&eH, 4);
        std::vector<float> h0(eT*ehc*eH), he(eT*ehc*eH);
        std::vector<int64_t> rows(eT*24);
        ef.read((char*)h0.data(), h0.size()*4);
        ef.read((char*)he.data(), he.size()*4);
        ef.read((char*)rows.data(), rows.size()*8);
        Dsv41LoadOptions eopts; eopts.gpus = {0}; eopts.load_routed_experts = false; eopts.load_mtp = false; eopts.verbose = false;
        Dsv41Weights ew; ew.load(model_dir, eopts);
        Dsv41DeviceWorkspace ews; ews.init(0, 18ULL<<20, 64);
        std::vector<uint8_t> c(eT*24*256), sc(eT*24*8);
        auto b = ew.engram_reader().submit_rows(0, rows.data(), eT*24, c.data(), sc.data());
        ew.engram_reader().wait_batch(b);
        float *dh=nullptr, *dkv=nullptr; half *de=nullptr; uint8_t *dc=nullptr, *ds=nullptr;
        cudaMalloc(&dh, h0.size()*4); cudaMalloc(&dkv, eT*25600*4); cudaMalloc(&de, eT*6144*2);
        cudaMalloc(&dc, c.size()); cudaMalloc(&ds, sc.size());
        cudaMemcpy(dh, h0.data(), h0.size()*4, cudaMemcpyHostToDevice);
        cudaMemcpy(dc, c.data(), c.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(ds, sc.data(), sc.size(), cudaMemcpyHostToDevice);
        launch_dsv41_engram_apply(ews.cublas, ew.layer(1).engram, dc, ds, de, dkv, dh, ew.config().rms_norm_eps, eT, eH, ehc, ews.compute_stream);
        cudaStreamSynchronize(ews.compute_stream);
        std::vector<float> got(h0.size());
        cudaMemcpy(got.data(), dh, got.size()*4, cudaMemcpyDeviceToHost);
        double dnorm=0, rnorm=0;
        for (size_t i=0;i<got.size();++i){ double dg=got[i]-h0[i], dr=he[i]-h0[i]; dnorm+=dg*dg; rnorm+=dr*dr; }
        std::printf("  [diag] Engram L1 cos=%.6f got_delta_norm=%.3f ref_delta_norm=%.3f\n",
                    cosine_sim(got.data(), he.data(), got.size()), std::sqrt(dnorm), std::sqrt(rnorm));
        cudaFree(dh); cudaFree(dkv); cudaFree(de); cudaFree(dc); cudaFree(ds);
        ews.release();
        return 0;
    }
    if (!std::filesystem::exists("/tmp/ref_dsv41_forward.bin")) {
        std::printf("  [skip] /tmp/ref_dsv41_forward.bin not present\n");
        return 0;
    }

    // Load reference dump
    std::ifstream rf("/tmp/ref_dsv41_forward.bin", std::ios::binary);
    int32_t T = 0, nl = 0, hc = 0, H = 0;
    rf.read(reinterpret_cast<char*>(&T), 4);
    rf.read(reinterpret_cast<char*>(&nl), 4);
    rf.read(reinterpret_cast<char*>(&hc), 4);
    rf.read(reinterpret_cast<char*>(&H), 4);
    std::vector<int32_t> h_ids(T);
    std::vector<float> h_ref_hs(static_cast<size_t>(nl) * T * hc * H);
    std::vector<float> h_ref_logits(static_cast<size_t>(T) * 129280);
    rf.read(reinterpret_cast<char*>(h_ids.data()), T * 4);
    rf.read(reinterpret_cast<char*>(h_ref_hs.data()), h_ref_hs.size() * 4);
    rf.read(reinterpret_cast<char*>(h_ref_logits.data()), h_ref_logits.size() * 4);

    Dsv41LoadOptions opts;
    opts.gpus = {0, 1, 2, 3};
    opts.vram_reserve_bytes = 2560ULL << 20;
    opts.load_mtp = false;
    if (l1_diag) { opts.gpus = {0}; opts.max_layers = 2; nl = 2; }
    Dsv41Weights w;
    w.load(model_dir, opts);
    const auto& cfg = w.config();

    Dsv41Tokenizer tok;
    tok.load(model_dir, cfg);
    std::vector<int64_t> erows(static_cast<size_t>(T) * 2 * 24);
    tok.compute_engram_rows(h_ids.data(), T, 0, T, erows.data());

    // Fetch Engram rows asynchronously right away
    std::vector<uint8_t> eg_codes[2], eg_scales[2];
    std::shared_ptr<Dsv41EngramBatch> eg_batch[2];
    for (int ei = 0; ei < 2; ++ei) {
        std::vector<int64_t> flat(T * 24);
        for (int t = 0; t < T; ++t) {
            std::memcpy(&flat[t * 24], &erows[(t * 2 + ei) * 24], 24 * sizeof(int64_t));
        }
        eg_codes[ei].resize(flat.size() * 256);
        eg_scales[ei].resize(flat.size() * 8);
        eg_batch[ei] = w.engram_reader().submit_rows(ei, flat.data(), T * 24,
                                                     eg_codes[ei].data(), eg_scales[ei].data());
    }

    const int ng = w.num_gpus();
    std::vector<Dsv41DeviceWorkspace> ws(ng);
    struct GpuBufs {
        float* h = nullptr;
        float* h_tmp = nullptr;
        float* res = nullptr;
        float* pre = nullptr;
        float* a_pre = nullptr;
        float* a_post = nullptr;
        float* a_comb = nullptr;
        float* f_pre = nullptr;
        float* f_post = nullptr;
        float* f_comb = nullptr;
        float* x_f32 = nullptr;
        half*  x_f16 = nullptr;
        float* y_f32 = nullptr;
        float* qr = nullptr;
        half*  qr_f16 = nullptr;
        float* q = nullptr;
        float* kv = nullptr;
        float* o_attn = nullptr;
        half*  o_f16 = nullptr;
        half*  wo_parts = nullptr;
        half*  wo_cat = nullptr;
        float* ckv = nullptr;
        float* ik = nullptr;
        float* idx_work = nullptr;
        uint8_t* cand_mask = nullptr;
        int32_t* topk_idx = nullptr;
        int32_t* moe_idx = nullptr;
        float*   moe_w = nullptr;
        half*    moe_sc = nullptr;
        float2* rope_win = nullptr;
        float2* rope_comp = nullptr;
        uint8_t* eg_codes = nullptr;
        uint8_t* eg_scales = nullptr;
        half*    eg_e16 = nullptr;
        float*   eg_kv = nullptr;
        float*   comp_scr = nullptr;
        half*    comp_scr16 = nullptr;
    };
    std::vector<GpuBufs> gb(ng);
    const int max_seq = std::max(256, T + 32);
    const int cand_stride = ((T + 63) / 64) * 64;
    const size_t idx_work_elems = static_cast<size_t>(T) * 32 * 128 + T * 32 + T * 1280 + static_cast<size_t>(T) * max_seq + 1024;

    for (int gi = 0; gi < ng; ++gi) {
        const int dev = w.gpus()[gi];
        ws[gi].init(dev, 18ULL << 20, 512);
        auto& b = gb[gi];
        auto s = ws[gi].compute_stream;
        HF_CUDA_CHECK(cudaMalloc(&b.h,      static_cast<size_t>(T) * hc * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.res,    static_cast<size_t>(T) * hc * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.pre,    static_cast<size_t>(T) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.a_pre,  static_cast<size_t>(T) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.a_post, static_cast<size_t>(T) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.a_comb, static_cast<size_t>(T) * hc * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.f_pre,  static_cast<size_t>(T) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.f_post, static_cast<size_t>(T) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.f_comb, static_cast<size_t>(T) * hc * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.x_f32,  static_cast<size_t>(T) * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.x_f16,  static_cast<size_t>(T) * H * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.y_f32,  static_cast<size_t>(T) * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.qr,     static_cast<size_t>(T) * cfg.q_lora_rank * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.qr_f16, static_cast<size_t>(T) * cfg.q_lora_rank * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.q,      static_cast<size_t>(T) * cfg.num_attention_heads * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.kv,     static_cast<size_t>(T) * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.o_attn, static_cast<size_t>(T) * cfg.num_attention_heads * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.o_f16,  static_cast<size_t>(T) * cfg.o_groups * 4096 * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.wo_parts, static_cast<size_t>(cfg.o_groups) * T * cfg.o_lora_rank * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.wo_cat, static_cast<size_t>(T) * cfg.o_groups * cfg.o_lora_rank * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.ckv,    static_cast<size_t>(max_seq) * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.ik,     static_cast<size_t>(max_seq) * cfg.index_head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.idx_work, idx_work_elems * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.cand_mask, static_cast<size_t>(T) * cand_stride));
        HF_CUDA_CHECK(cudaMalloc(&b.topk_idx, static_cast<size_t>(T) * cfg.index_topk * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&b.moe_idx, static_cast<size_t>(T) * cfg.num_experts_per_tok * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&b.moe_w,   static_cast<size_t>(T) * cfg.num_experts_per_tok * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.moe_sc,  static_cast<size_t>(T) * cfg.n_routed_experts * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.rope_win,  static_cast<size_t>(max_seq) * (cfg.qk_rope_head_dim / 2) * sizeof(float2)));
        HF_CUDA_CHECK(cudaMalloc(&b.rope_comp, static_cast<size_t>(max_seq) * (cfg.qk_rope_head_dim / 2) * sizeof(float2)));
        launch_dsv41_init_rope_table(b.rope_win,  max_seq, cfg.qk_rope_head_dim, 0, cfg.rope_theta,
                                     cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow, s);
        launch_dsv41_init_rope_table(b.rope_comp, max_seq, cfg.qk_rope_head_dim, cfg.original_max_position_embeddings,
                                     cfg.compress_rope_theta, cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow, s);
        HF_CUDA_CHECK(cudaMalloc(&b.eg_codes,  static_cast<size_t>(T) * 24 * 256));
        HF_CUDA_CHECK(cudaMalloc(&b.eg_scales, static_cast<size_t>(T) * 24 * 8));
        HF_CUDA_CHECK(cudaMalloc(&b.eg_e16,    static_cast<size_t>(T) * 6144 * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.eg_kv,     static_cast<size_t>(T) * 25600 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.comp_scr,  static_cast<size_t>(T) * 2 * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.comp_scr16, static_cast<size_t>(T) * 2 * cfg.head_dim * sizeof(half)));
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
    }

    // Embed tokens on GPU 0
    {
        HF_CUDA_CHECK(cudaSetDevice(w.gpus()[0]));
        int32_t* d_tok = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_tok, T * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_ids.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, ws[0].compute_stream));
        launch_dsv41_embed_expand(w.embed_weight(), d_tok, gb[0].h, gb[0].pre, T, H, hc, ws[0].compute_stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(ws[0].compute_stream));
        HF_CUDA_CHECK(cudaFree(d_tok));
    }

    int cur_clen = 0;
    int cur_topk_cnt = 0;
    bool have_cand = false;

    std::vector<float> tmp_host;
    for (int li = 0; li < nl; ++li) {
        const auto& lw = w.layer(li);
        const int gi = lw.gpu_idx;
        const int dev = lw.device_id;
        auto& b = gb[gi];
        auto s = ws[gi].compute_stream;
        HF_CUDA_CHECK(cudaSetDevice(dev));

        // Hand off activation state when crossing GPU boundaries
        if (li > 0 && w.layer(li - 1).gpu_idx != gi) {
            const int pgi = w.layer(li - 1).gpu_idx;
            HF_CUDA_CHECK(cudaSetDevice(w.gpus()[pgi]));
            HF_CUDA_CHECK(cudaStreamSynchronize(ws[pgi].compute_stream));
            HF_CUDA_CHECK(cudaSetDevice(dev));
            auto& pb = gb[pgi];
            std::vector<float> th(static_cast<size_t>(T) * hc * H);
            std::vector<float> tp(static_cast<size_t>(T) * hc);
            HF_CUDA_CHECK(cudaMemcpy(th.data(), pb.h,   th.size() * 4, cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(tp.data(), pb.pre, tp.size() * 4, cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(b.h,   th.data(), th.size() * 4, cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(b.pre, tp.data(), tp.size() * 4, cudaMemcpyHostToDevice));
            if (cur_clen > 0) {
                std::vector<float> tc(static_cast<size_t>(cur_clen) * cfg.head_dim);
                std::vector<float> ti(static_cast<size_t>(cur_clen) * cfg.index_head_dim);
                std::vector<int32_t> ttk(static_cast<size_t>(T) * cur_topk_cnt);
                HF_CUDA_CHECK(cudaMemcpy(tc.data(), pb.ckv, tc.size() * 4, cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(ti.data(), pb.ik,  ti.size() * 4, cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(ttk.data(), pb.topk_idx, ttk.size() * 4, cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(b.ckv, tc.data(), tc.size() * 4, cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(b.ik,  ti.data(), ti.size() * 4, cudaMemcpyHostToDevice));
                HF_CUDA_CHECK(cudaMemcpy(b.topk_idx, ttk.data(), ttk.size() * 4, cudaMemcpyHostToDevice));
            }
            if (have_cand) {
                std::vector<uint8_t> tcm(static_cast<size_t>(T) * cand_stride);
                HF_CUDA_CHECK(cudaMemcpy(tcm.data(), pb.cand_mask, tcm.size(), cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(b.cand_mask, tcm.data(), tcm.size(), cudaMemcpyHostToDevice));
            }
        }

        std::vector<float> l1_pre_snap, l1_heg, l1_xa, l1_ya, l1_hattn, l1_xf, l1_yf;
        auto snap = [&](std::vector<float>& dst, const float* d_p, size_t n) {
            if (!l1_diag || li != 1) return;
            HF_CUDA_CHECK(cudaStreamSynchronize(s));
            dst.resize(n);
            HF_CUDA_CHECK(cudaMemcpy(dst.data(), d_p, n * 4, cudaMemcpyDeviceToHost));
        };
        snap(l1_pre_snap, b.pre, static_cast<size_t>(T) * hc);
        // 1. Engram
        if (lw.engram.present) {
            const int ei = lw.engram.engram_idx;
            w.engram_reader().wait_batch(eg_batch[ei]);
            HF_CUDA_CHECK(cudaMemcpyAsync(b.eg_codes,  eg_codes[ei].data(),  eg_codes[ei].size(),  cudaMemcpyHostToDevice, s));
            HF_CUDA_CHECK(cudaMemcpyAsync(b.eg_scales, eg_scales[ei].data(), eg_scales[ei].size(), cudaMemcpyHostToDevice, s));
            launch_dsv41_engram_apply(ws[gi].cublas, lw.engram, b.eg_codes, b.eg_scales,
                                      b.eg_e16, b.eg_kv, b.h, cfg.rms_norm_eps, T, H, hc, s);
        }

        snap(l1_heg, b.h, static_cast<size_t>(T) * hc * H);
        // 2. Attention HC + MLA + Sparse Attn
        HF_CUDA_CHECK(cudaMemcpyAsync(b.res, b.h, static_cast<size_t>(T) * hc * H * sizeof(float), cudaMemcpyDeviceToDevice, s));
        launch_dsv41_hc_mix_split(b.h, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                  cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                  T, H, hc, b.a_pre, b.a_post, b.a_comb, s);
        launch_dsv41_hc_pre_rmsnorm(b.h, b.pre, lw.attn_norm, cfg.rms_norm_eps, T, H, hc, b.x_f32, b.x_f16, s);

        const int ratio = cfg.ratio_for_layer(li);
        const float* fc = reinterpret_cast<const float*>(ratio ? b.rope_comp : b.rope_win);

        // qr, q, kv
        snap(l1_xa, b.x_f32, static_cast<size_t>(T) * H);
        launch_exl3_linear(b.x_f16, ws[gi].exl3_scratch, lw.wq_a, b.qr, nullptr, T, s);
        launch_dsv41_finish(b.qr, lw.q_norm, cfg.rms_norm_eps, T, cfg.q_lora_rank, 0, nullptr, 0, 1, 1, false,
                            Dsv41QuantMode::NONE, b.qr_f16, s);
        launch_exl3_linear(b.qr_f16, ws[gi].exl3_scratch, lw.wq_b, b.q, nullptr, T, s);
        launch_dsv41_finish(b.q, nullptr, 0.0f, T * cfg.num_attention_heads, cfg.head_dim,
                            cfg.qk_rope_head_dim, fc, 0, cfg.num_attention_heads, 1, false,
                            Dsv41QuantMode::NONE, nullptr, s);

        launch_exl3_linear(b.x_f16, ws[gi].exl3_scratch, lw.wkv, b.kv, nullptr, T, s);
        launch_dsv41_finish(b.kv, lw.kv_norm, cfg.rms_norm_eps, T, cfg.head_dim,
                            cfg.qk_rope_head_dim, fc, 0, 1, 1, false,
                            Dsv41QuantMode::FP8_E4M3, nullptr, s);

        if (ratio > 0) {
            if (lw.compressor.present) {
                const int clen = T / ratio;
                if (clen > 0) {
                    launch_dsv41_compress(ws[gi].cublas, lw.compressor, b.x_f16, b.ckv,
                                          b.comp_scr16, b.comp_scr, cfg.rms_norm_eps, clen, H, cfg.head_dim, s);
                    // Indexer k BEFORE rotating ckv
                    if (lw.indexer.present && lw.indexer.owns_kv) {
                        const float alpha = 1.0f, beta = 0.0f;
                        HF_CUBLAS_CHECK(cublasSetStream(ws[gi].cublas, s));
                        launch_dsv41_f32_to_f16(b.ckv, b.comp_scr16, static_cast<size_t>(clen) * cfg.head_dim, s);
                        HF_CUBLAS_CHECK(cublasGemmEx(
                            ws[gi].cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            cfg.index_head_dim, clen, cfg.head_dim, &alpha,
                            lw.indexer.wk, CUDA_R_16F, cfg.head_dim,
                            b.comp_scr16, CUDA_R_16F, cfg.head_dim,
                            &beta, b.ik, CUDA_R_32F, cfg.index_head_dim,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        launch_dsv41_finish(b.ik, lw.indexer.k_norm, cfg.rms_norm_eps, clen, cfg.index_head_dim,
                                            cfg.qk_rope_head_dim, fc, 0, 1, ratio, false,
                                            Dsv41QuantMode::FP4_E8M0, nullptr, s);
                    }
                    // Now rotate + FP4_E4M3 round ckv
                    launch_dsv41_finish(b.ckv, nullptr, 0.0f, clen, cfg.head_dim,
                                        cfg.qk_rope_head_dim, fc, 0, 1, ratio, false,
                                        Dsv41QuantMode::FP4_E4M3, nullptr, s);
                }
                cur_clen = clen;
            }
            if (lw.indexer.present) {
                const bool comp_cand = (li == cfg.candidate_source_layer_id);
                const bool use_cand  = (li > cfg.candidate_source_layer_id);
                cur_topk_cnt = std::min(cfg.index_topk, cur_clen);
                launch_dsv41_indexer_topk(
                    ws[gi].cublas, lw.indexer, ws[gi].exl3_scratch,
                    b.x_f16, b.qr, b.ik, b.rope_comp,
                    0, ratio, T, cur_clen, 0, cur_topk_cnt, comp_cand, use_cand,
                    cfg.candidate_topk_blocks, cfg.candidate_block_size,
                    b.cand_mask, cand_stride, b.topk_idx, b.idx_work, idx_work_elems, s);
                if (comp_cand) have_cand = true;
            }
        }

        launch_dsv41_sparse_attn(
            b.q, b.kv, (ratio > 0 ? b.ckv : nullptr), lw.attn_sink,
            (ratio > 0 && cur_topk_cnt > 0 ? b.topk_idx : nullptr),
            (ratio > 0 ? cur_topk_cnt : 0),
            T, cfg.num_attention_heads, cfg.head_dim, 0, 0, cfg.sliding_window,
            1.0f / std::sqrt(static_cast<float>(cfg.head_dim)), b.o_attn, s);

        // Inverse RoPE + FP8 round [T, 8, 4096]
        launch_dsv41_finish(b.o_attn, nullptr, 0.0f, T * cfg.num_attention_heads, cfg.head_dim,
                            cfg.qk_rope_head_dim, fc, 0, cfg.num_attention_heads, 1, true,
                            Dsv41QuantMode::NONE, nullptr, s);
        launch_dsv41_finish(b.o_attn, nullptr, 0.0f, T * cfg.o_groups, 4096,
                            0, nullptr, 0, 1, 1, false,
                            Dsv41QuantMode::FP8_E4M3, b.o_f16, s);

        // wo_a.slice.{0..7} -> concat -> wo_b
        for (int g = 0; g < cfg.o_groups; ++g) {
            // slice g is at column g*4096 in b.o_f16[T, 8, 4096] -> copy or launch strided?
            // Use simple 2D memcpy async from [T, 8*4096] to contiguous b.qr_f16 (Wait: T*4096 fits in b.comp_scr16 if <=? use b.moe_sc!)
            HF_CUDA_CHECK(cudaMemcpy2DAsync(
                b.wo_cat, 4096 * sizeof(half),
                b.o_f16 + static_cast<size_t>(g) * 4096, cfg.o_groups * 4096 * sizeof(half),
                4096 * sizeof(half), T, cudaMemcpyDeviceToDevice, s));
            launch_exl3_linear(b.wo_cat, ws[gi].exl3_scratch, lw.wo_a[g], nullptr,
                               b.wo_parts + static_cast<size_t>(g) * T * cfg.o_lora_rank, T, s);
        }
        k_transpose_slices_f16<<<dim3((cfg.o_lora_rank + 255) / 256, T, cfg.o_groups), 256, 0, s>>>(
            b.wo_parts, b.wo_cat, cfg.o_groups, T, cfg.o_lora_rank);
        launch_exl3_linear(b.wo_cat, ws[gi].exl3_scratch, lw.wo_b, b.y_f32, nullptr, T, s);
        snap(l1_ya, b.y_f32, static_cast<size_t>(T) * H);
        launch_dsv41_hc_post(b.y_f32, b.res, b.a_post, b.a_comb, T, H, hc, b.h, s);

        snap(l1_hattn, b.h, static_cast<size_t>(T) * hc * H);
        // 3. FFN HC + MoE
        HF_CUDA_CHECK(cudaMemcpyAsync(b.res, b.h, static_cast<size_t>(T) * hc * H * sizeof(float), cudaMemcpyDeviceToDevice, s));
        launch_dsv41_hc_mix_split(b.h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                  cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                  T, H, hc, b.f_pre, b.f_post, b.f_comb, s);
        launch_dsv41_hc_pre_rmsnorm(b.h, b.a_pre, lw.ffn_norm, cfg.rms_norm_eps, T, H, hc, b.x_f32, b.x_f16, s);

        snap(l1_xf, b.x_f32, static_cast<size_t>(T) * H);
        launch_dsv41_moe_route(ws[gi].cublas, b.x_f16, lw.gate_weight, lw.gate_bias, cfg.routed_scaling_factor,
                               T, H, cfg.n_routed_experts, cfg.num_experts_per_tok, b.moe_idx, b.moe_w, b.moe_sc, s);
        launch_dsv41_moe_forward(ws[gi], lw, b.x_f16, b.moe_idx, b.moe_w, T, H,
                                 cfg.moe_intermediate_size, cfg.num_experts_per_tok, cfg.swiglu_limit, b.y_f32, s);
        snap(l1_yf, b.y_f32, static_cast<size_t>(T) * H);
        launch_dsv41_hc_post(b.y_f32, b.res, b.f_post, b.f_comb, T, H, hc, b.h, s);
        HF_CUDA_CHECK(cudaMemcpyAsync(b.pre, b.f_pre, static_cast<size_t>(T) * hc * sizeof(float), cudaMemcpyDeviceToDevice, s));

        if (l1_diag && li == 1 && std::filesystem::exists("/tmp/ref_dsv41_l1_steps.bin")) {
            std::vector<float> l1_hffn;
            snap(l1_hffn, b.h, static_cast<size_t>(T) * hc * H);
            std::ifstream lf("/tmp/ref_dsv41_l1_steps.bin", std::ios::binary);
            auto cmp = [&](const char* nm, const std::vector<float>& got) {
                std::vector<float> ref(got.size());
                lf.read(reinterpret_cast<char*>(ref.data()), got.size() * 4);
                std::printf("  [L1 diag] %-7s cos=%.6f\n", nm, cosine_sim(got.data(), ref.data(), got.size()));
            };
            cmp("pre", l1_pre_snap); cmp("h_eg", l1_heg); cmp("x_a", l1_xa); cmp("y_a", l1_ya);
            cmp("h_attn", l1_hattn); cmp("x_f", l1_xf); cmp("y_f", l1_yf); cmp("h_ffn", l1_hffn);
            return 0;
        }
        // Check layer parity at key milestones (0, 1=Engram, 2=Comp+Idx, 14=Engram+Idx, 20=Cand, 24=2.5bpw, 39=final)
        if (li == 0 || li == 1 || li == 2 || li == 14 || li == 20 || li == 24 || li == 39) {
            HF_CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<float> got_h(static_cast<size_t>(T) * hc * H);
            HF_CUDA_CHECK(cudaMemcpy(got_h.data(), b.h, got_h.size() * 4, cudaMemcpyDeviceToHost));
            const float* ref_h = h_ref_hs.data() + static_cast<size_t>(li) * T * hc * H;
            double cos_l = cosine_sim(got_h.data(), ref_h, got_h.size());
            char msg[128];
            std::snprintf(msg, sizeof(msg), "Layer %2d hidden state cosine vs ref.py: %.6f", li, cos_l);
            check(cos_l > 0.999, msg);
        }
    }

    // Final norm + lm_head on last GPU
    {
        const int gi = ng - 1;
        HF_CUDA_CHECK(cudaSetDevice(w.gpus()[gi]));
        auto& b = gb[gi];
        auto s = ws[gi].compute_stream;
        launch_dsv41_hc_pre_rmsnorm(b.h, b.pre, w.final_norm(), cfg.rms_norm_eps, T, H, hc, b.x_f32, b.x_f16, s);
        float* d_logits = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(T) * cfg.vocab_size * sizeof(float)));
        launch_exl3_linear(b.x_f16, ws[gi].exl3_scratch, w.lm_head(), d_logits, nullptr, T, s);
        HF_CUDA_CHECK(cudaStreamSynchronize(s));

        std::vector<float> last_got(cfg.vocab_size);
        HF_CUDA_CHECK(cudaMemcpy(last_got.data(), d_logits + static_cast<size_t>(T - 1) * cfg.vocab_size,
                                 cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost));
        const float* last_ref = h_ref_logits.data() + static_cast<size_t>(T - 1) * cfg.vocab_size;
        double lcos = cosine_sim(last_got.data(), last_ref, cfg.vocab_size);
        int arg_got = 0, arg_ref = 0;
        for (int v = 1; v < cfg.vocab_size; ++v) {
            if (last_got[v] > last_got[arg_got]) arg_got = v;
            if (last_ref[v] > last_ref[arg_ref]) arg_ref = v;
        }
        std::string tok_got = tok.decode({arg_got}, true);
        std::string tok_ref = tok.decode({arg_ref}, true);
        char msg[256];
        std::snprintf(msg, sizeof(msg), "Final logits cos=%.6f, argmax got=%d('%s') ref=%d('%s')",
                      lcos, arg_got, tok_got.c_str(), arg_ref, tok_ref.c_str());
        check(lcos > 0.998 && arg_got == arg_ref, msg);
        HF_CUDA_CHECK(cudaFree(d_logits));
    }

    for (int gi = 0; gi < ng; ++gi) {
        HF_CUDA_CHECK(cudaSetDevice(w.gpus()[gi]));
        auto& b = gb[gi];
        cudaFree(b.h); cudaFree(b.res); cudaFree(b.pre);
        cudaFree(b.a_pre); cudaFree(b.a_post); cudaFree(b.a_comb);
        cudaFree(b.f_pre); cudaFree(b.f_post); cudaFree(b.f_comb);
        cudaFree(b.x_f32); cudaFree(b.x_f16); cudaFree(b.y_f32);
        cudaFree(b.qr); cudaFree(b.qr_f16); cudaFree(b.q); cudaFree(b.kv);
        cudaFree(b.o_attn); cudaFree(b.o_f16); cudaFree(b.wo_parts); cudaFree(b.wo_cat);
        cudaFree(b.ckv); cudaFree(b.ik); cudaFree(b.idx_work); cudaFree(b.cand_mask); cudaFree(b.topk_idx);
        cudaFree(b.moe_idx); cudaFree(b.moe_w); cudaFree(b.moe_sc);
        cudaFree(b.rope_win); cudaFree(b.rope_comp);
        cudaFree(b.eg_codes); cudaFree(b.eg_scales); cudaFree(b.eg_e16); cudaFree(b.eg_kv);
        cudaFree(b.comp_scr); cudaFree(b.comp_scr16);
        ws[gi].release();
    }

    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
