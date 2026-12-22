// GPU parity tests for HIP W2-1 M=1 MoE router/epilogue fusion.
//
// Compares fuse_override=0 (baseline kernel sequence) against fuse_override=1:
//   1. M=1 Router GEMV + Top-8 epilogue: exact routed expert IDs, weights and
//      shared-gate sigmoid match across repeated seeds.
//   2. End-to-end launch_moe_forward (M=1) output parity: max_abs_diff < 5e-3,
//      cosine > 0.99999, finite and non-zero outputs.
//
// Needs a CUDA/HIP GPU; does not load model weights.
// Exit code: 0 = all checks passed, 1 = at least one check failed.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "arena_allocator.cuh"
#include "kernel_contract.cuh"

using namespace hf;

namespace {

constexpr int kHidden = ModelConfig::HIDDEN_SIZE;              // 2048
constexpr int kExpertSlots = 16;                               // router weights keep Top-8 within expert slots 0..15
constexpr int kInter = ModelConfig::MOE_INTERMEDIATE;          // 512
constexpr int kSharedInter = ModelConfig::SHARED_INTERMEDIATE; // 512
constexpr size_t kExpertTrellisWords = MoEWeights::EXPERT_TRELLIS_U16_STRIDE;
constexpr size_t kSharedTrellisWords =
    static_cast<size_t>(kHidden / 16) * static_cast<size_t>(kSharedInter / 16) * 16ULL * 6ULL;

int g_pass = 0;
int g_fail = 0;

void check(bool condition, const char* label) {
    if (condition) {
        ++g_pass;
        std::printf("  [ok]   %s\n", label);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", label);
    }
}

uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x;
}

float pattern_f(size_t i, uint32_t salt, float scale) {
    uint32_t x = static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u;
    x = hash_u32(x);
    return (static_cast<float>(x & 0xFFFFu) * (2.0f / 65535.0f) - 1.0f) * scale;
}

std::vector<half> make_f16(size_t n, uint32_t salt, float scale) {
    std::vector<half> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2half_rn(pattern_f(i, salt, scale));
    return v;
}

std::vector<uint16_t> make_trellis(size_t words, uint32_t salt) {
    std::vector<uint16_t> v(words);
    for (size_t i = 0; i < words; ++i) {
        const uint32_t x = hash_u32(static_cast<uint32_t>(i) * 2654435761u + salt * 97u);
        v[i] = static_cast<uint16_t>(x >> 16);
    }
    return v;
}

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DeviceBuffer(size_t n) : count(n) {
        HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), (n == 0 ? 1 : n) * sizeof(T)));
    }
    ~DeviceBuffer() {
        if (ptr != nullptr) (void)cudaFree(ptr);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void upload(const std::vector<T>& src) const {
        if (!src.empty()) {
            HF_CUDA_CHECK(cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
        }
    }
    void download(std::vector<T>& dst) const {
        if (!dst.empty()) {
            HF_CUDA_CHECK(cudaMemcpy(dst.data(), ptr, dst.size() * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }
};

} // namespace

int main() {
    try {
        HF_CUDA_CHECK(cudaSetDevice(0));
        cudaStream_t stream = nullptr;

        // Synthetic MoE weights: 16 routed expert slots (Top-8 constrained inside these).
        DeviceBuffer<uint16_t> d_gate_tr(kExpertSlots * kExpertTrellisWords);
        DeviceBuffer<uint16_t> d_up_tr(kExpertSlots * kExpertTrellisWords);
        DeviceBuffer<uint16_t> d_down_tr(kExpertSlots * kExpertTrellisWords);
        {
            auto h_tr = make_trellis(kExpertSlots * kExpertTrellisWords, 1101u);
            d_gate_tr.upload(h_tr);
            h_tr = make_trellis(kExpertSlots * kExpertTrellisWords, 1102u);
            d_up_tr.upload(h_tr);
            h_tr = make_trellis(kExpertSlots * kExpertTrellisWords, 1103u);
            d_down_tr.upload(h_tr);
        }

        DeviceBuffer<uint16_t> d_sh_gate_tr(kSharedTrellisWords);
        DeviceBuffer<uint16_t> d_sh_up_tr(kSharedTrellisWords);
        DeviceBuffer<uint16_t> d_sh_down_tr(kSharedTrellisWords);
        {
            auto h_tr = make_trellis(kSharedTrellisWords, 1111u);
            d_sh_gate_tr.upload(h_tr);
            h_tr = make_trellis(kSharedTrellisWords, 1112u);
            d_sh_up_tr.upload(h_tr);
            h_tr = make_trellis(kSharedTrellisWords, 1113u);
            d_sh_down_tr.upload(h_tr);
        }

        DeviceBuffer<half> d_gate_suh(static_cast<size_t>(kExpertSlots) * kHidden);
        DeviceBuffer<half> d_up_suh(static_cast<size_t>(kExpertSlots) * kHidden);
        DeviceBuffer<half> d_gate_svh(static_cast<size_t>(kExpertSlots) * kInter);
        DeviceBuffer<half> d_up_svh(static_cast<size_t>(kExpertSlots) * kInter);
        DeviceBuffer<half> d_down_suh(static_cast<size_t>(kExpertSlots) * kInter);
        DeviceBuffer<half> d_down_svh(static_cast<size_t>(kExpertSlots) * kHidden);
        d_gate_suh.upload(make_f16(static_cast<size_t>(kExpertSlots) * kHidden, 1121u, 0.5f));
        d_up_suh.upload(make_f16(static_cast<size_t>(kExpertSlots) * kHidden, 1122u, 0.5f));
        d_gate_svh.upload(make_f16(static_cast<size_t>(kExpertSlots) * kInter, 1123u, 0.5f));
        d_up_svh.upload(make_f16(static_cast<size_t>(kExpertSlots) * kInter, 1124u, 0.5f));
        d_down_suh.upload(make_f16(static_cast<size_t>(kExpertSlots) * kInter, 1125u, 0.5f));
        d_down_svh.upload(make_f16(static_cast<size_t>(kExpertSlots) * kHidden, 1126u, 0.5f));

        DeviceBuffer<half> d_sh_gate_suh(kHidden);
        DeviceBuffer<half> d_sh_up_suh(kHidden);
        DeviceBuffer<half> d_sh_gate_svh(kSharedInter);
        DeviceBuffer<half> d_sh_up_svh(kSharedInter);
        DeviceBuffer<half> d_sh_down_suh(kSharedInter);
        DeviceBuffer<half> d_sh_down_svh(kHidden);
        d_sh_gate_suh.upload(make_f16(kHidden, 1131u, 0.5f));
        d_sh_up_suh.upload(make_f16(kHidden, 1132u, 0.5f));
        d_sh_gate_svh.upload(make_f16(kSharedInter, 1133u, 0.5f));
        d_sh_up_svh.upload(make_f16(kSharedInter, 1134u, 0.5f));
        d_sh_down_suh.upload(make_f16(kSharedInter, 1135u, 0.5f));
        d_sh_down_svh.upload(make_f16(kHidden, 1136u, 0.5f));

        DeviceBuffer<half> d_router_gate(static_cast<size_t>(ModelConfig::NUM_EXPERTS) * kHidden);
        DeviceBuffer<half> d_shared_gate(kHidden);
        d_shared_gate.upload(make_f16(kHidden, 1141u, 0.02f));

        DeviceBuffer<half> d_x(kHidden);

        MoEWeights moe{};
        moe.router_gate = d_router_gate.ptr;
        moe.shared_expert_gate = d_shared_gate.ptr;
        moe.gate_trellis = d_gate_tr.ptr;
        moe.gate_suh = d_gate_suh.ptr;
        moe.gate_svh = d_gate_svh.ptr;
        moe.up_trellis = d_up_tr.ptr;
        moe.up_suh = d_up_suh.ptr;
        moe.up_svh = d_up_svh.ptr;
        moe.down_trellis = d_down_tr.ptr;
        moe.down_suh = d_down_suh.ptr;
        moe.down_svh = d_down_svh.ptr;
        moe.shared_gate.trellis = d_sh_gate_tr.ptr;
        moe.shared_gate.suh = d_sh_gate_suh.ptr;
        moe.shared_gate.svh = d_sh_gate_svh.ptr;
        moe.shared_gate.in_features = kHidden;
        moe.shared_gate.out_features = kSharedInter;
        moe.shared_gate.bits = 6;
        moe.shared_up.trellis = d_sh_up_tr.ptr;
        moe.shared_up.suh = d_sh_up_suh.ptr;
        moe.shared_up.svh = d_sh_up_svh.ptr;
        moe.shared_up.in_features = kHidden;
        moe.shared_up.out_features = kSharedInter;
        moe.shared_up.bits = 6;
        moe.shared_down.trellis = d_sh_down_tr.ptr;
        moe.shared_down.suh = d_sh_down_suh.ptr;
        moe.shared_down.svh = d_sh_down_svh.ptr;
        moe.shared_down.in_features = kSharedInter;
        moe.shared_down.out_features = kHidden;
        moe.shared_down.bits = 6;

        constexpr size_t kScratchBytes = 32ULL << 20;
        DeviceBuffer<uint8_t> d_scratch0(kScratchBytes);
        DeviceBuffer<uint8_t> d_scratch1(kScratchBytes);
        DeviceBuffer<int32_t> d_ids0(8), d_ids1(8);
        DeviceBuffer<float> d_w0(8), d_w1(8), d_sc0(1), d_sc1(1);
        DeviceBuffer<float> d_out0(kHidden), d_out1(kHidden);

        std::vector<half> h_x(kHidden);
        std::vector<half> h_router(static_cast<size_t>(ModelConfig::NUM_EXPERTS) * kHidden);

        constexpr int kIters = 4;
        for (int iter = 0; iter < kIters; ++iter) {
            std::printf("[Iter %d] M=1 MoE router + end-to-end fusion parity\n", iter);
            const uint32_t salt = 1200u + static_cast<uint32_t>(iter) * 37u;

            for (int i = 0; i < kHidden; ++i) {
                float v = pattern_f(static_cast<size_t>(i), salt, 0.25f);
                if (std::fabs(v) < 0.05f) v = (v >= 0.0f ? 0.10f : -0.10f);
                h_x[i] = __float2half_rn(v);
            }
            d_x.upload(h_x);

            std::fill(h_router.begin(), h_router.end(), __float2half_rn(0.0f));
            const int perm_a = 3 + 2 * (iter % 5); // odd => bijection mod 16
            const int perm_b = (iter * 7) % 16;
            for (int row = 0; row < kExpertSlots; ++row) {
                const int rank = (perm_a * row + perm_b) & 15; // 0..15, unique per row
                const float scale = 0.004f + 0.0004f * static_cast<float>(15 - rank);
                half* w_row = &h_router[static_cast<size_t>(row) * kHidden];
                for (int j = 0; j < kHidden; ++j) {
                    const float xv = __half2float(h_x[j]);
                    w_row[j] = __float2half_rn((xv >= 0.0f ? 1.0f : -1.0f) * scale);
                }
            }
            d_router_gate.upload(h_router);

            // 1. Router + Top-8 epilogue parity (fuse=0 vs fuse=1).
            test_launch_moe_router_top8_m1(
                d_x.ptr, moe, d_ids0.ptr, d_w0.ptr, d_sc0.ptr, d_scratch0.ptr, 0, stream);
            test_launch_moe_router_top8_m1(
                d_x.ptr, moe, d_ids1.ptr, d_w1.ptr, d_sc1.ptr, d_scratch1.ptr, 1, stream);
            HF_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<int32_t> ids0(8), ids1(8);
            std::vector<float> w0(8), w1(8), sc0(1), sc1(1);
            d_ids0.download(ids0);
            d_ids1.download(ids1);
            d_w0.download(w0);
            d_w1.download(w1);
            d_sc0.download(sc0);
            d_sc1.download(sc1);

            bool ids_exact = (ids0 == ids1);
            bool ids_in_table = true;
            for (int i = 0; i < 8; ++i) {
                if (ids0[i] < 0 || ids0[i] >= kExpertSlots) ids_in_table = false;
            }
            const bool w_exact = (std::memcmp(w0.data(), w1.data(), 8 * sizeof(float)) == 0);
            const bool sc_exact = (std::memcmp(sc0.data(), sc1.data(), sizeof(float)) == 0);
            float w_sum = 0.0f;
            bool w_finite = true;
            for (int i = 0; i < 8; ++i) {
                w_sum += w0[i];
                if (!std::isfinite(w0[i])) w_finite = false;
            }
            check(ids_exact, "Top-8 expert IDs match fuse=0 vs fuse=1");
            check(ids_in_table, "Top-8 expert IDs are inside the synthetic 16-expert table");
            check(w_exact, "Top-8 router weights match bit-exactly fuse=0 vs fuse=1");
            check(sc_exact, "Shared-gate sigmoid matches bit-exactly fuse=0 vs fuse=1");
            check(w_finite && std::fabs(w_sum - 1.0f) < 1e-5f, "Top-8 weights sum to 1 and are finite");

            // 2. End-to-end launch_moe_forward (M=1) parity.
            launch_moe_forward(
                d_x.ptr, moe, d_out0.ptr, d_scratch0.ptr, 1, stream, nullptr, nullptr, nullptr, 0);
            launch_moe_forward(
                d_x.ptr, moe, d_out1.ptr, d_scratch1.ptr, 1, stream, nullptr, nullptr, nullptr, 1);
            HF_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> out0(kHidden), out1(kHidden);
            d_out0.download(out0);
            d_out1.download(out1);

            float max_abs_diff = 0.0f;
            double dot = 0.0, norm0 = 0.0, norm1 = 0.0;
            bool finite = true;
            for (int i = 0; i < kHidden; ++i) {
                if (!std::isfinite(out0[i]) || !std::isfinite(out1[i])) finite = false;
                const float diff = std::fabs(out0[i] - out1[i]);
                if (diff > max_abs_diff) max_abs_diff = diff;
                dot += static_cast<double>(out0[i]) * static_cast<double>(out1[i]);
                norm0 += static_cast<double>(out0[i]) * static_cast<double>(out0[i]);
                norm1 += static_cast<double>(out1[i]) * static_cast<double>(out1[i]);
            }
            const float cosine =
                (norm0 > 0.0 && norm1 > 0.0) ? static_cast<float>(dot / std::sqrt(norm0 * norm1)) : 0.0f;

            char label[160];
            std::snprintf(label, sizeof(label), "launch_moe_forward outputs finite/nonzero (max_abs=%.6g, cos=%.8f)",
                          max_abs_diff, cosine);
            check(finite && norm0 > 0.0 && norm1 > 0.0, label);
            std::snprintf(label, sizeof(label), "launch_moe_forward max_abs_diff < 5e-3 (%g)", max_abs_diff);
            check(max_abs_diff < 5e-3f, label);
            std::snprintf(label, sizeof(label), "launch_moe_forward cosine > 0.99999 (%.8f)", cosine);
            check(cosine > 0.99999f, label);
        }
    } catch (const std::exception& e) {
        std::printf("[FAIL] uncaught exception: %s\n", e.what());
        return 1;
    }

    std::printf("summary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
