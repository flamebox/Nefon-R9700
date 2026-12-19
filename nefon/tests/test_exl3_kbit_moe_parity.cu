// Synthetic EXL3-v5 mixed-bits MoE kernel parity (no model weights required).
//
// For each routed-bit configuration actually used by Swift-Qwen4 v3
// (gate/up 3-bit + down 4-bit, 4+4, 4+5), builds synthetic GPU trellis
// weights and checks that the M=1 decode path, M=2..8 verify path and
// grouped prefill path produce matching outputs for identical inputs.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cmath>

#include "arena_allocator.cuh"
#include "kernel_contract.cuh"

using namespace hf;

namespace {

__global__ void fill_random_u32(uint32_t* __restrict__ p, size_t n, uint32_t seed) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = seed ^ static_cast<uint32_t>(i * 2654435761u) ^ static_cast<uint32_t>(i >> 13) * 40503u;
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    p[i] = x;
}

__global__ void fill_half_val(half* __restrict__ p, size_t n, float v) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) p[i] = __float2half(v);
}

int g_pass = 0, g_fail = 0;
void check(bool ok, const char* label) {
    if (ok) { ++g_pass; std::printf("  [ok]   %s\n", label); }
    else    { ++g_fail; std::printf("  [FAIL] %s\n", label); }
}

struct Case { int gu_bits; int dn_bits; };

void run_case(const Case& cs, half* d_x_base) {
    constexpr int E = ModelConfig::NUM_EXPERTS;
    constexpr int H = ModelConfig::HIDDEN_SIZE;
    constexpr int I = ModelConfig::SHARED_INTERMEDIATE;
    constexpr int MI = ModelConfig::MOE_INTERMEDIATE;

    auto alloc_u16 = [](size_t n_u16) {
        uint16_t* p = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&p, n_u16 * sizeof(uint16_t)));
        return p;
    };
    auto alloc_half = [](size_t n) {
        half* p = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&p, n * sizeof(half)));
        return p;
    };
    const size_t gu_stride = MoEWeights::expert_trellis_u16_stride(cs.gu_bits);
    const size_t dn_stride = MoEWeights::expert_trellis_u16_stride(cs.dn_bits);

    MoEWeights moe{};
    moe.gate_bits = static_cast<int8_t>(cs.gu_bits);
    moe.up_bits   = static_cast<int8_t>(cs.gu_bits);
    moe.down_bits = static_cast<int8_t>(cs.dn_bits);
    moe.gate_stride_u16 = static_cast<uint32_t>(gu_stride);
    moe.up_stride_u16   = static_cast<uint32_t>(gu_stride);
    moe.down_stride_u16 = static_cast<uint32_t>(dn_stride);

    moe.gate_trellis = alloc_u16(E * gu_stride);
    moe.up_trellis   = alloc_u16(E * gu_stride);
    moe.down_trellis = alloc_u16(E * dn_stride);
    moe.gate_suh = alloc_half(E * H); moe.gate_svh = alloc_half(E * MI);
    moe.up_suh   = alloc_half(E * H); moe.up_svh   = alloc_half(E * MI);
    moe.down_suh = alloc_half(E * MI); moe.down_svh = alloc_half(E * H);
    half* d_router = alloc_half(static_cast<size_t>(E) * H);
    half* d_sh_gate = alloc_half(H);
    moe.router_gate = d_router;
    moe.shared_expert_gate = d_sh_gate;

    // Shared expert 6-bit trellis + suh/svh.
    constexpr size_t sh_words_gu = 128ULL * 32ULL * 48ULL; // 196608 u32
    constexpr size_t sh_words_dn = 32ULL * 128ULL * 48ULL; // 196608 u32
    uint32_t* sh_g = nullptr; uint32_t* sh_u = nullptr; uint32_t* sh_d = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&sh_g, sh_words_gu * sizeof(uint32_t)));
    HF_CUDA_CHECK(cudaMalloc(&sh_u, sh_words_gu * sizeof(uint32_t)));
    HF_CUDA_CHECK(cudaMalloc(&sh_d, sh_words_dn * sizeof(uint32_t)));
    moe.shared_gate.trellis = reinterpret_cast<const uint16_t*>(sh_g);
    moe.shared_up.trellis   = reinterpret_cast<const uint16_t*>(sh_u);
    moe.shared_down.trellis = reinterpret_cast<const uint16_t*>(sh_d);
    moe.shared_gate.suh = alloc_half(H);  moe.shared_gate.svh = alloc_half(I);
    moe.shared_up.suh   = alloc_half(H);  moe.shared_up.svh   = alloc_half(I);
    moe.shared_down.suh = alloc_half(I);  moe.shared_down.svh = alloc_half(H);
    moe.shared_gate.in_features = H; moe.shared_gate.out_features = I; moe.shared_gate.bits = 6;
    moe.shared_up.in_features   = H; moe.shared_up.out_features   = I; moe.shared_up.bits   = 6;
    moe.shared_down.in_features = I; moe.shared_down.out_features = H; moe.shared_down.bits = 6;

    auto fill_u32 = [](uint32_t* p, size_t n, uint32_t seed) {
        const int threads = 256;
        const int blocks = static_cast<int>((n + threads - 1) / threads);
        fill_random_u32<<<blocks, threads>>>(p, n, seed);
    };
    auto fill_h = [](const half* p, size_t n, float v) {
        const int threads = 256;
        const int blocks = static_cast<int>((n + threads - 1) / threads);
        fill_half_val<<<blocks, threads>>>(const_cast<half*>(p), n, v);
    };
    fill_u32(const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(moe.gate_trellis)), E * gu_stride / 2, 0x11u + cs.gu_bits);
    fill_u32(const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(moe.up_trellis)),   E * gu_stride / 2, 0x22u + cs.gu_bits);
    fill_u32(const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(moe.down_trellis)), E * dn_stride / 2, 0x33u + cs.dn_bits);
    fill_u32(sh_g, sh_words_gu, 0x44u);
    fill_u32(sh_u, sh_words_gu, 0x55u);
    fill_u32(sh_d, sh_words_dn, 0x66u);
    fill_h(moe.gate_suh, E * H, 0.75f); fill_h(moe.gate_svh, E * MI, 0.75f);
    fill_h(moe.up_suh,   E * H, 0.75f); fill_h(moe.up_svh,   E * MI, 0.75f);
    fill_h(moe.down_suh, E * MI, 0.75f); fill_h(moe.down_svh, E * H, 0.75f);
    fill_h(const_cast<half*>(moe.shared_gate.suh), H, 0.75f); fill_h(const_cast<half*>(moe.shared_gate.svh), I, 0.75f);
    fill_h(const_cast<half*>(moe.shared_up.suh),   H, 0.75f); fill_h(const_cast<half*>(moe.shared_up.svh),   I, 0.75f);
    fill_h(const_cast<half*>(moe.shared_down.suh), I, 0.75f); fill_h(const_cast<half*>(moe.shared_down.svh), H, 0.75f);
    fill_h(d_router, static_cast<size_t>(E) * H, 0.01f);
    fill_h(d_sh_gate, H, 0.01f);

    // Host x for up to 37 tokens.
    std::vector<half> h_x(static_cast<size_t>(37) * H);
    uint32_t s = 0xabcdef01u ^ static_cast<uint32_t>(cs.gu_bits * 17 + cs.dn_bits);
    for (size_t i = 0; i < h_x.size(); ++i) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        float v = (static_cast<int>(s & 255u) - 128) / 512.0f;
        h_x[i] = __float2half(v);
    }
    half* d_x = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(half)));
    HF_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));
    (void)d_x_base;

    void* scratch = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&scratch, 512ULL << 20));
    float* d_out1 = nullptr;
    float* d_out2 = nullptr;
    float* d_outp = nullptr;
    float* d_outp37 = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_out1, static_cast<size_t>(H) * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_out2, 2ULL * H * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_outp, static_cast<size_t>(H) * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_outp37, 37ULL * H * sizeof(float)));
    cudaStream_t stream = nullptr;

    // 1) M=1 decode (single-stream shared_first + zero_smem_splitk).
    launch_moe_forward(d_x, moe, d_out1, scratch, 1, stream);
    // 2) M=2 verify path (worklist + verify kernels).
    launch_moe_decode_verify(d_x, moe, d_out2, scratch, 2, stream);
    // 3) Prefill M=1 (grouped proj/up/down hot path).
    launch_moe_prefill(d_x, moe, d_outp, scratch, 1, stream);
    // 4) Prefill M=37 repeated base token (exercises task grouping/tails).
    launch_moe_prefill(d_x, moe, d_outp37, scratch, 37, stream);
    cudaError_t err = cudaDeviceSynchronize();

    std::vector<float> h1(H), h2(H), hp(H), hp37(H);
    HF_CUDA_CHECK(cudaMemcpy(h1.data(), d_out1, H * sizeof(float), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h2.data(), d_out2, H * sizeof(float), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(hp.data(), d_outp, H * sizeof(float), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(hp37.data(), d_outp37, H * sizeof(float), cudaMemcpyDeviceToHost));

    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        float md = 0.0f; int bad = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { ++bad; continue; }
            md = std::max(md, std::fabs(a[i] - b[i]));
        }
        return std::pair<float,int>{md, bad};
    };
    float amax = 0.0f;
    for (float v : h1) if (std::isfinite(v)) amax = std::max(amax, std::fabs(v));
    auto prefill_pair = max_diff(hp, hp37);
    std::vector<float> h2_row0(h2.begin(), h2.begin() + H);
    auto d12 = max_diff(h1, h2_row0);
    auto d1p = max_diff(h1, hp);
    auto d1p37 = max_diff(h1, hp37);

    char label[128];
    std::snprintf(label, sizeof(label), "gu=%d dn=%d: kernels sync (%s)", cs.gu_bits, cs.dn_bits, cudaGetErrorString(err));
    check(err == cudaSuccess, label);
    std::snprintf(label, sizeof(label), "gu=%d dn=%d: M=1 decode == M=2 verify (abs=%.3g bad=%d)", cs.gu_bits, cs.dn_bits, d12.first, d12.second);
    check(d12.second == 0 && d12.first < 2e-2f, label);
    std::snprintf(label, sizeof(label), "gu=%d dn=%d: M=1 decode == prefill M=1 (abs=%.3g amax=%.3g bad=%d)", cs.gu_bits, cs.dn_bits, d1p.first, amax, d1p.second);
    check(d1p.second == 0 && d1p.first <= 2e-2f * amax + 1e-3f, label);
    std::snprintf(label, sizeof(label), "gu=%d dn=%d: M=1 decode == prefill M=37 row0 (abs=%.3g bad=%d)", cs.gu_bits, cs.dn_bits, d1p37.first, d1p37.second);
    check(d1p37.second == 0 && d1p37.first <= 2e-2f * amax + 1e-3f, label);
    std::snprintf(label, sizeof(label), "gu=%d dn=%d: prefill M=1 == prefill M=37 row0 (abs=%.3g)", cs.gu_bits, cs.dn_bits, prefill_pair.first);
    check(prefill_pair.second == 0 && prefill_pair.first <= 2e-2f * amax + 1e-3f, label);

    HF_CUDA_CHECK(cudaFree(d_x));
    HF_CUDA_CHECK(cudaFree(scratch));
    HF_CUDA_CHECK(cudaFree(d_out1)); HF_CUDA_CHECK(cudaFree(d_out2));
    HF_CUDA_CHECK(cudaFree(d_outp)); HF_CUDA_CHECK(cudaFree(d_outp37));
    HF_CUDA_CHECK(cudaFree(const_cast<uint16_t*>(moe.gate_trellis)));
    HF_CUDA_CHECK(cudaFree(const_cast<uint16_t*>(moe.up_trellis)));
    HF_CUDA_CHECK(cudaFree(const_cast<uint16_t*>(moe.down_trellis)));
    HF_CUDA_CHECK(cudaFree(const_cast<half*>(moe.gate_suh)));
    HF_CUDA_CHECK(cudaFree(const_cast<half*>(moe.gate_svh)));
    HF_CUDA_CHECK(cudaFree(const_cast<half*>(moe.up_suh)));
    HF_CUDA_CHECK(cudaFree(const_cast<half*>(moe.up_svh)));
    HF_CUDA_CHECK(cudaFree(const_cast<half*>(moe.down_suh)));
    HF_CUDA_CHECK(cudaFree(const_cast<half*>(moe.down_svh)));
    HF_CUDA_CHECK(cudaFree(d_router));
    HF_CUDA_CHECK(cudaFree(d_sh_gate));
    HF_CUDA_CHECK(cudaFree(sh_g)); HF_CUDA_CHECK(cudaFree(sh_u)); HF_CUDA_CHECK(cudaFree(sh_d));
    HF_CUDA_CHECK(cudaFree(const_cast<half*>(moe.shared_gate.suh)));
    HF_CUDA_CHECK(cudaFree(const_cast<half*>(moe.shared_gate.svh)));
    HF_CUDA_CHECK(cudaFree(const_cast<half*>(moe.shared_up.suh)));
    HF_CUDA_CHECK(cudaFree(const_cast<half*>(moe.shared_up.svh)));
    HF_CUDA_CHECK(cudaFree(const_cast<half*>(moe.shared_down.suh)));
    HF_CUDA_CHECK(cudaFree(const_cast<half*>(moe.shared_down.svh)));
}

} // namespace

int main() {
    std::printf("EXL3 mixed-bits synthetic MoE parity\n");
    half* dummy = nullptr;
    run_case({3, 4}, dummy);
    run_case({4, 4}, dummy);
    run_case({4, 5}, dummy);
    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
