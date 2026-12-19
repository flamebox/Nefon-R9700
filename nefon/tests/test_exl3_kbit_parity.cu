// EXL3-v5 mixed-bits k-bit tile decode parity (no model weights required).
//
// Verifies dq8_mul1_kbit_ldg_mma_a<K_BITS> against an independent scalar
// tail-biting state extraction + decode_mul1_2 for K_BITS = 3/4/5/6, and
// cross-checks the 4-bit / 6-bit paths against the existing hand-tuned
// dq8_mul1_4bit_reg_mma_a / dq8_mul1_6bit_reg_mma_a kernels.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "exl3_sm86/mcg_codebook.cuh"

using namespace hf;

namespace {

__device__ __forceinline__ uint32_t ref_state_kbit(const uint32_t* __restrict__ tile, int t, int bits) {
    const int total = 256 * bits;
    const int nw = 8 * bits;
    const int b0 = t * bits + bits - 16 + total;
    const int b1 = b0 + 16;
    const int i0 = b0 >> 5;
    const int i1 = (b1 - 1) >> 5;
    const int s0 = ((i1 + 1) << 5) - b1;
    const uint32_t a = __ldg(tile + (i0 % nw));
    const uint32_t b = __ldg(tile + (i1 % nw));
    return __funnelshift_r(b, a, s0) & 0xFFFFu;
}

template <int K_BITS>
__global__ void kbit_parity_kernel(
    const uint32_t* __restrict__ tiles,
    uint32_t* __restrict__ out_generic,
    uint32_t* __restrict__ out_scalar,
    uint32_t* __restrict__ out_fast,
    int n_tiles)
{
    const int tile = blockIdx.x;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x;
    const uint32_t* tp = tiles + static_cast<size_t>(tile) * exl3_tile_u32<K_BITS>();

    uint32_t a0, a1, a2, a3;
    dq8_mul1_kbit_ldg_mma_a<K_BITS>(tp, lane, a0, a1, a2, a3);
    const size_t base = (static_cast<size_t>(tile) * 32 + lane) * 4;

    uint32_t r0, r1, r2, r3;
    const int t0 = lane * 8;
    const uint32_t w0 = ref_state_kbit(tp, t0 + 0, K_BITS);
    const uint32_t w1 = ref_state_kbit(tp, t0 + 1, K_BITS);
    const uint32_t w2 = ref_state_kbit(tp, t0 + 2, K_BITS);
    const uint32_t w3 = ref_state_kbit(tp, t0 + 3, K_BITS);
    const uint32_t w4 = ref_state_kbit(tp, t0 + 4, K_BITS);
    const uint32_t w5 = ref_state_kbit(tp, t0 + 5, K_BITS);
    const uint32_t w6 = ref_state_kbit(tp, t0 + 6, K_BITS);
    const uint32_t w7 = ref_state_kbit(tp, t0 + 7, K_BITS);
    half2 f00 = decode_mul1_2(w0, w1);
    half2 f01 = decode_mul1_2(w2, w3);
    half2 f10 = decode_mul1_2(w4, w5);
    half2 f11 = decode_mul1_2(w6, w7);
    r0 = *reinterpret_cast<const uint32_t*>(&f00);
    r1 = *reinterpret_cast<const uint32_t*>(&f10);
    r2 = *reinterpret_cast<const uint32_t*>(&f01);
    r3 = *reinterpret_cast<const uint32_t*>(&f11);

    uint32_t q0, q1, q2, q3;
    if constexpr (K_BITS == 4) {
        dq8_mul1_4bit_reg_mma_a(__ldg(tp + lane), lane, q0, q1, q2, q3);
    } else if constexpr (K_BITS == 6) {
        Dq6LaneMeta m6(lane);
        const uint32_t w_lo = __ldg(tp + lane);
        const uint32_t w_hi = (lane < 16) ? __ldg(tp + 32 + lane) : 0u;
        dq8_mul1_6bit_reg_mma_a(w_lo, w_hi, m6, q0, q1, q2, q3);
    } else {
        q0 = 0u; q1 = 0u; q2 = 0u; q3 = 0u;
    }

    reinterpret_cast<uint4*>(out_generic)[tile * 32 + lane] = make_uint4(a0, a1, a2, a3);
    reinterpret_cast<uint4*>(out_scalar)[tile * 32 + lane]  = make_uint4(r0, r1, r2, r3);
    reinterpret_cast<uint4*>(out_fast)[tile * 32 + lane]    = make_uint4(q0, q1, q2, q3);
    (void)base;
}

int g_pass = 0;
int g_fail = 0;
void check(bool ok, const char* label) {
    if (ok) { ++g_pass; std::printf("  [ok]   %s\n", label); }
    else    { ++g_fail; std::printf("  [FAIL] %s\n", label); }
}

template <int K_BITS>
void run_bits() {
    constexpr int n_tiles = 8;
    constexpr int words_per_tile = exl3_tile_u32<K_BITS>();
    static_assert(words_per_tile == 8 * K_BITS, "tile word count");
    const int total_words = n_tiles * words_per_tile;

    uint32_t seed = 0x12345678u ^ static_cast<uint32_t>(K_BITS * 7919u);
    auto next_rand = [&]() {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        return seed;
    };
    std::vector<uint32_t> h_tiles(total_words);
    for (int i = 0; i < total_words; ++i) {
        // Mix fully random words with realistic 16-bit trellis states.
        h_tiles[i] = (i & 1) ? next_rand() : (next_rand() & 0xFFFFu) | ((next_rand() & 0xFFFFu) << 16);
    }

    uint32_t *d_tiles = nullptr, *d_gen = nullptr, *d_ref = nullptr, *d_fast = nullptr;
    const size_t tile_bytes = static_cast<size_t>(total_words) * sizeof(uint32_t);
    const size_t out_bytes = static_cast<size_t>(n_tiles) * 32 * 4 * sizeof(uint32_t);
    cudaMalloc(&d_tiles, tile_bytes);
    cudaMalloc(&d_gen, out_bytes);
    cudaMalloc(&d_ref, out_bytes);
    cudaMalloc(&d_fast, out_bytes);
    cudaMemcpy(d_tiles, h_tiles.data(), tile_bytes, cudaMemcpyHostToDevice);
    cudaMemset(d_gen, 0xAA, out_bytes);
    cudaMemset(d_ref, 0x55, out_bytes);
    cudaMemset(d_fast, 0xCC, out_bytes);

    kbit_parity_kernel<K_BITS><<<n_tiles, 32>>>(d_tiles, d_gen, d_ref, d_fast, n_tiles);
    cudaError_t err = cudaDeviceSynchronize();

    std::vector<uint32_t> h_gen(n_tiles * 32 * 4), h_ref(n_tiles * 32 * 4), h_fast(n_tiles * 32 * 4);
    cudaMemcpy(h_gen.data(), d_gen, out_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ref.data(), d_ref, out_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_fast.data(), d_fast, out_bytes, cudaMemcpyDeviceToHost);

    char label[128];
    std::snprintf(label, sizeof(label), "%d-bit: kernel sync (%s)", K_BITS, cudaGetErrorString(err));
    check(err == cudaSuccess, label);

    int mismatches = 0;
    for (size_t i = 0; i < h_gen.size(); ++i) {
        if (h_gen[i] != h_ref[i]) ++mismatches;
    }
    std::snprintf(label, sizeof(label), "%d-bit: generic == scalar reference", K_BITS);
    check(mismatches == 0, label);
    if (mismatches) std::printf("         mismatches=%d/%zu\n", mismatches, h_gen.size());

    if constexpr (K_BITS == 4 || K_BITS == 6) {
        int fast_bad = 0;
        for (size_t i = 0; i < h_gen.size(); ++i) if (h_gen[i] != h_fast[i]) ++fast_bad;
        std::snprintf(label, sizeof(label), "%d-bit: generic == existing fast path", K_BITS);
        check(fast_bad == 0, label);
        if (fast_bad) std::printf("         fast mismatches=%d/%zu\n", fast_bad, h_gen.size());
    }

    cudaFree(d_tiles); cudaFree(d_gen); cudaFree(d_ref); cudaFree(d_fast);
}

} // namespace

int main() {
    std::printf("EXL3 k-bit trellis decode parity\n");
    run_bits<3>();
    run_bits<4>();
    run_bits<5>();
    run_bits<6>();
    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
