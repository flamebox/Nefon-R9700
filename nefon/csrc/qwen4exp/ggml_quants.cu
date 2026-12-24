#include "ggml_quants.cuh"
#include "ggml_iq_tables.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace hf {
namespace ggml_q {

namespace {

// Portable IEEE-754 fp16 -> fp32 conversion for host & device
__host__ __device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half2float(*reinterpret_cast<const __half*>(&h));
#else
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
#endif
}

__host__ __device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
#else
    uint32_t u = uint32_t(b) << 16;
    float out;
    std::memcpy(&out, &u, sizeof(float));
    return out;
#endif
}

__host__ __device__ __forceinline__ uint16_t load_u16(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__x86_64__)
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
#else
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
#endif
}

__host__ __device__ __forceinline__ uint32_t load_u32(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__x86_64__)
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
#else
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
#endif
}

__host__ __device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

__host__ __device__ __forceinline__ uint32_t ksigns_parity(uint32_t x7) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return x7 | ((uint32_t(__popc(x7)) & 1u) << 7);
#else
    return x7 | ((uint32_t(__builtin_popcount(x7)) & 1u) << 7);
#endif
}

// ============================================================================
// Unified Bit-Exact 32-Element Group Dequantizer (Host + Device)
// Every supported GGML type divides cleanly into 32-element groups g32 = 0..K/32-1.
// ============================================================================
template <uint32_t TYPE>
__host__ __device__ __forceinline__ void dequant_group32(const uint8_t* __restrict__ row, int g32, float out[32]) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const auto* tbl_iq4nl  = d_kvalues_iq4nl;
    const auto* tbl_iq2xxs = d_iq2xxs_grid;
    const auto* tbl_iq2xs  = d_iq2xs_grid;
    const auto* tbl_iq2s   = d_iq2s_grid;
    const auto* tbl_iq3xxs = d_iq3xxs_grid;
    const auto* tbl_iq3s   = d_iq3s_grid;
#else
    const auto* tbl_iq4nl  = h_kvalues_iq4nl;
    const auto* tbl_iq2xxs = h_iq2xxs_grid;
    const auto* tbl_iq2xs  = h_iq2xs_grid;
    const auto* tbl_iq2s   = h_iq2s_grid;
    const auto* tbl_iq3xxs = h_iq3xxs_grid;
    const auto* tbl_iq3s   = h_iq3s_grid;
#endif

    if constexpr (TYPE == uint32_t(GgmlType::F32)) {
        const float* p = reinterpret_cast<const float*>(row) + size_t(g32) * 32;
        #pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = p[j];
    } else if constexpr (TYPE == uint32_t(GgmlType::F16)) {
        const uint8_t* p = row + size_t(g32) * 64;
        #pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = fp16_bits_to_f32(load_u16(p + j * 2));
    } else if constexpr (TYPE == uint32_t(GgmlType::BF16)) {
        const uint8_t* p = row + size_t(g32) * 64;
        #pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = bf16_bits_to_f32(load_u16(p + j * 2));
    } else if constexpr (TYPE == uint32_t(GgmlType::Q4_0)) {
        const uint8_t* b = row + size_t(g32) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint8_t* qs = b + 2;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j]      = float(int(qs[j] & 0x0Fu) - 8) * d;
            out[j + 16] = float(int(qs[j] >> 4)    - 8) * d;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q5_0)) {
        const uint8_t* b = row + size_t(g32) * 22;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint32_t qh = load_u32(b + 2);
        const uint8_t* qs = b + 6;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int xh0 = int(((qh >> j) << 4) & 0x10u);
            const int xh1 = int((qh >> (j + 12)) & 0x10u);
            out[j]      = float((int(qs[j] & 0x0Fu) | xh0) - 16) * d;
            out[j + 16] = float((int(qs[j] >> 4)    | xh1) - 16) * d;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q8_0)) {
        const uint8_t* b = row + size_t(g32) * 34;
        const float d = fp16_bits_to_f32(load_u16(b));
        const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2);
        #pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = float(qs[j]) * d;
    } else if constexpr (TYPE == uint32_t(GgmlType::Q2_0)) {
        // 64 elems per 18-byte block: fp16 d + 16B sequential 2-bit quants, val = (q - 1) * d
        const uint8_t* b = row + size_t(g32 >> 1) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const int e0 = (g32 & 1) * 32;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int e = e0 + j;
            const int q = (b[2 + (e >> 2)] >> ((e & 3) * 2)) & 3;
            out[j] = float(q - 1) * d;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ4_NL)) {
        const uint8_t* b = row + size_t(g32) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint8_t* qs = b + 2;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j]      = d * float(tbl_iq4nl[qs[j] & 0x0Fu]);
            out[j + 16] = d * float(tbl_iq4nl[qs[j] >> 4]);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 144;
        const float d    = fp16_bits_to_f32(load_u16(b + 0));
        const float dmin = fp16_bits_to_f32(load_u16(b + 2));
        uint8_t sc, m;
        get_scale_min_k4(ib, b + 4, sc, m);
        const float ds = d * float(sc);
        const float dm = dmin * float(m);
        const uint8_t* ql = b + 16 + (ib >> 1) * 32;
        if ((ib & 1) == 0) {
            #pragma unroll
            for (int l = 0; l < 32; ++l) out[l] = ds * float(ql[l] & 0x0Fu) - dm;
        } else {
            #pragma unroll
            for (int l = 0; l < 32; ++l) out[l] = ds * float(ql[l] >> 4) - dm;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q5_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 176;
        const float d    = fp16_bits_to_f32(load_u16(b + 0));
        const float dmin = fp16_bits_to_f32(load_u16(b + 2));
        uint8_t sc, m;
        get_scale_min_k4(ib, b + 4, sc, m);
        const float ds = d * float(sc);
        const float dm = dmin * float(m);
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48 + (ib >> 1) * 32;
        const uint8_t u = uint8_t(1u << ib);
        if ((ib & 1) == 0) {
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                out[l] = ds * float(int(ql[l] & 0x0Fu) + ((qh[l] & u) ? 16 : 0)) - dm;
            }
        } else {
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                out[l] = ds * float(int(ql[l] >> 4) + ((qh[l] & u) ? 16 : 0)) - dm;
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q6_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const int half128 = ib >> 2;
        const int qtr = ib & 3;
        const uint8_t* b = row + size_t(sb) * 210;
        const uint8_t* ql = b + half128 * 64;
        const uint8_t* qh = b + 128 + half128 * 32;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(b + 192) + half128 * 8;
        const float d = fp16_bits_to_f32(load_u16(b + 208));
        const int ql_off = (qtr & 1) * 32;
        const int ql_shr = (qtr >= 2) ? 4 : 0;
        const int qh_shr = qtr * 2;
        const int sc_off = qtr * 2;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int is = l >> 4;
            const int q = int(((ql[ql_off + l] >> ql_shr) & 0x0Fu) | (((qh[l] >> qh_shr) & 3u) << 4)) - 32;
            out[l] = d * float(sc[sc_off + is]) * float(q);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ4_XS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 136;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint16_t scales_h = load_u16(b + 2);
        const uint8_t* scales_l = b + 4;
        const int ls = int((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                       int(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * float(ls - 32);
        const uint8_t* qs = b + 8 + ib * 16;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j]      = dl * float(tbl_iq4nl[qs[j] & 0x0Fu]);
            out[j + 16] = dl * float(tbl_iq4nl[qs[j] >> 4]);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ3_XXS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 98;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs = b + 2 + ib * 8;
        const uint32_t aux32 = load_u32(b + 66 + ib * 4);
        const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t signs = ksigns_parity((aux32 >> (7 * l)) & 127u);
            const uint32_t g1 = tbl_iq3xxs[qs[2 * l + 0]];
            const uint32_t g2 = tbl_iq3xxs[qs[2 * l + 1]];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v1 = float((g1 >> (8 * j)) & 0xFFu);
                const float v2 = float((g2 >> (8 * j)) & 0xFFu);
                out[l * 8 + j + 0] = db * v1 * ((signs & (1u << (j + 0))) ? -1.0f : 1.0f);
                out[l * 8 + j + 4] = db * v2 * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ3_S)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 110;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs    = b + 2 + ib * 8;
        const uint8_t  qh_b  = b[66 + ib];
        const uint8_t* signs = b + 74 + ib * 4;
        const uint8_t  sc_b  = b[106 + (ib >> 1)];
        const int sc4 = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0Fu);
        const float db = d * float(1 + 2 * sc4);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx1 = uint32_t(qs[2 * l + 0]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 256u);
            const uint32_t idx2 = uint32_t(qs[2 * l + 1]) | ((uint32_t(qh_b) << (7 - 2 * l)) & 256u);
            const uint32_t g1 = tbl_iq3s[idx1];
            const uint32_t g2 = tbl_iq3s[idx2];
            const uint8_t sg = signs[l];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v1 = float((g1 >> (8 * j)) & 0xFFu);
                const float v2 = float((g2 >> (8 * j)) & 0xFFu);
                out[l * 8 + j + 0] = db * v1 * ((sg & (1u << (j + 0))) ? -1.0f : 1.0f);
                out[l * 8 + j + 4] = db * v2 * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XXS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 66;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint32_t aux0 = load_u32(b + 2 + ib * 8);
        const uint32_t aux1 = load_u32(b + 2 + ib * 8 + 4);
        const float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (aux0 >> (8 * l)) & 0xFFu;
            const uint32_t signs = ksigns_parity((aux1 >> (7 * l)) & 127u);
            const uint64_t g = tbl_iq2xxs[idx];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = float((g >> (8 * j)) & 0xFFu);
                out[l * 8 + j] = db * v * ((signs & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 74;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t sc_b = b[66 + ib];
        const float db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float db = (l < 2) ? db0 : db1;
            const uint16_t q16 = load_u16(b + 2 + (4 * ib + l) * 2);
            const uint64_t g = tbl_iq2xs[q16 & 511u];
            const uint32_t signs = ksigns_parity(uint32_t(q16 >> 9));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = float((g >> (8 * j)) & 0xFFu);
                out[l * 8 + j] = db * v * ((signs & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_S)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 82;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs    = b + 2 + ib * 4;
        const uint8_t* signs = b + 34 + ib * 4;
        const uint8_t  qh_b  = b[66 + ib];
        const uint8_t  sc_b  = b[74 + ib];
        const float db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float db = (l < 2) ? db0 : db1;
            const uint32_t idx = uint32_t(qs[l]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 0x300u);
            const uint64_t g = tbl_iq2s[idx];
            const uint8_t sg = signs[l];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = float((g >> (8 * j)) & 0xFFu);
                out[l * 8 + j] = db * v * ((sg & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q2_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 84;
        const uint8_t* scales = b + 0;
        const uint8_t* qs = b + 16 + (ib >> 2) * 32 + ((ib & 1) ? 16 : 0);
        const int shift = ((ib & 3) >> 1) * 4;
        // Q2_K layout: 2 halves of 128 elems, each 128 = 4 groups of 32 (shift 0,2,4,6 across 32 bytes)
        const int half128 = ib >> 2;
        const int sub = ib & 3; // 0..3 -> shift = 0,2,4,6
        const uint8_t* qptr = b + 16 + half128 * 32;
        const float d    = fp16_bits_to_f32(load_u16(b + 80));
        const float dmin = fp16_bits_to_f32(load_u16(b + 82));
        const uint8_t sc0 = scales[half128 * 8 + sub * 2 + 0];
        const uint8_t sc1 = scales[half128 * 8 + sub * 2 + 1];
        const float dl0 = d * float(sc0 & 0x0Fu), ml0 = dmin * float(sc0 >> 4);
        const float dl1 = d * float(sc1 & 0x0Fu), ml1 = dmin * float(sc1 >> 4);
        const int sh = sub * 2;
        (void)qs; (void)shift;
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            out[l]      = dl0 * float((qptr[l]      >> sh) & 3u) - ml0;
            out[l + 16] = dl1 * float((qptr[l + 16] >> sh) & 3u) - ml1;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q3_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 110;
        const uint8_t* hmask = b + 0;
        const uint8_t* qs    = b + 32;
        const uint8_t* sc_p  = b + 96;
        const float d_all = fp16_bits_to_f32(load_u16(b + 108));
        // Unpack 16 6-bit scales
        uint32_t aux[4];
        aux[0] = load_u32(sc_p + 0);
        aux[1] = load_u32(sc_p + 4);
        aux[2] = load_u32(sc_p + 8);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
        aux[3] = ((aux[1] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);
        aux[0] = (aux[0] & 0x0F0F0F0Fu) | (((tmp >> 0) & 0x03030303u) << 4);
        aux[1] = (aux[1] & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
        const int8_t* scales = reinterpret_cast<const int8_t*>(aux);

        const int half128 = ib >> 2;
        const int sub = ib & 3;
        const uint8_t* qptr = qs + half128 * 32;
        const int sh = sub * 2;
        const uint8_t m = uint8_t(1u << ib);
        const float dl0 = d_all * float(int(scales[ib * 2 + 0]) - 32);
        const float dl1 = d_all * float(int(scales[ib * 2 + 1]) - 32);
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            const int q0 = int((qptr[l]      >> sh) & 3u) - ((hmask[l]      & m) ? 0 : 4);
            const int q1 = int((qptr[l + 16] >> sh) & 3u) - ((hmask[l + 16] & m) ? 0 : 4);
            out[l]      = dl0 * float(q0);
            out[l + 16] = dl1 * float(q1);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = 0.0f;
    }
}

__host__ __device__ __forceinline__ float4 load_f4(const float* p) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return *reinterpret_cast<const float4*>(p);
#else
    return float4{p[0], p[1], p[2], p[3]};
#endif
}

__host__ __device__ __forceinline__ float dot4_u32_signed(uint32_t g, uint32_t signs, float4 x) {
    const float v0 = float(g & 0xFFu);
    const float v1 = float((g >> 8) & 0xFFu);
    const float v2 = float((g >> 16) & 0xFFu);
    const float v3 = float(g >> 24);
    const float x0 = (signs & 1u) ? -x.x : x.x;
    const float x1 = (signs & 2u) ? -x.y : x.y;
    const float x2 = (signs & 4u) ? -x.z : x.z;
    const float x3 = (signs & 8u) ? -x.w : x.w;
    return fmaf(v0, x0, fmaf(v1, x1, fmaf(v2, x2, v3 * x3)));
}

// Direct-register, float4-vectorized 32-element quantized dot product.
// Eliminates the float w[32] local array (cuts VGPRs from 97-142 down to <= 48-64 for 2-4x occupancy!)
// and factors out block scales once per group/subgroup instead of 32x per element.
template <uint32_t TYPE>
__host__ __device__ __forceinline__ float dot_group32(const uint8_t* __restrict__ row, int g32, const float* __restrict__ x32) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const auto* tbl_iq4nl  = d_kvalues_iq4nl;
    const auto* tbl_iq2xxs = d_iq2xxs_grid;
    const auto* tbl_iq2xs  = d_iq2xs_grid;
    const auto* tbl_iq2s   = d_iq2s_grid;
    const auto* tbl_iq3xxs = d_iq3xxs_grid;
    const auto* tbl_iq3s   = d_iq3s_grid;
#else
    const auto* tbl_iq4nl  = h_kvalues_iq4nl;
    const auto* tbl_iq2xxs = h_iq2xxs_grid;
    const auto* tbl_iq2xs  = h_iq2xs_grid;
    const auto* tbl_iq2s   = h_iq2s_grid;
    const auto* tbl_iq3xxs = h_iq3xxs_grid;
    const auto* tbl_iq3s   = h_iq3s_grid;
#endif

    if constexpr (TYPE == uint32_t(GgmlType::Q2_0)) {
        const uint8_t* b = row + size_t(g32 >> 1) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint8_t* qs = b + 2 + ((g32 & 1) ? 8 : 0);
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint8_t q = qs[k];
            const float4 x = load_f4(x32 + k * 4);
            acc = fmaf(float(int(q & 3u) - 1), x.x,
                  fmaf(float(int((q >> 2) & 3u) - 1), x.y,
                  fmaf(float(int((q >> 4) & 3u) - 1), x.z,
                  fmaf(float(int(q >> 6) - 1), x.w, acc))));
        }
        return d * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ4_NL)) {
        const uint8_t* b = row + size_t(g32) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint8_t* qs = b + 2;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint8_t q0 = qs[4 * k + 0], q1 = qs[4 * k + 1];
            const uint8_t q2 = qs[4 * k + 2], q3 = qs[4 * k + 3];
            const float4 xlo = load_f4(x32 + k * 4);
            const float4 xhi = load_f4(x32 + 16 + k * 4);
            acc = fmaf(float(tbl_iq4nl[q0 & 0x0Fu]), xlo.x,
                  fmaf(float(tbl_iq4nl[q1 & 0x0Fu]), xlo.y,
                  fmaf(float(tbl_iq4nl[q2 & 0x0Fu]), xlo.z,
                  fmaf(float(tbl_iq4nl[q3 & 0x0Fu]), xlo.w,
                  fmaf(float(tbl_iq4nl[q0 >> 4]), xhi.x,
                  fmaf(float(tbl_iq4nl[q1 >> 4]), xhi.y,
                  fmaf(float(tbl_iq4nl[q2 >> 4]), xhi.z,
                  fmaf(float(tbl_iq4nl[q3 >> 4]), xhi.w, acc))))))));
        }
        return d * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ4_XS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 136;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint16_t scales_h = load_u16(b + 2);
        const uint8_t* scales_l = b + 4;
        const int ls = int((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                       int(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * float(ls - 32);
        const uint8_t* qs = b + 8 + ib * 16;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q4 = load_u32(qs + 4 * k);
            const uint32_t q0 = q4 & 0xFFu, q1 = (q4 >> 8) & 0xFFu;
            const uint32_t q2 = (q4 >> 16) & 0xFFu, q3 = q4 >> 24;
            const float4 xlo = load_f4(x32 + k * 4);
            const float4 xhi = load_f4(x32 + 16 + k * 4);
            acc = fmaf(float(tbl_iq4nl[q0 & 0x0Fu]), xlo.x,
                  fmaf(float(tbl_iq4nl[q1 & 0x0Fu]), xlo.y,
                  fmaf(float(tbl_iq4nl[q2 & 0x0Fu]), xlo.z,
                  fmaf(float(tbl_iq4nl[q3 & 0x0Fu]), xlo.w,
                  fmaf(float(tbl_iq4nl[q0 >> 4]), xhi.x,
                  fmaf(float(tbl_iq4nl[q1 >> 4]), xhi.y,
                  fmaf(float(tbl_iq4nl[q2 >> 4]), xhi.z,
                  fmaf(float(tbl_iq4nl[q3 >> 4]), xhi.w, acc))))))));
        }
        return dl * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XXS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 66;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint32_t aux0 = load_u32(b + 2 + ib * 8);
        const uint32_t aux1 = load_u32(b + 2 + ib * 8 + 4);
        const float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (aux0 >> (8 * l)) & 0xFFu;
            const uint32_t sg = ksigns_parity((aux1 >> (7 * l)) & 127u);
            const uint64_t g = tbl_iq2xxs[idx];
            acc += dot4_u32_signed(uint32_t(g), sg, load_f4(x32 + l * 8));
            acc += dot4_u32_signed(uint32_t(g >> 32), sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        return db * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 74;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t sc_b = b[66 + ib];
        const float db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint16_t q16 = load_u16(b + 2 + (4 * ib + l) * 2);
            const uint64_t g = tbl_iq2xs[q16 & 511u];
            const uint32_t sg = ksigns_parity(uint32_t(q16 >> 9));
            acc0 += dot4_u32_signed(uint32_t(g), sg, load_f4(x32 + l * 8));
            acc0 += dot4_u32_signed(uint32_t(g >> 32), sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        #pragma unroll
        for (int l = 2; l < 4; ++l) {
            const uint16_t q16 = load_u16(b + 2 + (4 * ib + l) * 2);
            const uint64_t g = tbl_iq2xs[q16 & 511u];
            const uint32_t sg = ksigns_parity(uint32_t(q16 >> 9));
            acc1 += dot4_u32_signed(uint32_t(g), sg, load_f4(x32 + l * 8));
            acc1 += dot4_u32_signed(uint32_t(g >> 32), sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        return fmaf(db0, acc0, db1 * acc1);
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_S)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 82;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs    = b + 2 + ib * 4;
        const uint8_t* signs = b + 34 + ib * 4;
        const uint8_t  qh_b  = b[66 + ib];
        const uint8_t  sc_b  = b[74 + ib];
        const float db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint32_t idx = uint32_t(qs[l]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 0x300u);
            const uint64_t g = tbl_iq2s[idx];
            const uint32_t sg = signs[l];
            acc0 += dot4_u32_signed(uint32_t(g), sg, load_f4(x32 + l * 8));
            acc0 += dot4_u32_signed(uint32_t(g >> 32), sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        #pragma unroll
        for (int l = 2; l < 4; ++l) {
            const uint32_t idx = uint32_t(qs[l]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 0x300u);
            const uint64_t g = tbl_iq2s[idx];
            const uint32_t sg = signs[l];
            acc1 += dot4_u32_signed(uint32_t(g), sg, load_f4(x32 + l * 8));
            acc1 += dot4_u32_signed(uint32_t(g >> 32), sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        return fmaf(db0, acc0, db1 * acc1);
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ3_XXS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 98;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs = b + 2 + ib * 8;
        const uint32_t aux32 = load_u32(b + 66 + ib * 4);
        const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = ksigns_parity((aux32 >> (7 * l)) & 127u);
            const uint32_t g1 = tbl_iq3xxs[qs[2 * l + 0]];
            const uint32_t g2 = tbl_iq3xxs[qs[2 * l + 1]];
            acc += dot4_u32_signed(g1, sg, load_f4(x32 + l * 8));
            acc += dot4_u32_signed(g2, sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        return db * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ3_S)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 110;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs    = b + 2 + ib * 8;
        const uint8_t  qh_b  = b[66 + ib];
        const uint8_t* signs = b + 74 + ib * 4;
        const uint8_t  sc_b  = b[106 + (ib >> 1)];
        const int sc4 = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0Fu);
        const float db = d * float(1 + 2 * sc4);
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx1 = uint32_t(qs[2 * l + 0]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 256u);
            const uint32_t idx2 = uint32_t(qs[2 * l + 1]) | ((uint32_t(qh_b) << (7 - 2 * l)) & 256u);
            const uint32_t g1 = tbl_iq3s[idx1];
            const uint32_t g2 = tbl_iq3s[idx2];
            const uint32_t sg = signs[l];
            acc += dot4_u32_signed(g1, sg, load_f4(x32 + l * 8));
            acc += dot4_u32_signed(g2, sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        return db * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 144;
        const float d    = fp16_bits_to_f32(load_u16(b + 0));
        const float dmin = fp16_bits_to_f32(load_u16(b + 2));
        uint8_t sc, m;
        get_scale_min_k4(ib, b + 4, sc, m);
        const float ds = d * float(sc);
        const float dm = dmin * float(m);
        const uint8_t* ql = b + 16 + (ib >> 1) * 32;
        float sum_q = 0.0f, sum_x = 0.0f;
        const int shift = (ib & 1) ? 4 : 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q4 = load_u32(ql + 4 * k) >> shift;
            const float4 x = load_f4(x32 + k * 4);
            sum_q = fmaf(float(q4 & 0x0Fu), x.x,
                    fmaf(float((q4 >> 8) & 0x0Fu), x.y,
                    fmaf(float((q4 >> 16) & 0x0Fu), x.z,
                    fmaf(float((q4 >> 24) & 0x0Fu), x.w, sum_q))));
            sum_x += (x.x + x.y) + (x.z + x.w);
        }
        return fmaf(ds, sum_q, -dm * sum_x);
    } else if constexpr (TYPE == uint32_t(GgmlType::Q5_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 176;
        const float d    = fp16_bits_to_f32(load_u16(b + 0));
        const float dmin = fp16_bits_to_f32(load_u16(b + 2));
        uint8_t sc, m;
        get_scale_min_k4(ib, b + 4, sc, m);
        const float ds = d * float(sc);
        const float dm = dmin * float(m);
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48 + (ib >> 1) * 32;
        const uint32_t u = uint32_t(1u << ib);
        float sum_q = 0.0f, sum_x = 0.0f;
        if ((ib & 1) == 0) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float4 x = load_f4(x32 + k * 4);
                const uint32_t ql4 = load_u32(ql + 4 * k);
                const uint32_t qh4 = load_u32(qh + 4 * k);
                sum_q = fmaf(float(int(ql4 & 0x0Fu) + ((qh4 & u) ? 16 : 0)), x.x,
                        fmaf(float(int((ql4 >> 8) & 0x0Fu) + (((qh4 >> 8) & u) ? 16 : 0)), x.y,
                        fmaf(float(int((ql4 >> 16) & 0x0Fu) + (((qh4 >> 16) & u) ? 16 : 0)), x.z,
                        fmaf(float(int((ql4 >> 24) & 0x0Fu) + (((qh4 >> 24) & u) ? 16 : 0)), x.w, sum_q))));
                sum_x += (x.x + x.y) + (x.z + x.w);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float4 x = load_f4(x32 + k * 4);
                const uint32_t ql4 = load_u32(ql + 4 * k);
                const uint32_t qh4 = load_u32(qh + 4 * k);
                sum_q = fmaf(float(int((ql4 >> 4) & 0x0Fu) + ((qh4 & u) ? 16 : 0)), x.x,
                        fmaf(float(int((ql4 >> 12) & 0x0Fu) + (((qh4 >> 8) & u) ? 16 : 0)), x.y,
                        fmaf(float(int((ql4 >> 20) & 0x0Fu) + (((qh4 >> 16) & u) ? 16 : 0)), x.z,
                        fmaf(float(int(ql4 >> 28) + (((qh4 >> 24) & u) ? 16 : 0)), x.w, sum_q))));
                sum_x += (x.x + x.y) + (x.z + x.w);
            }
        }
        return fmaf(ds, sum_q, -dm * sum_x);
    } else if constexpr (TYPE == uint32_t(GgmlType::Q6_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const int half128 = ib >> 2;
        const int qtr = ib & 3;
        const uint8_t* b = row + size_t(sb) * 210;
        const uint8_t* ql = b + half128 * 64 + (qtr & 1) * 32;
        const uint8_t* qh = b + 128 + half128 * 32;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(b + 192) + half128 * 8;
        const float d = fp16_bits_to_f32(load_u16(b + 208));
        const int ql_shr = (qtr >= 2) ? 4 : 0;
        const int qh_shr = qtr * 2;
        const int sc_off = qtr * 2;
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 x = load_f4(x32 + k * 4);
            const int l0 = 4 * k;
            const int q0 = int(((ql[l0+0] >> ql_shr) & 0x0Fu) | (((qh[l0+0] >> qh_shr) & 3u) << 4)) - 32;
            const int q1 = int(((ql[l0+1] >> ql_shr) & 0x0Fu) | (((qh[l0+1] >> qh_shr) & 3u) << 4)) - 32;
            const int q2 = int(((ql[l0+2] >> ql_shr) & 0x0Fu) | (((qh[l0+2] >> qh_shr) & 3u) << 4)) - 32;
            const int q3 = int(((ql[l0+3] >> ql_shr) & 0x0Fu) | (((qh[l0+3] >> qh_shr) & 3u) << 4)) - 32;
            s0 = fmaf(float(q0), x.x, fmaf(float(q1), x.y, fmaf(float(q2), x.z, fmaf(float(q3), x.w, s0))));
        }
        #pragma unroll
        for (int k = 4; k < 8; ++k) {
            const float4 x = load_f4(x32 + k * 4);
            const int l0 = 4 * k;
            const int q0 = int(((ql[l0+0] >> ql_shr) & 0x0Fu) | (((qh[l0+0] >> qh_shr) & 3u) << 4)) - 32;
            const int q1 = int(((ql[l0+1] >> ql_shr) & 0x0Fu) | (((qh[l0+1] >> qh_shr) & 3u) << 4)) - 32;
            const int q2 = int(((ql[l0+2] >> ql_shr) & 0x0Fu) | (((qh[l0+2] >> qh_shr) & 3u) << 4)) - 32;
            const int q3 = int(((ql[l0+3] >> ql_shr) & 0x0Fu) | (((qh[l0+3] >> qh_shr) & 3u) << 4)) - 32;
            s1 = fmaf(float(q0), x.x, fmaf(float(q1), x.y, fmaf(float(q2), x.z, fmaf(float(q3), x.w, s1))));
        }
        return d * fmaf(float(sc[sc_off]), s0, float(sc[sc_off + 1]) * s1);
    } else if constexpr (TYPE == uint32_t(GgmlType::Q8_0)) {
        const uint8_t* b = row + size_t(g32) * 34;
        const float d = fp16_bits_to_f32(load_u16(b));
        const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2);
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 x = load_f4(x32 + k * 4);
            acc = fmaf(float(qs[4*k+0]), x.x,
                  fmaf(float(qs[4*k+1]), x.y,
                  fmaf(float(qs[4*k+2]), x.z,
                  fmaf(float(qs[4*k+3]), x.w, acc))));
        }
        return d * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::Q4_0)) {
        const uint8_t* b = row + size_t(g32) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint8_t* qs = b + 2;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint8_t q0 = qs[4*k+0], q1 = qs[4*k+1], q2 = qs[4*k+2], q3 = qs[4*k+3];
            const float4 xlo = load_f4(x32 + k * 4);
            const float4 xhi = load_f4(x32 + 16 + k * 4);
            acc = fmaf(float(int(q0 & 0x0Fu) - 8), xlo.x,
                  fmaf(float(int(q1 & 0x0Fu) - 8), xlo.y,
                  fmaf(float(int(q2 & 0x0Fu) - 8), xlo.z,
                  fmaf(float(int(q3 & 0x0Fu) - 8), xlo.w,
                  fmaf(float(int(q0 >> 4) - 8), xhi.x,
                  fmaf(float(int(q1 >> 4) - 8), xhi.y,
                  fmaf(float(int(q2 >> 4) - 8), xhi.z,
                  fmaf(float(int(q3 >> 4) - 8), xhi.w, acc))))))));
        }
        return d * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::Q5_0)) {
        const uint8_t* b = row + size_t(g32) * 22;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint32_t qh = load_u32(b + 2);
        const uint8_t* qs = b + 6;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 xlo = load_f4(x32 + k * 4);
            const float4 xhi = load_f4(x32 + 16 + k * 4);
            const int j0 = 4 * k;
            const int a0 = (int(qs[j0+0] & 0x0Fu) | int(((qh >> (j0+0)) << 4) & 0x10u)) - 16;
            const int a1 = (int(qs[j0+1] & 0x0Fu) | int(((qh >> (j0+1)) << 4) & 0x10u)) - 16;
            const int a2 = (int(qs[j0+2] & 0x0Fu) | int(((qh >> (j0+2)) << 4) & 0x10u)) - 16;
            const int a3 = (int(qs[j0+3] & 0x0Fu) | int(((qh >> (j0+3)) << 4) & 0x10u)) - 16;
            const int b0 = (int(qs[j0+0] >> 4)    | int((qh >> (j0+12)) & 0x10u)) - 16;
            const int b1 = (int(qs[j0+1] >> 4)    | int((qh >> (j0+13)) & 0x10u)) - 16;
            const int b2 = (int(qs[j0+2] >> 4)    | int((qh >> (j0+14)) & 0x10u)) - 16;
            const int b3 = (int(qs[j0+3] >> 4)    | int((qh >> (j0+15)) & 0x10u)) - 16;
            acc = fmaf(float(a0), xlo.x, fmaf(float(a1), xlo.y, fmaf(float(a2), xlo.z, fmaf(float(a3), xlo.w,
                  fmaf(float(b0), xhi.x, fmaf(float(b1), xhi.y, fmaf(float(b2), xhi.z, fmaf(float(b3), xhi.w, acc))))))));
        }
        return d * acc;
    } else {
        float w[32];
        dequant_group32<TYPE>(row, g32, w);
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 x = load_f4(x32 + k * 4);
            acc = fmaf(w[4*k+0], x.x, fmaf(w[4*k+1], x.y, fmaf(w[4*k+2], x.z, fmaf(w[4*k+3], x.w, acc))));
        }
        return acc;
    }
}

// ============================================================================
// Runtime Type Dispatch Macro (covers all 19 GGML quant types cleanly)
// ============================================================================
#define DISPATCH_GGML_TYPE(TYPE_VAR, FN, ...)                                    \
    do {                                                                         \
        switch (TYPE_VAR) {                                                      \
            case uint32_t(GgmlType::F32):     FN<uint32_t(GgmlType::F32)>(__VA_ARGS__); break;     \
            case uint32_t(GgmlType::F16):     FN<uint32_t(GgmlType::F16)>(__VA_ARGS__); break;     \
            case uint32_t(GgmlType::BF16):    FN<uint32_t(GgmlType::BF16)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q4_0):    FN<uint32_t(GgmlType::Q4_0)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q5_0):    FN<uint32_t(GgmlType::Q5_0)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q8_0):    FN<uint32_t(GgmlType::Q8_0)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q2_0):    FN<uint32_t(GgmlType::Q2_0)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q2_K):    FN<uint32_t(GgmlType::Q2_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q3_K):    FN<uint32_t(GgmlType::Q3_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q4_K):    FN<uint32_t(GgmlType::Q4_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q5_K):    FN<uint32_t(GgmlType::Q5_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q6_K):    FN<uint32_t(GgmlType::Q6_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::IQ4_NL):  FN<uint32_t(GgmlType::IQ4_NL)>(__VA_ARGS__); break;  \
            case uint32_t(GgmlType::IQ4_XS):  FN<uint32_t(GgmlType::IQ4_XS)>(__VA_ARGS__); break;  \
            case uint32_t(GgmlType::IQ3_XXS): FN<uint32_t(GgmlType::IQ3_XXS)>(__VA_ARGS__); break; \
            case uint32_t(GgmlType::IQ3_S):   FN<uint32_t(GgmlType::IQ3_S)>(__VA_ARGS__); break;   \
            case uint32_t(GgmlType::IQ2_XXS): FN<uint32_t(GgmlType::IQ2_XXS)>(__VA_ARGS__); break; \
            case uint32_t(GgmlType::IQ2_XS):  FN<uint32_t(GgmlType::IQ2_XS)>(__VA_ARGS__); break;  \
            case uint32_t(GgmlType::IQ2_S):   FN<uint32_t(GgmlType::IQ2_S)>(__VA_ARGS__); break;   \
            default:                                                             \
                throw std::runtime_error("ggml_q: unsupported GGML type " + std::to_string(TYPE_VAR)); \
        }                                                                        \
    } while (0)

template <uint32_t TYPE>
void dequant_row_cpu_impl(const void* src, float* dst, int K) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    const int ng = K / 32;
    for (int g = 0; g < ng; ++g) {
        dequant_group32<TYPE>(p, g, dst + g * 32);
    }
}

template <uint32_t TYPE>
void vec_dot_cpu_impl(const void* w_row, const float* x, int K, float* out) {
    const uint8_t* p = static_cast<const uint8_t*>(w_row);
    const int ng = K / 32;
    float sum = 0.0f;
    for (int g = 0; g < ng; ++g) {
        sum += dot_group32<TYPE>(p, g, x + g * 32);
    }
    *out = sum;
}

template <uint32_t TYPE>
void gemv_rows_cpu_impl(const void* W, const float* x, float* y, int r0, int r1, int K) {
    const uint8_t* base = static_cast<const uint8_t*>(W);
    const size_t rb = row_bytes(TYPE, K);
    const int ng = K / 32;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p = base + size_t(r) * rb;
        float sum = 0.0f;
        for (int g = 0; g < ng; ++g) sum += dot_group32<TYPE>(p, g, x + g * 32);
        y[r] = sum;
    }
}

template <uint32_t TYPE>
void moe_down_accum_rows_cpu_impl(
    const void* const* down_ptrs, const float* weights, const float* inter_all,
    int num_experts, float* y_out, int d0, int d1, int FF)
{
    const size_t rb = row_bytes(TYPE, FF);
    const int ng = FF / 32;
    for (int d = d0; d < d1; ++d) {
        float acc = 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            const uint8_t* p = static_cast<const uint8_t*>(down_ptrs[e]) + size_t(d) * rb;
            const float* inter = inter_all + size_t(e) * size_t(FF);
            float sum = 0.0f;
            for (int g = 0; g < ng; ++g) sum += dot_group32<TYPE>(p, g, inter + g * 32);
            acc += weights[e] * sum;
        }
        y_out[d] = acc;
    }
}

// ============================================================================
// GPU Kernels
// ============================================================================

// M=1 GEMV: 128 threads (4 warps) per CTA, 1 warp = 1 output row (4 rows/CTA).
// Each lane processes strided 32-element groups g32 = lane, lane+32, ...
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_f32_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        const float val = acc * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_f32_warp_2row_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 8 + warp * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;

    const uint8_t* w0 = W + size_t(row0) * rbytes;
    const uint8_t* w1 = (row1 < N) ? (w0 + rbytes) : w0;
    const int ng = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        const float* xg = x + (g << 5);
        acc0 += dot_group32<TYPE>(w0, g, xg);
        acc1 += dot_group32<TYPE>(w1, g, xg);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        const float v0 = acc0 * scale;
        if (add_to_y) y[row0] += v0;
        else          y[row0]  = v0;
        if (row1 < N) {
            const float v1 = acc1 * scale;
            if (add_to_y) y[row1] += v1;
            else          y[row1]  = v1;
        }
    }
}

// Fast vectorized BF16 GEMV: 128-bit coalesced uint4 loads (8 BF16 weights + 2x float4 x per step)
// Accelerates HC down/up/inject (97x/tok), router (48x/tok), and GDN alpha/beta (72x/tok) by ~2.5x!
__global__ __launch_bounds__(128)
void ggml_gemv_bf16_vec8_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K,
    bool add_to_y, float scale)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(row) * size_t(K));
    const float4* x4   = reinterpret_cast<const float4*>(x);
    const int n8 = K >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = __ldg(w_row + i);
        const float4 xa = x4[i * 2 + 0];
        const float4 xb = x4[i * 2 + 1];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
              fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc))))))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        const float val = acc * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

// M=1 GEMV for K with (ng <= 20) or ((ng & 31) == 16) (e.g. K=640, K=2560):
// 16-lane half-warp per row (8 rows/128-thread CTA)
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_f32_halfwarp_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (row >= N) return;

    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (lane == 0) {
        const float val = acc * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_f32_halfwarp_2row_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row0 = blockIdx.x * 16 + hw * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;

    const uint8_t* w0 = W + size_t(row0) * rbytes;
    const uint8_t* w1 = (row1 < N) ? (w0 + rbytes) : w0;
    const int ng = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* xg = x + (g << 5);
        acc0 += dot_group32<TYPE>(w0, g, xg);
        acc1 += dot_group32<TYPE>(w1, g, xg);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        const float v0 = acc0 * scale;
        if (add_to_y) y[row0] += v0;
        else          y[row0]  = v0;
        if (row1 < N) {
            const float v1 = acc1 * scale;
            if (add_to_y) y[row1] += v1;
            else          y[row1]  = v1;
        }
    }
}

// Fast 4-warp Split-K BF16 GEMV (1 block per row) for small/medium N <= 512, K >= 2048
// Saturates all 48 WGPs on router (512x2560), gdn_alpha/beta (48x2560), shexp_gate_inp (1x2560)!
__global__ __launch_bounds__(128)
void ggml_gemv_bf16_vec8_splitk_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K,
    bool add_to_y, float scale)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(row) * size_t(K));
    const float4* x4   = reinterpret_cast<const float4*>(x);
    const int n8 = K >> 3;
    float acc = 0.0f;
    for (int i = tid; i < n8; i += 128) {
        const uint4 wv = __ldg(w_row + i);
        const float4 xa = x4[i * 2 + 0];
        const float4 xb = x4[i * 2 + 1];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
              fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc))))))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        const float val = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_pair_splitk_f32_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const float* __restrict__ x,
    float* __restrict__ y0,
    float* __restrict__ y1,
    int N, int K, size_t rbytes)
{
    const int row = blockIdx.x;
    const int which = blockIdx.y;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint8_t* w_row = ((which == 0) ? W0 : W1) + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc = 0.0f;
    for (int g = tid; g < ng; g += 128) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        const float val = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        if (which == 0) y0[row] = val;
        else            y1[row] = val;
    }
}

template <uint32_t TYPE, bool FUSE_SILU>
__global__ __launch_bounds__(128)
void ggml_gemv_pair_halfwarp_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const float* __restrict__ x,
    float* __restrict__ y0,
    float* __restrict__ y1,
    int N, int K, size_t rbytes)
{
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (row >= N) return;

    const uint8_t* w0_row = W0 + size_t(row) * rbytes;
    const uint8_t* w1_row = W1 + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* xg = x + (g << 5);
        acc0 += dot_group32<TYPE>(w0_row, g, xg);
        acc1 += dot_group32<TYPE>(w1_row, g, xg);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        if constexpr (FUSE_SILU) {
            y0[row] = (acc0 / (1.0f + __expf(-acc0))) * acc1;
        } else {
            y0[row] = acc0;
            y1[row] = acc1;
        }
    }
}

template <uint32_t TYPE, bool FUSE_SILU>
__global__ __launch_bounds__(128)
void ggml_gemv_pair_warp_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const float* __restrict__ x,
    float* __restrict__ y0,
    float* __restrict__ y1,
    int N, int K, size_t rbytes)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint8_t* w0_row = W0 + size_t(row) * rbytes;
    const uint8_t* w1_row = W1 + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        const float* xg = x + (g << 5);
        acc0 += dot_group32<TYPE>(w0_row, g, xg);
        acc1 += dot_group32<TYPE>(w1_row, g, xg);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        if constexpr (FUSE_SILU) {
            y0[row] = (acc0 / (1.0f + __expf(-acc0))) * acc1;
        } else {
            y0[row] = acc0;
            y1[row] = acc1;
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_splitk_f32_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc = 0.0f;
    for (int g = tid; g < ng; g += 128) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        const float val = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

// Fused LM-Head M=1 GEMV + CTA-level Argmax (16-lane half-warps, 8 rows/CTA, ZERO x-LDS overhead!):
// Reduces 248,320 rows -> 31,040 (max_val, max_idx) pairs without writing/reading full logits in VRAM!
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_argmax_halfwarp_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ block_max_val,
    int32_t* __restrict__ block_max_idx,
    int N, int K, size_t rbytes)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    const int ng   = K >> 5;

    float val = -3.402823466e+38f;
    const uint8_t* w_row = W + size_t(min(row, N - 1)) * rbytes;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (row < N) {
        val = acc;
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) {
        s_v[hw] = val;
        s_i[hw] = (row < N) ? row : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_v[0];
        int32_t bi = s_i[0];
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            if (s_v[j] > bv) { bv = s_v[j]; bi = s_i[j]; }
        }
        block_max_val[blockIdx.x] = bv;
        block_max_idx[blockIdx.x] = bi;
    }
}

__global__ __launch_bounds__(256)
void ggml_argmax_reduce_blocks_kernel(
    const float* __restrict__ vals,
    const int32_t* __restrict__ idxs,
    int32_t* __restrict__ out_argmax,
    int nblocks)
{
    const int tid = threadIdx.x;
    float bv = -3.402823466e+38f;
    int32_t bi = 0;
    for (int i = tid; i < nblocks; i += 256) {
        const float v = vals[i];
        if (v > bv) { bv = v; bi = idxs[i]; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((tid & 31) == 0) {
        sv[tid >> 5] = bv;
        si[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0];
        int32_t fi = si[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv) { fv = sv[w]; fi = si[w]; }
        }
        *out_argmax = fi;
    }
}

template <uint32_t TYPE>
void launch_gemv_impl(const void* W, const float* x, float* y, int N, int K,
                      cudaStream_t stream, bool add_to_y, float scale) {
    if constexpr (TYPE == uint32_t(GgmlType::BF16)) {
        if ((K & 7) == 0) {
            if (N <= 512 && K >= 1024) {
                ggml_gemv_bf16_vec8_splitk_kernel<<<N, 128, 0, stream>>>(
                    static_cast<const uint16_t*>(W), x, y, N, K, add_to_y, scale);
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return;
            }
            const int blocks = (N + 3) / 4;
            ggml_gemv_bf16_vec8_kernel<<<blocks, 128, 0, stream>>>(
                static_cast<const uint16_t*>(W), x, y, N, K, add_to_y, scale);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
    }
    const size_t rb = row_bytes(TYPE, K);
    const int ng = K >> 5;
    if (N <= 512 && ng >= 64) {
        ggml_gemv_splitk_f32_kernel<TYPE><<<N, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    // Use 16-lane half-warps when ng is not a multiple of 32 (e.g. K=640 ng=20, K=2560 ng=80 -> 5 exact iters, 0 idle lanes!)
    if ((ng <= 20) || ((ng & 31) == 16)) {
        if (N >= 4096 && (N & 15) == 0) {
            const int blocks = N / 16;
            ggml_gemv_f32_halfwarp_2row_kernel<TYPE><<<blocks, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
        const int blocks = (N + 7) / 8;
        ggml_gemv_f32_halfwarp_kernel<TYPE><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    if (N >= 4096 && (N & 7) == 0) {
        const int blocks = N / 8;
        ggml_gemv_f32_warp_2row_kernel<TYPE><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    const int blocks = (N + 3) / 4;
    ggml_gemv_f32_kernel<TYPE><<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_gemv_pair_impl(const void* W0, const void* W1, const float* x,
                           float* y0, float* y1, int N, int K, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, K);
    const int ng = K >> 5;
    if (N <= 512 && ng >= 64) {
        dim3 grid(N, 2);
        ggml_gemv_pair_splitk_f32_kernel<TYPE><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
            x, y0, y1, N, K, rb);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    if ((ng <= 20) || ((ng & 31) == 16)) {
        const int blocks = (N + 7) / 8;
        ggml_gemv_pair_halfwarp_kernel<TYPE, false><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
            x, y0, y1, N, K, rb);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    const int blocks = (N + 3) / 4;
    ggml_gemv_pair_warp_kernel<TYPE, false><<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W0), static_cast<const uint8_t*>(W1),
        x, y0, y1, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_gemv_argmax_impl(const void* W, const float* x, float* d_scratch, int32_t* d_argmax,
                             int N, int K, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, K);
    const int blocks = (N + 7) / 8;
    float* b_vals = d_scratch;
    int32_t* b_idxs = reinterpret_cast<int32_t*>(d_scratch + blocks);
    ggml_gemv_argmax_halfwarp_kernel<TYPE><<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W), x, b_vals, b_idxs, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    ggml_argmax_reduce_blocks_kernel<<<1, 256, 0, stream>>>(b_vals, b_idxs, d_argmax, blocks);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// GPU Dequantize W[N, K] -> BF16 [N, K]: 1 thread per 32-element group, vectorized 4x uint4 (128-bit) stores!
template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_dequant_bf16_kernel(
    const uint8_t* __restrict__ W,
    __nv_bfloat16* __restrict__ dst,
    int N, int K, size_t rbytes)
{
    const int ng = K >> 5;
    const size_t total_g = size_t(N) * size_t(ng);
    const size_t gid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total_g) return;
    const int row = int(gid / size_t(ng));
    const int g32 = int(gid - size_t(row) * size_t(ng));

    float vals[32];
    dequant_group32<TYPE>(W + size_t(row) * rbytes, g32, vals);
    uint4* out4 = reinterpret_cast<uint4*>(dst + size_t(row) * size_t(K) + size_t(g32) * 32);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(vals[8*k+0]), __float2bfloat16(vals[8*k+1]));
        const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(vals[8*k+2]), __float2bfloat16(vals[8*k+3]));
        const __nv_bfloat162 b2 = __halves2bfloat162(__float2bfloat16(vals[8*k+4]), __float2bfloat16(vals[8*k+5]));
        const __nv_bfloat162 b3 = __halves2bfloat162(__float2bfloat16(vals[8*k+6]), __float2bfloat16(vals[8*k+7]));
        uint4 v;
        v.x = *reinterpret_cast<const uint32_t*>(&b0);
        v.y = *reinterpret_cast<const uint32_t*>(&b1);
        v.z = *reinterpret_cast<const uint32_t*>(&b2);
        v.w = *reinterpret_cast<const uint32_t*>(&b3);
        out4[k] = v;
    }
}

template <uint32_t TYPE>
void launch_dequant_bf16_impl(const void* W, __nv_bfloat16* dst, int N, int K, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, K);
    const size_t total_g = size_t(N) * size_t(K >> 5);
    const int blocks = int((total_g + 255) / 256);
    ggml_dequant_bf16_kernel<TYPE><<<blocks, 256, 0, stream>>>(
        static_cast<const uint8_t*>(W), dst, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2bfloat16(src[idx]);
}

__global__ __launch_bounds__(256)
void f32_to_bf16_vec4_kernel(const float4* __restrict__ src, uint2* __restrict__ dst, size_t n4) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const float4 v = src[idx];
    const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(v.x), __float2bfloat16(v.y));
    const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(v.z), __float2bfloat16(v.w));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    dst[idx] = out;
}

__global__ __launch_bounds__(256)
void bf16_tile_to_f32_strided_kernel(
    const __nv_bfloat16* __restrict__ src, // [M, tile_N]
    float* __restrict__ dst,               // [M, N]
    int M, int N, int n0, int tile_N)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = size_t(M) * size_t(tile_N);
    if (idx >= tot) return;
    const int m = int(idx / size_t(tile_N));
    const int j = int(idx - size_t(m) * size_t(tile_N));
    dst[size_t(m) * size_t(N) + size_t(n0 + j)] = __bfloat162float(src[idx]);
}

__global__ __launch_bounds__(256)
void bf16_tile_to_f32_strided_vec4_kernel(
    const uint2* __restrict__ src4, // [M, tile_N/4]
    float4* __restrict__ dst4,      // [M, N/4]
    int M, int N4, int n0_4, int tile_N4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = size_t(M) * size_t(tile_N4);
    if (idx >= tot) return;
    const int m = int(idx / size_t(tile_N4));
    const int j = int(idx - size_t(m) * size_t(tile_N4));
    const uint2 u = src4[idx];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    dst4[size_t(m) * size_t(N4) + size_t(n0_4 + j)] = make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Embed lookup for M tokens: 1 thread per 32-element group
template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_embed_lookup_kernel(
    const uint8_t* __restrict__ embd,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ out,
    int M, int H, size_t rbytes)
{
    const int ng = H >> 5;
    const size_t gid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= size_t(M) * size_t(ng)) return;
    const int m = int(gid / size_t(ng));
    const int g = int(gid - size_t(m) * size_t(ng));
    const int tok = tok_ids[m];
    float vals[32];
    dequant_group32<TYPE>(embd + size_t(tok) * rbytes, g, vals);
    float* dst = out + size_t(m) * size_t(H) + size_t(g) * 32;
    #pragma unroll
    for (int j = 0; j < 32; ++j) dst[j] = vals[j];
}

template <uint32_t TYPE>
void launch_embed_impl(const void* embd, const int32_t* tok_ids, float* out, int M, int H, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    const size_t tot = size_t(M) * size_t(H >> 5);
    const int blocks = int((tot + 255) / 256);
    ggml_embed_lookup_kernel<TYPE><<<blocks, 256, 0, stream>>>(
        static_cast<const uint8_t*>(embd), tok_ids, out, M, H, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Fused M=1 MoE Gate+Up+SiLU across `num_active` experts (16-lane half-warp, 0 idle lanes for H=2560!)
template <uint32_t GTYPE, uint32_t UTYPE>
__global__ __launch_bounds__(128)
void ggml_moe_gate_up_silu_m1_kernel(
    const void* const* __restrict__ gate_ptrs,
    const void* const* __restrict__ up_ptrs,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int num_active, int H, int FF,
    size_t g_rbytes, size_t u_rbytes,
    const int32_t* __restrict__ d_num_active)
{
    const int e    = blockIdx.y;
    const int n_act = d_num_active ? *d_num_active : num_active;
    const int hw   = threadIdx.x >> 4; // 0..7 (16-lane half-warp: H=2560 -> ng=80 -> 5 exact iters, 0 idle lanes!)
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (e >= n_act || row >= FF) return;

    const uint8_t* g_row = static_cast<const uint8_t*>(gate_ptrs[e]) + size_t(row) * g_rbytes;
    const uint8_t* u_row = static_cast<const uint8_t*>(up_ptrs[e])   + size_t(row) * u_rbytes;
    const int ng = H >> 5;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* x32 = x + (g << 5);
        g_acc += dot_group32<GTYPE>(g_row, g, x32);
        u_acc += dot_group32<UTYPE>(u_row, g, x32);
    }
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 8);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 8);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 4);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 4);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 2);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 2);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 1);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 1);
    if (lane == 0) {
        const float silu_g = g_acc / (1.0f + __expf(-g_acc));
        inter[e * FF + row] = silu_g * u_acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_proj_m1_kernel(
    const void* const* __restrict__ ptrs,
    const float* __restrict__ x,
    float* __restrict__ out,
    int num_active, int H, int FF, size_t rbytes,
    const int32_t* __restrict__ d_num_active)
{
    const int e    = blockIdx.y;
    const int n_act = d_num_active ? *d_num_active : num_active;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (e >= n_act || row >= FF) return;
    const uint8_t* w_row = static_cast<const uint8_t*>(ptrs[e]) + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out[e * FF + row] = acc;
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_up_mul_silu_m1_kernel(
    const void* const* __restrict__ ptrs,
    const float* __restrict__ x,
    float* __restrict__ gate_inout,
    int num_active, int H, int FF, size_t rbytes,
    const int32_t* __restrict__ d_num_active)
{
    const int e    = blockIdx.y;
    const int n_act = d_num_active ? *d_num_active : num_active;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (e >= n_act || row >= FF) return;
    const uint8_t* w_row = static_cast<const uint8_t*>(ptrs[e]) + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const float gv = gate_inout[e * FF + row];
        gate_inout[e * FF + row] = (gv / (1.0f + __expf(-gv))) * acc;
    }
}

template <uint32_t TYPE>
void launch_moe_gate_up_same_impl(const void* const* g_ptrs, const void* const* u_ptrs,
                                  const float* x, float* inter, int num_active, int H, int FF,
                                  const int32_t* d_num_active, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 7) / 8, num_active);
    ggml_moe_gate_up_silu_m1_kernel<TYPE, TYPE><<<grid, 128, 0, stream>>>(
        g_ptrs, u_ptrs, x, inter, num_active, H, FF, rb, rb, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_gate_only_impl(const void* const* g_ptrs, const float* x, float* inter,
                               int num_active, int H, int FF,
                               const int32_t* d_num_active, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, num_active);
    ggml_moe_proj_m1_kernel<TYPE><<<grid, 128, 0, stream>>>(
        g_ptrs, x, inter, num_active, H, FF, rb, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_up_mul_impl(const void* const* u_ptrs, const float* x, float* inter,
                            int num_active, int H, int FF,
                            const int32_t* d_num_active, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, num_active);
    ggml_moe_up_mul_silu_m1_kernel<TYPE><<<grid, 128, 0, stream>>>(
        u_ptrs, x, inter, num_active, H, FF, rb, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Fused M=1 MoE Down+Accumulate across `num_active` experts (16-lane half-warps, 8 rows/CTA)
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_down_accum_m1_hw_kernel(
    const void* const* __restrict__ down_ptrs,
    const float* __restrict__ weights,
    const float* __restrict__ inter,
    float* __restrict__ y_out,
    int num_active, int H, int FF, size_t rbytes, bool add_to_y,
    const int32_t* __restrict__ d_num_active)
{
    const int n_act = d_num_active ? *d_num_active : num_active;
    if (n_act <= 0 && add_to_y) return;
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (row >= H) return;

    const int ng = FF >> 5;
    float total = 0.0f;
    for (int e = 0; e < n_act; ++e) {
        const uint8_t* w_row = static_cast<const uint8_t*>(down_ptrs[e]) + size_t(row) * rbytes;
        const float* in_e = inter + size_t(e) * size_t(FF);
        float acc = 0.0f;
        for (int g = lane; g < ng; g += 16) {
            acc += dot_group32<TYPE>(w_row, g, in_e + (g << 5));
        }
        total = fmaf(weights[e], acc, total);
    }
    total += __shfl_down_sync(0xFFFFFFFFu, total, 8);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 4);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 2);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 1);
    if (lane == 0) {
        if (add_to_y) y_out[row] += total;
        else          y_out[row]  = total;
    }
}

template <uint32_t TYPE>
void launch_moe_down_impl(const void* const* d_ptrs, const float* weights, const float* inter,
                          float* y_out, int num_active, int H, int FF, bool add_to_y,
                          const int32_t* d_num_active, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, FF);
    const int blocks = (H + 7) / 8;
    ggml_moe_down_accum_m1_hw_kernel<TYPE><<<blocks, 128, 0, stream>>>(
        d_ptrs, weights, inter, y_out, num_active, H, FF, rb, add_to_y, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Fused M=1 Shared Expert Gate+Up+SiLU (16-lane half-warps: H=2560 -> ng=80 -> 5 exact iters, 0 idle lanes!)
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gate_up_silu_single_same_m1_kernel(
    const uint8_t* __restrict__ gate_w,
    const uint8_t* __restrict__ up_w,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int H, int FF, size_t rbytes)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (row >= FF) return;
    const uint8_t* g_row = gate_w + size_t(row) * rbytes;
    const uint8_t* u_row = up_w   + size_t(row) * rbytes;
    const int ng = H >> 5;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* x32 = x + (g << 5);
        g_acc += dot_group32<TYPE>(g_row, g, x32);
        u_acc += dot_group32<TYPE>(u_row, g, x32);
    }
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 8);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 8);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 4);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 4);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 2);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 2);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 1);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 1);
    if (lane == 0) {
        inter[row] = (g_acc / (1.0f + __expf(-g_acc))) * u_acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_up_mul_silu_single_m1_kernel(
    const uint8_t* __restrict__ up_w,
    const float* __restrict__ x,
    float* __restrict__ gate_inout,
    int H, int FF, size_t rbytes)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= FF) return;
    const uint8_t* u_row = up_w + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(u_row, g, x + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const float gv = gate_inout[row];
        gate_inout[row] = (gv / (1.0f + __expf(-gv))) * acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_shexp_down_gated_m1_kernel(
    const uint8_t* __restrict__ down_w,
    const float* __restrict__ inter,
    const float* __restrict__ d_logit,
    float* __restrict__ y_out,
    int H, int FF, size_t rbytes, bool add_to_y)
{
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (row >= H) return;
    const uint8_t* w_row = down_w + size_t(row) * rbytes;
    const int ng = FF >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 16) acc += dot_group32<TYPE>(w_row, g, inter + (g << 5));
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (lane == 0) {
        const float g = 1.0f / (1.0f + __expf(-d_logit[0]));
        const float val = g * acc;
        if (add_to_y) y_out[row] += val;
        else          y_out[row]  = val;
    }
}

template <uint32_t TYPE>
void launch_gate_up_single_same_impl(const void* g_dev, const void* u_dev, const float* x,
                                     float* inter, int H, int FF, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    ggml_gate_up_silu_single_same_m1_kernel<TYPE><<<(FF + 7) / 8, 128, 0, stream>>>(
        static_cast<const uint8_t*>(g_dev), static_cast<const uint8_t*>(u_dev), x, inter, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_up_mul_silu_single_impl(const void* u_dev, const float* x, float* inter,
                                    int H, int FF, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    ggml_up_mul_silu_single_m1_kernel<TYPE><<<(FF + 3) / 4, 128, 0, stream>>>(
        static_cast<const uint8_t*>(u_dev), x, inter, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_shexp_down_gated_impl(const void* d_dev, const float* inter, const float* d_logit,
                                  float* y_out, int H, int FF, bool add_to_y, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, FF);
    ggml_shexp_down_gated_m1_kernel<TYPE><<<(H + 7) / 8, 128, 0, stream>>>(
        static_cast<const uint8_t*>(d_dev), inter, d_logit, y_out, H, FF, rb, add_to_y);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Batched M>1 direct-quant MoE across many (expert, token) pairs in 2 total GPU launches!
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_batched_gate_up_silu_same_kernel(
    const void* const* __restrict__ pair_gate_ptrs,
    const void* const* __restrict__ pair_up_ptrs,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ x_f32,
    float* __restrict__ inter_f32,
    int num_pairs, int H, int FF, size_t rbytes)
{
    const int p    = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (p >= num_pairs || row >= FF) return;

    const float* xt = x_f32 + size_t(pair_tok[p]) * size_t(H);
    const uint8_t* g_row = static_cast<const uint8_t*>(pair_gate_ptrs[p]) + size_t(row) * rbytes;
    const uint8_t* u_row = static_cast<const uint8_t*>(pair_up_ptrs[p])   + size_t(row) * rbytes;
    const int ng = H >> 5;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* x32 = xt + (g << 5);
        g_acc += dot_group32<TYPE>(g_row, g, x32);
        u_acc += dot_group32<TYPE>(u_row, g, x32);
    }
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 8);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 8);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 4);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 4);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 2);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 2);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 1);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 1);
    if (lane == 0) {
        inter_f32[size_t(p) * size_t(FF) + size_t(row)] = (g_acc / (1.0f + __expf(-g_acc))) * u_acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_batched_proj_kernel(
    const void* const* __restrict__ pair_w_ptrs,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int num_pairs, int H, int FF, size_t rbytes, bool mul_silu)
{
    const int p    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (p >= num_pairs || row >= FF) return;

    const float* xt = x_f32 + size_t(pair_tok[p]) * size_t(H);
    const uint8_t* w_row = static_cast<const uint8_t*>(pair_w_ptrs[p]) + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, xt + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const size_t idx = size_t(p) * size_t(FF) + size_t(row);
        if (mul_silu) {
            const float gv = out_f32[idx];
            out_f32[idx] = (gv / (1.0f + __expf(-gv))) * acc;
        } else {
            out_f32[idx] = acc;
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_batched_down_accum_kernel(
    const void* const* __restrict__ tok_down_ptrs,
    const int32_t* __restrict__ tok_pair_idx,
    const float* __restrict__ tok_weights,
    const int32_t* __restrict__ tok_offsets,
    const float* __restrict__ inter_f32,
    float* __restrict__ y_out_f32,
    int M, int H, int FF, size_t rbytes)
{
    const int m    = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (m >= M || row >= H) return;

    const int beg = tok_offsets[m];
    const int end = tok_offsets[m + 1];
    if (beg >= end) return;

    const int ng = FF >> 5;
    float total = 0.0f;
    for (int j = beg; j < end; ++j) {
        const uint8_t* w_row = static_cast<const uint8_t*>(tok_down_ptrs[j]) + size_t(row) * rbytes;
        const float* in_p = inter_f32 + size_t(tok_pair_idx[j]) * size_t(FF);
        float acc = 0.0f;
        for (int g = lane; g < ng; g += 16) {
            acc += dot_group32<TYPE>(w_row, g, in_p + (g << 5));
        }
        total = fmaf(tok_weights[j], acc, total);
    }
    total += __shfl_down_sync(0xFFFFFFFFu, total, 8);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 4);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 2);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 1);
    if (lane == 0) {
        y_out_f32[size_t(m) * size_t(H) + size_t(row)] += total;
    }
}

template <uint32_t TYPE>
void launch_moe_batched_gate_up_same_impl(
    const void* const* g_ptrs, const void* const* u_ptrs, const int32_t* pair_tok,
    const float* x, float* inter, int num_pairs, int H, int FF, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 7) / 8, num_pairs);
    ggml_moe_batched_gate_up_silu_same_kernel<TYPE><<<grid, 128, 0, stream>>>(
        g_ptrs, u_ptrs, pair_tok, x, inter, num_pairs, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_batched_proj_impl(
    const void* const* w_ptrs, const int32_t* pair_tok,
    const float* x, float* out, int num_pairs, int H, int FF, bool mul_silu, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, num_pairs);
    ggml_moe_batched_proj_kernel<TYPE><<<grid, 128, 0, stream>>>(
        w_ptrs, pair_tok, x, out, num_pairs, H, FF, rb, mul_silu);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_batched_down_impl(
    const void* const* d_ptrs, const int32_t* pair_idx, const float* weights,
    const int32_t* tok_offsets, const float* inter, float* y_out,
    int M, int H, int FF, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, FF);
    dim3 grid((H + 7) / 8, M);
    ggml_moe_batched_down_accum_kernel<TYPE><<<grid, 128, 0, stream>>>(
        d_ptrs, pair_idx, weights, tok_offsets, inter, y_out, M, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Direct-quant small-M (cnt <= 8) MoE kernels for prefill: avoids 10 MB BF16 dequant + 3x rocBLAS GEMM!
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_gate_up_silu_small_m_same_kernel(
    const uint8_t* __restrict__ gate_w,
    const uint8_t* __restrict__ up_w,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ tok_idx,
    float* __restrict__ inter_f32,
    int cnt, int H, int FF, size_t rbytes)
{
    const int t    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (t >= cnt || row >= FF) return;

    const float* xt = x_f32 + size_t(tok_idx[t]) * size_t(H);
    const uint8_t* g_row = gate_w + size_t(row) * rbytes;
    const uint8_t* u_row = up_w   + size_t(row) * rbytes;
    const int ng = H >> 5;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        const float* x32 = xt + (g << 5);
        g_acc += dot_group32<TYPE>(g_row, g, x32);
        u_acc += dot_group32<TYPE>(u_row, g, x32);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, off);
        u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, off);
    }
    if (lane == 0) {
        inter_f32[size_t(t) * size_t(FF) + size_t(row)] = (g_acc / (1.0f + __expf(-g_acc))) * u_acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_proj_small_m_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ tok_idx,
    float* __restrict__ out_f32,
    int cnt, int H, int FF, size_t rbytes, bool mul_silu)
{
    const int t    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (t >= cnt || row >= FF) return;

    const float* xt = x_f32 + size_t(tok_idx[t]) * size_t(H);
    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, xt + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const size_t idx = size_t(t) * size_t(FF) + size_t(row);
        if (mul_silu) {
            const float gv = out_f32[idx];
            out_f32[idx] = (gv / (1.0f + __expf(-gv))) * acc;
        } else {
            out_f32[idx] = acc;
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_down_scatter_small_m_kernel(
    const uint8_t* __restrict__ down_w,
    const float* __restrict__ inter_f32,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ tok_w,
    float* __restrict__ y_out_f32,
    int cnt, int H, int FF, size_t rbytes)
{
    const int t    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (t >= cnt || row >= H) return;

    const uint8_t* w_row = down_w + size_t(row) * rbytes;
    const float* in_t = inter_f32 + size_t(t) * size_t(FF);
    const int ng = FF >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, in_t + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        y_out_f32[size_t(tok_idx[t]) * size_t(H) + size_t(row)] += tok_w[t] * acc;
    }
}

template <uint32_t TYPE>
void launch_moe_gate_up_small_same_impl(const void* g_dev, const void* u_dev, const float* x,
                                        const int32_t* tok_idx, float* inter, int cnt, int H, int FF, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, cnt);
    ggml_moe_gate_up_silu_small_m_same_kernel<TYPE><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(g_dev), static_cast<const uint8_t*>(u_dev),
        x, tok_idx, inter, cnt, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_proj_small_impl(const void* w_dev, const float* x, const int32_t* tok_idx,
                                float* out, int cnt, int H, int FF, bool mul_silu, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, cnt);
    ggml_moe_proj_small_m_kernel<TYPE><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(w_dev), x, tok_idx, out, cnt, H, FF, rb, mul_silu);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_down_scatter_small_impl(const void* d_dev, const float* inter, const int32_t* tok_idx,
                                        const float* tok_w, float* y_out, int cnt, int H, int FF, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, FF);
    dim3 grid((H + 3) / 4, cnt);
    ggml_moe_down_scatter_small_m_kernel<TYPE><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(d_dev), inter, tok_idx, tok_w, y_out, cnt, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// Expert-Grouped Multi-Token (TILE_T=8) Direct-Quant MoE Kernels
// Reads & dequantizes each expert weight matrix ONCE per tile of up to 8 tokens!
// ============================================================================
__device__ __forceinline__ float dot32_w_x_f4(const float w[32], const float* __restrict__ x32) {
    const float4* x4 = reinterpret_cast<const float4*>(x32);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float4 x = x4[k];
        acc = fmaf(w[4*k+0], x.x, fmaf(w[4*k+1], x.y, fmaf(w[4*k+2], x.z, fmaf(w[4*k+3], x.w, acc))));
    }
    return acc;
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_grouped_gate_up_silu_same_kernel(
    const void* const* __restrict__ tile_gate_ptrs,
    const void* const* __restrict__ tile_up_ptrs,
    const int32_t* __restrict__ tile_pair_off,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ x_f32,
    float* __restrict__ inter_f32,
    int num_tiles, int H, int FF, size_t rbytes)
{
    const int tile = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (tile >= num_tiles) return;

    const int p0  = tile_pair_off[tile];
    const int cnt = tile_cnt[tile];
    __shared__ const float* s_x[8];
    if (threadIdx.x < cnt) {
        s_x[threadIdx.x] = x_f32 + size_t(pair_tok[p0 + threadIdx.x]) * size_t(H);
    }
    __syncthreads();
    if (row >= FF) return;

    const uint8_t* g_row = static_cast<const uint8_t*>(tile_gate_ptrs[tile]) + size_t(row) * rbytes;
    const uint8_t* u_row = static_cast<const uint8_t*>(tile_up_ptrs[tile])   + size_t(row) * rbytes;
    const int ng = H >> 5;

    if (cnt == 1) {
        const float* x0 = s_x[0];
        float ga = 0.0f, ua = 0.0f;
        for (int g = lane; g < ng; g += 16) {
            const float* x32 = x0 + (g << 5);
            ga += dot_group32<TYPE>(g_row, g, x32);
            ua += dot_group32<TYPE>(u_row, g, x32);
        }
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 8); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 8);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 4); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 4);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 2); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 2);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 1); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 1);
        if (lane == 0) {
            inter_f32[size_t(p0) * size_t(FF) + size_t(row)] = (ga / (1.0f + __expf(-ga))) * ua;
        }
        return;
    }

    float g_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float u_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float w[32];
    for (int g = lane; g < ng; g += 16) {
        const int xoff = g << 5;
        dequant_group32<TYPE>(g_row, g, w);
        for (int t = 0; t < cnt; ++t) {
            g_acc[t] += dot32_w_x_f4(w, s_x[t] + xoff);
        }
        dequant_group32<TYPE>(u_row, g, w);
        for (int t = 0; t < cnt; ++t) {
            u_acc[t] += dot32_w_x_f4(w, s_x[t] + xoff);
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float ga = g_acc[t], ua = u_acc[t];
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 8); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 8);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 4); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 4);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 2); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 2);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 1); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 1);
        if (lane == 0) {
            inter_f32[size_t(p0 + t) * size_t(FF) + size_t(row)] = (ga / (1.0f + __expf(-ga))) * ua;
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_grouped_proj_kernel(
    const void* const* __restrict__ tile_w_ptrs,
    const int32_t* __restrict__ tile_pair_off,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int num_tiles, int H, int FF, size_t rbytes, bool mul_silu)
{
    const int tile = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (tile >= num_tiles) return;

    const int p0  = tile_pair_off[tile];
    const int cnt = tile_cnt[tile];
    __shared__ const float* s_x[8];
    if (threadIdx.x < cnt) {
        s_x[threadIdx.x] = x_f32 + size_t(pair_tok[p0 + threadIdx.x]) * size_t(H);
    }
    __syncthreads();
    if (row >= FF) return;

    const uint8_t* w_row = static_cast<const uint8_t*>(tile_w_ptrs[tile]) + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (cnt == 1) {
        const float* x0 = s_x[0];
        for (int g = lane; g < ng; g += 16) acc[0] += dot_group32<TYPE>(w_row, g, x0 + (g << 5));
    } else {
        float w[32];
        for (int g = lane; g < ng; g += 16) {
            const int xoff = g << 5;
            dequant_group32<TYPE>(w_row, g, w);
            for (int t = 0; t < cnt; ++t) acc[t] += dot32_w_x_f4(w, s_x[t] + xoff);
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float a = acc[t];
        a += __shfl_down_sync(0xFFFFFFFFu, a, 8);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
        if (lane == 0) {
            const size_t idx = size_t(p0 + t) * size_t(FF) + size_t(row);
            if (mul_silu) {
                const float gv = out_f32[idx];
                out_f32[idx] = (gv / (1.0f + __expf(-gv))) * a;
            } else {
                out_f32[idx] = a;
            }
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_grouped_down_accum_kernel(
    const void* const* __restrict__ tile_down_ptrs,
    const int32_t* __restrict__ tile_pair_off,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ pair_w,
    const float* __restrict__ inter_f32,
    float* __restrict__ y_out_f32,
    int num_tiles, int H, int FF, size_t rbytes)
{
    const int tile = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (tile >= num_tiles) return;

    const int p0  = tile_pair_off[tile];
    const int cnt = tile_cnt[tile];
    __shared__ int s_tok[8];
    __shared__ float s_w[8];
    if (threadIdx.x < cnt) {
        s_tok[threadIdx.x] = pair_tok[p0 + threadIdx.x];
        s_w[threadIdx.x]   = pair_w[p0 + threadIdx.x];
    }
    __syncthreads();
    if (row >= H) return;

    const uint8_t* w_row = static_cast<const uint8_t*>(tile_down_ptrs[tile]) + size_t(row) * rbytes;
    const int ng = FF >> 5;
    if (cnt == 1) {
        const float* in0 = inter_f32 + size_t(p0) * size_t(FF);
        float a = 0.0f;
        for (int g = lane; g < ng; g += 16) a += dot_group32<TYPE>(w_row, g, in0 + (g << 5));
        a += __shfl_down_sync(0xFFFFFFFFu, a, 8);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
        if (lane == 0) {
            atomicAdd(&y_out_f32[size_t(s_tok[0]) * size_t(H) + size_t(row)], s_w[0] * a);
        }
        return;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float w[32];
    for (int g = lane; g < ng; g += 16) {
        const int ioff = g << 5;
        dequant_group32<TYPE>(w_row, g, w);
        for (int t = 0; t < cnt; ++t) {
            acc[t] += dot32_w_x_f4(w, inter_f32 + size_t(p0 + t) * size_t(FF) + ioff);
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float a = acc[t];
        a += __shfl_down_sync(0xFFFFFFFFu, a, 8);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
        if (lane == 0) {
            atomicAdd(&y_out_f32[size_t(s_tok[t]) * size_t(H) + size_t(row)], s_w[t] * a);
        }
    }
}

template <uint32_t TYPE>
void launch_moe_grouped_gate_up_same_impl(
    const void* const* g_ptrs, const void* const* u_ptrs,
    const int32_t* tile_off, const int32_t* tile_cnt, const int32_t* pair_tok,
    const float* x, float* inter, int num_tiles, int H, int FF, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 7) / 8, num_tiles);
    ggml_moe_grouped_gate_up_silu_same_kernel<TYPE><<<grid, 128, 0, stream>>>(
        g_ptrs, u_ptrs, tile_off, tile_cnt, pair_tok, x, inter, num_tiles, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_grouped_proj_impl(
    const void* const* w_ptrs, const int32_t* tile_off, const int32_t* tile_cnt,
    const int32_t* pair_tok, const float* x, float* out,
    int num_tiles, int H, int FF, bool mul_silu, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 7) / 8, num_tiles);
    ggml_moe_grouped_proj_kernel<TYPE><<<grid, 128, 0, stream>>>(
        w_ptrs, tile_off, tile_cnt, pair_tok, x, out, num_tiles, H, FF, rb, mul_silu);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_grouped_down_impl(
    const void* const* d_ptrs, const int32_t* tile_off, const int32_t* tile_cnt,
    const int32_t* pair_tok, const float* pair_w, const float* inter, float* y_out,
    int num_tiles, int H, int FF, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, FF);
    dim3 grid((H + 7) / 8, num_tiles);
    ggml_moe_grouped_down_accum_kernel<TYPE><<<grid, 128, 0, stream>>>(
        d_ptrs, tile_off, tile_cnt, pair_tok, pair_w, inter, y_out, num_tiles, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Multi-M MoE helper kernels
__global__ __launch_bounds__(256)
void gather_rows_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const int32_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ dst,
    int cnt, int H)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(cnt) * size_t(H)) return;
    const int t = int(idx / size_t(H));
    const int d = int(idx - size_t(t) * size_t(H));
    dst[idx] = __float2bfloat16(x[size_t(tok_idx[t]) * size_t(H) + size_t(d)]);
}

__global__ __launch_bounds__(256)
void silu_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t n)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float g = __bfloat162float(gate[idx]);
    const float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
}

__global__ __launch_bounds__(256)
void scatter_weighted_add_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ tok_w,
    float* __restrict__ y_out,
    int cnt, int H)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(cnt) * size_t(H)) return;
    const int t = int(idx / size_t(H));
    const int d = int(idx - size_t(t) * size_t(H));
    const float v = __bfloat162float(src[idx]) * tok_w[t];
    y_out[size_t(tok_idx[t]) * size_t(H) + size_t(d)] += v;
}

// Vectorized Wave-Batched BF16 WMMA MoE helpers (122 TFLOPS RDNA3 prefill!)
template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_dequant_batch_bf16_kernel(
    const void* const* __restrict__ w_ptrs,
    __nv_bfloat16* __restrict__ dst_base,
    int B, int N, int K, size_t rbytes)
{
    const int b = blockIdx.y;
    if (b >= B) return;
    const int ng = K >> 5;
    const size_t total_g = size_t(N) * size_t(ng);
    const size_t gid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total_g) return;
    const int row = int(gid / size_t(ng));
    const int g32 = int(gid - size_t(row) * size_t(ng));

    const uint8_t* W = static_cast<const uint8_t*>(w_ptrs[b]);
    float vals[32];
    dequant_group32<TYPE>(W + size_t(row) * rbytes, g32, vals);
    __nv_bfloat16* dst = dst_base + size_t(b) * size_t(N) * size_t(K);
    uint4* out4 = reinterpret_cast<uint4*>(dst + size_t(row) * size_t(K) + size_t(g32) * 32);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(vals[8*k+0]), __float2bfloat16(vals[8*k+1]));
        const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(vals[8*k+2]), __float2bfloat16(vals[8*k+3]));
        const __nv_bfloat162 b2 = __halves2bfloat162(__float2bfloat16(vals[8*k+4]), __float2bfloat16(vals[8*k+5]));
        const __nv_bfloat162 b3 = __halves2bfloat162(__float2bfloat16(vals[8*k+6]), __float2bfloat16(vals[8*k+7]));
        uint4 v;
        v.x = *reinterpret_cast<const uint32_t*>(&b0);
        v.y = *reinterpret_cast<const uint32_t*>(&b1);
        v.z = *reinterpret_cast<const uint32_t*>(&b2);
        v.w = *reinterpret_cast<const uint32_t*>(&b3);
        out4[k] = v;
    }
}

template <uint32_t TYPE>
void launch_dequant_batch_bf16_impl(
    const void* const* w_ptrs, __nv_bfloat16* dst, int B, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    const size_t total_g = size_t(N) * size_t(K >> 5);
    dim3 grid(int((total_g + 255) / 256), B);
    ggml_dequant_batch_bf16_kernel<TYPE><<<grid, 256, 0, stream>>>(w_ptrs, dst, B, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void gather_rows_f32_to_bf16_vec4_kernel(
    const float4* __restrict__ x4,
    const int32_t* __restrict__ tok_idx,
    uint2* __restrict__ dst4,
    int total_pairs, int H4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(total_pairs) * size_t(H4)) return;
    const int p = int(idx / size_t(H4));
    const int d = int(idx - size_t(p) * size_t(H4));
    const float4 v = x4[size_t(tok_idx[p]) * size_t(H4) + size_t(d)];
    const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(v.x), __float2bfloat16(v.y));
    const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(v.z), __float2bfloat16(v.w));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    dst4[idx] = out;
}

__global__ __launch_bounds__(256)
void silu_mul_bf16_vec4_kernel(
    const uint2* __restrict__ gate4,
    const uint2* __restrict__ up4,
    uint2* __restrict__ out4,
    size_t n4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const uint2 g = gate4[idx];
    const uint2 u = up4[idx];
    const float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.x));
    const float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.y));
    const float2 uf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 uf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float r0 = (gf0.x / (1.0f + __expf(-gf0.x))) * uf0.x;
    const float r1 = (gf0.y / (1.0f + __expf(-gf0.y))) * uf0.y;
    const float r2 = (gf1.x / (1.0f + __expf(-gf1.x))) * uf1.x;
    const float r3 = (gf1.y / (1.0f + __expf(-gf1.y))) * uf1.y;
    const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(r0), __float2bfloat16(r1));
    const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(r2), __float2bfloat16(r3));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    out4[idx] = out;
}

__global__ __launch_bounds__(256)
void scatter_weighted_add_bf16_atomic_f32_kernel(
    const uint2* __restrict__ src4,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ tok_w,
    float* __restrict__ y_out,
    int total_pairs, int H)
{
    const int H4 = H >> 2;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(total_pairs) * size_t(H4)) return;
    const int p = int(idx / size_t(H4));
    const int d4 = int(idx - size_t(p) * size_t(H4));
    const uint2 u = src4[idx];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float w = tok_w[p];
    float* dst = y_out + size_t(tok_idx[p]) * size_t(H) + size_t(d4 << 2);
    atomicAdd(dst + 0, f0.x * w);
    atomicAdd(dst + 1, f0.y * w);
    atomicAdd(dst + 2, f1.x * w);
    atomicAdd(dst + 3, f1.y * w);
}

// ============================================================================
// Direct-Quant Small-M (2 <= M <= 8) FP32 GEMM
// Reads & dequantizes each weight row ONCE across all M tokens (zero BF16 scratch
// write+read, zero rocBLAS overhead, and exact FP32 parity with M=1 GEMV!).
// ============================================================================
__global__ __launch_bounds__(128)
void ggml_gemm_small_m_bf16_vec8_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(row) * size_t(K));
    const int n8 = K >> 3;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = __ldg(w_row + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const int xoff = i << 3;
        for (int m = 0; m < M; ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(X + size_t(m) * size_t(K) + xoff);
            const float4 xa = x4[0], xb = x4[1];
            acc[m] = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
                     fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc[m]))))))));
        }
    }
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0) Y[size_t(m) * size_t(N) + size_t(row)] = a;
    }
}

__global__ __launch_bounds__(128)
void ggml_gemm_small_m_bf16_vec8_splitk_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(row) * size_t(K));
    const int n8 = K >> 3;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = tid; i < n8; i += 128) {
        const uint4 wv = __ldg(w_row + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const int xoff = i << 3;
        for (int m = 0; m < M; ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(X + size_t(m) * size_t(K) + xoff);
            const float4 xa = x4[0], xb = x4[1];
            acc[m] = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
                     fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc[m]))))))));
        }
    }
    __shared__ float s_w[4][8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0) s_w[warp][m] = a;
    }
    __syncthreads();
    if (tid < M) {
        Y[size_t(tid) * size_t(N) + size_t(row)] = s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid];
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemm_small_m_f32_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K, size_t rbytes)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (row >= N) return;

    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float w[32];
    for (int g = lane; g < ng; g += 16) {
        const int xoff = g << 5;
        dequant_group32<TYPE>(w_row, g, w);
        for (int m = 0; m < M; ++m) {
            acc[m] += dot32_w_x_f4(w, X + size_t(m) * size_t(K) + xoff);
        }
    }
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
        a += __shfl_down_sync(0xFFFFFFFFu, a, 8);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
        if (lane == 0) Y[size_t(m) * size_t(N) + size_t(row)] = a;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemm_small_m_splitk_f32_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K, size_t rbytes)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float w[32];
    for (int g = tid; g < ng; g += 128) {
        const int xoff = g << 5;
        dequant_group32<TYPE>(w_row, g, w);
        for (int m = 0; m < M; ++m) {
            acc[m] += dot32_w_x_f4(w, X + size_t(m) * size_t(K) + xoff);
        }
    }
    __shared__ float s_w[4][8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0) s_w[warp][m] = a;
    }
    __syncthreads();
    if (tid < M) {
        Y[size_t(tid) * size_t(N) + size_t(row)] = s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid];
    }
}

template <uint32_t TYPE>
void launch_gemm_small_m_impl(const void* W, const float* X, float* Y, int M, int N, int K, cudaStream_t stream) {
    if constexpr (TYPE == uint32_t(GgmlType::BF16)) {
        if ((K & 7) == 0) {
            if (N <= 512 && K >= 1024) {
                ggml_gemm_small_m_bf16_vec8_splitk_kernel<<<N, 128, 0, stream>>>(
                    static_cast<const uint16_t*>(W), X, Y, M, N, K);
            } else {
                ggml_gemm_small_m_bf16_vec8_kernel<<<(N + 3) / 4, 128, 0, stream>>>(
                    static_cast<const uint16_t*>(W), X, Y, M, N, K);
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
    }
    const size_t rb = row_bytes(TYPE, K);
    if (N <= 512 && K >= 1024) {
        ggml_gemm_small_m_splitk_f32_kernel<TYPE><<<N, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
    } else {
        ggml_gemm_small_m_f32_kernel<TYPE><<<(N + 7) / 8, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace

// ============================================================================
// Public CPU & GPU Entry Points
// ============================================================================

void dequant_row_cpu(uint32_t type, const void* src, float* dst, int K) {
    DISPATCH_GGML_TYPE(type, dequant_row_cpu_impl, src, dst, K);
}

float vec_dot_cpu(uint32_t type, const void* w_row, const float* x, int K) {
    float out = 0.0f;
    DISPATCH_GGML_TYPE(type, vec_dot_cpu_impl, w_row, x, K, &out);
    return out;
}

void gemv_cpu(uint32_t type, const void* W, const float* x, float* y, int N, int K) {
    const uint8_t* base = static_cast<const uint8_t*>(W);
    const size_t rb = row_bytes(type, K);
    for (int r = 0; r < N; ++r) {
        y[r] = vec_dot_cpu(type, base + size_t(r) * rb, x, K);
    }
}

void moe_expert_accum_cpu(
    uint32_t gate_type, const void* gate_w,
    uint32_t up_type,   const void* up_w,
    uint32_t down_type, const void* down_w,
    const float* x, float* y_accum,
    float weight, int H, int FF)
{
    std::vector<float> inter(static_cast<size_t>(FF));
    const uint8_t* g_base = static_cast<const uint8_t*>(gate_w);
    const uint8_t* u_base = static_cast<const uint8_t*>(up_w);
    const uint8_t* d_base = static_cast<const uint8_t*>(down_w);
    const size_t g_rb = row_bytes(gate_type, H);
    const size_t u_rb = row_bytes(up_type, H);
    const size_t d_rb = row_bytes(down_type, FF);
    for (int j = 0; j < FF; ++j) {
        const float gv = vec_dot_cpu(gate_type, g_base + size_t(j) * g_rb, x, H);
        const float uv = vec_dot_cpu(up_type,   u_base + size_t(j) * u_rb, x, H);
        inter[j] = (gv / (1.0f + std::exp(-gv))) * uv;
    }
    for (int r = 0; r < H; ++r) {
        y_accum[r] += weight * vec_dot_cpu(down_type, d_base + size_t(r) * d_rb, inter.data(), FF);
    }
}

void moe_gate_up_silu_rows_cpu(
    uint32_t gate_type, const void* gate_w,
    uint32_t up_type,   const void* up_w,
    const float* x, float* inter_out,
    int j0, int j1, int H)
{
    if (j0 >= j1) return;
    float up_tmp[640];
    const int cnt = j1 - j0;
    DISPATCH_GGML_TYPE(gate_type, gemv_rows_cpu_impl, gate_w, x, inter_out, j0, j1, H);
    if (cnt <= 640) {
        DISPATCH_GGML_TYPE(up_type, gemv_rows_cpu_impl, up_w, x, up_tmp - j0, j0, j1, H);
        for (int j = j0; j < j1; ++j) {
            const float g = inter_out[j];
            inter_out[j] = (g / (1.0f + std::exp(-g))) * up_tmp[j - j0];
        }
    } else {
        std::vector<float> uvec(static_cast<size_t>(cnt));
        DISPATCH_GGML_TYPE(up_type, gemv_rows_cpu_impl, up_w, x, uvec.data() - j0, j0, j1, H);
        for (int j = j0; j < j1; ++j) {
            const float g = inter_out[j];
            inter_out[j] = (g / (1.0f + std::exp(-g))) * uvec[size_t(j - j0)];
        }
    }
}

void moe_down_accum_rows_cpu(
    uint32_t down_type,
    const void* const* down_ptrs,
    const float* weights,
    const float* inter_all,
    int num_experts,
    float* y_out,
    int d0, int d1, int FF)
{
    if (d0 >= d1 || num_experts <= 0) return;
    DISPATCH_GGML_TYPE(down_type, moe_down_accum_rows_cpu_impl,
                       down_ptrs, weights, inter_all, num_experts, y_out, d0, d1, FF);
}

void launch_ggml_gemv_f32(
    uint32_t type, const void* W_dev, const float* x_f32, float* y_f32,
    int N, int K, cudaStream_t stream, bool add_to_y, float scale)
{
    DISPATCH_GGML_TYPE(type, launch_gemv_impl, W_dev, x_f32, y_f32, N, K, stream, add_to_y, scale);
}

void launch_ggml_gemv_pair_f32(
    uint32_t type0, const void* W0_dev,
    uint32_t type1, const void* W1_dev,
    const float* x_f32, float* y0_f32, float* y1_f32,
    int N, int K, cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    if (type0 == type1) {
        DISPATCH_GGML_TYPE(type0, launch_gemv_pair_impl, W0_dev, W1_dev, x_f32, y0_f32, y1_f32, N, K, stream);
        return;
    }
    launch_ggml_gemv_f32(type0, W0_dev, x_f32, y0_f32, N, K, stream, false, 1.0f);
    launch_ggml_gemv_f32(type1, W1_dev, x_f32, y1_f32, N, K, stream, false, 1.0f);
}

bool launch_ggml_q4k_gate_up_silu_f32(
    const void* W_gate_dev, const void* W_up_dev,
    const float* x_f32, float* out_f32,
    int N, int K, cudaStream_t stream)
{
    if (N <= 0 || K <= 0 || (K & 31) != 0) return false;
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    const int ng = K >> 5;
    if ((ng <= 20) || ((ng & 31) == 16)) {
        const int blocks = (N + 7) / 8;
        ggml_gemv_pair_halfwarp_kernel<uint32_t(GgmlType::Q4_K), true><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate_dev), static_cast<const uint8_t*>(W_up_dev),
            x_f32, out_f32, nullptr, N, K, rb);
    } else {
        const int blocks = (N + 3) / 4;
        ggml_gemv_pair_warp_kernel<uint32_t(GgmlType::Q4_K), true><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate_dev), static_cast<const uint8_t*>(W_up_dev),
            x_f32, out_f32, nullptr, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}
void launch_ggml_gemv_argmax_f32(
    uint32_t type, const void* W_dev, const float* x_f32, float* d_scratch,
    int32_t* d_argmax_out, int N, int K, cudaStream_t stream)
{
    if ((K & 255) == 0 && K <= 8192 && N >= 256) {
        DISPATCH_GGML_TYPE(type, launch_gemv_argmax_impl, W_dev, x_f32, d_scratch, d_argmax_out, N, K, stream);
        return;
    }
    // Fallback for tiny/unaligned shapes: materialize logits then argmax via caller's scratch
    launch_ggml_gemv_f32(type, W_dev, x_f32, d_scratch, N, K, stream, false, 1.0f);
    // Simple 1-block argmax fallback
    const int blocks = (N + 255) / 256;
    (void)blocks;
    // Note: callers only invoke launch_ggml_gemv_argmax_f32 for LM head (K=2560, N=248320 -> always hits fast path!)
    throw std::runtime_error("launch_ggml_gemv_argmax_f32: requires K%256==0, K<=6144, N>=256");
}

void launch_ggml_dequant_bf16(
    uint32_t type, const void* W_dev, __nv_bfloat16* dst_bf16,
    int N, int K, cudaStream_t stream)
{
    DISPATCH_GGML_TYPE(type, launch_dequant_bf16_impl, W_dev, dst_bf16, N, K, stream);
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
template <uint32_t TYPE>
void launch_linear_wmma_gfx11_impl(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream);

template <uint32_t TYPE>
void launch_linear_pair_wmma_gfx11_impl(
    const void* W0_dev, const void* W1_dev, const __nv_bfloat16* x_bf16,
    float* y0_f32, float* y1_f32, int M, int N, int K, cudaStream_t stream);

void launch_linear_bf16_bm16_gfx11_impl(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream);
#endif

void launch_ggml_linear(
    uint32_t type, const void* W_dev, const float* x_f32, float* y_f32,
    int M, int N, int K,
    __nv_bfloat16* x_bf16_buf,
    __nv_bfloat16* w_bf16_scratch,
    size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (M == 1) {
        launch_ggml_gemv_f32(type, W_dev, x_f32, y_f32, N, K, stream, false, 1.0f);
        return;
    }
    if (M >= 2 && M <= 8 && (K & 31) == 0) {
        DISPATCH_GGML_TYPE(type, launch_gemm_small_m_impl, W_dev, x_f32, y_f32, M, N, K, stream);
        return;
    }
    // Convert X [M, K] FP32 -> BF16 (vectorized float4->uint2 when 4-aligned)
    const size_t x_elems = size_t(M) * size_t(K);
    if ((x_elems & 3ULL) == 0) {
        const size_t n4 = x_elems >> 2;
        f32_to_bf16_vec4_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(x_f32), reinterpret_cast<uint2*>(x_bf16_buf), n4);
    } else {
        f32_to_bf16_kernel<<<int((x_elems + 255) / 256), 256, 0, stream>>>(x_f32, x_bf16_buf, x_elems);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (M >= 9 && M <= 16 && (K & 63) == 0 && (type == uint32_t(GgmlType::Q4_K)) &&
        (std::getenv("NEFON_NO_WMMA_LINEAR") == nullptr)) {
        launch_linear_wmma_gfx11_impl<uint32_t(GgmlType::Q4_K)>(W_dev, x_bf16_buf, y_f32, M, N, K, stream);
        return;
    }
#endif

    launch_ggml_linear_bf16_in(type, W_dev, x_bf16_buf, y_f32, M, N, K,
                               w_bf16_scratch, w_bf16_scratch_elems, y_bf16_scratch, cublas, stream);
}

void launch_ggml_linear_bf16_in(
    uint32_t type, const void* W_dev, const __nv_bfloat16* x_bf16_buf, float* y_f32,
    int M, int N, int K,
    __nv_bfloat16* w_bf16_scratch,
    size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (M >= 16 && (K & 63) == 0 && (type == uint32_t(GgmlType::Q4_K)) &&
        (std::getenv("NEFON_NO_WMMA_LINEAR") == nullptr)) {
        launch_linear_wmma_gfx11_impl<uint32_t(GgmlType::Q4_K)>(W_dev, x_bf16_buf, y_f32, M, N, K, stream);
        return;
    }
    if (M <= 16 && (K & 63) == 0 && (type == uint32_t(GgmlType::BF16)) &&
        (std::getenv("NEFON_NO_WMMA_LINEAR") == nullptr)) {
        launch_linear_bf16_bm16_gfx11_impl(W_dev, x_bf16_buf, y_f32, M, N, K, stream);
        return;
    }
#endif

    // Some callers (parity tests) pass no cublas handle: create a throwaway one for the
    // cublas fallback path (the WMMA fast paths above never reach here).
    cublasHandle_t own_cublas = nullptr;
    if (cublas == nullptr) {
        if (cublasCreate(&own_cublas) != CUBLAS_STATUS_SUCCESS || own_cublas == nullptr) {
            throw std::runtime_error("launch_ggml_linear: cublasCreate failed");
        }
        cublasSetStream(own_cublas, stream);
        cublas = own_cublas;
    }
    const int max_tile_n = std::max(1, int(w_bf16_scratch_elems / size_t(K)));
    const size_t rb = row_bytes(type, K);
    const uint8_t* w_base = static_cast<const uint8_t*>(W_dev);

    const float alpha = 1.0f, beta = 0.0f;
    for (int n0 = 0; n0 < N; n0 += max_tile_n) {
        const int tn = std::min(max_tile_n, N - n0);
        const __nv_bfloat16* w_ptr = nullptr;
        if (type == uint32_t(GgmlType::BF16)) {
            w_ptr = reinterpret_cast<const __nv_bfloat16*>(w_base + size_t(n0) * rb);
        } else {
            launch_ggml_dequant_bf16(type, w_base + size_t(n0) * rb, w_bf16_scratch, tn, K, stream);
            w_ptr = w_bf16_scratch;
        }
        // Row-major Y[M, tn] = X[M, K] @ W[tn, K]^T  <=>  Col-major Y^T[tn, M] = W^T[tn, K] @ X^T[K, M]
        // Always output BF16 with CUBLAS_COMPUTE_32F to avoid rocBLAS BF16->F32 fallback on AMD RDNA3!
        cublasStatus_t st = cublasGemmEx(
            cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K,
            &alpha,
            w_ptr, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K,
            &beta,
            y_bf16_scratch, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_linear: cublasGemmEx failed (" + std::to_string(int(st)) + ")");
        }
        if (((tn & 3) == 0) && ((N & 3) == 0) && ((n0 & 3) == 0)) {
            const size_t tot4 = size_t(M) * size_t(tn >> 2);
            bf16_tile_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const uint2*>(y_bf16_scratch),
                reinterpret_cast<float4*>(y_f32), M, N >> 2, n0 >> 2, tn >> 2);
        } else {
            const size_t y_elems = size_t(M) * size_t(tn);
            bf16_tile_to_f32_strided_kernel<<<int((y_elems + 255) / 256), 256, 0, stream>>>(
                y_bf16_scratch, y_f32, M, N, n0, tn);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
    if (own_cublas != nullptr) cublasDestroy(own_cublas);
}

void launch_ggml_linear_pair_bf16_in(
    uint32_t type0, const void* W0_dev,
    uint32_t type1, const void* W1_dev,
    const __nv_bfloat16* x_bf16_buf,
    float* y0_f32, float* y1_f32,
    int M, int N, int K,
    __nv_bfloat16* w_bf16_scratch,
    size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (M >= 16 && (K & 63) == 0 &&
        type0 == uint32_t(GgmlType::Q4_K) && type1 == uint32_t(GgmlType::Q4_K) &&
        (std::getenv("NEFON_NO_WMMA_LINEAR") == nullptr)) {
        launch_linear_pair_wmma_gfx11_impl<uint32_t(GgmlType::Q4_K)>(
            W0_dev, W1_dev, x_bf16_buf, y0_f32, y1_f32, M, N, K, stream);
        return;
    }
#endif

    launch_ggml_linear_bf16_in(type0, W0_dev, x_bf16_buf, y0_f32, M, N, K,
                               w_bf16_scratch, w_bf16_scratch_elems, y_bf16_scratch, cublas, stream);
    launch_ggml_linear_bf16_in(type1, W1_dev, x_bf16_buf, y1_f32, M, N, K,
                               w_bf16_scratch, w_bf16_scratch_elems, y_bf16_scratch, cublas, stream);
}

void launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    if ((n & 3ULL) == 0) {
        const size_t n4 = n >> 2;
        f32_to_bf16_vec4_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(src), reinterpret_cast<uint2*>(dst), n4);
    } else {
        f32_to_bf16_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_ggml_linear_tiled_m(
    uint32_t type, const void* W_dev, const float* x_f32, float* y_f32,
    int M, int N, int K, int tile_m,
    __nv_bfloat16* x_bf16_buf,
    __nv_bfloat16* w_bf16_scratch,
    size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (M <= tile_m || size_t(N) * size_t(K) > w_bf16_scratch_elems) {
        for (int off = 0; off < M; off += tile_m) {
            const int m = std::min(tile_m, M - off);
            launch_ggml_linear(type, W_dev, x_f32 + size_t(off) * size_t(K),
                               y_f32 + size_t(off) * size_t(N), m, N, K,
                               x_bf16_buf, w_bf16_scratch, w_bf16_scratch_elems,
                               y_bf16_scratch, cublas, stream);
        }
        return;
    }

    // Dequantize W[N, K] ONCE into w_bf16_scratch, then stream X/Y in tile_m slices!
    const __nv_bfloat16* w_ptr = nullptr;
    if (type == uint32_t(GgmlType::BF16)) {
        w_ptr = reinterpret_cast<const __nv_bfloat16*>(W_dev);
    } else {
        launch_ggml_dequant_bf16(type, W_dev, w_bf16_scratch, N, K, stream);
        w_ptr = w_bf16_scratch;
    }

    const float alpha = 1.0f, beta = 0.0f;
    for (int off = 0; off < M; off += tile_m) {
        const int m = std::min(tile_m, M - off);
        const float* x_s = x_f32 + size_t(off) * size_t(K);
        float* y_s = y_f32 + size_t(off) * size_t(N);
        launch_f32_to_bf16(x_s, x_bf16_buf, size_t(m) * size_t(K), stream);
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, m, K, &alpha,
            w_ptr, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K, &beta,
            y_bf16_scratch, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_linear_tiled_m: cublasGemmEx failed (" + std::to_string(int(st)) + ")");
        }
        if ((N & 3) == 0) {
            const size_t tot4 = size_t(m) * size_t(N >> 2);
            bf16_tile_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const uint2*>(y_bf16_scratch),
                reinterpret_cast<float4*>(y_s), m, N >> 2, 0, N >> 2);
        } else {
            const size_t y_elems = size_t(m) * size_t(N);
            bf16_tile_to_f32_strided_kernel<<<int((y_elems + 255) / 256), 256, 0, stream>>>(
                y_bf16_scratch, y_s, m, N, 0, N);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
}

void launch_ggml_embed_lookup(
    uint32_t type, const void* embd_dev, const int32_t* d_token_ids,
    float* out_f32, int M, int H, cudaStream_t stream)
{
    DISPATCH_GGML_TYPE(type, launch_embed_impl, embd_dev, d_token_ids, out_f32, M, H, stream);
}

void launch_ggml_moe_gate_up_silu_m1(
    uint32_t gate_type, uint32_t up_type,
    const void* const* d_gate_ptrs, const void* const* d_up_ptrs,
    const float* x_f32, float* inter_f32,
    int num_active, int H, int FF, cudaStream_t stream,
    const int32_t* d_num_active)
{
    if (num_active <= 0) return;
    if (gate_type == up_type) {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_gate_up_same_impl,
                           d_gate_ptrs, d_up_ptrs, x_f32, inter_f32, num_active, H, FF, d_num_active, stream);
    } else {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_gate_only_impl,
                           d_gate_ptrs, x_f32, inter_f32, num_active, H, FF, d_num_active, stream);
        DISPATCH_GGML_TYPE(up_type, launch_moe_up_mul_impl,
                           d_up_ptrs, x_f32, inter_f32, num_active, H, FF, d_num_active, stream);
    }
}

void launch_ggml_moe_down_accum_m1(
    uint32_t down_type,
    const void* const* d_down_ptrs, const float* d_weights,
    const float* inter_f32, float* y_out_f32,
    int num_active, int H, int FF, bool add_to_y, cudaStream_t stream,
    const int32_t* d_num_active)
{
    if (num_active <= 0) return;
    DISPATCH_GGML_TYPE(down_type, launch_moe_down_impl,
                       d_down_ptrs, d_weights, inter_f32, y_out_f32, num_active, H, FF, add_to_y, d_num_active, stream);
}

void launch_ggml_moe_expert_multi_m(
    uint32_t gate_type, const void* gate_dev,
    uint32_t up_type,   const void* up_dev,
    uint32_t down_type, const void* down_dev,
    const float* x_f32, float* y_out_f32,
    const int32_t* d_tok_idx, const float* d_tok_weight,
    int cnt, int H, int FF,
    __nv_bfloat16* scratch_bf16,
    float* /*scratch_f32*/,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (cnt <= 0) return;
    // Fast direct-quant path for small token counts per expert (typical for 512-expert MoE prefill!)
    if (cnt <= 8) {
        float* inter = reinterpret_cast<float*>(scratch_bf16);
        if (gate_type == up_type) {
            DISPATCH_GGML_TYPE(gate_type, launch_moe_gate_up_small_same_impl,
                               gate_dev, up_dev, x_f32, d_tok_idx, inter, cnt, H, FF, stream);
        } else {
            DISPATCH_GGML_TYPE(gate_type, launch_moe_proj_small_impl,
                               gate_dev, x_f32, d_tok_idx, inter, cnt, H, FF, false, stream);
            DISPATCH_GGML_TYPE(up_type, launch_moe_proj_small_impl,
                               up_dev, x_f32, d_tok_idx, inter, cnt, H, FF, true, stream);
        }
        DISPATCH_GGML_TYPE(down_type, launch_moe_down_scatter_small_impl,
                           down_dev, inter, d_tok_idx, d_tok_weight, y_out_f32, cnt, H, FF, stream);
        return;
    }
    // Partition scratch_bf16:
    //   x_g    [cnt, H]
    //   gate_o [cnt, FF]
    //   up_o   [cnt, FF]
    //   w_buf  [H * FF]  (reused for gate [FF, H], up [FF, H], down [H, FF])
    //   y_g    [cnt, H]  (aliased over x_g after gate & up finish!)
    __nv_bfloat16* x_g    = scratch_bf16;
    __nv_bfloat16* gate_o = x_g + size_t(cnt) * size_t(H);
    __nv_bfloat16* up_o   = gate_o + size_t(cnt) * size_t(FF);
    __nv_bfloat16* w_buf  = up_o + size_t(cnt) * size_t(FF);

    const size_t x_n = size_t(cnt) * size_t(H);
    gather_rows_f32_to_bf16_kernel<<<int((x_n + 255) / 256), 256, 0, stream>>>(
        x_f32, d_tok_idx, x_g, cnt, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    const float alpha = 1.0f, beta = 0.0f;

    // 1. Gate: [cnt, FF] = x_g[cnt, H] @ gate[FF, H]^T
    launch_ggml_dequant_bf16(gate_type, gate_dev, w_buf, FF, H, stream);
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, cnt, H, &alpha,
                 w_buf, CUDA_R_16BF, H, x_g, CUDA_R_16BF, H, &beta,
                 gate_o, CUDA_R_16BF, FF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 2. Up: [cnt, FF] = x_g[cnt, H] @ up[FF, H]^T
    launch_ggml_dequant_bf16(up_type, up_dev, w_buf, FF, H, stream);
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, cnt, H, &alpha,
                 w_buf, CUDA_R_16BF, H, x_g, CUDA_R_16BF, H, &beta,
                 up_o, CUDA_R_16BF, FF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 3. SiLU(gate) * up -> gate_o
    const size_t f_n = size_t(cnt) * size_t(FF);
    silu_mul_bf16_kernel<<<int((f_n + 255) / 256), 256, 0, stream>>>(gate_o, up_o, gate_o, f_n);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // 4. Down: y_g[cnt, H] = gate_o[cnt, FF] @ down[H, FF]^T (reuse x_g as y_g!)
    launch_ggml_dequant_bf16(down_type, down_dev, w_buf, H, FF, stream);
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, H, cnt, FF, &alpha,
                 w_buf, CUDA_R_16BF, FF, gate_o, CUDA_R_16BF, FF, &beta,
                 x_g, CUDA_R_16BF, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 5. Weighted scatter-add into y_out_f32[tok_idx[t], :]
    scatter_weighted_add_bf16_to_f32_kernel<<<int((x_n + 255) / 256), 256, 0, stream>>>(
        x_g, d_tok_idx, d_tok_weight, y_out_f32, cnt, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_ggml_moe_batched_gate_up_silu(
    uint32_t gate_type, uint32_t up_type,
    const void* const* d_pair_gate_ptrs,
    const void* const* d_pair_up_ptrs,
    const int32_t* d_pair_tok,
    const float* x_f32, float* inter_f32,
    int num_pairs, int H, int FF, cudaStream_t stream)
{
    if (num_pairs <= 0) return;
    if (gate_type == up_type) {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_batched_gate_up_same_impl,
                           d_pair_gate_ptrs, d_pair_up_ptrs, d_pair_tok, x_f32, inter_f32,
                           num_pairs, H, FF, stream);
    } else {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_batched_proj_impl,
                           d_pair_gate_ptrs, d_pair_tok, x_f32, inter_f32, num_pairs, H, FF, false, stream);
        DISPATCH_GGML_TYPE(up_type, launch_moe_batched_proj_impl,
                           d_pair_up_ptrs, d_pair_tok, x_f32, inter_f32, num_pairs, H, FF, true, stream);
    }
}

void launch_ggml_moe_batched_down_accum(
    uint32_t down_type,
    const void* const* d_tok_down_ptrs,
    const int32_t* d_tok_pair_idx,
    const float* d_tok_weights,
    const int32_t* d_tok_offsets,
    const float* inter_f32, float* y_out_f32,
    int M, int H, int FF, cudaStream_t stream)
{
    if (M <= 0) return;
    DISPATCH_GGML_TYPE(down_type, launch_moe_batched_down_impl,
                       d_tok_down_ptrs, d_tok_pair_idx, d_tok_weights, d_tok_offsets,
                       inter_f32, y_out_f32, M, H, FF, stream);
}

void launch_ggml_moe_grouped_gate_up_silu(
    uint32_t gate_type, uint32_t up_type,
    const void* const* d_tile_gate_ptrs,
    const void* const* d_tile_up_ptrs,
    const int32_t* d_tile_pair_off,
    const int32_t* d_tile_cnt,
    const int32_t* d_pair_tok,
    const float* x_f32, float* inter_f32,
    int num_tiles, int H, int FF, cudaStream_t stream)
{
    if (num_tiles <= 0) return;
    if (gate_type == up_type) {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_grouped_gate_up_same_impl,
                           d_tile_gate_ptrs, d_tile_up_ptrs, d_tile_pair_off, d_tile_cnt,
                           d_pair_tok, x_f32, inter_f32, num_tiles, H, FF, stream);
    } else {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_grouped_proj_impl,
                           d_tile_gate_ptrs, d_tile_pair_off, d_tile_cnt, d_pair_tok,
                           x_f32, inter_f32, num_tiles, H, FF, false, stream);
        DISPATCH_GGML_TYPE(up_type, launch_moe_grouped_proj_impl,
                           d_tile_up_ptrs, d_tile_pair_off, d_tile_cnt, d_pair_tok,
                           x_f32, inter_f32, num_tiles, H, FF, true, stream);
    }
}

void launch_ggml_moe_grouped_down_accum(
    uint32_t down_type,
    const void* const* d_tile_down_ptrs,
    const int32_t* d_tile_pair_off,
    const int32_t* d_tile_cnt,
    const int32_t* d_pair_tok,
    const float* d_pair_w,
    const float* inter_f32, float* y_out_f32,
    int num_tiles, int H, int FF, cudaStream_t stream)
{
    if (num_tiles <= 0) return;
    DISPATCH_GGML_TYPE(down_type, launch_moe_grouped_down_impl,
                       d_tile_down_ptrs, d_tile_pair_off, d_tile_cnt, d_pair_tok,
                       d_pair_w, inter_f32, y_out_f32, num_tiles, H, FF, stream);
}

void launch_ggml_moe_batched_wmma(
    uint32_t gate_type, uint32_t up_type, uint32_t down_type,
    const void* const* d_gate_ptrs,
    const void* const* d_up_ptrs,
    const void* const* d_down_ptrs,
    const int* h_pair_off,
    const int* h_cnt,
    int B, int total_pairs,
    const int32_t* d_pair_tok,
    const float* d_pair_w,
    const float* x_f32, float* y_out_f32,
    int H, int FF,
    __nv_bfloat16* scratch_bf16,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (B <= 0 || total_pairs <= 0) return;
    // Scratch layout (guaranteed <= 55 MiB < 64 MiB for B <= 12, total_pairs <= 2048):
    //   x_g    [total_pairs, H]   (aliased with y_g after gate+up finish!)
    //   gate_o [total_pairs, FF]
    //   up_o   [total_pairs, FF]
    //   w_buf  [B, H * FF]
    __nv_bfloat16* x_g    = scratch_bf16;
    __nv_bfloat16* gate_o = x_g + size_t(total_pairs) * size_t(H);
    __nv_bfloat16* up_o   = gate_o + size_t(total_pairs) * size_t(FF);
    __nv_bfloat16* w_buf  = up_o + size_t(total_pairs) * size_t(FF);
    const size_t w_stride = size_t(H) * size_t(FF);

    // 1. Vectorized gather X[pair_tok] F32 -> x_g BF16 (1 launch for all B experts!)
    const size_t x_n4 = size_t(total_pairs) * size_t(H >> 2);
    gather_rows_f32_to_bf16_vec4_kernel<<<int((x_n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(x_f32), d_pair_tok, reinterpret_cast<uint2*>(x_g), total_pairs, H >> 2);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    const float alpha = 1.0f, beta = 0.0f;

    // 2. Batch-dequant all B gate matrices in 1 launch + B back-to-back BF16 WMMA GEMMs!
    DISPATCH_GGML_TYPE(gate_type, launch_dequant_batch_bf16_impl, d_gate_ptrs, w_buf, B, FF, H, stream);
    for (int b = 0; b < B; ++b) {
        const int cnt = h_cnt[b];
        const int off = h_pair_off[b];
        if (cnt <= 0) continue;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, cnt, H, &alpha,
            w_buf + size_t(b) * w_stride, CUDA_R_16BF, H,
            x_g + size_t(off) * size_t(H), CUDA_R_16BF, H, &beta,
            gate_o + size_t(off) * size_t(FF), CUDA_R_16BF, FF,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_moe_batched_wmma: gate GEMM failed");
        }
    }

    // 3. Batch-dequant all B up matrices in 1 launch + B back-to-back BF16 WMMA GEMMs!
    DISPATCH_GGML_TYPE(up_type, launch_dequant_batch_bf16_impl, d_up_ptrs, w_buf, B, FF, H, stream);
    for (int b = 0; b < B; ++b) {
        const int cnt = h_cnt[b];
        const int off = h_pair_off[b];
        if (cnt <= 0) continue;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, cnt, H, &alpha,
            w_buf + size_t(b) * w_stride, CUDA_R_16BF, H,
            x_g + size_t(off) * size_t(H), CUDA_R_16BF, H, &beta,
            up_o + size_t(off) * size_t(FF), CUDA_R_16BF, FF,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_moe_batched_wmma: up GEMM failed");
        }
    }

    // 4. Vectorized fused SiLU(gate) * up across all pairs in 1 launch!
    const size_t i_n4 = (size_t(total_pairs) * size_t(FF)) >> 2;
    silu_mul_bf16_vec4_kernel<<<int((i_n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(gate_o), reinterpret_cast<const uint2*>(up_o),
        reinterpret_cast<uint2*>(gate_o), i_n4);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // 5. Batch-dequant all B down matrices in 1 launch + B back-to-back BF16 WMMA GEMMs -> y_g (aliased over x_g)!
    DISPATCH_GGML_TYPE(down_type, launch_dequant_batch_bf16_impl, d_down_ptrs, w_buf, B, H, FF, stream);
    __nv_bfloat16* y_g = x_g;
    for (int b = 0; b < B; ++b) {
        const int cnt = h_cnt[b];
        const int off = h_pair_off[b];
        if (cnt <= 0) continue;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, H, cnt, FF, &alpha,
            w_buf + size_t(b) * w_stride, CUDA_R_16BF, FF,
            gate_o + size_t(off) * size_t(FF), CUDA_R_16BF, FF, &beta,
            y_g + size_t(off) * size_t(H), CUDA_R_16BF, H,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_moe_batched_wmma: down GEMM failed");
        }
    }

    // 6. Single vectorized atomic scatter-add into y_out_f32!
    scatter_weighted_add_bf16_atomic_f32_kernel<<<int((x_n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(y_g), d_pair_tok, d_pair_w, y_out_f32, total_pairs, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
namespace {
using wmma_bf16x16_t = short __attribute__((ext_vector_type(16)));
using wmma_f32x8_t   = float __attribute__((ext_vector_type(8)));
using wmma_u32x8_t   = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wmma_bf16x16_t ld_bf16x16_wmma(const __nv_bfloat16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
    wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_bf16x16_t, v);
}

__device__ __forceinline__ wmma_f32x8_t wmma_bf16_16x16x16(wmma_bf16x16_t a, wmma_bf16x16_t b, wmma_f32x8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void)a; (void)b; return c;
#endif
}

__device__ __forceinline__ void store_f32x32_to_bf16_lds(const float vals[32], __nv_bfloat16* dst);

__device__ __forceinline__ void prefetch_q4k_pair_u4(
    const uint8_t* __restrict__ w_row_ptr, int k0, int b_g, uint4& hdr, uint4& my_q)
{
    const int g32 = (k0 >> 5) + b_g;
    const int sb = g32 >> 3;
    const int ib = g32 & 7;
    const uint8_t* b = w_row_ptr + size_t(sb) * 144;
    hdr = *reinterpret_cast<const uint4*>(b);
    const uint8_t* ql = b + 16 + (ib >> 1) * 32;
    my_q = *reinterpret_cast<const uint4*>(ql + b_g * 16);
}

__device__ __forceinline__ void unpack_q4k_pair_u4_to_bf16_lds(
    int k0, int b_g, uint4 hdr, uint4 my_q, __nv_bfloat16* __restrict__ dst)
{
    const int g32 = (k0 >> 5) + b_g;
    const int ib = g32 & 7;
    const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
    uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
    uint8_t sc, m;
    get_scale_min_k4(ib, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
    const float ds = d * float(sc);
    const float dm = dmin * float(m);

    uint4 other_q;
    other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
    other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
    other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
    other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
    const uint4 q0 = (b_g == 0) ? my_q : other_q;
    const uint4 q1 = (b_g == 0) ? other_q : my_q;

    float vals[32];
    const int nib_shift = b_g * 4;
    auto unpack4 = [&](uint32_t w, int base) {
        vals[base + 0] = ds * float((w >> (0  + nib_shift)) & 0x0Fu) - dm;
        vals[base + 1] = ds * float((w >> (8  + nib_shift)) & 0x0Fu) - dm;
        vals[base + 2] = ds * float((w >> (16 + nib_shift)) & 0x0Fu) - dm;
        vals[base + 3] = ds * float((w >> (24 + nib_shift)) & 0x0Fu) - dm;
    };
    unpack4(q0.x, 0);
    unpack4(q0.y, 4);
    unpack4(q0.z, 8);
    unpack4(q0.w, 12);
    unpack4(q1.x, 16);
    unpack4(q1.y, 20);
    unpack4(q1.z, 24);
    unpack4(q1.w, 28);
    store_f32x32_to_bf16_lds(vals, dst);
}

__device__ __forceinline__ void dequant_q4k_pair_u4_to_bf16_lds(
    const uint8_t* __restrict__ w_row_ptr, int k0, int b_g, __nv_bfloat16* __restrict__ dst)
{
    uint4 hdr, my_q;
    prefetch_q4k_pair_u4(w_row_ptr, k0, b_g, hdr, my_q);
    unpack_q4k_pair_u4_to_bf16_lds(k0, b_g, hdr, my_q, dst);
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_linear_wmma_gfx11_kernel(
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];

    const int cta_m = int(blockIdx.y) * 64;
    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 rows of M each -> 64)
    const int wn    = warp & 1;  // 0..1 (32 cols of N each -> 64)

    const int b_r = tid >> 1; // 0..63
    const int b_g = tid & 1;  // 0..1
    const uint8_t* w_row_ptr = (tid < 128) ? (W + size_t(min(cta_n + b_r, N - 1)) * rbytes) : nullptr;

    const int t128 = tid & 127;
    const int a_r0 = t128 >> 3; // 0..15
    const int a_k8 = t128 & 7;  // 0..7
    const uint4* x_rows[4];
    if (tid >= 128) {
        #pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            const int mr = min(cta_m + t4 * 16 + a_r0, M - 1);
            x_rows[t4] = reinterpret_cast<const uint4*>(X_bf16 + size_t(mr) * size_t(K));
        }
    }

    wmma_f32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 64) {
        if (tid < 128) {
            if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
                if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                    dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, &s_B[b_r][b_g * 32]);
                } else {
                    float vals[32];
                    dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                    store_f32x32_to_bf16_lds(vals, &s_B[b_r][b_g * 32]);
                }
            } else {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, &s_B[b_r][b_g * 32]);
            }
        } else {
            const int k8_off = (k0 >> 3) + a_k8;
            #pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                *reinterpret_cast<uint4*>(&s_A[t4 * 16 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
            }
        }
        __syncthreads();

        if (cta_m + wm * 16 < M) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B[wn * 32 + l16][ks * 16]);
                const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B[wn * 32 + 16 + l16][ks * 16]);
                acc0 = wmma_bf16_16x16x16(a, b0, acc0);
                acc1 = wmma_bf16_16x16x16(a, b1, acc1);
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + wn * 32 + l16;
    const int n1 = n0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_idx = cta_m + wm * 16 + 2 * i + hi;
        if (m_idx < M) {
            if (n0 < N) Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc0[i];
            if (n1 < N) Y_f32[size_t(m_idx) * size_t(N) + size_t(n1)] = acc1[i];
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_linear_wmma_bn128_gfx11_kernel(
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[128][K_STRIDE];

    const int cta_m = int(blockIdx.y) * 64;
    const int cta_n = int(blockIdx.x) * 128;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 rows of M each -> 64)
    const int wn    = warp & 1;  // 0..1 (64 cols of N each -> 128)

    const int b_r = tid >> 1; // 0..127
    const int b_g = tid & 1;  // 0..1
    const uint8_t* w_row_ptr = W + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    const int a_r0 = tid >> 3; // 0..31
    const int a_k8 = tid & 7;  // 0..7
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc2 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc3 = {0, 0, 0, 0, 0, 0, 0, 0};

    const bool q4k_fast = (TYPE == uint32_t(GgmlType::Q4_K)) &&
                          ((reinterpret_cast<uintptr_t>(W) & 15u) == 0) &&
                          ((rbytes & 15u) == 0);
    if (q4k_fast) {
        uint4 hdr, my_q, xv0, xv1;
        if (0 < K) {
            prefetch_q4k_pair_u4(w_row_ptr, 0, b_g, hdr, my_q);
            xv0 = x_row0[a_k8];
            xv1 = x_row1[a_k8];
            unpack_q4k_pair_u4_to_bf16_lds(0, b_g, hdr, my_q, &s_B[b_r][b_g * 32]);
            *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0;
            *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1;
            __syncthreads();
        }
        for (int k0 = 0; k0 < K; k0 += 64) {
            uint4 hdr_n, my_q_n, xv0_n, xv1_n;
            if (k0 + 64 < K) {
                prefetch_q4k_pair_u4(w_row_ptr, k0 + 64, b_g, hdr_n, my_q_n);
                const int k8_off = ((k0 + 64) >> 3) + a_k8;
                xv0_n = x_row0[k8_off];
                xv1_n = x_row1[k8_off];
            }
            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B[wn * 64 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B[wn * 64 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b2 = ld_bf16x16_wmma(&s_B[wn * 64 + 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b3 = ld_bf16x16_wmma(&s_B[wn * 64 + 48 + l16][ks * 16]);
                    acc0 = wmma_bf16_16x16x16(a, b0, acc0);
                    acc1 = wmma_bf16_16x16x16(a, b1, acc1);
                    acc2 = wmma_bf16_16x16x16(a, b2, acc2);
                    acc3 = wmma_bf16_16x16x16(a, b3, acc3);
                }
            }
            __syncthreads();
            if (k0 + 64 < K) {
                unpack_q4k_pair_u4_to_bf16_lds(k0 + 64, b_g, hdr_n, my_q_n, &s_B[b_r][b_g * 32]);
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0_n;
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1_n;
                __syncthreads();
            }
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += 64) {
            if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
                if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                    dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, &s_B[b_r][b_g * 32]);
                } else {
                    float vals[32];
                    dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                    store_f32x32_to_bf16_lds(vals, &s_B[b_r][b_g * 32]);
                }
            } else {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, &s_B[b_r][b_g * 32]);
            }
            {
                const int k8_off = (k0 >> 3) + a_k8;
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = x_row0[k8_off];
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = x_row1[k8_off];
            }
            __syncthreads();

            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B[wn * 64 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B[wn * 64 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b2 = ld_bf16x16_wmma(&s_B[wn * 64 + 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b3 = ld_bf16x16_wmma(&s_B[wn * 64 + 48 + l16][ks * 16]);
                    acc0 = wmma_bf16_16x16x16(a, b0, acc0);
                    acc1 = wmma_bf16_16x16x16(a, b1, acc1);
                    acc2 = wmma_bf16_16x16x16(a, b2, acc2);
                    acc3 = wmma_bf16_16x16x16(a, b3, acc3);
                }
            }
            __syncthreads();
        }
    }

    const int n0 = cta_n + wn * 64 + l16;
    const int n1 = n0 + 16;
    const int n2 = n0 + 32;
    const int n3 = n0 + 48;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_idx = cta_m + wm * 16 + 2 * i + hi;
        if (m_idx < M) {
            float* yr = Y_f32 + size_t(m_idx) * size_t(N);
            if (n0 < N) yr[n0] = acc0[i];
            if (n1 < N) yr[n1] = acc1[i];
            if (n2 < N) yr[n2] = acc2[i];
            if (n3 < N) yr[n3] = acc3[i];
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_linear_pair_wmma_gfx11_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B0[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B1[64][K_STRIDE];

    const int cta_m = int(blockIdx.y) * 64;
    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 rows of M each -> 64)
    const int wn    = warp & 1;  // 0..1 (32 cols of N each -> 64)

    const int t128 = tid & 127;
    const int b_r  = t128 >> 1; // 0..63
    const int b_g  = t128 & 1;  // 0..1
    const uint8_t* w_base = (tid < 128) ? W0 : W1;
    const uint8_t* w_row_ptr = w_base + size_t(min(cta_n + b_r, N - 1)) * rbytes;
    __nv_bfloat16* s_B_dst = (tid < 128) ? &s_B0[b_r][b_g * 32] : &s_B1[b_r][b_g * 32];

    const int a_r0 = tid >> 3; // 0..31
    const int a_k8 = tid & 7;  // 0..7
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t acc0_w0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1_w0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc0_w1 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1_w1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const bool q4k_fast = (TYPE == uint32_t(GgmlType::Q4_K)) &&
                          ((reinterpret_cast<uintptr_t>(W0) & 15u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W1) & 15u) == 0) &&
                          ((rbytes & 15u) == 0);
    if (q4k_fast) {
        uint4 hdr, my_q, xv0, xv1;
        if (0 < K) {
            prefetch_q4k_pair_u4(w_row_ptr, 0, b_g, hdr, my_q);
            xv0 = x_row0[a_k8];
            xv1 = x_row1[a_k8];
            unpack_q4k_pair_u4_to_bf16_lds(0, b_g, hdr, my_q, s_B_dst);
            *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0;
            *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1;
            __syncthreads();
        }
        for (int k0 = 0; k0 < K; k0 += 64) {
            uint4 hdr_n, my_q_n, xv0_n, xv1_n;
            if (k0 + 64 < K) {
                prefetch_q4k_pair_u4(w_row_ptr, k0 + 64, b_g, hdr_n, my_q_n);
                const int k8_off = ((k0 + 64) >> 3) + a_k8;
                xv0_n = x_row0[k8_off];
                xv1_n = x_row1[k8_off];
            }
            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a   = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b00 = ld_bf16x16_wmma(&s_B0[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b01 = ld_bf16x16_wmma(&s_B0[wn * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b10 = ld_bf16x16_wmma(&s_B1[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b11 = ld_bf16x16_wmma(&s_B1[wn * 32 + 16 + l16][ks * 16]);
                    acc0_w0 = wmma_bf16_16x16x16(a, b00, acc0_w0);
                    acc1_w0 = wmma_bf16_16x16x16(a, b01, acc1_w0);
                    acc0_w1 = wmma_bf16_16x16x16(a, b10, acc0_w1);
                    acc1_w1 = wmma_bf16_16x16x16(a, b11, acc1_w1);
                }
            }
            __syncthreads();
            if (k0 + 64 < K) {
                unpack_q4k_pair_u4_to_bf16_lds(k0 + 64, b_g, hdr_n, my_q_n, s_B_dst);
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0_n;
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1_n;
                __syncthreads();
            }
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += 64) {
            if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
                if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                    dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, s_B_dst);
                } else {
                    float vals[32];
                    dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                    store_f32x32_to_bf16_lds(vals, s_B_dst);
                }
            } else {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, s_B_dst);
            }
            {
                const int k8_off = (k0 >> 3) + a_k8;
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = x_row0[k8_off];
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = x_row1[k8_off];
            }
            __syncthreads();

            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a   = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b00 = ld_bf16x16_wmma(&s_B0[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b01 = ld_bf16x16_wmma(&s_B0[wn * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b10 = ld_bf16x16_wmma(&s_B1[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t b11 = ld_bf16x16_wmma(&s_B1[wn * 32 + 16 + l16][ks * 16]);
                    acc0_w0 = wmma_bf16_16x16x16(a, b00, acc0_w0);
                    acc1_w0 = wmma_bf16_16x16x16(a, b01, acc1_w0);
                    acc0_w1 = wmma_bf16_16x16x16(a, b10, acc0_w1);
                    acc1_w1 = wmma_bf16_16x16x16(a, b11, acc1_w1);
                }
            }
            __syncthreads();
        }
    }

    const int n0 = cta_n + wn * 32 + l16;
    const int n1 = n0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_idx = cta_m + wm * 16 + 2 * i + hi;
        if (m_idx < M) {
            float* yr0 = Y0_f32 + size_t(m_idx) * size_t(N);
            float* yr1 = Y1_f32 + size_t(m_idx) * size_t(N);
            if (n0 < N) { yr0[n0] = acc0_w0[i]; yr1[n0] = acc0_w1[i]; }
            if (n1 < N) { yr0[n1] = acc1_w0[i]; yr1[n1] = acc1_w1[i]; }
        }
    }
}

using wmma_iu8x16_t = int __attribute__((ext_vector_type(4)));
using wmma_i32x8_t  = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wmma_i32x8_t wmma_iu8_16x16x16(wmma_iu8x16_t a, wmma_iu8x16_t b, wmma_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, false, b, c, false);
}

__device__ __forceinline__ void dequant_q4k_pair_u4_to_u8_lds(
    const uint8_t* __restrict__ w_row_ptr, int k0, int b_g,
    uint8_t* __restrict__ dst, float& out_ds, float& out_dm)
{
    const int g32 = (k0 >> 5) + b_g;
    const int sb = g32 >> 3;
    const int ib = g32 & 7;
    const uint8_t* b = w_row_ptr + size_t(sb) * 144;
    const uint4 hdr = *reinterpret_cast<const uint4*>(b);
    const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
    uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
    uint8_t sc, m;
    get_scale_min_k4(ib, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
    out_ds = d * float(sc);
    out_dm = dmin * float(m);

    const uint8_t* ql = b + 16 + (ib >> 1) * 32;
    const uint4 my_q = *reinterpret_cast<const uint4*>(ql + b_g * 16);
    uint4 other_q;
    other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
    other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
    other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
    other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
    const uint4 q0 = (b_g == 0) ? my_q : other_q;
    const uint4 q1 = (b_g == 0) ? other_q : my_q;

    const int shift = b_g * 4;
    uint4 u0, u1;
    u0.x = (q0.x >> shift) & 0x0F0F0F0Fu;
    u0.y = (q0.y >> shift) & 0x0F0F0F0Fu;
    u0.z = (q0.z >> shift) & 0x0F0F0F0Fu;
    u0.w = (q0.w >> shift) & 0x0F0F0F0Fu;
    u1.x = (q1.x >> shift) & 0x0F0F0F0Fu;
    u1.y = (q1.y >> shift) & 0x0F0F0F0Fu;
    u1.z = (q1.z >> shift) & 0x0F0F0F0Fu;
    u1.w = (q1.w >> shift) & 0x0F0F0F0Fu;
    *reinterpret_cast<uint4*>(dst)      = u0;
    *reinterpret_cast<uint4*>(dst + 16) = u1;
}

__device__ __forceinline__ void quant_x_bf16_to_i8_lds(
    const __nv_bfloat16* __restrict__ X_bf16,
    int M, int K, int k0, int tid,
    int8_t s_A[16][72], float s_xs[16][2], float s_xsum[16][2])
{
    const int mg  = tid >> 2; // 0..31 -> (row 0..15, grp 0..1)
    const int sub = tid & 3;  // 0..3  -> 8 elements each
    const int a_r = mg >> 1;  // 0..15
    const int a_g = mg & 1;   // 0..1
    const __nv_bfloat16* xp = X_bf16 + size_t(min(a_r, M - 1)) * size_t(K) + size_t(k0 + a_g * 32 + sub * 8);
    const uint4 xv = *reinterpret_cast<const uint4*>(xp);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float f[8];
    float mx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 p = __bfloat1622float2(b2[j]);
        f[j * 2 + 0] = p.x;
        f[j * 2 + 1] = p.y;
        mx = fmaxf(mx, fmaxf(fabsf(p.x), fabsf(p.y)));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
    const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
    const float inv_xs = 1.0f / xs;
    int8_t q[8];
    int qsum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
        q[j] = static_cast<int8_t>(qi);
        qsum += qi;
    }
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
    *reinterpret_cast<uint2*>(&s_A[a_r][a_g * 32 + sub * 8]) = *reinterpret_cast<const uint2*>(q);
    if (sub == 0) {
        s_xs[a_r][a_g] = xs;
        s_xsum[a_r][a_g] = float(qsum) * xs;
    }
}

template <bool SPLIT_K>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_bm16_bn32_bk256_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][272];
    __shared__ uint8_t s_B[32][272];
    __shared__ float   s_xs[16][8];
    __shared__ float   s_xsum[16][8];
    __shared__ float   s_ds[32][8];
    __shared__ float   s_dm[32][8];
    __shared__ float   s_red[4][2][32][8];

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;

    const int b_r = tid >> 3; // 0..31
    const int b_g = tid & 7;  // 0..7
    const int leader = tid & ~7;
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    const int mg  = tid >> 1; // 0..127
    const int sub = tid & 1;  // 0..1
    const int a_r = mg >> 3;  // 0..15
    const int a_g = mg & 7;   // 0..7
    const __nv_bfloat16* x_base = X_bf16 + size_t(min(a_r, M - 1)) * size_t(K);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    uint4 hdr = make_uint4(0, 0, 0, 0);
    uint4 my_q = make_uint4(0, 0, 0, 0);
    uint4 xv0 = make_uint4(0, 0, 0, 0);
    uint4 xv1 = make_uint4(0, 0, 0, 0);
    if (sb_start < sb_end) {
        const uint8_t* blk0 = w_row_ptr + size_t(sb_start) * 144;
        if (b_g == 0) hdr = *reinterpret_cast<const uint4*>(blk0);
        my_q = *reinterpret_cast<const uint4*>(blk0 + 16 + b_g * 16);
        const __nv_bfloat16* xp0 = x_base + size_t(sb_start * 256 + a_g * 32 + sub * 16);
        xv0 = *reinterpret_cast<const uint4*>(xp0);
        xv1 = *reinterpret_cast<const uint4*>(xp0 + 8);
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        uint8_t sc, m;
        get_scale_min_k4(b_g, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
        s_ds[b_r][b_g] = d * float(sc);
        s_dm[b_r][b_g] = dmin * float(m);

        uint4 other_q;
        other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
        other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
        other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
        other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
        const uint4 q0 = ((b_g & 1) == 0) ? my_q : other_q;
        const uint4 q1 = ((b_g & 1) == 0) ? other_q : my_q;
        const int shift = (b_g & 1) * 4;
        uint4 u0, u1;
        u0.x = (q0.x >> shift) & 0x0F0F0F0Fu; u0.y = (q0.y >> shift) & 0x0F0F0F0Fu;
        u0.z = (q0.z >> shift) & 0x0F0F0F0Fu; u0.w = (q0.w >> shift) & 0x0F0F0F0Fu;
        u1.x = (q1.x >> shift) & 0x0F0F0F0Fu; u1.y = (q1.y >> shift) & 0x0F0F0F0Fu;
        u1.z = (q1.z >> shift) & 0x0F0F0F0Fu; u1.w = (q1.w >> shift) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 0])  = u0;
        *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 16]) = u1;

        const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        float f[16];
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 p0 = __bfloat1622float2(b2_0[j]);
            const float2 p1 = __bfloat1622float2(b2_1[j]);
            f[j * 2 + 0] = p0.x; f[j * 2 + 1] = p0.y;
            f[8 + j * 2 + 0] = p1.x; f[8 + j * 2 + 1] = p1.y;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const float inv_xs = 1.0f / xs;
        int8_t qx[16];
        int qsum = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
            qx[j] = static_cast<int8_t>(qi);
            qsum += qi;
        }
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + sub * 16]) = *reinterpret_cast<const uint4*>(qx);
        if (sub == 0) {
            s_xs[a_r][a_g] = xs;
            s_xsum[a_r][a_g] = float(qsum) * xs;
        }
        __syncthreads();

        uint4 hdr_next = make_uint4(0, 0, 0, 0);
        uint4 my_q_next = make_uint4(0, 0, 0, 0);
        uint4 xv0_next = make_uint4(0, 0, 0, 0);
        uint4 xv1_next = make_uint4(0, 0, 0, 0);
        if (sb + 1 < sb_end) {
            const uint8_t* blk_n = w_row_ptr + size_t(sb + 1) * 144;
            if (b_g == 0) hdr_next = *reinterpret_cast<const uint4*>(blk_n);
            my_q_next = *reinterpret_cast<const uint4*>(blk_n + 16 + b_g * 16);
            const __nv_bfloat16* xpn = x_base + size_t((sb + 1) * 256 + a_g * 32 + sub * 16);
            xv0_next = *reinterpret_cast<const uint4*>(xpn);
            xv1_next = *reinterpret_cast<const uint4*>(xpn + 8);
        }

        const int col = wn * 16 + l16;
        #pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = wk * 2 + gg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g];
            const float dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();
        hdr = hdr_next; my_q = my_q_next; xv0 = xv0_next; xv1 = xv1_next;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red[wk][wn][lane][i] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = cta_n + wn * 16 + l16;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float tot = s_red[0][wn][lane][i] + s_red[1][wn][lane][i] + s_red[2][wn][lane][i] + s_red[3][wn][lane][i];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], tot);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = tot;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void ggml_linear_q4k_bm64_bn64_bk256_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[64][264];
    __shared__ uint8_t s_B[64][264];
    __shared__ float   s_xs[64][8];
    __shared__ float   s_xsum[64][8];
    __shared__ float   s_ds[64][8];
    __shared__ float   s_dm[64][8];

    const int cta_n = int(blockIdx.x) * 64;
    const int cta_m = int(blockIdx.y) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 2; // 0..1 (32 M-rows per warp)
    const int wn    = warp & 3;  // 0..3 (16 N-cols per warp)

    const int row   = tid >> 2; // 0..63
    const int p     = tid & 3;  // 0..3 (2 sub-blocks per thread)
    const int leader = tid & ~3;
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + row, N - 1)) * rbytes;
    const __nv_bfloat16* x_base = X_bf16 + size_t(min(cta_m + row, M - 1)) * size_t(K);

    float acc[2][8];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[mt][i] = 0.0f;
    }

    const int n_sb = K >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = w_row_ptr + size_t(sb) * 144;
        uint4 hdr = make_uint4(0, 0, 0, 0);
        if (p == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(p * 2 + 0, reinterpret_cast<const uint8_t*>(sc_u), sc0, m0);
        get_scale_min_k4(p * 2 + 1, reinterpret_cast<const uint8_t*>(sc_u), sc1, m1);
        s_ds[row][p * 2 + 0] = d * float(sc0);
        s_dm[row][p * 2 + 0] = dmin * float(m0);
        s_ds[row][p * 2 + 1] = d * float(sc1);
        s_dm[row][p * 2 + 1] = dmin * float(m1);

        const uint4 q_lo = *reinterpret_cast<const uint4*>(blk + 16 + p * 32 + 0);
        const uint4 q_hi = *reinterpret_cast<const uint4*>(blk + 16 + p * 32 + 16);
        uint4 u0, u1, u2, u3;
        u0.x = q_lo.x & 0x0F0F0F0Fu; u0.y = q_lo.y & 0x0F0F0F0Fu; u0.z = q_lo.z & 0x0F0F0F0Fu; u0.w = q_lo.w & 0x0F0F0F0Fu;
        u1.x = q_hi.x & 0x0F0F0F0Fu; u1.y = q_hi.y & 0x0F0F0F0Fu; u1.z = q_hi.z & 0x0F0F0F0Fu; u1.w = q_hi.w & 0x0F0F0F0Fu;
        u2.x = (q_lo.x >> 4) & 0x0F0F0F0Fu; u2.y = (q_lo.y >> 4) & 0x0F0F0F0Fu; u2.z = (q_lo.z >> 4) & 0x0F0F0F0Fu; u2.w = (q_lo.w >> 4) & 0x0F0F0F0Fu;
        u3.x = (q_hi.x >> 4) & 0x0F0F0F0Fu; u3.y = (q_hi.y >> 4) & 0x0F0F0F0Fu; u3.z = (q_hi.z >> 4) & 0x0F0F0F0Fu; u3.w = (q_hi.w >> 4) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(&s_B[row][p * 64 + 0])  = u0;
        *reinterpret_cast<uint4*>(&s_B[row][p * 64 + 16]) = u1;
        *reinterpret_cast<uint4*>(&s_B[row][p * 64 + 32]) = u2;
        *reinterpret_cast<uint4*>(&s_B[row][p * 64 + 48]) = u3;

        #pragma unroll
        for (int sg = 0; sg < 2; ++sg) {
            const int g = p * 2 + sg;
            const __nv_bfloat16* xp = x_base + size_t(sb * 256 + g * 32);
            const uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(xp + 8);
            const uint4 xv2 = *reinterpret_cast<const uint4*>(xp + 16);
            const uint4 xv3 = *reinterpret_cast<const uint4*>(xp + 24);
            const __nv_bfloat162* b2[4] = {
                reinterpret_cast<const __nv_bfloat162*>(&xv0),
                reinterpret_cast<const __nv_bfloat162*>(&xv1),
                reinterpret_cast<const __nv_bfloat162*>(&xv2),
                reinterpret_cast<const __nv_bfloat162*>(&xv3)
            };
            float f[32];
            float mx = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 pf = __bfloat1622float2(b2[c][j]);
                    f[c * 8 + j * 2 + 0] = pf.x;
                    f[c * 8 + j * 2 + 1] = pf.y;
                    mx = fmaxf(mx, fmaxf(fabsf(pf.x), fabsf(pf.y)));
                }
            }
            const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
            const float inv_xs = 1.0f / xs;
            int8_t qx[32];
            int qsum = 0;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
                qx[j] = static_cast<int8_t>(qi);
                qsum += qi;
            }
            *reinterpret_cast<uint4*>(&s_A[row][g * 32 + 0])  = *reinterpret_cast<const uint4*>(&qx[0]);
            *reinterpret_cast<uint4*>(&s_A[row][g * 32 + 16]) = *reinterpret_cast<const uint4*>(&qx[16]);
            s_xs[row][g] = xs;
            s_xsum[row][g] = float(qsum) * xs;
        }
        __syncthreads();

        const int col = wn * 16 + l16;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            const float ds = s_ds[col][g];
            const float dm = s_dm[col][g];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int a_row = wm * 32 + mt * 16 + l16;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[a_row][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[a_row][g * 32 + 16]));
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_loc = wm * 32 + mt * 16 + 2 * i + hi;
                    acc[mt][i] += (s_xs[m_loc][g] * ds) * float(iacc[i]) - dm * s_xsum[m_loc][g];
                }
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + wn * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = cta_m + wm * 32 + mt * 16 + 2 * i + hi;
                if (m_idx < M) {
                    Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[mt][i];
                }
            }
        }
    }
}

template <bool FUSED_SILU>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_pair_bm64_bn32_bk256_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[64][264];
    __shared__ uint8_t s_B0[32][264];
    __shared__ uint8_t s_B1[32][264];
    __shared__ float   s_xs[64][8];
    __shared__ float   s_xsum[64][8];
    __shared__ float   s_ds0[32][8], s_dm0[32][8];
    __shared__ float   s_ds1[32][8], s_dm1[32][8];

    const int cta_n = int(blockIdx.x) * 32;
    const int cta_m = int(blockIdx.y) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 M-rows per warp)
    const int wn    = warp & 1;  // 0..1 (16 N-cols per warp)

    const int b_r    = tid >> 3; // 0..31
    const int b_g    = tid & 7;  // 0..7
    const int leader = tid & ~7;
    const int n_row  = min(cta_n + b_r, N - 1);
    const uint8_t* w0_ptr = W0_dev + size_t(n_row) * rbytes;
    const uint8_t* w1_ptr = W1_dev + size_t(n_row) * rbytes;

    const int a_row = tid >> 2; // 0..63
    const int p     = tid & 3;  // 0..3
    const __nv_bfloat16* x_base = X_bf16 + size_t(min(cta_m + a_row, M - 1)) * size_t(K);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    auto load_w_tile = [&](const uint8_t* w_ptr, uint8_t s_B[32][264],
                           float s_ds[32][8], float s_dm[32][8], int sb) {
        const uint8_t* blk = w_ptr + size_t(sb) * 144;
        uint4 hdr = make_uint4(0, 0, 0, 0);
        if (b_g == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        uint8_t sc, m;
        get_scale_min_k4(b_g, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
        s_ds[b_r][b_g] = d * float(sc);
        s_dm[b_r][b_g] = dmin * float(m);

        const uint4 my_q = *reinterpret_cast<const uint4*>(blk + 16 + b_g * 16);
        uint4 other_q;
        other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
        other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
        other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
        other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
        const uint4 q0 = ((b_g & 1) == 0) ? my_q : other_q;
        const uint4 q1 = ((b_g & 1) == 0) ? other_q : my_q;
        const int shift = (b_g & 1) * 4;
        uint4 u0, u1;
        u0.x = (q0.x >> shift) & 0x0F0F0F0Fu; u0.y = (q0.y >> shift) & 0x0F0F0F0Fu;
        u0.z = (q0.z >> shift) & 0x0F0F0F0Fu; u0.w = (q0.w >> shift) & 0x0F0F0F0Fu;
        u1.x = (q1.x >> shift) & 0x0F0F0F0Fu; u1.y = (q1.y >> shift) & 0x0F0F0F0Fu;
        u1.z = (q1.z >> shift) & 0x0F0F0F0Fu; u1.w = (q1.w >> shift) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 0])  = u0;
        *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 16]) = u1;
    };

    const int n_sb = K >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        load_w_tile(w0_ptr, s_B0, s_ds0, s_dm0, sb);
        load_w_tile(w1_ptr, s_B1, s_ds1, s_dm1, sb);

        #pragma unroll
        for (int sg = 0; sg < 2; ++sg) {
            const int g = p * 2 + sg;
            const __nv_bfloat16* xp = x_base + size_t(sb * 256 + g * 32);
            const uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(xp + 8);
            const uint4 xv2 = *reinterpret_cast<const uint4*>(xp + 16);
            const uint4 xv3 = *reinterpret_cast<const uint4*>(xp + 24);
            const __nv_bfloat162* b2[4] = {
                reinterpret_cast<const __nv_bfloat162*>(&xv0),
                reinterpret_cast<const __nv_bfloat162*>(&xv1),
                reinterpret_cast<const __nv_bfloat162*>(&xv2),
                reinterpret_cast<const __nv_bfloat162*>(&xv3)
            };
            float f[32];
            float mx = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 pf = __bfloat1622float2(b2[c][j]);
                    f[c * 8 + j * 2 + 0] = pf.x;
                    f[c * 8 + j * 2 + 1] = pf.y;
                    mx = fmaxf(mx, fmaxf(fabsf(pf.x), fabsf(pf.y)));
                }
            }
            const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
            const float inv_xs = 1.0f / xs;
            int8_t qx[32];
            int qsum = 0;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
                qx[j] = static_cast<int8_t>(qi);
                qsum += qi;
            }
            *reinterpret_cast<uint4*>(&s_A[a_row][g * 32 + 0])  = *reinterpret_cast<const uint4*>(&qx[0]);
            *reinterpret_cast<uint4*>(&s_A[a_row][g * 32 + 16]) = *reinterpret_cast<const uint4*>(&qx[16]);
            s_xs[a_row][g] = xs;
            s_xsum[a_row][g] = float(qsum) * xs;
        }
        __syncthreads();

        const int a_r = wm * 16 + l16;
        const int col = wn * 16 + l16;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[a_r][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[a_r][g * 32 + 16]));
            const wmma_iu8x16_t b00 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B0[col][g * 32 + 0]));
            const wmma_iu8x16_t b01 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B0[col][g * 32 + 16]));
            const wmma_iu8x16_t b10 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B1[col][g * 32 + 0]));
            const wmma_iu8x16_t b11 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B1[col][g * 32 + 16]));
            wmma_i32x8_t iacc0 = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc0 = wmma_iu8_16x16x16(a0, b00, iacc0);
            iacc0 = wmma_iu8_16x16x16(a1, b01, iacc0);
            iacc1 = wmma_iu8_16x16x16(a0, b10, iacc1);
            iacc1 = wmma_iu8_16x16x16(a1, b11, iacc1);
            const float ds0 = s_ds0[col][g], dm0 = s_dm0[col][g];
            const float ds1 = s_ds1[col][g], dm1 = s_dm1[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_loc = wm * 16 + 2 * i + hi;
                const float xs = s_xs[m_loc][g];
                const float xsum = s_xsum[m_loc][g];
                acc0[i] += (xs * ds0) * float(iacc0[i]) - dm0 * xsum;
                acc1[i] += (xs * ds1) * float(iacc1[i]) - dm1 * xsum;
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + wn * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = cta_m + wm * 16 + 2 * i + hi;
            if (m_idx < M) {
                const size_t off = size_t(m_idx) * size_t(N) + size_t(n0);
                if constexpr (FUSED_SILU) {
                    const float g = acc0[i];
                    const float silu_g = g / (1.0f + __expf(-g));
                    out_bf16[off] = __float2bfloat16(silu_g * acc1[i]);
                } else {
                    Y0_f32[off] = acc0[i];
                    Y1_f32[off] = acc1[i];
                }
            }
        }
    }
}

template <bool SPLIT_K>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_bm16_bn64_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][72];
    __shared__ uint8_t s_B[64][72];
    __shared__ float   s_xs[16][2];
    __shared__ float   s_xsum[16][2];
    __shared__ float   s_ds[64][2];
    __shared__ float   s_dm[64][2];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int b_g = tid & 1;
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    int k_start = 0, k_end = K;
    if constexpr (SPLIT_K) {
        const int k_chunks = K >> 6;
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        k_start = ((sid * k_chunks) / ns) << 6;
        k_end   = (((sid + 1) * k_chunks) / ns) << 6;
    }

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        float ds_v = 0.0f, dm_v = 0.0f;
        dequant_q4k_pair_u4_to_u8_lds(w_row_ptr, k0, b_g, &s_B[b_r][b_g * 32], ds_v, dm_v);
        s_ds[b_r][b_g] = ds_v;
        s_dm[b_r][b_g] = dm_v;
        quant_x_bf16_to_i8_lds(X_bf16, M, K, k0, tid, s_A, s_xs, s_xsum);
        __syncthreads();

        const int col = warp * 16 + l16;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g];
            const float dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc[i]);
                else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
            }
        }
    }
}

__global__ __launch_bounds__(256)
void ggml_q4k_gate_up_silu_bm16_bn32_bk256_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][272];
    __shared__ uint8_t s_B[32][272];
    __shared__ float   s_xs[16][8];
    __shared__ float   s_xsum[16][8];
    __shared__ float   s_ds[32][8];
    __shared__ float   s_dm[32][8];
    __shared__ float   s_red[4][2][32][8];

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;

    const int b_r = tid >> 3;
    const int b_g = tid & 7;
    const int leader = tid & ~7;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* wg_row = W_gate + size_t(gr) * rbytes;
    const uint8_t* wu_row = W_up   + size_t(gr) * rbytes;

    const int mg  = tid >> 1;
    const int sub = tid & 1;
    const int a_r = mg >> 3;
    const int a_g = mg & 7;
    const __nv_bfloat16* x_base = X_bf16 + size_t(min(a_r, M - 1)) * size_t(K);

    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        // 1) Quantize X [16, 256] + load W_gate [32, 256]
        const __nv_bfloat16* xp = x_base + size_t(sb * 256 + a_g * 32 + sub * 16);
        const uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(xp + 8);
        const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        float f[16];
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 p0 = __bfloat1622float2(b2_0[j]);
            const float2 p1 = __bfloat1622float2(b2_1[j]);
            f[j * 2 + 0] = p0.x; f[j * 2 + 1] = p0.y;
            f[8 + j * 2 + 0] = p1.x; f[8 + j * 2 + 1] = p1.y;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const float inv_xs = 1.0f / xs;
        int8_t qx[16];
        int qsum = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
            qx[j] = static_cast<int8_t>(qi);
            qsum += qi;
        }
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + sub * 16]) = *reinterpret_cast<const uint4*>(qx);
        if (sub == 0) {
            s_xs[a_r][a_g] = xs;
            s_xsum[a_r][a_g] = float(qsum) * xs;
        }

        const uint8_t* blk_g = wg_row + size_t(sb) * 144;
        const uint8_t* blk_u = wu_row + size_t(sb) * 144;
        uint4 hdr_g = make_uint4(0, 0, 0, 0);
        uint4 hdr_u = make_uint4(0, 0, 0, 0);
        if (b_g == 0) {
            hdr_g = *reinterpret_cast<const uint4*>(blk_g);
            hdr_u = *reinterpret_cast<const uint4*>(blk_u);
        }
        const uint4 my_qg = *reinterpret_cast<const uint4*>(blk_g + 16 + b_g * 16);
        const uint4 my_qu = *reinterpret_cast<const uint4*>(blk_u + 16 + b_g * 16);

        auto unpack_sb_u8 = [&](uint4 hdr, const uint4& my_q) {
            hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
            hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
            hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
            hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
            const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
            const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
            uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
            uint8_t sc, m;
            get_scale_min_k4(b_g, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
            s_ds[b_r][b_g] = d * float(sc);
            s_dm[b_r][b_g] = dmin * float(m);

            uint4 other_q;
            other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
            other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
            other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
            other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
            const uint4 q0 = ((b_g & 1) == 0) ? my_q : other_q;
            const uint4 q1 = ((b_g & 1) == 0) ? other_q : my_q;
            const int shift = (b_g & 1) * 4;
            uint4 u0, u1;
            u0.x = (q0.x >> shift) & 0x0F0F0F0Fu; u0.y = (q0.y >> shift) & 0x0F0F0F0Fu;
            u0.z = (q0.z >> shift) & 0x0F0F0F0Fu; u0.w = (q0.w >> shift) & 0x0F0F0F0Fu;
            u1.x = (q1.x >> shift) & 0x0F0F0F0Fu; u1.y = (q1.y >> shift) & 0x0F0F0F0Fu;
            u1.z = (q1.z >> shift) & 0x0F0F0F0Fu; u1.w = (q1.w >> shift) & 0x0F0F0F0Fu;
            *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 0])  = u0;
            *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 16]) = u1;
        };

        unpack_sb_u8(hdr_g, my_qg);
        __syncthreads();

        const int col = wn * 16 + l16;
        #pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = wk * 2 + gg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g], dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc_g[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();

        // 2) Unpack prefetched W_up [32, 256] from registers into shared s_B
        unpack_sb_u8(hdr_u, my_qu);
        __syncthreads();

        #pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = wk * 2 + gg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g], dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc_u[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();
    }

    float g_tot[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_red[wk][wn][lane][i] = acc_g[i];
    __syncthreads();
    if (wk == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            g_tot[i] = s_red[0][wn][lane][i] + s_red[1][wn][lane][i] +
                       s_red[2][wn][lane][i] + s_red[3][wn][lane][i];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_red[wk][wn][lane][i] = acc_u[i];
    __syncthreads();

    if (wk == 0) {
        const int n0 = cta_n + wn * 16 + l16;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float g = g_tot[i];
                    const float u = s_red[0][wn][lane][i] + s_red[1][wn][lane][i] +
                                    s_red[2][wn][lane][i] + s_red[3][wn][lane][i];
                    const float silu = g / (1.0f + __expf(-g));
                    out_bf16[size_t(m_idx) * size_t(N) + size_t(n0)] = __float2bfloat16(silu * u);
                }
            }
        }
    }
}

__global__ __launch_bounds__(128)
void ggml_q4k_gate_up_silu_bm16_bn64_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][72];
    __shared__ uint8_t s_Bg[64][72];
    __shared__ uint8_t s_Bu[64][72];
    __shared__ float   s_xs[16][2];
    __shared__ float   s_xsum[16][2];
    __shared__ float   s_dsg[64][2], s_dmg[64][2];
    __shared__ float   s_dsu[64][2], s_dmu[64][2];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int b_g = tid & 1;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* wg_row = W_gate + size_t(gr) * rbytes;
    const uint8_t* wu_row = W_up   + size_t(gr) * rbytes;

    float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 64) {
        float dsg = 0, dmg = 0, dsu = 0, dmu = 0;
        dequant_q4k_pair_u4_to_u8_lds(wg_row, k0, b_g, &s_Bg[b_r][b_g * 32], dsg, dmg);
        dequant_q4k_pair_u4_to_u8_lds(wu_row, k0, b_g, &s_Bu[b_r][b_g * 32], dsu, dmu);
        s_dsg[b_r][b_g] = dsg; s_dmg[b_r][b_g] = dmg;
        s_dsu[b_r][b_g] = dsu; s_dmu[b_r][b_g] = dmu;
        quant_x_bf16_to_i8_lds(X_bf16, M, K, k0, tid, s_A, s_xs, s_xsum);
        __syncthreads();

        const int col = warp * 16 + l16;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const wmma_iu8x16_t a0  = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t a1  = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t bg0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_Bg[col][g * 32 + 0]));
            const wmma_iu8x16_t bg1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_Bg[col][g * 32 + 16]));
            const wmma_iu8x16_t bu0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_Bu[col][g * 32 + 0]));
            const wmma_iu8x16_t bu1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_Bu[col][g * 32 + 16]));
            wmma_i32x8_t ig = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_i32x8_t iu = {0, 0, 0, 0, 0, 0, 0, 0};
            ig = wmma_iu8_16x16x16(a0, bg0, ig);
            ig = wmma_iu8_16x16x16(a1, bg1, ig);
            iu = wmma_iu8_16x16x16(a0, bu0, iu);
            iu = wmma_iu8_16x16x16(a1, bu1, iu);
            const float dsg_c = s_dsg[col][g], dmg_c = s_dmg[col][g];
            const float dsu_c = s_dsu[col][g], dmu_c = s_dmu[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                const float xs_m = s_xs[m_idx][g], xsum_m = s_xsum[m_idx][g];
                acc_g[i] += (xs_m * dsg_c) * float(ig[i]) - dmg_c * xsum_m;
                acc_u[i] += (xs_m * dsu_c) * float(iu[i]) - dmu_c * xsum_m;
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                const float g = acc_g[i];
                const float silu = g / (1.0f + __expf(-g));
                out_bf16[size_t(m_idx) * size_t(N) + size_t(n0)] = __float2bfloat16(silu * acc_u[i]);
            }
        }
    }
}

template <uint32_t TYPE, bool SPLIT_K>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_bm16_bn64_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[16][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1; // 0..63
    const int b_g = tid & 1;  // 0..1
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;
    __nv_bfloat16* s_B_dst = &s_B[b_r][b_g * 32];

    const int a_r  = tid >> 3; // 0..15
    const int a_k8 = tid & 7;  // 0..7
    const uint4* x_row = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(a_r, M - 1)) * size_t(K));

    wmma_f32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    int k_start = 0;
    int k_end = K;
    if constexpr (SPLIT_K) {
        const int k_chunks = K >> 6;
        const int sid = int(blockIdx.y);
        const int ns  = int(gridDim.y);
        k_start = ((sid * k_chunks) / ns) << 6;
        k_end   = (((sid + 1) * k_chunks) / ns) << 6;
    }

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
            if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, s_B_dst);
            } else {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, s_B_dst);
            }
        } else {
            float vals[32];
            dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
            store_f32x32_to_bf16_lds(vals, s_B_dst);
        }
        *reinterpret_cast<uint4*>(&s_A[a_r][a_k8 * 8]) = x_row[(k0 >> 3) + a_k8];
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_bf16x16_t a = ld_bf16x16_wmma(&s_A[l16][ks * 16]);
            const wmma_bf16x16_t b = ld_bf16x16_wmma(&s_B[warp * 16 + l16][ks * 16]);
            acc = wmma_bf16_16x16x16(a, b, acc);
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) {
                    atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc[i]);
                } else {
                    Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
                }
            }
        }
    }
}


template <uint32_t TYPE, bool SPLIT_K>
__global__ __launch_bounds__(64)
void ggml_linear_q4k_pair_bm16_bn32_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[16][K_STRIDE];
    __shared__ __nv_bfloat16 s_B0[32][K_STRIDE];
    __shared__ __nv_bfloat16 s_B1[32][K_STRIDE];

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int b_g = tid & 1;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* w0_row = W0_dev + size_t(gr) * rbytes;
    const uint8_t* w1_row = W1_dev + size_t(gr) * rbytes;

    const int a_r0 = tid >> 2;
    const int a_k8 = (tid & 3) * 2;
    const uint4* x_row = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    int k_start = 0;
    int k_end = K;
    if constexpr (SPLIT_K) {
        const int k_chunks = K >> 6;
        const int sid = int(blockIdx.y);
        const int ns  = int(gridDim.y);
        k_start = ((sid * k_chunks) / ns) << 6;
        k_end   = (((sid + 1) * k_chunks) / ns) << 6;
    }

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
            if ((reinterpret_cast<uintptr_t>(w0_row) & 15u) == 0 &&
                (reinterpret_cast<uintptr_t>(w1_row) & 15u) == 0) {
                dequant_q4k_pair_u4_to_bf16_lds(w0_row, k0, b_g, &s_B0[b_r][b_g * 32]);
                dequant_q4k_pair_u4_to_bf16_lds(w1_row, k0, b_g, &s_B1[b_r][b_g * 32]);
            } else {
                float v0[32], v1[32];
                dequant_group32<TYPE>(w0_row, (k0 >> 5) + b_g, v0);
                dequant_group32<TYPE>(w1_row, (k0 >> 5) + b_g, v1);
                store_f32x32_to_bf16_lds(v0, &s_B0[b_r][b_g * 32]);
                store_f32x32_to_bf16_lds(v1, &s_B1[b_r][b_g * 32]);
            }
        } else {
            float v0[32], v1[32];
            dequant_group32<TYPE>(w0_row, (k0 >> 5) + b_g, v0);
            dequant_group32<TYPE>(w1_row, (k0 >> 5) + b_g, v1);
            store_f32x32_to_bf16_lds(v0, &s_B0[b_r][b_g * 32]);
            store_f32x32_to_bf16_lds(v1, &s_B1[b_r][b_g * 32]);
        }
        const int k8 = (k0 >> 3) + a_k8;
        *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8])       = x_row[k8];
        *reinterpret_cast<uint4*>(&s_A[a_r0][(a_k8 + 1) * 8]) = x_row[k8 + 1];
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[l16][ks * 16]);
            const wmma_bf16x16_t b0 = ld_bf16x16_wmma(&s_B0[warp * 16 + l16][ks * 16]);
            const wmma_bf16x16_t b1 = ld_bf16x16_wmma(&s_B1[warp * 16 + l16][ks * 16]);
            acc0 = wmma_bf16_16x16x16(a, b0, acc0);
            acc1 = wmma_bf16_16x16x16(a, b1, acc1);
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) {
                    atomicAdd(&Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc0[i]);
                    atomicAdd(&Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc1[i]);
                } else {
                    Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc0[i];
                    Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc1[i];
                }
            }
        }
    }
}

__global__ __launch_bounds__(128)
void ggml_q4k_gate_up_silu_bm16_bn64_sharedb_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[16][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int b_g = tid & 1;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* wg_row = W_gate + size_t(gr) * rbytes;
    const uint8_t* wu_row = W_up   + size_t(gr) * rbytes;
    __nv_bfloat16* s_B_dst = &s_B[b_r][b_g * 32];

    const int a_r  = tid >> 3;
    const int a_k8 = tid & 7;
    const uint4* x_row = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(a_r, M - 1)) * size_t(K));

    wmma_f32x8_t acc_g = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t acc_u = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 64) {
        if ((reinterpret_cast<uintptr_t>(wg_row) & 15u) == 0) {
            dequant_q4k_pair_u4_to_bf16_lds(wg_row, k0, b_g, s_B_dst);
        } else {
            float vg[32];
            dequant_group32<uint32_t(GgmlType::Q4_K)>(wg_row, (k0 >> 5) + b_g, vg);
            store_f32x32_to_bf16_lds(vg, s_B_dst);
        }
        *reinterpret_cast<uint4*>(&s_A[a_r][a_k8 * 8]) = x_row[(k0 >> 3) + a_k8];
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[l16][ks * 16]);
            const wmma_bf16x16_t bg = ld_bf16x16_wmma(&s_B[warp * 16 + l16][ks * 16]);
            acc_g = wmma_bf16_16x16x16(a, bg, acc_g);
        }
        __syncthreads();

        if ((reinterpret_cast<uintptr_t>(wu_row) & 15u) == 0) {
            dequant_q4k_pair_u4_to_bf16_lds(wu_row, k0, b_g, s_B_dst);
        } else {
            float vu[32];
            dequant_group32<uint32_t(GgmlType::Q4_K)>(wu_row, (k0 >> 5) + b_g, vu);
            store_f32x32_to_bf16_lds(vu, s_B_dst);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[l16][ks * 16]);
            const wmma_bf16x16_t bu = ld_bf16x16_wmma(&s_B[warp * 16 + l16][ks * 16]);
            acc_u = wmma_bf16_16x16x16(a, bu, acc_u);
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                const float g = acc_g[i];
                const float silu = g / (1.0f + __expf(-g));
                out_bf16[size_t(m_idx) * size_t(N) + size_t(n0)] = __float2bfloat16(silu * acc_u[i]);
            }
        }
    }
}

} // namespace

template <bool SPLIT_K>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_pair_bm16_bn64_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][72];
    __shared__ uint8_t s_B0[64][72];
    __shared__ uint8_t s_B1[64][72];
    __shared__ float   s_xs[16][2];
    __shared__ float   s_xsum[16][2];
    __shared__ float   s_ds0[64][2], s_dm0[64][2];
    __shared__ float   s_ds1[64][2], s_dm1[64][2];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r = tid >> 1;
    const int b_g = tid & 1;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* w0_row = W0_dev + size_t(gr) * rbytes;
    const uint8_t* w1_row = W1_dev + size_t(gr) * rbytes;

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    int k_start = 0, k_end = K;
    if constexpr (SPLIT_K) {
        const int k_chunks = K >> 6;
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        k_start = ((sid * k_chunks) / ns) << 6;
        k_end   = (((sid + 1) * k_chunks) / ns) << 6;
    }

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        float ds0 = 0, dm0 = 0, ds1 = 0, dm1 = 0;
        dequant_q4k_pair_u4_to_u8_lds(w0_row, k0, b_g, &s_B0[b_r][b_g * 32], ds0, dm0);
        dequant_q4k_pair_u4_to_u8_lds(w1_row, k0, b_g, &s_B1[b_r][b_g * 32], ds1, dm1);
        s_ds0[b_r][b_g] = ds0; s_dm0[b_r][b_g] = dm0;
        s_ds1[b_r][b_g] = ds1; s_dm1[b_r][b_g] = dm1;
        quant_x_bf16_to_i8_lds(X_bf16, M, K, k0, tid, s_A, s_xs, s_xsum);
        __syncthreads();

        const int col = warp * 16 + l16;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const wmma_iu8x16_t a0  = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t a1  = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b00 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B0[col][g * 32 + 0]));
            const wmma_iu8x16_t b01 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B0[col][g * 32 + 16]));
            const wmma_iu8x16_t b10 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B1[col][g * 32 + 0]));
            const wmma_iu8x16_t b11 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B1[col][g * 32 + 16]));
            wmma_i32x8_t i0 = {0, 0, 0, 0, 0, 0, 0, 0};
            wmma_i32x8_t i1 = {0, 0, 0, 0, 0, 0, 0, 0};
            i0 = wmma_iu8_16x16x16(a0, b00, i0);
            i0 = wmma_iu8_16x16x16(a1, b01, i0);
            i1 = wmma_iu8_16x16x16(a0, b10, i1);
            i1 = wmma_iu8_16x16x16(a1, b11, i1);
            const float d0 = s_ds0[col][g], m0 = s_dm0[col][g];
            const float d1 = s_ds1[col][g], m1 = s_dm1[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                const float xs_m = s_xs[m_idx][g], xsum_m = s_xsum[m_idx][g];
                acc0[i] += (xs_m * d0) * float(i0[i]) - m0 * xsum_m;
                acc1[i] += (xs_m * d1) * float(i1[i]) - m1 * xsum_m;
            }
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) {
                    atomicAdd(&Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc0[i]);
                    atomicAdd(&Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc1[i]);
                } else {
                    Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc0[i];
                    Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc1[i];
                }
            }
        }
    }
}

__global__ __launch_bounds__(128)
void ggml_linear_bf16_bm16_bn64_gfx11_kernel(
    const __nv_bfloat16* __restrict__ W_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[16][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r  = tid >> 1; // 0..63
    const int b_k8 = (tid & 1) * 4; // 0 or 4
    const uint4* w_row = reinterpret_cast<const uint4*>(W_dev + size_t(min(cta_n + b_r, N - 1)) * size_t(K));

    const int a_r  = tid >> 3;
    const int a_k8 = tid & 7;
    const uint4* x_row = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(a_r, M - 1)) * size_t(K));

    wmma_f32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 64) {
        const int wk8 = (k0 >> 3) + b_k8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            *reinterpret_cast<uint4*>(&s_B[b_r][(b_k8 + j) * 8]) = w_row[wk8 + j];
        }
        *reinterpret_cast<uint4*>(&s_A[a_r][a_k8 * 8]) = x_row[(k0 >> 3) + a_k8];
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const wmma_bf16x16_t a = ld_bf16x16_wmma(&s_A[l16][ks * 16]);
            const wmma_bf16x16_t b = ld_bf16x16_wmma(&s_B[warp * 16 + l16][ks * 16]);
            acc = wmma_bf16_16x16x16(a, b, acc);
        }
        __syncthreads();
    }

    const int n0 = cta_n + warp * 16 + l16;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
            }
        }
    }
}

void launch_linear_bf16_bm16_gfx11_impl(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream)
{
    dim3 grid((N + 63) / 64);
    ggml_linear_bf16_bm16_bn64_gfx11_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(W_dev), x_bf16, y_f32, M, N, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <bool SPLIT_K>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_pair_bm16_bn32_bk256_w4a8_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][272];
    __shared__ uint8_t s_B[32][272];
    __shared__ float   s_xs[16][8];
    __shared__ float   s_xsum[16][8];
    __shared__ float   s_ds[32][8];
    __shared__ float   s_dm[32][8];
    __shared__ float   s_red0[4][2][32][8];
    __shared__ float   s_red1[4][2][32][8];

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;

    const int b_r = tid >> 3;
    const int b_g = tid & 7;
    const int leader = tid & ~7;
    const int gr  = min(cta_n + b_r, N - 1);
    const uint8_t* w0_row = W0_dev + size_t(gr) * rbytes;
    const uint8_t* w1_row = W1_dev + size_t(gr) * rbytes;

    const int mg  = tid >> 1;
    const int sub = tid & 1;
    const int a_r = mg >> 3;
    const int a_g = mg & 7;
    const __nv_bfloat16* x_base = X_bf16 + size_t(min(a_r, M - 1)) * size_t(K);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const __nv_bfloat16* xp = x_base + size_t(sb * 256 + a_g * 32 + sub * 16);
        const uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
        const uint4 xv1 = *reinterpret_cast<const uint4*>(xp + 8);
        const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        float f[16];
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 p0 = __bfloat1622float2(b2_0[j]);
            const float2 p1 = __bfloat1622float2(b2_1[j]);
            f[j * 2 + 0] = p0.x; f[j * 2 + 1] = p0.y;
            f[8 + j * 2 + 0] = p1.x; f[8 + j * 2 + 1] = p1.y;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const float inv_xs = 1.0f / xs;
        int8_t qx[16];
        int qsum = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int qi = max(-127, min(127, __float2int_rn(f[j] * inv_xs)));
            qx[j] = static_cast<int8_t>(qi);
            qsum += qi;
        }
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + sub * 16]) = *reinterpret_cast<const uint4*>(qx);
        if (sub == 0) {
            s_xs[a_r][a_g] = xs;
            s_xsum[a_r][a_g] = float(qsum) * xs;
        }

        auto load_sb_u8 = [&](const uint8_t* w_row) {
            const uint8_t* blk = w_row + size_t(sb) * 144;
            uint4 hdr = make_uint4(0, 0, 0, 0);
            if (b_g == 0) hdr = *reinterpret_cast<const uint4*>(blk);
            hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
            hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
            hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
            hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
            const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
            const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
            uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
            uint8_t sc, m;
            get_scale_min_k4(b_g, reinterpret_cast<const uint8_t*>(sc_u), sc, m);
            s_ds[b_r][b_g] = d * float(sc);
            s_dm[b_r][b_g] = dmin * float(m);

            const uint4 my_q = *reinterpret_cast<const uint4*>(blk + 16 + b_g * 16);
            uint4 other_q;
            other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
            other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
            other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
            other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
            const uint4 q0 = ((b_g & 1) == 0) ? my_q : other_q;
            const uint4 q1 = ((b_g & 1) == 0) ? other_q : my_q;
            const int shift = (b_g & 1) * 4;
            uint4 u0, u1;
            u0.x = (q0.x >> shift) & 0x0F0F0F0Fu; u0.y = (q0.y >> shift) & 0x0F0F0F0Fu;
            u0.z = (q0.z >> shift) & 0x0F0F0F0Fu; u0.w = (q0.w >> shift) & 0x0F0F0F0Fu;
            u1.x = (q1.x >> shift) & 0x0F0F0F0Fu; u1.y = (q1.y >> shift) & 0x0F0F0F0Fu;
            u1.z = (q1.z >> shift) & 0x0F0F0F0Fu; u1.w = (q1.w >> shift) & 0x0F0F0F0Fu;
            *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 0])  = u0;
            *reinterpret_cast<uint4*>(&s_B[b_r][b_g * 32 + 16]) = u1;
        };

        load_sb_u8(w0_row);
        __syncthreads();

        const int col = wn * 16 + l16;
        #pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = wk * 2 + gg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g], dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc0[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();

        load_sb_u8(w1_row);
        __syncthreads();

        #pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            const int g = wk * 2 + gg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g], dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                acc1[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red0[wk][wn][lane][i] = acc0[i];
        s_red1[wk][wn][lane][i] = acc1[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = cta_n + wn * 16 + l16;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float t0 = s_red0[0][wn][lane][i] + s_red0[1][wn][lane][i] +
                                     s_red0[2][wn][lane][i] + s_red0[3][wn][lane][i];
                    const float t1 = s_red1[0][wn][lane][i] + s_red1[1][wn][lane][i] +
                                     s_red1[2][wn][lane][i] + s_red1[3][wn][lane][i];
                    if constexpr (SPLIT_K) {
                        atomicAdd(&Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)], t0);
                        atomicAdd(&Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)], t1);
                    } else {
                        Y0_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = t0;
                        Y1_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = t1;
                    }
                }
            }
        }
    }
}

template <uint32_t TYPE>
void launch_linear_pair_wmma_gfx11_impl(
    const void* W0_dev, const void* W1_dev, const __nv_bfloat16* x_bf16,
    float* y0_f32, float* y1_f32, int M, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    if (M <= 16) {
        if (TYPE == uint32_t(GgmlType::Q4_K) &&
            ((reinterpret_cast<uintptr_t>(W0_dev) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(W1_dev) & 15u) == 0) &&
            ((rb & 15u) == 0) &&
            (std::getenv("NEFON_NO_W4A8") == nullptr)) {
            if ((K & 255) == 0 && (std::getenv("NEFON_NO_BK256") == nullptr)) {
                const int gx32 = (N + 31) / 32;
                const int n_sb = K >> 8;
                const int sk = (gx32 < 192 && n_sb >= 4) ? std::min(4, std::max(1, 384 / gx32)) : 1;
                if (sk > 1) {
                    HF_CUDA_CHECK(cudaMemsetAsync(y0_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                    HF_CUDA_CHECK(cudaMemsetAsync(y1_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                    dim3 grid(gx32, sk);
                    ggml_linear_q4k_pair_bm16_bn32_bk256_w4a8_gfx11_kernel<true><<<grid, 256, 0, stream>>>(
                        static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
                        x_bf16, y0_f32, y1_f32, M, N, K, rb);
                } else {
                    dim3 grid(gx32);
                    ggml_linear_q4k_pair_bm16_bn32_bk256_w4a8_gfx11_kernel<false><<<grid, 256, 0, stream>>>(
                        static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
                        x_bf16, y0_f32, y1_f32, M, N, K, rb);
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return;
            }
            const int gx = (N + 63) / 64;
            const int k_chunks = K >> 6;
            const int split_k = (gx < 256 && k_chunks >= 8) ? std::min(8, std::max(1, 256 / gx)) : 1;
            if (split_k > 1) {
                HF_CUDA_CHECK(cudaMemsetAsync(y0_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                HF_CUDA_CHECK(cudaMemsetAsync(y1_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                dim3 grid(gx, split_k);
                ggml_linear_q4k_pair_bm16_bn64_w4a8_gfx11_kernel<true><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
                    x_bf16, y0_f32, y1_f32, M, N, K, rb);
            } else {
                dim3 grid(gx);
                ggml_linear_q4k_pair_bm16_bn64_w4a8_gfx11_kernel<false><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
                    x_bf16, y0_f32, y1_f32, M, N, K, rb);
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
        const int gx = (N + 31) / 32;
        const int k_chunks = K >> 6;
        const int split_k = (gx < 256 && k_chunks >= 8) ? std::min(8, std::max(1, 256 / gx)) : 1;
        if (split_k > 1) {
            HF_CUDA_CHECK(cudaMemsetAsync(y0_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            HF_CUDA_CHECK(cudaMemsetAsync(y1_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            dim3 grid(gx, split_k);
            ggml_linear_q4k_pair_bm16_bn32_gfx11_kernel<TYPE, true><<<grid, 64, 0, stream>>>(
                static_cast<const uint8_t*>(W0_dev),
                static_cast<const uint8_t*>(W1_dev),
                x_bf16, y0_f32, y1_f32, M, N, K, rb);
        } else {
            dim3 grid(gx);
            ggml_linear_q4k_pair_bm16_bn32_gfx11_kernel<TYPE, false><<<grid, 64, 0, stream>>>(
                static_cast<const uint8_t*>(W0_dev),
                static_cast<const uint8_t*>(W1_dev),
                x_bf16, y0_f32, y1_f32, M, N, K, rb);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    ggml_linear_pair_wmma_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(W0_dev),
        static_cast<const uint8_t*>(W1_dev),
        x_bf16, y0_f32, y1_f32, M, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_linear_wmma_gfx11_impl(
    const void* W_dev, const __nv_bfloat16* x_bf16, float* y_f32,
    int M, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    if (M <= 16) {
        const int gx = (N + 63) / 64;
        const int k_chunks = K >> 6;
        const int split_k = (gx < 256 && k_chunks >= 8) ? std::min(8, std::max(1, 256 / gx)) : 1;
        const bool use_w4a8 = (TYPE == uint32_t(GgmlType::Q4_K)) &&
                              ((reinterpret_cast<uintptr_t>(W_dev) & 15u) == 0) &&
                              ((rb & 15u) == 0) &&
                              (std::getenv("NEFON_NO_W4A8") == nullptr);
        if (use_w4a8) {
            if ((K & 255) == 0 && (std::getenv("NEFON_NO_BK256") == nullptr)) {
                const int gx32 = (N + 31) / 32;
                const int n_sb = K >> 8;
                const int sk = (gx32 < 192 && n_sb >= 4) ? std::min(4, std::max(1, 384 / gx32)) : 1;
                if (sk > 1) {
                    HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                    dim3 grid(gx32, sk);
                    ggml_linear_q4k_bm16_bn32_bk256_w4a8_gfx11_kernel<true><<<grid, 256, 0, stream>>>(
                        static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
                } else {
                    dim3 grid(gx32);
                    ggml_linear_q4k_bm16_bn32_bk256_w4a8_gfx11_kernel<false><<<grid, 256, 0, stream>>>(
                        static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return;
            }
            if (split_k > 1) {
                HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
                dim3 grid(gx, split_k);
                ggml_linear_q4k_bm16_bn64_w4a8_gfx11_kernel<true><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
            } else {
                dim3 grid(gx);
                ggml_linear_q4k_bm16_bn64_w4a8_gfx11_kernel<false><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
        if (split_k > 1) {
            HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            dim3 grid(gx, split_k);
            ggml_linear_q4k_bm16_bn64_gfx11_kernel<TYPE, true><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
        } else {
            dim3 grid(gx);
            ggml_linear_q4k_bm16_bn64_gfx11_kernel<TYPE, false><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    if (N >= 1024) {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        ggml_linear_wmma_bn128_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        ggml_linear_wmma_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_dev), x_bf16, y_f32, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void ggml_q4k_gate_up_silu_wmma_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bg[32][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bu[32][K_STRIDE];

    const int cta_m = int(blockIdx.y) * 64;
    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 rows of M each -> 64)
    const int wn    = warp & 1;  // 0..1 (16 cols of N each -> 32)

    const uint8_t* w_row_ptr = nullptr;
    int b_r = 0, b_g = 0;
    if (tid < 128) {
        const bool is_up = (tid >= 64);
        const int t64 = tid & 63;
        b_r = t64 >> 1; // 0..31
        b_g = t64 & 1;  // 0..1
        const int gr = min(cta_n + b_r, N - 1);
        w_row_ptr = (is_up ? W_up : W_gate) + size_t(gr) * rbytes;
    }

    const int t128 = tid & 127;
    const int a_r0 = t128 >> 3; // 0..15
    const int a_k8 = t128 & 7;  // 0..7
    const uint4* x_rows[4];
    if (tid >= 128) {
        #pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
            const int mr = min(cta_m + t4 * 16 + a_r0, M - 1);
            x_rows[t4] = reinterpret_cast<const uint4*>(X_bf16 + size_t(mr) * size_t(K));
        }
    }

    wmma_f32x8_t g_acc = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t u_acc = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 64) {
        if (tid < 128) {
            __nv_bfloat16* dst = (tid < 64) ? &s_Bg[b_r][b_g * 32] : &s_Bu[b_r][b_g * 32];
            if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, dst);
            } else {
                float vals[32];
                dequant_group32<uint32_t(GgmlType::Q4_K)>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, dst);
            }
        } else {
            const int k8_off = (k0 >> 3) + a_k8;
            #pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                *reinterpret_cast<uint4*>(&s_A[t4 * 16 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
            }
        }
        __syncthreads();

        if (cta_m + wm * 16 < M && cta_n + wn * 16 < N) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                const wmma_bf16x16_t bg = ld_bf16x16_wmma(&s_Bg[wn * 16 + l16][ks * 16]);
                const wmma_bf16x16_t bu = ld_bf16x16_wmma(&s_Bu[wn * 16 + l16][ks * 16]);
                g_acc = wmma_bf16_16x16x16(a, bg, g_acc);
                u_acc = wmma_bf16_16x16x16(a, bu, u_acc);
            }
        }
        __syncthreads();
    }

    const int n_idx = cta_n + wn * 16 + l16;
    if (n_idx < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = cta_m + wm * 16 + 2 * i + hi;
            if (m_idx < M) {
                const float g = g_acc[i];
                const float act = (g / (1.0f + __expf(-g))) * u_acc[i];
                out_bf16[size_t(m_idx) * size_t(N) + size_t(n_idx)] = __float2bfloat16(act);
            }
        }
    }
}

__global__ __launch_bounds__(256)
void ggml_q4k_gate_up_silu_wmma_bn64_gfx11_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K, size_t rbytes)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bg[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bu[64][K_STRIDE];

    const int cta_m = int(blockIdx.y) * 64;
    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = warp >> 1; // 0..3 (16 rows of M each -> 64)
    const int wn    = warp & 1;  // 0..1 (32 cols of N each -> 64)

    const int t128 = tid & 127;
    const int b_r  = t128 >> 1; // 0..63
    const int b_g  = t128 & 1;  // 0..1
    const uint8_t* w_base = (tid < 128) ? W_gate : W_up;
    const uint8_t* w_row_ptr = w_base + size_t(min(cta_n + b_r, N - 1)) * rbytes;
    __nv_bfloat16* s_B_dst = (tid < 128) ? &s_Bg[b_r][b_g * 32] : &s_Bu[b_r][b_g * 32];

    const int a_r0 = tid >> 3; // 0..31
    const int a_k8 = tid & 7;  // 0..7
    const uint4* x_row0 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + a_r0, M - 1)) * size_t(K));
    const uint4* x_row1 = reinterpret_cast<const uint4*>(X_bf16 + size_t(min(cta_m + 32 + a_r0, M - 1)) * size_t(K));

    wmma_f32x8_t g_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t g_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t u_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_f32x8_t u_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const bool q4k_fast = ((reinterpret_cast<uintptr_t>(W_gate) & 15u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W_up) & 15u) == 0) &&
                          ((rbytes & 15u) == 0);
    if (q4k_fast) {
        uint4 hdr, my_q, xv0, xv1;
        if (0 < K) {
            prefetch_q4k_pair_u4(w_row_ptr, 0, b_g, hdr, my_q);
            xv0 = x_row0[a_k8];
            xv1 = x_row1[a_k8];
            unpack_q4k_pair_u4_to_bf16_lds(0, b_g, hdr, my_q, s_B_dst);
            *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0;
            *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1;
            __syncthreads();
        }
        for (int k0 = 0; k0 < K; k0 += 64) {
            uint4 hdr_n, my_q_n, xv0_n, xv1_n;
            if (k0 + 64 < K) {
                prefetch_q4k_pair_u4(w_row_ptr, k0 + 64, b_g, hdr_n, my_q_n);
                const int k8_off = ((k0 + 64) >> 3) + a_k8;
                xv0_n = x_row0[k8_off];
                xv1_n = x_row1[k8_off];
            }
            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a   = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bg0 = ld_bf16x16_wmma(&s_Bg[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t bg1 = ld_bf16x16_wmma(&s_Bg[wn * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bu0 = ld_bf16x16_wmma(&s_Bu[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t bu1 = ld_bf16x16_wmma(&s_Bu[wn * 32 + 16 + l16][ks * 16]);
                    g_acc0 = wmma_bf16_16x16x16(a, bg0, g_acc0);
                    g_acc1 = wmma_bf16_16x16x16(a, bg1, g_acc1);
                    u_acc0 = wmma_bf16_16x16x16(a, bu0, u_acc0);
                    u_acc1 = wmma_bf16_16x16x16(a, bu1, u_acc1);
                }
            }
            __syncthreads();
            if (k0 + 64 < K) {
                unpack_q4k_pair_u4_to_bf16_lds(k0 + 64, b_g, hdr_n, my_q_n, s_B_dst);
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = xv0_n;
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = xv1_n;
                __syncthreads();
            }
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += 64) {
            if ((reinterpret_cast<uintptr_t>(w_row_ptr) & 15u) == 0) {
                dequant_q4k_pair_u4_to_bf16_lds(w_row_ptr, k0, b_g, s_B_dst);
            } else {
                float vals[32];
                dequant_group32<uint32_t(GgmlType::Q4_K)>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, s_B_dst);
            }
            {
                const int k8_off = (k0 >> 3) + a_k8;
                *reinterpret_cast<uint4*>(&s_A[a_r0][a_k8 * 8]) = x_row0[k8_off];
                *reinterpret_cast<uint4*>(&s_A[32 + a_r0][a_k8 * 8]) = x_row1[k8_off];
            }
            __syncthreads();

            if (cta_m + wm * 16 < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a   = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bg0 = ld_bf16x16_wmma(&s_Bg[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t bg1 = ld_bf16x16_wmma(&s_Bg[wn * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bu0 = ld_bf16x16_wmma(&s_Bu[wn * 32 + l16][ks * 16]);
                    const wmma_bf16x16_t bu1 = ld_bf16x16_wmma(&s_Bu[wn * 32 + 16 + l16][ks * 16]);
                    g_acc0 = wmma_bf16_16x16x16(a, bg0, g_acc0);
                    g_acc1 = wmma_bf16_16x16x16(a, bg1, g_acc1);
                    u_acc0 = wmma_bf16_16x16x16(a, bu0, u_acc0);
                    u_acc1 = wmma_bf16_16x16x16(a, bu1, u_acc1);
                }
            }
            __syncthreads();
        }
    }

    const int n0 = cta_n + wn * 32 + l16;
    const int n1 = n0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_idx = cta_m + wm * 16 + 2 * i + hi;
        if (m_idx < M) {
            if (n0 < N) {
                const float g = g_acc0[i];
                out_bf16[size_t(m_idx) * size_t(N) + size_t(n0)] = __float2bfloat16((g / (1.0f + __expf(-g))) * u_acc0[i]);
            }
            if (n1 < N) {
                const float g = g_acc1[i];
                out_bf16[size_t(m_idx) * size_t(N) + size_t(n1)] = __float2bfloat16((g / (1.0f + __expf(-g))) * u_acc1[i]);
            }
        }
    }
}

bool launch_ggml_q4k_gate_up_silu_wmma_bf16(
    const void* W_gate, const void* W_up,
    const __nv_bfloat16* x_bf16, __nv_bfloat16* out_bf16,
    int M, int N, int K, cudaStream_t stream)
{
    if (M < 16 || (K & 63) != 0 || (std::getenv("NEFON_NO_WMMA_LINEAR") != nullptr)) {
        return false;
    }
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (M <= 16) {
        if (((reinterpret_cast<uintptr_t>(W_gate) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(W_up) & 15u) == 0) &&
            ((rb & 15u) == 0) &&
            (std::getenv("NEFON_NO_W4A8") == nullptr)) {
            if ((K & 255) == 0 && (std::getenv("NEFON_NO_BK256") == nullptr)) {
                dim3 grid((N + 31) / 32);
                ggml_q4k_gate_up_silu_bm16_bn32_bk256_w4a8_gfx11_kernel<<<grid, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_gate),
                    static_cast<const uint8_t*>(W_up),
                    x_bf16, out_bf16, M, N, K, rb);
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return true;
            }
            dim3 grid((N + 63) / 64);
            ggml_q4k_gate_up_silu_bm16_bn64_w4a8_gfx11_kernel<<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_gate),
                static_cast<const uint8_t*>(W_up),
                x_bf16, out_bf16, M, N, K, rb);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return true;
        }
        dim3 grid((N + 63) / 64);
        ggml_q4k_gate_up_silu_bm16_bn64_sharedb_gfx11_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate),
            static_cast<const uint8_t*>(W_up),
            x_bf16, out_bf16, M, N, K, rb);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    if (N >= 1024) {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        ggml_q4k_gate_up_silu_wmma_bn64_gfx11_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate),
            static_cast<const uint8_t*>(W_up),
            x_bf16, out_bf16, M, N, K, rb);
    } else {
        dim3 grid((N + 31) / 32, (M + 63) / 64);
        ggml_q4k_gate_up_silu_wmma_gfx11_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_gate),
            static_cast<const uint8_t*>(W_up),
            x_bf16, out_bf16, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

template <bool SPLIT_K, int MAX_M = 16>
__device__ __forceinline__ void ggml_linear_q4k_bn32_bk256_q8in_impl(
    const uint8_t* __restrict__ W_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes, int cta_n)
{
    __shared__ int8_t  s_A[16][272];
    __shared__ uint8_t s_B[32][272];
    __shared__ float   s_xs[16][9];
    __shared__ float   s_xsum[16][9];
    __shared__ float   s_ds[32][9];
    __shared__ float   s_dm[32][9];
    __shared__ float   s_red[2][16][32];

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;  // 0..3
    const int wn    = warp & 1;  // 0..1
    const int wk    = warp >> 1; // 0..1
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r    = tid >> 2; // 0..31
    const int gp     = tid & 3;  // 0..3
    const int leader = tid & ~3;
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    const int a_r = tid >> 3; // 0..15
    const int a_g = tid & 7;  // 0..7
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    auto prefetch_sb = [&](int sb, uint4& hdr, uint4& q_lo, uint4& q_hi, uint4& ax0, uint4& ax1, float& axs, float& axsum) {
        const uint8_t* blk = w_row_ptr + size_t(sb) * 144;
        if (gp == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        q_lo  = *reinterpret_cast<const uint4*>(blk + 16 + gp * 32 + 0);
        q_hi  = *reinterpret_cast<const uint4*>(blk + 16 + gp * 32 + 16);
        ax0   = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
        ax1   = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
        axs   = xs_row[sb * 8 + a_g];
        axsum = xsum_row[sb * 8 + a_g];
    };
    auto unpack_sb = [&](uint4 hdr, uint4 q_lo, uint4 q_hi, uint4 ax0, uint4 ax1, float axs, float axsum) {
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(gp * 2 + 0, reinterpret_cast<const uint8_t*>(sc_u), sc0, m0);
        get_scale_min_k4(gp * 2 + 1, reinterpret_cast<const uint8_t*>(sc_u), sc1, m1);
        s_ds[b_r][gp * 2 + 0] = d * float(sc0);
        s_dm[b_r][gp * 2 + 0] = dmin * float(m0);
        s_ds[b_r][gp * 2 + 1] = d * float(sc1);
        s_dm[b_r][gp * 2 + 1] = dmin * float(m1);

        uint4 u0, u1, u2, u3;
        u0.x = q_lo.x & 0x0F0F0F0Fu; u0.y = q_lo.y & 0x0F0F0F0Fu; u0.z = q_lo.z & 0x0F0F0F0Fu; u0.w = q_lo.w & 0x0F0F0F0Fu;
        u1.x = q_hi.x & 0x0F0F0F0Fu; u1.y = q_hi.y & 0x0F0F0F0Fu; u1.z = q_hi.z & 0x0F0F0F0Fu; u1.w = q_hi.w & 0x0F0F0F0Fu;
        u2.x = (q_lo.x >> 4) & 0x0F0F0F0Fu; u2.y = (q_lo.y >> 4) & 0x0F0F0F0Fu; u2.z = (q_lo.z >> 4) & 0x0F0F0F0Fu; u2.w = (q_lo.w >> 4) & 0x0F0F0F0Fu;
        u3.x = (q_hi.x >> 4) & 0x0F0F0F0Fu; u3.y = (q_hi.y >> 4) & 0x0F0F0F0Fu; u3.z = (q_hi.z >> 4) & 0x0F0F0F0Fu; u3.w = (q_hi.w >> 4) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(&s_B[b_r][gp * 64 + 0])  = u0;
        *reinterpret_cast<uint4*>(&s_B[b_r][gp * 64 + 16]) = u1;
        *reinterpret_cast<uint4*>(&s_B[b_r][gp * 64 + 32]) = u2;
        *reinterpret_cast<uint4*>(&s_B[b_r][gp * 64 + 48]) = u3;

        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 0])  = ax0;
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 16]) = ax1;
        s_xs[a_r][a_g] = axs;
        s_xsum[a_r][a_g] = axsum;
    };

    uint4 hdr = make_uint4(0, 0, 0, 0), q_lo, q_hi, ax0, ax1;
    float axs = 0.0f, axsum = 0.0f;
    if (sb_start < sb_end) {
        prefetch_sb(sb_start, hdr, q_lo, q_hi, ax0, ax1, axs, axsum);
        unpack_sb(hdr, q_lo, q_hi, ax0, ax1, axs, axsum);
        __syncthreads();
    }

    const int col = wn * 16 + l16;
    for (int sb = sb_start; sb < sb_end; ++sb) {
        uint4 hdr_n = make_uint4(0, 0, 0, 0), q_lo_n, q_hi_n, ax0_n, ax1_n;
        float axs_n = 0.0f, axsum_n = 0.0f;
        if (sb + 1 < sb_end) {
            prefetch_sb(sb + 1, hdr_n, q_lo_n, q_hi_n, ax0_n, ax1_n, axs_n, axsum_n);
        }

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            const float ds = s_ds[col][g];
            const float dm = s_dm[col][g];
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();
        if (sb + 1 < sb_end) {
            unpack_sb(hdr_n, q_lo_n, q_hi_n, ax0_n, ax1_n, axs_n, axsum_n);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        s_red[wk][2 * i + hi][col] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = cta_n + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = s_red[0][m_idx][col] + s_red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = val;
                }
            }
        }
    }
}

template <bool SPLIT_K, int MAX_M = 16>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_bm16_bn32_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    ggml_linear_q4k_bn32_bk256_q8in_impl<SPLIT_K, MAX_M>(
        W_dev, X_i8, X_scale, X_sum, Y_f32, M, N, K, rbytes, int(blockIdx.x) * 32);
}

struct Q4kQuadSpec {
    const uint8_t* w[4];
    float* y[4];
    int n[4];
    int cta_off[5];
};

__global__ __launch_bounds__(128)
void ggml_linear_q4k_quad_bm16_bn32_bk256_q8in_gfx11_kernel(
    Q4kQuadSpec spec,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int M, int K, size_t rbytes)
{
    const int bx = int(blockIdx.x);
    int p = 0;
    if (bx >= spec.cta_off[2]) p = (bx >= spec.cta_off[3]) ? 3 : 2;
    else if (bx >= spec.cta_off[1]) p = 1;
    const int cta_n = (bx - spec.cta_off[p]) * 32;
    ggml_linear_q4k_bn32_bk256_q8in_impl<false, 16>(
        spec.w[p], X_i8, X_scale, X_sum, spec.y[p], M, spec.n[p], K, rbytes, cta_n);
}

template <bool SPLIT_K, bool FUSED_SILU>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_pair_bm16_bn32_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K, size_t rbytes)
{
    union PairSmem {
        struct {
            int8_t  s_A[16][272];
            uint8_t s_B[32][272];
            float   s_xs[16][9];
            float   s_xsum[16][9];
            float   s_ds[32][9];
            float   s_dm[32][9];
        } k;
        struct {
            float s_red0[2][16][32];
            float s_red1[2][16][32];
        } e;
    };
    __shared__ PairSmem psmem;
    auto& s_A    = psmem.k.s_A;
    auto& s_B    = psmem.k.s_B;
    auto& s_xs   = psmem.k.s_xs;
    auto& s_xsum = psmem.k.s_xsum;
    auto& s_ds   = psmem.k.s_ds;
    auto& s_dm   = psmem.k.s_dm;
    auto& s_red0 = psmem.e.s_red0;
    auto& s_red1 = psmem.e.s_red1;

    const int cta_n = int(blockIdx.x) * 32;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;  // 0..3
    const int wn    = warp & 1;  // 0..1
    const int wk    = warp >> 1; // 0..1
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r    = tid >> 2; // 0..31
    const int gp     = tid & 3;  // 0..3
    const int leader = tid & ~3;
    const int n_row  = min(cta_n + b_r, N - 1);
    const uint8_t* w0_ptr = W0_dev + size_t(n_row) * rbytes;
    const uint8_t* w1_ptr = W1_dev + size_t(n_row) * rbytes;

    const int a_r = tid >> 3; // 0..15
    const int a_g = tid & 7;  // 0..7
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    auto prefetch_w = [&](const uint8_t* w_ptr, int sb, uint4& hdr, uint4& q_lo, uint4& q_hi) {
        const uint8_t* blk = w_ptr + size_t(sb) * 144;
        if (gp == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        q_lo = *reinterpret_cast<const uint4*>(blk + 16 + gp * 32 + 0);
        q_hi = *reinterpret_cast<const uint4*>(blk + 16 + gp * 32 + 16);
    };
    auto unpack_w = [&](uint4 hdr, uint4 q_lo, uint4 q_hi) {
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(gp * 2 + 0, reinterpret_cast<const uint8_t*>(sc_u), sc0, m0);
        get_scale_min_k4(gp * 2 + 1, reinterpret_cast<const uint8_t*>(sc_u), sc1, m1);
        s_ds[b_r][gp * 2 + 0] = d * float(sc0);
        s_dm[b_r][gp * 2 + 0] = dmin * float(m0);
        s_ds[b_r][gp * 2 + 1] = d * float(sc1);
        s_dm[b_r][gp * 2 + 1] = dmin * float(m1);

        uint4 u0, u1, u2, u3;
        u0.x = q_lo.x & 0x0F0F0F0Fu; u0.y = q_lo.y & 0x0F0F0F0Fu; u0.z = q_lo.z & 0x0F0F0F0Fu; u0.w = q_lo.w & 0x0F0F0F0Fu;
        u1.x = q_hi.x & 0x0F0F0F0Fu; u1.y = q_hi.y & 0x0F0F0F0Fu; u1.z = q_hi.z & 0x0F0F0F0Fu; u1.w = q_hi.w & 0x0F0F0F0Fu;
        u2.x = (q_lo.x >> 4) & 0x0F0F0F0Fu; u2.y = (q_lo.y >> 4) & 0x0F0F0F0Fu; u2.z = (q_lo.z >> 4) & 0x0F0F0F0Fu; u2.w = (q_lo.w >> 4) & 0x0F0F0F0Fu;
        u3.x = (q_hi.x >> 4) & 0x0F0F0F0Fu; u3.y = (q_hi.y >> 4) & 0x0F0F0F0Fu; u3.z = (q_hi.z >> 4) & 0x0F0F0F0Fu; u3.w = (q_hi.w >> 4) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(&s_B[b_r][gp * 64 + 0])  = u0;
        *reinterpret_cast<uint4*>(&s_B[b_r][gp * 64 + 16]) = u1;
        *reinterpret_cast<uint4*>(&s_B[b_r][gp * 64 + 32]) = u2;
        *reinterpret_cast<uint4*>(&s_B[b_r][gp * 64 + 48]) = u3;
    };

    const int col = wn * 16 + l16;
    auto run_w_loop = [&](const uint8_t* w_ptr, float (&acc)[8]) {
        uint4 h = make_uint4(0, 0, 0, 0), q_lo, q_hi, ax0, ax1;
        float axs = 0.0f, axsum = 0.0f;
        if (sb_start < sb_end) {
            prefetch_w(w_ptr, sb_start, h, q_lo, q_hi);
            ax0 = *reinterpret_cast<const uint4*>(x_row + sb_start * 256 + a_g * 32 + 0);
            ax1 = *reinterpret_cast<const uint4*>(x_row + sb_start * 256 + a_g * 32 + 16);
            axs = xs_row[sb_start * 8 + a_g];
            axsum = xsum_row[sb_start * 8 + a_g];
            unpack_w(h, q_lo, q_hi);
            *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 0])  = ax0;
            *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 16]) = ax1;
            s_xs[a_r][a_g] = axs;
            s_xsum[a_r][a_g] = axsum;
            __syncthreads();
        }
        for (int sb = sb_start; sb < sb_end; ++sb) {
            uint4 h_n = make_uint4(0, 0, 0, 0), q_lo_n, q_hi_n, ax0_n, ax1_n;
            float axs_n = 0.0f, axsum_n = 0.0f;
            if (sb + 1 < sb_end) {
                prefetch_w(w_ptr, sb + 1, h_n, q_lo_n, q_hi_n);
                ax0_n = *reinterpret_cast<const uint4*>(x_row + (sb + 1) * 256 + a_g * 32 + 0);
                ax1_n = *reinterpret_cast<const uint4*>(x_row + (sb + 1) * 256 + a_g * 32 + 16);
                axs_n = xs_row[(sb + 1) * 8 + a_g];
                axsum_n = xsum_row[(sb + 1) * 8 + a_g];
            }
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][g * 32 + 16]));
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                const float ds = s_ds[col][g], dm = s_dm[col][g];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 2 * i + hi;
                    acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
                }
            }
            __syncthreads();
            if (sb + 1 < sb_end) {
                unpack_w(h_n, q_lo_n, q_hi_n);
                *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 0])  = ax0_n;
                *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 16]) = ax1_n;
                s_xs[a_r][a_g] = axs_n;
                s_xsum[a_r][a_g] = axsum_n;
                __syncthreads();
            }
        }
    };
    run_w_loop(w0_ptr, acc0);
    run_w_loop(w1_ptr, acc1);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red0[wk][2 * i + hi][col] = acc0[i];
        s_red1[wk][2 * i + hi][col] = acc1[i];
    }
    __syncthreads();

    if constexpr (FUSED_SILU) {
        const int ng_out = N >> 5;
        const int g_out = cta_n >> 5;
        for (int r = warp; r < M; r += 4) {
            const float g = s_red0[0][r][lane] + s_red0[1][r][lane];
            const float u = s_red1[0][r][lane] + s_red1[1][r][lane];
            const float v = (cta_n + lane < N) ? ((g / (1.0f + __expf(-g))) * u) : 0.0f;
            float mx = fabsf(v);
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
            const int qi = max(-127, min(127, __float2int_rn(v / xs)));
            if (cta_n + lane < N) out_i8[size_t(r) * size_t(N) + size_t(cta_n + lane)] = static_cast<int8_t>(qi);
            float qsum = float(qi);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 16);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 8);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
            if (lane == 0) {
                const size_t sg = size_t(r) * size_t(ng_out) + size_t(g_out);
                out_scale[sg] = xs;
                out_sum[sg] = qsum * xs;
            }
        }
    } else if (wk == 0) {
        const int n0 = cta_n + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float v0 = s_red0[0][m_idx][col] + s_red0[1][m_idx][col];
                    const float v1 = s_red1[0][m_idx][col] + s_red1[1][m_idx][col];
                    const size_t off = size_t(m_idx) * size_t(N) + size_t(n0);
                    if constexpr (SPLIT_K) {
                        atomicAdd(&Y0_f32[off], v0);
                        atomicAdd(&Y1_f32[off], v1);
                    } else {
                        Y0_f32[off] = v0;
                        Y1_f32[off] = v1;
                    }
                }
            }
        }
    }
}

template <bool SPLIT_K>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_bm16_bn64_bk128_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][136];
    __shared__ uint8_t s_B[64][136];
    __shared__ float   s_xs[16][8];
    __shared__ float   s_xsum[16][8];
    __shared__ float   s_ds[64][8];
    __shared__ float   s_dm[64][8];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;  // 0..3
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r    = tid >> 1; // 0..63
    const int p      = tid & 1;  // 0..1
    const int leader = tid & ~1;
    const uint8_t* w_row_ptr = W_dev + size_t(min(cta_n + b_r, N - 1)) * rbytes;

    const int a_r = tid >> 3; // 0..15
    const int a_g = tid & 7;  // 0..7
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    const int col = warp * 16 + l16;
    for (int sb = sb_start; sb < sb_end; ++sb) {
        const uint8_t* blk = w_row_ptr + size_t(sb) * 144;
        uint4 hdr = make_uint4(0, 0, 0, 0);
        if (p == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        #pragma unroll
        for (int sp = 0; sp < 2; ++sp) {
            const int gp = p * 2 + sp;
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(gp * 2 + 0, reinterpret_cast<const uint8_t*>(sc_u), sc0, m0);
            get_scale_min_k4(gp * 2 + 1, reinterpret_cast<const uint8_t*>(sc_u), sc1, m1);
            s_ds[b_r][gp * 2 + 0] = d * float(sc0);
            s_dm[b_r][gp * 2 + 0] = dmin * float(m0);
            s_ds[b_r][gp * 2 + 1] = d * float(sc1);
            s_dm[b_r][gp * 2 + 1] = dmin * float(m1);
        }
        s_xs[a_r][a_g] = xs_row[sb * 8 + a_g];
        s_xsum[a_r][a_g] = xsum_row[sb * 8 + a_g];

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int gp = half * 2 + p;
            const uint4 q_lo = *reinterpret_cast<const uint4*>(blk + 16 + gp * 32 + 0);
            const uint4 q_hi = *reinterpret_cast<const uint4*>(blk + 16 + gp * 32 + 16);
            uint4 u0, u1, u2, u3;
            u0.x = q_lo.x & 0x0F0F0F0Fu; u0.y = q_lo.y & 0x0F0F0F0Fu; u0.z = q_lo.z & 0x0F0F0F0Fu; u0.w = q_lo.w & 0x0F0F0F0Fu;
            u1.x = q_hi.x & 0x0F0F0F0Fu; u1.y = q_hi.y & 0x0F0F0F0Fu; u1.z = q_hi.z & 0x0F0F0F0Fu; u1.w = q_hi.w & 0x0F0F0F0Fu;
            u2.x = (q_lo.x >> 4) & 0x0F0F0F0Fu; u2.y = (q_lo.y >> 4) & 0x0F0F0F0Fu; u2.z = (q_lo.z >> 4) & 0x0F0F0F0Fu; u2.w = (q_lo.w >> 4) & 0x0F0F0F0Fu;
            u3.x = (q_hi.x >> 4) & 0x0F0F0F0Fu; u3.y = (q_hi.y >> 4) & 0x0F0F0F0Fu; u3.z = (q_hi.z >> 4) & 0x0F0F0F0Fu; u3.w = (q_hi.w >> 4) & 0x0F0F0F0Fu;
            *reinterpret_cast<uint4*>(&s_B[b_r][p * 64 + 0])  = u0;
            *reinterpret_cast<uint4*>(&s_B[b_r][p * 64 + 16]) = u1;
            *reinterpret_cast<uint4*>(&s_B[b_r][p * 64 + 32]) = u2;
            *reinterpret_cast<uint4*>(&s_B[b_r][p * 64 + 48]) = u3;

            const int a_r2 = tid >> 2; // 0..31 -> first 16 rows x 2 halves of 16 bytes
            const int a_c2 = tid & 3;  // 0..3 (groups of 32 bytes)
            const int a_m  = a_r2 & 15;
            const int a_h  = a_r2 >> 4; // 0..1 (16-byte half)
            *reinterpret_cast<uint4*>(&s_A[a_m][a_c2 * 32 + a_h * 16]) =
                *reinterpret_cast<const uint4*>(X_i8 + size_t(min(a_m, M - 1)) * size_t(K) + size_t(sb * 256 + half * 128 + a_c2 * 32 + a_h * 16));
            __syncthreads();

            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = half * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 16]));
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                const float ds = s_ds[col][g];
                const float dm = s_dm[col][g];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 2 * i + hi;
                    acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
                }
            }
            __syncthreads();
        }
    }

    const int n0 = cta_n + col;
    if (n0 < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], acc[i]);
                else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = acc[i];
            }
        }
    }
}

template <bool SPLIT_K, bool FUSED_SILU>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_pair_bm16_bn64_bk128_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K, size_t rbytes)
{
    __shared__ int8_t  s_A[16][136];
    __shared__ uint8_t s_B[64][136];
    __shared__ float   s_xs[16][8];
    __shared__ float   s_xsum[16][8];
    __shared__ float   s_ds[64][8];
    __shared__ float   s_dm[64][8];

    const int cta_n = int(blockIdx.x) * 64;
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;

    const int b_r    = tid >> 1;
    const int p      = tid & 1;
    const int leader = tid & ~1;
    const int n_row  = min(cta_n + b_r, N - 1);
    const uint8_t* w0_ptr = W0_dev + size_t(n_row) * rbytes;
    const uint8_t* w1_ptr = W1_dev + size_t(n_row) * rbytes;

    const int a_r = tid >> 3;
    const int a_g = tid & 7;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }

    auto load_hdr = [&](const uint8_t* w_ptr, int sb) {
        const uint8_t* blk = w_ptr + size_t(sb) * 144;
        uint4 hdr = make_uint4(0, 0, 0, 0);
        if (p == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, leader);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, leader);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, leader);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, leader);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
        #pragma unroll
        for (int sp = 0; sp < 2; ++sp) {
            const int gp = p * 2 + sp;
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(gp * 2 + 0, reinterpret_cast<const uint8_t*>(sc_u), sc0, m0);
            get_scale_min_k4(gp * 2 + 1, reinterpret_cast<const uint8_t*>(sc_u), sc1, m1);
            s_ds[b_r][gp * 2 + 0] = d * float(sc0);
            s_dm[b_r][gp * 2 + 0] = dmin * float(m0);
            s_ds[b_r][gp * 2 + 1] = d * float(sc1);
            s_dm[b_r][gp * 2 + 1] = dmin * float(m1);
        }
    };
    auto load_half_b = [&](const uint8_t* w_ptr, int sb, int half) {
        const uint8_t* blk = w_ptr + size_t(sb) * 144;
        const int gp = half * 2 + p;
        const uint4 q_lo = *reinterpret_cast<const uint4*>(blk + 16 + gp * 32 + 0);
        const uint4 q_hi = *reinterpret_cast<const uint4*>(blk + 16 + gp * 32 + 16);
        uint4 u0, u1, u2, u3;
        u0.x = q_lo.x & 0x0F0F0F0Fu; u0.y = q_lo.y & 0x0F0F0F0Fu; u0.z = q_lo.z & 0x0F0F0F0Fu; u0.w = q_lo.w & 0x0F0F0F0Fu;
        u1.x = q_hi.x & 0x0F0F0F0Fu; u1.y = q_hi.y & 0x0F0F0F0Fu; u1.z = q_hi.z & 0x0F0F0F0Fu; u1.w = q_hi.w & 0x0F0F0F0Fu;
        u2.x = (q_lo.x >> 4) & 0x0F0F0F0Fu; u2.y = (q_lo.y >> 4) & 0x0F0F0F0Fu; u2.z = (q_lo.z >> 4) & 0x0F0F0F0Fu; u2.w = (q_lo.w >> 4) & 0x0F0F0F0Fu;
        u3.x = (q_hi.x >> 4) & 0x0F0F0F0Fu; u3.y = (q_hi.y >> 4) & 0x0F0F0F0Fu; u3.z = (q_hi.z >> 4) & 0x0F0F0F0Fu; u3.w = (q_hi.w >> 4) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(&s_B[b_r][p * 64 + 0])  = u0;
        *reinterpret_cast<uint4*>(&s_B[b_r][p * 64 + 16]) = u1;
        *reinterpret_cast<uint4*>(&s_B[b_r][p * 64 + 32]) = u2;
        *reinterpret_cast<uint4*>(&s_B[b_r][p * 64 + 48]) = u3;
    };

    const int col = warp * 16 + l16;
    const int a_r2 = tid >> 2;
    const int a_c2 = tid & 3;
    const int a_m  = a_r2 & 15;
    const int a_h  = a_r2 >> 4;
    for (int sb = sb_start; sb < sb_end; ++sb) {
        s_xs[a_r][a_g] = xs_row[sb * 8 + a_g];
        s_xsum[a_r][a_g] = xsum_row[sb * 8 + a_g];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            *reinterpret_cast<uint4*>(&s_A[a_m][a_c2 * 32 + a_h * 16]) =
                *reinterpret_cast<const uint4*>(X_i8 + size_t(min(a_m, M - 1)) * size_t(K) + size_t(sb * 256 + half * 128 + a_c2 * 32 + a_h * 16));
            load_hdr(w0_ptr, sb);
            load_half_b(w0_ptr, sb, half);
            __syncthreads();
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = half * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 16]));
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                const float ds = s_ds[col][g], dm = s_dm[col][g];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 2 * i + hi;
                    acc0[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
                }
            }
            __syncthreads();

            load_hdr(w1_ptr, sb);
            load_half_b(w1_ptr, sb, half);
            __syncthreads();
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = half * 4 + sg;
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 0]));
                const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][sg * 32 + 16]));
                const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_B[col][sg * 32 + 16]));
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, b0, iacc);
                iacc = wmma_iu8_16x16x16(a1, b1, iacc);
                const float ds = s_ds[col][g], dm = s_dm[col][g];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_idx = 2 * i + hi;
                    acc1[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
                }
            }
            __syncthreads();
        }
    }

    if constexpr (FUSED_SILU) {
        float* s_out = reinterpret_cast<float*>(&s_B[0][0]); // [16][64] = 4 KB <= 8.7 KB
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_idx = 2 * i + hi;
            if (m_idx < M) {
                const float g = acc0[i];
                s_out[m_idx * 64 + col] = (g / (1.0f + __expf(-g))) * acc1[i];
            }
        }
        __syncthreads();
        const int ng_out = N >> 5;
        const int g_base = cta_n >> 5;
        for (int r = warp; r < M; r += 4) {
            #pragma unroll
            for (int c2 = 0; c2 < 2; ++c2) {
                const int n_off = cta_n + c2 * 32 + lane;
                const float v = (n_off < N) ? s_out[r * 64 + c2 * 32 + lane] : 0.0f;
                float mx = fabsf(v);
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
                const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
                const int qi = max(-127, min(127, __float2int_rn(v / xs)));
                if (n_off < N) out_i8[size_t(r) * size_t(N) + size_t(n_off)] = static_cast<int8_t>(qi);
                float qsum = float(qi);
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 16);
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 8);
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
                if (lane == 0 && (cta_n + c2 * 32) < N) {
                    const size_t sg = size_t(r) * size_t(ng_out) + size_t(g_base + c2);
                    out_scale[sg] = xs;
                    out_sum[sg] = qsum * xs;
                }
            }
        }
    } else {
        const int n0 = cta_n + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const size_t off = size_t(m_idx) * size_t(N) + size_t(n0);
                    if constexpr (SPLIT_K) {
                        atomicAdd(&Y0_f32[off], acc0[i]);
                        atomicAdd(&Y1_f32[off], acc1[i]);
                    } else {
                        Y0_f32[off] = acc0[i];
                        Y1_f32[off] = acc1[i];
                    }
                }
            }
        }
    }
}

#if defined(NEFON_HIP_WMMA_GFX11)
using half2_t = _Float16 __attribute__((ext_vector_type(2)));

__global__ __launch_bounds__(128)
void ggml_linear_q4k_bm16_fdot2_gfx11_kernel(
    const uint8_t* __restrict__ W_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    float* __restrict__ Y_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ _Float16 s_A[16][256];

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n0   = int(blockIdx.x) * 4 + warp;

    const int gp = lane >> 3;
    const int k4 = lane & 7;
    const int off_lo = gp * 64 + k4 * 4;
    const int off_hi = off_lo + 32;

    const int a_r = tid >> 3; // 0..15
    const int a_g = tid & 7;  // 0..7
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);

    const uint8_t* w_row_ptr = W_dev + size_t(min(n0, N - 1)) * rbytes;

    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    const int n_sb = K >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        {
            const float xs = xs_row[sb * 8 + a_g];
            const int8_t* xp = x_row + sb * 256 + a_g * 32;
            const int4 v0 = *reinterpret_cast<const int4*>(xp + 0);
            const int4 v1 = *reinterpret_cast<const int4*>(xp + 16);
            auto store16 = [&](int4 v, int base) {
                const int32_t words[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int32_t w = words[j];
                    s_A[a_r][base + j * 4 + 0] = _Float16(float(int8_t(w & 0xFF)) * xs);
                    s_A[a_r][base + j * 4 + 1] = _Float16(float(int8_t((w >> 8) & 0xFF)) * xs);
                    s_A[a_r][base + j * 4 + 2] = _Float16(float(int8_t((w >> 16) & 0xFF)) * xs);
                    s_A[a_r][base + j * 4 + 3] = _Float16(float(int8_t((w >> 24) & 0xFF)) * xs);
                }
            };
            store16(v0, a_g * 32 + 0);
            store16(v1, a_g * 32 + 16);
        }
        __syncthreads();

        if (n0 < N) {
            const uint8_t* blk = w_row_ptr + size_t(sb) * 144;
            uint4 hdr = make_uint4(0, 0, 0, 0);
            if (lane == 0) hdr = *reinterpret_cast<const uint4*>(blk);
            hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, 0);
            hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, 0);
            hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, 0);
            hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, 0);
            const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
            const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
            uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(gp * 2 + 0, reinterpret_cast<const uint8_t*>(sc_u), sc0, m0);
            get_scale_min_k4(gp * 2 + 1, reinterpret_cast<const uint8_t*>(sc_u), sc1, m1);
            const float ds0 = d * float(sc0), dm0 = dmin * float(m0);
            const float ds1 = d * float(sc1), dm1 = dmin * float(m1);

            const uint32_t q = reinterpret_cast<const uint32_t*>(blk + 16)[lane];
            const half2_t w_lo0 = { _Float16(ds0 * float(q & 15u) - dm0), _Float16(ds0 * float((q >> 8) & 15u) - dm0) };
            const half2_t w_lo1 = { _Float16(ds0 * float((q >> 16) & 15u) - dm0), _Float16(ds0 * float((q >> 24) & 15u) - dm0) };
            const half2_t w_hi0 = { _Float16(ds1 * float((q >> 4) & 15u) - dm1), _Float16(ds1 * float((q >> 12) & 15u) - dm1) };
            const half2_t w_hi1 = { _Float16(ds1 * float((q >> 20) & 15u) - dm1), _Float16(ds1 * float((q >> 28) & 15u) - dm1) };

            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < M) {
                    const half2_t a0 = *reinterpret_cast<const half2_t*>(&s_A[m][off_lo + 0]);
                    const half2_t a1 = *reinterpret_cast<const half2_t*>(&s_A[m][off_lo + 2]);
                    const half2_t a2 = *reinterpret_cast<const half2_t*>(&s_A[m][off_hi + 0]);
                    const half2_t a3 = *reinterpret_cast<const half2_t*>(&s_A[m][off_hi + 2]);
                    acc[m] = __builtin_amdgcn_fdot2(w_lo0, a0, acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w_lo1, a1, acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w_hi0, a2, acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w_hi1, a3, acc[m], false);
                }
            }
        }
        __syncthreads();
    }

    if (n0 < N) {
        for (int m = 0; m < M; ++m) {
            float v = acc[m];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) Y_f32[size_t(m) * size_t(N) + size_t(n0)] = v;
        }
    }
}

__global__ __launch_bounds__(128)
void ggml_linear_q4k_pair_bm16_fdot2_gfx11_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int M, int N, int K, size_t rbytes)
{
    __shared__ _Float16 s_A[16][256];

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n0   = int(blockIdx.x) * 4 + warp;

    const int gp = lane >> 3;
    const int k4 = lane & 7;
    const int off_lo = gp * 64 + k4 * 4;
    const int off_hi = off_lo + 32;

    const int a_r = tid >> 3;
    const int a_g = tid & 7;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);

    const int n_clamped = min(n0, N - 1);
    const uint8_t* w0_ptr = W0_dev + size_t(n_clamped) * rbytes;
    const uint8_t* w1_ptr = W1_dev + size_t(n_clamped) * rbytes;

    float acc0[16], acc1[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const int n_sb = K >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        {
            const float xs = xs_row[sb * 8 + a_g];
            const int8_t* xp = x_row + sb * 256 + a_g * 32;
            const int4 v0 = *reinterpret_cast<const int4*>(xp + 0);
            const int4 v1 = *reinterpret_cast<const int4*>(xp + 16);
            auto store16 = [&](int4 v, int base) {
                const int32_t words[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int32_t w = words[j];
                    s_A[a_r][base + j * 4 + 0] = _Float16(float(int8_t(w & 0xFF)) * xs);
                    s_A[a_r][base + j * 4 + 1] = _Float16(float(int8_t((w >> 8) & 0xFF)) * xs);
                    s_A[a_r][base + j * 4 + 2] = _Float16(float(int8_t((w >> 16) & 0xFF)) * xs);
                    s_A[a_r][base + j * 4 + 3] = _Float16(float(int8_t((w >> 24) & 0xFF)) * xs);
                }
            };
            store16(v0, a_g * 32 + 0);
            store16(v1, a_g * 32 + 16);
        }
        __syncthreads();

        if (n0 < N) {
            auto run_w = [&](const uint8_t* w_ptr, float* acc) {
                const uint8_t* blk = w_ptr + size_t(sb) * 144;
                uint4 hdr = make_uint4(0, 0, 0, 0);
                if (lane == 0) hdr = *reinterpret_cast<const uint4*>(blk);
                hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, 0);
                hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, 0);
                hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, 0);
                hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, 0);
                const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
                const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
                uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(gp * 2 + 0, reinterpret_cast<const uint8_t*>(sc_u), sc0, m0);
                get_scale_min_k4(gp * 2 + 1, reinterpret_cast<const uint8_t*>(sc_u), sc1, m1);
                const float ds0 = d * float(sc0), dm0 = dmin * float(m0);
                const float ds1 = d * float(sc1), dm1 = dmin * float(m1);

                const uint32_t q = reinterpret_cast<const uint32_t*>(blk + 16)[lane];
                const half2_t w_lo0 = { _Float16(ds0 * float(q & 15u) - dm0), _Float16(ds0 * float((q >> 8) & 15u) - dm0) };
                const half2_t w_lo1 = { _Float16(ds0 * float((q >> 16) & 15u) - dm0), _Float16(ds0 * float((q >> 24) & 15u) - dm0) };
                const half2_t w_hi0 = { _Float16(ds1 * float((q >> 4) & 15u) - dm1), _Float16(ds1 * float((q >> 12) & 15u) - dm1) };
                const half2_t w_hi1 = { _Float16(ds1 * float((q >> 20) & 15u) - dm1), _Float16(ds1 * float((q >> 28) & 15u) - dm1) };

                #pragma unroll
                for (int m = 0; m < 16; ++m) {
                    if (m < M) {
                        const half2_t a0 = *reinterpret_cast<const half2_t*>(&s_A[m][off_lo + 0]);
                        const half2_t a1 = *reinterpret_cast<const half2_t*>(&s_A[m][off_lo + 2]);
                        const half2_t a2 = *reinterpret_cast<const half2_t*>(&s_A[m][off_hi + 0]);
                        const half2_t a3 = *reinterpret_cast<const half2_t*>(&s_A[m][off_hi + 2]);
                        acc[m] = __builtin_amdgcn_fdot2(w_lo0, a0, acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w_lo1, a1, acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w_hi0, a2, acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w_hi1, a3, acc[m], false);
                    }
                }
            };
            run_w(w0_ptr, acc0);
            run_w(w1_ptr, acc1);
        }
        __syncthreads();
    }

    if (n0 < N) {
        for (int m = 0; m < M; ++m) {
            float v0 = acc0[m], v1 = acc1[m];
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 16); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4);  v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 16); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4);  v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 2);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
            if (lane == 0) {
                const size_t off = size_t(m) * size_t(N) + size_t(n0);
                Y0_f32[off] = v0;
                Y1_f32[off] = v1;
            }
        }
    }
}
#endif

bool launch_ggml_q4k_linear_q8_in(
    const void* W_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y_f32, int M, int N, int K, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || (K & 255) != 0 || (std::getenv("NEFON_NO_Q8IN") != nullptr) ||
        (std::getenv("NEFON_NO_W4A8") != nullptr) || (std::getenv("NEFON_NO_WMMA_LINEAR") != nullptr)) {
        return false;
    }
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (((reinterpret_cast<uintptr_t>(W_dev) & 15u) != 0) || ((rb & 15u) != 0)) return false;
    const int n_sb = K >> 8;
    const int gx32 = (N + 31) / 32;
    const int sk = (gx32 < 192 && n_sb >= 4) ? std::min(4, std::max(1, 384 / gx32)) : 1;
    if (sk > 1) {
        HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        dim3 grid(gx32, sk);
        if (M <= 8) {
            ggml_linear_q4k_bm16_bn32_bk256_q8in_gfx11_kernel<true, 8><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_dev), x_i8, x_scale, x_sum, y_f32, M, N, K, rb);
        } else {
            ggml_linear_q4k_bm16_bn32_bk256_q8in_gfx11_kernel<true, 16><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_dev), x_i8, x_scale, x_sum, y_f32, M, N, K, rb);
        }
    } else {
        dim3 grid(gx32);
        if (M <= 8) {
            ggml_linear_q4k_bm16_bn32_bk256_q8in_gfx11_kernel<false, 8><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_dev), x_i8, x_scale, x_sum, y_f32, M, N, K, rb);
        } else {
            ggml_linear_q4k_bm16_bn32_bk256_q8in_gfx11_kernel<false, 16><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_dev), x_i8, x_scale, x_sum, y_f32, M, N, K, rb);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_q4k_pair_q8_in(
    const void* W0_dev, const void* W1_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y0_f32, float* y1_f32, int M, int N, int K, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || (K & 255) != 0 || (std::getenv("NEFON_NO_Q8IN") != nullptr) ||
        (std::getenv("NEFON_NO_W4A8") != nullptr) || (std::getenv("NEFON_NO_WMMA_LINEAR") != nullptr)) {
        return false;
    }
    if (N > 256) {
        return launch_ggml_q4k_linear_q8_in(W0_dev, x_i8, x_scale, x_sum, y0_f32, M, N, K, stream) &&
               launch_ggml_q4k_linear_q8_in(W1_dev, x_i8, x_scale, x_sum, y1_f32, M, N, K, stream);
    }
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (((reinterpret_cast<uintptr_t>(W0_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W1_dev) & 15u) != 0) || ((rb & 15u) != 0)) {
        return false;
    }
    const int n_sb = K >> 8;
    const int gx32 = (N + 31) / 32;
    const int sk = (gx32 < 512 && n_sb >= 4) ? std::min(std::min(8, n_sb), std::max(1, 512 / gx32)) : 1;
    if (sk > 1) {
        HF_CUDA_CHECK(cudaMemsetAsync(y0_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        HF_CUDA_CHECK(cudaMemsetAsync(y1_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        dim3 grid(gx32, sk);
        ggml_linear_q4k_pair_bm16_bn32_bk256_q8in_gfx11_kernel<true, false><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
            x_i8, x_scale, x_sum, y0_f32, y1_f32, nullptr, nullptr, nullptr, M, N, K, rb);
    } else {
        dim3 grid(gx32);
        ggml_linear_q4k_pair_bm16_bn32_bk256_q8in_gfx11_kernel<false, false><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
            x_i8, x_scale, x_sum, y0_f32, y1_f32, nullptr, nullptr, nullptr, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_q4k_quad_q8_in(
    const void* W0_dev, const void* W1_dev, const void* W2_dev, const void* W3_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y0_f32, float* y1_f32, float* y2_f32, float* y3_f32,
    int M, int N0, int N1, int N2, int N3, int K, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || (K & 255) != 0 || (std::getenv("NEFON_NO_Q8IN") != nullptr) ||
        (std::getenv("NEFON_NO_W4A8") != nullptr) || (std::getenv("NEFON_NO_WMMA_LINEAR") != nullptr)) {
        return false;
    }
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (((reinterpret_cast<uintptr_t>(W0_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W1_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W2_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W3_dev) & 15u) != 0) || ((rb & 15u) != 0)) {
        return false;
    }
    Q4kQuadSpec spec{};
    spec.w[0] = static_cast<const uint8_t*>(W0_dev); spec.y[0] = y0_f32; spec.n[0] = N0;
    spec.w[1] = static_cast<const uint8_t*>(W1_dev); spec.y[1] = y1_f32; spec.n[1] = N1;
    spec.w[2] = static_cast<const uint8_t*>(W2_dev); spec.y[2] = y2_f32; spec.n[2] = N2;
    spec.w[3] = static_cast<const uint8_t*>(W3_dev); spec.y[3] = y3_f32; spec.n[3] = N3;
    spec.cta_off[0] = 0;
    for (int i = 0; i < 4; ++i) spec.cta_off[i + 1] = spec.cta_off[i] + (spec.n[i] + 31) / 32;
    dim3 grid(spec.cta_off[4]);
    ggml_linear_q4k_quad_bm16_bn32_bk256_q8in_gfx11_kernel<<<grid, 128, 0, stream>>>(
        spec, x_i8, x_scale, x_sum, M, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

__global__ __launch_bounds__(32)
void ggml_q4k_repack_t32_kernel(
    const uint8_t* __restrict__ src_q4k,
    uint8_t* __restrict__ dst_t32,
    int n_sb, size_t rbytes)
{
    const int tn = int(blockIdx.x);
    const int sb = int(blockIdx.y);
    const int r  = int(threadIdx.x);
    const uint8_t* src_blk = src_q4k + size_t(tn * 32 + r) * rbytes + size_t(sb) * 144ULL;
    uint8_t* dst_tile = dst_t32 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * 4608ULL;

    *reinterpret_cast<uint4*>(dst_tile + r * 16) = *reinterpret_cast<const uint4*>(src_blk);
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int gp = g >> 1;
        const int sh = (g & 1) * 4;
        const uint4 lo = *reinterpret_cast<const uint4*>(src_blk + 16 + gp * 32 + 0);
        const uint4 hi = *reinterpret_cast<const uint4*>(src_blk + 16 + gp * 32 + 16);
        uint4 out;
        out.x = ((lo.x >> sh) & 0x0F0F0F0Fu) | (((hi.x >> sh) & 0x0F0F0F0Fu) << 4);
        out.y = ((lo.y >> sh) & 0x0F0F0F0Fu) | (((hi.y >> sh) & 0x0F0F0F0Fu) << 4);
        out.z = ((lo.z >> sh) & 0x0F0F0F0Fu) | (((hi.z >> sh) & 0x0F0F0F0Fu) << 4);
        out.w = ((lo.w >> sh) & 0x0F0F0F0Fu) | (((hi.w >> sh) & 0x0F0F0F0Fu) << 4);
        *reinterpret_cast<uint4*>(dst_tile + 512 + g * 512 + r * 16) = out;
    }
}

template <bool SPLIT_K, int MAX_M = 16>
__device__ __forceinline__ void ggml_linear_q4k_t32_bn32_bk256_q8in_impl(
    const uint8_t* __restrict__ W_t32,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K, int tn)
{
    __shared__ int8_t  s_A[16][264];
    __shared__ float   s_xs[16][9];
    __shared__ float   s_xsum[16][9];
    __shared__ float   s_red[2][16][32];

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const bool take_self = (hi == wn);

    const int a_r = tid >> 3;
    const int a_g = tid & 7;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }
    const uint8_t* tn_base = W_t32 + size_t(tn) * size_t(n_sb) * 4608ULL;

    auto load_a_sb = [&](int sb, uint4& ax0, uint4& ax1, float& axs, float& axsum) {
        ax0   = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
        ax1   = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
        axs   = xs_row[sb * 8 + a_g];
        axsum = xsum_row[sb * 8 + a_g];
    };
    auto store_a_sb = [&](uint4 ax0, uint4 ax1, float axs, float axsum) {
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 0])  = ax0;
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 16]) = ax1;
        s_xs[a_r][a_g] = axs;
        s_xsum[a_r][a_g] = axsum;
    };

    uint4 ax0, ax1;
    float axs = 0.0f, axsum = 0.0f;
    if (sb_start < sb_end) {
        load_a_sb(sb_start, ax0, ax1, axs, axsum);
        store_a_sb(ax0, ax1, axs, axsum);
        __syncthreads();
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        uint4 ax0_n, ax1_n;
        float axs_n = 0.0f, axsum_n = 0.0f;
        if (sb + 1 < sb_end) load_a_sb(sb + 1, ax0_n, ax1_n, axs_n, axsum_n);

        const uint8_t* tile = tn_base + size_t(sb) * 4608ULL;
        const uint4 hdr_self = *reinterpret_cast<const uint4*>(tile + lane * 16);
        auto shfl16 = [&](uint32_t v) {
            const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            return take_self ? v : o;
        };
        uint4 hdr;
        hdr.x = shfl16(hdr_self.x);
        hdr.y = shfl16(hdr_self.y);
        hdr.z = shfl16(hdr_self.z);
        hdr.w = shfl16(hdr_self.w);
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            uint8_t sc, mn;
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
            const float ds = d * float(sc);
            const float dm = dmin * float(mn);

            const uint4 q_self = *reinterpret_cast<const uint4*>(tile + 512 + g * 512 + lane * 16);
            const uint32_t qx_o = __shfl_xor_sync(0xFFFFFFFFu, q_self.x, 16);
            const uint32_t qy_o = __shfl_xor_sync(0xFFFFFFFFu, q_self.y, 16);
            const uint32_t qz_o = __shfl_xor_sync(0xFFFFFFFFu, q_self.z, 16);
            const uint32_t qw_o = __shfl_xor_sync(0xFFFFFFFFu, q_self.w, 16);
            uint4 q;
            q.x = take_self ? q_self.x : qx_o;
            q.y = take_self ? q_self.y : qy_o;
            q.z = take_self ? q_self.z : qz_o;
            q.w = take_self ? q_self.w : qw_o;

            int4 w0, w1;
            w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
            w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
            w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);

            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                acc[i] += (s_xs[m_idx][g] * ds) * float(iacc[i]) - dm * s_xsum[m_idx][g];
            }
        }
        __syncthreads();
        if (sb + 1 < sb_end) {
            store_a_sb(ax0_n, ax1_n, axs_n, axsum_n);
            __syncthreads();
        }
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        s_red[wk][2 * i + hi][col] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = tn * 32 + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = s_red[0][m_idx][col] + s_red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = val;
                }
            }
        }
    }
}

template <bool SPLIT_K, int MAX_M = 16>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_t32_bm16_bn32_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_t32,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    ggml_linear_q4k_t32_bn32_bk256_q8in_impl<SPLIT_K, MAX_M>(
        W_t32, X_i8, X_scale, X_sum, Y_f32, M, N, K, int(blockIdx.x));
}

__global__ __launch_bounds__(128)
void ggml_linear_q4k_t32_quad_bm16_bn32_bk256_q8in_gfx11_kernel(
    Q4kQuadSpec spec,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int M, int K)
{
    const int bx = int(blockIdx.x);
    int p = 0;
    if (bx >= spec.cta_off[2]) p = (bx >= spec.cta_off[3]) ? 3 : 2;
    else if (bx >= spec.cta_off[1]) p = 1;
    const int tn = bx - spec.cta_off[p];
    ggml_linear_q4k_t32_bn32_bk256_q8in_impl<false, 16>(
        spec.w[p], X_i8, X_scale, X_sum, spec.y[p], M, spec.n[p], K, tn);
}

__global__ __launch_bounds__(128)
void ggml_q4k_t32_gate_up_silu_bm16_bn32_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_gate_t32,
    const uint8_t* __restrict__ W_up_t32,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K)
{
    __shared__ int8_t  s_A[16][264];
    __shared__ float   s_xs[16][9];
    __shared__ float   s_xsum[16][9];
    __shared__ float   s_red0[2][16][32];
    __shared__ float   s_red1[2][16][32];

    const int tn    = int(blockIdx.x);
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const bool take_self = (hi == wn);

    const int a_r = tid >> 3;
    const int a_g = tid & 7;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    const uint8_t* g_base = W_gate_t32 + size_t(tn) * size_t(n_sb) * 4608ULL;
    const uint8_t* u_base = W_up_t32   + size_t(tn) * size_t(n_sb) * 4608ULL;

    auto load_a_sb = [&](int sb, uint4& ax0, uint4& ax1, float& axs, float& axsum) {
        ax0   = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
        ax1   = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
        axs   = xs_row[sb * 8 + a_g];
        axsum = xsum_row[sb * 8 + a_g];
    };
    auto store_a_sb = [&](uint4 ax0, uint4 ax1, float axs, float axsum) {
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 0])  = ax0;
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 16]) = ax1;
        s_xs[a_r][a_g] = axs;
        s_xsum[a_r][a_g] = axsum;
    };

    uint4 ax0, ax1;
    float axs = 0.0f, axsum = 0.0f;
    load_a_sb(0, ax0, ax1, axs, axsum);
    store_a_sb(ax0, ax1, axs, axsum);
    __syncthreads();

    for (int sb = 0; sb < n_sb; ++sb) {
        uint4 ax0_n, ax1_n;
        float axs_n = 0.0f, axsum_n = 0.0f;
        if (sb + 1 < n_sb) load_a_sb(sb + 1, ax0_n, ax1_n, axs_n, axsum_n);

        const uint8_t* tg = g_base + size_t(sb) * 4608ULL;
        const uint8_t* tu = u_base + size_t(sb) * 4608ULL;
        const uint4 hg_s = *reinterpret_cast<const uint4*>(tg + lane * 16);
        const uint4 hu_s = *reinterpret_cast<const uint4*>(tu + lane * 16);
        auto shfl16 = [&](uint32_t v) {
            const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            return take_self ? v : o;
        };
        uint4 hg, hu;
        hg.x = shfl16(hg_s.x); hg.y = shfl16(hg_s.y); hg.z = shfl16(hg_s.z); hg.w = shfl16(hg_s.w);
        hu.x = shfl16(hu_s.x); hu.y = shfl16(hu_s.y); hu.z = shfl16(hu_s.z); hu.w = shfl16(hu_s.w);
        const float dg    = fp16_bits_to_f32(uint16_t(hg.x & 0xFFFFu));
        const float dmg   = fp16_bits_to_f32(uint16_t(hg.x >> 16));
        const float du    = fp16_bits_to_f32(uint16_t(hu.x & 0xFFFFu));
        const float dmu   = fp16_bits_to_f32(uint16_t(hu.x >> 16));
        const uint32_t scg_u[3] = {hg.y, hg.z, hg.w};
        const uint32_t scu_u[3] = {hu.y, hu.z, hu.w};

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            uint8_t scg, mng, scu, mnu;
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(scg_u), scg, mng);
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(scu_u), scu, mnu);
            const float dsg = dg * float(scg), dmg_f = dmg * float(mng);
            const float dsu = du * float(scu), dmu_f = dmu * float(mnu);

            const uint4 qg_s = *reinterpret_cast<const uint4*>(tg + 512 + g * 512 + lane * 16);
            const uint4 qu_s = *reinterpret_cast<const uint4*>(tu + 512 + g * 512 + lane * 16);
            uint4 qg, qu;
            qg.x = shfl16(qg_s.x); qg.y = shfl16(qg_s.y); qg.z = shfl16(qg_s.z); qg.w = shfl16(qg_s.w);
            qu.x = shfl16(qu_s.x); qu.y = shfl16(qu_s.y); qu.z = shfl16(qu_s.z); qu.w = shfl16(qu_s.w);

            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[l16][g * 32 + 16]));

            int4 w0, w1;
            w0.x = int(qg.x & 0x0F0F0F0Fu); w0.y = int(qg.y & 0x0F0F0F0Fu);
            w0.z = int(qg.z & 0x0F0F0F0Fu); w0.w = int(qg.w & 0x0F0F0F0Fu);
            w1.x = int((qg.x >> 4) & 0x0F0F0F0Fu); w1.y = int((qg.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((qg.z >> 4) & 0x0F0F0F0Fu); w1.w = int((qg.w >> 4) & 0x0F0F0F0Fu);
            wmma_i32x8_t ig = {0, 0, 0, 0, 0, 0, 0, 0};
            ig = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), ig);
            ig = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), ig);

            w0.x = int(qu.x & 0x0F0F0F0Fu); w0.y = int(qu.y & 0x0F0F0F0Fu);
            w0.z = int(qu.z & 0x0F0F0F0Fu); w0.w = int(qu.w & 0x0F0F0F0Fu);
            w1.x = int((qu.x >> 4) & 0x0F0F0F0Fu); w1.y = int((qu.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((qu.z >> 4) & 0x0F0F0F0Fu); w1.w = int((qu.w >> 4) & 0x0F0F0F0Fu);
            wmma_i32x8_t iu = {0, 0, 0, 0, 0, 0, 0, 0};
            iu = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iu);
            iu = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iu);

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                const float xs = s_xs[m_idx][g], xsm = s_xsum[m_idx][g];
                acc0[i] += (xs * dsg) * float(ig[i]) - dmg_f * xsm;
                acc1[i] += (xs * dsu) * float(iu[i]) - dmu_f * xsm;
            }
        }
        __syncthreads();
        if (sb + 1 < n_sb) {
            store_a_sb(ax0_n, ax1_n, axs_n, axsum_n);
            __syncthreads();
        }
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red0[wk][2 * i + hi][col] = acc0[i];
        s_red1[wk][2 * i + hi][col] = acc1[i];
    }
    __syncthreads();

    if (wk == 0 && wn == 0) {
        const int ng_out = N >> 5;
        const int m0 = hi * 8 + (l16 >> 1);
        const int m1 = m0 + 0; // handled below: warp 0, lane 0..31 -> 2 rows per lane? Wait: 32 lanes, M <= 16
        (void)m1;
        // Let lane 0..31 compute SiLU(gate)*up for rows m = 0..M-1 in s_red0/s_red1
        for (int m = 0; m < M; ++m) {
            const float vg = s_red0[0][m][lane] + s_red0[1][m][lane];
            const float vu = s_red1[0][m][lane] + s_red1[1][m][lane];
            const float val = (vg / (1.0f + expf(-vg))) * vu;
            float mx = fabsf(val);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
            const int qi = max(-127, min(127, __float2int_rn(val / xs)));
            out_i8[size_t(m) * size_t(N) + size_t(tn * 32 + lane)] = static_cast<int8_t>(qi);
            float qsum = float(qi);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
            if (lane == 0) {
                out_scale[size_t(m) * size_t(ng_out) + size_t(tn)] = xs;
                out_sum[size_t(m) * size_t(ng_out) + size_t(tn)]   = qsum * xs;
            }
        }
    }
}

bool launch_ggml_q4k_repack_t32(
    const void* src_q4k, void* dst_t32,
    int N, int K, cudaStream_t stream)
{
    if (N <= 0 || K <= 0 || (N & 31) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(src_q4k) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(dst_t32) & 15u) != 0)) {
        return false;
    }
    const int n_sb = K >> 8;
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    dim3 grid(N >> 5, n_sb);
    ggml_q4k_repack_t32_kernel<<<grid, 32, 0, stream>>>(
        static_cast<const uint8_t*>(src_q4k), static_cast<uint8_t*>(dst_t32), n_sb, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_q4k_t32_linear_q8_in(
    const void* W_t32_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y_f32, int M, int N, int K, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || (N & 31) != 0 || (K & 255) != 0 ||
        (std::getenv("NEFON_NO_Q8IN") != nullptr) || (std::getenv("NEFON_NO_Q4K_T32") != nullptr) ||
        ((reinterpret_cast<uintptr_t>(W_t32_dev) & 15u) != 0)) {
        return false;
    }
    const int n_sb = K >> 8;
    const int gx32 = N >> 5;
    const int sk = (gx32 < 192 && n_sb >= 4) ? std::min(4, std::max(1, 384 / gx32)) : 1;
    if (sk > 1) {
        HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        dim3 grid(gx32, sk);
        ggml_linear_q4k_t32_bm16_bn32_bk256_q8in_gfx11_kernel<true, 16><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_t32_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
    } else {
        dim3 grid(gx32);
        ggml_linear_q4k_t32_bm16_bn32_bk256_q8in_gfx11_kernel<false, 16><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_t32_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_q4k_t32_quad_q8_in(
    const void* W0_dev, const void* W1_dev, const void* W2_dev, const void* W3_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y0_f32, float* y1_f32, float* y2_f32, float* y3_f32,
    int M, int N0, int N1, int N2, int N3, int K, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || (K & 255) != 0 ||
        ((N0 | N1 | N2 | N3) & 31) != 0 ||
        (std::getenv("NEFON_NO_Q8IN") != nullptr) || (std::getenv("NEFON_NO_Q4K_T32") != nullptr) ||
        ((reinterpret_cast<uintptr_t>(W0_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W1_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W2_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W3_dev) & 15u) != 0)) {
        return false;
    }
    Q4kQuadSpec spec{};
    spec.w[0] = static_cast<const uint8_t*>(W0_dev); spec.y[0] = y0_f32; spec.n[0] = N0;
    spec.w[1] = static_cast<const uint8_t*>(W1_dev); spec.y[1] = y1_f32; spec.n[1] = N1;
    spec.w[2] = static_cast<const uint8_t*>(W2_dev); spec.y[2] = y2_f32; spec.n[2] = N2;
    spec.w[3] = static_cast<const uint8_t*>(W3_dev); spec.y[3] = y3_f32; spec.n[3] = N3;
    spec.cta_off[0] = 0;
    for (int i = 0; i < 4; ++i) spec.cta_off[i + 1] = spec.cta_off[i] + (spec.n[i] >> 5);
    dim3 grid(spec.cta_off[4]);
    ggml_linear_q4k_t32_quad_bm16_bn32_bk256_q8in_gfx11_kernel<<<grid, 128, 0, stream>>>(
        spec, x_i8, x_scale, x_sum, M, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_q4k_t32_gate_up_silu_q8_in(
    const void* W_gate_t32, const void* W_up_t32,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int N, int K, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || (N & 31) != 0 || (K & 255) != 0 ||
        (std::getenv("NEFON_NO_Q8IN") != nullptr) || (std::getenv("NEFON_NO_Q4K_T32") != nullptr) ||
        ((reinterpret_cast<uintptr_t>(W_gate_t32) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_up_t32) & 15u) != 0)) {
        return false;
    }
    dim3 grid(N >> 5);
    ggml_q4k_t32_gate_up_silu_bm16_bn32_bk256_q8in_gfx11_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W_gate_t32), static_cast<const uint8_t*>(W_up_t32),
        x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

__global__ __launch_bounds__(32)
void ggml_q4k_t32_to_bf16_kernel(
    const uint8_t* __restrict__ src_t32,
    __nv_bfloat16* __restrict__ dst_bf16,
    int K, int n_sb)
{
    const int tn = int(blockIdx.x);
    const int sb = int(blockIdx.y);
    const int r  = int(threadIdx.x);
    const uint8_t* tile = src_t32 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * 4608ULL;
    const uint4 hdr = *reinterpret_cast<const uint4*>(tile + r * 16);
    const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
    const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
    __nv_bfloat16* out = dst_bf16 + size_t(tn * 32 + r) * size_t(K) + size_t(sb * 256);

    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        uint8_t sc, mn;
        get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
        const float ds = d * float(sc);
        const float dm = dmin * float(mn);
        const uint4 q = *reinterpret_cast<const uint4*>(tile + 512 + g * 512 + r * 16);
        const uint32_t words[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t qw = words[w];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t byte_v = (qw >> (b * 8)) & 0xFFu;
                out[g * 32 + w * 4 + b]      = __float2bfloat16(ds * float(byte_v & 0xFu) - dm);
                out[g * 32 + w * 4 + b + 16] = __float2bfloat16(ds * float((byte_v >> 4) & 0xFu) - dm);
            }
        }
    }
}

void launch_ggml_q4k_t32_linear_bf16_in(
    const void* W_t32_dev, const __nv_bfloat16* x_bf16_buf, float* y_f32,
    int M, int N, int K,
    __nv_bfloat16* w_bf16_scratch, size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch, cublasHandle_t cublas, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int n_sb = K >> 8;
    const int max_tile_n = std::max(32, int((w_bf16_scratch_elems / size_t(K)) & ~31ULL));
    const uint8_t* w_base = static_cast<const uint8_t*>(W_t32_dev);
    const float alpha = 1.0f, beta = 0.0f;
    for (int n0 = 0; n0 < N; n0 += max_tile_n) {
        const int tn = std::min(max_tile_n, N - n0);
        dim3 grid(tn >> 5, n_sb);
        ggml_q4k_t32_to_bf16_kernel<<<grid, 32, 0, stream>>>(
            w_base + size_t(n0 >> 5) * size_t(n_sb) * 4608ULL,
            w_bf16_scratch, K, n_sb);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        cublasSetStream(cublas, stream);
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K, &alpha,
            w_bf16_scratch, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K,
            &beta, y_bf16_scratch, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        const size_t tot4 = size_t(M) * size_t(tn >> 2);
        bf16_tile_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(y_bf16_scratch),
            reinterpret_cast<float4*>(y_f32), M, N >> 2, n0 >> 2, tn >> 2);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
}

template <bool KMAJ = false>
__global__ __launch_bounds__(16)
void ggml_q4k_repack_t16_kernel(
    const uint8_t* __restrict__ src_q4k,
    uint8_t* __restrict__ dst_t16,
    int n_sb, size_t rbytes)
{
    const int tn = int(blockIdx.x);
    const int sb = int(blockIdx.y);
    const int r  = int(threadIdx.x);
    const uint8_t* src_blk = src_q4k + size_t(tn * 16 + r) * rbytes + size_t(sb) * 144ULL;
    uint8_t* dst_tile;
    if constexpr (KMAJ) {
        const int n_tiles = int(gridDim.x);
        const int band_tn0 = tn & ~63;
        const int band_tiles = min(64, n_tiles - band_tn0);
        const int local_tn = tn & 63;
        dst_tile = dst_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * 2304ULL;
    } else {
        dst_tile = dst_t16 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * 2304ULL;
    }

    *reinterpret_cast<uint4*>(dst_tile + r * 16) = *reinterpret_cast<const uint4*>(src_blk);
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int gp = g >> 1;
        const int sh = (g & 1) * 4;
        const uint4 lo = *reinterpret_cast<const uint4*>(src_blk + 16 + gp * 32 + 0);
        const uint4 hi = *reinterpret_cast<const uint4*>(src_blk + 16 + gp * 32 + 16);
        uint4 out;
        out.x = ((lo.x >> sh) & 0x0F0F0F0Fu) | (((hi.x >> sh) & 0x0F0F0F0Fu) << 4);
        out.y = ((lo.y >> sh) & 0x0F0F0F0Fu) | (((hi.y >> sh) & 0x0F0F0F0Fu) << 4);
        out.z = ((lo.z >> sh) & 0x0F0F0F0Fu) | (((hi.z >> sh) & 0x0F0F0F0Fu) << 4);
        out.w = ((lo.w >> sh) & 0x0F0F0F0Fu) | (((hi.w >> sh) & 0x0F0F0F0Fu) << 4);
        *reinterpret_cast<uint4*>(dst_tile + 256 + g * 256 + r * 16) = out;
    }
}

template <bool SPLIT_K, int MAX_M = 16, bool KMAJ = false>
__device__ __forceinline__ void ggml_linear_q4k_t16_bn64_bk256_q8in_impl(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K, int bx)
{
    __shared__ union {
        struct {
            int8_t A[2][MAX_M][264];
            float2 xsc[2][MAX_M][9];
        } s;
        float red[2][MAX_M][64];
    } smem;

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;  // 0..7
    const int wn    = warp & 3;  // 0..3 (16 cols/warp -> 64 cols/CTA)
    const int wk    = warp >> 2; // 0..1 (128 K/warp)
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int tn    = bx * 4 + wn;

    const int a_r = tid >> 4; // 0..15
    const int a_g = tid & 15; // 0..15 (only 0..7 active)
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }
    const bool valid_tn = (tn * 16 < N);
    const int n_tiles = N >> 4;
    auto get_tile = [&](int sb) -> const uint8_t* {
        if (!valid_tn) return W_t16;
        if constexpr (KMAJ) {
            const int band_tn0 = tn & ~63;
            const int band_tiles = min(64, n_tiles - band_tn0);
            const int local_tn = tn & 63;
            return W_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * 2304ULL;
        } else {
            return W_t16 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * 2304ULL;
        }
    };

    auto load_a_sb = [&](int buf, int sb) {
        if (a_g < 8 && a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            smem.s.xsc[buf][a_r][a_g] = make_float2(xs_row[sb * 8 + a_g], xsum_row[sb * 8 + a_g]);
        }
    };

    int cur = 0;
    uint4 hdr_cur = {0, 0, 0, 0};
    uint4 q_cur[4];
    if (sb_start < sb_end) {
        load_a_sb(cur, sb_start);
        const uint8_t* tile0 = get_tile(sb_start);
        hdr_cur = *reinterpret_cast<const uint4*>(tile0 + l16 * 16);
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            q_cur[sg] = *reinterpret_cast<const uint4*>(tile0 + 256 + g * 256 + l16 * 16);
        }
        __syncthreads();
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const int nxt = cur ^ 1;
        uint4 hdr_nxt = {0, 0, 0, 0};
        uint4 q_nxt[4];
        if (sb + 1 < sb_end) {
            load_a_sb(nxt, sb + 1);
            const uint8_t* tile_nxt = get_tile(sb + 1);
            hdr_nxt = *reinterpret_cast<const uint4*>(tile_nxt + l16 * 16);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                q_nxt[sg] = *reinterpret_cast<const uint4*>(tile_nxt + 256 + g * 256 + l16 * 16);
            }
        }

        const float d    = fp16_bits_to_f32(uint16_t(hdr_cur.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr_cur.x >> 16));
        const uint32_t sc_u[3] = {hdr_cur.y, hdr_cur.z, hdr_cur.w};

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            uint8_t sc, mn;
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
            const float ds = d * float(sc);
            const float dm = dmin * float(mn);

            const uint4 q = q_cur[sg];
            int4 w0, w1;
            w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
            w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
            w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);

            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float2 xsc = smem.s.xsc[cur][m_idx][g];
                acc[i] += (xsc.x * ds) * float(iacc[i]) - dm * xsc.y;
            }
        }
        __syncthreads();
        cur = nxt;
        hdr_cur = hdr_nxt;
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) q_cur[sg] = q_nxt[sg];
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        smem.red[wk][2 * i + hi][col] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = bx * 64 + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = smem.red[0][m_idx][col] + smem.red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = val;
                }
            }
        }
    }
}

template <bool SPLIT_K, int MAX_M = 16, bool KMAJ = false>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_t16_bn64_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    ggml_linear_q4k_t16_bn64_bk256_q8in_impl<SPLIT_K, MAX_M, KMAJ>(
        W_t16, X_i8, X_scale, X_sum, Y_f32, M, N, K, int(blockIdx.x));
}

template <bool SPLIT_K, int MAX_M = 16, bool KMAJ = false>
__device__ __forceinline__ void ggml_linear_q4k_t16_bn32_bk256_q8in_impl(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K, int bx)
{
    __shared__ union {
        struct {
            int8_t A[2][MAX_M][264];
            float2 xsc[2][MAX_M][9];
        } s;
        float red[2][MAX_M][32];
    } smem;

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;  // 0..3
    const int wn    = warp & 1;  // 0..1 (16 cols/warp -> 32 cols/CTA)
    const int wk    = warp >> 1; // 0..1 (128 K/warp)
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int tn    = bx * 2 + wn;

    const int a_r = tid >> 3; // 0..15
    const int a_g = tid & 7;  // 0..7 (all 128 threads active!)
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }
    const bool valid_tn = (tn * 16 < N);
    const int n_tiles = N >> 4;
    auto get_tile = [&](int sb) -> const uint8_t* {
        if (!valid_tn) return W_t16;
        if constexpr (KMAJ) {
            const int band_tn0 = tn & ~63;
            const int band_tiles = min(64, n_tiles - band_tn0);
            const int local_tn = tn & 63;
            return W_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * 2304ULL;
        } else {
            return W_t16 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * 2304ULL;
        }
    };

    auto load_a_sb = [&](int buf, int sb) {
        if (a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            smem.s.xsc[buf][a_r][a_g] = make_float2(xs_row[sb * 8 + a_g], xsum_row[sb * 8 + a_g]);
        }
    };

    int cur = 0;
    uint4 hdr_cur = {0, 0, 0, 0};
    uint4 q_cur[4];
    if (sb_start < sb_end) {
        load_a_sb(cur, sb_start);
        const uint8_t* tile0 = get_tile(sb_start);
        hdr_cur = *reinterpret_cast<const uint4*>(tile0 + l16 * 16);
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            q_cur[sg] = *reinterpret_cast<const uint4*>(tile0 + 256 + g * 256 + l16 * 16);
        }
        __syncthreads();
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const int nxt = cur ^ 1;
        uint4 hdr_nxt = {0, 0, 0, 0};
        uint4 q_nxt[4];
        if (sb + 1 < sb_end) {
            load_a_sb(nxt, sb + 1);
            const uint8_t* tile_nxt = get_tile(sb + 1);
            hdr_nxt = *reinterpret_cast<const uint4*>(tile_nxt + l16 * 16);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                q_nxt[sg] = *reinterpret_cast<const uint4*>(tile_nxt + 256 + g * 256 + l16 * 16);
            }
        }

        const float d    = fp16_bits_to_f32(uint16_t(hdr_cur.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr_cur.x >> 16));
        const uint32_t sc_u[3] = {hdr_cur.y, hdr_cur.z, hdr_cur.w};

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            uint8_t sc, mn;
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
            const float ds = d * float(sc);
            const float dm = dmin * float(mn);

            const uint4 q = q_cur[sg];
            int4 w0, w1;
            w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
            w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
            w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);

            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float2 xsc = smem.s.xsc[cur][m_idx][g];
                acc[i] += (xsc.x * ds) * float(iacc[i]) - dm * xsc.y;
            }
        }
        __syncthreads();
        cur = nxt;
        hdr_cur = hdr_nxt;
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) q_cur[sg] = q_nxt[sg];
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        smem.red[wk][2 * i + hi][col] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = bx * 32 + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = smem.red[0][m_idx][col] + smem.red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = val;
                }
            }
        }
    }
}

template <bool SPLIT_K, int MAX_M = 16, bool KMAJ = false>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_t16_bn32_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    ggml_linear_q4k_t16_bn32_bk256_q8in_impl<SPLIT_K, MAX_M, KMAJ>(
        W_t16, X_i8, X_scale, X_sum, Y_f32, M, N, K, int(blockIdx.x));
}

template <int MAX_M = 16, bool KMAJ = false>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_t16_quad_bn32_bk256_q8in_gfx11_kernel(
    Q4kQuadSpec spec,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int M, int K)
{
    const int bx = int(blockIdx.x);
    int p = 0;
    if (bx >= spec.cta_off[2]) p = (bx >= spec.cta_off[3]) ? 3 : 2;
    else if (bx >= spec.cta_off[1]) p = 1;
    ggml_linear_q4k_t16_bn32_bk256_q8in_impl<false, MAX_M, KMAJ>(
        spec.w[p], X_i8, X_scale, X_sum, spec.y[p], M, spec.n[p], K, bx - spec.cta_off[p]);
}

template <bool SPLIT_K, int MAX_M = 16, bool KMAJ = false>
__device__ __forceinline__ void ggml_linear_q4k_t16_bn32_bk512_q8in_impl(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K, int bx)
{
    __shared__ union {
        struct {
            int8_t A[MAX_M][520];
            float2 xsc[MAX_M][16];
        } s;
        float red[2][MAX_M][32];
    } smem;

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int tn    = bx * 2 + wn;

    const int a_r = tid >> 3;
    const int a_g = tid & 7;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }
    const bool valid_tn = (tn * 16 < N);
    const int n_tiles = N >> 4;
    auto get_tile = [&](int sb) -> const uint8_t* {
        if (!valid_tn) return W_t16;
        if constexpr (KMAJ) {
            const int band_tn0 = tn & ~63;
            const int band_tiles = min(64, n_tiles - band_tn0);
            const int local_tn = tn & 63;
            return W_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * 2304ULL;
        } else {
            return W_t16 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * 2304ULL;
        }
    };

    for (int sb = sb_start; sb < sb_end; sb += 2) {
        const bool has1 = (sb + 1 < sb_end);
        if (a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            smem.s.xsc[a_r][a_g] = make_float2(xs_row[sb * 8 + a_g], xsum_row[sb * 8 + a_g]);
            if (has1) {
                *reinterpret_cast<uint4*>(&smem.s.A[a_r][256 + a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + (sb + 1) * 256 + a_g * 32 + 0);
                *reinterpret_cast<uint4*>(&smem.s.A[a_r][256 + a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + (sb + 1) * 256 + a_g * 32 + 16);
                smem.s.xsc[a_r][8 + a_g] = make_float2(xs_row[(sb + 1) * 8 + a_g], xsum_row[(sb + 1) * 8 + a_g]);
            }
        }
        const uint8_t* t0 = get_tile(sb);
        const uint4 hdr0 = *reinterpret_cast<const uint4*>(t0 + l16 * 16);
        uint4 q0[4], q1[4];
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            q0[sg] = *reinterpret_cast<const uint4*>(t0 + 256 + g * 256 + l16 * 16);
        }
        uint4 hdr1 = {0, 0, 0, 0};
        if (has1) {
            const uint8_t* t1 = get_tile(sb + 1);
            hdr1 = *reinterpret_cast<const uint4*>(t1 + l16 * 16);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                q1[sg] = *reinterpret_cast<const uint4*>(t1 + 256 + g * 256 + l16 * 16);
            }
        }
        __syncthreads();

        auto run_sb = [&](const uint4& hdr, const uint4* q_arr, int a_off, int x_off) {
            const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
            const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
            const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                uint8_t sc, mn;
                get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
                const float ds = d * float(sc);
                const float dm = dmin * float(mn);
                const uint4 q = q_arr[sg];
                int4 w0, w1;
                w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
                w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
                w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
                w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);
                const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 0]));
                const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[l16][a_off + g * 32 + 16]));
                wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
                iacc = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc);
                iacc = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc);
                #pragma unroll
                for (int i = 0; i < (MAX_M / 2); ++i) {
                    const int m_idx = 2 * i + hi;
                    const float2 xsc = smem.s.xsc[m_idx][x_off + g];
                    acc[i] += (xsc.x * ds) * float(iacc[i]) - dm * xsc.y;
                }
            }
        };
        run_sb(hdr0, q0, 0, 0);
        if (has1) run_sb(hdr1, q1, 256, 8);
        __syncthreads();
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        smem.red[wk][2 * i + hi][col] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = bx * 32 + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = smem.red[0][m_idx][col] + smem.red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = val;
                }
            }
        }
    }
}

template <bool SPLIT_K, int MAX_M = 16, bool KMAJ = false>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_t16_bn32_bk512_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    ggml_linear_q4k_t16_bn32_bk512_q8in_impl<SPLIT_K, MAX_M, KMAJ>(
        W_t16, X_i8, X_scale, X_sum, Y_f32, M, N, K, int(blockIdx.x));
}

template <bool SPLIT_K, int MAX_M = 16>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_t16_bn32_nol_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    __shared__ float s_red[2][16][32];

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;  // 0..3
    const int wn    = warp & 1;  // 0..1 (16 cols/warp -> 32 cols/CTA)
    const int wk    = warp >> 1; // 0..1 (128 K/warp)
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int bx    = int(blockIdx.x);
    const int tn    = bx * 2 + wn;

    const int ng_tot = K >> 5;
    const int m_l16 = min(l16, M - 1);
    const int8_t* x_l16 = X_i8 + size_t(m_l16) * size_t(K);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }
    const bool valid_tn = (tn * 16 < N);
    const uint8_t* tn_base = valid_tn ? (W_t16 + size_t(tn) * size_t(n_sb) * 2304ULL) : W_t16;

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const uint8_t* tile = tn_base + size_t(sb) * 2304ULL;
        const uint4 hdr = *reinterpret_cast<const uint4*>(tile + l16 * 16);
        uint4 q_arr[4];
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            q_arr[sg] = *reinterpret_cast<const uint4*>(tile + 256 + g * 256 + l16 * 16);
        }
        const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
        const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            uint8_t sc, mn;
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
            const float ds = d * float(sc);
            const float dm = dmin * float(mn);

            const uint4 q = q_arr[sg];
            int4 w0, w1;
            w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
            w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
            w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);

            const int x_off = sb * 256 + g * 32;
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(x_l16 + x_off + 0));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(x_l16 + x_off + 16));
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc);
            iacc = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc);

            const int g_off = sb * 8 + g;
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = min(2 * i + hi, M - 1);
                const float xs  = X_scale[size_t(m_idx) * size_t(ng_tot) + size_t(g_off)];
                const float xsm = X_sum[size_t(m_idx) * size_t(ng_tot) + size_t(g_off)];
                acc[i] += (xs * ds) * float(iacc[i]) - dm * xsm;
            }
        }
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        s_red[wk][2 * i + hi][col] = acc[i];
    }
    __syncthreads();

    if (wk == 0) {
        const int n0 = bx * 32 + col;
        if (n0 < N) {
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = s_red[0][m_idx][col] + s_red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = val;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void ggml_linear_q4k_t16_quad_bn64_bk256_q8in_gfx11_kernel(
    Q4kQuadSpec spec,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int M, int K)
{
    const int bx = int(blockIdx.x);
    int p = 0;
    if (bx >= spec.cta_off[2]) p = (bx >= spec.cta_off[3]) ? 3 : 2;
    else if (bx >= spec.cta_off[1]) p = 1;
    ggml_linear_q4k_t16_bn64_bk256_q8in_impl<false, 16>(
        spec.w[p], X_i8, X_scale, X_sum, spec.y[p], M, spec.n[p], K, bx - spec.cta_off[p]);
}

__global__ __launch_bounds__(256)
void ggml_q4k_t16_gate_up_silu_bn64_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_gate_t16,
    const uint8_t* __restrict__ W_up_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K)
{
    __shared__ int8_t  s_A[2][16][264];
    __shared__ float   s_xs[2][16][9];
    __shared__ float   s_xsum[2][16][9];
    __shared__ __half  s_red0[2][16][64];
    __shared__ __half  s_red1[2][16][64];

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int wn    = warp & 3;
    const int wk    = warp >> 2;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int tn    = int(blockIdx.x) * 4 + wn;

    const int a_r = tid >> 4;
    const int a_g = tid & 15;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    const bool valid_tn = (tn * 16 < N);
    const uint8_t* g_base = valid_tn ? (W_gate_t16 + size_t(tn) * size_t(n_sb) * 2304ULL) : W_gate_t16;
    const uint8_t* u_base = valid_tn ? (W_up_t16   + size_t(tn) * size_t(n_sb) * 2304ULL) : W_up_t16;

    auto load_a_sb = [&](int buf, int sb) {
        if (a_g < 8) {
            *reinterpret_cast<uint4*>(&s_A[buf][a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&s_A[buf][a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            s_xs[buf][a_r][a_g]   = xs_row[sb * 8 + a_g];
            s_xsum[buf][a_r][a_g] = xsum_row[sb * 8 + a_g];
        }
    };

    int cur = 0;
    load_a_sb(cur, 0);
    __syncthreads();

    for (int sb = 0; sb < n_sb; ++sb) {
        const int nxt = cur ^ 1;
        if (sb + 1 < n_sb) load_a_sb(nxt, sb + 1);

        const uint8_t* tg = g_base + size_t(sb) * 2304ULL;
        const uint8_t* tu = u_base + size_t(sb) * 2304ULL;
        const uint4 hg = *reinterpret_cast<const uint4*>(tg + l16 * 16);
        const uint4 hu = *reinterpret_cast<const uint4*>(tu + l16 * 16);
        const float dg  = fp16_bits_to_f32(uint16_t(hg.x & 0xFFFFu));
        const float dmg = fp16_bits_to_f32(uint16_t(hg.x >> 16));
        const float du  = fp16_bits_to_f32(uint16_t(hu.x & 0xFFFFu));
        const float dmu = fp16_bits_to_f32(uint16_t(hu.x >> 16));
        const uint32_t scg_u[3] = {hg.y, hg.z, hg.w};
        const uint32_t scu_u[3] = {hu.y, hu.z, hu.w};

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            uint8_t scg, mng, scu, mnu;
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(scg_u), scg, mng);
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(scu_u), scu, mnu);
            const float dsg = dg * float(scg), dmg_f = dmg * float(mng);
            const float dsu = du * float(scu), dmu_f = dmu * float(mnu);

            const uint4 qg = *reinterpret_cast<const uint4*>(tg + 256 + g * 256 + l16 * 16);
            const uint4 qu = *reinterpret_cast<const uint4*>(tu + 256 + g * 256 + l16 * 16);
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[cur][l16][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[cur][l16][g * 32 + 16]));

            int4 w0, w1;
            w0.x = int(qg.x & 0x0F0F0F0Fu); w0.y = int(qg.y & 0x0F0F0F0Fu);
            w0.z = int(qg.z & 0x0F0F0F0Fu); w0.w = int(qg.w & 0x0F0F0F0Fu);
            w1.x = int((qg.x >> 4) & 0x0F0F0F0Fu); w1.y = int((qg.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((qg.z >> 4) & 0x0F0F0F0Fu); w1.w = int((qg.w >> 4) & 0x0F0F0F0Fu);
            wmma_i32x8_t ig = {0, 0, 0, 0, 0, 0, 0, 0};
            ig = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), ig);
            ig = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), ig);

            w0.x = int(qu.x & 0x0F0F0F0Fu); w0.y = int(qu.y & 0x0F0F0F0Fu);
            w0.z = int(qu.z & 0x0F0F0F0Fu); w0.w = int(qu.w & 0x0F0F0F0Fu);
            w1.x = int((qu.x >> 4) & 0x0F0F0F0Fu); w1.y = int((qu.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((qu.z >> 4) & 0x0F0F0F0Fu); w1.w = int((qu.w >> 4) & 0x0F0F0F0Fu);
            wmma_i32x8_t iu = {0, 0, 0, 0, 0, 0, 0, 0};
            iu = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iu);
            iu = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iu);

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_idx = 2 * i + hi;
                const float xs = s_xs[cur][m_idx][g], xsm = s_xsum[cur][m_idx][g];
                acc0[i] += (xs * dsg) * float(ig[i]) - dmg_f * xsm;
                acc1[i] += (xs * dsu) * float(iu[i]) - dmu_f * xsm;
            }
        }
        __syncthreads();
        cur = nxt;
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red0[wk][2 * i + hi][col] = __float2half(acc0[i]);
        s_red1[wk][2 * i + hi][col] = __float2half(acc1[i]);
    }
    __syncthreads();

    if (wk == 0 && (wn & 1) == 0) {
        const int g32 = int(blockIdx.x) * 2 + (wn >> 1);
        if (g32 * 32 < N) {
            const int ng_out = N >> 5;
            const int c_off = wn * 16 + lane;
            for (int m = 0; m < M; ++m) {
                const float vg = __half2float(s_red0[0][m][c_off]) + __half2float(s_red0[1][m][c_off]);
                const float vu = __half2float(s_red1[0][m][c_off]) + __half2float(s_red1[1][m][c_off]);
                const float val = (vg / (1.0f + expf(-vg))) * vu;
                float mx = fabsf(val);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
                const int qi = max(-127, min(127, __float2int_rn(val / xs)));
                out_i8[size_t(m) * size_t(N) + size_t(g32 * 32 + lane)] = static_cast<int8_t>(qi);
                float qsum = float(qi);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
                if (lane == 0) {
                    out_scale[size_t(m) * size_t(ng_out) + size_t(g32)] = xs;
                    out_sum[size_t(m) * size_t(ng_out) + size_t(g32)]   = qsum * xs;
                }
            }
        }
    }
}

template <bool KMAJ = false>
__global__ __launch_bounds__(16)
void ggml_q4k_t16_to_bf16_kernel(
    const uint8_t* __restrict__ src_t16,
    __nv_bfloat16* __restrict__ dst_bf16,
    int K, int n_sb, int tn_off = 0, int n_tiles_tot = 0)
{
    const int tn = int(blockIdx.x);
    const int sb = int(blockIdx.y);
    const int r  = int(threadIdx.x);
    const uint8_t* tile;
    if constexpr (KMAJ) {
        const int g_tn = tn_off + tn;
        const int band_tn0 = g_tn & ~63;
        const int band_tiles = min(64, n_tiles_tot - band_tn0);
        const int local_tn = g_tn & 63;
        tile = src_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * 2304ULL;
    } else {
        tile = src_t16 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * 2304ULL;
    }
    const uint4 hdr = *reinterpret_cast<const uint4*>(tile + r * 16);
    const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
    const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
    __nv_bfloat16* out = dst_bf16 + size_t(tn * 16 + r) * size_t(K) + size_t(sb * 256);

    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        uint8_t sc, mn;
        get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
        const float ds = d * float(sc);
        const float dm = dmin * float(mn);
        const uint4 q = *reinterpret_cast<const uint4*>(tile + 256 + g * 256 + r * 16);
        const uint32_t words[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t qw = words[w];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t byte_v = (qw >> (b * 8)) & 0xFFu;
                out[g * 32 + w * 4 + b]      = __float2bfloat16(ds * float(byte_v & 0xFu) - dm);
                out[g * 32 + w * 4 + b + 16] = __float2bfloat16(ds * float((byte_v >> 4) & 0xFu) - dm);
            }
        }
    }
}

bool launch_ggml_q4k_repack_t16(
    const void* src_q4k, void* dst_t16,
    int N, int K, cudaStream_t stream, bool kmaj)
{
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(src_q4k) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(dst_t16) & 15u) != 0)) {
        return false;
    }
    const int n_sb = K >> 8;
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    dim3 grid(N >> 4, n_sb);
    if (kmaj) {
        ggml_q4k_repack_t16_kernel<true><<<grid, 16, 0, stream>>>(
            static_cast<const uint8_t*>(src_q4k), static_cast<uint8_t*>(dst_t16), n_sb, rb);
    } else {
        ggml_q4k_repack_t16_kernel<false><<<grid, 16, 0, stream>>>(
            static_cast<const uint8_t*>(src_q4k), static_cast<uint8_t*>(dst_t16), n_sb, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

template <bool SPLIT_K, int MAX_M = 16>
__global__ __launch_bounds__(256)
void ggml_linear_q4k_t16_bn128_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_f32,
    int M, int N, int K)
{
    __shared__ int8_t  s_A[2][16][264];
    __shared__ float   s_xs[2][16][9];
    __shared__ float   s_xsum[2][16][9];
    __shared__ float   s_red[2][16][64];

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int wn    = warp & 3;
    const int wk    = warp >> 2;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int tn0   = int(blockIdx.x) * 8 + wn;
    const int tn1   = tn0 + 4;

    const int a_r = tid >> 4;
    const int a_g = tid & 15;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int n_sb = K >> 8;
    int sb_start = 0, sb_end = n_sb;
    if constexpr (SPLIT_K) {
        const int sid = int(blockIdx.y), ns = int(gridDim.y);
        sb_start = (sid * n_sb) / ns;
        sb_end   = ((sid + 1) * n_sb) / ns;
    }
    const uint8_t* base0 = W_t16 + size_t(tn0) * size_t(n_sb) * 2304ULL;
    const uint8_t* base1 = (tn1 * 16 < N) ? (W_t16 + size_t(tn1) * size_t(n_sb) * 2304ULL) : base0;

    auto load_a_sb = [&](int buf, int sb) {
        if (a_g < 8) {
            *reinterpret_cast<uint4*>(&s_A[buf][a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&s_A[buf][a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            s_xs[buf][a_r][a_g]   = xs_row[sb * 8 + a_g];
            s_xsum[buf][a_r][a_g] = xsum_row[sb * 8 + a_g];
        }
    };

    int cur = 0;
    if (sb_start < sb_end) {
        load_a_sb(cur, sb_start);
        __syncthreads();
    }

    for (int sb = sb_start; sb < sb_end; ++sb) {
        const int nxt = cur ^ 1;
        if (sb + 1 < sb_end) load_a_sb(nxt, sb + 1);

        const uint8_t* t0 = base0 + size_t(sb) * 2304ULL;
        const uint8_t* t1 = base1 + size_t(sb) * 2304ULL;
        const uint4 hdr0 = *reinterpret_cast<const uint4*>(t0 + l16 * 16);
        const uint4 hdr1 = *reinterpret_cast<const uint4*>(t1 + l16 * 16);
        const float d0    = fp16_bits_to_f32(uint16_t(hdr0.x & 0xFFFFu));
        const float dmin0 = fp16_bits_to_f32(uint16_t(hdr0.x >> 16));
        const float d1    = fp16_bits_to_f32(uint16_t(hdr1.x & 0xFFFFu));
        const float dmin1 = fp16_bits_to_f32(uint16_t(hdr1.x >> 16));
        const uint32_t sc0_u[3] = {hdr0.y, hdr0.z, hdr0.w};
        const uint32_t sc1_u[3] = {hdr1.y, hdr1.z, hdr1.w};

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc0_u), sc0, mn0);
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc1_u), sc1, mn1);
            const float ds0 = d0 * float(sc0), dm0 = dmin0 * float(mn0);
            const float ds1 = d1 * float(sc1), dm1 = dmin1 * float(mn1);

            const uint4 q0 = *reinterpret_cast<const uint4*>(t0 + 256 + g * 256 + l16 * 16);
            const uint4 q1 = *reinterpret_cast<const uint4*>(t1 + 256 + g * 256 + l16 * 16);

            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[cur][l16][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&s_A[cur][l16][g * 32 + 16]));

            int4 w0, w1;
            w0.x = int(q0.x & 0x0F0F0F0Fu); w0.y = int(q0.y & 0x0F0F0F0Fu);
            w0.z = int(q0.z & 0x0F0F0F0Fu); w0.w = int(q0.w & 0x0F0F0F0Fu);
            w1.x = int((q0.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q0.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((q0.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q0.w >> 4) & 0x0F0F0F0Fu);
            wmma_i32x8_t iacc0 = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc0 = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc0);
            iacc0 = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc0);

            w0.x = int(q1.x & 0x0F0F0F0Fu); w0.y = int(q1.y & 0x0F0F0F0Fu);
            w0.z = int(q1.z & 0x0F0F0F0Fu); w0.w = int(q1.w & 0x0F0F0F0Fu);
            w1.x = int((q1.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q1.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((q1.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q1.w >> 4) & 0x0F0F0F0Fu);
            wmma_i32x8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc1 = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iacc1);
            iacc1 = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iacc1);

            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float xs = s_xs[cur][m_idx][g];
                const float xsm = s_xsum[cur][m_idx][g];
                acc0[i] += (xs * ds0) * float(iacc0[i]) - dm0 * xsm;
                acc1[i] += (xs * ds1) * float(iacc1[i]) - dm1 * xsm;
            }
        }
        __syncthreads();
        cur = nxt;
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) s_red[wk][2 * i + hi][col] = acc0[i];
    __syncthreads();
    if (wk == 0) {
        const int n0 = tn0 * 16 + l16;
        if (n0 < N) {
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = s_red[0][m_idx][col] + s_red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n0)] = val;
                }
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) s_red[wk][2 * i + hi][col] = acc1[i];
    __syncthreads();
    if (wk == 0) {
        const int n1 = tn1 * 16 + l16;
        if (n1 < N) {
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                if (m_idx < M) {
                    const float val = s_red[0][m_idx][col] + s_red[1][m_idx][col];
                    if constexpr (SPLIT_K) atomicAdd(&Y_f32[size_t(m_idx) * size_t(N) + size_t(n1)], val);
                    else Y_f32[size_t(m_idx) * size_t(N) + size_t(n1)] = val;
                }
            }
        }
    }
}

bool launch_ggml_q4k_t16_linear_q8_in(
    const void* W_t16_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y_f32, int M, int N, int K, cudaStream_t stream, bool kmaj)
{
    if (M <= 0 || M > 16 || (N & 15) != 0 || (K & 255) != 0 ||
        ((reinterpret_cast<uintptr_t>(W_t16_dev) & 15u) != 0)) {
        return false;
    }
    const int n_sb = K >> 8;
    if (std::getenv("NEFON_T16_NOL") != nullptr) {
        const int gx32 = (N + 31) / 32;
        dim3 grid(gx32);
        ggml_linear_q4k_t16_bn32_nol_q8in_gfx11_kernel<false, 16><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    const bool use_bn64 = (std::getenv("NEFON_T16_BN64") != nullptr) ||
                          (M > 8 && N >= 65536 && std::getenv("NEFON_NO_LMHEAD_BN64") == nullptr);
    if (!use_bn64) {
        const int gx32 = (N + 31) / 32;
        int sk = (gx32 < 144 && n_sb >= 4) ? std::min(4, std::max(1, 208 / gx32)) : 1;
        if (sk == 1 && gx32 >= 144 && gx32 < 288 && (gx32 % 48) != 0 && n_sb >= 32 &&
            std::getenv("NEFON_NO_SK3") == nullptr) {
            sk = 3;
        }
        const bool use_bk512 = (K >= 16384 && std::getenv("NEFON_NO_BK512") == nullptr) || (std::getenv("NEFON_T16_BK512") != nullptr);
        auto dispatch_bn32 = [&](auto tag_sk, auto tag_km) {
            constexpr bool SK = decltype(tag_sk)::value;
            constexpr bool KM = decltype(tag_km)::value;
            dim3 grid = SK ? dim3(gx32, sk) : dim3(gx32);
            if (use_bk512) {
                if (M <= 8) {
                    ggml_linear_q4k_t16_bn32_bk512_q8in_gfx11_kernel<SK, 8, KM><<<grid, 128, 0, stream>>>(
                        static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
                } else {
                    ggml_linear_q4k_t16_bn32_bk512_q8in_gfx11_kernel<SK, 16, KM><<<grid, 128, 0, stream>>>(
                        static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
                }
            } else if (M <= 8) {
                ggml_linear_q4k_t16_bn32_bk256_q8in_gfx11_kernel<SK, 8, KM><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
            } else {
                ggml_linear_q4k_t16_bn32_bk256_q8in_gfx11_kernel<SK, 16, KM><<<grid, 128, 0, stream>>>(
                    static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
            }
        };
        if (sk > 1) {
            HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
            if (kmaj) dispatch_bn32(std::true_type{}, std::true_type{});
            else      dispatch_bn32(std::true_type{}, std::false_type{});
        } else {
            if (kmaj) dispatch_bn32(std::false_type{}, std::true_type{});
            else      dispatch_bn32(std::false_type{}, std::false_type{});
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    const int gx64 = (N + 63) / 64;
    const int sk = (std::getenv("NEFON_T16_SK2") != nullptr && n_sb >= 4)
        ? 2
        : ((gx64 < 144 && n_sb >= 4) ? std::min(4, std::max(1, 208 / gx64)) : 1);
    if (sk > 1) {
        HF_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, size_t(M) * size_t(N) * sizeof(float), stream));
        dim3 grid(gx64, sk);
        if (kmaj) {
            ggml_linear_q4k_t16_bn64_bk256_q8in_gfx11_kernel<true, 16, true><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
        } else {
            ggml_linear_q4k_t16_bn64_bk256_q8in_gfx11_kernel<true, 16, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
        }
    } else {
        dim3 grid(gx64);
        if (kmaj) {
            ggml_linear_q4k_t16_bn64_bk256_q8in_gfx11_kernel<false, 16, true><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
        } else {
            ggml_linear_q4k_t16_bn64_bk256_q8in_gfx11_kernel<false, 16, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_t16_dev), x_i8, x_scale, x_sum, y_f32, M, N, K);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

bool launch_ggml_q4k_t16_quad_q8_in(
    const void* W0_dev, const void* W1_dev, const void* W2_dev, const void* W3_dev,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y0_f32, float* y1_f32, float* y2_f32, float* y3_f32,
    int M, int N0, int N1, int N2, int N3, int K, cudaStream_t stream, bool kmaj)
{
    if (M <= 0 || M > 16 || (K & 255) != 0 || ((N0 | N1 | N2 | N3) & 15) != 0 ||
        (std::getenv("NEFON_NO_Q8IN") != nullptr) || (std::getenv("NEFON_NO_Q4K_T16") != nullptr) ||
        ((reinterpret_cast<uintptr_t>(W0_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W1_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W2_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W3_dev) & 15u) != 0)) {
        return false;
    }
    Q4kQuadSpec spec{};
    spec.w[0] = static_cast<const uint8_t*>(W0_dev); spec.y[0] = y0_f32; spec.n[0] = N0;
    spec.w[1] = static_cast<const uint8_t*>(W1_dev); spec.y[1] = y1_f32; spec.n[1] = N1;
    spec.w[2] = static_cast<const uint8_t*>(W2_dev); spec.y[2] = y2_f32; spec.n[2] = N2;
    spec.w[3] = static_cast<const uint8_t*>(W3_dev); spec.y[3] = y3_f32; spec.n[3] = N3;
    spec.cta_off[0] = 0;
    if (std::getenv("NEFON_T16_BN64") == nullptr) {
        for (int i = 0; i < 4; ++i) spec.cta_off[i + 1] = spec.cta_off[i] + (spec.n[i] + 31) / 32;
        dim3 grid(spec.cta_off[4]);
        if (M <= 8) {
            if (kmaj) ggml_linear_q4k_t16_quad_bn32_bk256_q8in_gfx11_kernel<8, true><<<grid, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, M, K);
            else      ggml_linear_q4k_t16_quad_bn32_bk256_q8in_gfx11_kernel<8, false><<<grid, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, M, K);
        } else {
            if (kmaj) ggml_linear_q4k_t16_quad_bn32_bk256_q8in_gfx11_kernel<16, true><<<grid, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, M, K);
            else      ggml_linear_q4k_t16_quad_bn32_bk256_q8in_gfx11_kernel<16, false><<<grid, 128, 0, stream>>>(spec, x_i8, x_scale, x_sum, M, K);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    if (kmaj) return false;
    for (int i = 0; i < 4; ++i) spec.cta_off[i + 1] = spec.cta_off[i] + (spec.n[i] + 63) / 64;
    dim3 grid(spec.cta_off[4]);
    ggml_linear_q4k_t16_quad_bn64_bk256_q8in_gfx11_kernel<<<grid, 256, 0, stream>>>(
        spec, x_i8, x_scale, x_sum, M, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

template <int MAX_M = 8, bool KMAJ = false>
__global__ __launch_bounds__(128)
void ggml_q4k_t16_gate_up_silu_bn32_bk256_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_gate_t16,
    const uint8_t* __restrict__ W_up_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K)
{
    __shared__ union {
        struct {
            int8_t A[2][MAX_M][264];
            float2 xsc[2][MAX_M][9];
        } s;
        float red[2][MAX_M][32];
    } smem;

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int wn    = warp & 1;
    const int wk    = warp >> 1;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int bx    = int(blockIdx.x);
    const int tn    = bx * 2 + wn;

    const int a_r = tid >> 3;
    const int a_g = tid & 7;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc_g[MAX_M / 2];
    float acc_u[MAX_M / 2];
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    const int n_sb = K >> 8;
    const int n_tiles = N >> 4;
    const bool valid_tn = (tn * 16 < N);
    auto get_tile = [&](const uint8_t* W, int sb) -> const uint8_t* {
        if (!valid_tn) return W;
        if constexpr (KMAJ) {
            const int band_tn0 = tn & ~63;
            const int band_tiles = min(64, n_tiles - band_tn0);
            const int local_tn = tn & 63;
            return W + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * 2304ULL;
        } else {
            return W + (size_t(tn) * size_t(n_sb) + size_t(sb)) * 2304ULL;
        }
    };

    auto load_a_sb = [&](int buf, int sb) {
        if (a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            smem.s.xsc[buf][a_r][a_g] = make_float2(xs_row[sb * 8 + a_g], xsum_row[sb * 8 + a_g]);
        }
    };

    int cur = 0;
    load_a_sb(cur, 0);
    __syncthreads();

    for (int sb = 0; sb < n_sb; ++sb) {
        const int nxt = cur ^ 1;
        if (sb + 1 < n_sb) load_a_sb(nxt, sb + 1);

        const uint8_t* tg = get_tile(W_gate_t16, sb);
        const uint8_t* tu = get_tile(W_up_t16, sb);
        const uint4 hg = *reinterpret_cast<const uint4*>(tg + l16 * 16);
        const uint4 hu = *reinterpret_cast<const uint4*>(tu + l16 * 16);
        const float dg  = fp16_bits_to_f32(uint16_t(hg.x & 0xFFFFu));
        const float dmg = fp16_bits_to_f32(uint16_t(hg.x >> 16));
        const float du  = fp16_bits_to_f32(uint16_t(hu.x & 0xFFFFu));
        const float dmu = fp16_bits_to_f32(uint16_t(hu.x >> 16));
        const uint32_t scg_u[3] = {hg.y, hg.z, hg.w};
        const uint32_t scu_u[3] = {hu.y, hu.z, hu.w};

        uint4 q_arr[4];
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            q_arr[sg] = *reinterpret_cast<const uint4*>(tg + 256 + g * 256 + l16 * 16);
        }
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            uint8_t scg, mng;
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(scg_u), scg, mng);
            const float dsg = dg * float(scg), dmg_f = dmg * float(mng);
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
            const uint4 qg = q_arr[sg];
            int4 w0, w1;
            w0.x = int(qg.x & 0x0F0F0F0Fu); w0.y = int(qg.y & 0x0F0F0F0Fu);
            w0.z = int(qg.z & 0x0F0F0F0Fu); w0.w = int(qg.w & 0x0F0F0F0Fu);
            w1.x = int((qg.x >> 4) & 0x0F0F0F0Fu); w1.y = int((qg.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((qg.z >> 4) & 0x0F0F0F0Fu); w1.w = int((qg.w >> 4) & 0x0F0F0F0Fu);
            wmma_i32x8_t ig = {0, 0, 0, 0, 0, 0, 0, 0};
            ig = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), ig);
            ig = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), ig);
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float2 xsc = smem.s.xsc[cur][m_idx][g];
                acc_g[i] += (xsc.x * dsg) * float(ig[i]) - dmg_f * xsc.y;
            }
        }

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            q_arr[sg] = *reinterpret_cast<const uint4*>(tu + 256 + g * 256 + l16 * 16);
        }
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            uint8_t scu, mnu;
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(scu_u), scu, mnu);
            const float dsu = du * float(scu), dmu_f = dmu * float(mnu);
            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
            const uint4 qu = q_arr[sg];
            int4 w0, w1;
            w0.x = int(qu.x & 0x0F0F0F0Fu); w0.y = int(qu.y & 0x0F0F0F0Fu);
            w0.z = int(qu.z & 0x0F0F0F0Fu); w0.w = int(qu.w & 0x0F0F0F0Fu);
            w1.x = int((qu.x >> 4) & 0x0F0F0F0Fu); w1.y = int((qu.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((qu.z >> 4) & 0x0F0F0F0Fu); w1.w = int((qu.w >> 4) & 0x0F0F0F0Fu);
            wmma_i32x8_t iu = {0, 0, 0, 0, 0, 0, 0, 0};
            iu = wmma_iu8_16x16x16(a0, __builtin_bit_cast(wmma_iu8x16_t, w0), iu);
            iu = wmma_iu8_16x16x16(a1, __builtin_bit_cast(wmma_iu8x16_t, w1), iu);
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float2 xsc = smem.s.xsc[cur][m_idx][g];
                acc_u[i] += (xsc.x * dsu) * float(iu[i]) - dmu_f * xsc.y;
            }
        }
        __syncthreads();
        cur = nxt;
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        smem.red[wk][2 * i + hi][col] = acc_g[i];
    }
    __syncthreads();
    float g_vals[MAX_M / 4];
    #pragma unroll
    for (int k = 0; k < (MAX_M / 4); ++k) {
        const int m = warp + k * 4;
        g_vals[k] = smem.red[0][m][lane] + smem.red[1][m][lane];
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        smem.red[wk][2 * i + hi][col] = acc_u[i];
    }
    __syncthreads();

    if (bx * 32 + lane < N) {
        const int ng_out = N >> 5;
        #pragma unroll
        for (int k = 0; k < (MAX_M / 4); ++k) {
            const int m = warp + k * 4;
            if (m < M) {
                const float g = g_vals[k];
                const float u = smem.red[0][m][lane] + smem.red[1][m][lane];
                const float val = (g / (1.0f + __expf(-g))) * u;
                float mx = fabsf(val);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
                const int qi = max(-127, min(127, __float2int_rn(val / xs)));
                out_i8[size_t(m) * size_t(N) + size_t(bx * 32 + lane)] = static_cast<int8_t>(qi);
                float qsum = float(qi);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
                if (lane == 0) {
                    out_scale[size_t(m) * size_t(ng_out) + size_t(bx)] = xs;
                    out_sum[size_t(m) * size_t(ng_out) + size_t(bx)]   = qsum * xs;
                }
            }
        }
    }
}

template <int MAX_M = 16, bool KMAJ = false>
__global__ __launch_bounds__(256)
void ggml_q4k_t16_gate_up_silu_bn32_w8_q8in_gfx11_kernel(
    const uint8_t* __restrict__ W_gate_t16,
    const uint8_t* __restrict__ W_up_t16,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K)
{
    __shared__ union {
        struct {
            int8_t A[2][MAX_M][264];
            float2 xsc[2][MAX_M][9];
        } s;
        float red[2][2][MAX_M][32];
    } smem;

    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;       // 0..7
    const int wg    = warp >> 2;      // 0: gate, 1: up
    const int wn    = warp & 1;       // 0..1 (16 cols/warp -> 32 cols/CTA)
    const int wk    = (warp >> 1) & 1;// 0..1 (128 K/warp)
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int bx    = int(blockIdx.x);
    const int tn    = bx * 2 + wn;

    const int a_r = tid >> 3;         // 0..15 when tid < 128
    const int a_g = tid & 7;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc[MAX_M / 2];
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) acc[i] = 0.0f;

    const int n_sb = K >> 8;
    const int n_tiles = N >> 4;
    const bool valid_tn = (tn * 16 < N);
    const uint8_t* W_base = (wg == 0) ? W_gate_t16 : W_up_t16;
    auto get_tile = [&](int sb) -> const uint8_t* {
        if (!valid_tn) return W_base;
        if constexpr (KMAJ) {
            const int band_tn0 = tn & ~63;
            const int band_tiles = min(64, n_tiles - band_tn0);
            const int local_tn = tn & 63;
            return W_base + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * 2304ULL;
        } else {
            return W_base + (size_t(tn) * size_t(n_sb) + size_t(sb)) * 2304ULL;
        }
    };

    auto load_a_sb = [&](int buf, int sb) {
        if (tid < 128 && a_r < MAX_M) {
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
            *reinterpret_cast<uint4*>(&smem.s.A[buf][a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
            smem.s.xsc[buf][a_r][a_g] = make_float2(xs_row[sb * 8 + a_g], xsum_row[sb * 8 + a_g]);
        }
    };

    int cur = 0;
    uint4 hdr_cur = {0, 0, 0, 0};
    uint4 q_cur[4];
    if (n_sb > 0) {
        load_a_sb(cur, 0);
        const uint8_t* tile0 = get_tile(0);
        hdr_cur = *reinterpret_cast<const uint4*>(tile0 + l16 * 16);
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            q_cur[sg] = *reinterpret_cast<const uint4*>(tile0 + 256 + g * 256 + l16 * 16);
        }
        __syncthreads();
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        const int nxt = cur ^ 1;
        uint4 hdr_nxt = {0, 0, 0, 0};
        uint4 q_nxt[4];
        if (sb + 1 < n_sb) {
            load_a_sb(nxt, sb + 1);
            const uint8_t* tile_nxt = get_tile(sb + 1);
            hdr_nxt = *reinterpret_cast<const uint4*>(tile_nxt + l16 * 16);
            #pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                const int g = wk * 4 + sg;
                q_nxt[sg] = *reinterpret_cast<const uint4*>(tile_nxt + 256 + g * 256 + l16 * 16);
            }
        }

        const float d    = fp16_bits_to_f32(uint16_t(hdr_cur.x & 0xFFFFu));
        const float dmin = fp16_bits_to_f32(uint16_t(hdr_cur.x >> 16));
        const uint32_t sc_u[3] = {hdr_cur.y, hdr_cur.z, hdr_cur.w};

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int g = wk * 4 + sg;
            uint8_t sc, mn;
            get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
            const float ds = d * float(sc);
            const float dm = dmin * float(mn);

            const uint4 q = q_cur[sg];
            int4 w0, w1;
            w0.x = int(q.x & 0x0F0F0F0Fu); w0.y = int(q.y & 0x0F0F0F0Fu);
            w0.z = int(q.z & 0x0F0F0F0Fu); w0.w = int(q.w & 0x0F0F0F0Fu);
            w1.x = int((q.x >> 4) & 0x0F0F0F0Fu); w1.y = int((q.y >> 4) & 0x0F0F0F0Fu);
            w1.z = int((q.z >> 4) & 0x0F0F0F0Fu); w1.w = int((q.w >> 4) & 0x0F0F0F0Fu);

            const wmma_iu8x16_t a0 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 0]));
            const wmma_iu8x16_t b0 = __builtin_bit_cast(wmma_iu8x16_t, w0);
            const wmma_iu8x16_t a1 = __builtin_bit_cast(wmma_iu8x16_t, *reinterpret_cast<const int4*>(&smem.s.A[cur][l16][g * 32 + 16]));
            const wmma_iu8x16_t b1 = __builtin_bit_cast(wmma_iu8x16_t, w1);
            wmma_i32x8_t iacc = {0, 0, 0, 0, 0, 0, 0, 0};
            iacc = wmma_iu8_16x16x16(a0, b0, iacc);
            iacc = wmma_iu8_16x16x16(a1, b1, iacc);
            #pragma unroll
            for (int i = 0; i < (MAX_M / 2); ++i) {
                const int m_idx = 2 * i + hi;
                const float2 xsc = smem.s.xsc[cur][m_idx][g];
                acc[i] += (xsc.x * ds) * float(iacc[i]) - dm * xsc.y;
            }
        }
        __syncthreads();
        cur = nxt;
        hdr_cur = hdr_nxt;
        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) q_cur[sg] = q_nxt[sg];
    }

    const int col = wn * 16 + l16;
    #pragma unroll
    for (int i = 0; i < (MAX_M / 2); ++i) {
        smem.red[wg][wk][2 * i + hi][col] = acc[i];
    }
    __syncthreads();

    if (bx * 32 + lane < N) {
        const int ng_out = N >> 5;
        #pragma unroll
        for (int k = 0; k < (MAX_M / 8); ++k) {
            const int m = warp + k * 8;
            if (m < M) {
                const float g = smem.red[0][0][m][lane] + smem.red[0][1][m][lane];
                const float u = smem.red[1][0][m][lane] + smem.red[1][1][m][lane];
                const float val = (g / (1.0f + __expf(-g))) * u;
                float mx = fabsf(val);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
                const int qi = max(-127, min(127, __float2int_rn(val / xs)));
                out_i8[size_t(m) * size_t(N) + size_t(bx * 32 + lane)] = static_cast<int8_t>(qi);
                float qsum = float(qi);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
                if (lane == 0) {
                    out_scale[size_t(m) * size_t(ng_out) + size_t(bx)] = xs;
                    out_sum[size_t(m) * size_t(ng_out) + size_t(bx)]   = qsum * xs;
                }
            }
        }
    }
}

bool launch_ggml_q4k_t16_gate_up_silu_q8_in(
    const void* W_gate_t16, const void* W_up_t16,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int N, int K, cudaStream_t stream, bool kmaj)
{
    if (M <= 0 || M > 16 || (N & 31) != 0 || (K & 255) != 0 ||
        (std::getenv("NEFON_NO_Q8IN") != nullptr) || (std::getenv("NEFON_NO_Q4K_T16") != nullptr) ||
        ((reinterpret_cast<uintptr_t>(W_gate_t16) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_up_t16) & 15u) != 0)) {
        return false;
    }
    if (M <= 8) {
        dim3 grid((N + 31) / 32);
        if (kmaj) {
            ggml_q4k_t16_gate_up_silu_bn32_bk256_q8in_gfx11_kernel<8, true><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
                x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        } else {
            ggml_q4k_t16_gate_up_silu_bn32_bk256_q8in_gfx11_kernel<8, false><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
                x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    if (std::getenv("NEFON_T16_BN64") == nullptr) {
        dim3 grid((N + 31) / 32);
        if (kmaj) {
            ggml_q4k_t16_gate_up_silu_bn32_w8_q8in_gfx11_kernel<16, true><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
                x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        } else {
            ggml_q4k_t16_gate_up_silu_bn32_w8_q8in_gfx11_kernel<16, false><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
                x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return true;
    }
    if (kmaj) return false;
    dim3 grid((N + 63) / 64);
    ggml_q4k_t16_gate_up_silu_bn64_bk256_q8in_gfx11_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(W_gate_t16), static_cast<const uint8_t*>(W_up_t16),
        x_i8, x_scale, x_sum, out_i8, out_scale, out_sum, M, N, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

template <bool KMAJ = false>
__global__ __launch_bounds__(256)
void ggml_q4k_t16_embed_lookup_kernel(
    const uint8_t* __restrict__ W_t16,
    const int32_t* __restrict__ d_token_ids,
    float* __restrict__ out_f32,
    int N, int K, int n_sb, int n_tiles_tot)
{
    const int m   = int(blockIdx.x);
    const int sb  = int(blockIdx.y);
    const int tid = int(threadIdx.x); // 0..255 -> element within sb
    const int tok = d_token_ids[m];
    if (tok < 0 || tok >= N) {
        out_f32[size_t(m) * size_t(K) + size_t(sb * 256 + tid)] = 0.0f;
        return;
    }
    const int tn = tok >> 4;
    const int r  = tok & 15;
    const uint8_t* tile;
    if constexpr (KMAJ) {
        const int band_tn0 = tn & ~63;
        const int band_tiles = min(64, n_tiles_tot - band_tn0);
        const int local_tn = tn & 63;
        tile = W_t16 + (size_t(band_tn0) * size_t(n_sb) + size_t(sb) * size_t(band_tiles) + size_t(local_tn)) * 2304ULL;
    } else {
        tile = W_t16 + (size_t(tn) * size_t(n_sb) + size_t(sb)) * 2304ULL;
    }
    const uint4 hdr = *reinterpret_cast<const uint4*>(tile + r * 16);
    const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
    const uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};

    const int g      = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int hi_nib = lane >> 4;
    const int word_i = l16 >> 2;
    const int byte_i = l16 & 3;
    uint8_t sc, mn;
    get_scale_min_k4(g, reinterpret_cast<const uint8_t*>(sc_u), sc, mn);
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(tile + 256 + g * 256 + r * 16 + word_i * 4);
    const uint32_t qv = (qw >> (byte_i * 8 + hi_nib * 4)) & 0xFu;
    out_f32[size_t(m) * size_t(K) + size_t(sb * 256 + tid)] = (d * float(sc)) * float(qv) - (dmin * float(mn));
}

void launch_ggml_q4k_t16_embed_lookup(
    const void* W_t16_dev, const int32_t* d_token_ids,
    float* out_f32, int M, int N, int K, cudaStream_t stream, bool kmaj)
{
    if (M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return;
    const int n_sb = K >> 8;
    const int n_tiles_tot = N >> 4;
    dim3 grid(M, n_sb);
    if (kmaj) {
        ggml_q4k_t16_embed_lookup_kernel<true><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_t16_dev), d_token_ids, out_f32, N, K, n_sb, n_tiles_tot);
    } else {
        ggml_q4k_t16_embed_lookup_kernel<false><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(W_t16_dev), d_token_ids, out_f32, N, K, n_sb, n_tiles_tot);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_ggml_q4k_t16_linear_bf16_in(
    const void* W_t16_dev, const __nv_bfloat16* x_bf16_buf, float* y_f32,
    int M, int N, int K,
    __nv_bfloat16* w_bf16_scratch, size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch, cublasHandle_t cublas, cudaStream_t stream, bool kmaj)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int n_sb = K >> 8;
    const int max_tile_n = std::max(16, int((w_bf16_scratch_elems / size_t(K)) & ~15ULL));
    const uint8_t* w_base = static_cast<const uint8_t*>(W_t16_dev);
    const float alpha = 1.0f, beta = 0.0f;
    for (int n0 = 0; n0 < N; n0 += max_tile_n) {
        const int tn = std::min(max_tile_n, N - n0);
        dim3 grid(tn >> 4, n_sb);
        if (kmaj) {
            ggml_q4k_t16_to_bf16_kernel<true><<<grid, 16, 0, stream>>>(
                w_base, w_bf16_scratch, K, n_sb, n0 >> 4, N >> 4);
        } else {
            ggml_q4k_t16_to_bf16_kernel<false><<<grid, 16, 0, stream>>>(
                w_base + size_t(n0 >> 4) * size_t(n_sb) * 2304ULL,
                w_bf16_scratch, K, n_sb);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        cublasSetStream(cublas, stream);
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K, &alpha,
            w_bf16_scratch, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K,
            &beta, y_bf16_scratch, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        const size_t tot4 = size_t(M) * size_t(tn >> 2);
        bf16_tile_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(y_bf16_scratch),
            reinterpret_cast<float4*>(y_f32), M, N >> 2, n0 >> 2, tn >> 2);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
}

bool launch_ggml_q4k_gate_up_silu_q8_in(
    const void* W_gate, const void* W_up,
    const int8_t* x_i8, const float* x_scale, const float* x_sum,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int N, int K, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || (K & 255) != 0 || (N & 31) != 0 || (std::getenv("NEFON_NO_Q8IN") != nullptr) ||
        (std::getenv("NEFON_NO_W4A8") != nullptr) || (std::getenv("NEFON_NO_WMMA_LINEAR") != nullptr)) {
        return false;
    }
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (((reinterpret_cast<uintptr_t>(W_gate) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W_up) & 15u) != 0) || ((rb & 15u) != 0)) {
        return false;
    }
    dim3 grid((N + 31) / 32);
    ggml_linear_q4k_pair_bm16_bn32_bk256_q8in_gfx11_kernel<false, true><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W_gate), static_cast<const uint8_t*>(W_up),
        x_i8, x_scale, x_sum, nullptr, nullptr, out_i8, out_scale, out_sum, M, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}

namespace {

__device__ __forceinline__ void store_f32x32_to_bf16_lds(const float vals[32], __nv_bfloat16* dst) {
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint16_t h[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = __float_as_uint(vals[k * 8 + j]);
            u += 0x7FFFu + ((u >> 16) & 1u);
            h[j] = uint16_t(u >> 16);
        }
        uint4 v;
        v.x = uint32_t(h[0]) | (uint32_t(h[1]) << 16);
        v.y = uint32_t(h[2]) | (uint32_t(h[3]) << 16);
        v.z = uint32_t(h[4]) | (uint32_t(h[5]) << 16);
        v.w = uint32_t(h[6]) | (uint32_t(h[7]) << 16);
        d4[k] = v;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void moe_ggml_gate_up_silu_wmma_gfx11_kernel(
    const void* const* __restrict__ d_gate_ptrs,
    const void* const* __restrict__ d_up_ptrs,
    const int32_t* __restrict__ d_pair_off,
    const int32_t* __restrict__ d_cnt,
    const int32_t* __restrict__ d_pair_tok,
    const __nv_bfloat16* __restrict__ x_bf16,
    __nv_bfloat16* __restrict__ inter_bf16,
    int H, int FF, size_t row_bytes_h)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bg[32][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bu[32][K_STRIDE];
    __shared__ int32_t s_tok[64];

    const int e = blockIdx.y;
    const int total_cnt = d_cnt[e];
    if (total_cnt <= 0) return;
    const int p_base = d_pair_off[e];

    const uint8_t* gate_base = static_cast<const uint8_t*>(d_gate_ptrs[e]);
    const uint8_t* up_base   = static_cast<const uint8_t*>(d_up_ptrs[e]);

    const int cta_row = blockIdx.x * 32;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1; // 0..3 (16 tokens/warp -> 64 tokens/CTA)
    const int wn   = warp & 1;  // 0..1 (16 rows/warp   -> 32 rows/CTA)

    // Precompute weight row pointers for warps 0..3 (gate: 0..63, up: 64..127)
    const uint8_t* w_row_ptr = nullptr;
    int b_r = 0, b_g = 0;
    if (tid < 128) {
        const bool is_up = (tid >= 64);
        const int t64 = tid & 63;
        b_r = t64 >> 1; // 0..31
        b_g = t64 & 1;  // 0..1
        const int gr = min(cta_row + b_r, FF - 1);
        w_row_ptr = (is_up ? up_base : gate_base) + size_t(gr) * row_bytes_h;
    }

    const int t128 = tid & 127;
    const int a_r0 = t128 >> 3; // 0..15
    const int a_k8 = t128 & 7;  // 0..7

    for (int p0 = 0; p0 < total_cnt; p0 += 64) {
        const int cnt = min(64, total_cnt - p0);
        if (tid < 64) {
            s_tok[tid] = (tid < cnt) ? d_pair_tok[p_base + p0 + tid] : d_pair_tok[p_base + p0];
        }
        __syncthreads();

        const uint4* x_rows[4];
        if (tid >= 128) {
            #pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                x_rows[t4] = reinterpret_cast<const uint4*>(x_bf16 + size_t(s_tok[t4 * 16 + a_r0]) * size_t(H));
            }
        }

        wmma_f32x8_t g_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_f32x8_t u_acc = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int k0 = 0; k0 < H; k0 += 64) {
            if (tid < 128) {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                __nv_bfloat16* dst = (tid < 64) ? &s_Bg[b_r][b_g * 32] : &s_Bu[b_r][b_g * 32];
                store_f32x32_to_bf16_lds(vals, dst);
            } else {
                const int k8_off = (k0 >> 3) + a_k8;
                #pragma unroll
                for (int t4 = 0; t4 < 4; ++t4) {
                    *reinterpret_cast<uint4*>(&s_A[t4 * 16 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
                }
            }
            __syncthreads();

            if (cta_row + wn * 16 < FF && wm * 16 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bg = ld_bf16x16_wmma(&s_Bg[wn * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bu = ld_bf16x16_wmma(&s_Bu[wn * 16 + l16][ks * 16]);
                    g_acc = wmma_bf16_16x16x16(a, bg, g_acc);
                    u_acc = wmma_bf16_16x16x16(a, bu, u_acc);
                }
            }
            __syncthreads();
        }

        const int out_row = cta_row + wn * 16 + l16;
        if (out_row < FF) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ti = wm * 16 + 2 * i + hi;
                if (ti < cnt) {
                    const float g = g_acc[i];
                    const float act = (g / (1.0f + __expf(-g))) * u_acc[i];
                    inter_bf16[size_t(p_base + p0 + ti) * size_t(FF) + size_t(out_row)] = __float2bfloat16(act);
                }
            }
        }
        __syncthreads();
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void moe_ggml_down_scatter_wmma_gfx11_kernel(
    const void* const* __restrict__ d_down_ptrs,
    const int32_t* __restrict__ d_pair_off,
    const int32_t* __restrict__ d_cnt,
    const int32_t* __restrict__ d_pair_tok,
    const float* __restrict__ d_pair_w,
    const __nv_bfloat16* __restrict__ inter_bf16,
    float* __restrict__ y_out_f32,
    int H, int FF, size_t row_bytes_ff)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];
    __shared__ int32_t s_tok[64];
    __shared__ float s_w[64];

    const int e = blockIdx.y;
    const int total_cnt = d_cnt[e];
    if (total_cnt <= 0) return;
    const int p_base = d_pair_off[e];
    const uint8_t* down_base = static_cast<const uint8_t*>(d_down_ptrs[e]);

    const int cta_col = blockIdx.x * 64;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 2; // 0..1 (32 tokens/warp -> 64 tokens/CTA)
    const int wn   = warp & 3;  // 0..3 (16 cols/warp   -> 64 cols/CTA)

    const uint8_t* w_row_ptr = nullptr;
    int b_r = 0, b_g = 0;
    if (tid < 128) {
        b_r = tid >> 1; // 0..63
        b_g = tid & 1;  // 0..1
        const int gc = min(cta_col + b_r, H - 1);
        w_row_ptr = down_base + size_t(gc) * row_bytes_ff;
    }

    const int t128 = tid & 127;
    const int a_r0 = t128 >> 3; // 0..15
    const int a_k8 = t128 & 7;  // 0..7

    for (int p0 = 0; p0 < total_cnt; p0 += 64) {
        const int cnt = min(64, total_cnt - p0);
        if (tid < 64) {
            const int pidx = p_base + p0 + ((tid < cnt) ? tid : 0);
            s_tok[tid] = d_pair_tok[pidx];
            s_w[tid]   = d_pair_w[pidx];
        }
        __syncthreads();

        const uint4* a_rows[4];
        if (tid >= 128) {
            #pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                const int r = t4 * 16 + a_r0;
                const int pr = p_base + p0 + ((r < cnt) ? r : 0);
                a_rows[t4] = reinterpret_cast<const uint4*>(inter_bf16 + size_t(pr) * size_t(FF));
            }
        }

        wmma_f32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_f32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int k0 = 0; k0 < FF; k0 += 64) {
            if (tid < 128) {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, &s_B[b_r][b_g * 32]);
            } else {
                const int k8_off = (k0 >> 3) + a_k8;
                #pragma unroll
                for (int t4 = 0; t4 < 4; ++t4) {
                    *reinterpret_cast<uint4*>(&s_A[t4 * 16 + a_r0][a_k8 * 8]) = a_rows[t4][k8_off];
                }
            }
            __syncthreads();

            if (cta_col + wn * 16 < H && wm * 32 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a0 = ld_bf16x16_wmma(&s_A[wm * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t a1 = ld_bf16x16_wmma(&s_A[wm * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b  = ld_bf16x16_wmma(&s_B[wn * 16 + l16][ks * 16]);
                    acc0 = wmma_bf16_16x16x16(a0, b, acc0);
                    acc1 = wmma_bf16_16x16x16(a1, b, acc1);
                }
            }
            __syncthreads();
        }

        const int out_col = cta_col + wn * 16 + l16;
        if (out_col < H) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ti0 = wm * 32 + 2 * i + hi;
                if (ti0 < cnt) {
                    atomicAdd(&y_out_f32[size_t(s_tok[ti0]) * size_t(H) + size_t(out_col)], s_w[ti0] * acc0[i]);
                }
                const int ti1 = wm * 32 + 16 + 2 * i + hi;
                if (ti1 < cnt) {
                    atomicAdd(&y_out_f32[size_t(s_tok[ti1]) * size_t(H) + size_t(out_col)], s_w[ti1] * acc1[i]);
                }
            }
        }
        __syncthreads();
    }
}

template <uint32_t TYPE>
void launch_moe_fused_gu_wmma_impl(
    const void* const* d_gate_ptrs, const void* const* d_up_ptrs,
    const int32_t* d_pair_off, const int32_t* d_cnt, const int32_t* d_pair_tok,
    const __nv_bfloat16* x_bf16, __nv_bfloat16* inter_bf16,
    int num_exps, int H, int FF, cudaStream_t stream)
{
    dim3 grid((FF + 31) / 32, num_exps);
    moe_ggml_gate_up_silu_wmma_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
        d_gate_ptrs, d_up_ptrs, d_pair_off, d_cnt, d_pair_tok,
        x_bf16, inter_bf16, H, FF, row_bytes(TYPE, H));
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_fused_down_wmma_impl(
    const void* const* d_down_ptrs,
    const int32_t* d_pair_off, const int32_t* d_cnt,
    const int32_t* d_pair_tok, const float* d_pair_w,
    const __nv_bfloat16* inter_bf16, float* y_out_f32,
    int num_exps, int H, int FF, cudaStream_t stream)
{
    dim3 grid((H + 63) / 64, num_exps);
    moe_ggml_down_scatter_wmma_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
        d_down_ptrs, d_pair_off, d_cnt, d_pair_tok, d_pair_w,
        inter_bf16, y_out_f32, H, FF, row_bytes(TYPE, FF));
    HF_CUDA_CHECK(cudaPeekAtLastError());
}
} // namespace
#else
bool launch_ggml_q4k_gate_up_silu_wmma_bf16(
    const void*, const void*, const __nv_bfloat16*, __nv_bfloat16*,
    int, int, int, cudaStream_t) {
    return false;
}
#if defined(__HIP_PLATFORM_AMD__)
bool launch_ggml_q4k_linear_q8_in(
    const void*, const int8_t*, const float*, const float*, float*,
    int, int, int, cudaStream_t) {
    return false;
}
bool launch_ggml_q4k_pair_q8_in(
    const void*, const void*, const int8_t*, const float*, const float*,
    float*, float*, int, int, int, cudaStream_t) {
    return false;
}
bool launch_ggml_q4k_gate_up_silu_q8_in(
    const void*, const void*, const int8_t*, const float*, const float*,
    int8_t*, float*, float*, int, int, int, cudaStream_t) {
    return false;
}
#endif
bool launch_ggml_q4k_quad_q8_in(
    const void*, const void*, const void*, const void*,
    const int8_t*, const float*, const float*,
    float*, float*, float*, float*,
    int, int, int, int, int, int, cudaStream_t) {
    return false;
}
bool launch_ggml_q4k_repack_t32(const void*, void*, int, int, cudaStream_t) { return false; }
bool launch_ggml_q4k_t32_linear_q8_in(
    const void*, const int8_t*, const float*, const float*, float*,
    int, int, int, cudaStream_t) { return false; }
bool launch_ggml_q4k_t32_quad_q8_in(
    const void*, const void*, const void*, const void*,
    const int8_t*, const float*, const float*,
    float*, float*, float*, float*,
    int, int, int, int, int, int, cudaStream_t) { return false; }
bool launch_ggml_q4k_t32_gate_up_silu_q8_in(
    const void*, const void*, const int8_t*, const float*, const float*,
    int8_t*, float*, float*, int, int, int, cudaStream_t) { return false; }
void launch_ggml_q4k_t32_linear_bf16_in(
    const void*, const __nv_bfloat16*, float*, int, int, int,
    __nv_bfloat16*, size_t, __nv_bfloat16*, cublasHandle_t, cudaStream_t) {}
bool launch_ggml_q4k_repack_t16(const void*, void*, int, int, cudaStream_t, bool) { return false; }
bool launch_ggml_q4k_t16_linear_q8_in(
    const void*, const int8_t*, const float*, const float*, float*,
    int, int, int, cudaStream_t, bool) { return false; }
bool launch_ggml_q4k_t16_quad_q8_in(
    const void*, const void*, const void*, const void*,
    const int8_t*, const float*, const float*,
    float*, float*, float*, float*,
    int, int, int, int, int, int, cudaStream_t, bool) { return false; }
bool launch_ggml_q4k_t16_gate_up_silu_q8_in(
    const void*, const void*, const int8_t*, const float*, const float*,
    int8_t*, float*, float*, int, int, int, cudaStream_t, bool) { return false; }
void launch_ggml_q4k_t16_linear_bf16_in(
    const void*, const __nv_bfloat16*, float*, int, int, int,
    __nv_bfloat16*, size_t, __nv_bfloat16*, cublasHandle_t, cudaStream_t, bool) {}
void launch_ggml_q4k_t16_embed_lookup(
    const void*, const int32_t*, float*, int, int, int, cudaStream_t, bool) {}
#endif

#if !defined(__HIP_PLATFORM_AMD__)
template <bool FUSED_SILU>
__global__ __launch_bounds__(128)
void ggml_linear_q4k_pair_q8in_dp4a_cuda_kernel(
    const uint8_t* __restrict__ W0_dev,
    const uint8_t* __restrict__ W1_dev,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    const float* __restrict__ X_sum,
    float* __restrict__ Y0_f32,
    float* __restrict__ Y1_f32,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int N, int K, size_t rbytes, bool is_pair)
{
    __shared__ int8_t s_A[16][256];
    __shared__ float  s_xs[16][8];
    __shared__ float  s_xsum[16][8];
    __shared__ float  s_out[16][32];

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n0   = int(blockIdx.x) * 4 + warp;
    const int n_clamped = min(n0, N - 1);
    const uint8_t* w0_ptr = W0_dev + size_t(n_clamped) * rbytes;
    const uint8_t* w1_ptr = is_pair ? (W1_dev + size_t(n_clamped) * rbytes) : nullptr;

    const int gp = lane >> 3;
    const int k4 = lane & 7;
    const int off_lo = gp * 64 + k4 * 4;
    const int off_hi = off_lo + 32;

    const int a_r = tid >> 3;
    const int a_g = tid & 7;
    const int m_clamped = min(a_r, M - 1);
    const int ng_tot = K >> 5;
    const int8_t* x_row = X_i8 + size_t(m_clamped) * size_t(K);
    const float* xs_row = X_scale + size_t(m_clamped) * size_t(ng_tot);
    const float* xsum_row = X_sum + size_t(m_clamped) * size_t(ng_tot);

    float acc0[16] = {}, acc1[16] = {};
    const int n_sb = K >> 8;
    for (int sb = 0; sb < n_sb; ++sb) {
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 0])  = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 0);
        *reinterpret_cast<uint4*>(&s_A[a_r][a_g * 32 + 16]) = *reinterpret_cast<const uint4*>(x_row + sb * 256 + a_g * 32 + 16);
        s_xs[a_r][a_g] = xs_row[sb * 8 + a_g];
        s_xsum[a_r][a_g] = xsum_row[sb * 8 + a_g];
        __syncthreads();

        if (n0 < N) {
            auto run_w = [&](const uint8_t* w_ptr, float* acc) {
                const uint8_t* blk = w_ptr + size_t(sb) * 144;
                uint4 hdr = make_uint4(0, 0, 0, 0);
                if (lane == 0) hdr = *reinterpret_cast<const uint4*>(blk);
                hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, 0);
                hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, 0);
                hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, 0);
                hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, 0);
                const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
                const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
                uint32_t sc_u[3] = {hdr.y, hdr.z, hdr.w};
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(gp * 2 + 0, reinterpret_cast<const uint8_t*>(sc_u), sc0, m0);
                get_scale_min_k4(gp * 2 + 1, reinterpret_cast<const uint8_t*>(sc_u), sc1, m1);
                const float ds0 = d * float(sc0), dm0 = dmin * float(m0);
                const float ds1 = d * float(sc1), dm1 = dmin * float(m1);

                const uint32_t q = reinterpret_cast<const uint32_t*>(blk + 16)[lane];
                const int32_t w_lo = int32_t(q & 0x0F0F0F0Fu);
                const int32_t w_hi = int32_t((q >> 4) & 0x0F0F0F0Fu);
                const int g0 = gp * 2 + 0, g1 = gp * 2 + 1;
                for (int m = 0; m < M; ++m) {
                    const int32_t a_lo = *reinterpret_cast<const int32_t*>(&s_A[m][off_lo]);
                    const int32_t a_hi = *reinterpret_cast<const int32_t*>(&s_A[m][off_hi]);
                    const int32_t d0 = __dp4a(w_lo, a_lo, 0);
                    const int32_t d1 = __dp4a(w_hi, a_hi, 0);
                    acc[m] += (s_xs[m][g0] * ds0) * float(d0) + (s_xs[m][g1] * ds1) * float(d1);
                    if (k4 == 0) {
                        acc[m] -= dm0 * s_xsum[m][g0] + dm1 * s_xsum[m][g1];
                    }
                }
            };
            run_w(w0_ptr, acc0);
            if (is_pair) run_w(w1_ptr, acc1);
        }
        __syncthreads();
    }

    for (int m = 0; m < M; ++m) {
        float v0 = acc0[m], v1 = is_pair ? acc1[m] : 0.0f;
        for (int off = 16; off >= 1; off >>= 1) {
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
            if (is_pair) v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        }
        if (lane == 0 && n0 < N) {
            if constexpr (FUSED_SILU) {
                const int local_n = (int(blockIdx.x) & 7) * 4 + warp;
                s_out[m][local_n] = (v0 / (1.0f + __expf(-v0))) * v1;
            } else {
                const size_t off = size_t(m) * size_t(N) + size_t(n0);
                Y0_f32[off] = v0;
                if (is_pair) Y1_f32[off] = v1;
            }
        }
    }
    if constexpr (FUSED_SILU) {
        (void)out_i8; (void)out_scale; (void)out_sum; (void)s_out;
    }
}
#endif

#if !defined(__HIP_PLATFORM_AMD__)
bool launch_ggml_q4k_linear_q8_in(
    const void* W_dev, const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y_f32, int M, int N, int K, cudaStream_t stream) {
#if !defined(__HIP_PLATFORM_AMD__)
    if (M <= 0 || M > 16 || (K & 255) != 0 || (std::getenv("NEFON_NO_Q8IN") != nullptr)) return false;
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (((reinterpret_cast<uintptr_t>(W_dev) & 15u) != 0) || ((rb & 15u) != 0)) return false;
    dim3 grid((N + 3) / 4);
    ggml_linear_q4k_pair_q8in_dp4a_cuda_kernel<false><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W_dev), nullptr, x_i8, x_scale, x_sum,
        y_f32, nullptr, nullptr, nullptr, nullptr, M, N, K, rb, false);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)W_dev; (void)x_i8; (void)x_scale; (void)x_sum; (void)y_f32; (void)M; (void)N; (void)K; (void)stream;
    return false;
#endif
}
bool launch_ggml_q4k_pair_q8_in(
    const void* W0_dev, const void* W1_dev, const int8_t* x_i8, const float* x_scale, const float* x_sum,
    float* y0_f32, float* y1_f32, int M, int N, int K, cudaStream_t stream) {
#if !defined(__HIP_PLATFORM_AMD__)
    if (M <= 0 || M > 16 || (K & 255) != 0 || (std::getenv("NEFON_NO_Q8IN") != nullptr)) return false;
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    if (((reinterpret_cast<uintptr_t>(W0_dev) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(W1_dev) & 15u) != 0) || ((rb & 15u) != 0)) return false;
    dim3 grid((N + 3) / 4);
    ggml_linear_q4k_pair_q8in_dp4a_cuda_kernel<false><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W0_dev), static_cast<const uint8_t*>(W1_dev),
        x_i8, x_scale, x_sum, y0_f32, y1_f32, nullptr, nullptr, nullptr, M, N, K, rb, true);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)W0_dev; (void)W1_dev; (void)x_i8; (void)x_scale; (void)x_sum; (void)y0_f32; (void)y1_f32;
    (void)M; (void)N; (void)K; (void)stream;
    return false;
#endif
}
bool launch_ggml_q4k_gate_up_silu_q8_in(
    const void*, const void*, const int8_t*, const float*, const float*,
    int8_t*, float*, float*, int, int, int, cudaStream_t) {
    return false;
}
#endif

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX12)
namespace {
using ggml_hv8_t = _Float16 __attribute__((ext_vector_type(8)));
using ggml_fv8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ ggml_hv8_t ggml_wmma_ld_hv8(const __half* p, int hi) {
    const uint4 a = *reinterpret_cast<const uint4*>(reinterpret_cast<const _Float16*>(p) + hi * 8);
    return __builtin_bit_cast(ggml_hv8_t, a);
}
__device__ __forceinline__ ggml_fv8_t ggml_wmma_f16_16x16x16(ggml_hv8_t a, ggml_hv8_t b, ggml_fv8_t c) {
    ggml_fv8_t r = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    asm volatile("" : "+v"(r));
    return r;
}

// Vectorized 32-element Q4_K dequant for one 32-group from preloaded block regs.
__device__ __forceinline__ void ggml_dequant_q4k_group_from_regs(
    const uint4& hdr, const uint4& my_q, int ib, int b_g, __half* __restrict__ dst)
{
    const float d    = fp16_bits_to_f32(uint16_t(hdr.x & 0xFFFFu));
    const float dmin = fp16_bits_to_f32(uint16_t(hdr.x >> 16));
    uint32_t sc, mn;
    if (ib < 4) {
        const int sh = ib * 8;
        sc = (hdr.y >> sh) & 63u;
        mn = (hdr.z >> sh) & 63u;
    } else {
        const int sh = (ib - 4) * 8;
        const uint32_t q_hi = (hdr.w >> sh) & 0xFFu;
        const uint32_t q_lo = (hdr.y >> sh) & 0xFFu;
        const uint32_t q_md = (hdr.z >> sh) & 0xFFu;
        sc = (q_hi & 0xFu) | ((q_lo >> 6) << 4);
        mn = ((q_hi >> 4) & 0xFu) | ((q_md >> 6) << 4);
    }
    const float ds = d * float(sc);
    const float dm = dmin * float(mn);

    uint4 other_q;
    other_q.x = __shfl_xor_sync(0xFFFFFFFFu, my_q.x, 1);
    other_q.y = __shfl_xor_sync(0xFFFFFFFFu, my_q.y, 1);
    other_q.z = __shfl_xor_sync(0xFFFFFFFFu, my_q.z, 1);
    other_q.w = __shfl_xor_sync(0xFFFFFFFFu, my_q.w, 1);
    const uint4 q0 = (b_g == 0) ? my_q : other_q;
    const uint4 q1 = (b_g == 0) ? other_q : my_q;
    const int nib_shift = b_g * 4;

    uint32_t h[16];
    auto unpack4 = [&](uint32_t w, int base) {
        const int b2 = base >> 1;
        const __half2 p0 = __floats2half2_rn(
            ds * float((w >> (0 + nib_shift)) & 0x0Fu) - dm,
            ds * float((w >> (8 + nib_shift)) & 0x0Fu) - dm);
        const __half2 p1 = __floats2half2_rn(
            ds * float((w >> (16 + nib_shift)) & 0x0Fu) - dm,
            ds * float((w >> (24 + nib_shift)) & 0x0Fu) - dm);
        h[b2]     = *reinterpret_cast<const uint32_t*>(&p0);
        h[b2 + 1] = *reinterpret_cast<const uint32_t*>(&p1);
    };
    unpack4(q0.x, 0);
    unpack4(q0.y, 4);
    unpack4(q0.z, 8);
    unpack4(q0.w, 12);
    unpack4(q1.x, 16);
    unpack4(q1.y, 20);
    unpack4(q1.z, 24);
    unpack4(q1.w, 28);
    uint32_t* out = reinterpret_cast<uint32_t*>(dst);
    #pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = h[i];
}

__global__ __launch_bounds__(256)
void ggml_f32_to_f16_cast_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

// Q4_K GEMM for small M (<=16) on gfx12, warp-local (no __syncthreads):
// each warp owns 16 output rows and its own 16x64 half staging tile in shared memory.
// Weights are block-major [K/256][N][144B] so a warp's 16 output rows are contiguous.
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_linear_wmma_gfx12_kernel(
    const uint8_t* __restrict__ W,
    const __half* __restrict__ X_f16,
    float* __restrict__ Y_f32,
    float* __restrict__ partials,
    int M, int N, int K, size_t rbytes, int split_k)
{
    // Pad the 64-half row to 72 halfs (144 B = 36 banks, stride 4 banks/row):
    // an unpadded 128 B row puts every row on the same bank, making each
    // uint32 store of the dequant tile a 16-way conflict and each 16 B WMMA
    // LDS read a 16-way conflict. Rows r and r+8 overlap (2-way, the
    // minimum for a 16x16 B fragment); cuts drafter step ~11.2 -> ~7.4 ms.
    __shared__ __half s_B[4][16][72];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n_tile = int(blockIdx.x) * 4 + warp; // 16 output rows per warp
    const int row0 = n_tile * 16;
    if (row0 >= N) return;

    const int s = int(blockIdx.y);
    const int nb = K >> 8; // number of 256-K super-blocks
    const int b0 = (s * nb) / split_k;
    const int b1 = ((s + 1) * nb) / split_k;

    // Lane pair (2r, 2r+1) handles row r of this warp's 16 rows, groups wg=0/1.
    const int r = lane >> 1;
    const int wg = lane & 1;
    const int row_idx = row0 + r;
    const bool w_valid = (row_idx < N);
    (void)rbytes;
    const __half* x_row = X_f16 + size_t(min(l16, M - 1)) * size_t(K);

    ggml_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int b = b0; b < b1; ++b) {
        const uint8_t* blk = W + (size_t(b) * size_t(N) + size_t(w_valid ? row_idx : 0)) * 144;
        const uint4 hdr = w_valid ? *reinterpret_cast<const uint4*>(blk) : make_uint4(0, 0, 0, 0);
        uint4 q_sub[4];
        if (w_valid) {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub)
                q_sub[sub] = *reinterpret_cast<const uint4*>(blk + 16 + sub * 32 + wg * 16);
        } else {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) q_sub[sub] = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            if (w_valid) {
                ggml_dequant_q4k_group_from_regs(hdr, q_sub[sub], sub * 2 + wg, wg, &s_B[warp][r][wg * 32]);
            } else {
                uint4* dst = reinterpret_cast<uint4*>(&s_B[warp][r][wg * 32]);
                dst[0] = make_uint4(0, 0, 0, 0);
                dst[1] = make_uint4(0, 0, 0, 0);
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            const int k0 = b * 256 + sub * 64;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const ggml_hv8_t a = ggml_wmma_ld_hv8(&s_B[warp][l16][ks * 16], hi);
                const ggml_hv8_t b_hv = ggml_wmma_ld_hv8(x_row + k0 + ks * 16, hi);
                wacc = ggml_wmma_f16_16x16x16(a, b_hv, wacc);
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
    }

    if (l16 < M) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = row0 + 8 * hi + j;
            if (n < N) {
                if (split_k == 1) {
                    Y_f32[size_t(l16) * size_t(N) + size_t(n)] = wacc[j];
                } else {
                    partials[(size_t(s) * size_t(M) + size_t(l16)) * size_t(N) + size_t(n)] = wacc[j];
                }
            }
        }
    }
}

// BF16 WMMA load/fragment helpers for gfx12: each lane holds 8 bf16 (16 B) of a 16x16 tile.
using ggml_bv8_t = short __attribute__((ext_vector_type(8)));
__device__ __forceinline__ ggml_bv8_t ggml_wmma_ld_bv8(const __nv_bfloat16* p, int hi) {
    const uint4 a = *reinterpret_cast<const uint4*>(reinterpret_cast<const short*>(p) + hi * 8);
    return __builtin_bit_cast(ggml_bv8_t, a);
}
__device__ __forceinline__ ggml_fv8_t ggml_wmma_bf16_16x16x16(ggml_bv8_t a, ggml_bv8_t b, ggml_fv8_t c) {
    ggml_fv8_t r = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
    asm volatile("" : "+v"(r));
    return r;
}

// BF16 GEMM for small M (<=16) on gfx12. CTA (128 threads = 4 warps) covers
// 64 output rows; each warp owns 16 rows. Weights are loaded directly from
// row-major BF16 in 64x64 tiles into padded shared memory (no dequant).
__global__ __launch_bounds__(128)
void ggml_linear_bf16_wmma_gfx12_kernel(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y,
    float* __restrict__ partials,
    int M, int N, int K, int split_k)
{
    __shared__ __nv_bfloat16 s_W[64][72];
    __shared__ __nv_bfloat16 s_X[16][72];
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int cta_n = int(blockIdx.x) * 64;
    const int s = int(blockIdx.y);
    const int n_kt = K >> 6; // 64-wide K tiles
    const int kt0 = (s * n_kt) / split_k;
    const int kt1 = ((s + 1) * n_kt) / split_k;

    ggml_fv8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int kt = kt0; kt < kt1; ++kt) {
        const int k0 = kt * 64;
        // 64x64 BF16 weight tile = 512 uint4: coalesced per 128-thread group.
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = q * 128 + tid;
            const int r = idx >> 3;
            const int c8 = idx & 7;
            const int gr = cta_n + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (gr < N) v = *reinterpret_cast<const uint4*>(W + size_t(gr) * size_t(K) + size_t(k0 + c8 * 8));
            *reinterpret_cast<uint4*>(&s_W[r][c8 * 8]) = v;
        }
        // 16x64 BF16 activation tile = 128 uint4.
        {
            const int r = tid >> 3;
            const int c8 = tid & 7;
            const int mr = min(r, M - 1);
            *reinterpret_cast<uint4*>(&s_X[r][c8 * 8]) =
                *reinterpret_cast<const uint4*>(X + size_t(mr) * size_t(K) + size_t(k0 + c8 * 8));
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const ggml_bv8_t a = ggml_wmma_ld_bv8(&s_W[warp * 16 + l16][ks * 16], hi);
            const ggml_bv8_t b = ggml_wmma_ld_bv8(&s_X[l16][ks * 16], hi);
            acc = ggml_wmma_bf16_16x16x16(a, b, acc);
        }
        __syncthreads();
    }

    if (l16 < M) {
        const int base_n = cta_n + warp * 16 + 8 * hi;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = base_n + j;
            if (n < N) {
                if (split_k == 1) {
                    Y[size_t(l16) * size_t(N) + size_t(n)] = acc[j];
                } else {
                    partials[(size_t(s) * size_t(M) + size_t(l16)) * size_t(N) + size_t(n)] = acc[j];
                }
            }
        }
    }
}

// Fused Q4_K Gate+Up+SiLU for small M (<=16) on gfx12. Same warp-local layout
// as ggml_linear_wmma_gfx12_kernel, but each warp owns the same 16 output rows
// of both gate and up and reuses the X fragment across the two WMMA calls.
// With split-K > 1 writes gate partials at [0, split) and up partials at
// [split, 2*split) for ggml_q4k_gate_up_silu_splitk_reduce_kernel.
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_q4k_gate_up_silu_wmma_gfx12_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const __half* __restrict__ X_f16,
    float* __restrict__ Y_f32,
    float* __restrict__ partials,
    int M, int N, int K, int split_k)
{
    __shared__ __half s_Bg[4][16][72];
    __shared__ __half s_Bu[4][16][72];
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int n_tile = int(blockIdx.x) * 4 + warp;
    const int row0 = n_tile * 16;
    if (row0 >= N) return;

    const int s = int(blockIdx.y);
    const int nb = K >> 8;
    const int b0 = (s * nb) / split_k;
    const int b1 = ((s + 1) * nb) / split_k;

    const int r = lane >> 1;
    const int wg = lane & 1;
    const int row_idx = row0 + r;
    const bool w_valid = (row_idx < N);
    const __half* x_row = X_f16 + size_t(min(l16, M - 1)) * size_t(K);

    ggml_fv8_t wacc_g = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    ggml_fv8_t wacc_u = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int b = b0; b < b1; ++b) {
        const size_t blk_off = (size_t(b) * size_t(N) + size_t(w_valid ? row_idx : 0)) * 144;
        const uint8_t* blkg = Wg + blk_off;
        const uint8_t* blku = Wu + blk_off;
        const uint4 hdr_g = w_valid ? *reinterpret_cast<const uint4*>(blkg) : make_uint4(0, 0, 0, 0);
        const uint4 hdr_u = w_valid ? *reinterpret_cast<const uint4*>(blku) : make_uint4(0, 0, 0, 0);
        uint4 qg[4], qu[4];
        if (w_valid) {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                qg[sub] = *reinterpret_cast<const uint4*>(blkg + 16 + sub * 32 + wg * 16);
                qu[sub] = *reinterpret_cast<const uint4*>(blku + 16 + sub * 32 + wg * 16);
            }
        } else {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                qg[sub] = make_uint4(0, 0, 0, 0);
                qu[sub] = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            if (w_valid) {
                ggml_dequant_q4k_group_from_regs(hdr_g, qg[sub], sub * 2 + wg, wg, &s_Bg[warp][r][wg * 32]);
                ggml_dequant_q4k_group_from_regs(hdr_u, qu[sub], sub * 2 + wg, wg, &s_Bu[warp][r][wg * 32]);
            } else {
                uint4* dg = reinterpret_cast<uint4*>(&s_Bg[warp][r][wg * 32]);
                uint4* du = reinterpret_cast<uint4*>(&s_Bu[warp][r][wg * 32]);
                dg[0] = dg[1] = make_uint4(0, 0, 0, 0);
                du[0] = du[1] = make_uint4(0, 0, 0, 0);
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            const int k0 = b * 256 + sub * 64;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const ggml_hv8_t xb = ggml_wmma_ld_hv8(x_row + k0 + ks * 16, hi);
                const ggml_hv8_t ag = ggml_wmma_ld_hv8(&s_Bg[warp][l16][ks * 16], hi);
                const ggml_hv8_t au = ggml_wmma_ld_hv8(&s_Bu[warp][l16][ks * 16], hi);
                wacc_g = ggml_wmma_f16_16x16x16(ag, xb, wacc_g);
                wacc_u = ggml_wmma_f16_16x16x16(au, xb, wacc_u);
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
    }

    if (l16 < M) {
        const size_t stride = size_t(M) * size_t(N);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = row0 + 8 * hi + j;
            if (n < N) {
                const size_t idx = size_t(l16) * size_t(N) + size_t(n);
                if (split_k == 1) {
                    const float g = wacc_g[j];
                    const float u = wacc_u[j];
                    Y_f32[idx] = (g / (1.0f + __expf(-g))) * u;
                } else {
                    partials[size_t(s) * stride + idx] = wacc_g[j];
                    partials[(size_t(split_k) + size_t(s)) * stride + idx] = wacc_u[j];
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void ggml_q4k_gate_up_silu_splitk_reduce_kernel(
    const float* __restrict__ partials, float* __restrict__ y,
    int M, int N, int split_k)
{
    const size_t total = size_t(M) * size_t(N);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float g = 0.0f, u = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        g += partials[size_t(s) * total + idx];
        u += partials[(size_t(split_k) + size_t(s)) * total + idx];
    }
    y[idx] = (g / (1.0f + __expf(-g))) * u;
}

__global__ __launch_bounds__(256)
void ggml_q4k_splitk_reduce_kernel(
    const float* __restrict__ partials, float* __restrict__ y,
    int M, int N, int split_k)
{
    const size_t total = size_t(M) * size_t(N);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int m = int(idx / size_t(N));
    const int n = int(idx - size_t(m) * size_t(N));
    float acc = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        acc += partials[(size_t(s) * size_t(M) + size_t(m)) * size_t(N) + size_t(n)];
    }
    y[idx] = acc;
}
} // namespace
#endif

bool launch_ggml_q4k_linear_f16_gfx12(
    const void* W_dev, const float* x_f32, float* y_f32,
    int M, int N, int K, cudaStream_t stream,
    float* partials, size_t partials_elems, __half* x_f16_buf, size_t x_f16_elems)
{
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX12)
    if (M <= 0 || M > 16 || N <= 0 || (K & 255) != 0) return false;
    if (x_f16_buf == nullptr || size_t(M) * size_t(K) > x_f16_elems) return false;
    const size_t xe = size_t(M) * size_t(K);
    ggml_f32_to_f16_cast_kernel<<<int((xe + 255) / 256), 256, 0, stream>>>(x_f32, x_f16_buf, xe);
    const size_t rb = row_bytes(uint32_t(GgmlType::Q4_K), K);
    const int grid_n = (N + 63) / 64;
    const int nb = K >> 8;
    int split = 1;
    const int target_ctas = 512;
    while (grid_n * split < target_ctas && split < 32 && split < nb &&
           size_t(split * 2) * size_t(M) * size_t(N) <= partials_elems && partials != nullptr) {
        split *= 2;
    }
    if (split > 1 && (partials == nullptr || size_t(split) * size_t(M) * size_t(N) > partials_elems)) {
        split = 1;
    }
    dim3 grid(grid_n, split);
    ggml_linear_wmma_gfx12_kernel<uint32_t(GgmlType::Q4_K)><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W_dev), x_f16_buf, y_f32, partials, M, N, K, rb, split);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    if (split > 1) {
        const size_t total = size_t(M) * size_t(N);
        const int blocks = int((total + 255) / 256);
        ggml_q4k_splitk_reduce_kernel<<<blocks, 256, 0, stream>>>(partials, y_f32, M, N, split);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
    (void)x_f32; (void)x_f16_buf;
    return true;
#else
    (void)W_dev; (void)x_f32; (void)y_f32; (void)M; (void)N; (void)K; (void)stream;
    (void)partials; (void)partials_elems; (void)x_f16_buf; (void)x_f16_elems;
    return false;
#endif
}

bool launch_ggml_q4k_gate_up_silu_f16_gfx12(
    const void* W_gate_dev, const void* W_up_dev,
    const float* x_f32, float* y_f32,
    int M, int N, int K, cudaStream_t stream,
    float* partials, size_t partials_elems,
    __half* x_f16_buf, size_t x_f16_elems)
{
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX12)
    if (M <= 0 || M > 16 || N <= 0 || (K & 255) != 0) return false;
    if (x_f16_buf == nullptr || size_t(M) * size_t(K) > x_f16_elems) return false;
    const size_t xe = size_t(M) * size_t(K);
    ggml_f32_to_f16_cast_kernel<<<int((xe + 255) / 256), 256, 0, stream>>>(x_f32, x_f16_buf, xe);
    const int grid_n = (N + 63) / 64;
    const int nb = K >> 8;
    int split = 1;
    const int target_ctas = 512;
    while (grid_n * split < target_ctas && split < 32 && split < nb &&
           size_t(split * 2) * 2ULL * size_t(M) * size_t(N) <= partials_elems &&
           partials != nullptr) {
        split *= 2;
    }
    if (split > 1 && (partials == nullptr ||
                      size_t(split) * 2ULL * size_t(M) * size_t(N) > partials_elems)) {
        split = 1;
    }
    dim3 grid(grid_n, split);
    ggml_q4k_gate_up_silu_wmma_gfx12_kernel<uint32_t(GgmlType::Q4_K)><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W_gate_dev), static_cast<const uint8_t*>(W_up_dev),
        x_f16_buf, y_f32, partials, M, N, K, split);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    if (split > 1) {
        const size_t total = size_t(M) * size_t(N);
        const int blocks = int((total + 255) / 256);
        ggml_q4k_gate_up_silu_splitk_reduce_kernel<<<blocks, 256, 0, stream>>>(
            partials, y_f32, M, N, split);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
    return true;
#else
    (void)W_gate_dev; (void)W_up_dev; (void)x_f32; (void)y_f32;
    (void)M; (void)N; (void)K; (void)stream;
    (void)partials; (void)partials_elems; (void)x_f16_buf; (void)x_f16_elems;
    return false;
#endif
}

bool launch_ggml_linear_bf16_gfx12(
    const void* W_dev, const float* x_f32, float* y_f32,
    int M, int N, int K, cudaStream_t stream,
    float* partials, size_t partials_elems,
    __nv_bfloat16* x_bf16_buf, size_t x_bf16_elems)
{
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX12)
    if (M <= 0 || M > 16 || N <= 0 || (K & 63) != 0) return false;
    if (x_bf16_buf == nullptr || size_t(M) * size_t(K) > x_bf16_elems) return false;
    launch_f32_to_bf16(x_f32, x_bf16_buf, size_t(M) * size_t(K), stream);
    const int grid_n = (N + 63) / 64;
    const int n_kt = K >> 6;
    int split = 1;
    const int target_ctas = 256;
    while (grid_n * split < target_ctas && split < 32 && split < n_kt &&
           size_t(split * 2) * size_t(M) * size_t(N) <= partials_elems &&
           partials != nullptr) {
        split *= 2;
    }
    if (split > 1 && (partials == nullptr ||
                      size_t(split) * size_t(M) * size_t(N) > partials_elems)) {
        split = 1;
    }
    dim3 grid(grid_n, split);
    ggml_linear_bf16_wmma_gfx12_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(W_dev), x_bf16_buf, y_f32, partials, M, N, K, split);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    if (split > 1) {
        const size_t total = size_t(M) * size_t(N);
        const int blocks = int((total + 255) / 256);
        ggml_q4k_splitk_reduce_kernel<<<blocks, 256, 0, stream>>>(partials, y_f32, M, N, split);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
    return true;
#else
    (void)W_dev; (void)x_f32; (void)y_f32; (void)M; (void)N; (void)K;
    (void)stream; (void)partials; (void)partials_elems;
    (void)x_bf16_buf; (void)x_bf16_elems;
    return false;
#endif
}

bool has_fused_moe_wmma() {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    return true;
#else
    return false;
#endif
}

void launch_ggml_moe_fused_wmma(
    uint32_t gate_type, uint32_t up_type, uint32_t down_type,
    const void* const* d_gate_ptrs,
    const void* const* d_up_ptrs,
    const void* const* d_down_ptrs,
    const int32_t* d_pair_off,
    const int32_t* d_cnt,
    int num_exps,
    const int32_t* d_pair_tok,
    const float* d_pair_w,
    const __nv_bfloat16* x_bf16,
    __nv_bfloat16* inter_bf16,
    float* y_out_f32,
    int H, int FF,
    cudaStream_t stream)
{
    if (num_exps <= 0) return;
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (gate_type != up_type || (H & 63) != 0 || (FF & 63) != 0) {
        throw std::runtime_error("launch_ggml_moe_fused_wmma: requires gate_type==up_type and H,FF % 64 == 0");
    }
    DISPATCH_GGML_TYPE(gate_type, launch_moe_fused_gu_wmma_impl,
                       d_gate_ptrs, d_up_ptrs, d_pair_off, d_cnt, d_pair_tok,
                       x_bf16, inter_bf16, num_exps, H, FF, stream);
    DISPATCH_GGML_TYPE(down_type, launch_moe_fused_down_wmma_impl,
                       d_down_ptrs, d_pair_off, d_cnt, d_pair_tok, d_pair_w,
                       inter_bf16, y_out_f32, num_exps, H, FF, stream);
#else
    (void)gate_type; (void)up_type; (void)down_type;
    (void)d_gate_ptrs; (void)d_up_ptrs; (void)d_down_ptrs;
    (void)d_pair_off; (void)d_cnt; (void)num_exps;
    (void)d_pair_tok; (void)d_pair_w; (void)x_bf16;
    (void)inter_bf16; (void)y_out_f32; (void)H; (void)FF; (void)stream;
    throw std::runtime_error("launch_ggml_moe_fused_wmma: unsupported on this architecture");
#endif
}

void launch_ggml_gate_up_silu_single_m1(
    uint32_t gate_type, const void* gate_dev,
    uint32_t up_type,   const void* up_dev,
    const float* x_f32, float* inter_f32,
    int H, int FF, cudaStream_t stream)
{
    if (gate_type == up_type) {
        DISPATCH_GGML_TYPE(gate_type, launch_gate_up_single_same_impl,
                           gate_dev, up_dev, x_f32, inter_f32, H, FF, stream);
    } else {
        launch_ggml_gemv_f32(gate_type, gate_dev, x_f32, inter_f32, FF, H, stream, false, 1.0f);
        DISPATCH_GGML_TYPE(up_type, launch_up_mul_silu_single_impl,
                           up_dev, x_f32, inter_f32, H, FF, stream);
    }
}

void launch_ggml_shexp_down_gated_m1(
    uint32_t down_type, const void* down_dev,
    const float* inter_f32, const float* d_shexp_logit,
    float* y_out_f32, int H, int FF, bool add_to_y, cudaStream_t stream)
{
    DISPATCH_GGML_TYPE(down_type, launch_shexp_down_gated_impl,
                       down_dev, inter_f32, d_shexp_logit, y_out_f32, H, FF, add_to_y, stream);
}

} // namespace ggml_q
} // namespace hf
