// Unit tests for Wave 3 Quick Win W3-1:
//   1. Octave projection-preserving K row scale (s_PP) in KVarN key quantization
//      (bit-exact pp=0 baseline parity, pp=1 dot/KL improvement, edge cases).
//   2. Hoisted split-KV KVarN inverse FWHT (attend -> merge) parity, dense + sparse.
//
// Includes the QSA kernel translation unit directly (same convention as
// test_hip_qsa_parity.cu) so internal kernels can be exercised without ABI hooks.

#include "../csrc/attention/qsa_paged_int8.cu"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace hf {
namespace {

using kvarn::KVarNTileLayout;

template <typename T>
T* dalloc(size_t count, bool zero = false) {
    void* p = nullptr;
    const size_t bytes = (count == 0 ? 1 : count) * sizeof(T);
    HF_CUDA_CHECK(cudaMalloc(&p, bytes));
    if (zero) HF_CUDA_CHECK(cudaMemset(p, 0, bytes));
    return static_cast<T*>(p);
}

template <typename T>
void dfree(T* p) {
    if (p != nullptr) HF_CUDA_CHECK(cudaFree(p));
}

half half_from_ptr(const uint8_t* p) {
    half h;
    std::memcpy(&h, p, sizeof(h));
    return h;
}

void half_to_ptr(uint8_t* p, half h) {
    std::memcpy(p, &h, sizeof(h));
}

uint16_t half_bits(half h) {
    uint16_t b = 0;
    std::memcpy(&b, &h, sizeof(b));
    return b;
}

inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline double sym_u32(uint32_t x) {
    return (static_cast<double>(hash32(x) & 0xFFFFFFu) / 16777216.0) * 2.0 - 1.0;
}

inline float unit_u32(uint32_t x) {
    return static_cast<float>(hash32(x) & 0xFFFFFFu) / 16777216.0f;
}

// Deterministic outlier-heavy synthetic keys: 8x channel outliers at 5/41/97/193.
std::vector<half> make_outlier_keys(int D, int T, uint32_t seed) {
    std::vector<half> out(static_cast<size_t>(T) * D);
    const int chans[4] = {5, 41, 97, 193};
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < D; ++d) {
            const uint32_t base = seed * 0x9E3779B1u + static_cast<uint32_t>(t) * 0x85EBCA6Bu +
                                  static_cast<uint32_t>(d) * 0x27D4EB2Du;
            double val = (sym_u32(base) + sym_u32(base ^ 0x1234567u) +
                          sym_u32(base ^ 0x89abcdefu) + sym_u32(base ^ 0x55aa55aau)) * 0.5;
            for (int k = 0; k < 4; ++k) {
                if (chans[k] == d) val *= 8.0;
            }
            out[static_cast<size_t>(t) * D + d] = __float2half(static_cast<float>(val));
        }
    }
    return out;
}

std::vector<half> make_random_halves(int n, uint32_t seed) {
    std::vector<half> out(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const float v = unit_u32(seed + static_cast<uint32_t>(i) * 0x9E3779B1u) * 2.0f - 1.0f;
        out[static_cast<size_t>(i)] = __float2half(v * 0.5f);
    }
    return out;
}

void cpu_fwht(std::vector<double>& x) {
    const int n = static_cast<int>(x.size());
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const double u = x[i + j];
                const double v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (double& v : x) v *= inv;
}

// Pre-change KVarN quantizer (copy of the baseline kernel body) for bit-exact
// pp_scale=0 parity checks against the new shared helper implementation.
template <int D, int V_BITS>
__global__ __launch_bounds__(256)
void kvarn_quantize_tiles_baseline_kernel(
    const half* __restrict__ k_src,
    const half* __restrict__ v_src,
    int src_tok_stride,
    int src_head_stride,
    float* __restrict__ rot_scratch,
    uint8_t* __restrict__ dst_tiles,
    size_t dst_tile_stride,
    size_t dst_head_stride,
    int tile_dst_base) {
    constexpr int G = kvarn::KVARN_GROUP;
    constexpr int V = D / 32;
    constexpr int K_BITS = 4;
    constexpr KVarNTileLayout L = KVarNTileLayout::make(D, K_BITS, V_BITS);

    const int tile_rel = blockIdx.x;
    const int hk       = blockIdx.y;
    const int cta_id   = tile_rel * gridDim.y + hk;
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;

    float* rot = rot_scratch + static_cast<size_t>(cta_id) * G * D;
    uint8_t* tile_out = dst_tiles +
        static_cast<size_t>(tile_dst_base + tile_rel) * dst_tile_stride +
        static_cast<size_t>(hk) * dst_head_stride;
    const half* k_tile_in = k_src + static_cast<size_t>(tile_rel * G) * src_tok_stride +
                            static_cast<size_t>(hk) * src_head_stride;
    const half* v_tile_in = v_src + static_cast<size_t>(tile_rel * G) * src_tok_stride +
                            static_cast<size_t>(hk) * src_head_stride;

    __shared__ float s_col[D];
    __shared__ float s_row[G];
    __shared__ float log_sc[D];
    __shared__ float log_sr[G];
    __shared__ float sc_best[D];
    __shared__ float sr_best[G];
    __shared__ float tmp_std[D];
    __shared__ float warp_red[16];
    __shared__ float rtn_scale_s[D];
    __shared__ float rtn_zp_s[D];

    for (int r = warp; r < G; r += 8) {
        const half* row_in = k_tile_in + static_cast<size_t>(r) * src_tok_stride;
        float reg[V];
#pragma unroll
        for (int i = 0; i < V; ++i) reg[i] = __half2float(row_in[lane * V + i]);
        kvarn::fwht_warp<D>(reg, lane);
        float* row_out = rot + r * D;
#pragma unroll
        for (int i = 0; i < V; ++i) row_out[lane * V + i] = reg[i];
    }
    __syncthreads();

    kvarn::kvarn_sinkhorn_cta<D>(rot, s_col, s_row, log_sc, log_sr, sc_best, sr_best, tmp_std, warp_red);

    constexpr float k_qmax = float((1 << K_BITS) - 1);
    if (tid < D) {
        const float sc = sc_best[tid];
        const float inv_sc = 1.0f / sc;
        float lo = 1e30f, hi = -1e30f;
        for (int r = 0; r < G; ++r) {
            float bal = rot[r * D + tid] * inv_sc / sr_best[r];
            lo = fminf(lo, bal);
            hi = fmaxf(hi, bal);
        }
        float scale = fmaxf((hi - lo) / k_qmax, 1e-10f);
        rtn_scale_s[tid] = scale;
        rtn_zp_s[tid]    = lo;
        reinterpret_cast<half*>(tile_out + L.k_s_col_off)[tid] = __float2half(sc * scale);
        reinterpret_cast<half*>(tile_out + L.k_zp_off)[tid]    = __float2half(sc * lo);
    }
    if (tid < G) {
        reinterpret_cast<half*>(tile_out + L.k_s_row_off)[tid] = __float2half(sr_best[tid]);
    }
    __syncthreads();

    uint8_t* k_packed_base = tile_out + L.k_packed_off;
    for (int r = warp; r < G; r += 8) {
        const float inv_sr = 1.0f / sr_best[r];
        const float* row_rot = rot + r * D;
        uint8_t* dst_row = k_packed_base + r * L.k_row_bytes;
        uint32_t qv[V];
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const int d = lane * V + i;
            float bal = row_rot[d] * inv_sr / sc_best[d];
            float qf  = rintf((bal - rtn_zp_s[d]) / rtn_scale_s[d]);
            qv[i] = static_cast<uint32_t>(fminf(fmaxf(qf, 0.0f), k_qmax));
        }
        if constexpr (D == 128) {
            uint16_t packed = static_cast<uint16_t>(
                qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12));
            reinterpret_cast<uint16_t*>(dst_row)[lane] = packed;
        } else {
            uint32_t packed =
                qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12) |
                (qv[4] << 16) | (qv[5] << 20) | (qv[6] << 24) | (qv[7] << 28);
            reinterpret_cast<uint32_t*>(dst_row)[lane] = packed;
        }
    }
    __syncthreads();

    for (int r = warp; r < G; r += 8) {
        const half* row_in = v_tile_in + static_cast<size_t>(r) * src_tok_stride;
        float reg[V];
#pragma unroll
        for (int i = 0; i < V; ++i) reg[i] = __half2float(row_in[lane * V + i]);
        kvarn::fwht_warp<D>(reg, lane);
        float* row_out = rot + r * D;
#pragma unroll
        for (int i = 0; i < V; ++i) row_out[lane * V + i] = reg[i];
    }
    __syncthreads();

    kvarn::kvarn_sinkhorn_cta<D>(rot, s_col, s_row, log_sc, log_sr, sc_best, sr_best, tmp_std, warp_red);

    if (tid < D) {
        reinterpret_cast<half*>(tile_out + L.v_s_col_off)[tid] = __float2half(sc_best[tid]);
    }
    __syncthreads();

    constexpr float v_qmax = float((1 << V_BITS) - 1);
    uint8_t* v_packed_base = tile_out + L.v_packed_off;
    half* v_s_row_out = reinterpret_cast<half*>(tile_out + L.v_s_row_off);
    half* v_zp_out    = reinterpret_cast<half*>(tile_out + L.v_zp_off);
    for (int r = warp; r < G; r += 8) {
        const float sr = sr_best[r];
        const float inv_sr = 1.0f / sr;
        const float* row_rot = rot + r * D;
        float bal[V];
        float lo = 1e30f, hi = -1e30f;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const int d = lane * V + i;
            bal[i] = row_rot[d] * inv_sr / sc_best[d];
            lo = fminf(lo, bal[i]);
            hi = fmaxf(hi, bal[i]);
        }
        lo = kvarn::kv_warp_min(lo);
        hi = kvarn::kv_warp_max(hi);
        const float scale = fmaxf((hi - lo) / v_qmax, 1e-10f);
        const float inv_scale = 1.0f / scale;
        if (lane == 0) {
            v_s_row_out[r] = __float2half(sr * scale);
            v_zp_out[r]    = __float2half(sr * lo);
        }
        uint32_t qv[V];
#pragma unroll
        for (int i = 0; i < V; ++i) {
            float qf = rintf((bal[i] - lo) * inv_scale);
            qv[i] = static_cast<uint32_t>(fminf(fmaxf(qf, 0.0f), v_qmax));
        }
        uint8_t* dst_row = v_packed_base + r * L.v_row_bytes;
        if constexpr (D == 128 && V_BITS == 2) {
            dst_row[lane] = static_cast<uint8_t>(
                qv[0] | (qv[1] << 2) | (qv[2] << 4) | (qv[3] << 6));
        } else if constexpr (D == 128 && V_BITS == 4) {
            reinterpret_cast<uint16_t*>(dst_row)[lane] = static_cast<uint16_t>(
                qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12));
        } else if constexpr (D == 256 && V_BITS == 2) {
            reinterpret_cast<uint16_t*>(dst_row)[lane] = static_cast<uint16_t>(
                qv[0] | (qv[1] << 2) | (qv[2] << 4) | (qv[3] << 6) |
                (qv[4] << 8) | (qv[5] << 10) | (qv[6] << 12) | (qv[7] << 14));
        } else {
            reinterpret_cast<uint32_t*>(dst_row)[lane] =
                qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12) |
                (qv[4] << 16) | (qv[5] << 20) | (qv[6] << 24) | (qv[7] << 28);
        }
    }
}

template <int D, int V_BITS>
std::vector<uint8_t> run_quantize_kernel(const std::vector<half>& k,
                                         const std::vector<half>& v,
                                         int num_tiles, bool use_pp, bool baseline) {
    constexpr KVarNTileLayout L = KVarNTileLayout::make(D, 4, V_BITS);
    const int T = num_tiles * kvarn::KVARN_GROUP;
    half* d_k = dalloc<half>(static_cast<size_t>(T) * D);
    half* d_v = dalloc<half>(static_cast<size_t>(T) * D);
    float* d_rot = dalloc<float>(static_cast<size_t>(num_tiles) * kvarn::KVARN_GROUP * D);
    uint8_t* d_tiles = dalloc<uint8_t>(static_cast<size_t>(num_tiles) * L.tile_bytes, true);
    HF_CUDA_CHECK(cudaMemcpy(d_k, k.data(), k.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_v, v.data(), v.size() * sizeof(half), cudaMemcpyHostToDevice));
    if (baseline) {
        kvarn_quantize_tiles_baseline_kernel<D, V_BITS><<<dim3(num_tiles, 1), 256>>>(
            d_k, d_v, D, D, d_rot, d_tiles, L.tile_bytes, L.tile_bytes, 0);
    } else {
        kvarn::kvarn_quantize_tiles_kernel<D, 4, V_BITS, half, false>
            <<<dim3(num_tiles, 1), 256>>>(
                d_k, d_v, D, D, d_rot, d_tiles, L.tile_bytes, L.tile_bytes, 0, use_pp);
    }
    HF_CUDA_CHECK(cudaGetLastError());
    HF_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> out(static_cast<size_t>(num_tiles) * L.tile_bytes);
    HF_CUDA_CHECK(cudaMemcpy(out.data(), d_tiles, out.size(), cudaMemcpyDeviceToHost));
    dfree(d_k);
    dfree(d_v);
    dfree(d_rot);
    dfree(d_tiles);
    return out;
}

template <int D, int V_BITS>
bool test_pp_bit_exact() {
    constexpr int NT = 2;
    constexpr int T = NT * kvarn::KVARN_GROUP;
    constexpr KVarNTileLayout L = KVarNTileLayout::make(D, 4, V_BITS);
    const auto k = make_outlier_keys(D, T, 1234u + static_cast<uint32_t>(D));
    const auto v = make_random_halves(T * D, 77u + static_cast<uint32_t>(D));

    const auto base = run_quantize_kernel<D, V_BITS>(k, v, NT, false, true);
    const auto off  = run_quantize_kernel<D, V_BITS>(k, v, NT, false, false);
    const auto on   = run_quantize_kernel<D, V_BITS>(k, v, NT, true, false);

    float max_abs_diff = 0.0f;
    size_t mismatch = 0;
    for (size_t i = 0; i < base.size(); ++i) {
        if (base[i] != off[i]) ++mismatch;
        const float diff = std::fabs(static_cast<float>(base[i]) - static_cast<float>(off[i]));
        max_abs_diff = std::max(max_abs_diff, diff);
    }

    bool pp_off_exact = (mismatch == 0 && max_abs_diff == 0.0f);
    bool pp_only_row_diff = true;
    bool pp_changed = false;
    bool pp_finite_clamped = true;
    for (int ti = 0; ti < NT; ++ti) {
        const size_t tbase = static_cast<size_t>(ti) * L.tile_bytes;
        for (size_t i = 0; i < L.tile_bytes; ++i) {
            const bool in_row = (i >= static_cast<size_t>(L.k_s_row_off) &&
                                 i < static_cast<size_t>(L.k_s_row_off + kvarn::KVARN_GROUP * 2));
            if (!in_row && on[tbase + i] != off[tbase + i]) pp_only_row_diff = false;
        }
        for (int r = 0; r < kvarn::KVARN_GROUP; ++r) {
            const size_t off_b = tbase + static_cast<size_t>(L.k_s_row_off) + static_cast<size_t>(r) * 2;
            const half h0 = half_from_ptr(off.data() + off_b);
            const half h1 = half_from_ptr(on.data() + off_b);
            if (half_bits(h0) != half_bits(h1)) pp_changed = true;
            const float s0 = __half2float(h0);
            const float s1 = __half2float(h1);
            if (!std::isfinite(s0) || !std::isfinite(s1)) {
                pp_finite_clamped = false;
            } else if (s0 > 0.0f) {
                const float ratio = s1 / s0;
                if (ratio < 0.5f - 1e-2f || ratio > 2.0f + 1e-2f) pp_finite_clamped = false;
            } else if (s1 != s0) {
                pp_finite_clamped = false;
            }
        }
    }
    const bool ok = pp_off_exact && pp_only_row_diff && pp_changed && pp_finite_clamped;
    std::printf("[%s] pp_bit_exact D=%d K4V%d mismatch=%zu max_abs_diff=%.1f only_row_diff=%d changed=%d clamped=%d\n",
                ok ? "PASS" : "FAIL", D, V_BITS, mismatch, max_abs_diff,
                pp_only_row_diff ? 1 : 0, pp_changed ? 1 : 0, pp_finite_clamped ? 1 : 0);
    return ok;
}

template <int D, int V_BITS>
std::vector<float> reconstruct_k_rows(const std::vector<uint8_t>& tiles, int num_tiles) {
    constexpr KVarNTileLayout L = KVarNTileLayout::make(D, 4, V_BITS);
    constexpr int G = kvarn::KVARN_GROUP;
    std::vector<float> out(static_cast<size_t>(num_tiles) * G * D);
    for (int ti = 0; ti < num_tiles; ++ti) {
        const uint8_t* tile = tiles.data() + static_cast<size_t>(ti) * L.tile_bytes;
        for (int g = 0; g < G; ++g) {
            const half sr_h = half_from_ptr(tile + L.k_s_row_off + g * 2);
            const float sr = __half2float(sr_h);
            const uint8_t* row = tile + L.k_packed_off + g * L.k_row_bytes;
            for (int d = 0; d < D; ++d) {
                const uint8_t kb = row[d / 2];
                const float q = static_cast<float>((kb >> ((d & 1) * 4)) & 0xFu);
                const float sc = __half2float(half_from_ptr(tile + L.k_s_col_off + d * 2));
                const float zp = __half2float(half_from_ptr(tile + L.k_zp_off + d * 2));
                out[(static_cast<size_t>(ti) * G + g) * D + d] = (q * sc + zp) * sr;
            }
        }
    }
    return out;
}

template <int D, int V_BITS>
bool test_pp_metrics() {
    constexpr int NT = 2;
    constexpr int G = kvarn::KVARN_GROUP;
    constexpr int T = NT * G;
    const auto k = make_outlier_keys(D, T, 1u);
    const auto v = make_random_halves(T * D, 55u + static_cast<uint32_t>(D));

    const auto off_tiles = run_quantize_kernel<D, V_BITS>(k, v, NT, false, false);
    const auto on_tiles  = run_quantize_kernel<D, V_BITS>(k, v, NT, true, false);
    const auto k_off = reconstruct_k_rows<D, V_BITS>(off_tiles, NT);
    const auto k_on  = reconstruct_k_rows<D, V_BITS>(on_tiles, NT);

    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(D));
    double rel_off_sum = 0.0, rel_on_sum = 0.0;
    double kl_off_sum = 0.0, kl_on_sum = 0.0;
    int n_queries = 0;
    bool finite_ok = true;

    for (int ti = 0; ti < NT; ++ti) {
        std::vector<double> rot(static_cast<size_t>(G) * D);
        for (int g = 0; g < G; ++g) {
            std::vector<double> row(D);
            for (int d = 0; d < D; ++d) {
                row[d] = static_cast<double>(__half2float(k[(static_cast<size_t>(ti) * G + g) * D + d]));
            }
            cpu_fwht(row);
            for (int d = 0; d < D; ++d) rot[static_cast<size_t>(g) * D + d] = row[d];
        }
        for (int qi = 0; qi < G; ++qi) {
            std::vector<double> q(D);
            double norm2 = 0.0;
            for (int d = 0; d < D; ++d) {
                q[d] = static_cast<double>(__half2float(k[(static_cast<size_t>(ti) * G + qi) * D + d]));
                norm2 += q[d] * q[d];
            }
            const double scale = (norm2 > 0.0) ? (8.0 / std::sqrt(norm2)) : 0.0;
            for (double& x : q) x *= scale;
            cpu_fwht(q);

            std::vector<double> exact(G), s_off(G), s_on(G);
            double exact_sq = 0.0;
            for (int g = 0; g < G; ++g) {
                double dot_e = 0.0, dot_o = 0.0, dot_p = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double qr = q[d];
                    dot_e += qr * rot[static_cast<size_t>(g) * D + d];
                    dot_o += qr * static_cast<double>(k_off[(static_cast<size_t>(ti) * G + g) * D + d]);
                    dot_p += qr * static_cast<double>(k_on[(static_cast<size_t>(ti) * G + g) * D + d]);
                }
                exact[g] = dot_e * inv_sqrt_d;
                s_off[g] = dot_o * inv_sqrt_d;
                s_on[g]  = dot_p * inv_sqrt_d;
                exact_sq += exact[g] * exact[g];
                if (!std::isfinite(s_off[g]) || !std::isfinite(s_on[g]) || !std::isfinite(exact[g])) {
                    finite_ok = false;
                }
            }
            double e_off = 0.0, e_on = 0.0;
            for (int g = 0; g < G; ++g) {
                const double doff = s_off[g] - exact[g];
                const double don  = s_on[g] - exact[g];
                e_off += doff * doff;
                e_on  += don * don;
            }
            const double denom = std::sqrt(exact_sq) + 1e-12;
            rel_off_sum += std::sqrt(e_off) / denom;
            rel_on_sum  += std::sqrt(e_on) / denom;

            auto log_softmax = [](const std::vector<double>& s, std::vector<double>& out) {
                double mx = -1e300;
                for (double x : s) mx = std::max(mx, x);
                double sum = 0.0;
                for (double x : s) sum += std::exp(x - mx);
                const double lz = mx + std::log(sum);
                out.resize(s.size());
                for (size_t i = 0; i < s.size(); ++i) out[i] = s[i] - lz;
            };
            std::vector<double> lse, lso, lsp;
            log_softmax(exact, lse);
            log_softmax(s_off, lso);
            log_softmax(s_on, lsp);
            for (int g = 0; g < G; ++g) {
                const double p = std::exp(lse[g]);
                kl_off_sum += p * (lse[g] - lso[g]);
                kl_on_sum  += p * (lse[g] - lsp[g]);
            }
            ++n_queries;
        }
    }

    const double rel_off = rel_off_sum / n_queries;
    const double rel_on  = rel_on_sum / n_queries;
    const double kl_off  = kl_off_sum / n_queries;
    const double kl_on   = kl_on_sum / n_queries;
    const bool ok = finite_ok && rel_on < rel_off && kl_on < kl_off &&
                    rel_on < 0.995 * rel_off && kl_on < 0.90 * kl_off;
    std::printf("[%s] pp_metrics D=%d K4V%d rel_err off=%.6g on=%.6g (ratio=%.4f) KL off=%.6g on=%.6g (ratio=%.4f)\n",
                ok ? "PASS" : "FAIL", D, V_BITS, rel_off, rel_on, rel_on / (rel_off + 1e-30),
                kl_off, kl_on, kl_on / (kl_off + 1e-30));
    return ok;
}

template <int D, int V_BITS>
bool check_tile_finite_and_clamped(const std::vector<uint8_t>& off_tiles,
                                   const std::vector<uint8_t>& on_tiles,
                                   const char* label) {
    constexpr KVarNTileLayout L = KVarNTileLayout::make(D, 4, V_BITS);
    constexpr int G = kvarn::KVARN_GROUP;
    constexpr int T = G;
    bool finite_ok = true;
    bool clamp_ok = true;
    const auto k_off = reconstruct_k_rows<D, V_BITS>(off_tiles, 1);
    const auto k_on  = reconstruct_k_rows<D, V_BITS>(on_tiles, 1);
    for (float x : k_off) if (!std::isfinite(x)) finite_ok = false;
    for (float x : k_on)  if (!std::isfinite(x)) finite_ok = false;
    const size_t half_fields[] = {
        L.k_s_col_off, L.k_zp_off, L.k_s_row_off,
        L.v_s_col_off, L.v_s_row_off, L.v_zp_off
    };
    const int counts[] = {D, D, G, D, G, G};
    for (int f = 0; f < 6; ++f) {
        for (int i = 0; i < counts[f]; ++i) {
            const size_t pos = static_cast<size_t>(half_fields[f]) + static_cast<size_t>(i) * 2;
            const float a = __half2float(half_from_ptr(off_tiles.data() + pos));
            const float b = __half2float(half_from_ptr(on_tiles.data() + pos));
            if (!std::isfinite(a) || !std::isfinite(b)) finite_ok = false;
        }
    }
    for (int r = 0; r < G; ++r) {
        const size_t pos = static_cast<size_t>(L.k_s_row_off) + static_cast<size_t>(r) * 2;
        const float s0 = __half2float(half_from_ptr(off_tiles.data() + pos));
        const float s1 = __half2float(half_from_ptr(on_tiles.data() + pos));
        if (!std::isfinite(s0) || !std::isfinite(s1)) {
            clamp_ok = false;
        } else if (s0 > 0.0f) {
            const float ratio = s1 / s0;
            if (ratio < 0.5f - 1e-2f || ratio > 2.0f + 1e-2f) clamp_ok = false;
        } else if (s1 != s0) {
            clamp_ok = false;
        }
    }
    const bool ok = finite_ok && clamp_ok && (k_off.size() == static_cast<size_t>(T) * D);
    std::printf("[%s] edge %s D=%d K4V%d finite=%d clamp=%d\n",
                ok ? "PASS" : "FAIL", label, D, V_BITS, finite_ok ? 1 : 0, clamp_ok ? 1 : 0);
    return ok;
}

template <int D, int V_BITS>
bool test_edge_cases() {
    constexpr int G = kvarn::KVARN_GROUP;
    const int T = G;
    std::vector<half> zero(T * D, __float2half(0.0f));
    std::vector<half> constant(T * D);
    std::vector<half> extreme(T * D);
    std::vector<half> vals = make_random_halves(T * D, 707u);

    for (int t = 0; t < T; ++t) {
        const float c = 0.25f * static_cast<float>((t % 4) + 1);
        for (int d = 0; d < D; ++d) {
            constant[static_cast<size_t>(t) * D + d] = __float2half(c);
            float x = 0.05f * static_cast<float>((t + d) % 7) - 0.15f;
            if (d == 0) x = (t % 2 == 0) ? 1.0e3f : -1.0e3f;
            if (d == 1) x = (t % 3 == 0) ? -1.0e3f : 5.0e-2f;
            if (D == 256 && d == 193) x = (t % 2 == 0) ? -2.0e3f : 2.0e3f;
            extreme[static_cast<size_t>(t) * D + d] = __float2half(x);
        }
    }

    bool ok = true;
    {
        const auto off = run_quantize_kernel<D, V_BITS>(zero, vals, 1, false, false);
        const auto on  = run_quantize_kernel<D, V_BITS>(zero, vals, 1, true, false);
        ok &= check_tile_finite_and_clamped<D, V_BITS>(off, on, "zero_rows");
        const bool exact_zero = (off == on);
        std::printf("[%s] edge zero_rows exact_fallback D=%d K4V%d\n",
                    exact_zero ? "PASS" : "FAIL", D, V_BITS);
        ok &= exact_zero;
    }
    {
        const auto off = run_quantize_kernel<D, V_BITS>(constant, vals, 1, false, false);
        const auto on  = run_quantize_kernel<D, V_BITS>(constant, vals, 1, true, false);
        ok &= check_tile_finite_and_clamped<D, V_BITS>(off, on, "constant_rows");
    }
    {
        const auto off = run_quantize_kernel<D, V_BITS>(extreme, vals, 1, false, false);
        const auto on  = run_quantize_kernel<D, V_BITS>(extreme, vals, 1, true, false);
        ok &= check_tile_finite_and_clamped<D, V_BITS>(off, on, "extreme_outliers");
    }
    return ok;
}

// QSA d_pos flush kernel vs equivalent ALREADY_ROTATED quantize kernel: both
// pp=0 and pp=1 must produce identical tile bytes for both KV heads.
template <int V_BITS>
bool test_qsa_flush_pp() {
    constexpr int D = 256;
    constexpr int G = kvarn::KVARN_GROUP;
    constexpr KVarNTileLayout L = KVarNTileLayout::make(D, 4, V_BITS);
    const int kv_stride = 2 * D;
    const size_t tile_stride = 2ULL * L.tile_bytes;
    std::vector<half> h_k_tail(static_cast<size_t>(256) * kv_stride, __float2half(0.0f));
    std::vector<half> h_v_tail(static_cast<size_t>(256) * kv_stride, __float2half(0.0f));
    for (int pos = 128; pos < 256; ++pos) {
        for (int hk = 0; hk < 2; ++hk) {
            for (int d = 0; d < D; ++d) {
                const uint32_t base = 900u + static_cast<uint32_t>(pos) * 131u +
                                      static_cast<uint32_t>(hk) * 977u + static_cast<uint32_t>(d) * 17u;
                const size_t idx = (static_cast<size_t>(pos) * 2 + hk) * D + d;
                h_k_tail[idx] = __float2half((unit_u32(base) * 2.0f - 1.0f) * 0.5f);
                h_v_tail[idx] = __float2half((unit_u32(base ^ 0x5a5a5a5au) * 2.0f - 1.0f) * 0.5f);
            }
        }
    }

    half* d_k_tail = dalloc<half>(h_k_tail.size());
    half* d_v_tail = dalloc<half>(h_v_tail.size());
    HF_CUDA_CHECK(cudaMemcpy(d_k_tail, h_k_tail.data(), h_k_tail.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_v_tail, h_v_tail.data(), h_v_tail.size() * sizeof(half), cudaMemcpyHostToDevice));
    int32_t h_pos = 128;
    int32_t* d_pos = dalloc<int32_t>(1);
    HF_CUDA_CHECK(cudaMemcpy(d_pos, &h_pos, sizeof(int32_t), cudaMemcpyHostToDevice));

    const size_t tiles_alloc = 4ULL * L.tile_bytes;
    uint8_t* d_tiles_q = dalloc<uint8_t>(tiles_alloc, true);
    uint8_t* d_tiles_f = dalloc<uint8_t>(tiles_alloc, true);
    float* d_rot_q = dalloc<float>(static_cast<size_t>(2) * G * D);
    float* d_rot_f = dalloc<float>(static_cast<size_t>(2) * G * D);

    bool ok = true;
    for (int pp = 0; pp <= 1; ++pp) {
        HF_CUDA_CHECK(cudaMemset(d_tiles_q, 0, tiles_alloc));
        HF_CUDA_CHECK(cudaMemset(d_tiles_f, 0, tiles_alloc));
        kvarn::kvarn_quantize_tiles_kernel<256, 4, V_BITS, half, true>
            <<<dim3(1, 2), 256>>>(
                d_k_tail + static_cast<size_t>(128) * kv_stride,
                d_v_tail + static_cast<size_t>(128) * kv_stride,
                kv_stride, D, d_rot_q, d_tiles_q, tile_stride, L.tile_bytes, 1, pp != 0);
        qsa_kvarn_flush_tail_if_full_dpos_kernel<V_BITS><<<dim3(1, 2), 256>>>(
            d_k_tail, d_v_tail, d_rot_f, d_tiles_f, d_pos, 128, 256, pp != 0);
        HF_CUDA_CHECK(cudaGetLastError());
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> hq(tiles_alloc), hf(tiles_alloc);
        HF_CUDA_CHECK(cudaMemcpy(hq.data(), d_tiles_q, tiles_alloc, cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(hf.data(), d_tiles_f, tiles_alloc, cudaMemcpyDeviceToHost));
        const bool same = (hq == hf);
        std::printf("[%s] qsa_flush_parity pp=%d K4V%d\n", same ? "PASS" : "FAIL", pp, V_BITS);
        ok &= same;
    }

    dfree(d_k_tail);
    dfree(d_v_tail);
    dfree(d_pos);
    dfree(d_tiles_q);
    dfree(d_tiles_f);
    dfree(d_rot_q);
    dfree(d_rot_f);
    return ok;
}

void fill_valid_tile(uint8_t* tile, int D, int V_BITS, uint32_t seed) {
    constexpr int G = kvarn::KVARN_GROUP;
    const KVarNTileLayout L = KVarNTileLayout::make(D, 4, V_BITS);
    const size_t k_bytes = static_cast<size_t>(G) * L.k_row_bytes;
    const size_t v_bytes = static_cast<size_t>(G) * L.v_row_bytes;
    for (size_t i = 0; i < k_bytes; ++i) {
        tile[L.k_packed_off + i] = static_cast<uint8_t>(hash32(seed + static_cast<uint32_t>(i) * 2654435761u) & 0xFFu);
    }
    for (size_t i = 0; i < v_bytes; ++i) {
        tile[L.v_packed_off + i] = static_cast<uint8_t>(hash32(seed + 0x1234u + static_cast<uint32_t>(i) * 2654435761u) & 0xFFu);
    }
    for (int d = 0; d < D; ++d) {
        half_to_ptr(tile + L.k_s_col_off + d * 2,
                    __float2half(0.04f + 0.06f * unit_u32(seed + 0x1000u + static_cast<uint32_t>(d))));
        half_to_ptr(tile + L.k_zp_off + d * 2,
                    __float2half(-0.3f + 0.6f * unit_u32(seed + 0x2000u + static_cast<uint32_t>(d))));
        half_to_ptr(tile + L.v_s_col_off + d * 2,
                    __float2half(0.04f + 0.06f * unit_u32(seed + 0x3000u + static_cast<uint32_t>(d))));
    }
    for (int g = 0; g < G; ++g) {
        half_to_ptr(tile + L.k_s_row_off + g * 2,
                    __float2half(0.05f + 0.1f * unit_u32(seed + 0x4000u + static_cast<uint32_t>(g))));
        half_to_ptr(tile + L.v_s_row_off + g * 2,
                    __float2half(0.05f + 0.1f * unit_u32(seed + 0x5000u + static_cast<uint32_t>(g))));
        half_to_ptr(tile + L.v_zp_off + g * 2,
                    __float2half(-0.4f + 0.8f * unit_u32(seed + 0x6000u + static_cast<uint32_t>(g))));
    }
}

void fill_rotated_kv(std::vector<half>& dst, int num_slots, int D, uint32_t seed) {
    for (int s = 0; s < num_slots; ++s) {
        for (int hk = 0; hk < 2; ++hk) {
            std::vector<double> v(D);
            for (int d = 0; d < D; ++d) {
                const uint32_t base = seed + static_cast<uint32_t>(s) * 0x9E3779B1u +
                                      static_cast<uint32_t>(hk) * 0x85EBCA6Bu + static_cast<uint32_t>(d) * 0x27D4EB2Du;
                v[d] = sym_u32(base) * 0.5;
            }
            cpu_fwht(v);
            const size_t off = (static_cast<size_t>(s) * 2 + hk) * D;
            for (int d = 0; d < D; ++d) {
                dst[off + d] = __float2half(static_cast<float>(v[d]));
            }
        }
    }
}

template <int V_BITS>
bool run_splitkv_parity(const char* label, bool sparse, bool use_suh) {
    constexpr int D = 256;
    constexpr int G = kvarn::KVARN_GROUP;
    constexpr int M = 2;
    constexpr int S_SPLITS = 8;
    constexpr KVarNTileLayout L = KVarNTileLayout::make(D, 4, V_BITS);

    const int past_len = sparse ? 2052 : 384;
    const int num_full_tiles = (past_len + M) >> 7; // 16 or 3
    const int num_tiles = num_full_tiles + 1;
    const size_t tile_stride = 2ULL * L.tile_bytes;

    std::vector<uint8_t> h_tiles(static_cast<size_t>(num_tiles) * tile_stride, 0);
    for (int t = 0; t < num_tiles; ++t) {
        for (int hk = 0; hk < 2; ++hk) {
            fill_valid_tile(h_tiles.data() + static_cast<size_t>(t) * tile_stride +
                                static_cast<size_t>(hk) * L.tile_bytes,
                            D, V_BITS, 100u + static_cast<uint32_t>(t) * 17u + static_cast<uint32_t>(hk));
        }
    }

    std::vector<half> h_k_sink(128ULL * 2 * D), h_v_sink(128ULL * 2 * D);
    std::vector<half> h_k_tail(256ULL * 2 * D), h_v_tail(256ULL * 2 * D);
    fill_rotated_kv(h_k_sink, 128, D, 2001u);
    fill_rotated_kv(h_v_sink, 128, D, 2002u);
    fill_rotated_kv(h_k_tail, 256, D, 2003u);
    fill_rotated_kv(h_v_tail, 256, D, 2004u);

    const size_t n_heads = static_cast<size_t>(M) * 16;
    std::vector<float> h_q(n_heads * D);
    std::vector<half> h_gate(n_heads * D), h_suh(16ULL * D);
    for (size_t i = 0; i < h_q.size(); ++i) {
        h_q[i] = unit_u32(3000u + static_cast<uint32_t>(i) * 13u) * 2.0f - 1.0f;
        h_gate[i] = __float2half(unit_u32(4000u + static_cast<uint32_t>(i) * 17u) * 2.0f - 1.0f);
    }
    for (size_t i = 0; i < h_suh.size(); ++i) {
        h_suh[i] = __float2half(0.5f + unit_u32(5000u + static_cast<uint32_t>(i)) * 1.0f);
    }

    std::vector<int32_t> h_sel(static_cast<size_t>(M) * 512, 0);
    std::vector<int32_t> h_cnt(M, 0);
    if (sparse) {
        const int32_t blks0[5] = {3, 40, 80, 160, 300};
        const int32_t blks1[5] = {5, 41, 81, 161, 301};
        for (int i = 0; i < 5; ++i) {
            h_sel[0 * 512 + i] = blks0[i];
            h_sel[1 * 512 + i] = blks1[i];
        }
        h_cnt[0] = 5;
        h_cnt[1] = 5;
    }

    uint8_t* d_tiles = dalloc<uint8_t>(h_tiles.size());
    half* d_k_sink = dalloc<half>(h_k_sink.size());
    half* d_v_sink = dalloc<half>(h_v_sink.size());
    half* d_k_tail = dalloc<half>(h_k_tail.size());
    half* d_v_tail = dalloc<half>(h_v_tail.size());
    float* d_q = dalloc<float>(h_q.size());
    half* d_gate = dalloc<half>(h_gate.size());
    half* d_suh = use_suh ? dalloc<half>(h_suh.size()) : nullptr;
    int32_t* d_sel = sparse ? dalloc<int32_t>(h_sel.size()) : nullptr;
    int32_t* d_cnt = sparse ? dalloc<int32_t>(h_cnt.size()) : nullptr;
    const size_t n_slots = static_cast<size_t>(M) * 16 * S_SPLITS;
    float* d_pmax = dalloc<float>(n_slots);
    float* d_psum = dalloc<float>(n_slots);
    float* d_pacc = dalloc<float>(n_slots * D);
    half* d_out_base = dalloc<half>(n_heads * D);
    half* d_out_hoist = dalloc<half>(n_heads * D);

    HF_CUDA_CHECK(cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size(), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_k_sink, h_k_sink.data(), h_k_sink.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_v_sink, h_v_sink.data(), h_v_sink.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_k_tail, h_k_tail.data(), h_k_tail.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_v_tail, h_v_tail.data(), h_v_tail.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(half), cudaMemcpyHostToDevice));
    if (use_suh) {
        HF_CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    }
    if (sparse) {
        HF_CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    auto launch_attend = [&](bool hoist) {
        if constexpr (V_BITS == 2) {
            qsa_gqa8_splitkv_kvarn_attend_kernel<2><<<dim3(S_SPLITS, 2, M), 256>>>(
                d_q, d_k_sink, d_v_sink, d_k_tail, d_v_tail, d_tiles,
                d_sel, d_cnt, d_pmax, d_psum, d_pacc,
                past_len, nullptr, M, S_SPLITS, sparse, nullptr, hoist);
        } else {
            qsa_gqa8_splitkv_kvarn_attend_kernel<4><<<dim3(S_SPLITS, 2, M), 256>>>(
                d_q, d_k_sink, d_v_sink, d_k_tail, d_v_tail, d_tiles,
                d_sel, d_cnt, d_pmax, d_psum, d_pacc,
                past_len, nullptr, M, S_SPLITS, sparse, nullptr, hoist);
        }
    };

    launch_attend(false);
    qsa_gqa8_splitkv_merge_gate_wht_kernel<false><<<dim3(M, 16), 256>>>(
        d_pmax, d_psum, d_pacc, d_gate, d_suh, d_out_base, M, S_SPLITS);
    launch_attend(true);
    qsa_gqa8_splitkv_merge_gate_wht_kernel<true><<<dim3(M, 16), 256>>>(
        d_pmax, d_psum, d_pacc, d_gate, d_suh, d_out_hoist, M, S_SPLITS);
    HF_CUDA_CHECK(cudaGetLastError());
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out_base(n_heads * D), h_out_hoist(n_heads * D);
    HF_CUDA_CHECK(cudaMemcpy(h_out_base.data(), d_out_base, h_out_base.size() * sizeof(half), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_out_hoist.data(), d_out_hoist, h_out_hoist.size() * sizeof(half), cudaMemcpyDeviceToHost));

    float max_abs_diff = 0.0f;
    double dot = 0.0, nr = 0.0, ng = 0.0;
    int nonfinite = 0;
    for (size_t i = 0; i < h_out_base.size(); ++i) {
        const float a = __half2float(h_out_base[i]);
        const float b = __half2float(h_out_hoist[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) ++nonfinite;
        max_abs_diff = std::max(max_abs_diff, std::fabs(a - b));
        dot += static_cast<double>(a) * b;
        nr += static_cast<double>(a) * a;
        ng += static_cast<double>(b) * b;
    }
    const double cos = dot / (std::sqrt(nr * ng) + 1e-12);
    const bool ok = (nonfinite == 0 && max_abs_diff < 2e-3f && cos > 0.99999);
    std::printf("[%s] splitkv_parity %s K4V%d suh=%d max_abs_diff=%.6g cos=%.8f nonfinite=%d\n",
                ok ? "PASS" : "FAIL", label, V_BITS, use_suh ? 1 : 0, max_abs_diff, cos, nonfinite);

    dfree(d_tiles);
    dfree(d_k_sink);
    dfree(d_v_sink);
    dfree(d_k_tail);
    dfree(d_v_tail);
    dfree(d_q);
    dfree(d_gate);
    dfree(d_suh);
    dfree(d_sel);
    dfree(d_cnt);
    dfree(d_pmax);
    dfree(d_psum);
    dfree(d_pacc);
    dfree(d_out_base);
    dfree(d_out_hoist);
    return ok;
}

} // namespace
bool run_kvarn_pp_scale_tests() {
    bool ok = true;
    ok &= test_pp_bit_exact<128, 4>();
    ok &= test_pp_bit_exact<128, 2>();
    ok &= test_pp_bit_exact<256, 4>();
    ok &= test_pp_bit_exact<256, 2>();
    ok &= test_pp_metrics<128, 4>();
    ok &= test_pp_metrics<128, 2>();
    ok &= test_pp_metrics<256, 4>();
    ok &= test_pp_metrics<256, 2>();
    ok &= test_edge_cases<128, 4>();
    ok &= test_edge_cases<256, 4>();
    ok &= test_qsa_flush_pp<2>();
    ok &= test_qsa_flush_pp<4>();
    ok &= run_splitkv_parity<4>("dense_k4v4_suh", false, true);
    ok &= run_splitkv_parity<2>("dense_k4v2_nosuh", false, false);
    ok &= run_splitkv_parity<4>("sparse_k4v4_suh", true, true);
    ok &= run_splitkv_parity<2>("sparse_k4v2_suh", true, true);

    const bool helpers = !kvarn::kvarn_pp_scale_enabled(0) &&
                         kvarn::kvarn_pp_scale_enabled(1) &&
                         !qsa_kvarn_hoist_wht_enabled(0) &&
                         qsa_kvarn_hoist_wht_enabled(1);
    std::printf("[%s] env override helpers\n", helpers ? "PASS" : "FAIL");
    ok &= helpers;
    return ok;
}

} // namespace hf

int main() {
    if (!hf::run_kvarn_pp_scale_tests()) {
        std::fprintf(stderr, "FAIL: test_kvarn_pp_scale\n");
        return 1;
    }
    std::printf("PASS: test_kvarn_pp_scale\n");
    return 0;
}
