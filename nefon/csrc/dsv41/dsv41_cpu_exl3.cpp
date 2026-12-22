#include "dsv41_cpu_exl3.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define DSV41_AVX2 __attribute__((target("avx2,fma,f16c")))
#else
#define DSV41_AVX2
#endif

namespace hf {
namespace dsv41 {

namespace {

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t f32 = 0;
    if (exp == 0) {
        if (mant == 0) f32 = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f32 = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f32 = sign | 0x7F800000u | (mant << 13);
    } else {
        f32 = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f32, sizeof(out));
    return out;
}

inline void had128_inplace(float* v) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    constexpr float s = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

inline void prepare_input_wht128(const float* x, const half* suh, int K, float* x_rot) {
    const uint16_t* suh_u = reinterpret_cast<const uint16_t*>(suh);
    for (int b = 0; b < K; b += 128) {
        for (int i = 0; i < 128; ++i) {
            x_rot[b + i] = x[b + i] * fp16_bits_to_f32(suh_u[b + i]);
        }
        had128_inplace(x_rot + b);
    }
}

struct TilePermTable {
    uint16_t p_for_rc[256] = {};
    constexpr TilePermTable() {
        for (int p = 0; p < 256; ++p) {
            const int lane = p >> 3, j = p & 7;
            const int r = (lane & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1);
            const int c = (lane >> 2) + 8 * (j >> 2);
            p_for_rc[r * 16 + c] = static_cast<uint16_t>(p);
        }
    }
};
static constexpr TilePermTable kPerm;

template <int K2>
struct alignas(32) StateSimdTable {
    int32_t i0_lo[16][8] = {};
    int32_t i1_lo[16][8] = {};
    int32_t shl_lo[16][8] = {};
    int32_t shr_lo[16][8] = {};
    int32_t i0_hi[16][8] = {};
    int32_t i1_hi[16][8] = {};
    int32_t shl_hi[16][8] = {};
    int32_t shr_hi[16][8] = {};
    constexpr StateSimdTable() {
        constexpr int W = 4 * K2;
        for (int c = 0; c < 16; ++c) {
            for (int r = 0; r < 16; ++r) {
                const int p = kPerm.p_for_rc[r * 16 + c];
                const int b1 = ((p + 1) * K2) / 2 + 128 * K2;
                const int w1 = (b1 - 1) >> 5;
                const int w0 = (b1 - 16) >> 5;
                const int i0 = w0 % W;
                const int i1 = w1 % W;
                const int sh = ((w1 + 1) << 5) - b1;
                const int shl = (w0 == w1) ? 32 : (32 - sh);
                if (r < 8) {
                    i0_lo[c][r] = i0; i1_lo[c][r] = i1;
                    shl_lo[c][r] = shl; shr_lo[c][r] = sh;
                } else {
                    i0_hi[c][r - 8] = i0; i1_hi[c][r - 8] = i1;
                    shl_hi[c][r - 8] = shl; shr_hi[c][r - 8] = sh;
                }
            }
        }
    }
};

static constexpr StateSimdTable<5>  kSimdTab5;
static constexpr StateSimdTable<6>  kSimdTab6;
static constexpr StateSimdTable<8>  kSimdTab8;
static constexpr StateSimdTable<10> kSimdTab10;
static constexpr StateSimdTable<12> kSimdTab12;

inline int exl3_k2_from_bits(int bits) {
    return (bits == 15 || bits == 25 || bits == 35) ? (bits / 5) : (bits * 2);
}

template <int K2>
DSV41_AVX2 void eval_128row_block_avx2(
    const uint32_t* __restrict__ trellis_u32,
    const uint16_t* __restrict__ svh_u16,
    int K, int N, int block_b,
    const float* const* x_rots,
    float* const* y_outs,
    int M
) {
    constexpr int W = 4 * K2;
    const StateSimdTable<K2>* tab = nullptr;
    if constexpr (K2 == 5) tab = &kSimdTab5;
    else if constexpr (K2 == 6) tab = &kSimdTab6;
    else if constexpr (K2 == 8) tab = &kSimdTab8;
    else if constexpr (K2 == 10) tab = &kSimdTab10;
    else tab = &kSimdTab12;

    const int nt_total = N >> 4;
    const int kt_total = K >> 4;
    const int tc_base  = block_b << 3;

    // 8 floats per output column (reduced ONCE after kt loop!) -> 128 cols * 8 = 1024 floats (4 KiB L1)
    alignas(32) float acc8[8][128][8] = {};

#if defined(__x86_64__) || defined(_M_X64)
    const __m256i mul_v  = _mm256_set1_epi32(static_cast<int>(0x83DCD12Du));
    const __m256i mask16 = _mm256_set1_epi32(0xFFFF);
    const __m256i ones1  = _mm256_set1_epi8(1);
    const __m256i ones2  = _mm256_set1_epi16(1);
    const __m256 kinv_v  = _mm256_set1_ps(fp16_bits_to_f32(0x1EEEu));
    const __m256 kbias_v = _mm256_set1_ps(1024.0f * fp16_bits_to_f32(0x1EEEu) + fp16_bits_to_f32(0xC931u));
#endif

    for (int kt = 0; kt < kt_total; ++kt) {
        const uint32_t* row_tiles = trellis_u32 + (static_cast<size_t>(kt) * nt_total + tc_base) * W;
        const int k_off = kt << 4;

#if defined(__x86_64__) || defined(_M_X64)
        __m256 xv_lo[8], xv_hi[8];
        for (int m = 0; m < M; ++m) {
            xv_lo[m] = _mm256_loadu_ps(x_rots[m] + k_off);
            xv_hi[m] = _mm256_loadu_ps(x_rots[m] + k_off + 8);
        }

        for (int loc_t = 0; loc_t < 8; ++loc_t) {
            const int* wi = reinterpret_cast<const int*>(row_tiles + static_cast<size_t>(loc_t) * W);
            for (int c = 0; c < 16; ++c) {
                const __m256i v_i0_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(tab->i0_lo[c]));
                const __m256i v_i1_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(tab->i1_lo[c]));
                const __m256i v_shl0  = _mm256_load_si256(reinterpret_cast<const __m256i*>(tab->shl_lo[c]));
                const __m256i v_shr0  = _mm256_load_si256(reinterpret_cast<const __m256i*>(tab->shr_lo[c]));
                const __m256i w0_lo   = _mm256_i32gather_epi32(wi, v_i0_lo, 4);
                const __m256i w1_lo   = _mm256_i32gather_epi32(wi, v_i1_lo, 4);
                const __m256i s0      = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(w0_lo, v_shl0), _mm256_srlv_epi32(w1_lo, v_shr0)), mask16);

                const __m256i v_i0_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(tab->i0_hi[c]));
                const __m256i v_i1_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(tab->i1_hi[c]));
                const __m256i v_shl1  = _mm256_load_si256(reinterpret_cast<const __m256i*>(tab->shl_hi[c]));
                const __m256i v_shr1  = _mm256_load_si256(reinterpret_cast<const __m256i*>(tab->shr_hi[c]));
                const __m256i w0_hi   = _mm256_i32gather_epi32(wi, v_i0_hi, 4);
                const __m256i w1_hi   = _mm256_i32gather_epi32(wi, v_i1_hi, 4);
                const __m256i s1      = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(w0_hi, v_shl1), _mm256_srlv_epi32(w1_hi, v_shr1)), mask16);

                const __m256i x0 = _mm256_mullo_epi32(s0, mul_v);
                const __m256i x1 = _mm256_mullo_epi32(s1, mul_v);
                const __m256i b0 = _mm256_madd_epi16(_mm256_maddubs_epi16(x0, ones1), ones2);
                const __m256i b1 = _mm256_madd_epi16(_mm256_maddubs_epi16(x1, ones1), ones2);
                const __m256 wf0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(b0), kinv_v, kbias_v);
                const __m256 wf1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(b1), kinv_v, kbias_v);

                const int out_col = loc_t * 16 + c;
                for (int m = 0; m < M; ++m) {
                    __m256 av = _mm256_load_ps(acc8[m][out_col]);
                    av = _mm256_fmadd_ps(wf0, xv_lo[m], av);
                    av = _mm256_fmadd_ps(wf1, xv_hi[m], av);
                    _mm256_store_ps(acc8[m][out_col], av);
                }
            }
        }
#endif
    }

    const int n_off = block_b << 7;
    for (int m = 0; m < M; ++m) {
        alignas(32) float acc[128];
        for (int i = 0; i < 128; ++i) {
            __m256 av = _mm256_load_ps(acc8[m][i]);
            __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(av), _mm256_extractf128_ps(av, 1));
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            acc[i] = _mm_cvtss_f32(s4);
        }
        had128_inplace(acc);
        float* ym = y_outs[m] + n_off;
        for (int i = 0; i < 128; ++i) {
            ym[i] = acc[i] * fp16_bits_to_f32(svh_u16[n_off + i]);
        }
    }
}

void run_block_dispatch(const Exl3Linear& w, int block_b, const float* const* x_rots, float* const* y_outs, int M) {
    const int k2 = exl3_k2_from_bits(w.bits);
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(w.trellis);
    const uint16_t* sv = reinterpret_cast<const uint16_t*>(w.svh);
    switch (k2) {
        case 5:  eval_128row_block_avx2<5>(tr, sv, w.in_features, w.out_features, block_b, x_rots, y_outs, M); break;
        case 6:  eval_128row_block_avx2<6>(tr, sv, w.in_features, w.out_features, block_b, x_rots, y_outs, M); break;
        case 8:  eval_128row_block_avx2<8>(tr, sv, w.in_features, w.out_features, block_b, x_rots, y_outs, M); break;
        case 10: eval_128row_block_avx2<10>(tr, sv, w.in_features, w.out_features, block_b, x_rots, y_outs, M); break;
        default: eval_128row_block_avx2<12>(tr, sv, w.in_features, w.out_features, block_b, x_rots, y_outs, M); break;
    }
}

} // namespace

Dsv41CpuExl3Pool::~Dsv41CpuExl3Pool() {
    shutdown();
}

void Dsv41CpuExl3Pool::init(int num_threads) {
    shutdown();
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    n_threads_ = (num_threads > 0) ? num_threads : std::max(1, std::min(hw > 0 ? hw : 16, 32));
    stop_ = false;
    epoch_ = 0;
    for (int i = 0; i < n_threads_; ++i) {
        threads_.emplace_back(&Dsv41CpuExl3Pool::worker_loop, this, i);
    }
}

void Dsv41CpuExl3Pool::shutdown() {
    if (!threads_.empty()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_.notify_all();
        for (auto& th : threads_) {
            if (th.joinable()) th.join();
        }
        threads_.clear();
    }
}

void Dsv41CpuExl3Pool::worker_loop(int /*tid*/) {
    uint64_t seen_epoch = 0;
    while (true) {
        int phase = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || epoch_ != seen_epoch; });
            if (stop_) return;
            seen_epoch = epoch_;
            phase = active_phase_;
        }

        while (true) {
            const int idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= static_cast<int>(items_.size())) break;
            const auto& it = items_[idx];
            Exl3Linear w1, w3, w2;
            it.lw->expert_layout.build_views(it.lw->expert_host_ptrs[it.expert_id], w1, w3, w2);

            const float* xr[8] = {};
            float* yo[8] = {};
            if (phase == 1) {
                const Exl3Linear& w = it.is_w3 ? w3 : w1;
                const float* xr_base = it.is_w3 ? it.x_rot_w3 : it.x_rot_w1;
                float* yo_base = it.is_w3 ? it.up_f32 : it.gate_f32;
                for (int m = 0; m < it.M; ++m) {
                    xr[m] = xr_base + static_cast<size_t>(m) * it.H;
                    yo[m] = yo_base + static_cast<size_t>(m) * it.inter;
                }
                for (int b = it.block_start; b < it.block_end; ++b) {
                    run_block_dispatch(w, b, xr, yo, it.M);
                }
            } else {
                for (int m = 0; m < it.M; ++m) {
                    xr[m] = it.inter_rot + static_cast<size_t>(m) * it.inter;
                    yo[m] = it.y_exp + static_cast<size_t>(m) * it.H;
                }
                for (int b = it.block_start; b < it.block_end; ++b) {
                    run_block_dispatch(w2, b, xr, yo, it.M);
                }
            }
        }

        if (workers_left_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(mu_);
            done_cv_.notify_one();
        }
    }
}

void Dsv41CpuExl3Pool::run_cold_experts(
    const Dsv41DenseLayerWeights& lw,
    const float* x_f32, int T, int H, int inter, float swiglu_limit,
    const std::vector<int>& cold_experts,
    const std::vector<std::vector<int32_t>>& exp_rows,
    const std::vector<std::vector<float>>& exp_wts,
    float* y_out_f32
) {
    if (cold_experts.empty() || n_threads_ <= 0) return;
    const int n_exp = static_cast<int>(cold_experts.size());
    if (static_cast<int>(exp_scratch_.size()) < n_exp) exp_scratch_.resize(n_exp);

    // 1. Prepare rotated inputs for w1 & w3 per cold expert + build Phase 1 blocks (2 blocks/item for 32-thread load balance)
    items_.clear();
    const int nb_inter = inter >> 7; // 2304 / 128 = 18
    for (int ei = 0; ei < n_exp; ++ei) {
        const int e = cold_experts[ei];
        const int M = static_cast<int>(exp_rows[e].size());
        if (M <= 0 || M > 8) continue;
        auto& sc = exp_scratch_[ei];
        if (static_cast<int>(sc.x_rot_w1.size()) < M * H) {
            sc.x_rot_w1.resize(M * H);
            sc.x_rot_w3.resize(M * H);
            sc.gate_f32.resize(M * inter);
            sc.up_f32.resize(M * inter);
            sc.inter_rot.resize(M * inter);
            sc.y_exp.resize(M * H);
        }
        Exl3Linear w1, w3, w2;
        lw.expert_layout.build_views(lw.expert_host_ptrs[e], w1, w3, w2);
        for (int m = 0; m < M; ++m) {
            const float* xm = x_f32 + static_cast<size_t>(exp_rows[e][m]) * H;
            prepare_input_wht128(xm, w1.suh, H, sc.x_rot_w1.data() + static_cast<size_t>(m) * H);
            prepare_input_wht128(xm, w3.suh, H, sc.x_rot_w3.data() + static_cast<size_t>(m) * H);
        }
        for (int is_w3 = 0; is_w3 < 2; ++is_w3) {
            for (int b = 0; b < nb_inter; ++b) {
                WorkItem wi;
                wi.lw = &lw;
                wi.expert_idx = ei;
                wi.expert_id = e;
                wi.M = M;
                wi.H = H;
                wi.inter = inter;
                wi.block_start = b;
                wi.block_end = b + 1;
                wi.is_w3 = (is_w3 != 0);
                wi.x_rot_w1 = sc.x_rot_w1.data();
                wi.x_rot_w3 = sc.x_rot_w3.data();
                wi.gate_f32 = sc.gate_f32.data();
                wi.up_f32   = sc.up_f32.data();
                items_.push_back(wi);
            }
        }
    }

    auto dispatch_and_wait = [&](int phase) {
        if (items_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_phase_ = phase;
            next_idx_.store(0, std::memory_order_relaxed);
            workers_left_.store(n_threads_, std::memory_order_relaxed);
            ++epoch_;
        }
        cv_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&] { return workers_left_.load(std::memory_order_acquire) == 0; });
    };

    dispatch_and_wait(1);

    // 2. Clamp SwiGLU + prepare w2 rotated intermediates, then build Phase 2 blocks
    items_.clear();
    const int nb_h = H >> 7; // 5120 / 128 = 40
    for (int ei = 0; ei < n_exp; ++ei) {
        const int e = cold_experts[ei];
        const int M = static_cast<int>(exp_rows[e].size());
        if (M <= 0 || M > 8) continue;
        auto& sc = exp_scratch_[ei];
        Exl3Linear w1, w3, w2;
        lw.expert_layout.build_views(lw.expert_host_ptrs[e], w1, w3, w2);
        for (int m = 0; m < M; ++m) {
            float* gm = sc.gate_f32.data() + static_cast<size_t>(m) * inter;
            const float* um = sc.up_f32.data() + static_cast<size_t>(m) * inter;
            float* ir = sc.inter_rot.data() + static_cast<size_t>(m) * inter;
            for (int i = 0; i < inter; ++i) {
                const float g = std::min(gm[i], swiglu_limit);
                const float u = std::max(-swiglu_limit, std::min(swiglu_limit, um[i]));
                const float s = g / (1.0f + std::exp(-g));
                gm[i] = s * u;
            }
            prepare_input_wht128(gm, w2.suh, inter, ir);
        }
        for (int b = 0; b < nb_h; b += 2) {
            WorkItem wi;
            wi.lw = &lw;
            wi.expert_idx = ei;
            wi.expert_id = e;
            wi.M = M;
            wi.H = H;
            wi.inter = inter;
            wi.block_start = b;
            wi.block_end = std::min(nb_h, b + 2);
            wi.inter_rot = sc.inter_rot.data();
            wi.y_exp = sc.y_exp.data();
            items_.push_back(wi);
        }
    }

    dispatch_and_wait(2);

    // 3. Weighted accumulate into y_out_f32[T, H]
    for (int ei = 0; ei < n_exp; ++ei) {
        const int e = cold_experts[ei];
        const int M = static_cast<int>(exp_rows[e].size());
        if (M <= 0 || M > 8) continue;
        const auto& sc = exp_scratch_[ei];
        for (int m = 0; m < M; ++m) {
            const float wt = exp_wts[e][m];
            const float* src = sc.y_exp.data() + static_cast<size_t>(m) * H;
            float* dst = y_out_f32 + static_cast<size_t>(exp_rows[e][m]) * H;
            for (int i = 0; i < H; ++i) dst[i] += wt * src[i];
        }
    }
    (void)T;
}

} // namespace dsv41
} // namespace hf
