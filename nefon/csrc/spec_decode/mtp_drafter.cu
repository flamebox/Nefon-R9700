#include "kernel_contract.cuh"
#include "arena_allocator.cuh"
#include "host_hugepage_dma.cuh"
#include "mtp_nanospec.cuh"
#include "sampler_248k.cuh"
#include "exl3_sm86/mcg_codebook.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

namespace hf {

namespace {

static inline bool mtp_fused_norm_wht_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_HIP_MTP_FUSED_NORM_WHT");
        if (s && *s) return std::atoi(s) != 0;
#if defined(__HIP_PLATFORM_AMD__)
        return true;
#else
        return false;
#endif
    }();
    return enabled;
}

// Flat RMSNorm over all HC_FLAT_DIM = 8192 elements per token with pre_fc_norm_hidden (+1.0) -> [M, 8192] FP16.
// Qwen4ExpMTPInputLayer normalizes the flattened 4-stream stack with a single 8192-element RMS (not per-stream 2048).
__global__ __launch_bounds__(256)
void mtp_norm_hidden_flat_kernel(
    const float* __restrict__ streams_f32, // [M, 8192]
    const float* __restrict__ norm_w_p1,   // [8192]
    half* __restrict__ out_f16,            // [M, 8192]
    const half* __restrict__ out_suh       // [2048] FP16 or nullptr (fused suh*WHT128)
) {
    constexpr int HD = ModelConfig::HC_FLAT_DIM; // 8192
    constexpr int D  = ModelConfig::HIDDEN_SIZE; // 2048
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 -> 32 elems/thread (4 float4s x 2)
    const float* row_in = streams_f32 + static_cast<size_t>(m) * HD;
    half* row_out       = out_f16     + static_cast<size_t>(m) * HD;

    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d0 = (k * 256 + tid) * 8;
        float4 v0 = *reinterpret_cast<const float4*>(row_in + d0);
        float4 v1 = *reinterpret_cast<const float4*>(row_in + d0 + 4);
        sq += v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
            + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                  + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        s_red[0] = rsqrtf(tot / float(HD) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();
    const float inv = s_red[0];

    if (out_suh == nullptr) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int d0 = (k * 256 + tid) * 8;
            float4 v0 = *reinterpret_cast<const float4*>(row_in + d0);
            float4 v1 = *reinterpret_cast<const float4*>(row_in + d0 + 4);
            float4 w0 = *reinterpret_cast<const float4*>(norm_w_p1 + d0);
            float4 w1 = *reinterpret_cast<const float4*>(norm_w_p1 + d0 + 4);
            half2 h0 = __floats2half2_rn(v0.x * inv * w0.x, v0.y * inv * w0.y);
            half2 h1 = __floats2half2_rn(v0.z * inv * w0.z, v0.w * inv * w0.w);
            half2 h2 = __floats2half2_rn(v1.x * inv * w1.x, v1.y * inv * w1.y);
            half2 h3 = __floats2half2_rn(v1.z * inv * w1.z, v1.w * inv * w1.w);
            uint4 ov;
            ov.x = *reinterpret_cast<const uint32_t*>(&h0);
            ov.y = *reinterpret_cast<const uint32_t*>(&h1);
            ov.z = *reinterpret_cast<const uint32_t*>(&h2);
            ov.w = *reinterpret_cast<const uint32_t*>(&h3);
            *reinterpret_cast<uint4*>(row_out + d0) = ov;
        }
        return;
    }

    // Fused suh * WHT-128: same bit-exact path as norm half -> __hmul2(suh) -> wht128_warp_f32.
    const int warp = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int b   = warp + pass * 8; // 0..63 = 4 rows x 16 blocks of 128
        const int k   = b >> 4;          // 0..3
        const int kb  = b & 15;          // 0..15
        const int col = (kb << 7) + (lane << 2);
        const int d0  = k * D + col;
        float4 a = *reinterpret_cast<const float4*>(row_in + d0);
        float4 w = *reinterpret_cast<const float4*>(norm_w_p1 + d0);
        half2 y01 = __floats2half2_rn(a.x * inv * w.x, a.y * inv * w.y);
        half2 y23 = __floats2half2_rn(a.z * inv * w.z, a.w * inv * w.w);
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(out_suh + col));
        const half2 p01 = __hmul2(y01, *reinterpret_cast<const half2*>(&sv.x));
        const half2 p23 = __hmul2(y23, *reinterpret_cast<const half2*>(&sv.y));
        float v0 = __low2float(p01), v1 = __high2float(p01);
        float v2 = __low2float(p23), v3 = __high2float(p23);
        wht128_warp_f32(v0, v1, v2, v3, lane);
        uint2 ov;
        half2 o0 = __floats2half2_rn(v0, v1);
        half2 o1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(row_out + d0) = ov;
    }
}

// RMSNorm [M, 2048] BF16 embedding with pre_fc_norm_embed (+1.0) -> [M, 2048] FP16
__global__ __launch_bounds__(256)
void mtp_norm_embed_kernel(
    const __nv_bfloat16* __restrict__ emb_bf16, // [M, 2048]
    const float* __restrict__ norm_w_p1,        // [2048]
    half* __restrict__ out_f16,                 // [M, 2048]
    const half* __restrict__ out_suh            // [2048] FP16 or nullptr (fused suh*WHT128)
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = tid * 8;
    const __nv_bfloat16* row_in = emb_bf16 + static_cast<size_t>(m) * D;
    half* row_out               = out_f16  + static_cast<size_t>(m) * D;
    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __bfloat162float(row_in[d0 + i]);
        sq += v[i] * v[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                  + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();
    const float inv = s_red[0];
    if (out_suh == nullptr) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            row_out[d0 + i] = __float2half(v[i] * inv * norm_w_p1[d0 + i]);
        }
        return;
    }
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int kb = warp + pass * 8; // 0..15
        const int col = (kb << 7) + (lane << 2);
        const __nv_bfloat16* p = row_in + col;
        float4 a = make_float4(__bfloat162float(p[0]), __bfloat162float(p[1]),
                               __bfloat162float(p[2]), __bfloat162float(p[3]));
        float4 w = *reinterpret_cast<const float4*>(norm_w_p1 + col);
        half2 y01 = __floats2half2_rn(a.x * inv * w.x, a.y * inv * w.y);
        half2 y23 = __floats2half2_rn(a.z * inv * w.z, a.w * inv * w.w);
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(out_suh + col));
        const half2 p01 = __hmul2(y01, *reinterpret_cast<const half2*>(&sv.x));
        const half2 p23 = __hmul2(y23, *reinterpret_cast<const half2*>(&sv.y));
        float v0 = __low2float(p01), v1 = __high2float(p01);
        float v2 = __low2float(p23), v3 = __high2float(p23);
        wht128_warp_f32(v0, v1, v2, v3, lane);
        uint2 ov;
        half2 o0 = __floats2half2_rn(v0, v1);
        half2 o1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(row_out + col) = ov;
    }
}


// Combine streams[m, s, d] = fc_hidden_out[m, s, d] + fc_embed_out[m, d] -> [M, 4, 2048] FP32
__global__ __launch_bounds__(256)
void mtp_combine_streams_kernel(
    const float* __restrict__ h_f32, // [M, 4, 2048]
    const float* __restrict__ e_f32, // [M, 2048]
    float* __restrict__ streams_out, // [M, 4, 2048]
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    constexpr int HD = ModelConfig::HC_FLAT_DIM;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * HD) return;
    const size_t m = idx / HD;
    const size_t d = idx & (D - 1);
    streams_out[idx] = h_f32[idx] + e_f32[m * D + d];
}

// Device-side BF16 embed gather from a device-accessible (mapped pinned host) table.
// Reads the token id from device state -> zero host sync for the captured draft loop.
__global__ __launch_bounds__(256)
void mtp_gather_embed_bf16_kernel(
    const __nv_bfloat16* __restrict__ table,
    const int64_t* __restrict__ d_tok,
    __nv_bfloat16* __restrict__ out
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048 bf16 = 4096 B = 256 x 16 B
    const int tid = threadIdx.x;
    int64_t tok = *d_tok;
    if (tok < 0 || tok >= ModelConfig::VOCAB_SIZE) tok = ModelConfig::PLE_EOS_TOKEN_ID;
    const uint4* src = reinterpret_cast<const uint4*>(table + static_cast<size_t>(tok) * D);
    reinterpret_cast<uint4*>(out)[tid] = src[tid];
}

// Record the freshly sampled draft token into d_seq[step + 1], keep it as the next step's input
// token, and advance the drafter KV position + step index (device-side, graph-safe).
// Layout: d_seq[0] = pending token (host-written), d_seq[1..draft_k] = draft tokens.
__global__ __launch_bounds__(32)
void mtp_record_advance_kernel(int64_t* __restrict__ d_seq, MtpDraftState* __restrict__ st) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int32_t s = st->step;
    d_seq[1 + s] = st->tok;
    st->step = s + 1;
    st->pos += 1;
}

// GPU-side verify packet preparation: computes ngram hashes and gathers BF16 embed rows +
// 16 EXL3 ngram rows per token directly from the device-accessible pinned host tables.
__global__ __launch_bounds__(512)
void verify_prepare_packet_kernel(
    const int64_t* __restrict__ d_tokens,
    int M,
    const VerifyHdr* __restrict__ hdr,
    const __nv_bfloat16* __restrict__ embed_table,
    const int16_t* __restrict__ ngram_table,
    const NgramMeta* __restrict__ meta,
    __nv_bfloat16* __restrict__ embed_out,
    int16_t* __restrict__ ngram_rows_out,
    int32_t* __restrict__ out_past_len,
    int32_t* __restrict__ out_branch_b
) {
    constexpr int D    = ModelConfig::HIDDEN_SIZE;
    constexpr int H    = ModelConfig::PLE_NUM_HEADS;        // 16
    constexpr int HPN  = ModelConfig::PLE_HEADS_PER_NGRAM;  // 8
    constexpr int NGRAM= ModelConfig::PLE_NGRAM_SIZE;       // 3
    constexpr int RW   = ModelConfig::PLE_ROW_WORDS;        // 33
    constexpr int64_t EOS = ModelConfig::PLE_EOS_TOKEN_ID;
    const int tid = threadIdx.x;

    if (tid == 0) {
        *out_past_len = hdr->past_len;
        *out_branch_b = hdr->branch_b;
    }

    __shared__ int64_t s_uid[DualSlotRecurrentState::MAX_VERIFY_TOK * H];
    const int n_rows = M * H;
    if (tid < n_rows) {
        const int slot = tid / H;
        const int h    = tid - slot * H;
        auto hist_at = [&](int idx) -> int64_t {
            if (idx == 0) return hdr->ple_last0;
            if (idx == 1) return hdr->ple_last1;
            return d_tokens[idx - 2];
        };
        const int p = 2 + slot;
        int prev_eos = -1;
        const int scan_lo = (p - (NGRAM - 1) > 0) ? (p - (NGRAM - 1)) : 0;
        for (int q = p - 1; q >= scan_lo; --q) {
            if (hist_at(q) == EOS) { prev_eos = q; break; }
        }
        const int seg_start = prev_eos + 1;
        uint64_t mixed = static_cast<uint64_t>(hist_at(p)) * meta->mult[0];
        int64_t uid = 0;
        for (int s = 1; s < NGRAM; ++s) {
            const int idx = p - s;
            const int64_t src = (idx >= seg_start && idx >= 0) ? hist_at(idx) : EOS;
            mixed ^= static_cast<uint64_t>(src) * meta->mult[s];
            const int lo = (s - 1) * HPN;
            if (h >= lo && h < lo + HPN) {
                int64_t m = static_cast<int64_t>(mixed) % meta->vocab[h];
                if (m < 0) m += meta->vocab[h];
                uid = m + meta->offset[h];
            }
        }
        s_uid[tid] = uid;
    }
    __syncthreads();

    // Copy BF16 embed rows (4096 B each = 256 x 16 B).
    constexpr int VECS_PER_ROW = D / 8;
    for (int idx = tid; idx < M * VECS_PER_ROW; idx += blockDim.x) {
        const int m = idx / VECS_PER_ROW;
        const int c = idx - m * VECS_PER_ROW;
        int64_t tok = d_tokens[m];
        if (tok < 0 || tok >= ModelConfig::VOCAB_SIZE) tok = EOS;
        const uint4* src = reinterpret_cast<const uint4*>(embed_table + static_cast<size_t>(tok) * D);
        reinterpret_cast<uint4*>(embed_out)[static_cast<size_t>(m) * VECS_PER_ROW + c] = src[c];
    }

    // Copy ngram rows (66 B each = 33 int16 words) by hash row id.
    const int n_words = n_rows * RW;
    for (int w = tid; w < n_words; w += blockDim.x) {
        const int row = w / RW;
        const int word = w - row * RW;
        const int64_t uid = s_uid[row];
        ngram_rows_out[w] = ngram_table[static_cast<size_t>(uid) * RW + word];
    }
}

// Drafter-only 4-bit lm_head GEMV (M=1): row-major group-64 symmetric int4 packed weights +
// fp16 scales against pre-rotated hidden vector x_rot (WHT128(suh * hidden)).
__global__ __launch_bounds__(256)
void draft_lm_head_int4_m1_kernel(
    const half* __restrict__ x_rot,
    const uint8_t* __restrict__ qweight,
    const half* __restrict__ scales,
    float* __restrict__ out_logits,
    int N
) {
    constexpr int K = ModelConfig::HIDDEN_SIZE; // 2048
    constexpr int GS = 64;
    constexpr int GROUPS = K / GS;              // 32
    constexpr int ROWS_PER_WARP = 16;
    const int lane = threadIdx.x & 31;
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int row0 = gw * ROWS_PER_WARP;
    if (row0 >= N) return;

    // Preload lane's 8 chunks of 8 halfs (8 uint4) once, reused across all rows of this warp.
    uint4 xv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        xv[i] = __ldg(reinterpret_cast<const uint4*>(x_rot + i * 256 + lane * 8));
    }
    auto dot_pair = [](uint32_t byte, uint32_t xpair, float acc) -> float {
        const int a0 = static_cast<int>(byte << 28) >> 28;
        const int a1 = static_cast<int>(byte << 24) >> 28;
#if defined(__HIP_PLATFORM_AMD__)
        using h2_t = _Float16 __attribute__((ext_vector_type(2)));
        const h2_t wv = {static_cast<_Float16>(a0), static_cast<_Float16>(a1)};
        return __builtin_amdgcn_fdot2(wv, *reinterpret_cast<const h2_t*>(&xpair), acc, false);
#else
        const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xpair));
        return fmaf(static_cast<float>(a0), xf.x, fmaf(static_cast<float>(a1), xf.y, acc));
#endif
    };

    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
        const int n = row0 + rr;
        if (n >= N) break;
        const uint32_t* wrow = reinterpret_cast<const uint32_t*>(
            qweight + static_cast<size_t>(n) * (K / 2));
        const half* srow = scales + static_cast<size_t>(n) * GROUPS;
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t w = __ldg(wrow + i * 32 + lane);
            const float gsc = __half2float(__ldg(srow + i * 4 + (lane >> 3)));
            const uint4 xq = xv[i];
            float d = 0.0f;
            d = dot_pair( w        & 0xFFu, xq.x, d);
            d = dot_pair((w >> 8)  & 0xFFu, xq.y, d);
            d = dot_pair((w >> 16) & 0xFFu, xq.z, d);
            d = dot_pair((w >> 24) & 0xFFu, xq.w, d);
            acc = fmaf(d, gsc, acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) out_logits[n] = acc;
    }
}

} // namespace

// Allocate a compact 1-layer QSA KV cache for the temporary M2 MTP drafter (16,384 tokens = ~18 MiB)
void init_mtp_kv_cache(QsaPagedKvCache& mtp_kv, StaticGpuArena& arena, int max_tokens) {
    const int pages = (max_tokens + QsaPagedKvCache::PAGE_SIZE - 1) / QsaPagedKvCache::PAGE_SIZE;
    mtp_kv.num_pages = pages;
    mtp_kv.max_tokens = pages * QsaPagedKvCache::PAGE_SIZE;
    mtp_kv.seq_len = 0;

    // 1 single QSA layer (qsa_ord = 0)
    const size_t kv_elem  = static_cast<size_t>(mtp_kv.max_tokens) * 2 * 256;
    const size_t sc_elem  = static_cast<size_t>(mtp_kv.max_tokens) * 2 * 8;
    const size_t idx_elem = static_cast<size_t>(pages) * QsaPagedKvCache::BLOCKS_PAGE * 128;

    mtp_kv.k_int8         = arena.alloc_typed<int8_t>(kv_elem, "mtp_kv_k");
    mtp_kv.v_int8         = arena.alloc_typed<int8_t>(kv_elem, "mtp_kv_v");
    mtp_kv.k_scale        = arena.alloc_typed<half>(sc_elem, "mtp_kv_ks");
    mtp_kv.v_scale        = arena.alloc_typed<half>(sc_elem, "mtp_kv_vs");
    mtp_kv.idx_pool       = arena.alloc_typed<half>(idx_elem, "mtp_kv_idx");
    mtp_kv.idx_raw        = arena.alloc_typed<half>(4 * 128, "mtp_kv_raw");
    mtp_kv.idx_raw_saved  = arena.alloc_typed<half>(4 * 128, "mtp_kv_raw_sav");
    mtp_kv.idx_raw_replay = arena.alloc_typed<half>(DualSlotRecurrentState::MAX_VERIFY_TOK * 128, "mtp_kv_raw_rep");

    // Windowed-MTP sliding sink+ring inside the same persistent allocation.
    // NEFON_MTP_RING=0 restores the strict linear baseline with no wrapping.
    bool ring_on = true;
    if (const char* s = std::getenv("NEFON_MTP_RING")) {
        if (*s) ring_on = (std::atoi(s) != 0);
    }
    mtp_kv.ring_wrapped_flag = 0;
    mtp_kv.slot_logical_pos = nullptr;
    if (ring_on && mtp_kv.max_tokens > 0) {
        int sink = 128;
        if (const char* s = std::getenv("NEFON_MTP_SINK")) {
            if (*s) sink = std::atoi(s);
        }
        const int max_sink = mtp_kv.max_tokens / 4;
        sink = std::max(0, std::min(sink, max_sink));
        sink = (sink / 4) * 4; // keep QSA 4-token block alignment: phys_slot % 4 == logical_pos % 4
        if (sink >= mtp_kv.max_tokens) sink = 0; // fallback cleanly to no-sink modulo max_tokens
        int ring_len = mtp_kv.max_tokens - sink;
        if (ring_len <= 0) { sink = 0; ring_len = mtp_kv.max_tokens; }
        mtp_kv.ring_sink = sink;
        mtp_kv.ring_len = ring_len;
        mtp_kv.slot_logical_pos = arena.alloc_typed<int32_t>(mtp_kv.max_tokens, "mtp_kv_slot_pos");
        HF_CUDA_CHECK(cudaMemset(mtp_kv.slot_logical_pos, 0xFF,
                                 static_cast<size_t>(mtp_kv.max_tokens) * sizeof(int32_t)));
    } else {
        mtp_kv.ring_sink = -1;
        mtp_kv.ring_len = 0;
    }
}

// Run 1 autoregressive MTP draft step:
//   Input: `d_in_streams` [4, 2048] FP32 + `token_id` (embedded via HugePage host table)
//   Output: `d_out_streams` [4, 2048] FP32 (for chaining next draft step) + `d_out_logits` [248320] FP32
void launch_mtp_single_step(
    const float* d_in_streams,
    int64_t token_id,
    int mtp_pos,
    const Qwen4ModelWeights& weights,
    const HostHugePageDma& host_dma,
    QsaPagedKvCache& mtp_kv,
    float* d_out_streams,
    float* d_out_logits,
    void* scratch,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int32_t* d_out_tok_i32
) {
    if (!weights.mtp.loaded || mtp_pos < 0) return;
    if (!mtp_kv.ring_enabled() && mtp_pos >= mtp_kv.max_tokens) return;
    ScratchBumpAllocator sb(scratch, 64ULL << 20);
    auto* d_emb_bf16  = sb.alloc_typed<__nv_bfloat16>(ModelConfig::HIDDEN_SIZE);
    auto* d_norm_h    = sb.alloc_typed<half>(ModelConfig::HC_FLAT_DIM);
    auto* d_norm_e    = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    auto* d_fc_h      = sb.alloc_typed<float>(ModelConfig::HC_FLAT_DIM);
    auto* d_fc_e      = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
    auto* d_mixed     = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    auto* d_sub_y     = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
    auto* d_post_a    = sb.alloc_typed<float>(ModelConfig::HC_MULT);
    auto* d_post_b    = sb.alloc_typed<float>(ModelConfig::HC_MULT);
    auto* d_lm_xrot   = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    void* work        = sb.alloc(32ULL << 20);

    // 1. Copy 4 KB BF16 token embedding from 2MB HugePages host DRAM -> GPU
    const int64_t tid_clamped = std::max<int64_t>(0, std::min<int64_t>(token_id, ModelConfig::VOCAB_SIZE - 1));
    const __nv_bfloat16* emb_table = host_dma.embed_table_ptr();
    if (emb_table != nullptr) {
        const __nv_bfloat16* h_emb = emb_table + static_cast<size_t>(tid_clamped) * ModelConfig::HIDDEN_SIZE;
        HF_CUDA_CHECK(cudaMemcpyAsync(d_emb_bf16, h_emb, ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16),
                                      cudaMemcpyHostToDevice, stream));
    } else {
        HF_CUDA_CHECK(cudaMemsetAsync(d_emb_bf16, 0, ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16), stream));
    }
    // 2. Qwen4ExpMTPInputLayer: fc_hidden(rmsnorm_flat(streams)) + fc_embedding(rmsnorm(embed))
    const bool fused_nw = mtp_fused_norm_wht_enabled();
    mtp_norm_hidden_flat_kernel<<<1, 256, 0, stream>>>(
        d_in_streams, weights.mtp.pre_fc_norm_hidden_p1, d_norm_h,
        fused_nw ? weights.mtp.fc_hidden.suh : nullptr);
    mtp_norm_embed_kernel<<<1, 256, 0, stream>>>(
        d_emb_bf16, weights.mtp.pre_fc_norm_embed_p1, d_norm_e,
        fused_nw ? weights.mtp.fc_embedding.suh : nullptr);

    if (fused_nw) {
        launch_exl3_linear_prerotated(d_norm_h, work, weights.mtp.fc_hidden,    d_fc_h, nullptr, 4, stream);
        launch_exl3_linear_prerotated(d_norm_e, work, weights.mtp.fc_embedding, d_fc_e, nullptr, 1, stream);
    } else {
        launch_exl3_linear(d_norm_h, work, weights.mtp.fc_hidden,    d_fc_h, nullptr, 4, stream);
        launch_exl3_linear(d_norm_e, work, weights.mtp.fc_embedding, d_fc_e, nullptr, 1, stream);
    }
    mtp_combine_streams_kernel<<<(ModelConfig::HC_FLAT_DIM + 255) / 256, 256, 0, stream>>>(
        d_fc_h, d_fc_e, d_out_streams, 1);

    // 3. Single Qwen4 QSA + MoE decoder block (`mtp.layers.0`)
    const auto& l0 = weights.mtp.layer0;
    launch_gated_residual_mix(
        d_out_streams, l0.attn_hc, nullptr, nullptr, d_mixed, d_post_a, work, cublas, 1, stream);
    launch_qsa_forward(
        d_mixed, l0.qsa, /*qsa_ord=*/0, mtp_kv, mtp_pos, d_sub_y, work, 1, stream);
    launch_gated_residual_mix(
        d_out_streams, l0.mlp_hc, d_sub_y, d_post_a, d_mixed, d_post_b, work, cublas, 1, stream);
    launch_moe_forward(d_mixed, l0.moe, d_sub_y, work, 1, stream);
    launch_gated_residual_apply(d_out_streams, d_sub_y, d_post_b, 1, stream);

    // 4. Collapse streams via mtp.final_mixer -> NanoSpec sub-vocab INT8 argmax,
    //    else 4-bit draft lm_head copy (when built), else exact shared 6-bpw lm_head.
    launch_gated_residual_mix(
        d_out_streams, weights.mtp.final_mixer, nullptr, nullptr, d_mixed, nullptr, work, cublas, 1, stream);
    if (d_out_tok_i32 != nullptr && weights.mtp_nanospec.valid()) {
        launch_mtp_nanospec_argmax(
            d_mixed, weights.lm_head, weights.mtp_nanospec,
            d_out_tok_i32, reinterpret_cast<float*>(work), stream);
    } else if (weights.draft_lm_head_packed != nullptr && weights.draft_lm_head_scales != nullptr) {
        launch_wht128_in_f16(d_mixed, weights.lm_head.suh, d_lm_xrot, 1, ModelConfig::HIDDEN_SIZE, stream);
        launch_draft_lm_head_int4_m1(d_lm_xrot, weights.draft_lm_head_packed, weights.draft_lm_head_scales,
                                     ModelConfig::HIDDEN_SIZE, weights.lm_head.out_features, d_out_logits, stream);
    } else if (d_out_logits != nullptr) {
        launch_exl3_linear(d_mixed, work, weights.lm_head, d_out_logits, nullptr, 1, stream);
    }

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Launcher for the GPU-side verify packet fill (embed + ngram rows).
void launch_verify_prepare_packet(
    const int64_t* d_tokens,
    int M,
    const VerifyHdr* d_hdr,
    const __nv_bfloat16* embed_table_dev,
    const int16_t* ngram_table_dev,
    const NgramMeta* d_meta,
    __nv_bfloat16* embed_out,
    int16_t* ngram_rows_out,
    int32_t* out_past_len,
    int32_t* out_branch_b,
    cudaStream_t stream
) {
    verify_prepare_packet_kernel<<<1, 512, 0, stream>>>(
        d_tokens, M, d_hdr, embed_table_dev, ngram_table_dev, d_meta,
        embed_out, ngram_rows_out, out_past_len, out_branch_b);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_draft_lm_head_int4_m1(
    const half* x_rot,
    const uint8_t* packed,
    const half* scales,
    int K, int N,
    float* out_logits,
    cudaStream_t stream
) {
    if (K != ModelConfig::HIDDEN_SIZE || N <= 0 || packed == nullptr || scales == nullptr) {
        throw std::runtime_error("launch_draft_lm_head_int4_m1: unsupported shape");
    }
    constexpr int ROWS_PER_WARP = 16;
    const int warps = (N + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
    const int blocks = (warps + 7) / 8;
    draft_lm_head_int4_m1_kernel<<<blocks, 256, 0, stream>>>(x_rot, packed, scales, out_logits, N);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Graph-capture-safe MTP single draft step (device token/pos state, in-place streams buffer).
void launch_mtp_single_step_graphed(
    const __nv_bfloat16* embed_table_dev,
    MtpDraftState* d_state,
    int64_t* d_seq_out,
    float* d_streams_work,
    const Qwen4ModelWeights& weights,
    QsaPagedKvCache& mtp_kv,
    float* d_out_logits,
    void* scratch,
    cublasHandle_t cublas,
    bool force_sparse,
    cudaStream_t stream
) {
    if (!weights.mtp.loaded) return;

    ScratchBumpAllocator sb(scratch, 64ULL << 20);
    auto* d_emb_bf16  = sb.alloc_typed<__nv_bfloat16>(ModelConfig::HIDDEN_SIZE);
    auto* d_norm_h    = sb.alloc_typed<half>(ModelConfig::HC_FLAT_DIM);
    auto* d_norm_e    = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    auto* d_fc_h      = sb.alloc_typed<float>(ModelConfig::HC_FLAT_DIM);
    auto* d_fc_e      = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
    auto* d_mixed     = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    auto* d_sub_y     = sb.alloc_typed<float>(ModelConfig::HIDDEN_SIZE);
    auto* d_post_a    = sb.alloc_typed<float>(ModelConfig::HC_MULT);
    auto* d_post_b    = sb.alloc_typed<float>(ModelConfig::HC_MULT);
    auto* d_lm_xrot   = sb.alloc_typed<half>(ModelConfig::HIDDEN_SIZE);
    void* work        = sb.alloc(32ULL << 20);

    // 1. Device-side BF16 embed gather from mapped pinned table (reads d_state->tok)
    mtp_gather_embed_bf16_kernel<<<1, 256, 0, stream>>>(embed_table_dev, &d_state->tok, d_emb_bf16);

    // 2. Qwen4ExpMTPInputLayer: fc_hidden(rmsnorm_flat(streams)) + fc_embedding(rmsnorm(embed))
    const bool fused_nw = mtp_fused_norm_wht_enabled();
    mtp_norm_hidden_flat_kernel<<<1, 256, 0, stream>>>(
        d_streams_work, weights.mtp.pre_fc_norm_hidden_p1, d_norm_h,
        fused_nw ? weights.mtp.fc_hidden.suh : nullptr);
    mtp_norm_embed_kernel<<<1, 256, 0, stream>>>(
        d_emb_bf16, weights.mtp.pre_fc_norm_embed_p1, d_norm_e,
        fused_nw ? weights.mtp.fc_embedding.suh : nullptr);

    if (fused_nw) {
        launch_exl3_linear_prerotated(d_norm_h, work, weights.mtp.fc_hidden,    d_fc_h, nullptr, 4, stream);
        launch_exl3_linear_prerotated(d_norm_e, work, weights.mtp.fc_embedding, d_fc_e, nullptr, 1, stream);
    } else {
        launch_exl3_linear(d_norm_h, work, weights.mtp.fc_hidden,    d_fc_h, nullptr, 4, stream);
        launch_exl3_linear(d_norm_e, work, weights.mtp.fc_embedding, d_fc_e, nullptr, 1, stream);
    }
    // In-place combine is safe: norm_hidden already consumed d_streams_work above.
    mtp_combine_streams_kernel<<<(ModelConfig::HC_FLAT_DIM + 255) / 256, 256, 0, stream>>>(
        d_fc_h, d_fc_e, d_streams_work, 1);

    // 3. Single Qwen4 QSA + MoE decoder block (`mtp.layers.0`), position from device state
    const auto& l0 = weights.mtp.layer0;
    launch_gated_residual_mix(
        d_streams_work, l0.attn_hc, nullptr, nullptr, d_mixed, d_post_a, work, cublas, 1, stream);
    launch_qsa_forward(
        d_mixed, l0.qsa, /*qsa_ord=*/0, mtp_kv, /*past_len=*/0, d_sub_y, work, 1, stream,
        /*d_past_len=*/&d_state->pos, /*force_sparse_graph=*/force_sparse, cublas,
        /*speculative_verify=*/false);
    launch_gated_residual_mix(
        d_streams_work, l0.mlp_hc, d_sub_y, d_post_a, d_mixed, d_post_b, work, cublas, 1, stream);
    launch_moe_forward(d_mixed, l0.moe, d_sub_y, work, 1, stream);
    launch_gated_residual_apply(d_streams_work, d_sub_y, d_post_b, 1, stream);

    // 4. Collapse streams -> shared lm_head (4-bit draft copy when built) -> greedy sample into device state
    launch_gated_residual_mix(
        d_streams_work, weights.mtp.final_mixer, nullptr, nullptr, d_mixed, nullptr, work, cublas, 1, stream);
    if (weights.draft_lm_head_packed != nullptr && weights.draft_lm_head_scales != nullptr) {
        launch_wht128_in_f16(d_mixed, weights.lm_head.suh, d_lm_xrot, 1, ModelConfig::HIDDEN_SIZE, stream);
        launch_draft_lm_head_int4_m1(d_lm_xrot, weights.draft_lm_head_packed, weights.draft_lm_head_scales,
                                     ModelConfig::HIDDEN_SIZE, weights.lm_head.out_features, d_out_logits, stream);
    } else {
        launch_exl3_linear(d_mixed, work, weights.lm_head, d_out_logits, nullptr, 1, stream);
    }
    SamplingParams draft_greedy{};
    draft_greedy.temperature = 0.0f;
    launch_sample_single_248k(d_out_logits, draft_greedy, /*step_counter=*/0,
                              work, &d_state->tok, stream);
    mtp_record_advance_kernel<<<1, 32, 0, stream>>>(d_seq_out, d_state);


    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Prefill / refresh MTP QSA KV cache for M positions [mtp_pos .. mtp_pos + M - 1]
// using exact backbone streams `d_in_streams[M, 8192]` and next-token IDs `tokens_next[M]`.
// Only runs up through mtp.layers.0.self_attn (skips MoE + final_mixer + lm_head).
void launch_mtp_prefill_chunk(
    const float* d_in_streams,
    const int64_t* tokens_next,
    int M,
    int mtp_pos,
    const Qwen4ModelWeights& weights,
    const HostHugePageDma& host_dma,
    QsaPagedKvCache& mtp_kv,
    void* scratch,
    cublasHandle_t cublas,
    cudaStream_t stream
) {
    if (!weights.mtp.loaded || M <= 0 || mtp_pos < 0) return;
    if (!mtp_kv.ring_enabled()) {
        if (mtp_pos >= mtp_kv.max_tokens) return;
        M = std::min(M, mtp_kv.max_tokens - mtp_pos);
    }
    if (M <= 0) return;

    constexpr int MAX_SUB = 128;
    std::vector<__nv_bfloat16> h_emb_buf(static_cast<size_t>(std::min(M, MAX_SUB)) * ModelConfig::HIDDEN_SIZE);

    int off = 0;
    while (off < M) {
        const int sub = std::min(M - off, MAX_SUB);
        ScratchBumpAllocator sb(scratch, 256ULL << 20);
        auto* d_emb_bf16 = sb.alloc_typed<__nv_bfloat16>(static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE);
        auto* d_norm_h   = sb.alloc_typed<half>(static_cast<size_t>(sub) * ModelConfig::HC_FLAT_DIM);
        auto* d_norm_e   = sb.alloc_typed<half>(static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE);
        auto* d_fc_h     = sb.alloc_typed<float>(static_cast<size_t>(sub) * ModelConfig::HC_FLAT_DIM);
        auto* d_fc_e     = sb.alloc_typed<float>(static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE);
        auto* d_streams  = sb.alloc_typed<float>(static_cast<size_t>(sub) * ModelConfig::HC_FLAT_DIM);
        auto* d_mixed    = sb.alloc_typed<half>(static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE);
        auto* d_sub_y    = sb.alloc_typed<float>(static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE);
        auto* d_post_a   = sb.alloc_typed<float>(static_cast<size_t>(sub) * ModelConfig::HC_MULT);
        void* work       = sb.alloc(160ULL << 20);

        const __nv_bfloat16* emb_table = host_dma.embed_table_ptr();
        if (emb_table != nullptr) {
            for (int i = 0; i < sub; ++i) {
                const int64_t tid = std::max<int64_t>(0, std::min<int64_t>(tokens_next[off + i], ModelConfig::VOCAB_SIZE - 1));
                std::memcpy(h_emb_buf.data() + static_cast<size_t>(i) * ModelConfig::HIDDEN_SIZE,
                            emb_table + static_cast<size_t>(tid) * ModelConfig::HIDDEN_SIZE,
                            ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
            }
        } else {
            std::memset(h_emb_buf.data(), 0,
                        static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_emb_bf16, h_emb_buf.data(),
                                      static_cast<size_t>(sub) * ModelConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16),
                                      cudaMemcpyHostToDevice, stream));

        const float* cur_in = d_in_streams + static_cast<size_t>(off) * ModelConfig::HC_FLAT_DIM;
        const bool fused_nw = mtp_fused_norm_wht_enabled();
        mtp_norm_hidden_flat_kernel<<<sub, 256, 0, stream>>>(
            cur_in, weights.mtp.pre_fc_norm_hidden_p1, d_norm_h,
            fused_nw ? weights.mtp.fc_hidden.suh : nullptr);
        mtp_norm_embed_kernel<<<sub, 256, 0, stream>>>(
            d_emb_bf16, weights.mtp.pre_fc_norm_embed_p1, d_norm_e,
            fused_nw ? weights.mtp.fc_embedding.suh : nullptr);

        if (fused_nw) {
            launch_exl3_linear_prerotated(d_norm_h, work, weights.mtp.fc_hidden,    d_fc_h, nullptr, sub * ModelConfig::HC_MULT, stream);
            launch_exl3_linear_prerotated(d_norm_e, work, weights.mtp.fc_embedding, d_fc_e, nullptr, sub, stream);
        } else {
            launch_exl3_linear(d_norm_h, work, weights.mtp.fc_hidden,    d_fc_h, nullptr, sub * ModelConfig::HC_MULT, stream);
            launch_exl3_linear(d_norm_e, work, weights.mtp.fc_embedding, d_fc_e, nullptr, sub, stream);
        }
        const size_t total_hd = static_cast<size_t>(sub) * ModelConfig::HC_FLAT_DIM;
        mtp_combine_streams_kernel<<<(total_hd + 255) / 256, 256, 0, stream>>>(
            d_fc_h, d_fc_e, d_streams, sub);

        const auto& l0 = weights.mtp.layer0;
        launch_gated_residual_mix(
            d_streams, l0.attn_hc, nullptr, nullptr, d_mixed, d_post_a, work, cublas, sub, stream);
        launch_qsa_forward(
            d_mixed, l0.qsa, /*qsa_ord=*/0, mtp_kv, mtp_pos + off, d_sub_y, work, sub, stream,
            /*d_past_len=*/nullptr, /*force_sparse_graph=*/false, cublas);

        // Sync before reusing h_emb_buf on next sub-chunk
        if (off + sub < M) {
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        off += sub;
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Test-only launch wrappers for the MTP input norm kernels (used by the GPU parity test).
void test_launch_mtp_norm_hidden_flat(
    const float* streams_f32,
    const float* norm_w_p1,
    const half* out_suh,
    half* out_f16,
    int M,
    cudaStream_t stream
) {
    mtp_norm_hidden_flat_kernel<<<M, 256, 0, stream>>>(streams_f32, norm_w_p1, out_f16, out_suh);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void test_launch_mtp_norm_embed(
    const __nv_bfloat16* emb_bf16,
    const float* norm_w_p1,
    const half* out_suh,
    half* out_f16,
    int M,
    cudaStream_t stream
) {
    mtp_norm_embed_kernel<<<M, 256, 0, stream>>>(emb_bf16, norm_w_p1, out_f16, out_suh);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace hf
