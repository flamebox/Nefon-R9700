// Unit tests for Wave 3 STATETIER Value-Axis INT8 resting GDN imprints
// (arXiv:2612.07603) and prefix first-diff telemetry helper.
//
// Verifies:
//   1. Value-axis FP32->INT8->FP32 GPU kernel round-trip on outlier-heavy per-V
//      synthetic GDN states, plus zero/subnormal edge cases.
//   2. PrefixRingCache FP32 vs INT8 A/B: ~3.5x+ state slot increase, boundary
//      capture/restore, tail capture/restore, copy_gdn_state parity, non-GDN
//      conv/idx_raw bit-exactness, and FP32 baseline 0.0f exactness.
//   3. L3 disk spill layout-tag isolation between FP32 and INT8 rings.
//   4. compute_first_diff_token_idx edge cases.
//
// Needs a CUDA/HIP device. No model weights. Exit code 0 = all checks passed.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>
#include <unistd.h>
#include <sys/mman.h>

#include "prefix_ring_cache.cuh"
#include "http_server.hpp"
using namespace hf;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what);
    }
}

constexpr int BLOCK = PrefixRingCache::BLOCK_TOKENS;
constexpr int NL = ModelConfig::NUM_QSA_LAYERS;
constexpr int HEADS = QsaPagedKvCache::KV_HEADS;
constexpr int HDIM = QsaPagedKvCache::HEAD_DIM;
constexpr int GRP = QsaPagedKvCache::GROUPS_HEAD;
constexpr int IDXD = QsaPagedKvCache::IDX_DIM;
constexpr int PAGE = QsaPagedKvCache::PAGE_SIZE;
constexpr int BLK_PG = QsaPagedKvCache::BLOCKS_PAGE;
constexpr size_t GDN_FLOATS = static_cast<size_t>(ModelConfig::NUM_GDN_LAYERS) * DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
constexpr size_t GDN_CONV_HALFS = static_cast<size_t>(ModelConfig::NUM_GDN_LAYERS) * DualSlotRecurrentState::GDN_LAYER_CONV_HALFS;
constexpr size_t PLE_CONV_HALFS = DualSlotRecurrentState::PLE_CONV_HALFS;
constexpr size_t IDX_RAW_HALFS = static_cast<size_t>(ModelConfig::NUM_QSA_LAYERS) * 4 * ModelConfig::QSA_IDX_HEAD_DIM;
constexpr uint8_t POISON = 0xEE;

static_assert(GDN_FLOATS == PrefixRingCache::STATE_GDN_I8_DATA_BYTES, "INT8 GDN payload is 1 byte per FP32 element");
static_assert(GDN_CONV_HALFS * 2 == PrefixRingCache::STATE_GDN_CONV_BYTES, "conv imprint size");
static_assert(PLE_CONV_HALFS * 2 == PrefixRingCache::STATE_PLE_CONV_BYTES, "PLE conv imprint size");
static_assert(IDX_RAW_HALFS * 2 == PrefixRingCache::STATE_IDX_RAW_BYTES, "idx_raw imprint size");

struct SparseRing {
    void* p = nullptr;
    size_t bytes = 0;
    explicit SparseRing(size_t b) : bytes(b) {
        void* q = mmap(nullptr, b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (q != MAP_FAILED) p = q;
    }
    ~SparseRing() { if (p) munmap(p, bytes); }
};

std::vector<int64_t> make_tokens(int n, uint64_t seed) {
    std::vector<int64_t> t(static_cast<size_t>(n));
    uint64_t x = seed * 0x9E3779B97F4A7C15ULL + 0x1234567ULL;
    for (int i = 0; i < n; ++i) {
        x += 0x9E3779B97F4A7C15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        t[static_cast<size_t>(i)] = static_cast<int64_t>(z % 200000);
    }
    return t;
}

Hash128 hash_after(const std::vector<int64_t>& toks, int blocks) {
    Hash128 h{};
    for (int b = 0; b < blocks; ++b) h = blake3_128_chain(h, toks.data() + static_cast<size_t>(b) * BLOCK, BLOCK);
    return h;
}

struct StatePattern {
    int tag = 0;
    std::vector<float> gdn;
    std::vector<uint16_t> conv, ple, idx;
    int64_t ple0 = 0;
    int64_t ple1 = 0;

    void build(int t) {
        tag = t;
        gdn.resize(GDN_FLOATS);
        for (size_t i = 0; i < GDN_FLOATS; ++i) {
            const size_t v = i % 128;
            const size_t k = (i / 128) % 128;
            const float amp = (v & 1) ? 100.0f : 1.0f;
            const int ri = static_cast<int>((i * 37 + static_cast<size_t>(t) * 131) % 1001);
            const float u = (static_cast<float>(ri) / 500.0f) - 1.0f;
            float val = u * amp * 0.5f;
            if ((k % 32) == 0) val = ((ri & 1) ? amp : -amp);
            gdn[i] = val;
        }
        conv.resize(GDN_CONV_HALFS);
        for (size_t i = 0; i < GDN_CONV_HALFS; ++i) {
            const float f = static_cast<float>(static_cast<int>((i * 13 + static_cast<size_t>(t) * 7) % 251) - 125) * 0.03125f;
            conv[i] = __half_as_ushort(__float2half_rn(f));
        }
        ple.resize(PLE_CONV_HALFS);
        for (size_t i = 0; i < PLE_CONV_HALFS; ++i) {
            const float f = static_cast<float>(static_cast<int>((i * 11 + static_cast<size_t>(t) * 5) % 127) - 63) * 0.03125f;
            ple[i] = __half_as_ushort(__float2half_rn(f));
        }
        idx.resize(IDX_RAW_HALFS);
        for (size_t i = 0; i < IDX_RAW_HALFS; ++i) {
            const float f = static_cast<float>(static_cast<int>((i * 5 + static_cast<size_t>(t) * 3) % 97) - 48) * 0.03125f;
            idx[i] = __half_as_ushort(__float2half_rn(f));
        }
        ple0 = 1000 + t;
        ple1 = 2000 + t;
    }
};

struct StateSnapshot {
    std::vector<float> gdn;
    std::vector<uint16_t> conv, ple, idx;
    int64_t ple0 = 0;
    int64_t ple1 = 0;
};

void download_state(const DualSlotRecurrentState& st, const QsaPagedKvCache& kv, StateSnapshot& s) {
    s.gdn.resize(GDN_FLOATS);
    s.conv.resize(GDN_CONV_HALFS);
    s.ple.resize(PLE_CONV_HALFS);
    s.idx.resize(IDX_RAW_HALFS);
    HF_CUDA_CHECK(cudaMemcpy(s.gdn.data(), st.gdn_state[st.committed], PrefixRingCache::STATE_GDN_BYTES, cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(s.conv.data(), st.gdn_conv[st.committed], PrefixRingCache::STATE_GDN_CONV_BYTES, cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(s.ple.data(), st.ple_conv[st.committed], PrefixRingCache::STATE_PLE_CONV_BYTES, cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(s.idx.data(), kv.idx_raw, PrefixRingCache::STATE_IDX_RAW_BYTES, cudaMemcpyDeviceToHost));
    s.ple0 = st.ple_last_ids[0];
    s.ple1 = st.ple_last_ids[1];
}

double gdn_cosine(const std::vector<float>& a, const std::vector<float>& b, double& max_err, bool& finite) {
    double dot = 0.0, n1 = 0.0, n2 = 0.0, me = 0.0;
    finite = true;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        if (!std::isfinite(y)) finite = false;
        const double e = std::fabs(x - y);
        if (e > me) me = e;
        dot += x * y;
        n1 += x * x;
        n2 += y * y;
    }
    max_err = me;
    if (n1 <= 0.0 || n2 <= 0.0) return 0.0;
    return dot / std::sqrt(n1 * n2);
}

bool non_gdn_exact(const StatePattern& want, const StateSnapshot& got) {
    return got.conv == want.conv && got.ple == want.ple && got.idx == want.idx &&
           got.ple0 == want.ple0 && got.ple1 == want.ple1;
}

struct TestGpu {
    DualSlotRecurrentState st{};
    QsaPagedKvCache kv{};
    void* scratch = nullptr;
    cudaStream_t compute = nullptr;
    cudaStream_t dma = nullptr;
    float* gdn = nullptr;
    half* conv = nullptr;
    half* ple = nullptr;
    size_t tiles_bytes = 0;
    size_t sink_bytes = 0;
    size_t tail_bytes = 0;
    size_t idx_elems = 0;

    void init_common(int device) {
        (void)cudaSetDevice(device);
        HF_CUDA_CHECK(cudaMalloc(&gdn, PrefixRingCache::STATE_GDN_BYTES));
        HF_CUDA_CHECK(cudaMalloc(&conv, PrefixRingCache::STATE_GDN_CONV_BYTES));
        HF_CUDA_CHECK(cudaMalloc(&ple, PrefixRingCache::STATE_PLE_CONV_BYTES));
        st = DualSlotRecurrentState{};
        st.gdn_state[0] = gdn;
        st.gdn_conv[0] = conv;
        st.ple_conv[0] = ple;
        st.committed = 0;
        st.working = 1;
        HF_CUDA_CHECK(cudaMalloc(&scratch, 64ULL << 20));
        HF_CUDA_CHECK(cudaStreamCreate(&compute));
        HF_CUDA_CHECK(cudaStreamCreate(&dma));
    }

    void init_off(int device, int num_pages) {
        init_common(device);
        kv = QsaPagedKvCache{};
        kv.kvarn_mode = kvarn::KVarNMode::OFF;
        kv.num_pages = num_pages;
        kv.max_tokens = num_pages * PAGE;
        kv.max_blocks = num_pages * BLK_PG;
        const size_t kv_elems = static_cast<size_t>(NL) * num_pages * PAGE * HEADS * HDIM;
        const size_t sc_elems = static_cast<size_t>(NL) * num_pages * PAGE * HEADS * GRP;
        idx_elems = static_cast<size_t>(NL) * num_pages * BLK_PG * IDXD;
        HF_CUDA_CHECK(cudaMalloc(&kv.k_int8, kv_elems * sizeof(int8_t)));
        HF_CUDA_CHECK(cudaMalloc(&kv.v_int8, kv_elems * sizeof(int8_t)));
        HF_CUDA_CHECK(cudaMalloc(&kv.k_scale, sc_elems * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&kv.v_scale, sc_elems * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&kv.idx_pool, idx_elems * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&kv.idx_raw, IDX_RAW_HALFS * sizeof(half)));
        HF_CUDA_CHECK(cudaMemset(kv.k_int8, 0x31, kv_elems * sizeof(int8_t)));
        HF_CUDA_CHECK(cudaMemset(kv.v_int8, 0x32, kv_elems * sizeof(int8_t)));
        HF_CUDA_CHECK(cudaMemset(kv.k_scale, 0x3C, sc_elems * sizeof(half)));
        HF_CUDA_CHECK(cudaMemset(kv.v_scale, 0x3C, sc_elems * sizeof(half)));
        HF_CUDA_CHECK(cudaMemset(kv.idx_pool, 0x33, idx_elems * sizeof(half)));
        HF_CUDA_CHECK(cudaMemset(kv.idx_raw, 0x34, IDX_RAW_HALFS * sizeof(half)));
        HF_CUDA_CHECK(cudaStreamSynchronize(compute));
    }

    void init_kvarn(int device, int num_pages, kvarn::KVarNMode mode) {
        init_common(device);
        kv = QsaPagedKvCache{};
        kv.kvarn_mode = mode;
        kv.num_pages = num_pages;
        kv.max_tokens = num_pages * PAGE;
        kv.max_blocks = num_pages * BLK_PG;
        const int v_bits = (mode == kvarn::KVarNMode::K4V2) ? 2 : 4;
        const kvarn::KVarNTileLayout tl = kvarn::KVarNTileLayout::make(HDIM, 4, v_bits);
        kv.kvarn_tile_bytes = tl.tile_bytes;
        kv.kvarn_num_tiles = num_pages * 2;
        tiles_bytes = static_cast<size_t>(NL) * kv.kvarn_num_tiles * HEADS * static_cast<size_t>(kv.kvarn_tile_bytes);
        sink_bytes = static_cast<size_t>(NL) * 128ULL * HEADS * HDIM * sizeof(half);
        tail_bytes = static_cast<size_t>(NL) * 256ULL * HEADS * HDIM * sizeof(half);
        idx_elems = static_cast<size_t>(NL) * num_pages * BLK_PG * IDXD;
        HF_CUDA_CHECK(cudaMalloc(&kv.kvarn_tiles, tiles_bytes));
        HF_CUDA_CHECK(cudaMalloc(&kv.k_kvarn_sink, sink_bytes));
        HF_CUDA_CHECK(cudaMalloc(&kv.v_kvarn_sink, sink_bytes));
        HF_CUDA_CHECK(cudaMalloc(&kv.k_kvarn_tail, tail_bytes));
        HF_CUDA_CHECK(cudaMalloc(&kv.v_kvarn_tail, tail_bytes));
        HF_CUDA_CHECK(cudaMalloc(&kv.idx_pool, idx_elems * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&kv.idx_raw, IDX_RAW_HALFS * sizeof(half)));
        HF_CUDA_CHECK(cudaMemset(kv.kvarn_tiles, 0x21, tiles_bytes));
        HF_CUDA_CHECK(cudaMemset(kv.k_kvarn_sink, 0x22, sink_bytes));
        HF_CUDA_CHECK(cudaMemset(kv.v_kvarn_sink, 0x23, sink_bytes));
        HF_CUDA_CHECK(cudaMemset(kv.k_kvarn_tail, 0x24, tail_bytes));
        HF_CUDA_CHECK(cudaMemset(kv.v_kvarn_tail, 0x25, tail_bytes));
        HF_CUDA_CHECK(cudaMemset(kv.idx_pool, 0x26, idx_elems * sizeof(half)));
        HF_CUDA_CHECK(cudaMemset(kv.idx_raw, 0x27, IDX_RAW_HALFS * sizeof(half)));
        HF_CUDA_CHECK(cudaStreamSynchronize(compute));
    }

    void destroy() {
        if (compute) { cudaStreamDestroy(compute); compute = nullptr; }
        if (dma) { cudaStreamDestroy(dma); dma = nullptr; }
        if (scratch) { cudaFree(scratch); scratch = nullptr; }
        if (gdn) { cudaFree(gdn); gdn = nullptr; }
        if (conv) { cudaFree(conv); conv = nullptr; }
        if (ple) { cudaFree(ple); ple = nullptr; }
        if (kv.k_int8) { cudaFree(kv.k_int8); kv.k_int8 = nullptr; }
        if (kv.v_int8) { cudaFree(kv.v_int8); kv.v_int8 = nullptr; }
        if (kv.k_scale) { cudaFree(kv.k_scale); kv.k_scale = nullptr; }
        if (kv.v_scale) { cudaFree(kv.v_scale); kv.v_scale = nullptr; }
        if (kv.kvarn_tiles) { cudaFree(kv.kvarn_tiles); kv.kvarn_tiles = nullptr; }
        if (kv.k_kvarn_sink) { cudaFree(kv.k_kvarn_sink); kv.k_kvarn_sink = nullptr; }
        if (kv.v_kvarn_sink) { cudaFree(kv.v_kvarn_sink); kv.v_kvarn_sink = nullptr; }
        if (kv.k_kvarn_tail) { cudaFree(kv.k_kvarn_tail); kv.k_kvarn_tail = nullptr; }
        if (kv.v_kvarn_tail) { cudaFree(kv.v_kvarn_tail); kv.v_kvarn_tail = nullptr; }
        if (kv.idx_pool) { cudaFree(kv.idx_pool); kv.idx_pool = nullptr; }
        if (kv.idx_raw) { cudaFree(kv.idx_raw); kv.idx_raw = nullptr; }
    }
    ~TestGpu() { destroy(); }
};

void upload_state(TestGpu& g, const StatePattern& p) {
    HF_CUDA_CHECK(cudaMemcpy(g.gdn, p.gdn.data(), PrefixRingCache::STATE_GDN_BYTES, cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(g.conv, p.conv.data(), PrefixRingCache::STATE_GDN_CONV_BYTES, cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(g.ple, p.ple.data(), PrefixRingCache::STATE_PLE_CONV_BYTES, cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(g.kv.idx_raw, p.idx.data(), PrefixRingCache::STATE_IDX_RAW_BYTES, cudaMemcpyHostToDevice));
    g.st.ple_last_ids[0] = p.ple0;
    g.st.ple_last_ids[1] = p.ple1;
    HF_CUDA_CHECK(cudaStreamSynchronize(g.compute));
}

void wipe_state(TestGpu& g) {
    HF_CUDA_CHECK(cudaMemset(g.gdn, POISON, PrefixRingCache::STATE_GDN_BYTES));
    HF_CUDA_CHECK(cudaMemset(g.conv, POISON, PrefixRingCache::STATE_GDN_CONV_BYTES));
    HF_CUDA_CHECK(cudaMemset(g.ple, POISON, PrefixRingCache::STATE_PLE_CONV_BYTES));
    HF_CUDA_CHECK(cudaMemset(g.kv.idx_raw, POISON, PrefixRingCache::STATE_IDX_RAW_BYTES));
    g.st.ple_last_ids[0] = 0;
    g.st.ple_last_ids[1] = 0;
    HF_CUDA_CHECK(cudaStreamSynchronize(g.compute));
}

void test_kernel_roundtrip(int device) {
    std::printf("-- STATETIER Value-Axis INT8 GDN kernels\n");
    (void)cudaSetDevice(device);
    check(PrefixRingCache::STATE_GDN_I8_DATA_BYTES == 15728640ULL &&
          PrefixRingCache::STATE_GDN_I8_SCALE_BYTES == 491520ULL &&
          PrefixRingCache::STATE_GDN_I8_BYTES == 16220160ULL,
          "packed GDN INT8 blob is 16,220,160 B (15.47 MiB, 3.88x smaller than FP32)");

    float* d_src = nullptr;
    float* d_dst = nullptr;
    int8_t* d_i8 = nullptr;
    float* d_scale = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_src, PrefixRingCache::STATE_GDN_BYTES));
    HF_CUDA_CHECK(cudaMalloc(&d_dst, PrefixRingCache::STATE_GDN_BYTES));
    HF_CUDA_CHECK(cudaMalloc(&d_i8, PrefixRingCache::STATE_GDN_I8_DATA_BYTES));
    HF_CUDA_CHECK(cudaMalloc(&d_scale, PrefixRingCache::STATE_GDN_I8_SCALE_BYTES));

    std::vector<float> h_src(GDN_FLOATS);
    for (size_t i = 0; i < GDN_FLOATS; ++i) {
        const size_t v = i % 128;
        const size_t k = (i / 128) % 128;
        const float amp = (v & 1) ? 100.0f : 1.0f; // per-V 100x outlier amplitude
        uint32_t x = static_cast<uint32_t>(i * 2654435761ULL);
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        const float u = static_cast<float>(x & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f;
        float val = u * amp * 0.5f;
        if ((k % 32) == 0) val = ((x >> 31) & 1u) ? amp : -amp;
        h_src[i] = val;
    }
    HF_CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), PrefixRingCache::STATE_GDN_BYTES, cudaMemcpyHostToDevice));
    gdn_state_fp32_to_i8_kernel<<<dim3(PrefixRingCache::STATE_GDN_I8_HEADS, 1), 128>>>(d_src, d_i8, d_scale);
    HF_CUDA_CHECK(cudaGetLastError());
    gdn_state_i8_to_fp32_kernel<<<dim3(PrefixRingCache::STATE_GDN_I8_HEADS, 1), 128>>>(d_i8, d_scale, d_dst);
    HF_CUDA_CHECK(cudaGetLastError());
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_dst(GDN_FLOATS);
    std::vector<float> h_scale(PrefixRingCache::STATE_GDN_I8_SCALE_BYTES / sizeof(float));
    HF_CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, PrefixRingCache::STATE_GDN_BYTES, cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_scale.data(), d_scale, PrefixRingCache::STATE_GDN_I8_SCALE_BYTES, cudaMemcpyDeviceToHost));
    bool scale_finite = true;
    double max_scale = 0.0;
    for (float s : h_scale) {
        if (!std::isfinite(s)) scale_finite = false;
        if (static_cast<double>(s) > max_scale) max_scale = static_cast<double>(s);
    }
    double max_err = 0.0;
    bool out_finite = true;
    const double cos = gdn_cosine(h_src, h_dst, max_err, out_finite);
    check(scale_finite && out_finite, "round-trip outputs and scales are finite");
    check(cos > 0.9999, "outlier-heavy round-trip cosine > 0.9999");
    check(max_err <= 0.501 * max_scale, "outlier-heavy round-trip max_abs_err <= 0.501 * max_scale");
    check(h_scale.size() > 1 && h_scale[1] > 50.0f * h_scale[0],
          "per-V scales capture 100x value-axis amplitude difference");

    // Zero state edge case.
    std::vector<float> h_zero(GDN_FLOATS, 0.0f);
    HF_CUDA_CHECK(cudaMemcpy(d_src, h_zero.data(), PrefixRingCache::STATE_GDN_BYTES, cudaMemcpyHostToDevice));
    gdn_state_fp32_to_i8_kernel<<<dim3(PrefixRingCache::STATE_GDN_I8_HEADS, 1), 128>>>(d_src, d_i8, d_scale);
    gdn_state_i8_to_fp32_kernel<<<dim3(PrefixRingCache::STATE_GDN_I8_HEADS, 1), 128>>>(d_i8, d_scale, d_dst);
    HF_CUDA_CHECK(cudaGetLastError());
    HF_CUDA_CHECK(cudaDeviceSynchronize());
    HF_CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, PrefixRingCache::STATE_GDN_BYTES, cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_scale.data(), d_scale, PrefixRingCache::STATE_GDN_I8_SCALE_BYTES, cudaMemcpyDeviceToHost));
    bool zero_ok = true;
    for (float s : h_scale) zero_ok = zero_ok && (s == 1.0f);
    for (float x : h_dst) zero_ok = zero_ok && std::isfinite(x) && (x == 0.0f);
    check(zero_ok, "zero state -> scale 1.0f and exact zero FP32 output");

    // Subnormal state edge case.
    std::vector<float> h_sub(GDN_FLOATS);
    const float tiny = std::numeric_limits<float>::denorm_min();
    for (size_t i = 0; i < GDN_FLOATS; ++i) {
        const float mag = tiny * static_cast<float>(1 + static_cast<int>(i % 7));
        h_sub[i] = (i & 1u) ? -mag : mag;
    }
    HF_CUDA_CHECK(cudaMemcpy(d_src, h_sub.data(), PrefixRingCache::STATE_GDN_BYTES, cudaMemcpyHostToDevice));
    gdn_state_fp32_to_i8_kernel<<<dim3(PrefixRingCache::STATE_GDN_I8_HEADS, 1), 128>>>(d_src, d_i8, d_scale);
    gdn_state_i8_to_fp32_kernel<<<dim3(PrefixRingCache::STATE_GDN_I8_HEADS, 1), 128>>>(d_i8, d_scale, d_dst);
    HF_CUDA_CHECK(cudaGetLastError());
    HF_CUDA_CHECK(cudaDeviceSynchronize());
    HF_CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, PrefixRingCache::STATE_GDN_BYTES, cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_scale.data(), d_scale, PrefixRingCache::STATE_GDN_I8_SCALE_BYTES, cudaMemcpyDeviceToHost));
    bool sub_ok = true;
    float sub_max = 0.0f;
    for (float s : h_scale) sub_ok = sub_ok && std::isfinite(s) && (s == 1.0f);
    for (float x : h_dst) {
        if (!std::isfinite(x)) sub_ok = false;
        if (std::fabs(x) > sub_max) sub_max = std::fabs(x);
    }
    check(sub_ok && sub_max <= 1e-12f, "subnormal state -> finite output, scale 1.0f, |err| <= 1e-12");

    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_i8);
    cudaFree(d_scale);
}

void test_prefix_ring_ab(int device) {
    std::printf("-- PrefixRingCache FP32 vs STATETIER INT8 A/B\n");
    TestGpu g;
    g.init_kvarn(device, 16, kvarn::KVarNMode::K4V2);
    StatePattern pat_base;
    pat_base.build(31);
    StatePattern pat_tail;
    pat_tail.build(47);

    const size_t ring_bytes = 2ULL << 30;
    SparseRing mem(ring_bytes);
    if (!mem.p) {
        std::printf("  [skip] could not map 2 GiB of address space\n");
        g.destroy();
        return;
    }

    const int full_len = BLOCK + 300;
    const auto toks = make_tokens(full_len + 64, 5151);
    const Hash128 h1 = hash_after(toks, 1);
    int slots_fp32 = 0, slots_i8 = 0;
    size_t bytes_fp32 = 0, bytes_i8 = 0;

    for (int override : {0, 1}) {
        const bool int8 = (override == 1);
        PrefixRingCache ring;
        ring.init(mem.p, ring_bytes, 67, kvarn::KVarNMode::K4V2, override);
        check(ring.enabled() && ring.gdn_state_int8() == int8 &&
              ring.tail_slots() > 0,
              int8 ? "override=1: INT8 resting state enabled with tail slots"
                   : "override=0: FP32 baseline enabled with tail slots");
        check(ring.state_gdn_bytes() == (int8 ? PrefixRingCache::STATE_GDN_I8_BYTES : PrefixRingCache::STATE_GDN_BYTES),
              int8 ? "override=1: state_gdn_bytes = 16,220,160 B" : "override=0: state_gdn_bytes = 62,914,560 B");
        if (!int8) {
            slots_fp32 = ring.num_state_slots();
            bytes_fp32 = ring.state_slot_bytes();
        } else {
            slots_i8 = ring.num_state_slots();
            bytes_i8 = ring.state_slot_bytes();
        }

        upload_state(g, pat_base);
        g.kv.seq_len = BLOCK;
        ring.capture_boundary(Hash128{}, h1, BLOCK, g.st, g.kv, g.scratch, g.compute);
        upload_state(g, pat_tail);
        g.kv.seq_len = full_len;
        ring.capture_tail(h1, BLOCK, full_len, toks.data() + BLOCK, g.st, g.kv, g.scratch, g.compute);
        HF_CUDA_CHECK(cudaStreamSynchronize(g.compute));
        check(ring.tail_captures() == 1, "tail capture recorded");

        // copy_gdn_state parity (CPU decompress path for INT8).
        wipe_state(g);
        const bool copied = ring.copy_gdn_state(h1, g.gdn, g.compute);
        HF_CUDA_CHECK(cudaStreamSynchronize(g.compute));
        check(copied, "copy_gdn_state returns true for live leaf");
        StateSnapshot snap_copy;
        download_state(g.st, g.kv, snap_copy);
        if (!int8) {
            check(std::memcmp(snap_copy.gdn.data(), pat_base.gdn.data(), PrefixRingCache::STATE_GDN_BYTES) == 0,
                  "override=0: copy_gdn_state FP32 bit-exact (0.0f)");
        } else {
            double me = 0.0;
            bool fin = true;
            const double cos = gdn_cosine(pat_base.gdn, snap_copy.gdn, me, fin);
            check(fin && cos > 0.9999, "override=1: copy_gdn_state GDN cosine > 0.9999");
        }

        // restore_prefix base leaf parity.
        wipe_state(g);
        const int got_base = ring.restore_prefix(h1, g.st, g.kv, g.scratch, g.dma, g.compute);
        HF_CUDA_CHECK(cudaStreamSynchronize(g.compute));
        check(got_base == BLOCK, "restore_prefix(base) returns 2,048 tokens");
        StateSnapshot snap_base;
        download_state(g.st, g.kv, snap_base);
        check(non_gdn_exact(pat_base, snap_base),
              int8 ? "override=1: base restore keeps conv/ple/idx_raw bit-exact"
                   : "override=0: base restore keeps conv/ple/idx_raw bit-exact");
        if (!int8) {
            check(std::memcmp(snap_base.gdn.data(), pat_base.gdn.data(), PrefixRingCache::STATE_GDN_BYTES) == 0,
                  "override=0: restore_prefix GDN bit-exact (0.0f)");
        } else {
            double me = 0.0;
            bool fin = true;
            const double cos = gdn_cosine(pat_base.gdn, snap_base.gdn, me, fin);
            check(fin && cos > 0.9999, "override=1: restore_prefix GDN cosine > 0.9999");
        }

        // Tail lookup + restore.
        Hash128 hit{};
        PrefixRingCache::TailMatch tm{};
        const int found = ring.lookup_longest_prefix(toks.data(), full_len + 16, hit, &tm);
        check(found == full_len && tm.slot >= 0 && tm.aligned_len == BLOCK && tm.full_len == full_len,
              "lookup returns TailMatch for the partial tail");
        wipe_state(g);
        const int got_pre = ring.restore_prefix(tm.base_hash, g.st, g.kv, g.scratch, g.dma, g.compute,
                                                nullptr, nullptr, /*skip_state_copy=*/true);
        HF_CUDA_CHECK(cudaStreamSynchronize(g.compute));
        const uint64_t tail_hits_before = ring.tail_hits();
        const bool tail_ok = ring.restore_tail(tm, g.st, g.kv, g.scratch, g.compute);
        HF_CUDA_CHECK(cudaStreamSynchronize(g.compute));
        check(got_pre == BLOCK && tail_ok && ring.tail_hits() == tail_hits_before + 1 &&
              g.kv.seq_len == full_len,
              "restore_prefix(skip state) + restore_tail restores tail");
        StateSnapshot snap_tail;
        download_state(g.st, g.kv, snap_tail);
        check(non_gdn_exact(pat_tail, snap_tail),
              int8 ? "override=1: tail restore keeps conv/ple/idx_raw bit-exact"
                   : "override=0: tail restore keeps conv/ple/idx_raw bit-exact");
        if (!int8) {
            check(std::memcmp(snap_tail.gdn.data(), pat_tail.gdn.data(), PrefixRingCache::STATE_GDN_BYTES) == 0,
                  "override=0: restore_tail GDN bit-exact (0.0f)");
        } else {
            double me = 0.0;
            bool fin = true;
            const double cos = gdn_cosine(pat_tail.gdn, snap_tail.gdn, me, fin);
            check(fin && cos > 0.9999, "override=1: restore_tail GDN cosine > 0.9999");
        }
    }
    check(slots_fp32 > 0 && slots_i8 > 0 && slots_i8 * 10 >= slots_fp32 * 35,
          "INT8 resting imprint packs >= 3.5x more state slots in the same ring");
    check(bytes_fp32 > 0 && bytes_i8 > 0 && bytes_fp32 * 10 >= bytes_i8 * 35,
          "INT8 state slot is >= 3.5x smaller than FP32");
    g.destroy();
}

void test_spill_isolation(int device) {
    std::printf("-- PrefixDiskSpill FP32 vs STATETIER INT8 tag isolation\n");
    TestGpu g;
    g.init_off(device, 16);
    const size_t ring_bytes = 512ULL << 20;
    SparseRing mem(ring_bytes);
    if (!mem.p) {
        std::printf("  [skip] could not map 512 MiB of address space\n");
        g.destroy();
        return;
    }
    const std::string dir = (std::filesystem::temp_directory_path() /
        ("test_nefon_statetier_spill_" + std::to_string(static_cast<long long>(getpid())))).string();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    const int full_len = BLOCK;
    const auto toks0 = make_tokens(full_len + 64, 7001);
    const auto toks1 = make_tokens(full_len + 64, 8002);
    const Hash128 h0 = hash_after(toks0, 1);
    const Hash128 h1 = hash_after(toks1, 1);
    StatePattern pat0, pat1;
    pat0.build(61);
    pat1.build(73);

    {
        PrefixRingCache ring0;
        ring0.init(mem.p, ring_bytes, 67, kvarn::KVarNMode::OFF, /*gdn_state_int8_override=*/0);
        check(ring0.init_disk_spill(dir, 512ULL << 20, 0), "override=0 ring initializes L3 spill");
        upload_state(g, pat0);
        g.kv.seq_len = full_len;
        ring0.capture_boundary(Hash128{}, h0, full_len, g.st, g.kv, g.scratch, g.compute);
        HF_CUDA_CHECK(cudaStreamSynchronize(g.compute));
        Hash128 hit{};
        check(ring0.lookup_longest_prefix(toks0.data(), full_len + 16, hit) == full_len,
              "override=0 lookup before spill");
        ring0.spill_all_live_to_disk();
        ring0.flush_disk_spill();
        check(ring0.disk_spill().num_kv_entries() >= 1 && ring0.disk_spill().num_state_entries() >= 1,
              "override=0 spills KV + FP32 state to disk");
    }
    {
        PrefixRingCache ring1;
        ring1.init(mem.p, ring_bytes, 67, kvarn::KVarNMode::OFF, /*gdn_state_int8_override=*/1);
        check(ring1.init_disk_spill(dir, 512ULL << 20, 0), "override=1 ring initializes L3 spill on same dir");
        check(ring1.disk_spill().num_kv_entries() == 0 && ring1.disk_spill().num_state_entries() == 0,
              "INT8 layout tag skips FP32 spill entries");
        Hash128 hit{};
        check(ring1.lookup_longest_prefix(toks0.data(), full_len + 16, hit) == 0,
              "INT8 ring does not load FP32 spilled chain");
        upload_state(g, pat1);
        g.kv.seq_len = full_len;
        ring1.capture_boundary(Hash128{}, h1, full_len, g.st, g.kv, g.scratch, g.compute);
        HF_CUDA_CHECK(cudaStreamSynchronize(g.compute));
        check(ring1.lookup_longest_prefix(toks1.data(), full_len + 16, hit) == full_len,
              "override=1 lookup before spill");
        ring1.spill_all_live_to_disk();
        ring1.flush_disk_spill();
        check(ring1.disk_spill().num_kv_entries() >= 1 && ring1.disk_spill().num_state_entries() >= 1,
              "override=1 spills KV + INT8 state to disk");
    }
    {
        PrefixRingCache cold0;
        cold0.init(mem.p, ring_bytes, 67, kvarn::KVarNMode::OFF, /*gdn_state_int8_override=*/0);
        check(cold0.init_disk_spill(dir, 512ULL << 20, 0), "cold FP32 ring remounts spill dir");
        check(cold0.disk_spill().num_kv_entries() == 1 && cold0.disk_spill().num_state_entries() == 1,
              "cold FP32 ring sees only its own 1 KV + 1 state file");
        Hash128 hit0{}, hit1{};
        const int l0 = cold0.lookup_longest_prefix(toks0.data(), full_len + 16, hit0);
        const int l1 = cold0.lookup_longest_prefix(toks1.data(), full_len + 16, hit1);
        check(l0 == full_len && l1 == 0, "cold FP32 ring resolves FP32 chain and rejects INT8 chain");
        wipe_state(g);
        const int got = cold0.restore_prefix(hit0, g.st, g.kv, g.scratch, g.dma, g.compute);
        HF_CUDA_CHECK(cudaStreamSynchronize(g.compute));
        StateSnapshot snap;
        download_state(g.st, g.kv, snap);
        check(got == full_len && std::memcmp(snap.gdn.data(), pat0.gdn.data(), PrefixRingCache::STATE_GDN_BYTES) == 0,
              "cold FP32 L3 restore GDN bit-exact (0.0f)");
    }
    {
        PrefixRingCache cold1;
        cold1.init(mem.p, ring_bytes, 67, kvarn::KVarNMode::OFF, /*gdn_state_int8_override=*/1);
        check(cold1.init_disk_spill(dir, 512ULL << 20, 0), "cold INT8 ring remounts spill dir");
        check(cold1.disk_spill().num_kv_entries() == 1 && cold1.disk_spill().num_state_entries() == 1,
              "cold INT8 ring sees only its own 1 KV + 1 state file");
        Hash128 hit0{}, hit1{};
        const int l0 = cold1.lookup_longest_prefix(toks0.data(), full_len + 16, hit0);
        const int l1 = cold1.lookup_longest_prefix(toks1.data(), full_len + 16, hit1);
        check(l0 == 0 && l1 == full_len, "cold INT8 ring rejects FP32 chain and resolves INT8 chain");
        wipe_state(g);
        const int got = cold1.restore_prefix(hit1, g.st, g.kv, g.scratch, g.dma, g.compute);
        HF_CUDA_CHECK(cudaStreamSynchronize(g.compute));
        StateSnapshot snap;
        download_state(g.st, g.kv, snap);
        double me = 0.0;
        bool fin = true;
        const double cos = gdn_cosine(pat1.gdn, snap.gdn, me, fin);
        check(got == full_len && fin && cos > 0.9999 && non_gdn_exact(pat1, snap),
              "cold INT8 L3 restore GDN cosine > 0.9999 and non-GDN bit-exact");
    }
    std::filesystem::remove_all(dir, ec);
    g.destroy();
}

void test_first_diff_helper() {
    std::printf("-- compute_first_diff_token_idx helper\n");
    const std::vector<int64_t> empty;
    const std::vector<int64_t> a{1, 2, 3, 4};
    check(compute_first_diff_token_idx(empty, a) == -1, "empty prev -> -1");
    check(compute_first_diff_token_idx(a, empty) == -1, "empty curr -> -1");
    check(compute_first_diff_token_idx(empty, empty) == -1, "both empty -> -1");
    check(compute_first_diff_token_idx(a, a) == -1, "identical prompts -> -1");
    const std::vector<int64_t> prefix{1, 2};
    check(compute_first_diff_token_idx(prefix, a) == 2, "prev strict prefix -> min length (2)");
    check(compute_first_diff_token_idx(a, prefix) == 2, "curr strict prefix -> min length (2)");
    const std::vector<int64_t> mid{1, 2, 9, 4};
    check(compute_first_diff_token_idx(a, mid) == 2, "middle mismatch -> first differing index (2)");
    const std::vector<int64_t> first{9, 2, 3, 4};
    check(compute_first_diff_token_idx(a, first) == 0, "first token mismatch -> index 0");
}

} // namespace

int main(int argc, char** argv) {
    int device = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--device" && i + 1 < argc) device = std::atoi(argv[++i]);
    }
    std::printf("== statetier imprint (device %d) ==\n", device);

    test_kernel_roundtrip(device);
    test_prefix_ring_ab(device);
    test_spill_isolation(device);
    test_first_diff_helper();

    std::printf("== statetier imprint: %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
