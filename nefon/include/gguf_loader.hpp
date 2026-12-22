#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace hf {

// GGML tensor types supported by nefon GGUF loaders (Inkling-2 + Qwen3.8-Flash-Next / qwen4exp).
enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,   // 32 elems / 18 B
    Q4_1    = 3,   // 32 elems / 20 B
    Q5_0    = 6,   // 32 elems / 22 B
    Q5_1    = 7,   // 32 elems / 24 B
    Q8_0    = 8,   // 32 elems / 34 B
    Q8_1    = 9,   // 32 elems / 36 B
    Q2_K    = 10,  // 256 elems / 84 B
    Q3_K    = 11,  // 256 elems / 110 B
    Q4_K    = 12,  // 256 elems / 144 B
    Q5_K    = 13,  // 256 elems / 176 B
    Q6_K    = 14,  // 256 elems / 210 B
    Q8_K    = 15,  // 256 elems / 292 B
    IQ2_XXS = 16,  // 256 elems / 66 B
    IQ2_XS  = 17,  // 256 elems / 74 B
    IQ3_XXS = 18,  // 256 elems / 98 B
    IQ1_S   = 19,  // 256 elems / 50 B
    IQ4_NL  = 20,  // 32 elems / 18 B
    IQ3_S   = 21,  // 256 elems / 110 B
    IQ2_S   = 22,  // 256 elems / 82 B
    IQ4_XS  = 23,  // 256 elems / 136 B
    IQ1_M   = 29,  // 256 elems / 56 B
    BF16    = 30,  // 1 elem / 2 B
    MXFP4   = 39,  // 32 elems / 17 B
    NVFP4   = 40,  // 64 elems / 36 B
    Q2_0    = 42,  // 64 elems / 18 B (fp16 d + 16B packed 2-bit quants, val = (q - 1) * d)
};

inline int ggml_type_block_size(uint32_t type) noexcept {
    switch (type) {
        case uint32_t(GgmlType::F32):
        case uint32_t(GgmlType::F16):
        case uint32_t(GgmlType::BF16):    return 1;
        case uint32_t(GgmlType::Q4_0):
        case uint32_t(GgmlType::Q4_1):
        case uint32_t(GgmlType::Q5_0):
        case uint32_t(GgmlType::Q5_1):
        case uint32_t(GgmlType::Q8_0):
        case uint32_t(GgmlType::Q8_1):
        case uint32_t(GgmlType::IQ4_NL):
        case uint32_t(GgmlType::MXFP4):   return 32;
        case uint32_t(GgmlType::NVFP4):
        case uint32_t(GgmlType::Q2_0):    return 64;
        case uint32_t(GgmlType::Q2_K):
        case uint32_t(GgmlType::Q3_K):
        case uint32_t(GgmlType::Q4_K):
        case uint32_t(GgmlType::Q5_K):
        case uint32_t(GgmlType::Q6_K):
        case uint32_t(GgmlType::Q8_K):
        case uint32_t(GgmlType::IQ2_XXS):
        case uint32_t(GgmlType::IQ2_XS):
        case uint32_t(GgmlType::IQ3_XXS):
        case uint32_t(GgmlType::IQ1_S):
        case uint32_t(GgmlType::IQ3_S):
        case uint32_t(GgmlType::IQ2_S):
        case uint32_t(GgmlType::IQ4_XS):
        case uint32_t(GgmlType::IQ1_M):   return 256;
        default: return 0;
    }
}

inline int ggml_type_block_bytes(uint32_t type) noexcept {
    switch (type) {
        case uint32_t(GgmlType::F32):     return 4;
        case uint32_t(GgmlType::F16):
        case uint32_t(GgmlType::BF16):    return 2;
        case uint32_t(GgmlType::Q4_0):    return 18;
        case uint32_t(GgmlType::Q4_1):    return 20;
        case uint32_t(GgmlType::Q5_0):    return 22;
        case uint32_t(GgmlType::Q5_1):    return 24;
        case uint32_t(GgmlType::Q8_0):    return 34;
        case uint32_t(GgmlType::Q8_1):    return 36;
        case uint32_t(GgmlType::Q2_K):    return 84;
        case uint32_t(GgmlType::Q3_K):    return 110;
        case uint32_t(GgmlType::Q4_K):    return 144;
        case uint32_t(GgmlType::Q5_K):    return 176;
        case uint32_t(GgmlType::Q6_K):    return 210;
        case uint32_t(GgmlType::Q8_K):    return 292;
        case uint32_t(GgmlType::IQ2_XXS): return 66;
        case uint32_t(GgmlType::IQ2_XS):  return 74;
        case uint32_t(GgmlType::IQ3_XXS): return 98;
        case uint32_t(GgmlType::IQ1_S):   return 50;
        case uint32_t(GgmlType::IQ4_NL):  return 18;
        case uint32_t(GgmlType::IQ3_S):   return 110;
        case uint32_t(GgmlType::IQ2_S):   return 82;
        case uint32_t(GgmlType::IQ4_XS):  return 136;
        case uint32_t(GgmlType::IQ1_M):   return 56;
        case uint32_t(GgmlType::MXFP4):   return 17;
        case uint32_t(GgmlType::NVFP4):   return 36;
        case uint32_t(GgmlType::Q2_0):    return 18;
        default: return 0;
    }
}

inline const char* ggml_type_name(uint32_t type) noexcept {
    switch (type) {
        case uint32_t(GgmlType::F32):     return "F32";
        case uint32_t(GgmlType::F16):     return "F16";
        case uint32_t(GgmlType::Q4_0):    return "Q4_0";
        case uint32_t(GgmlType::Q4_1):    return "Q4_1";
        case uint32_t(GgmlType::Q5_0):    return "Q5_0";
        case uint32_t(GgmlType::Q5_1):    return "Q5_1";
        case uint32_t(GgmlType::Q8_0):    return "Q8_0";
        case uint32_t(GgmlType::Q8_1):    return "Q8_1";
        case uint32_t(GgmlType::Q2_K):    return "Q2_K";
        case uint32_t(GgmlType::Q3_K):    return "Q3_K";
        case uint32_t(GgmlType::Q4_K):    return "Q4_K";
        case uint32_t(GgmlType::Q5_K):    return "Q5_K";
        case uint32_t(GgmlType::Q6_K):    return "Q6_K";
        case uint32_t(GgmlType::Q8_K):    return "Q8_K";
        case uint32_t(GgmlType::IQ2_XXS): return "IQ2_XXS";
        case uint32_t(GgmlType::IQ2_XS):  return "IQ2_XS";
        case uint32_t(GgmlType::IQ3_XXS): return "IQ3_XXS";
        case uint32_t(GgmlType::IQ1_S):   return "IQ1_S";
        case uint32_t(GgmlType::IQ4_NL):  return "IQ4_NL";
        case uint32_t(GgmlType::IQ3_S):   return "IQ3_S";
        case uint32_t(GgmlType::IQ2_S):   return "IQ2_S";
        case uint32_t(GgmlType::IQ4_XS):  return "IQ4_XS";
        case uint32_t(GgmlType::IQ1_M):   return "IQ1_M";
        case uint32_t(GgmlType::BF16):    return "BF16";
        case uint32_t(GgmlType::MXFP4):   return "MXFP4";
        case uint32_t(GgmlType::NVFP4):   return "NVFP4";
        case uint32_t(GgmlType::Q2_0):    return "Q2_0";
        default: return "UNKNOWN";
    }
}

struct GgufTensorInfo {
    std::string name;
    std::vector<int64_t> dims; // GGUF order: dims[0] is innermost (contiguous) dimension
    uint32_t type = 0;
    int shard_idx = 0;         // index into GgufLoader::shards_
    size_t data_offset = 0;    // absolute byte offset inside mmap'd shard file
    size_t nbytes = 0;
};

// Pure C++20 zero-copy POSIX mmap GGUF v3 reader (supports single-file & multi-shard split GGUFs).
class GgufLoader {
public:
    GgufLoader() = default;
    ~GgufLoader();

    GgufLoader(const GgufLoader&) = delete;
    GgufLoader& operator=(const GgufLoader&) = delete;

    // Opens a single GGUF file, or automatically opens all sibling shards when
    // split.count > 1 (or when given a directory containing GGUF shards).
    void open(const std::string& path);
    void close();

    bool has_tensor(const std::string& name) const;
    const GgufTensorInfo& get_tensor(const std::string& name) const;
    const void* raw_ptr(const std::string& name) const;
    int shard_fd(int shard_idx) const;
    size_t num_shards() const { return shards_.size(); }

    // Metadata queries (populated for scalar, string, and numeric array keys)
    std::string get_string(const std::string& key, const std::string& def = "") const;
    int64_t get_int(const std::string& key, int64_t def = 0) const;
    double get_float(const std::string& key, double def = 0.0) const;
    std::vector<int64_t> get_int_array(const std::string& key) const;

    // On-demand reader for large KV arrays (e.g., tokenizer.ggml.tokens / token_type / merges)
    // stored in shard 0 without duplicating 248K strings unless requested.
    std::vector<std::string> read_string_array(const std::string& key) const;
    std::vector<int32_t> read_i32_array(const std::string& key) const;

    // Fast header-only architecture peek (avoids mmap'ing multi-GB shards during arch detection).
    static std::string peek_architecture(const std::string& path);

    const std::unordered_map<std::string, GgufTensorInfo>& tensors() const { return tensors_; }

private:
    struct Shard {
        std::string path;
        int fd = -1;
        void* addr = nullptr;
        size_t size = 0;
        size_t data_base = 0;
#if defined(_WIN32)
        void* win_file = nullptr;
        void* win_mapping = nullptr;
#endif
    };
    struct ArraySpan {
        int shard_idx = 0;
        uint32_t elem_type = 0;
        uint64_t count = 0;
        size_t data_pos = 0;
    };

    void open_one_shard(const std::string& path, bool load_kv);

    std::vector<Shard> shards_;
    std::unordered_map<std::string, std::string> kv_str_;
    std::unordered_map<std::string, int64_t> kv_int_;
    std::unordered_map<std::string, double> kv_flt_;
    std::unordered_map<std::string, std::vector<int64_t>> kv_int_arr_;
    std::unordered_map<std::string, ArraySpan> kv_arr_spans_;
    std::unordered_map<std::string, GgufTensorInfo> tensors_;
};

// Bit-exact lossless repack of one row of GGUF block_nvfp4 (64 values = 4 UE4M3 scales + 32B split-half nibbles)
// into sequential E2M1 nibbles (cols/2 bytes) + E4M3FN scales (cols/16 bytes).
inline void repack_gguf_nvfp4_row(
    const uint8_t* src_row,
    uint8_t* dst_packed,
    uint8_t* dst_scales,
    int64_t cols) noexcept
{
    const int64_t n_blk64 = cols / 64;
    for (int64_t b = 0; b < n_blk64; ++b) {
        const uint8_t* blk = src_row + size_t(b) * 36;
        for (int s = 0; s < 4; ++s) {
            dst_scales[b * 4 + s] = blk[s] & 0x7Fu;
        }
        const uint8_t* qs = blk + 4;
        uint8_t* out = dst_packed + size_t(b) * 32;
        for (int s = 0; s < 4; ++s) {
            const uint8_t* sq = qs + s * 8;
            uint8_t* so = out + s * 8;
            so[0] = uint8_t((sq[0] & 0x0Fu) | ((sq[1] & 0x0Fu) << 4));
            so[1] = uint8_t((sq[2] & 0x0Fu) | ((sq[3] & 0x0Fu) << 4));
            so[2] = uint8_t((sq[4] & 0x0Fu) | ((sq[5] & 0x0Fu) << 4));
            so[3] = uint8_t((sq[6] & 0x0Fu) | ((sq[7] & 0x0Fu) << 4));
            so[4] = uint8_t(((sq[0] >> 4) & 0x0Fu) | (sq[1] & 0xF0u));
            so[5] = uint8_t(((sq[2] >> 4) & 0x0Fu) | (sq[3] & 0xF0u));
            so[6] = uint8_t(((sq[4] >> 4) & 0x0Fu) | (sq[5] & 0xF0u));
            so[7] = uint8_t(((sq[6] >> 4) & 0x0Fu) | (sq[7] & 0xF0u));
        }
    }
}

// Execute fn(i, ctx) for i in [0, n) using OpenMP threads (compiled with -fopenmp in C++ host TU).
void parallel_for_host(int n, int max_threads, void (*fn)(int, void*), void* ctx);

} // namespace hf
