// Synthetic CPU + GPU unit tests for PEFT QSA LoRA loading and kernels.
//
// Covers:
//   1. load_peft_lora validation: F32/F16/BF16 adapters across all 10 QSA layers,
//      rank / byte accounting, standard vs rsLoRA scaling, DoRA rejection,
//      swapped/mismatched tensor shapes, and non-QSA skipped-tensor warning.
//   2. CPU WHT-128 pre-rotation identity: oA_prerot @ WHT128(suh * a) == oA @ a.
//   3. GPU kernel numerical parity for launch_qsa_lora_qkv_add and launch_qsa_lora_o_add
//      across small kernels, batched uint4 kernels (M=1,2,4,8), and cublasGemmEx
//      (M=17,32), for R=32 and R=12, qg_f32 non-null and null, raw and prerotated o_proj.
//
// Needs a GPU (loader uses a pinned staging buffer; parity tests launch kernels).
// Exit code: 0 = all checks passed, 1 = at least one failed.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include "arena_allocator.cuh"
#include "kernel_contract.cuh"
#include "model_weights.cuh"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

namespace {

using namespace hf;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what.c_str());
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what.c_str());
    }
}

// ---------------------------------------------------------------------------
// Small host helpers
// ---------------------------------------------------------------------------

constexpr float kInvSqrt128 = 0.08838834764831844f; // 1 / sqrt(128)

void wht128_block_inplace(float* v) {
    for (int len = 1; len < 128; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) v[i] *= kInvSqrt128;
}

uint16_t half_bits(half h) {
    uint16_t b = 0;
    std::memcpy(&b, &h, sizeof(b));
    return b;
}

// Values chosen from small dyadic fractions so F32, F16, and BF16 encodings are exact.
float sample_exact(size_t i, uint32_t seed) {
    static const float kVals[5] = {-0.25f, -0.125f, 0.0f, 0.125f, 0.25f};
    uint32_t x = static_cast<uint32_t>(i) * 0x9E3779B1u + seed * 0x85EBCA6Bu;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return kVals[x % 5u];
}

uint32_t lora_tensor_seed(int layer, int proj, int ab) {
    return static_cast<uint32_t>(layer * 131 + proj * 17 + ab * 5 + 3);
}

std::vector<half> make_suh_half(size_t n, uint32_t seed) {
    static const float kMag[4] = {0.5f, 0.75f, 1.0f, 1.5f};
    std::vector<half> out(n);
    for (size_t i = 0; i < n; ++i) {
        const bool neg = (((i * 17u + static_cast<size_t>(seed)) & 1u) != 0u);
        const float mag = kMag[(i * 3u + static_cast<size_t>(seed)) % 4u];
        out[i] = __float2half(neg ? -mag : mag);
    }
    return out;
}

struct TempDir {
    std::string path;
    explicit TempDir(const std::string& tag) {
        static int counter = 0;
        path = (std::filesystem::temp_directory_path() /
                ("nefon_qsa_lora_" + tag + "_" + std::to_string(static_cast<long long>(::getpid())) +
                 "_" + std::to_string(counter++))).string();
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

enum class Dtype { F32, F16, BF16 };

const char* dtype_name(Dtype dt) {
    switch (dt) {
        case Dtype::F32:  return "F32";
        case Dtype::F16:  return "F16";
        case Dtype::BF16: return "BF16";
    }
    return "F32";
}

void encode_values(const std::vector<float>& vals, Dtype dt, std::vector<uint8_t>& out) {
    out.clear();
    if (dt == Dtype::F32) {
        out.resize(vals.size() * sizeof(float));
        if (!vals.empty()) std::memcpy(out.data(), vals.data(), out.size());
        return;
    }
    out.resize(vals.size() * 2);
    for (size_t i = 0; i < vals.size(); ++i) {
        uint16_t bits = 0;
        if (dt == Dtype::F16) {
            bits = half_bits(__float2half(vals[i]));
        } else {
            uint32_t u = 0;
            std::memcpy(&u, &vals[i], sizeof(u));
            const uint32_t bias = 0x7fffu + ((u >> 16) & 1u);
            bits = static_cast<uint16_t>((u + bias) >> 16);
        }
        std::memcpy(out.data() + i * 2, &bits, 2);
    }
}

struct TensorSpec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

TensorSpec make_tensor(const std::string& name, std::vector<int64_t> shape, uint32_t seed, Dtype dt) {
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    std::vector<float> vals(n);
    for (size_t i = 0; i < n; ++i) vals[i] = sample_exact(i, seed);
    TensorSpec t;
    t.name = name;
    t.dtype = dtype_name(dt);
    t.shape = std::move(shape);
    encode_values(vals, dt, t.bytes);
    return t;
}

void write_safetensors(const std::string& path, const std::vector<TensorSpec>& tensors) {
    nlohmann::json header = nlohmann::json::object();
    size_t offset = 0;
    for (const auto& t : tensors) {
        header[t.name] = {
            {"dtype", t.dtype},
            {"shape", t.shape},
            {"data_offsets", {offset, offset + t.bytes.size()}}
        };
        offset += t.bytes.size();
    }
    const std::string hdr = header.dump();
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("test_qsa_lora: failed to create " + path);
    const uint64_t hdr_len = static_cast<uint64_t>(hdr.size());
    f.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& t : tensors) {
        if (!t.bytes.empty()) {
            f.write(reinterpret_cast<const char*>(t.bytes.data()),
                    static_cast<std::streamsize>(t.bytes.size()));
        }
    }
    if (!f) throw std::runtime_error("test_qsa_lora: failed to write " + path);
}

void write_adapter_config(const std::string& dir, int rank, float alpha,
                          bool use_rslora, bool use_dora) {
    nlohmann::json cfg = {
        {"peft_type", "LORA"},
        {"r", rank},
        {"lora_alpha", alpha},
        {"use_rslora", use_rslora},
        {"use_dora", use_dora},
        {"target_modules", {"q_proj", "k_proj", "v_proj", "o_proj"}}
    };
    const std::string path = dir + "/adapter_config.json";
    std::ofstream out(path);
    if (!out) throw std::runtime_error("test_qsa_lora: failed to create " + path);
    out << cfg.dump(2) << "\n";
}

struct AdapterLayout {
    int rank = 8;
    Dtype dtype = Dtype::F32;
    bool single_qsa_layer = false;
    bool swap_v_proj_b = false;
    int bad_q_a_rows = 0;
    bool add_non_qsa_extra = false;
};

std::vector<TensorSpec> build_adapter_tensors(const AdapterLayout& layout) {
    std::vector<TensorSpec> out;
    auto add_tensor = [&](int layer, int proj, const char* proj_name, const char* ab, int ab_idx,
                          int64_t rows, int64_t cols) {
        const std::string name = "base_model.model.model.language_model.layers." +
                                 std::to_string(layer) + ".self_attn." + proj_name +
                                 ".lora_" + ab + ".weight";
        out.push_back(make_tensor(name, {rows, cols},
                                  lora_tensor_seed(layer, proj, ab_idx), layout.dtype));
    };

    const int64_t rank = layout.rank;
    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        if (!ModelConfig::is_qsa_layer(l)) continue;
        if (layout.single_qsa_layer && l != 3) continue;
        const int64_t q_a_rows = layout.bad_q_a_rows > 0 ? layout.bad_q_a_rows : rank;

        add_tensor(l, 0, "q_proj", "A", 0, q_a_rows, ModelConfig::HIDDEN_SIZE);
        add_tensor(l, 0, "q_proj", "B", 1, ModelConfig::QSA_Q_OUT_DIM, rank);
        add_tensor(l, 1, "k_proj", "A", 0, rank, ModelConfig::HIDDEN_SIZE);
        add_tensor(l, 1, "k_proj", "B", 1, ModelConfig::QSA_KV_OUT_DIM, rank);
        add_tensor(l, 2, "v_proj", "A", 0, rank, ModelConfig::HIDDEN_SIZE);
        if (layout.swap_v_proj_b) {
            add_tensor(l, 2, "v_proj", "B", 1, rank, ModelConfig::QSA_KV_OUT_DIM);
        } else {
            add_tensor(l, 2, "v_proj", "B", 1, ModelConfig::QSA_KV_OUT_DIM, rank);
        }
        add_tensor(l, 3, "o_proj", "A", 0, rank, ModelConfig::QSA_O_IN_DIM);
        add_tensor(l, 3, "o_proj", "B", 1, ModelConfig::HIDDEN_SIZE, rank);
    }

    if (layout.add_non_qsa_extra) {
        const std::string extra = "base_model.model.model.language_model.layers.0."
                                  "linear_attn.in_proj_qkv.lora_A.weight";
        out.push_back(make_tensor(extra, {rank, ModelConfig::HIDDEN_SIZE}, 4242u, layout.dtype));
    }
    return out;
}

void write_adapter_files(const TempDir& dir, const AdapterLayout& layout,
                         float alpha, bool use_rslora, bool use_dora) {
    write_adapter_config(dir.path, layout.rank, alpha, use_rslora, use_dora);
    write_safetensors(dir.path + "/adapter_model.safetensors", build_adapter_tensors(layout));
}

template <typename Fn>
std::string capture_stderr(Fn&& fn) {
    std::fflush(stderr);
    FILE* tmp = std::tmpfile();
    if (!tmp) throw std::runtime_error("test_qsa_lora: tmpfile failed");
    const int saved = ::dup(fileno(stderr));
    if (saved < 0) {
        std::fclose(tmp);
        throw std::runtime_error("test_qsa_lora: dup(stderr) failed");
    }
    if (::dup2(fileno(tmp), fileno(stderr)) < 0) {
        ::close(saved);
        std::fclose(tmp);
        throw std::runtime_error("test_qsa_lora: dup2(stderr) failed");
    }
    try {
        fn();
    } catch (...) {
        std::fflush(stderr);
        ::dup2(saved, fileno(stderr));
        ::close(saved);
        std::fclose(tmp);
        throw;
    }
    std::fflush(stderr);
    ::dup2(saved, fileno(stderr));
    ::close(saved);
    std::rewind(tmp);
    std::string out;
    char buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), tmp)) > 0) out.append(buf, n);
    std::fclose(tmp);
    return out;
}

struct DevBuf {
    void* p = nullptr;
    DevBuf() = default;
    explicit DevBuf(size_t bytes) { alloc(bytes); }
    ~DevBuf() { release(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& other) noexcept : p(other.p) { other.p = nullptr; }
    DevBuf& operator=(DevBuf&& other) noexcept {
        if (this != &other) {
            release();
            p = other.p;
            other.p = nullptr;
        }
        return *this;
    }
    void alloc(size_t bytes) {
        release();
        HF_CUDA_CHECK(cudaMalloc(&p, bytes));
    }
    void release() {
        if (p != nullptr) {
            cudaFree(p);
            p = nullptr;
        }
    }
    template <typename T>
    T* ptr() const { return static_cast<T*>(p); }
};

template <typename T>
DevBuf upload_vector(const std::vector<T>& v) {
    DevBuf b(v.size() * sizeof(T));
    HF_CUDA_CHECK(cudaMemcpy(b.p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return b;
}

void upload_into(void* dst, const void* src, size_t bytes) {
    HF_CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

void download_from(void* dst, const void* src, size_t bytes) {
    HF_CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

// ---------------------------------------------------------------------------
// 1. load_peft_lora validation
// ---------------------------------------------------------------------------

std::vector<half> make_loader_suh() {
    return make_suh_half(static_cast<size_t>(ModelConfig::NUM_QSA_LAYERS) * ModelConfig::QSA_O_IN_DIM, 7u);
}

void setup_qsa_weights(Qwen4ModelWeights& w, half* d_suh) {
    for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
        w.layers[l].is_qsa = ModelConfig::is_qsa_layer(l);
        if (w.layers[l].is_qsa) {
            const int ord = ModelConfig::qsa_layer_ordinal(l);
            w.layers[l].qsa.o_proj.suh =
                d_suh + static_cast<size_t>(ord) * ModelConfig::QSA_O_IN_DIM;
        }
    }
}

size_t expected_lora_bytes(int rank) {
    const size_t per_layer =
        3ULL * static_cast<size_t>(rank) * ModelConfig::HIDDEN_SIZE +
        static_cast<size_t>(ModelConfig::QSA_Q_OUT_DIM) * static_cast<size_t>(rank) +
        2ULL * ModelConfig::QSA_KV_OUT_DIM * static_cast<size_t>(rank) +
        2ULL * static_cast<size_t>(rank) * ModelConfig::QSA_O_IN_DIM +
        static_cast<size_t>(ModelConfig::HIDDEN_SIZE) * static_cast<size_t>(rank);
    return static_cast<size_t>(ModelConfig::NUM_QSA_LAYERS) * per_layer * sizeof(half);
}

bool verify_scaled_b_tensors(const Qwen4ModelWeights& w, int layer, int rank, float eff_scale) {
    const auto& lw = w.layers[layer].qsa.lora;
    auto check_one = [&](const half* d_ptr, size_t n, int proj, int ab) -> bool {
        if (d_ptr == nullptr) return false;
        std::vector<half> host(n);
        if (cudaMemcpy(host.data(), d_ptr, n * sizeof(half), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            const float raw = sample_exact(i, lora_tensor_seed(layer, proj, ab));
            const half expected = __float2half(raw * eff_scale);
            if (half_bits(host[i]) != half_bits(expected)) return false;
        }
        return true;
    };

    return check_one(lw.q_B, static_cast<size_t>(ModelConfig::QSA_Q_OUT_DIM) * rank, 0, 1) &&
           check_one(lw.k_B, static_cast<size_t>(ModelConfig::QSA_KV_OUT_DIM) * rank, 1, 1) &&
           check_one(lw.v_B, static_cast<size_t>(ModelConfig::QSA_KV_OUT_DIM) * rank, 2, 1) &&
           check_one(lw.o_B, static_cast<size_t>(ModelConfig::HIDDEN_SIZE) * rank, 3, 1);
}

void test_loader_validation() {
    std::printf("-- load_peft_lora validation --\n");
    constexpr int rank = 8;
    constexpr float alpha = 4.0f;
    const size_t expected_bytes = expected_lora_bytes(rank);

    StaticGpuArena arena;
    arena.init(0, 64ULL << 20);
    const std::vector<half> h_suh = make_loader_suh();
    DevBuf d_suh = upload_vector(h_suh);

    auto make_weights = [&]() {
        auto w = std::make_unique<Qwen4ModelWeights>();
        setup_qsa_weights(*w, d_suh.ptr<half>());
        return w;
    };

    const Dtype dtypes[] = {Dtype::F32, Dtype::F16, Dtype::BF16};
    for (Dtype dt : dtypes) {
        TempDir dir("loader_dtype");
        AdapterLayout layout;
        layout.rank = rank;
        layout.dtype = dt;
        write_adapter_files(dir, layout, alpha, /*use_rslora=*/false, /*use_dora=*/false);

        auto w = make_weights();
        w->load_peft_lora(dir.path, 1.0f, arena, nullptr);

        bool layers_ok = true;
        for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
            if (!ModelConfig::is_qsa_layer(l)) continue;
            const auto& lw = w->layers[l].qsa.lora;
            if (lw.rank != rank || !lw.active() || lw.qkv_A == nullptr ||
                lw.q_B == nullptr || lw.k_B == nullptr || lw.v_B == nullptr ||
                lw.o_A == nullptr || lw.o_A_prerot == nullptr || lw.o_B == nullptr) {
                layers_ok = false;
            }
        }
        const std::string dn = dtype_name(dt);
        check(w->lora_rank == rank && w->total_lora_bytes == expected_bytes,
              std::string("load_peft_lora ") + dn + " rank=" + std::to_string(rank) +
              " total_lora_bytes=" + std::to_string(w->total_lora_bytes) +
              " expected=" + std::to_string(expected_bytes));
        check(layers_ok, std::string("load_peft_lora ") + dn + " activates all 10 QSA layers");
        check(verify_scaled_b_tensors(*w, 3, rank, alpha / static_cast<float>(rank)),
              std::string("load_peft_lora ") + dn + " applies alpha/r scaling to q/k/v/o B");
    }

    // rsLoRA scaling: alpha / sqrt(r) instead of alpha / r.
    {
        TempDir dir("loader_rslora");
        AdapterLayout layout;
        layout.rank = rank;
        layout.dtype = Dtype::F16;
        write_adapter_files(dir, layout, alpha, /*use_rslora=*/true, /*use_dora=*/false);
        auto w = make_weights();
        w->load_peft_lora(dir.path, 1.0f, arena, nullptr);
        const float eff = alpha / std::sqrt(static_cast<float>(rank));
        check(w->lora_rank == rank && w->total_lora_bytes == expected_bytes &&
              verify_scaled_b_tensors(*w, 3, rank, eff),
              "load_peft_lora use_rslora=true uses alpha/sqrt(r) scaling");
    }

    // DoRA rejection.
    {
        TempDir dir("loader_dora");
        AdapterLayout layout;
        layout.rank = rank;
        layout.dtype = Dtype::F16;
        layout.single_qsa_layer = true;
        write_adapter_files(dir, layout, alpha, /*use_rslora=*/false, /*use_dora=*/true);
        auto w = make_weights();
        bool threw = false;
        std::string msg;
        try {
            w->load_peft_lora(dir.path, 1.0f, arena, nullptr);
        } catch (const std::exception& e) {
            threw = true;
            msg = e.what();
        }
        const std::string expected_msg =
            "LoRA: DoRA adapters (use_dora=true) are not supported; please provide a standard LoRA/rsLoRA adapter";
        check(threw && msg == expected_msg,
              "load_peft_lora rejects use_dora=true with a clear error");
        check(w->lora_rank == 0 && w->total_lora_bytes == 0,
              "load_peft_lora leaves rank/bytes reset when DoRA is rejected");
    }

    // Swapped v_proj.lora_B shape: [rank, 512] instead of [512, rank].
    {
        TempDir dir("loader_swap_vb");
        AdapterLayout layout;
        layout.rank = rank;
        layout.dtype = Dtype::F32;
        layout.single_qsa_layer = true;
        layout.swap_v_proj_b = true;
        write_adapter_files(dir, layout, alpha, /*use_rslora=*/false, /*use_dora=*/false);
        auto w = make_weights();
        bool threw = false;
        std::string msg;
        try {
            w->load_peft_lora(dir.path, 1.0f, arena, nullptr);
        } catch (const std::exception& e) {
            threw = true;
            msg = e.what();
        }
        check(threw && msg.find("shape mismatch") != std::string::npos &&
              msg.find("v_proj.lora_B") != std::string::npos,
              "load_peft_lora rejects swapped v_proj.lora_B shape");
    }

    // Generic mismatched shape: q_proj.lora_A rows do not match adapter rank.
    {
        TempDir dir("loader_bad_qa");
        AdapterLayout layout;
        layout.rank = rank;
        layout.dtype = Dtype::F32;
        layout.single_qsa_layer = true;
        layout.bad_q_a_rows = rank - 2;
        write_adapter_files(dir, layout, alpha, /*use_rslora=*/false, /*use_dora=*/false);
        auto w = make_weights();
        bool threw = false;
        std::string msg;
        try {
            w->load_peft_lora(dir.path, 1.0f, arena, nullptr);
        } catch (const std::exception& e) {
            threw = true;
            msg = e.what();
        }
        check(threw && msg.find("shape mismatch") != std::string::npos &&
              msg.find("q_proj.lora_A") != std::string::npos,
              "load_peft_lora rejects mismatched q_proj.lora_A shape");
    }

    // Full-model adapter with extra non-QSA LoRA tensors must warn on stderr.
    {
        TempDir dir("loader_non_qsa");
        AdapterLayout layout;
        layout.rank = rank;
        layout.dtype = Dtype::F16;
        layout.add_non_qsa_extra = true;
        write_adapter_files(dir, layout, alpha, /*use_rslora=*/false, /*use_dora=*/false);
        auto w = make_weights();
        bool threw = false;
        std::string log;
        try {
            log = capture_stderr([&]() {
                w->load_peft_lora(dir.path, 1.0f, arena, nullptr);
            });
        } catch (const std::exception& e) {
            threw = true;
            log = e.what();
        }
        const std::string warning =
            "[LoRA] Warning: skipped 1 unsupported LoRA tensors "
            "(only QSA self_attn q/k/v/o_proj and mlp.shared_expert gate/up/down_proj adapters are applied)";
        check(!threw && w->lora_rank == rank && w->total_lora_bytes == expected_bytes &&
              log.find(warning) != std::string::npos &&
              log.find("qsa_layers=10") != std::string::npos,
              "full-model adapter applies QSA layers and logs skipped unsupported warning");
    }

    arena.release();
}

// ---------------------------------------------------------------------------
// 2. CPU WHT-128 pre-rotation identity
// ---------------------------------------------------------------------------

void test_cpu_wht_prerotation_identity() {
    std::printf("-- CPU WHT-128 pre-rotation identity --\n");
    constexpr int D = ModelConfig::QSA_O_IN_DIM; // 4096
    std::mt19937 rng(0x51A7u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> sign_dist(0, 1);
    std::uniform_int_distribution<int> mag_dist(1, 4);

    std::vector<float> a(D);
    for (float& x : a) x = dist(rng);
    std::vector<float> suh(D);
    for (int i = 0; i < D; ++i) {
        const float mag = 0.25f * static_cast<float>(mag_dist(rng));
        suh[i] = sign_dist(rng) ? -mag : mag;
    }

    std::vector<float> rot_a(D);
    for (int b = 0; b < D; b += 128) {
        for (int c = 0; c < 128; ++c) rot_a[b + c] = suh[b + c] * a[b + c];
        wht128_block_inplace(rot_a.data() + b);
    }

    constexpr int ROWS = 8;
    std::vector<float> oa(static_cast<size_t>(ROWS) * D);
    for (float& x : oa) x = dist(rng);

    double max_rel = 0.0;
    for (int r = 0; r < ROWS; ++r) {
        const float* row = oa.data() + static_cast<size_t>(r) * D;
        std::vector<float> prerot(D);
        for (int b = 0; b < D; b += 128) {
            for (int c = 0; c < 128; ++c) prerot[b + c] = row[b + c] / suh[b + c];
            wht128_block_inplace(prerot.data() + b);
        }
        double dot_prerot = 0.0;
        double dot_raw = 0.0;
        for (int i = 0; i < D; ++i) {
            dot_prerot += static_cast<double>(prerot[i]) * static_cast<double>(rot_a[i]);
            dot_raw += static_cast<double>(row[i]) * static_cast<double>(a[i]);
        }
        const double rel = std::fabs(dot_prerot - dot_raw) /
                           std::max(1.0, std::fabs(dot_raw));
        max_rel = std::max(max_rel, rel);
    }
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%.3g", max_rel);
    check(max_rel < 1e-4,
          std::string("CPU WHT-128 pre-rotation identity rel_err=") + buf + " < 1e-4");
}

// ---------------------------------------------------------------------------
// 3. GPU kernel numerical parity
// ---------------------------------------------------------------------------

struct QkvCpuRef {
    std::vector<float> qg;
    std::vector<float> k;
    std::vector<float> v;
};

QkvCpuRef cpu_qkv_ref(const std::vector<half>& x, int M,
                      const std::vector<half>& qkv_A,
                      const std::vector<half>& q_B,
                      const std::vector<half>& k_B,
                      const std::vector<half>& v_B,
                      int R,
                      const std::vector<float>& base_qg,
                      const std::vector<float>& base_k,
                      const std::vector<float>& base_v) {
    constexpr int H = ModelConfig::HIDDEN_SIZE;
    constexpr int QD = ModelConfig::QSA_Q_OUT_DIM;
    constexpr int KVD = ModelConfig::QSA_KV_OUT_DIM;
    const int R3 = 3 * R;

    std::vector<half> h(static_cast<size_t>(M) * R3);
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < R3; ++r) {
            float acc = 0.0f;
            const half* xr = x.data() + static_cast<size_t>(m) * H;
            const half* ar = qkv_A.data() + static_cast<size_t>(r) * H;
            for (int k = 0; k < H; ++k) {
                acc += __half2float(xr[k]) * __half2float(ar[k]);
            }
            h[static_cast<size_t>(m) * R3 + r] = __float2half(acc);
        }
    }

    QkvCpuRef ref;
    ref.qg.resize(static_cast<size_t>(M) * QD);
    ref.k.resize(static_cast<size_t>(M) * KVD);
    ref.v.resize(static_cast<size_t>(M) * KVD);
    for (int m = 0; m < M; ++m) {
        const half* hm = h.data() + static_cast<size_t>(m) * R3;
        for (int col = 0; col < QD; ++col) {
            float acc = 0.0f;
            const half* br = q_B.data() + static_cast<size_t>(col) * R;
            for (int r = 0; r < R; ++r) acc += __half2float(hm[r]) * __half2float(br[r]);
            ref.qg[static_cast<size_t>(m) * QD + col] =
                base_qg[static_cast<size_t>(m) * QD + col] + acc;
        }
        for (int col = 0; col < KVD; ++col) {
            float acc_k = 0.0f;
            float acc_v = 0.0f;
            const half* kbr = k_B.data() + static_cast<size_t>(col) * R;
            const half* vbr = v_B.data() + static_cast<size_t>(col) * R;
            for (int r = 0; r < R; ++r) {
                acc_k += __half2float(hm[R + r]) * __half2float(kbr[r]);
                acc_v += __half2float(hm[2 * R + r]) * __half2float(vbr[r]);
            }
            ref.k[static_cast<size_t>(m) * KVD + col] =
                base_k[static_cast<size_t>(m) * KVD + col] + acc_k;
            ref.v[static_cast<size_t>(m) * KVD + col] =
                base_v[static_cast<size_t>(m) * KVD + col] + acc_v;
        }
    }
    return ref;
}

std::vector<float> cpu_o_ref_contrib(const std::vector<half>& a_raw, int M,
                                     const std::vector<float>& oA_f,
                                     const std::vector<half>& oB_h, int R) {
    constexpr int OIN = ModelConfig::QSA_O_IN_DIM;
    constexpr int H = ModelConfig::HIDDEN_SIZE;
    std::vector<half> h(static_cast<size_t>(M) * R);
    for (int m = 0; m < M; ++m) {
        const half* ar = a_raw.data() + static_cast<size_t>(m) * OIN;
        for (int r = 0; r < R; ++r) {
            float acc = 0.0f;
            const float* wr = oA_f.data() + static_cast<size_t>(r) * OIN;
            for (int c = 0; c < OIN; ++c) {
                acc += __half2float(ar[c]) * wr[c];
            }
            h[static_cast<size_t>(m) * R + r] = __float2half(acc);
        }
    }
    std::vector<float> out(static_cast<size_t>(M) * H, 0.0f);
    for (int m = 0; m < M; ++m) {
        const half* hm = h.data() + static_cast<size_t>(m) * R;
        for (int col = 0; col < H; ++col) {
            float acc = 0.0f;
            const half* br = oB_h.data() + static_cast<size_t>(col) * R;
            for (int r = 0; r < R; ++r) acc += __half2float(hm[r]) * __half2float(br[r]);
            out[static_cast<size_t>(m) * H + col] = acc;
        }
    }
    return out;
}

bool close_vectors(const std::vector<float>& got, const std::vector<float>& ref,
                   float tol_abs, float tol_rel, float& max_err) {
    max_err = 1e30f;
    if (got.size() != ref.size()) return false;
    float max_ref = 0.0f;
    max_err = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return false;
        const float d = std::fabs(got[i] - ref[i]);
        if (d > max_err) max_err = d;
        const float ar = std::fabs(ref[i]);
        if (ar > max_ref) max_ref = ar;
    }
    return max_err <= tol_abs + tol_rel * max_ref;
}

void test_gpu_lora_parity() {
    std::printf("-- QSA LoRA GPU kernel parity --\n");
    cublasHandle_t handle = nullptr;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("test_qsa_lora: cublasCreate failed");
    }
    struct HandleGuard {
        cublasHandle_t h;
        ~HandleGuard() { if (h != nullptr) cublasDestroy(h); }
    } handle_guard{handle};

    DevBuf d_scratch(4ULL << 20);
    constexpr int Mmax = 32;
    constexpr int H = ModelConfig::HIDDEN_SIZE;
    constexpr int QD = ModelConfig::QSA_Q_OUT_DIM;
    constexpr int KVD = ModelConfig::QSA_KV_OUT_DIM;
    constexpr int OIN = ModelConfig::QSA_O_IN_DIM;

    for (int R : {32, 12}) {
        const int R3 = 3 * R;
        auto make_half_vec = [](size_t n, uint32_t seed) {
            std::vector<half> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = __float2half(sample_exact(i, seed));
            return v;
        };
        std::vector<half> qkv_A_h = make_half_vec(static_cast<size_t>(R3) * H, 11u);
        std::vector<half> q_B_h = make_half_vec(static_cast<size_t>(QD) * R, 12u);
        std::vector<half> k_B_h = make_half_vec(static_cast<size_t>(KVD) * R, 13u);
        std::vector<half> v_B_h = make_half_vec(static_cast<size_t>(KVD) * R, 14u);
        std::vector<float> oA_f(static_cast<size_t>(R) * OIN);
        for (size_t i = 0; i < oA_f.size(); ++i) oA_f[i] = sample_exact(i, 31u);
        std::vector<half> oA_h(oA_f.size());
        for (size_t i = 0; i < oA_f.size(); ++i) oA_h[i] = __float2half(oA_f[i]);
        std::vector<half> oB_h = make_half_vec(static_cast<size_t>(H) * R, 32u);

        const std::vector<half> suh_h = make_suh_half(OIN, 5u);
        std::vector<half> oA_prerot_h(oA_f.size());
        std::vector<float> block(128);
        for (int r = 0; r < R; ++r) {
            for (int b = 0; b < OIN; b += 128) {
                for (int c = 0; c < 128; ++c) {
                    const size_t idx = static_cast<size_t>(b + c);
                    block[c] = oA_f[static_cast<size_t>(r) * OIN + idx] /
                               __half2float(suh_h[idx]);
                }
                wht128_block_inplace(block.data());
                for (int c = 0; c < 128; ++c) {
                    oA_prerot_h[static_cast<size_t>(r) * OIN + static_cast<size_t>(b + c)] =
                        __float2half(block[c]);
                }
            }
        }

        std::vector<half> x_h = make_half_vec(static_cast<size_t>(Mmax) * H, 101u);
        std::vector<half> a_raw_h = make_half_vec(static_cast<size_t>(Mmax) * OIN, 202u);
        std::vector<half> a_rot_h(static_cast<size_t>(Mmax) * OIN);
        for (int m = 0; m < Mmax; ++m) {
            for (int b = 0; b < OIN; b += 128) {
                for (int c = 0; c < 128; ++c) {
                    const size_t idx = static_cast<size_t>(m) * OIN +
                                       static_cast<size_t>(b + c);
                    const float prod = __half2float(a_raw_h[idx]) *
                                       __half2float(suh_h[static_cast<size_t>(b + c)]);
                    block[c] = __half2float(__float2half(prod));
                }
                wht128_block_inplace(block.data());
                for (int c = 0; c < 128; ++c) {
                    const size_t idx = static_cast<size_t>(m) * OIN +
                                       static_cast<size_t>(b + c);
                    a_rot_h[idx] = __float2half(block[c]);
                }
            }
        }

        DevBuf d_qkvA = upload_vector(qkv_A_h);
        DevBuf d_qB = upload_vector(q_B_h);
        DevBuf d_kB = upload_vector(k_B_h);
        DevBuf d_vB = upload_vector(v_B_h);
        DevBuf d_oA = upload_vector(oA_h);
        DevBuf d_oAp = upload_vector(oA_prerot_h);
        DevBuf d_oB = upload_vector(oB_h);
        DevBuf d_x = upload_vector(x_h);
        DevBuf d_araw = upload_vector(a_raw_h);
        DevBuf d_arot = upload_vector(a_rot_h);
        DevBuf d_qg(static_cast<size_t>(Mmax) * QD * sizeof(float));
        DevBuf d_k(static_cast<size_t>(Mmax) * KVD * sizeof(float));
        DevBuf d_v(static_cast<size_t>(Mmax) * KVD * sizeof(float));
        DevBuf d_out(static_cast<size_t>(Mmax) * H * sizeof(float));

        QsaLoraWeights lora{};
        lora.rank = R;
        lora.qkv_A = d_qkvA.ptr<half>();
        lora.q_B = d_qB.ptr<half>();
        lora.k_B = d_kB.ptr<half>();
        lora.v_B = d_vB.ptr<half>();
        lora.o_A = d_oA.ptr<half>();
        lora.o_A_prerot = d_oAp.ptr<half>();
        lora.o_B = d_oB.ptr<half>();

        const int kMs[] = {1, 2, 4, 8, 17, 32};
        for (int M : kMs) {
            // ----- QKV LoRA: small / batch (M<=8) and cublas (M=17,32) -----
            std::vector<float> base_qg(static_cast<size_t>(M) * QD);
            std::vector<float> base_k(static_cast<size_t>(M) * KVD);
            std::vector<float> base_v(static_cast<size_t>(M) * KVD);
            for (size_t i = 0; i < base_qg.size(); ++i) base_qg[i] = sample_exact(i, 501u);
            for (size_t i = 0; i < base_k.size(); ++i) base_k[i] = sample_exact(i, 502u);
            for (size_t i = 0; i < base_v.size(); ++i) base_v[i] = sample_exact(i, 503u);

            const QkvCpuRef ref = cpu_qkv_ref(x_h, M, qkv_A_h, q_B_h, k_B_h, v_B_h, R,
                                              base_qg, base_k, base_v);
            const int npaths = (M <= 8) ? 2 : 1;
            for (int qg_null = 0; qg_null < 2; ++qg_null) {
                for (int pi = 0; pi < npaths; ++pi) {
                    if (!qg_null) {
                        upload_into(d_qg.p, base_qg.data(), base_qg.size() * sizeof(float));
                    }
                    upload_into(d_k.p, base_k.data(), base_k.size() * sizeof(float));
                    upload_into(d_v.p, base_v.data(), base_v.size() * sizeof(float));
                    float* qg_dev = qg_null ? nullptr : d_qg.ptr<float>();

                    const char* path_name = nullptr;
                    if (M <= 8) {
                        if (pi == 0) {
                            path_name = "small";
                            launch_qsa_lora_qkv_add(d_x.ptr<half>(), lora, qg_dev,
                                                    d_k.ptr<float>(), d_v.ptr<float>(),
                                                    d_scratch.p, M, handle, 0,
                                                    /*force_batch_mode=*/0);
                        } else {
                            path_name = "batch";
                            launch_qsa_lora_qkv_add(d_x.ptr<half>(), lora, qg_dev,
                                                    d_k.ptr<float>(), d_v.ptr<float>(),
                                                    d_scratch.p, M, handle, 0,
                                                    /*force_batch_mode=*/1);
                        }
                    } else {
                        path_name = "cublas";
                        launch_qsa_lora_qkv_add(d_x.ptr<half>(), lora, qg_dev,
                                                d_k.ptr<float>(), d_v.ptr<float>(),
                                                d_scratch.p, M, handle, 0);
                    }
                    HF_CUDA_CHECK(cudaDeviceSynchronize());

                    std::vector<float> got_k(static_cast<size_t>(M) * KVD);
                    std::vector<float> got_v(static_cast<size_t>(M) * KVD);
                    download_from(got_k.data(), d_k.p, got_k.size() * sizeof(float));
                    download_from(got_v.data(), d_v.p, got_v.size() * sizeof(float));

                    float err_k = 0.0f, err_v = 0.0f, err_q = 0.0f;
                    bool ok = close_vectors(got_k, ref.k, 5e-4f, 5e-4f, err_k);
                    ok = close_vectors(got_v, ref.v, 5e-4f, 5e-4f, err_v) && ok;
                    if (!qg_null) {
                        std::vector<float> got_qg(static_cast<size_t>(M) * QD);
                        download_from(got_qg.data(), d_qg.p, got_qg.size() * sizeof(float));
                        ok = close_vectors(got_qg, ref.qg, 5e-4f, 5e-4f, err_q) && ok;
                    }
                    const float max_err = std::max({err_k, err_v, err_q});
                    char ebuf[64];
                    std::snprintf(ebuf, sizeof(ebuf), "%.3g", max_err);
                    const std::string label =
                        "QKV R=" + std::to_string(R) + " M=" + std::to_string(M) +
                        " qg=" + (qg_null ? "null" : "ptr") + " path=" + path_name +
                        " CPU_ref max_err=" + ebuf;
                    check(ok, label);
                }
            }

            // ----- o_proj LoRA: raw vs prerotated, all three paths -----
            std::vector<float> base_o(static_cast<size_t>(M) * H);
            for (size_t i = 0; i < base_o.size(); ++i) base_o[i] = sample_exact(i, 777u);
            const std::vector<float> contrib =
                cpu_o_ref_contrib(a_raw_h, M, oA_f, oB_h, R);
            std::vector<float> ref_o(static_cast<size_t>(M) * H);
            for (size_t i = 0; i < ref_o.size(); ++i) ref_o[i] = base_o[i] + contrib[i];

            std::vector<std::vector<float>> raw_outputs(npaths);
            for (int prerot = 0; prerot < 2; ++prerot) {
                for (int pi = 0; pi < npaths; ++pi) {
                    upload_into(d_out.p, base_o.data(), base_o.size() * sizeof(float));
                    const half* in_ptr = prerot ? d_arot.ptr<half>() : d_araw.ptr<half>();
                    const bool use_prerot = (prerot != 0);
                    const char* path_name = nullptr;
                    if (M <= 8) {
                        if (pi == 0) {
                            path_name = "small";
                            launch_qsa_lora_o_add(in_ptr, lora, use_prerot,
                                                  d_out.ptr<float>(), d_scratch.p, M, handle, 0,
                                                  /*force_batch_mode=*/0);
                        } else {
                            path_name = "batch";
                            launch_qsa_lora_o_add(in_ptr, lora, use_prerot,
                                                  d_out.ptr<float>(), d_scratch.p, M, handle, 0,
                                                  /*force_batch_mode=*/1);
                        }
                    } else {
                        path_name = "cublas";
                        launch_qsa_lora_o_add(in_ptr, lora, use_prerot,
                                              d_out.ptr<float>(), d_scratch.p, M, handle, 0);
                    }
                    HF_CUDA_CHECK(cudaDeviceSynchronize());

                    std::vector<float> got(static_cast<size_t>(M) * H);
                    download_from(got.data(), d_out.p, got.size() * sizeof(float));

                    float max_err = 0.0f;
                    const float tol = use_prerot ? 5e-3f : 5e-4f;
                    const bool ok = close_vectors(got, ref_o, tol, tol, max_err);
                    char ebuf[64];
                    std::snprintf(ebuf, sizeof(ebuf), "%.3g", max_err);
                    const std::string label =
                        "O R=" + std::to_string(R) + " M=" + std::to_string(M) +
                        " mode=" + (use_prerot ? "prerot" : "raw") +
                        " path=" + path_name + " CPU_ref max_err=" + ebuf;
                    check(ok, label);

                    if (!use_prerot) {
                        raw_outputs[pi] = got;
                    } else {
                        float cross_err = 0.0f;
                        const bool cross_ok =
                            close_vectors(got, raw_outputs[pi], 5e-3f, 5e-3f, cross_err);
                        char cbuf[64];
                        std::snprintf(cbuf, sizeof(cbuf), "%.3g", cross_err);
                        check(cross_ok,
                              "O R=" + std::to_string(R) + " M=" + std::to_string(M) +
                              " path=" + path_name +
                              " prerot vs raw max_err=" + cbuf);
                    }
                }
            }
        }
    }
}

} // namespace

int main() {
    std::printf("== qsa lora ==\n");
    try {
        test_cpu_wht_prerotation_identity();
        test_loader_validation();
        test_gpu_lora_parity();
    } catch (const std::exception& e) {
        ++g_fail;
        std::printf("  [FAIL] uncaught exception: %s\n", e.what());
    }
    std::printf("== qsa lora: %s (%d passed, %d failed) ==\n",
                g_fail == 0 ? "PASSED" : "FAILED", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
