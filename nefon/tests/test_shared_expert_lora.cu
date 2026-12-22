// GPU parity and loader unit tests for PEFT Shared-Expert LoRA (CUDA + HIP).
//
// Covers:
//   1. load_peft_lora validation for Shared-Expert LoRA across all 40 layers
//      (standalone shared-expert adapter, combined QSA + shared-expert adapter,
//      F32/F16/BF16, prefix variants, alpha_pattern, rsLoRA, partial-layer error,
//      and unsupported-tensor warning).
//   2. rank=0 bit-exact baseline parity across M=1, M=4, M=32 (single-stream & dual-stream).
//   3. Full rank=32 and rank=64 synthetic MoE + SharedExpLoraWeights vs CPU FP32 reference
//      across M=1, M=4, M=32 (single-stream, dual-stream, portable kernels & cuBLAS/hipBLAS):
//      max_abs_diff < 5e-3, cosine > 0.99999, finite and nonzero.
//   4. Pure-LoRA (zeroed EXL3 svh) end-to-end vs analytical CPU FP32 reference across M=1, 4, 32
//      verifying exact SiLU(d_gate) * d_up -> d_down * sigmoid(shared_expert_gate) with zero
//      double-counting.
//
// Needs a CUDA/HIP GPU; does not load model weights.
// Exit code: 0 = all checks passed, 1 = at least one check failed.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include "arena_allocator.cuh"
#include "kernel_contract.cuh"
#include "model_weights.cuh"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

using namespace hf;

namespace {

constexpr int kHidden = ModelConfig::HIDDEN_SIZE;              // 2048
constexpr int kExpertSlots = 16;                               // router constrains Top-8 inside slots 0..15
constexpr int kInter = ModelConfig::MOE_INTERMEDIATE;          // 512
constexpr int kSharedInter = ModelConfig::SHARED_INTERMEDIATE; // 512
constexpr size_t kExpertTrellisWords = MoEWeights::EXPERT_TRELLIS_U16_STRIDE;
constexpr size_t kSharedTrellisWords =
    static_cast<size_t>(kHidden / 16) * static_cast<size_t>(kSharedInter / 16) * 16ULL * 6ULL;

int g_pass = 0;
int g_fail = 0;

void check(bool condition, const std::string& label) {
    if (condition) {
        ++g_pass;
        std::printf("  [ok]   %s\n", label.c_str());
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", label.c_str());
    }
}

uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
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

uint16_t half_bits(half h) {
    uint16_t b = 0;
    std::memcpy(&b, &h, sizeof(b));
    return b;
}

// Small dyadic fractions exact in F32, F16, and BF16 for loader checks.
float sample_exact(size_t i, uint32_t seed) {
    static const float kVals[5] = {-0.25f, -0.125f, 0.0f, 0.125f, 0.25f};
    const uint32_t x = hash_u32(static_cast<uint32_t>(i) * 0x9E3779B1u + seed * 0x85EBCA6Bu);
    return kVals[x % 5u];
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

struct TempDir {
    std::string path;
    explicit TempDir(const std::string& tag) {
        static int counter = 0;
        path = (std::filesystem::temp_directory_path() /
                ("nefon_sh_lora_" + tag + "_" + std::to_string(static_cast<long long>(::getpid())) +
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

struct TensorSpec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

TensorSpec make_exact_tensor(const std::string& name, std::vector<int64_t> shape,
                             uint32_t seed, const std::string& dtype) {
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    std::vector<float> vals(n);
    for (size_t i = 0; i < n; ++i) vals[i] = sample_exact(i, seed);

    TensorSpec t;
    t.name = name;
    t.dtype = dtype;
    t.shape = std::move(shape);
    if (dtype == "F32") {
        t.bytes.resize(n * sizeof(float));
        std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
    } else if (dtype == "F16") {
        t.bytes.resize(n * 2);
        for (size_t i = 0; i < n; ++i) {
            const uint16_t b = half_bits(__float2half(vals[i]));
            std::memcpy(t.bytes.data() + i * 2, &b, 2);
        }
    } else { // BF16
        t.bytes.resize(n * 2);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &vals[i], sizeof(u));
            const uint32_t bias = 0x7fffu + ((u >> 16) & 1u);
            const uint16_t b = static_cast<uint16_t>((u + bias) >> 16);
            std::memcpy(t.bytes.data() + i * 2, &b, 2);
        }
    }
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
    if (!f) throw std::runtime_error("test_shared_expert_lora: failed to create " + path);
    const uint64_t hdr_len = static_cast<uint64_t>(hdr.size());
    f.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& t : tensors) {
        if (!t.bytes.empty()) {
            f.write(reinterpret_cast<const char*>(t.bytes.data()),
                    static_cast<std::streamsize>(t.bytes.size()));
        }
    }
    if (!f) throw std::runtime_error("test_shared_expert_lora: failed to write " + path);
}

template <typename Fn>
std::string capture_stderr(Fn&& fn) {
    std::fflush(stderr);
    FILE* tmp = std::tmpfile();
    if (!tmp) throw std::runtime_error("test_shared_expert_lora: tmpfile failed");
    const int saved = ::dup(fileno(stderr));
    if (saved < 0) {
        std::fclose(tmp);
        throw std::runtime_error("test_shared_expert_lora: dup(stderr) failed");
    }
    if (::dup2(fileno(tmp), fileno(stderr)) < 0) {
        ::close(saved);
        std::fclose(tmp);
        throw std::runtime_error("test_shared_expert_lora: dup2(stderr) failed");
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

// ---------------------------------------------------------------------------
// 1. PEFT Shared-Expert LoRA loader tests
// ---------------------------------------------------------------------------
void test_loader_shared_expert() {
    std::printf("-- load_peft_lora shared_expert validation --\n");
    constexpr int rank = 8;
    constexpr float alpha = 16.0f;
    constexpr float user_scale = 0.5f;

    StaticGpuArena arena;
    arena.init(0, 128ULL << 20);

    DeviceBuffer<half> d_suh(static_cast<size_t>(ModelConfig::NUM_QSA_LAYERS) * ModelConfig::QSA_O_IN_DIM);
    d_suh.upload(make_f16(static_cast<size_t>(ModelConfig::NUM_QSA_LAYERS) * ModelConfig::QSA_O_IN_DIM, 77u, 1.0f));

    auto make_weights = [&]() {
        auto w = std::make_unique<Qwen4ModelWeights>();
        for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
            w->layers[l].is_qsa = ModelConfig::is_qsa_layer(l);
            if (w->layers[l].is_qsa) {
                const int ord = ModelConfig::qsa_layer_ordinal(l);
                w->layers[l].qsa.o_proj.suh =
                    d_suh.ptr + static_cast<size_t>(ord) * ModelConfig::QSA_O_IN_DIM;
            }
        }
        return w;
    };

    const size_t expected_sh_layer_bytes =
        (2ULL * rank * kHidden +
         2ULL * kSharedInter * rank +
         static_cast<size_t>(rank) * kSharedInter +
         static_cast<size_t>(kHidden) * rank) * sizeof(half);
    const size_t expected_sh_total_bytes =
        static_cast<size_t>(ModelConfig::NUM_LAYERS) * expected_sh_layer_bytes;

    // 1a. Shared-expert-only adapter across all 40 layers with different prefixes and dtypes.
    const std::pair<const char*, const char*> cases[] = {
        {"base_model.model.model.language_model.", "F16"},
        {"model.language_model.", "BF16"},
        {"model.", "F32"},
    };
    for (const auto& [pfx, dt] : cases) {
        TempDir dir("sh_only");
        nlohmann::json cfg = {
            {"peft_type", "LORA"},
            {"r", rank},
            {"lora_alpha", alpha},
            {"use_rslora", false},
            {"use_dora", false},
            {"alpha_pattern", {{"down_proj", 8.0f}}}
        };
        {
            std::ofstream ofs(dir.path + "/adapter_config.json");
            ofs << cfg.dump(2) << "\n";
        }
        std::vector<TensorSpec> tensors;
        for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
            const std::string base = std::string(pfx) + "layers." + std::to_string(l) + ".mlp.shared_expert.";
            tensors.push_back(make_exact_tensor(base + "gate_proj.lora_A.weight", {rank, kHidden}, l * 19u + 1u, dt));
            tensors.push_back(make_exact_tensor(base + "gate_proj.lora_B.weight", {kSharedInter, rank}, l * 19u + 2u, dt));
            tensors.push_back(make_exact_tensor(base + "up_proj.lora_A.weight",   {rank, kHidden}, l * 19u + 3u, dt));
            tensors.push_back(make_exact_tensor(base + "up_proj.lora_B.weight",   {kSharedInter, rank}, l * 19u + 4u, dt));
            tensors.push_back(make_exact_tensor(base + "down_proj.lora_A.weight", {rank, kSharedInter}, l * 19u + 5u, dt));
            tensors.push_back(make_exact_tensor(base + "down_proj.lora_B.weight", {kHidden, rank}, l * 19u + 6u, dt));
        }
        write_safetensors(dir.path + "/adapter_model.safetensors", tensors);

        auto w = make_weights();
        const std::string log = capture_stderr([&]() {
            w->load_peft_lora(dir.path, user_scale, arena, nullptr);
        });

        bool all_active = true;
        for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
            const auto& slw = w->layers[l].moe.shared_lora;
            if (!slw.active() || slw.rank != rank) all_active = false;
            if (w->layers[l].qsa.lora.active()) all_active = false;
        }
        // Check scaling: gate_B uses global alpha=16 -> eff=1.0; down_B uses alpha_pattern=8 -> eff=0.5.
        bool scale_ok = true;
        {
            const auto& slw = w->layers[0].moe.shared_lora;
            std::vector<half> h_gB(static_cast<size_t>(kSharedInter) * rank);
            std::vector<half> h_dB(static_cast<size_t>(kHidden) * rank);
            HF_CUDA_CHECK(cudaMemcpy(h_gB.data(), slw.gate_B, h_gB.size() * sizeof(half), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_dB.data(), slw.down_B, h_dB.size() * sizeof(half), cudaMemcpyDeviceToHost));
            const float eff_g = user_scale * (alpha / static_cast<float>(rank));
            const float eff_d = user_scale * (8.0f / static_cast<float>(rank));
            for (size_t i = 0; i < h_gB.size(); ++i) {
                if (half_bits(h_gB[i]) != half_bits(__float2half(sample_exact(i, 2u) * eff_g))) {
                    scale_ok = false;
                    break;
                }
            }
            for (size_t i = 0; i < h_dB.size(); ++i) {
                if (half_bits(h_dB[i]) != half_bits(__float2half(sample_exact(i, 6u) * eff_d))) {
                    scale_ok = false;
                    break;
                }
            }
        }
        check(all_active && w->lora_rank == rank && w->total_lora_bytes == expected_sh_total_bytes &&
              scale_ok && log.find("qsa_layers=0 shared_layers=40") != std::string::npos,
              std::string("load_peft_lora shared_expert-only prefix='") + pfx + "' dtype=" + dt);
    }

    // 1b. Partial shared_expert layer must throw a clear error.
    {
        TempDir dir("sh_partial");
        nlohmann::json cfg = {{"peft_type", "LORA"}, {"r", rank}, {"lora_alpha", alpha}};
        {
            std::ofstream ofs(dir.path + "/adapter_config.json");
            ofs << cfg.dump(2) << "\n";
        }
        std::vector<TensorSpec> tensors = {
            make_exact_tensor("model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight", {rank, kHidden}, 1u, "F16"),
            make_exact_tensor("model.layers.0.mlp.shared_expert.gate_proj.lora_B.weight", {kSharedInter, rank}, 2u, "F16"),
        };
        write_safetensors(dir.path + "/adapter_model.safetensors", tensors);

        auto w = make_weights();
        bool threw = false;
        std::string msg;
        try {
            w->load_peft_lora(dir.path, 1.0f, arena, nullptr);
        } catch (const std::exception& e) {
            threw = true;
            msg = e.what();
        }
        check(threw && msg.find("partial shared_expert") != std::string::npos,
              "load_peft_lora rejects partial shared_expert layer");
    }

    // 1c. Combined QSA (10 layers) + Shared-Expert (40 layers) + 1 unsupported GDN tensor.
    {
        TempDir dir("combined_qsa_sh");
        nlohmann::json cfg = {
            {"peft_type", "LORA"},
            {"r", rank},
            {"lora_alpha", alpha},
            {"use_rslora", true},
            {"use_dora", false}
        };
        {
            std::ofstream ofs(dir.path + "/adapter_config.json");
            ofs << cfg.dump(2) << "\n";
        }
        std::vector<TensorSpec> tensors;
        for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
            const std::string lp = "base_model.model.model.language_model.layers." + std::to_string(l);
            if (ModelConfig::is_qsa_layer(l)) {
                const std::string qp = lp + ".self_attn.";
                tensors.push_back(make_exact_tensor(qp + "q_proj.lora_A.weight", {rank, kHidden}, l * 31u + 1u, "F16"));
                tensors.push_back(make_exact_tensor(qp + "q_proj.lora_B.weight", {ModelConfig::QSA_Q_OUT_DIM, rank}, l * 31u + 2u, "F16"));
                tensors.push_back(make_exact_tensor(qp + "k_proj.lora_A.weight", {rank, kHidden}, l * 31u + 3u, "F16"));
                tensors.push_back(make_exact_tensor(qp + "k_proj.lora_B.weight", {ModelConfig::QSA_KV_OUT_DIM, rank}, l * 31u + 4u, "F16"));
                tensors.push_back(make_exact_tensor(qp + "v_proj.lora_A.weight", {rank, kHidden}, l * 31u + 5u, "F16"));
                tensors.push_back(make_exact_tensor(qp + "v_proj.lora_B.weight", {ModelConfig::QSA_KV_OUT_DIM, rank}, l * 31u + 6u, "F16"));
                tensors.push_back(make_exact_tensor(qp + "o_proj.lora_A.weight", {rank, ModelConfig::QSA_O_IN_DIM}, l * 31u + 7u, "F16"));
                tensors.push_back(make_exact_tensor(qp + "o_proj.lora_B.weight", {kHidden, rank}, l * 31u + 8u, "F16"));
            }
            const std::string sp = lp + ".mlp.shared_expert.";
            tensors.push_back(make_exact_tensor(sp + "gate_proj.lora_A.weight", {rank, kHidden}, l * 31u + 11u, "F16"));
            tensors.push_back(make_exact_tensor(sp + "gate_proj.lora_B.weight", {kSharedInter, rank}, l * 31u + 12u, "F16"));
            tensors.push_back(make_exact_tensor(sp + "up_proj.lora_A.weight",   {rank, kHidden}, l * 31u + 13u, "F16"));
            tensors.push_back(make_exact_tensor(sp + "up_proj.lora_B.weight",   {kSharedInter, rank}, l * 31u + 14u, "F16"));
            tensors.push_back(make_exact_tensor(sp + "down_proj.lora_A.weight", {rank, kSharedInter}, l * 31u + 15u, "F16"));
            tensors.push_back(make_exact_tensor(sp + "down_proj.lora_B.weight", {kHidden, rank}, l * 31u + 16u, "F16"));
        }
        tensors.push_back(make_exact_tensor(
            "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight",
            {rank, kHidden}, 9999u, "F16"));
        write_safetensors(dir.path + "/adapter_model.safetensors", tensors);

        auto w = make_weights();
        const std::string log = capture_stderr([&]() {
            w->load_peft_lora(dir.path, 1.0f, arena, nullptr);
        });

        const size_t expected_qsa_layer_bytes =
            (3ULL * rank * kHidden +
             static_cast<size_t>(ModelConfig::QSA_Q_OUT_DIM) * rank +
             2ULL * ModelConfig::QSA_KV_OUT_DIM * rank +
             2ULL * rank * ModelConfig::QSA_O_IN_DIM +
             static_cast<size_t>(kHidden) * rank) * sizeof(half);
        const size_t expected_combined_bytes =
            static_cast<size_t>(ModelConfig::NUM_QSA_LAYERS) * expected_qsa_layer_bytes +
            expected_sh_total_bytes;

        bool active_ok = true;
        for (int l = 0; l < ModelConfig::NUM_LAYERS; ++l) {
            if (!w->layers[l].moe.shared_lora.active()) active_ok = false;
            if (ModelConfig::is_qsa_layer(l) && !w->layers[l].qsa.lora.active()) active_ok = false;
        }
        check(active_ok && w->total_lora_bytes == expected_combined_bytes &&
              log.find("qsa_layers=10 shared_layers=40") != std::string::npos &&
              log.find("skipped 1 unsupported LoRA tensors") != std::string::npos,
              "load_peft_lora combined QSA(10) + shared_expert(40) + rsLoRA + warning");
    }

    arena.release();
}

// ---------------------------------------------------------------------------
// 2. CPU FP32 reference helpers for Shared-Expert LoRA
// ---------------------------------------------------------------------------
struct HostSharedLora {
    int rank = 0;
    std::vector<half> gu_A;   // [2 * R, 2048]
    std::vector<half> gate_B; // [512, R]
    std::vector<half> up_B;   // [512, R]
    std::vector<half> down_A; // [R, 512]
    std::vector<half> down_B; // [2048, R]
};

HostSharedLora make_host_shared_lora(int rank, uint32_t seed) {
    HostSharedLora l;
    l.rank = rank;
    l.gu_A   = make_f16(static_cast<size_t>(2 * rank) * kHidden, seed + 1u, 0.08f);
    l.gate_B = make_f16(static_cast<size_t>(kSharedInter) * rank, seed + 2u, 0.12f);
    l.up_B   = make_f16(static_cast<size_t>(kSharedInter) * rank, seed + 3u, 0.12f);
    l.down_A = make_f16(static_cast<size_t>(rank) * kSharedInter, seed + 4u, 0.15f);
    l.down_B = make_f16(static_cast<size_t>(kHidden) * rank, seed + 5u, 0.15f);
    return l;
}

void cpu_shared_lora_gate_up_add(
    const std::vector<half>& x,
    const HostSharedLora& l,
    int M,
    std::vector<float>& gate_f32,
    std::vector<float>& up_f32
) {
    const int R = l.rank;
    const int R2 = 2 * R;
    std::vector<half> h_gu(static_cast<size_t>(M) * R2);
    for (int m = 0; m < M; ++m) {
        const half* xm = x.data() + static_cast<size_t>(m) * kHidden;
        for (int r = 0; r < R2; ++r) {
            const half* ar = l.gu_A.data() + static_cast<size_t>(r) * kHidden;
            float acc = 0.0f;
            for (int k = 0; k < kHidden; ++k) {
                acc += __half2float(xm[k]) * __half2float(ar[k]);
            }
            h_gu[static_cast<size_t>(m) * R2 + r] = __float2half(acc);
        }
    }
    for (int m = 0; m < M; ++m) {
        const half* hm = h_gu.data() + static_cast<size_t>(m) * R2;
        for (int col = 0; col < kSharedInter; ++col) {
            const half* gbr = l.gate_B.data() + static_cast<size_t>(col) * R;
            const half* ubr = l.up_B.data()   + static_cast<size_t>(col) * R;
            float dg = 0.0f, du = 0.0f;
            for (int r = 0; r < R; ++r) {
                dg += __half2float(hm[r])     * __half2float(gbr[r]);
                du += __half2float(hm[R + r]) * __half2float(ubr[r]);
            }
            gate_f32[static_cast<size_t>(m) * kSharedInter + col] += dg;
            up_f32[static_cast<size_t>(m) * kSharedInter + col]   += du;
        }
    }
}

void cpu_shared_lora_down_add(
    const std::vector<half>& h_act,
    const HostSharedLora& l,
    int M,
    std::vector<float>& out_f32
) {
    const int R = l.rank;
    std::vector<half> h_dn(static_cast<size_t>(M) * R);
    for (int m = 0; m < M; ++m) {
        const half* am = h_act.data() + static_cast<size_t>(m) * kSharedInter;
        for (int r = 0; r < R; ++r) {
            const half* ar = l.down_A.data() + static_cast<size_t>(r) * kSharedInter;
            float acc = 0.0f;
            for (int k = 0; k < kSharedInter; ++k) {
                acc += __half2float(am[k]) * __half2float(ar[k]);
            }
            h_dn[static_cast<size_t>(m) * R + r] = __float2half(acc);
        }
    }
    for (int m = 0; m < M; ++m) {
        const half* hm = h_dn.data() + static_cast<size_t>(m) * R;
        for (int col = 0; col < kHidden; ++col) {
            const half* br = l.down_B.data() + static_cast<size_t>(col) * R;
            float dd = 0.0f;
            for (int r = 0; r < R; ++r) {
                dd += __half2float(hm[r]) * __half2float(br[r]);
            }
            out_f32[static_cast<size_t>(m) * kHidden + col] += dd;
        }
    }
}

struct ParityStats {
    float max_abs_diff = 0.0f;
    float cosine = 0.0f;
    bool finite = true;
    bool nonzero = false;
};

ParityStats compute_stats(const std::vector<float>& got, const std::vector<float>& ref) {
    ParityStats s{};
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) s.finite = false;
        const float d = std::fabs(got[i] - ref[i]);
        if (d > s.max_abs_diff) s.max_abs_diff = d;
        dot += static_cast<double>(got[i]) * static_cast<double>(ref[i]);
        n0  += static_cast<double>(got[i]) * static_cast<double>(got[i]);
        n1  += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    s.nonzero = (n0 > 1e-12 && n1 > 1e-12);
    s.cosine = s.nonzero ? static_cast<float>(dot / std::sqrt(n0 * n1)) : 0.0f;
    return s;
}

std::vector<half> make_x_for_moe(int M, uint32_t salt) {
    std::vector<half> h_x(static_cast<size_t>(M) * kHidden);
    for (int m = 0; m < M; ++m) {
        for (int j = 0; j < kHidden; ++j) {
            const size_t idx = static_cast<size_t>(m) * kHidden + j;
            float v = pattern_f(idx, salt, 0.25f);
            if (j < kExpertSlots) {
                // Keep first 16 channels strictly positive [0.15, 0.25] so router
                // rows 0..15 deterministically beat zero rows 16..255 for every token!
                v = 0.20f + 0.20f * v;
            } else if (std::fabs(v) < 0.04f) {
                v = (v >= 0.0f ? 0.08f : -0.08f);
            }
            h_x[idx] = __float2half_rn(v);
        }
    }
    return h_x;
}

std::vector<half> make_router_table() {
    // Rows 0..15 have strictly positive weights on cols 0..15 (producing logits >= 0.48);
    // rows 16..255 are identically 0 (logit == 0.0), guaranteeing Top-8 in [0..15] for all tokens.
    std::vector<half> h_router(static_cast<size_t>(ModelConfig::NUM_EXPERTS) * kHidden, __float2half_rn(0.0f));
    for (int row = 0; row < kExpertSlots; ++row) {
        half* w_row = &h_router[static_cast<size_t>(row) * kHidden];
        for (int j = 0; j < kExpertSlots; ++j) {
            const float w = 0.20f + 0.01f * static_cast<float>((row * 5 + j * 3) & 15);
            w_row[j] = __float2half_rn(w);
        }
    }
    return h_router;
}

} // namespace

int main() {
    try {
        HF_CUDA_CHECK(cudaSetDevice(0));

        // 1. Loader tests
        test_loader_shared_expert();

        // 2. GPU parity setup
        cudaStream_t stream = nullptr;
        cudaStream_t stream_aux = nullptr;
        cudaEvent_t ev_fork = nullptr;
        cudaEvent_t ev_join = nullptr;
        HF_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_aux, cudaStreamNonBlocking));
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));

        cublasHandle_t cublas = nullptr;
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("test_shared_expert_lora: cublasCreate failed");
        }

        struct ResourceGuard {
            cudaStream_t aux;
            cudaEvent_t f, j;
            cublasHandle_t cb;
            ~ResourceGuard() {
                if (cb) cublasDestroy(cb);
                if (f) cudaEventDestroy(f);
                if (j) cudaEventDestroy(j);
                if (aux) cudaStreamDestroy(aux);
            }
        } guard{stream_aux, ev_fork, ev_join, cublas};

        // Allocate synthetic MoE weights (16 routed expert slots + 6-bpw shared expert)
        DeviceBuffer<uint16_t> d_gate_tr(kExpertSlots * kExpertTrellisWords);
        DeviceBuffer<uint16_t> d_up_tr(kExpertSlots * kExpertTrellisWords);
        DeviceBuffer<uint16_t> d_down_tr(kExpertSlots * kExpertTrellisWords);
        d_gate_tr.upload(make_trellis(kExpertSlots * kExpertTrellisWords, 2101u));
        d_up_tr.upload(make_trellis(kExpertSlots * kExpertTrellisWords, 2102u));
        d_down_tr.upload(make_trellis(kExpertSlots * kExpertTrellisWords, 2103u));

        DeviceBuffer<uint16_t> d_sh_gate_tr(kSharedTrellisWords);
        DeviceBuffer<uint16_t> d_sh_up_tr(kSharedTrellisWords);
        DeviceBuffer<uint16_t> d_sh_down_tr(kSharedTrellisWords);
        d_sh_gate_tr.upload(make_trellis(kSharedTrellisWords, 2111u));
        d_sh_up_tr.upload(make_trellis(kSharedTrellisWords, 2112u));
        d_sh_down_tr.upload(make_trellis(kSharedTrellisWords, 2113u));

        DeviceBuffer<half> d_gate_suh(static_cast<size_t>(kExpertSlots) * kHidden);
        DeviceBuffer<half> d_up_suh(static_cast<size_t>(kExpertSlots) * kHidden);
        DeviceBuffer<half> d_gate_svh(static_cast<size_t>(kExpertSlots) * kInter);
        DeviceBuffer<half> d_up_svh(static_cast<size_t>(kExpertSlots) * kInter);
        DeviceBuffer<half> d_down_suh(static_cast<size_t>(kExpertSlots) * kInter);
        DeviceBuffer<half> d_down_svh(static_cast<size_t>(kExpertSlots) * kHidden);
        d_gate_suh.upload(make_f16(static_cast<size_t>(kExpertSlots) * kHidden, 2121u, 0.35f));
        d_up_suh.upload(make_f16(static_cast<size_t>(kExpertSlots) * kHidden, 2122u, 0.35f));
        d_gate_svh.upload(make_f16(static_cast<size_t>(kExpertSlots) * kInter, 2123u, 0.35f));
        d_up_svh.upload(make_f16(static_cast<size_t>(kExpertSlots) * kInter, 2124u, 0.35f));
        d_down_suh.upload(make_f16(static_cast<size_t>(kExpertSlots) * kInter, 2125u, 0.35f));
        d_down_svh.upload(make_f16(static_cast<size_t>(kExpertSlots) * kHidden, 2126u, 0.35f));

        DeviceBuffer<half> d_sh_gate_suh(kHidden);
        DeviceBuffer<half> d_sh_up_suh(kHidden);
        DeviceBuffer<half> d_sh_gate_svh(kSharedInter);
        DeviceBuffer<half> d_sh_up_svh(kSharedInter);
        DeviceBuffer<half> d_sh_down_suh(kSharedInter);
        DeviceBuffer<half> d_sh_down_svh(kHidden);
        d_sh_gate_suh.upload(make_f16(kHidden, 2131u, 0.35f));
        d_sh_up_suh.upload(make_f16(kHidden, 2132u, 0.35f));
        d_sh_gate_svh.upload(make_f16(kSharedInter, 2133u, 0.35f));
        d_sh_up_svh.upload(make_f16(kSharedInter, 2134u, 0.35f));
        d_sh_down_suh.upload(make_f16(kSharedInter, 2135u, 0.35f));
        d_sh_down_svh.upload(make_f16(kHidden, 2136u, 0.35f));

        DeviceBuffer<half> d_zeros_routed_svh(static_cast<size_t>(kExpertSlots) * kHidden);
        d_zeros_routed_svh.upload(std::vector<half>(static_cast<size_t>(kExpertSlots) * kHidden, __float2half_rn(0.0f)));
        DeviceBuffer<half> d_zeros_hidden(kHidden);
        d_zeros_hidden.upload(std::vector<half>(kHidden, __float2half_rn(0.0f)));
        DeviceBuffer<half> d_zeros_inter(kSharedInter);
        d_zeros_inter.upload(std::vector<half>(kSharedInter, __float2half_rn(0.0f)));

        std::vector<half> h_shared_gate_w = make_f16(kHidden, 2141u, 0.02f);
        DeviceBuffer<half> d_shared_gate_w(kHidden);
        d_shared_gate_w.upload(h_shared_gate_w);

        DeviceBuffer<half> d_router_gate(static_cast<size_t>(ModelConfig::NUM_EXPERTS) * kHidden);
        d_router_gate.upload(make_router_table());

        MoEWeights moe_base{};
        moe_base.router_gate = d_router_gate.ptr;
        moe_base.shared_expert_gate = d_shared_gate_w.ptr;
        moe_base.gate_trellis = d_gate_tr.ptr;
        moe_base.gate_suh = d_gate_suh.ptr;
        moe_base.gate_svh = d_gate_svh.ptr;
        moe_base.up_trellis = d_up_tr.ptr;
        moe_base.up_suh = d_up_suh.ptr;
        moe_base.up_svh = d_up_svh.ptr;
        moe_base.down_trellis = d_down_tr.ptr;
        moe_base.down_suh = d_down_suh.ptr;
        moe_base.down_svh = d_down_svh.ptr;
        moe_base.shared_gate.trellis = d_sh_gate_tr.ptr;
        moe_base.shared_gate.suh = d_sh_gate_suh.ptr;
        moe_base.shared_gate.svh = d_sh_gate_svh.ptr;
        moe_base.shared_gate.in_features = kHidden;
        moe_base.shared_gate.out_features = kSharedInter;
        moe_base.shared_gate.bits = 6;
        moe_base.shared_up.trellis = d_sh_up_tr.ptr;
        moe_base.shared_up.suh = d_sh_up_suh.ptr;
        moe_base.shared_up.svh = d_sh_up_svh.ptr;
        moe_base.shared_up.in_features = kHidden;
        moe_base.shared_up.out_features = kSharedInter;
        moe_base.shared_up.bits = 6;
        moe_base.shared_down.trellis = d_sh_down_tr.ptr;
        moe_base.shared_down.suh = d_sh_down_suh.ptr;
        moe_base.shared_down.svh = d_sh_down_svh.ptr;
        moe_base.shared_down.in_features = kSharedInter;
        moe_base.shared_down.out_features = kHidden;
        moe_base.shared_down.bits = 6;

        constexpr int kMaxM = 32;
        constexpr size_t kScratchBytes = 64ULL << 20;
        DeviceBuffer<uint8_t> d_scratch(kScratchBytes);
        DeviceBuffer<half> d_x(static_cast<size_t>(kMaxM) * kHidden);
        DeviceBuffer<float> d_out0(static_cast<size_t>(kMaxM) * kHidden);
        DeviceBuffer<float> d_out1(static_cast<size_t>(kMaxM) * kHidden);
        DeviceBuffer<float> d_routed_only(static_cast<size_t>(kMaxM) * kHidden);
        DeviceBuffer<float> d_sh_gate_base(static_cast<size_t>(kMaxM) * kSharedInter);
        DeviceBuffer<float> d_sh_up_base(static_cast<size_t>(kMaxM) * kSharedInter);
        DeviceBuffer<half>  d_h_act_ref(static_cast<size_t>(kMaxM) * kSharedInter);
        DeviceBuffer<float> d_sh_down_base(static_cast<size_t>(kMaxM) * kHidden);

        const int test_Ms[] = {1, 4, 32};

        // -------------------------------------------------------------------
        // 2. rank=0 bit-exact baseline parity across M=1, M=4, M=32
        // -------------------------------------------------------------------
        std::printf("-- rank=0 bit-exact baseline parity (M=1, 4, 32) --\n");
        for (int M : test_Ms) {
            std::vector<half> h_x = make_x_for_moe(M, 3000u + static_cast<uint32_t>(M));
            d_x.upload(h_x);

            // Compare rank=0 vs rank=32 with null pointers (both !active())
            MoEWeights moe_null_lora = moe_base;
            moe_null_lora.shared_lora.rank = 32; // pointers remain nullptr -> active() == false

            // Single-stream check
            launch_moe_forward(d_x.ptr, moe_base,      d_out0.ptr, d_scratch.ptr, M, stream);
            launch_moe_forward(d_x.ptr, moe_null_lora, d_out1.ptr, d_scratch.ptr, M, stream);
            HF_CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> out0(static_cast<size_t>(M) * kHidden);
            std::vector<float> out1(static_cast<size_t>(M) * kHidden);
            d_out0.download(out0);
            d_out1.download(out1);
            const bool bit_exact = (std::memcmp(out0.data(), out1.data(), out0.size() * sizeof(float)) == 0);
            const ParityStats st = compute_stats(out0, out1);
            check(bit_exact && st.finite && st.nonzero,
                  "rank=0 single-stream bit-exact baseline parity M=" + std::to_string(M));

            if (M <= 8) {
                // Dual-stream check (CUDA dual-stream / HIP single-stream fallback)
                launch_moe_forward(d_x.ptr, moe_base,      d_out0.ptr, d_scratch.ptr, M, stream,
                                   stream_aux, ev_fork, ev_join);
                launch_moe_forward(d_x.ptr, moe_null_lora, d_out1.ptr, d_scratch.ptr, M, stream,
                                   stream_aux, ev_fork, ev_join);
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                d_out0.download(out0);
                d_out1.download(out1);
                const bool ds_exact = (std::memcmp(out0.data(), out1.data(), out0.size() * sizeof(float)) == 0);
                const ParityStats ds_st = compute_stats(out0, out1);
                check(ds_exact && ds_st.finite && ds_st.nonzero,
                      "rank=0 dual-stream bit-exact baseline parity M=" + std::to_string(M));
            }
        }

        // -------------------------------------------------------------------
        // 3. Full rank=32 and rank=64 synthetic MoE + SharedExpLoraWeights vs CPU FP32 reference
        // -------------------------------------------------------------------
        for (int rank : {32, 64}) {
            std::printf("-- Full Shared-Expert LoRA parity rank=%d (M=1, 4, 32) --\n", rank);
            const HostSharedLora h_lora = make_host_shared_lora(rank, 4000u + static_cast<uint32_t>(rank) * 13u);

            DeviceBuffer<half> d_gu_A(h_lora.gu_A.size());
            DeviceBuffer<half> d_gate_B(h_lora.gate_B.size());
            DeviceBuffer<half> d_up_B(h_lora.up_B.size());
            DeviceBuffer<half> d_down_A(h_lora.down_A.size());
            DeviceBuffer<half> d_down_B(h_lora.down_B.size());
            d_gu_A.upload(h_lora.gu_A);
            d_gate_B.upload(h_lora.gate_B);
            d_up_B.upload(h_lora.up_B);
            d_down_A.upload(h_lora.down_A);
            d_down_B.upload(h_lora.down_B);

            MoEWeights moe_lora = moe_base;
            moe_lora.shared_lora.rank   = rank;
            moe_lora.shared_lora.gu_A   = d_gu_A.ptr;
            moe_lora.shared_lora.gate_B = d_gate_B.ptr;
            moe_lora.shared_lora.up_B   = d_up_B.ptr;
            moe_lora.shared_lora.down_A = d_down_A.ptr;
            moe_lora.shared_lora.down_B = d_down_B.ptr;

            for (int M : test_Ms) {
                std::vector<half> h_x = make_x_for_moe(M, 5000u + static_cast<uint32_t>(rank * 31 + M));
                d_x.upload(h_x);

                // Build exact CPU FP32 reference:
                //   a) Routed-only contribution (shared_down.svh = 0, rank = 0)
                MoEWeights moe_routed_only = moe_base;
                moe_routed_only.shared_down.svh = d_zeros_hidden.ptr;
                launch_moe_forward(d_x.ptr, moe_routed_only, d_routed_only.ptr, d_scratch.ptr, M, stream);

                //   b) Base EXL3 shared_gate(x) and shared_up(x)
                launch_exl3_linear(d_x.ptr, d_scratch.ptr, moe_base.shared_gate, d_sh_gate_base.ptr, nullptr, M, stream);
                launch_exl3_linear(d_x.ptr, d_scratch.ptr, moe_base.shared_up,   d_sh_up_base.ptr,   nullptr, M, stream);
                HF_CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<float> h_routed(static_cast<size_t>(M) * kHidden);
                std::vector<float> h_gate(static_cast<size_t>(M) * kSharedInter);
                std::vector<float> h_up(static_cast<size_t>(M) * kSharedInter);
                d_routed_only.download(h_routed);
                d_sh_gate_base.download(h_gate);
                d_sh_up_base.download(h_up);

                //   c) CPU FP32 LoRA gate+up delta + SwiGLU
                cpu_shared_lora_gate_up_add(h_x, h_lora, M, h_gate, h_up);
                std::vector<half> h_act_f16(static_cast<size_t>(M) * kSharedInter);
                for (size_t i = 0; i < h_act_f16.size(); ++i) {
                    const float g = h_gate[i];
                    const float act = (g / (1.0f + std::exp(-g))) * h_up[i];
                    h_act_f16[i] = __float2half_rn(act);
                }

                //   d) Base EXL3 shared_down(h_act) + CPU FP32 LoRA down delta
                d_h_act_ref.upload(h_act_f16);
                launch_exl3_linear(d_h_act_ref.ptr, d_scratch.ptr, moe_base.shared_down, d_sh_down_base.ptr, nullptr, M, stream);
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> h_sh_out(static_cast<size_t>(M) * kHidden);
                d_sh_down_base.download(h_sh_out);
                cpu_shared_lora_down_add(h_act_f16, h_lora, M, h_sh_out);

                //   e) Combine routed_out + sigmoid(shared_expert_gate . x) * shared_out
                std::vector<float> ref_out(static_cast<size_t>(M) * kHidden);
                for (int m = 0; m < M; ++m) {
                    float sg = 0.0f;
                    for (int j = 0; j < kHidden; ++j) {
                        sg += __half2float(h_shared_gate_w[j]) *
                              __half2float(h_x[static_cast<size_t>(m) * kHidden + j]);
                    }
                    const float sc = 1.0f / (1.0f + std::exp(-sg));
                    for (int j = 0; j < kHidden; ++j) {
                        const size_t idx = static_cast<size_t>(m) * kHidden + j;
                        ref_out[idx] = h_routed[idx] + sc * h_sh_out[idx];
                    }
                }

                // Verify rank=0 baseline differs meaningfully from LoRA output (anti-no-op guard)
                launch_moe_forward(d_x.ptr, moe_base, d_out0.ptr, d_scratch.ptr, M, stream);
                // Run GPU launch_moe_forward with SharedExpLoraWeights (single-stream / portable kernels)
                launch_moe_forward(d_x.ptr, moe_lora, d_out1.ptr, d_scratch.ptr, M, stream);
                HF_CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<float> base_out(static_cast<size_t>(M) * kHidden);
                std::vector<float> got_out(static_cast<size_t>(M) * kHidden);
                d_out0.download(base_out);
                d_out1.download(got_out);

                const ParityStats st_vs_base = compute_stats(got_out, base_out);
                const ParityStats st = compute_stats(got_out, ref_out);
                char msg[220];
                std::snprintf(msg, sizeof(msg),
                              "rank=%d M=%d single-stream vs CPU ref (max_abs=%.6g < 5e-3, cos=%.8f > 0.99999, delta_vs_base=%.4g)",
                              rank, M, st.max_abs_diff, st.cosine, st_vs_base.max_abs_diff);
                check(st.finite && st.nonzero && st.max_abs_diff < 5e-3f &&
                      st.cosine > 0.99999f && st_vs_base.max_abs_diff > 1e-2f, msg);

                if (M <= 8) {
                    // Dual-stream parity check (no shared-expert double-counting!)
                    launch_moe_forward(d_x.ptr, moe_lora, d_out1.ptr, d_scratch.ptr, M, stream,
                                       stream_aux, ev_fork, ev_join);
                    HF_CUDA_CHECK(cudaDeviceSynchronize());
                    d_out1.download(got_out);
                    const ParityStats ds_st = compute_stats(got_out, ref_out);
                    std::snprintf(msg, sizeof(msg),
                                  "rank=%d M=%d dual-stream vs CPU ref (max_abs=%.6g < 5e-3, cos=%.8f > 0.99999)",
                                  rank, M, ds_st.max_abs_diff, ds_st.cosine);
                    check(ds_st.finite && ds_st.nonzero && ds_st.max_abs_diff < 5e-3f && ds_st.cosine > 0.99999f, msg);
                } else {
                    // Prefill cuBLAS/hipBLAS handle parity check
                    launch_moe_forward(d_x.ptr, moe_lora, d_out1.ptr, d_scratch.ptr, M, stream,
                                       nullptr, nullptr, nullptr, -1, cublas);
                    HF_CUDA_CHECK(cudaDeviceSynchronize());
                    d_out1.download(got_out);
                    const ParityStats cb_st = compute_stats(got_out, ref_out);
                    std::snprintf(msg, sizeof(msg),
                                  "rank=%d M=%d prefill+cublas vs CPU ref (max_abs=%.6g < 5e-3, cos=%.8f > 0.99999)",
                                  rank, M, cb_st.max_abs_diff, cb_st.cosine);
                    check(cb_st.finite && cb_st.nonzero && cb_st.max_abs_diff < 5e-3f && cb_st.cosine > 0.99999f, msg);
                }
            }

            // ---------------------------------------------------------------
            // 4. Pure-LoRA analytical CPU FP32 reference (zeroed EXL3 svh -> 100% pure LoRA)
            // ---------------------------------------------------------------
            MoEWeights moe_pure_lora = moe_lora;
            moe_pure_lora.down_svh        = d_zeros_routed_svh.ptr;
            moe_pure_lora.shared_gate.svh = d_zeros_inter.ptr;
            moe_pure_lora.shared_up.svh   = d_zeros_inter.ptr;
            moe_pure_lora.shared_down.svh = d_zeros_hidden.ptr;

            for (int M : test_Ms) {
                std::vector<half> h_x = make_x_for_moe(M, 7000u + static_cast<uint32_t>(rank * 17 + M));
                d_x.upload(h_x);

                std::vector<float> h_gate(static_cast<size_t>(M) * kSharedInter, 0.0f);
                std::vector<float> h_up(static_cast<size_t>(M) * kSharedInter, 0.0f);
                cpu_shared_lora_gate_up_add(h_x, h_lora, M, h_gate, h_up);
                std::vector<half> h_act_f16(static_cast<size_t>(M) * kSharedInter);
                for (size_t i = 0; i < h_act_f16.size(); ++i) {
                    const float g = h_gate[i];
                    h_act_f16[i] = __float2half_rn((g / (1.0f + std::exp(-g))) * h_up[i]);
                }
                std::vector<float> ref_out(static_cast<size_t>(M) * kHidden, 0.0f);
                cpu_shared_lora_down_add(h_act_f16, h_lora, M, ref_out);
                for (int m = 0; m < M; ++m) {
                    float sg = 0.0f;
                    for (int j = 0; j < kHidden; ++j) {
                        sg += __half2float(h_shared_gate_w[j]) *
                              __half2float(h_x[static_cast<size_t>(m) * kHidden + j]);
                    }
                    const float sc = 1.0f / (1.0f + std::exp(-sg));
                    for (int j = 0; j < kHidden; ++j) {
                        ref_out[static_cast<size_t>(m) * kHidden + j] *= sc;
                    }
                }

                launch_moe_forward(d_x.ptr, moe_pure_lora, d_out1.ptr, d_scratch.ptr, M, stream);
                HF_CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> got_out(static_cast<size_t>(M) * kHidden);
                d_out1.download(got_out);

                const ParityStats st = compute_stats(got_out, ref_out);
                char msg[200];
                std::snprintf(msg, sizeof(msg),
                              "pure-LoRA rank=%d M=%d vs analytical CPU FP32 ref (max_abs=%.6g < 5e-3, cos=%.8f > 0.99999)",
                              rank, M, st.max_abs_diff, st.cosine);
                check(st.finite && st.nonzero && st.max_abs_diff < 5e-3f && st.cosine > 0.99999f, msg);
            }
        }
    } catch (const std::exception& e) {
        std::printf("[FAIL] uncaught exception: %s\n", e.what());
        return 1;
    }

    std::printf("summary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
