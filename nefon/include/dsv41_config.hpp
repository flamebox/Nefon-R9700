#pragma once
// Architectural config + Engram prime/multiplier layout for DeepSeek-V4.1-Flash-1214.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.hpp"

namespace hf {
namespace dsv41 {

struct Dsv41Config {
    int vocab_size = 129280;
    int hidden_size = 5120;
    int moe_intermediate_size = 2304;
    int num_hidden_layers = 40;
    int num_attention_heads = 64;
    int num_key_value_heads = 1;
    int head_dim = 512;
    int qk_rope_head_dim = 64;
    int q_lora_rank = 1280;
    int o_lora_rank = 1024;
    int o_groups = 8;
    float swiglu_limit = 10.0f;
    float rms_norm_eps = 1e-20f;
    int max_position_embeddings = 1048576;

    // RoPE + YaRN
    float rope_theta = 10000.0f;
    float compress_rope_theta = 160000.0f;
    float rope_factor = 16.0f;
    float rope_beta_fast = 32.0f;
    float rope_beta_slow = 1.0f;
    int original_max_position_embeddings = 65536;

    // MoE
    int n_routed_experts = 384;
    int n_shared_experts = 1;
    int num_experts_per_tok = 6;
    float routed_scaling_factor = 1.5f;

    // Sparse attention & KV sharing
    int sliding_window = 128;
    std::vector<int> compress_ratios;
    std::vector<int> kv_source_layer_ids;
    std::vector<int> index_source_layer_ids;
    int index_n_heads = 32;
    int index_head_dim = 128;
    int index_topk = 512;
    int candidate_source_layer_id = 20;
    int candidate_topk_blocks = 2048;
    int candidate_block_size = 8;

    // Hyper-Connections
    int hc_mult = 4;
    int hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;

    // Engram
    std::vector<int> engram_layer_ids;
    std::vector<int64_t> engram_num_embeddings;
    int engram_max_ngram_size = 4;
    int engram_vocab_size = 16000000;
    int engram_n_heads = 8;
    int engram_head_dim = 256;
    int engram_pad_token_id = 2;
    int engram_compressed_vocab_size = 99092;

    // DSpark (MTP speculative drafter)
    int num_nextn_predict_layers = 3;
    int dspark_block_size = 5;
    int dspark_noise_token_id = 128799;
    std::vector<int> dspark_target_layer_ids;
    int dspark_markov_rank = 256;
    int dspark_n_routed_experts = 128;
    int dspark_num_experts_per_tok = 3;

    // Tokens
    int bos_token_id = 0;
    int eos_token_id = 1;
    int pad_token_id = 2;
    int image_token_id = 129264;

    bool is_kv_source(int li) const {
        return std::find(kv_source_layer_ids.begin(), kv_source_layer_ids.end(), li) != kv_source_layer_ids.end();
    }
    bool is_index_source(int li) const {
        return std::find(index_source_layer_ids.begin(), index_source_layer_ids.end(), li) != index_source_layer_ids.end();
    }
    int engram_index(int li) const {
        for (size_t i = 0; i < engram_layer_ids.size(); ++i) {
            if (engram_layer_ids[i] == li) return static_cast<int>(i);
        }
        return -1;
    }
    int ratio_for_layer(int li) const {
        return (li >= 0 && li < static_cast<int>(compress_ratios.size())) ? compress_ratios[li] : 0;
    }

    static Dsv41Config load_from_model_dir(const std::string& model_dir) {
        std::ifstream f(model_dir + "/config.json");
        if (!f.is_open()) {
            throw std::runtime_error("Dsv41Config: cannot open " + model_dir + "/config.json");
        }
        nlohmann::json root;
        f >> root;
        const auto& t = root.contains("text_config") ? root["text_config"] : root;

        Dsv41Config c;
        c.bos_token_id = root.value("bos_token_id", t.value("bos_token_id", 0));
        c.eos_token_id = root.value("eos_token_id", t.value("eos_token_id", 1));
        c.pad_token_id = root.value("pad_token_id", t.value("pad_token_id", 2));
        c.image_token_id = root.value("image_token_id", 129264);

        c.vocab_size = t.value("vocab_size", 129280);
        c.hidden_size = t.value("hidden_size", 5120);
        c.moe_intermediate_size = t.value("moe_intermediate_size", 2304);
        c.num_hidden_layers = t.value("num_hidden_layers", 40);
        c.num_attention_heads = t.value("num_attention_heads", 64);
        c.num_key_value_heads = t.value("num_key_value_heads", 1);
        c.head_dim = t.value("head_dim", 512);
        c.qk_rope_head_dim = t.value("qk_rope_head_dim", 64);
        c.q_lora_rank = t.value("q_lora_rank", 1280);
        c.o_lora_rank = t.value("o_lora_rank", 1024);
        c.o_groups = t.value("o_groups", 8);
        c.swiglu_limit = t.value("swiglu_limit", 10.0f);
        c.rms_norm_eps = t.value("rms_norm_eps", 1e-20f);
        c.max_position_embeddings = t.value("max_position_embeddings", 1048576);
        c.rope_theta = t.value("rope_theta", 10000.0f);
        c.compress_rope_theta = t.value("compress_rope_theta", 160000.0f);
        if (t.contains("rope_scaling") && t["rope_scaling"].is_object()) {
            const auto& rs = t["rope_scaling"];
            c.rope_factor = rs.value("factor", 16.0f);
            c.rope_beta_fast = rs.value("beta_fast", 32.0f);
            c.rope_beta_slow = rs.value("beta_slow", 1.0f);
            c.original_max_position_embeddings = rs.value("original_max_position_embeddings", 65536);
        }
        c.n_routed_experts = t.value("n_routed_experts", 384);
        c.n_shared_experts = t.value("n_shared_experts", 1);
        c.num_experts_per_tok = t.value("num_experts_per_tok", 6);
        c.routed_scaling_factor = t.value("routed_scaling_factor", 1.5f);
        c.sliding_window = t.value("sliding_window", 128);
        if (t.contains("compress_ratios")) c.compress_ratios = t["compress_ratios"].get<std::vector<int>>();
        if (t.contains("kv_source_layer_ids")) c.kv_source_layer_ids = t["kv_source_layer_ids"].get<std::vector<int>>();
        if (t.contains("index_source_layer_ids")) c.index_source_layer_ids = t["index_source_layer_ids"].get<std::vector<int>>();
        c.index_n_heads = t.value("index_n_heads", 32);
        c.index_head_dim = t.value("index_head_dim", 128);
        c.index_topk = t.value("index_topk", 512);
        c.candidate_source_layer_id = t.value("candidate_source_layer_id", 20);
        c.candidate_topk_blocks = t.value("candidate_topk_blocks", 2048);
        c.candidate_block_size = t.value("candidate_block_size", 8);
        c.hc_mult = t.value("hc_mult", 4);
        c.hc_sinkhorn_iters = t.value("hc_sinkhorn_iters", 20);
        c.hc_eps = t.value("hc_eps", 1e-6f);

        if (t.contains("engram_layer_ids")) c.engram_layer_ids = t["engram_layer_ids"].get<std::vector<int>>();
        if (t.contains("engram_num_embeddings")) c.engram_num_embeddings = t["engram_num_embeddings"].get<std::vector<int64_t>>();
        c.engram_max_ngram_size = t.value("engram_max_ngram_size", 4);
        c.engram_vocab_size = t.value("engram_vocab_size", 16000000);
        c.engram_n_heads = t.value("engram_n_heads", 8);
        c.engram_head_dim = t.value("engram_head_dim", 256);
        c.engram_pad_token_id = t.value("engram_pad_token_id", 2);
        c.engram_compressed_vocab_size = t.value("engram_compressed_vocab_size", 99092);

        c.num_nextn_predict_layers = t.value("num_nextn_predict_layers", 3);
        c.dspark_block_size = t.value("dspark_block_size", 5);
        c.dspark_noise_token_id = t.value("dspark_noise_token_id", 128799);
        if (t.contains("dspark_target_layer_ids")) c.dspark_target_layer_ids = t["dspark_target_layer_ids"].get<std::vector<int>>();
        c.dspark_markov_rank = t.value("dspark_markov_rank", 256);
        c.dspark_n_routed_experts = t.value("dspark_n_routed_experts", 128);
        c.dspark_num_experts_per_tok = t.value("dspark_num_experts_per_tok", 3);
        return c;
    }
};

// Exact numpy.random.SeedSequence + PCG64 implementation for reproducible Engram multipliers.
struct NpPcg64 {
    unsigned __int128 state = 0;
    unsigned __int128 inc = 0;

    static constexpr unsigned __int128 kMult =
        (static_cast<unsigned __int128>(2549297995355413924ULL) << 64) | 4865540595714422341ULL;

    static uint32_t hashmix(uint32_t val, uint32_t& hash_const) {
        val ^= hash_const;
        hash_const *= 0x931e8875u;
        val *= hash_const;
        val ^= val >> 16;
        return val;
    }

    static uint32_t mix(uint32_t x, uint32_t y) {
        uint32_t res = 0xca01f9ddu * x - 0x4973f715u * y;
        res ^= res >> 16;
        return res;
    }

    void seed(uint64_t s) {
        // SeedSequence with pool_size = 4
        uint32_t entropy[2] = {static_cast<uint32_t>(s & 0xFFFFFFFFULL), static_cast<uint32_t>(s >> 32)};
        const size_t ent_len = (entropy[1] != 0) ? 2 : 1;
        std::array<uint32_t, 4> pool{};
        uint32_t hash_const = 0x43b0d7e5u;
        for (size_t i = 0; i < 4; ++i) {
            uint32_t val = (i < ent_len) ? entropy[i] : 0u;
            pool[i] = hashmix(val, hash_const);
        }
        for (size_t i_src = 0; i_src < 4; ++i_src) {
            for (size_t i_dst = 0; i_dst < 4; ++i_dst) {
                if (i_src != i_dst) pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src], hash_const));
            }
        }
        for (size_t i_src = 4; i_src < ent_len; ++i_src) {
            for (size_t i_dst = 0; i_dst < 4; ++i_dst) {
                pool[i_dst] = mix(pool[i_dst], hashmix(entropy[i_src], hash_const));
            }
        }
        // generate_state(4, uint64 -> 8 uint32 words) matching SeedSequence.mix_entropy output
        uint32_t hc_b = 0x8b51f9ddu;
        uint32_t out_u32[8];
        for (size_t i = 0; i < 8; ++i) {
            uint32_t dv = pool[i % 4];
            dv ^= hc_b;
            hc_b *= 0x58f38dedu;
            dv *= hc_b;
            dv ^= dv >> 16;
            out_u32[i] = dv;
        }
        unsigned __int128 st_init =
            (static_cast<unsigned __int128>(out_u32[1]) << 96) |
            (static_cast<unsigned __int128>(out_u32[0]) << 64) |
            (static_cast<unsigned __int128>(out_u32[3]) << 32) |
            static_cast<unsigned __int128>(out_u32[2]);
        unsigned __int128 inc_init =
            (static_cast<unsigned __int128>(out_u32[5]) << 96) |
            (static_cast<unsigned __int128>(out_u32[4]) << 64) |
            (static_cast<unsigned __int128>(out_u32[7]) << 32) |
            static_cast<unsigned __int128>(out_u32[6]);
        inc = (inc_init << 1) | 1u;
        state = 0;
        step();
        state += st_init;
        step();
    }

    void step() { state = state * kMult + inc; }

    uint64_t next_u64() {
        step();
        uint64_t x = static_cast<uint64_t>(state >> 64) ^ static_cast<uint64_t>(state);
        unsigned rot = static_cast<unsigned>(state >> 122);
        return (x >> rot) | (x << ((-rot) & 63));
    }

    int64_t integers_bound(int64_t high_excl) {
        if (high_excl <= 1) return 0;
        const uint64_t s = static_cast<uint64_t>(high_excl);
        unsigned __int128 m = static_cast<unsigned __int128>(next_u64()) * s;
        uint64_t leftover = static_cast<uint64_t>(m);
        if (leftover < s) {
            const uint64_t threshold = (-s) % s;
            while (leftover < threshold) {
                m = static_cast<unsigned __int128>(next_u64()) * s;
                leftover = static_cast<uint64_t>(m);
            }
        }
        return static_cast<int64_t>(m >> 64);
    }
};

struct Dsv41EngramLayout {
    std::vector<int> layer_ids;
    std::vector<int64_t> num_embeddings;
    int max_ngram = 4;
    int n_heads = 8;
    int head_dim = 256;
    int cols = 24; // (max_ngram - 1) * n_heads
    std::vector<int64_t> flat_primes;  // [n_layers * cols]
    std::vector<int64_t> offsets;      // [n_layers * cols]
    std::vector<int64_t> multipliers;  // [n_layers * max_ngram]

    static bool is_prime(int64_t n) {
        if (n < 2) return false;
        if (n % 2 == 0) return n == 2;
        for (int64_t i = 3; i * i <= n; i += 2) {
            if (n % i == 0) return false;
        }
        return true;
    }

    static Dsv41EngramLayout build(const Dsv41Config& cfg) {
        Dsv41EngramLayout lay;
        lay.layer_ids = cfg.engram_layer_ids;
        lay.num_embeddings = cfg.engram_num_embeddings;
        lay.max_ngram = cfg.engram_max_ngram_size;
        lay.n_heads = cfg.engram_n_heads;
        lay.head_dim = cfg.engram_head_dim;
        lay.cols = (lay.max_ngram - 1) * lay.n_heads;
        const int L = static_cast<int>(lay.layer_ids.size());
        lay.flat_primes.reserve(static_cast<size_t>(L) * lay.cols);
        lay.offsets.reserve(static_cast<size_t>(L) * lay.cols);
        lay.multipliers.resize(static_cast<size_t>(L) * lay.max_ngram);

        std::set<int64_t> seen;
        for (int li = 0; li < L; ++li) {
            int64_t sum = 0;
            for (int ng = 0; ng < lay.max_ngram - 1; ++ng) {
                int64_t cur = cfg.engram_vocab_size - 1;
                for (int h = 0; h < lay.n_heads; ++h) {
                    do { ++cur; } while (!is_prime(cur) || seen.count(cur));
                    seen.insert(cur);
                    lay.offsets.push_back(sum);
                    lay.flat_primes.push_back(cur);
                    sum += cur;
                }
            }
            if (li < static_cast<int>(lay.num_embeddings.size()) && sum != lay.num_embeddings[li]) {
                throw std::runtime_error("Dsv41EngramLayout: prime sum mismatch for engram layer");
            }
            const int64_t bound = std::max<int64_t>(1, (INT64_MAX / cfg.engram_compressed_vocab_size) / 2);
            NpPcg64 rng;
            rng.seed(10007ULL * static_cast<uint64_t>(lay.layer_ids[li]));
            for (int k = 0; k < lay.max_ngram; ++k) {
                lay.multipliers[static_cast<size_t>(li) * lay.max_ngram + k] = rng.integers_bound(bound) * 2 + 1;
            }
        }
        return lay;
    }
};

} // namespace dsv41
} // namespace hf
