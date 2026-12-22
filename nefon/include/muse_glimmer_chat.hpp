#pragma once

#include "gguf_loader.hpp"

#include <cstdint>
#include <json.hpp>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

struct pcre2_real_code_8;
typedef struct pcre2_real_code_8 pcre2_code_8;

namespace hf {
namespace muse_glimmer {

struct ParsedMuseGlimmerResponse {
    std::string reasoning_content;
    std::string content;
    nlohmann::json tool_calls = nlohmann::json::array();
};

// Format OpenAI-style messages + optional tools + reasoning_effort using the exact
// Muse-Glimmer-1.5 chat_template.jinja contract.
std::string format_muse_glimmer_chat_prompt(
    const nlohmann::json& messages,
    const nlohmann::json& tools = nlohmann::json(),
    const std::string& reasoning_effort = "xhigh",
    bool add_generation_prompt = true);

// Parse raw generated assistant text (starting after "<|start|>assistant") into
// reasoning_content, content, and OpenAI-format tool_calls.
ParsedMuseGlimmerResponse parse_muse_glimmer_response(std::string_view raw_text);

// Pure C++20 BPE tokenizer for Muse-Glimmer-1.5 loaded directly from GGUF metadata
// (tokenizer.ggml.tokens, tokenizer.ggml.token_type, tokenizer.ggml.merges).
class MuseGlimmerTokenizer {
public:
    MuseGlimmerTokenizer() = default;
    ~MuseGlimmerTokenizer();

    MuseGlimmerTokenizer(const MuseGlimmerTokenizer&) = delete;
    MuseGlimmerTokenizer& operator=(const MuseGlimmerTokenizer&) = delete;

    void load_from_gguf(const GgufLoader& gguf);
    void load_from_hf_dir(const std::string& dir);

    std::vector<int64_t> encode(std::string_view text, bool allow_special = true) const;
    std::string decode(const std::vector<int64_t>& ids, bool skip_special_tokens = false) const;
    std::string decode_one(int64_t id, bool skip_special_tokens = false) const;

    int64_t bos_token_id() const { return bos_id_; }
    int64_t eos_token_id() const { return eos_id_; }
    int64_t eot_token_id() const { return eot_id_; }
    bool is_stop_token(int64_t id) const { return id == eos_id_ || id == eot_id_; }
    int vocab_size() const { return static_cast<int>(id_to_piece_.size()); }

private:
    void compile_regex_();
    void bpe_encode_bytes(std::string_view bytes, std::vector<int64_t>& out) const;

    std::vector<std::string> id_to_piece_;
    std::vector<bool> is_special_;
    std::unordered_map<std::string, int64_t> piece_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_; // "pieceA\0pieceB" -> rank
    std::vector<std::pair<std::string, int64_t>> specials_; // sorted longest-first
    pcre2_code_8* regex_ = nullptr;

    int64_t bos_id_ = 200000; // <|begin_of_text|>
    int64_t eos_id_ = 200001; // <|end_of_text|>
    int64_t eot_id_ = 200008; // <|eot|>
};

} // namespace muse_glimmer
} // namespace hf
