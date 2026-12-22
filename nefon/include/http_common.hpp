#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <json.hpp>

namespace hf {
namespace http_common {

// Return the longest prefix length of `s` that ends on a complete UTF-8 codepoint boundary.
inline size_t valid_utf8_prefix_len(std::string_view s) {
    size_t n = s.size();
    if (n == 0) return 0;
    size_t i = n;
    while (i > 0 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) {
        --i;
    }
    if (i == 0) return 0;
    unsigned char lead = static_cast<unsigned char>(s[i - 1]);
    size_t expected = 1;
    if ((lead & 0x80) == 0) expected = 1;
    else if ((lead & 0xE0) == 0xC0) expected = 2;
    else if ((lead & 0xF0) == 0xE0) expected = 3;
    else if ((lead & 0xF8) == 0xF0) expected = 4;
    else return i - 1;
    if (n - (i - 1) < expected) return i - 1;
    return n;
}

inline std::string format_sse_data(const nlohmann::json& j) {
    return "data: " + j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n\n";
}

inline std::string format_anthropic_sse(const char* event, const nlohmann::json& j) {
    return std::string("event: ") + event + "\ndata: " +
           j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n\n";
}

// Convert Anthropic Messages API request (`system` + `messages` with content blocks)
// to OpenAI-compatible chat message array.
inline nlohmann::json anthropic_to_oai_messages(const nlohmann::json& body) {
    nlohmann::json oai_msgs = nlohmann::json::array();
    if (body.contains("system") && (body["system"].is_string() || body["system"].is_array())) {
        oai_msgs.push_back({{"role", "system"}, {"content", body["system"]}});
    }
    if (!body.contains("messages") || !body["messages"].is_array()) {
        return oai_msgs;
    }
    for (const auto& m : body["messages"]) {
        if (!m.is_object()) continue;
        const std::string role = m.value("role", "user");
        if (!m.contains("content") || !m["content"].is_array()) {
            oai_msgs.push_back(m);
            continue;
        }
        const auto& blocks = m["content"];
        if (role == "assistant") {
            std::string reasoning;
            nlohmann::json text_blocks = nlohmann::json::array();
            nlohmann::json tool_calls = nlohmann::json::array();
            for (const auto& blk : blocks) {
                if (!blk.is_object()) continue;
                const std::string btype = blk.value("type", "");
                if (btype == "thinking") {
                    const std::string th = blk.value("thinking", "");
                    if (!th.empty()) {
                        if (!reasoning.empty()) reasoning += "\n";
                        reasoning += th;
                    }
                } else if (btype == "tool_use") {
                    const std::string args = blk.contains("input") ? blk["input"].dump() : "{}";
                    tool_calls.push_back({
                        {"id", blk.value("id", "")},
                        {"type", "function"},
                        {"function", {{"name", blk.value("name", "")}, {"arguments", args}}}
                    });
                } else {
                    text_blocks.push_back(blk);
                }
            }
            nlohmann::json out_msg = {{"role", "assistant"}, {"content", text_blocks}};
            if (!reasoning.empty()) out_msg["reasoning_content"] = reasoning;
            if (!tool_calls.empty()) out_msg["tool_calls"] = tool_calls;
            oai_msgs.push_back(std::move(out_msg));
        } else {
            nlohmann::json pending_blocks = nlohmann::json::array();
            auto flush_pending = [&]() {
                if (!pending_blocks.empty()) {
                    oai_msgs.push_back({{"role", role}, {"content", pending_blocks}});
                    pending_blocks = nlohmann::json::array();
                }
            };
            for (const auto& blk : blocks) {
                if (!blk.is_object()) continue;
                if (blk.value("type", "") == "tool_result") {
                    flush_pending();
                    oai_msgs.push_back({
                        {"role", "tool"},
                        {"tool_call_id", blk.value("tool_use_id", "")},
                        {"content", blk.value("content", nlohmann::json(""))}
                    });
                } else {
                    pending_blocks.push_back(blk);
                }
            }
            flush_pending();
        }
    }
    return oai_msgs;
}

} // namespace http_common
} // namespace hf
