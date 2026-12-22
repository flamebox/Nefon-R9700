#pragma once
// DeepSeek-V4.1 DSML (<｜DSML｜ calls>) and <think>...</think> parser (non-streaming & incremental streaming).

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "json.hpp"

namespace hf {
namespace dsv41 {

struct DsmlParsedCall {
    std::string id;
    std::string name;           // full name (including namespace:: if present)
    std::string arguments_json; // valid JSON object string
};

struct DsmlParsedCompletion {
    std::string reasoning;
    std::string content;
    std::vector<DsmlParsedCall> tool_calls;
};

namespace detail {

static constexpr const char* kDsmlCallsOpen  = "<｜DSML｜ calls>";
static constexpr const char* kDsmlCallsClose = "</｜DSML｜ calls>";
static constexpr const char* kDsmlInvPrefix  = "<｜DSML｜ invoke";
static constexpr const char* kDsmlInvClose   = "</｜DSML｜ invoke>";
static constexpr const char* kDsmlParPrefix  = "<｜DSML｜ parameter";
static constexpr const char* kDsmlParClose   = "</｜DSML｜ parameter>";
static constexpr const char* kThinkOpenTag   = "<think>";
static constexpr const char* kThinkCloseTag  = "</think>";

inline std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

// Parse one "<｜DSML｜ invoke name=\"...\">...</｜DSML｜ invoke>" block. Returns true if valid.
inline bool parse_one_invoke(const std::string& blk, const std::string& call_id, DsmlParsedCall& out) {
    const size_t open_len = std::strlen(kDsmlInvPrefix);
    const size_t close_len = std::strlen(kDsmlInvClose);
    if (blk.size() < open_len + close_len) return false;
    if (blk.compare(0, open_len, kDsmlInvPrefix) != 0) return false;
    const size_t gt = blk.find('>', open_len);
    if (gt == std::string::npos) return false;
    const std::string hdr = blk.substr(open_len, gt - open_len);
    const size_t np = hdr.find("name=\"");
    if (np == std::string::npos) return false;
    const size_t nq = hdr.find('"', np + 6);
    if (nq == std::string::npos) return false;
    out.id = call_id;
    out.name = hdr.substr(np + 6, nq - (np + 6));

    const size_t end_pos = blk.rfind(kDsmlInvClose);
    if (end_pos == std::string::npos || end_pos <= gt) return false;
    const std::string body = blk.substr(gt + 1, end_pos - (gt + 1));

    nlohmann::ordered_json args = nlohmann::ordered_json::object();
    const size_t pp_len = std::strlen(kDsmlParPrefix);
    const size_t pc_len = std::strlen(kDsmlParClose);
    size_t cur = 0;
    while (cur < body.size()) {
        const size_t ps = body.find(kDsmlParPrefix, cur);
        if (ps == std::string::npos) {
            if (!trim_ws(body.substr(cur)).empty()) return false;
            break;
        }
        if (!trim_ws(body.substr(cur, ps - cur)).empty()) return false;
        const size_t pgt = body.find('>', ps + pp_len);
        if (pgt == std::string::npos) return false;
        const std::string phdr = body.substr(ps + pp_len, pgt - (ps + pp_len));
        const size_t pnp = phdr.find("name=\"");
        const size_t pnq = (pnp != std::string::npos) ? phdr.find('"', pnp + 6) : std::string::npos;
        if (pnp == std::string::npos || pnq == std::string::npos) return false;
        const std::string pname = phdr.substr(pnp + 6, pnq - (pnp + 6));
        const bool is_str = (phdr.find("string=\"true\"") != std::string::npos);

        const size_t pe = body.find(kDsmlParClose, pgt + 1);
        if (pe == std::string::npos) return false;
        const std::string pval = body.substr(pgt + 1, pe - (pgt + 1));
        if (is_str) {
            args[pname] = pval;
        } else {
            try {
                args[pname] = nlohmann::ordered_json::parse(pval);
            } catch (...) {
                args[pname] = pval;
            }
        }
        cur = pe + pc_len;
    }
    out.arguments_json = args.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    return true;
}

inline size_t pending_suffix_match(const std::string& buf, const char* const* tags, size_t n_tags) {
    size_t max_keep = 0;
    for (size_t ti = 0; ti < n_tags; ++ti) {
        const char* tag = tags[ti];
        const size_t tlen = std::strlen(tag);
        const size_t lim = std::min(buf.size(), tlen > 0 ? tlen - 1 : 0);
        for (size_t k = lim; k > max_keep; --k) {
            if (buf.compare(buf.size() - k, k, tag, k) == 0) {
                max_keep = k;
                break;
            }
        }
    }
    return max_keep;
}

// Return byte length of the longest complete valid UTF-8 prefix of `s`.
inline size_t utf8_complete_prefix(const std::string& s) {
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const uint8_t c = static_cast<uint8_t>(s[i]);
        size_t clen = 1;
        if (c < 0x80) clen = 1;
        else if ((c & 0xE0) == 0xC0) clen = 2;
        else if ((c & 0xF0) == 0xE0) clen = 3;
        else if ((c & 0xF8) == 0xF0) clen = 4;
        else { ++i; continue; } // stray invalid byte: flush as-is and let json replace
        if (i + clen > n) break; // incomplete trailing sequence
        i += clen;
    }
    return i;
}

} // namespace detail

inline DsmlParsedCompletion parse_dsv41_completion(
    const std::string& raw,
    bool started_in_thinking,
    const std::string& id_prefix = "call_"
) {
    DsmlParsedCompletion out;
    size_t pos = 0;
    if (started_in_thinking) {
        const size_t co = raw.find(detail::kThinkOpenTag);
        const size_t cc = raw.find(detail::kThinkCloseTag);
        if (cc != std::string::npos) {
            const size_t rs = (co != std::string::npos && co < cc) ? (co + std::strlen(detail::kThinkOpenTag)) : 0;
            out.reasoning = raw.substr(rs, cc - rs);
            pos = cc + std::strlen(detail::kThinkCloseTag);
        } else {
            out.reasoning = (co == 0) ? raw.substr(std::strlen(detail::kThinkOpenTag)) : raw;
            return out;
        }
    } else {
        const size_t cc = raw.find(detail::kThinkCloseTag);
        const size_t co = raw.find(detail::kThinkOpenTag);
        if (cc != std::string::npos && (co != std::string::npos && co < cc)) {
            out.reasoning = raw.substr(co + std::strlen(detail::kThinkOpenTag), cc - (co + std::strlen(detail::kThinkOpenTag)));
            pos = cc + std::strlen(detail::kThinkCloseTag);
        }
    }

    const std::string rest = raw.substr(pos);
    const size_t cs = rest.find(detail::kDsmlCallsOpen);
    if (cs == std::string::npos) {
        out.content = rest;
        return out;
    }

    const size_t ce = rest.find(detail::kDsmlCallsClose, cs + std::strlen(detail::kDsmlCallsOpen));
    if (ce == std::string::npos) {
        out.content = rest;
        return out;
    }

    const std::string calls_body = rest.substr(
        cs + std::strlen(detail::kDsmlCallsOpen),
        ce - (cs + std::strlen(detail::kDsmlCallsOpen))
    );
    std::vector<DsmlParsedCall> parsed;
    const size_t ip_len = std::strlen(detail::kDsmlInvPrefix);
    const size_t ic_len = std::strlen(detail::kDsmlInvClose);
    size_t cur = 0;
    bool all_ok = true;
    while (cur < calls_body.size()) {
        const size_t is = calls_body.find(detail::kDsmlInvPrefix, cur);
        if (is == std::string::npos) {
            if (!detail::trim_ws(calls_body.substr(cur)).empty()) all_ok = false;
            break;
        }
        if (!detail::trim_ws(calls_body.substr(cur, is - cur)).empty()) { all_ok = false; break; }
        const size_t ie = calls_body.find(detail::kDsmlInvClose, is + ip_len);
        if (ie == std::string::npos) { all_ok = false; break; }
        DsmlParsedCall pc;
        if (!detail::parse_one_invoke(calls_body.substr(is, ie + ic_len - is),
                                      id_prefix + std::to_string(parsed.size()), pc)) {
            all_ok = false;
            break;
        }
        parsed.push_back(std::move(pc));
        cur = ie + ic_len;
    }

    if (!all_ok || parsed.empty()) {
        out.content = rest;
        return out;
    }

    size_t content_end = cs;
    if (content_end >= 2 && rest[content_end - 1] == '\n' && rest[content_end - 2] == '\n') {
        content_end -= 2;
    } else if (content_end >= 1 && rest[content_end - 1] == '\n') {
        content_end -= 1;
    }
    out.content = rest.substr(0, content_end);
    out.tool_calls = std::move(parsed);
    const std::string after = detail::trim_ws(rest.substr(ce + std::strlen(detail::kDsmlCallsClose)));
    if (!after.empty()) {
        if (!out.content.empty()) out.content += "\n";
        out.content += after;
    }
    return out;
}

struct DsmlStreamEvents {
    std::string reasoning_delta;
    std::string content_delta;
    std::vector<DsmlParsedCall> tool_calls;
};

class DsmlStreamParser {
public:
    explicit DsmlStreamParser(bool started_in_thinking, std::string id_prefix = "call_")
        : state_(started_in_thinking ? State::Thinking : State::Content),
          id_prefix_(std::move(id_prefix)) {}

    DsmlStreamEvents feed(const std::string& chunk) {
        DsmlStreamEvents ev;
        if (chunk.empty()) return ev;
        buf_.append(chunk);
        pump(ev, false);
        return ev;
    }

    DsmlStreamEvents finish() {
        DsmlStreamEvents ev;
        pump(ev, true);
        if (!utf8_r_hold_.empty()) { ev.reasoning_delta.append(utf8_r_hold_); utf8_r_hold_.clear(); }
        if (!utf8_c_hold_.empty()) { ev.content_delta.append(utf8_c_hold_); utf8_c_hold_.clear(); }
        return ev;
    }

    int tool_call_count() const { return call_idx_; }

private:
    enum class State { Thinking, Content, Calls };
    State state_ = State::Content;
    std::string id_prefix_;
    std::string buf_;
    std::string calls_raw_;
    std::string utf8_r_hold_;
    std::string utf8_c_hold_;
    int call_idx_ = 0;

    static void emit_utf8_safe(std::string& hold, const std::string& s, std::string& out, bool flush_all) {
        if (s.empty() && !flush_all) return;
        hold.append(s);
        const size_t n = flush_all ? hold.size() : detail::utf8_complete_prefix(hold);
        if (n > 0) {
            out.append(hold, 0, n);
            hold.erase(0, n);
        }
    }

    void pump(DsmlStreamEvents& ev, bool eof) {
        while (!buf_.empty()) {
            if (state_ == State::Thinking) {
                const size_t cc = buf_.find(detail::kThinkCloseTag);
                if (cc != std::string::npos) {
                    if (cc > 0) emit_utf8_safe(utf8_r_hold_, buf_.substr(0, cc), ev.reasoning_delta, true);
                    buf_.erase(0, cc + std::strlen(detail::kThinkCloseTag));
                    state_ = State::Content;
                    continue;
                }
                if (eof) {
                    emit_utf8_safe(utf8_r_hold_, buf_, ev.reasoning_delta, true);
                    buf_.clear();
                    return;
                }
                const char* tags[1] = {detail::kThinkCloseTag};
                const size_t keep = detail::pending_suffix_match(buf_, tags, 1);
                if (buf_.size() > keep) {
                    emit_utf8_safe(utf8_r_hold_, buf_.substr(0, buf_.size() - keep), ev.reasoning_delta, false);
                    buf_.erase(0, buf_.size() - keep);
                }
                return;
            }
            if (state_ == State::Content) {
                const size_t cs = buf_.find(detail::kDsmlCallsOpen);
                if (cs != std::string::npos) {
                    size_t cend = cs;
                    if (cend >= 2 && buf_[cend - 1] == '\n' && buf_[cend - 2] == '\n') cend -= 2;
                    else if (cend >= 1 && buf_[cend - 1] == '\n') cend -= 1;
                    if (cend > 0) emit_utf8_safe(utf8_c_hold_, buf_.substr(0, cend), ev.content_delta, true);
                    calls_raw_ = buf_.substr(cend, cs - cend + std::strlen(detail::kDsmlCallsOpen));
                    buf_.erase(0, cs + std::strlen(detail::kDsmlCallsOpen));
                    state_ = State::Calls;
                    continue;
                }
                if (eof) {
                    emit_utf8_safe(utf8_c_hold_, buf_, ev.content_delta, true);
                    buf_.clear();
                    return;
                }
                const char* tags[3] = {"\n\n<｜DSML｜ calls>", "\n<｜DSML｜ calls>", detail::kDsmlCallsOpen};
                const size_t keep = detail::pending_suffix_match(buf_, tags, 3);
                if (buf_.size() > keep) {
                    emit_utf8_safe(utf8_c_hold_, buf_.substr(0, buf_.size() - keep), ev.content_delta, false);
                    buf_.erase(0, buf_.size() - keep);
                }
                return;
            }
            if (state_ == State::Calls) {
                const size_t ce = buf_.find(detail::kDsmlCallsClose);
                if (ce != std::string::npos) {
                    calls_raw_.append(buf_, 0, ce + std::strlen(detail::kDsmlCallsClose));
                    buf_.erase(0, ce + std::strlen(detail::kDsmlCallsClose));
                    auto pc = parse_dsv41_completion(calls_raw_, false, id_prefix_);
                    if (!pc.tool_calls.empty()) {
                        for (auto& c : pc.tool_calls) {
                            c.id = id_prefix_ + std::to_string(call_idx_++);
                            ev.tool_calls.push_back(std::move(c));
                        }
                    } else {
                        emit_utf8_safe(utf8_c_hold_, calls_raw_, ev.content_delta, true);
                    }
                    calls_raw_.clear();
                    state_ = State::Content;
                    continue;
                }
                if (eof) {
                    calls_raw_.append(buf_);
                    buf_.clear();
                    emit_utf8_safe(utf8_c_hold_, calls_raw_, ev.content_delta, true);
                    calls_raw_.clear();
                    state_ = State::Content;
                    return;
                }
                return;
            }
        }
    }
};

} // namespace dsv41
} // namespace hf
