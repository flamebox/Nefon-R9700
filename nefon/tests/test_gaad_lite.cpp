// Unit tests for GaaD-lite deterministic XML <tool_call> jump-forward drafter (CPU only).
// Exit code: 0 = passed, 1 = failed.
//
// Covers: tool/parameter extraction, exact Qwen4 XML trigger prefixes,
// multi-parameter sequencing, ambiguity suppression, token max-draft cap,
// rejection cooldown, and NEFON_GAAD_LITE=0 / disabled opt-out.

#include "gaad_lite_drafter.hpp"
#include "json.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace hf;
using nlohmann::json;

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    std::printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond) ++g_fail;
}

std::vector<int> char_encode(const std::string& s) {
    std::vector<int> out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(1000 + static_cast<int>(c));
    return out;
}

json schema_weather_only() {
    return json::parse(R"([
      {"type":"function","function":{"name":"weather","description":"",
       "parameters":{"type":"object",
         "properties":{"city":{"type":"string"},"days":{"type":"integer"}},
         "required":["city","days"]}}}
    ])");
}

json schema_three_tools() {
    return json::parse(R"([
      {"type":"function","function":{"name":"weather","description":"",
       "parameters":{"type":"object",
         "properties":{"city":{"type":"string"},"days":{"type":"integer"}},
         "required":["city","days"]}}},
      {"type":"function","function":{"name":"no_schema","description":"",
       "parameters":{"type":"object","properties":{}}}},
      {"name":"calc","description":"",
       "input_schema":{"type":"object",
         "properties":{"expr":{"type":"string"},"precision":{"type":"integer"}},
         "required":["expr"]}}
    ])");
}

void test_tool_extraction() {
    std::printf("tool and parameter extraction\n");
    const auto defs = GaaDLiteDrafter::extract_tools(schema_three_tools());
    check(defs.size() == 3, "extracts 3 tool definitions");
    if (defs.size() != 3) return;
    check(defs[0].name == "weather", "extracts OpenAI function name");
    check((defs[0].params == std::vector<std::string>{"city", "days"}),
          "preserves required/parameter order (city -> days)");
    check(defs[1].name == "no_schema" && defs[1].params.empty(),
          "zero-parameter tool has empty parameter list");
    check(defs[2].name == "calc", "extracts Anthropic-style name");
    check((defs[2].params == std::vector<std::string>{"expr", "precision"}),
          "uses required array order first, then remaining properties");
    check(GaaDLiteDrafter::extract_tools(json::object()).empty(),
          "non-array tools schema yields no definitions");
}

void test_xml_prefix_triggers() {
    std::printf("deterministic XML prefix triggers\n");
    GaaDLiteDrafter d(GaaDLiteDrafter::extract_tools(schema_weather_only()), char_encode);

    check(d.draft_text("<tool_call>") ==
              "\n<function=weather>\n<parameter=city>\n",
          "tail <tool_call> drafts newline + function + first parameter");
    check(d.draft_text("<tool_call>\n") ==
              "<function=weather>\n<parameter=city>\n",
          "tail <tool_call>\\n drafts function + first parameter");
    check(d.draft_text("<tool_call>\n<function=") ==
              "weather>\n<parameter=city>\n",
          "tail <tool_call>\\n<function= drafts tool name + first parameter");
    check(d.draft_text("<tool_call>\n<function=wea") ==
              "ther>\n<parameter=city>\n",
          "partial unique tool name completes deterministically");
    check(d.draft_text("<tool_call>\n<function=weather>") ==
              "\n<parameter=city>\n",
          "complete function header without newline drafts first parameter");
    check(d.draft_text("<tool_call>\n<function=weather>\n") ==
              "<parameter=city>\n",
          "complete function header newline drafts first parameter");
    check(d.draft_text("plain prose\n<tool_call>\n<function=weather>\n").size() > 0,
          "prose before the call does not block structural jump-forward");
    check(d.draft_text("plain prose mentioning <tool_call> nowhere yet").empty(),
          "no <tool_call> marker yields no draft");
    check(d.draft_text("<tool_call>\n<function=weather>\n<parameter=city>\n") .empty(),
          "never drafts freeform parameter values");
    check(d.draft_text("<tool_call>\n<function=weather>\n<parameter=city>\nHanoi").empty(),
          "never drafts while inside a parameter value");

    // Zero-parameter tool jumps straight to closure.
    const std::vector<GaaDToolDef> zero_tools = {{"no_schema", {}}};
    GaaDLiteDrafter z(zero_tools, char_encode);
    check(z.draft_text("<tool_call>\n<function=no_schema>\n") ==
              "</function>\n</tool_call>",
          "zero-parameter tool drafts </function>\\n</tool_call> after header");
}

void test_multi_parameter_sequencing() {
    std::printf("multi-parameter sequencing\n");
    GaaDLiteDrafter d(GaaDLiteDrafter::extract_tools(schema_weather_only()), char_encode);
    const std::string head = "<tool_call>\n<function=weather>\n";

    check(d.draft_text(head + "<parameter=city>\nHanoi\n</parameter>\n") ==
              "<parameter=days>\n",
          "after first </parameter>\\n drafts next parameter header");
    check(d.draft_text(head + "<parameter=city>\nHanoi\n</parameter>") ==
              "\n<parameter=days>\n",
          "after first </parameter> without newline drafts newline + next parameter");
    check(d.draft_text(head + "<parameter=city>\nHanoi\n</parameter>\n"
                       "<parameter=days>\n3\n</parameter>\n") ==
              "</function>\n</tool_call>",
          "after all declared parameters drafts </function>\\n</tool_call>");
    check(d.draft_text(head + "<parameter=city>\nHanoi\n</parameter>\n"
                       "<parameter=days>\n3\n</parameter>") ==
              "\n</function>\n</tool_call>",
          "closure without trailing newline keeps exact XML newline");
    check(d.draft_text(head + "<parameter=days>\n3\n</parameter>\n").empty(),
          "out-of-order parameter list is ambiguous and produces no draft");
    check(d.draft_text(head + "<parameter=unknown>\n3\n</parameter>\n").empty(),
          "unknown parameter is not predicted");
    check(d.draft_text(head + "<parameter=city>\nHanoi\n</parameter>\n"
                       "<parameter=days>\n3\n</parameter>\n"
                       "</function>\n</tool_call>").empty(),
          "closed </tool_call> yields no further draft");
}

void test_ambiguity_and_forced_tool() {
    std::printf("ambiguity suppression and forced tool\n");
    const auto defs = GaaDLiteDrafter::extract_tools(schema_three_tools());
    GaaDLiteDrafter multi(defs, char_encode);

    check(multi.draft_text("<tool_call>").empty(),
          "multiple tools before name: <tool_call> is ambiguous -> 0 drafts");
    check(multi.draft_text("<tool_call>\n").empty(),
          "multiple tools before name: <tool_call>\\n is ambiguous -> 0 drafts");
    check(multi.draft_text("<tool_call>\n<function=").empty(),
          "multiple tools before name: <function= is ambiguous -> 0 drafts");
    check(multi.draft_text("<tool_call>\n<function=wea") ==
              "ther>\n<parameter=city>\n",
          "unique partial tool name resolves even with multiple tools");
    check(multi.draft_text("<tool_call>\n<function=zzz").empty(),
          "unknown partial tool name yields no draft");
    const std::vector<GaaDToolDef> shared_tools = {{"get_weather", {"city"}},
                                                   {"get_time", {"zone"}}};
    GaaDLiteDrafter shared(shared_tools, char_encode);
    check(shared.draft_text("<tool_call>\n<function=get_").empty(),
          "ambiguous partial tool name yields no draft");
    check(shared.draft_text("<tool_call>\n<function=get_w") ==
              "eather>\n<parameter=city>\n",
          "unique partial across shared-prefix tools resolves");

    GaaDLiteDrafter forced(defs, char_encode, "weather");
    check(forced.draft_text("<tool_call>\n") ==
              "<function=weather>\n<parameter=city>\n",
          "forced_tool_name disambiguates schema prefix");
    check(forced.draft_text("<tool_call>\n<function=") ==
              "weather>\n<parameter=city>\n",
          "forced_tool_name disambiguates partial function tag");
}

void test_token_limit_and_cooldown() {
    std::printf("token cap and rejection cooldown\n");
    GaaDLiteDrafter d(GaaDLiteDrafter::extract_tools(schema_weather_only()), char_encode);
    const std::string tail = "<tool_call>\n<function=weather>\n";

    const std::string full = d.draft_text(tail);
    const auto all = d.draft(tail, 64, 1);
    check(!all.empty(), "tokenizes deterministic suffix");
    check(all.size() == std::min<size_t>(full.size(), GaaDLiteDrafter::kMaxDraftTokens),
          "caps draft length to engine external draft maximum");

    const auto four = d.draft(tail, 4, 2);
    // Explicit expected first 4 chars of "<parameter=city>\n".
    check(four.size() == 4 && four[0] == 1000 + '<' && four[1] == 1000 + 'p' &&
              four[2] == 1000 + 'a' && four[3] == 1000 + 'r',
          "token IDs correspond to the structural suffix prefix");
    check(d.draft(tail, 0, 3).empty(), "max_draft <= 0 produces no draft");

    // Rejection cooldown at the same (seq_len, tail).
    const auto first = d.draft(tail, 8, 100);
    check(!first.empty(), "initial draft at position succeeds");
    d.observe(100, 0);
    check(d.draft(tail, 8, 100).empty(),
          "rejected draft at same seq_len/tail is suppressed by cooldown");
    const auto next_pos = d.draft(tail, 8, 101);
    check(!next_pos.empty(), "advancing seq_len clears position cooldown");
    d.observe(101, 1);
    check(!d.draft(tail, 8, 101).empty(),
          "accepted draft clears cooldown at same position");
}

void test_opt_out() {
    std::printf("NEFON_GAAD_LITE opt-out\n");
    check(gaad_lite_env_enabled(nullptr), "unset NEFON_GAAD_LITE defaults to enabled");
    check(gaad_lite_env_enabled(""), "empty NEFON_GAAD_LITE defaults to enabled");
    check(gaad_lite_env_enabled("1"), "NEFON_GAAD_LITE=1 enables");
    check(!gaad_lite_env_enabled("0"), "NEFON_GAAD_LITE=0 disables");
    check(gaad_lite_enabled() == gaad_lite_env_enabled(std::getenv("NEFON_GAAD_LITE")),
          "cached process toggle matches parsed environment");

    GaaDLiteDrafter off(GaaDLiteDrafter::extract_tools(schema_weather_only()),
                        char_encode, "", /*enabled=*/false);
    check(off.draft_text("<tool_call>\n").empty(),
          "disabled drafter produces no structural text");
    check(off.draft("<tool_call>\n", 8, 1).empty(),
          "disabled drafter produces no draft tokens");
    off.set_enabled(true);
    check(!off.draft("<tool_call>\n", 8, 1).empty(),
          "re-enabled drafter produces drafts again");
}

} // namespace

int main() {
    std::printf("== gaad lite drafter ==\n");
    test_tool_extraction();
    test_xml_prefix_triggers();
    test_multi_parameter_sequencing();
    test_ambiguity_and_forced_tool();
    test_token_limit_and_cooldown();
    test_opt_out();
    std::printf("== gaad lite drafter: %s (%d failed) ==\n",
                g_fail ? "FAILED" : "passed", g_fail);
    return g_fail ? 1 : 0;
}
