// CPU unit test for DeepSeek-V4.1 DSML parser (non-streaming and incremental streaming).
#include "dsv41_dsml.hpp"
#include <cstdio>
#include <string>
#include <vector>

namespace {
int g_pass = 0, g_fail = 0;
void check(bool ok, const char* msg) {
    if (ok) { ++g_pass; std::printf("  [ok]   %s\n", msg); }
    else    { ++g_fail; std::printf("  [FAIL] %s\n", msg); }
}
} // namespace

int main() {
    using namespace hf::dsv41;

    // 1. Single call with thinking + string/non-string params
    const std::string s1 =
        "Let me check weather.</think>Sure!\n\n"
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"get_weather\">\n"
        "<｜DSML｜ parameter name=\"city\" string=\"true\">Hà Nội</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"meta\" string=\"false\">{\"unit\": \"c\", \"arr\": [1, true]}</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>";
    auto p1 = parse_dsv41_completion(s1, true, "c_");
    check(p1.reasoning == "Let me check weather.", "single call reasoning extracted");
    check(p1.content == "Sure!", "single call preamble content preserved");
    check(p1.tool_calls.size() == 1 && p1.tool_calls[0].name == "get_weather", "single call name parsed");
    auto j1 = nlohmann::json::parse(p1.tool_calls[0].arguments_json);
    check(j1["city"] == "Hà Nội" && j1["days"] == 3 && j1["meta"]["unit"] == "c" && j1["meta"]["arr"][1] == true,
          "single call UTF-8 string + int + nested JSON parsed");

    // 2. Parallel calls + namespace::name + zero-arg call
    const std::string s2 =
        "plan</think>\n\n"
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"math::add\">\n"
        "<｜DSML｜ parameter name=\"a\" string=\"false\">7</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "<｜DSML｜ invoke name=\"get_time\">\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>";
    auto p2 = parse_dsv41_completion(s2, true, "p_");
    check(p2.content.empty() && p2.tool_calls.size() == 2, "parallel calls count=2, empty content");
    check(p2.tool_calls[0].name == "math::add" && p2.tool_calls[0].id == "p_0", "parallel[0] namespace::name + id");
    check(p2.tool_calls[1].name == "get_time" && p2.tool_calls[1].arguments_json == "{}", "parallel[1] zero-arg call");

    // 3. Streaming chunk-by-chunk parity (chunk sizes 1, 2, 5, 13 bytes — splits multi-byte UTF-8 and tags!)
    for (size_t csz : {size_t(1), size_t(2), size_t(5), size_t(13)}) {
        DsmlStreamParser sp(true, "c_");
        std::string r_acc, c_acc;
        std::vector<DsmlParsedCall> tcs;
        for (size_t i = 0; i < s1.size(); i += csz) {
            auto ev = sp.feed(s1.substr(i, csz));
            r_acc += ev.reasoning_delta;
            c_acc += ev.content_delta;
            // Verify emitted content delta is valid JSON-dumpable UTF-8 at every chunk!
            nlohmann::json test_j = {{"r", ev.reasoning_delta}, {"c", ev.content_delta}};
            (void)test_j.dump();
            tcs.insert(tcs.end(), ev.tool_calls.begin(), ev.tool_calls.end());
        }
        auto fin = sp.finish();
        r_acc += fin.reasoning_delta;
        c_acc += fin.content_delta;
        tcs.insert(tcs.end(), fin.tool_calls.begin(), fin.tool_calls.end());
        std::string lbl = "streaming parity chunk_size=" + std::to_string(csz);
        check(r_acc == p1.reasoning && c_acc == p1.content && tcs.size() == 1 &&
              tcs[0].name == p1.tool_calls[0].name && tcs[0].arguments_json == p1.tool_calls[0].arguments_json,
              lbl.c_str());
    }

    // 4. Truncated/malformed DSML falls back cleanly to content
    const std::string s4 = "Hello\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"broken\">";
    auto p4 = parse_dsv41_completion(s4, false);
    check(p4.tool_calls.empty() && p4.content == s4, "truncated DSML falls back cleanly to content");

    // 5. Truncated thinking (no </think>) keeps text in reasoning
    auto p5 = parse_dsv41_completion("still thinking...", true);
    check(p5.reasoning == "still thinking..." && p5.content.empty(), "truncated thinking preserved in reasoning");

    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
