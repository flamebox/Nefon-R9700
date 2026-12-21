// Unit test for the repetition-loop detector (CPU only, no model weights).
//
//   * synthetic period-P cycle  -> detected with period P
//   * natural-looking text      -> not detected
//   * two-strike confirmation    -> needs the loop to persist
#include "loop_detector.hpp"

#include <cstdio>
#include <random>
#include <string>
#include <vector>

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char* label) {
    if (ok) { ++g_pass; std::printf("  [ok]   %s\n", label); }
    else    { ++g_fail; std::printf("  [FAIL] %s\n", label); }
}

int main() {
    using hf::LoopDetector;

    // 1) synthetic period-20 cycle
    {
        LoopDetector d;
        d.enabled = true;
        std::vector<int64_t> base(20);
        for (int i = 0; i < 20; ++i) base[i] = 1000 + i;
        for (int rep = 0; rep < 800; ++rep)
            for (int i = 0; i < 20; ++i) d.add(base[i], "x");
        const int p = d.detect();
        char buf[128];
        std::snprintf(buf, sizeof(buf), "synthetic period-20 cycle detected (got %d)", p);
        check(p == 20, buf);
    }

    // 2) natural text (no periodicity) must not trip
    {
        LoopDetector d;
        d.enabled = true;
        std::mt19937 rng(1234);
        for (int i = 0; i < 20000; ++i) d.add(static_cast<int64_t>(rng() % 50000 + 1000), "y");
        const int p = d.detect();
        char buf[128];
        std::snprintf(buf, sizeof(buf), "random token stream not flagged (got %d)", p);
        check(p == 0, buf);
    }

    // 3) realistic-ish repetition (a 12-token block repeated 300x) is flagged
    {
        LoopDetector d;
        d.enabled = true;
        const char* frag[] = {"const", " ", "x", " =", " document", ".getElementById", "(", "'a'", ");", "\n", "  ", "if"};
        for (int rep = 0; rep < 400; ++rep)
            for (const char* f : frag) d.add(static_cast<int64_t>(std::hash<std::string>{}(f) % 5000 + 10), f);
        const int p = d.detect();
        char buf[128];
        std::snprintf(buf, sizeof(buf), "repeated code fragment detected (got %d)", p);
        check(p > 0, buf);
    }

    // 4) two-strike confirmation
    {
        LoopDetector d;
        d.enabled = true;
        std::vector<int64_t> base(20);
        for (int i = 0; i < 20; ++i) base[i] = 1000 + i;
        for (int rep = 0; rep < 800; ++rep)
            for (int i = 0; i < 20; ++i) d.add(base[i], "x");
        check(d.confirm() == 0, "first detection alone does not confirm");
        check(d.confirm() == 20, "second detection confirms the loop");
        check(d.is_tripped(), "tripped flag set");
    }

    // 5) a loop that stops is not confirmed
    {
        LoopDetector d;
        d.enabled = true;
        std::vector<int64_t> base(20);
        for (int i = 0; i < 20; ++i) base[i] = 1000 + i;
        for (int rep = 0; rep < 800; ++rep)
            for (int i = 0; i < 20; ++i) d.add(base[i], "x");
        d.confirm();                                  // strike 1
        for (int i = 0; i < 5000; ++i) d.add(900000 + i, "z");  // loop broken
        check(d.confirm() == 0, "broken loop resets the strike counter");
        check(!d.is_tripped(), "not tripped after the loop was broken");
    }

    // 6) disabled detector costs nothing
    {
        LoopDetector d;
        d.enabled = false;
        for (int i = 0; i < 10000; ++i) d.add(i, "q");
        check(d.detect() == 0 && d.toks.empty(), "disabled detector records nothing");
    }

    // 7) semantic (non-periodic) repetition: the model restates the same plan
    //    with small variations -> caught by the n-gram check
    {
        LoopDetector d;
        d.enabled = true;
        std::mt19937 rng(99);
        const char* blocks[] = {
            "Reduced motion: matchMedia('(prefers-reduced-motion: reduce)').matches -> running=false initially; CSS stops animations. "
            "Pause when hidden: document.addEventListener('visibilitychange', ...) sets last=performance.now() to avoid jumps. "
            "Static SVG: legs drawn at computed static coordinates; JS updates overwrite. ",
            "Bicycle geometry: rear wheel (430,440), front (620,440), r=52. Crank center (525,438). Crank r=30. Saddle (455,350). "
            "Handlebar (600,352). Frame lines: rear axle to crank, crank to saddle area, saddle to handlebar top tube, "
            "handlebar to front axle fork, rear axle to saddle seat tube. ",
            "Wheel rotation: angle = crankAngle * ratio? Wheel radius 55, crank 26 -> wheel angle = crankAngle * 26/55. "
            "Or independent: wheelAngle += speed*dt*wheelSpeed. Fine. Loop: requestAnimationFrame; dt = now - last; "
            "if paused or hidden skip update but keep the frame loop alive. ",
            "Pelican: body ellipse center (445,300) rx 55 ry 42. Neck: path from body top (470,265) to head (505,215). "
            "Head circle r=20 at (505,215). Beak: long triangle. Legs: two bone IK chains hip-knee-foot solved per frame "
            "so the feet stay exactly on the pedals. ",
        };
        auto toks_of = [](const std::string& s) {
            std::vector<std::string> v; size_t p = 0;
            while (p < s.size()) {
                size_t q = s.find(' ', p);
                if (q == std::string::npos) q = s.size();
                v.push_back(s.substr(p, q - p)); p = q + 1;
            }
            return v;
        };
        for (int rep = 0; rep < 150; ++rep) {
            const std::string& b = blocks[rep % 4];
            for (const auto& w : toks_of(b)) d.add(static_cast<int64_t>(std::hash<std::string>{}(w) % 100000 + 1), w.c_str());
            for (int i = 0; i < 8; ++i) d.add(static_cast<int64_t>(rng() % 100000 + 1), "noise");
        }
        const double ratio = d.ngram_repeat_ratio();
        char buf[128];
        std::snprintf(buf, sizeof(buf), "semantic loop caught by n-gram check (ratio=%.3f)", ratio);
        check(ratio >= 0.45, buf);
        check(d.detect_any() > 0, "detect_any() flags the semantic loop");
    }

    // 8) the real artifact: a hard 20-token period (recorded from a live runaway)
    {
        LoopDetector d;
        d.enabled = true;
        const std::vector<int64_t> ids = {
            18,15,4838,22,220,21,15,11,15,2715, 18,15,11,22,220,21,15,11,15,2715};
        for (int rep = 0; rep < 3000; ++rep)
            for (int64_t t : ids) d.add(t, " ");
        check(d.detect() > 0, "live artifact (20-token period) is detected");
    }


    // 9) long-span duplication: the model rewrites the same plan over and over
    //    (not an exact period) -> caught by dup_ratio, while steadily progressing
    //    reasoning stays well below the threshold.
    {
        LoopDetector d;
        d.enabled = true;
        std::mt19937 rng(7);
        // (a) progressing reasoning: every block is new
        for (int i = 0; i < 30000; ++i) d.add(static_cast<int64_t>(rng() % 1000000 + 1), "w");
        const double progressing = d.dup_ratio();
        // (b) not converging: the same four blocks are rewritten over and over
        LoopDetector e;
        e.enabled = true;
        const std::vector<std::vector<int64_t>> blocks = {
            {11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42},
            {51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82},
            {91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122},
        };
        for (int rep = 0; rep < 700; ++rep)
            for (const auto& b : blocks)
                for (int64_t t : b) e.add(t, "x");
        const double looping = e.dup_ratio();
        char buf[160];
        std::snprintf(buf, sizeof(buf), "progressing reasoning stays below threshold (dup=%.3f)", progressing);
        check(progressing < 0.35, buf);
        std::snprintf(buf, sizeof(buf), "non-converging reasoning is flagged (dup=%.3f)", looping);
        check(looping > 0.35, buf);
        check(e.dup_persisting(0.35) || e.dup_persisting(0.35), "dup_persisting needs two strikes");
    }

    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
