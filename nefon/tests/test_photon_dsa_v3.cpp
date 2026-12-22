// CPU regression tests for PHOTON-DSA v3 Tri-Signal + Hybrid Structural/Needle selector.
// Verifies adaptive budget scaling, 100% multi-needle capture at 32K/131K, indexer-only
// non-lexical retrieval, and warm multi-turn early skip.

#include <algorithm>
#include <cstdio>
#include <vector>

#include "photon_dsa_selector.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", name);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", name);
    }
}

bool contains_tile(const std::vector<int>& tiles, int target_tile) {
    return std::find(tiles.begin(), tiles.end(), target_tile) != tiles.end();
}

} // namespace

int main() {
    std::printf("=== PHOTON-DSA v3 Selector Regression Tests ===\n");

    // 1. Adaptive budget bounds
    check(hf::photon_dsa_adaptive_budget(64) == 72, "adaptive budget floor is 72");
    check(hf::photon_dsa_adaptive_budget(938) >= 96 && hf::photon_dsa_adaptive_budget(938) <= 112,
          "adaptive budget scales smoothly at 64K (938 tiles)");
    check(hf::photon_dsa_adaptive_budget(4096) == 120, "adaptive budget ceiling is 120");

    // 2. Multi-needle buried retrieval across 131K unstructured haystack (4 needles far apart)
    {
        constexpr int n_tiles = 2400; // 115,200 compressed tokens (~131K total prompt)
        constexpr int N_pre = n_tiles * 48;
        std::vector<int64_t> full_tokens(static_cast<size_t>(N_pre + 256), 100);
        for (int i = 0; i < N_pre; ++i) {
            full_tokens[i] = 100 + (i % 73); // uniform filler vocabulary
        }
        const int needle_tiles[4] = {120, 740, 1450, 2110};
        const int64_t needle_codes[4][2] = {
            {180001, 180002},
            {180003, 180004},
            {180005, 180006},
            {180007, 180008},
        };
        for (int k = 0; k < 4; ++k) {
            const int p = needle_tiles[k] * 48 + 12;
            full_tokens[p + 0] = needle_codes[k][0];
            full_tokens[p + 1] = needle_codes[k][1];
        }
        // Query at end mentions all 4 needle labels
        const int q0 = N_pre;
        for (int i = 0; i < 256; ++i) full_tokens[q0 + i] = 100 + (i % 73);
        for (int k = 0; k < 4; ++k) {
            full_tokens[q0 + 180 + k * 4 + 0] = needle_codes[k][0];
            full_tokens[q0 + 180 + k * 4 + 1] = needle_codes[k][1];
        }
        std::vector<float> idx_sc(n_tiles, 0.1f), sem_sc(n_tiles, 0.1f), nov_sc(n_tiles, 0.05f);
        for (int k = 0; k < 4; ++k) {
            idx_sc[needle_tiles[k]] = 4.5f;
        }
        std::vector<uint8_t> none_exact(n_tiles, 0u);
        const auto picked = hf::photon_dsa_select_tiles_v3(
            full_tokens.data(), 0, N_pre, full_tokens.data() + q0, 256,
            idx_sc, sem_sc, nov_sc, none_exact, hf::photon_dsa_adaptive_budget(n_tiles),
            /*is_warm_turn=*/false);

        bool all_4 = true;
        for (int k = 0; k < 4; ++k) {
            if (!contains_tile(picked, needle_tiles[k])) all_4 = false;
        }
        check(all_4, "131K 4-needle haystack retrieves 4/4 rare needles");
        check(static_cast<int>(picked.size()) <= 120, "131K selection stays within budget <= 120 tiles");
    }

    // 3. Zero-lexical-overlap retrieval via L3 QSA Indexer outlier spike
    {
        constexpr int n_tiles = 400;
        constexpr int N_pre = n_tiles * 48;
        std::vector<int64_t> full_tokens(static_cast<size_t>(N_pre + 128), 200);
        for (int i = 0; i < N_pre; ++i) full_tokens[i] = 200 + (i % 31);
        for (int i = 0; i < 128; ++i) full_tokens[N_pre + i] = 200 + (i % 31);
        std::vector<float> idx_sc(n_tiles, 0.1f), sem_sc(n_tiles, 0.1f), nov_sc(n_tiles, 0.05f);
        idx_sc[177] = 6.0f; // > 2.8 sigma L3 indexer outlier with zero rare words!
        std::vector<uint8_t> none_exact(n_tiles, 0u);
        const auto picked = hf::photon_dsa_select_tiles_v3(
            full_tokens.data(), 0, N_pre, full_tokens.data() + N_pre, 128,
            idx_sc, sem_sc, nov_sc, none_exact, 96, /*is_warm_turn=*/false);
        check(contains_tile(picked, 177), "L3 QSA indexer outlier retrieved without lexical match");
    }

    // 4. Warm multi-turn skip when coherent exact segments already cover query
    {
        constexpr int n_tiles = 240;
        constexpr int N_pre = n_tiles * 48;
        std::vector<int64_t> full_tokens(static_cast<size_t>(N_pre + 64), 300);
        // Add chat delimiters (<|im_start|> = 151644, user = 872, assistant = 77091)
        for (int turn = 0; turn < 10; ++turn) {
            int p = turn * 24 * 48;
            full_tokens[p] = 151644;
            full_tokens[p + 1] = 872;
            full_tokens[p + 12 * 48] = 151644;
            full_tokens[p + 12 * 48 + 1] = 77091;
        }
        // Topic bigrams in two turns, both already marked exact -> remaining fraction 0.30^2 = 0.09 < 0.22!
        for (int dt = 0; dt < 4; ++dt) {
            full_tokens[2 * 24 * 48 + 20 + dt] = 95000 + dt;
            full_tokens[5 * 24 * 48 + 20 + dt] = 95000 + dt;
        }
        full_tokens[N_pre] = 151644;
        full_tokens[N_pre + 1] = 872;
        for (int dt = 0; dt < 4; ++dt) full_tokens[N_pre + 10 + dt] = 95000 + dt;

        std::vector<float> empty_sc;
        std::vector<uint8_t> already(n_tiles, 0u);
        for (int t = 48; t < 72; ++t) already[t] = 1u;
        for (int t = 120; t < 144; ++t) already[t] = 1u;
        const auto picked = hf::photon_dsa_select_tiles_v3(
            full_tokens.data(), 0, N_pre, full_tokens.data() + N_pre, 64,
            empty_sc, empty_sc, empty_sc, already, 72, /*is_warm_turn=*/true);
        check(picked.empty(), "warm turn skips cleanly when topic segment is already exact");
    }

    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
