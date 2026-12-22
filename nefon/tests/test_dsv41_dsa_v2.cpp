#include "dsv41_kernels.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace hf::dsv41;

static int g_fails = 0;
static void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("  [FAIL] %s\n", msg);
        ++g_fails;
    } else {
        std::printf("  [ok] %s\n", msg);
    }
}

static void check_invariants(const Dsv41GpuExpertLru& c) {
    if (!c.use_s3fifo) return;
    if (c.s_cnt + c.m_cnt != c.count) {
        std::printf("  [FAIL] invariant s_cnt(%d)+m_cnt(%d) != count(%d)\n", c.s_cnt, c.m_cnt, c.count);
        ++g_fails;
        return;
    }
    std::vector<int> seen(c.capacity, 0);
    for (int i = 0; i < c.s_cnt; ++i) {
        int s = c.q_s[(c.s_head + i) % c.capacity];
        if (s < 0 || s >= c.count || ++seen[s] != 1) { ++g_fails; return; }
    }
    for (int i = 0; i < c.m_cnt; ++i) {
        int s = c.q_m[(c.m_head + i) % c.capacity];
        if (s < 0 || s >= c.count || ++seen[s] != 1) { ++g_fails; return; }
    }
    int live = 0;
    for (int s = 0; s < c.count; ++s) {
        if (c.slot_key[s] != 0xFFFFFFFFu) {
            int l = static_cast<int>(c.slot_key[s] >> 16);
            int e = static_cast<int>(c.slot_key[s] & 0xFFFFu);
            if (c.key_to_slot[l * Dsv41GpuExpertLru::kMaxExperts + e] != s) { ++g_fails; return; }
            ++live;
        }
    }
    int map_live = 0;
    for (int16_t v : c.key_to_slot) if (v >= 0) ++map_live;
    if (live != map_live) { ++g_fails; }
}

static void test_s3fifo_scan_resistance() {
    Dsv41GpuExpertLru s3, lru;
    s3.init_meta_only(131, true);
    lru.init_meta_only(131, false);

    // Seed 40 hot recurring domain experts (touched twice so they promote to M).
    for (int pass = 0; pass < 3; ++pass) {
        for (int e = 0; e < 40; ++e) {
            if (s3.touch_slot(e % 40, e) < 0) s3.acquire_slot_evict_skip(e % 40, e, e % 40, nullptr, nullptr);
            if (lru.touch_slot(e % 40, e) < 0) lru.acquire_slot_evict_skip(e % 40, e, e % 40, nullptr, nullptr);
        }
    }
    check_invariants(s3);

    // Flood with 1,500 one-hit-wonder speculative draft garbage experts (simulating 30 T=6 steps).
    int gid = 0;
    for (int step = 0; step < 30; ++step) {
        for (int k = 0; k < 50; ++k) {
            int l = k % 40;
            int e = 50 + (gid % 320);
            ++gid;
            if (s3.peek_slot(l, e) < 0) s3.acquire_slot_evict_skip(l, e, l, nullptr, nullptr);
            if (lru.peek_slot(l, e) < 0) lru.acquire_slot_evict_skip(l, e, l, nullptr, nullptr);
        }
        // Interleave occasional access to hot set (every 3 steps, simulating 150 misses between reuse > 131 LRU cap)
        if (step % 3 == 2) {
            for (int e = 0; e < 40; ++e) {
                if (s3.touch_slot(e % 40, e) < 0) s3.acquire_slot_evict_skip(e % 40, e, e % 40, nullptr, nullptr);
                if (lru.touch_slot(e % 40, e) < 0) lru.acquire_slot_evict_skip(e % 40, e, e % 40, nullptr, nullptr);
            }
        }
        check_invariants(s3);
    }

    int s3_hits = 0, lru_hits = 0;
    for (int e = 0; e < 40; ++e) {
        if (s3.peek_slot(e % 40, e) >= 0) ++s3_hits;
        if (lru.peek_slot(e % 40, e) >= 0) ++lru_hits;
    }
    // (a) Unseen one-hit-wonder burst of 200 misses (simulating 4 T=6 steps of brand-new garbage drafts).
    for (int k = 0; k < 200; ++k) {
        int l = k % 40;
        int e = 370 + (k / 40);
        if (s3.peek_slot(l, e) < 0) s3.acquire_slot_evict_skip(l, e, l, nullptr, nullptr);
        if (lru.peek_slot(l, e) < 0) lru.acquire_slot_evict_skip(l, e, l, nullptr, nullptr);
    }
    int s3_1h = 0, lru_1h = 0;
    for (int e = 0; e < 40; ++e) {
        if (s3.peek_slot(e % 40, e) >= 0) ++s3_1h;
        if (lru.peek_slot(e % 40, e) >= 0) ++lru_1h;
    }
    // (b) 2-hit cyclic ghost-scan burst of 150 previously-seen low-freq keys (freq=2 vs hot freq>=13).
    for (int k = 0; k < 150; ++k) {
        int l = k % 40;
        int e = 50 + k;
        if (s3.peek_slot(l, e) < 0) s3.acquire_slot_evict_skip(l, e, l, nullptr, nullptr);
        if (lru.peek_slot(l, e) < 0) lru.acquire_slot_evict_skip(l, e, l, nullptr, nullptr);
    }
    int s3_2h = 0, lru_2h = 0;
    for (int e = 0; e < 40; ++e) {
        if (s3.peek_slot(e % 40, e) >= 0) ++s3_2h;
        if (lru.peek_slot(e % 40, e) >= 0) ++lru_2h;
    }
    std::printf("  [info] S3-FIFO vs LRU hot survival: 1-hit burst S3=%d/40 vs LRU=%d/40 | 2-hit cyclic burst S3=%d/40 vs LRU=%d/40 (mid %d vs %d)\n",
                s3_1h, lru_1h, s3_2h, lru_2h, s3_hits, lru_hits);
    check(s3_1h >= 38 && s3_1h > lru_1h * 2, "S3-FIFO preserves hot experts under 1-hit speculative scan");
    check(s3_2h >= 35 && s3_2h > lru_2h * 2, "S3-FIFO+TinyLFU preserves hot experts under 2-hit cyclic ghost scan");
}

static void test_s3fifo_skip_layer_and_invalidate() {
    Dsv41GpuExpertLru c;
    c.init_meta_only(32, true);
    for (int e = 0; e < 10; ++e) c.acquire_slot_evict_skip(5, e, 5, nullptr, nullptr);
    for (int e = 10; e < 64; ++e) {
        int ev_l = -1, ev_e = -1;
        c.acquire_slot_evict_skip(7, e, 5, &ev_l, &ev_e);
        if (ev_l == 5) { ++g_fails; std::printf("  [FAIL] evicted protected skip_layer=5!\n"); return; }
        check_invariants(c);
    }
    check(true, "skip_layer protected during eviction");

    for (int e = 0; e < 10; ++e) c.invalidate(5, e);
    check_invariants(c);
    for (int e = 0; e < 40; ++e) c.acquire_slot_evict_skip(9, e, 9, nullptr, nullptr);
    check_invariants(c);
    check(true, "invalidate tombstones reclaimed cleanly with invariants intact");

    // Duplicate insert must return existing slot without leaking
    int s1 = c.peek_slot(9, 39);
    int s2 = c.acquire_slot_evict_skip(9, 39, 9, nullptr, nullptr);
    check(s1 >= 0 && s1 == s2, "duplicate acquire returns existing slot");
    check_invariants(c);
}

static void test_ghost_cold_rollback_logic() {
    auto simulate = [](int K, uint32_t raw_dirty, const std::vector<int>& drafts, const std::vector<int>& tgts,
                       int& out_emitted_acc, int& out_next, int& out_kv_keep) {
        int T = 1 + K;
        uint32_t dm = raw_dirty;
        if (dm != 0u) {
            uint32_t lsb = dm & (~dm + 1u);
            dm |= (~(lsb - 1u)) & ((1u << T) - 1u);
        }
        int first_dirty = (dm != 0u) ? __builtin_ctz(dm) : T;
        int accepted = 0, next_tok = -1;
        int max_chk = std::min(K, first_dirty);
        for (int i = 0; i < max_chk; ++i) {
            if (tgts[i] == drafts[i]) ++accepted;
            else { next_tok = tgts[i]; break; }
        }
        if (next_tok < 0) {
            if (first_dirty <= K) { next_tok = drafts[first_dirty - 1]; accepted = first_dirty - 1; }
            else { next_tok = tgts[K]; }
        }
        out_emitted_acc = accepted;
        out_next = next_tok;
        out_kv_keep = 1 + accepted;
    };

    int a, n, k;
    // Case 1: first_dirty=1, drafts[0] matches -> keep KV[0] (1), emit drafts[0] as next_tok, never touch tgts[1] (poisoned -999)
    simulate(3, (1u << 1), {10, 20, 30}, {10, -999, -999, -999}, a, n, k);
    check(a == 0 && n == 10 && k == 1, "ghost rollback: first_dirty=1 match -> kv_keep=1, next=drafts[0]");

    // Case 2: first_dirty=3, all 3 match -> keep KV[0..2] (3), emit drafts[0..1] + drafts[2] as next_tok
    simulate(5, (1u << 3) | (1u << 5), {10, 20, 30, 40, 50}, {10, 20, 30, -999, -999, -999}, a, n, k);
    check(a == 2 && n == 30 && k == 3, "ghost rollback: first_dirty=3 all match -> kv_keep=3, next=drafts[2]");

    // Case 3: first_dirty=3, mismatch at i=1 -> keep KV[0..1] (2), emit drafts[0] + tgts[1]
    simulate(5, (1u << 3), {10, 20, 30, 40, 50}, {10, 99, -999, -999, -999, -999}, a, n, k);
    check(a == 1 && n == 99 && k == 2, "ghost rollback: first_dirty=3 mismatch@1 -> kv_keep=2, next=tgts[1]");

    // Case 4: clean (raw_dirty=0), all 5 match -> keep KV[0..5] (6), emit drafts[0..4] + tgts[5]
    simulate(5, 0u, {10, 20, 30, 40, 50}, {10, 20, 30, 40, 50, 77}, a, n, k);
    check(a == 5 && n == 77 && k == 6, "ghost rollback: clean all match -> kv_keep=6, next=tgts[5]");
}

static void test_hc_comb_equivalence() {
    const int hc = 4;
    const float pre[4] = {0.15f, 0.55f, -0.25f, 0.35f};
    // Deliberately asymmetric comb[j * hc + s] (as in k_dsv41_hc_post)
    const float comb[16] = {
        0.70f, 0.10f, 0.05f, 0.15f,
        0.05f, 0.60f, 0.25f, 0.10f,
        0.20f, 0.10f, 0.50f, 0.20f,
        0.05f, 0.20f, 0.20f, 0.55f
    };
    const float h[4] = {1.3f, -0.7f, 2.1f, 0.4f};
    // Explicit two-step: ot[s] = sum_j comb[j*hc + s] * h[j]; out = sum_s pre[s] * ot[s]
    float out_ref = 0.0f;
    for (int s = 0; s < hc; ++s) {
        float ot = 0.0f;
        for (int j = 0; j < hc; ++j) ot += comb[j * hc + s] * h[j];
        out_ref += pre[s] * ot;
    }
    // Fused w_eff[j] = sum_s pre[s] * comb[j*hc + s]
    float out_fast = 0.0f;
    for (int j = 0; j < hc; ++j) {
        float w = 0.0f;
        for (int s = 0; s < hc; ++s) w += pre[s] * comb[j * hc + s];
        out_fast += w * h[j];
    }
    check(std::fabs(out_ref - out_fast) < 1e-6f, "HC-comb w_eff matches asymmetric two-step hc_post+hc_pre");
}

int main() {
    test_s3fifo_scan_resistance();
    test_s3fifo_skip_layer_and_invalidate();
    test_ghost_cold_rollback_logic();
    test_hc_comb_equivalence();
    std::printf("Summary: %s (failures=%d)\n", g_fails == 0 ? "PASS" : "FAIL", g_fails);
    return g_fails == 0 ? 0 : 1;
}
