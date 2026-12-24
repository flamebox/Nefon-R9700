// CPU distribution-exactness tests for hf::spec_residual (header-only).
// Proves that, when the draft token is drawn from Q, speculative_step()
// emits tokens distributed exactly as the target plane P -- the property
// the old exact-match acceptance also had, but with acceptance probability
// E[min(1, P(d)/Q(d))] >= P(argmax-draft) instead of P(single draft token).
#include "spec_residual.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}
using namespace hf::spec_residual;

void test_plane_builders() {
    const int32_t ids[4] = {10, 20, 30, 40};
    const float logits[4] = {2.0f, 1.0f, 0.0f, -1.0f};
    auto p = build_target_plane(ids, logits, 4, 1.0f, 1.0f, 0);
    check(p.size() == 4, "target plane keeps all candidates at top_p=1");
    double sum = 0.0;
    for (auto& c : p) sum += c.prob;
    check(std::fabs(sum - 1.0) < 1e-5, "target plane normalized");
    check(p[0].prob > p[1].prob && p[1].prob > p[2].prob, "target plane order preserved");
    auto p_t2 = build_target_plane(ids, logits, 4, 2.0f, 1.0f, 0);
    check(p_t2[0].prob < p[0].prob, "higher temperature flattens target plane");
    auto p_topk = build_target_plane(ids, logits, 4, 1.0f, 1.0f, 2);
    check(p_topk.size() == 2, "top_k truncates target plane");
    auto p_topp = build_target_plane(ids, logits, 4, 1.0f, 0.5f, 0);
    check(!p_topp.empty() && p_topp.size() <= 2, "top_p truncates target plane");
    auto q = build_draft_plane(ids, logits, 4);
    check(q.size() == 4, "draft plane keeps full candidate set");
    double qsum = 0.0;
    for (auto& c : q) qsum += c.prob;
    check(std::fabs(qsum - 1.0) < 1e-5, "draft plane normalized");
    auto p_greedy = build_target_plane(ids, logits, 4, 0.0f, 1.0f, 0);
    check(p_greedy.size() == 1 && p_greedy[0].id == 10, "greedy target plane is one-hot argmax");
}

void test_acceptance_bounds() {
    // P == Q => acceptance prob 1 for every draw (ratio = 1).
    const int32_t ids[3] = {1, 2, 3};
    const float lg[3] = {0.5f, 0.0f, -0.5f};
    auto p = build_target_plane(ids, lg, 3, 1.0f, 1.0f, 0);
    auto q = build_draft_plane(ids, lg, 3);
    uint64_t rng = 12345;
    int accepted = 0;
    const int N = 2000;
    for (int i = 0; i < N; ++i) {
        int32_t d = sample_plane(q, rng);
        if (speculative_step(p, q, d, rng).accepted) ++accepted;
    }
    check(accepted == N, "P==Q accepts every draft");
    // Disjoint supports => never accept, output still follows P.
    const int32_t qids[2] = {7, 8};
    const float qlg[2] = {0.0f, -1.0f};
    auto q2 = build_draft_plane(qids, qlg, 2);
    uint64_t rng2 = 999;
    int acc2 = 0;
    std::vector<int> hist(4, 0);
    for (int i = 0; i < N; ++i) {
        int32_t d = sample_plane(q2, rng2);
        auto r = speculative_step(p, q2, d, rng2);
        if (r.accepted) ++acc2;
        if (r.token >= 1 && r.token <= 3) ++hist[static_cast<size_t>(r.token)];
    }
    check(acc2 == 0, "disjoint Q never accepts");
    check(std::fabs(hist[1] / double(N) - p[0].prob) < 0.03, "disjoint Q: output still follows P (id 1)");
    check(std::fabs(hist[3] / double(N) - p[2].prob) < 0.03, "disjoint Q: output still follows P (id 3)");
}

void test_distribution_exactness() {
    // Skewed P over 6 tokens, imperfect Q over a 4-token subset.
    const int32_t pids[6] = {100, 101, 102, 103, 104, 105};
    const float plg[6] = {2.2f, 1.4f, 0.6f, -0.2f, -1.0f, -1.8f};
    const int32_t qids[4] = {100, 102, 103, 105};
    const float qlg[4] = {0.8f, 0.4f, -0.4f, -1.2f};
    auto p = build_target_plane(pids, plg, 6, 1.0f, 1.0f, 0);
    auto q = build_draft_plane(qids, qlg, 4);
    const int N = 200000;
    std::vector<int> hist(6, 0);
    uint64_t rng = 424242;
    int accepted = 0;
    for (int i = 0; i < N; ++i) {
        int32_t d = sample_plane(q, rng);
        auto r = speculative_step(p, q, d, rng);
        if (r.accepted) ++accepted;
        for (int j = 0; j < 6; ++j) {
            if (r.token == pids[j]) ++hist[static_cast<size_t>(j)];
        }
    }
    double max_dev = 0.0;
    for (int j = 0; j < 6; ++j) {
        max_dev = std::max(max_dev, std::fabs(hist[static_cast<size_t>(j)] / double(N) - p[static_cast<size_t>(j)].prob));
    }
    // 5-sigma bound for the largest bin is ~0.006 at N=200k; use 0.012.
    check(max_dev < 0.012, "residual sampling reproduces target distribution");
    // Acceptance must beat the exact-match baseline P(draft-argmax).
    const double baseline = p[0].prob; // P(100), the draft argmax
    check(accepted / double(N) > baseline, "residual acceptance beats exact-match baseline");
    std::printf("exactness: max_dev=%.4f accept=%.3f baseline=%.3f\n",
                max_dev, accepted / double(N), baseline);
}

void test_residual_never_emits_q_only_tail() {
    // Token present in Q but absent from P must never be emitted on reject,
    // and the step must stay finite when P is one-hot.
    const int32_t pids[2] = {5, 6};
    const float plg[2] = {3.0f, 0.0f};
    const int32_t qids[3] = {5, 6, 9};
    const float qlg[3] = {0.0f, 0.0f, 2.0f};
    auto p = build_target_plane(pids, plg, 2, 1.0f, 1.0f, 0);
    auto q = build_draft_plane(qids, qlg, 3);
    uint64_t rng = 77;
    bool saw_q_only = false;
    for (int i = 0; i < 20000; ++i) {
        int32_t d = sample_plane(q, rng);
        if (speculative_step(p, q, d, rng).token == 9) saw_q_only = true;
    }
    check(!saw_q_only, "Q-only token with P=0 is never emitted");
}
} // namespace

int main() {
    test_plane_builders();
    test_acceptance_bounds();
    test_distribution_exactness();
    test_residual_never_emits_q_only_tail();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("spec_residual: all tests passed\n");
    return 0;
}