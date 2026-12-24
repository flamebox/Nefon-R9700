#pragma once

// Standard token-wise speculative sampling (Leviathan et al., 2022) over
// candidate planes, host-only and backend-agnostic (CUDA/HIP safe: no device
// code, no allocations beyond std::vector on the caller's stack/heap).
//
// Contract (the caller MUST uphold it for the output to be distributed
// exactly as the target distribution P):
//   * The draft token for a row must be DRAWN from the draft distribution Q
//     exported alongside it (see build_draft_plane). A deterministic
//     (argmax/selector-best) draft token combined with the min(1, P/Q) ratio
//     test is biased toward the draft token; the pre-existing exact-match
//     check in the HTTP loop is unbiased but accepts with probability P(d).
//   * P is the target distribution after the request's sampling transforms
//     (temperature / top_k / top_p) restricted to the candidate union
//     {target top-K} U {draft top-K}. Mass of P outside the union is dropped
//     and the plane is renormalized, so exactness holds up to the truncated
//     tail mass (the same approximation radiance's filtered-candidate
//     softmax makes). With a full-vocab plane the result is exact.
//   * Q is the draft model's distribution over its candidate set, exported
//     at temperature 1 in score space; the ratio test is exact for any Q
//     with full support on the draft token.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace hf {
namespace spec_residual {

struct Candidate {
    int32_t id = 0;
    float prob = 0.0f;
};

// Same LCG + uniform extraction as the HTTP sampler (sample_topk_candidates),
// so residual draws consume the request RNG stream consistently.
inline double next_uniform(uint64_t& rng_state) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>((rng_state >> 11) * (1.0 / 9007199254740992.0));
}

// Target plane from a descending-sorted (id, logit) candidate list.
// Applies top_k truncation, temperature softmax, then top_p truncation and
// renormalization -- mirroring sample_topk_candidates() semantics.
inline std::vector<Candidate> build_target_plane(const int32_t* ids, const float* vals, int K,
                                                 float temperature, float top_p, int top_k) {
    std::vector<Candidate> out;
    if (K <= 0 || ids == nullptr || vals == nullptr) return out;
    if (temperature <= 0.0f) {
        out.push_back({ids[0], 1.0f});
        return out;
    }
    const int n = std::min(K, (top_k > 0 && top_k < K) ? top_k : K);
    const float inv_t = 1.0f / temperature;
    const float max_v = vals[0];
    std::vector<float> w(static_cast<size_t>(n));
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        w[static_cast<size_t>(i)] = std::exp((vals[i] - max_v) * inv_t);
        sum += w[static_cast<size_t>(i)];
    }
    if (!(sum > 0.0)) {
        out.push_back({ids[0], 1.0f});
        return out;
    }
    int active = n;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        for (int i = 0; i < n; ++i) {
            cum += static_cast<double>(w[static_cast<size_t>(i)]) / sum;
            if (cum >= static_cast<double>(top_p)) {
                active = i + 1;
                break;
            }
        }
    }
    double sub = 0.0;
    for (int i = 0; i < active; ++i) sub += w[static_cast<size_t>(i)];
    if (!(sub > 0.0)) {
        out.push_back({ids[0], 1.0f});
        return out;
    }
    out.reserve(static_cast<size_t>(active));
    for (int i = 0; i < active; ++i) {
        out.push_back({ids[i], static_cast<float>(static_cast<double>(w[static_cast<size_t>(i)]) / sub)});
    }
    return out;
}

// Draft plane from a candidate (id, score) list: softmax at temperature 1.
// `scores` are logits (draft lm_head) or selector scores (unary + bilinear
// dot); both live in logit-like units, so T=1 is the draft model's natural
// distribution. No top_p/top_k truncation: Q must cover every token the
// drafter can propose.
inline std::vector<Candidate> build_draft_plane(const int32_t* ids, const float* scores, int K) {
    std::vector<Candidate> out;
    if (K <= 0 || ids == nullptr || scores == nullptr) return out;
    float max_s = scores[0];
    for (int i = 1; i < K; ++i) max_s = std::max(max_s, scores[i]);
    std::vector<double> w(static_cast<size_t>(K));
    double sum = 0.0;
    for (int i = 0; i < K; ++i) {
        w[static_cast<size_t>(i)] = std::exp(static_cast<double>(scores[i] - max_s));
        sum += w[static_cast<size_t>(i)];
    }
    if (!(sum > 0.0)) {
        out.push_back({ids[0], 1.0f});
        return out;
    }
    out.reserve(static_cast<size_t>(K));
    for (int i = 0; i < K; ++i) {
        out.push_back({ids[i], static_cast<float>(w[static_cast<size_t>(i)] / sum)});
    }
    return out;
}

inline float plane_prob(const std::vector<Candidate>& plane, int32_t id) {
    for (const Candidate& c : plane) {
        if (c.id == id) return c.prob;
    }
    return 0.0f;
}

inline int32_t sample_plane(const std::vector<Candidate>& plane, uint64_t& rng_state) {
    if (plane.empty()) return 0;
    const double u = next_uniform(rng_state);
    double acc = 0.0;
    for (const Candidate& c : plane) {
        acc += static_cast<double>(c.prob);
        if (u < acc) return c.id;
    }
    return plane.back().id;
}

struct StepResult {
    bool accepted = false;
    int32_t token = 0;
};

// One token-wise speculative step. `draft_token` must have been drawn from
// `q` (see header contract). On accept, returns the draft token; on reject,
// draws from the residual norm(max(P - Q, 0)) over the union of supports.
// If the residual is degenerate (P == Q on the union), falls back to drawing
// from P, which is still exactly distributed.
inline StepResult speculative_step(const std::vector<Candidate>& p,
                                   const std::vector<Candidate>& q,
                                   int32_t draft_token, uint64_t& rng_state) {
    const float pd = plane_prob(p, draft_token);
    const float qd = plane_prob(q, draft_token);
    double accept = 0.0;
    if (qd > 0.0f) {
        accept = std::min(1.0, static_cast<double>(pd) / static_cast<double>(qd));
    }
    if (next_uniform(rng_state) < accept) {
        return {true, draft_token};
    }
    // Residual over the union of supports.
    std::vector<Candidate> resid;
    resid.reserve(p.size() + q.size());
    for (const Candidate& c : p) {
        const double r = static_cast<double>(c.prob) - static_cast<double>(plane_prob(q, c.id));
        if (r > 0.0) resid.push_back({c.id, static_cast<float>(r)});
    }
    // Q-only tokens have max(p - q, 0) = 0 and are correctly absent.
    double rsum = 0.0;
    for (const Candidate& c : resid) rsum += static_cast<double>(c.prob);
    if (resid.empty() || !(rsum > 0.0)) {
        return {false, sample_plane(p, rng_state)};
    }
    const double u = next_uniform(rng_state) * rsum;
    double acc = 0.0;
    for (const Candidate& c : resid) {
        acc += static_cast<double>(c.prob);
        if (u < acc) return {false, c.id};
    }
    return {false, resid.back().id};
}

} // namespace spec_residual
} // namespace hf