#pragma once

// Repetition-loop detector for the decode loop.
//
// Symptom it addresses: the model falls into a near-deterministic repetition
// attractor (observed on long SVG/JS output: a 20-token cycle repeated for
// 65536 tokens) and burns the client's whole max_tokens budget without ever
// emitting a stop.
//
// Design notes:
//   * Header-only and CUDA-free so it can be unit tested on the CPU.
//   * `period()` finds the smallest p whose tail is (near) p-periodic.
//   * `armed()`/`confirmed()` implement a two-strike rule: a single detection is
//     not enough (legitimate output can contain short repeating patterns),
//     the loop must still be there on the next check.
//   * Zero cost when disabled.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace hf {

struct LoopDetector {
    // ---- configuration -------------------------------------------------
    bool enabled = false;          // master switch (env / CLI)
    bool guard = false;            // stop generation when a loop is confirmed
    std::string path;              // JSONL capture path
    int  min_period = 8;           // smallest period considered
    int  max_period = 512;         // largest period considered
    size_t window = 8192;          // tokens inspected
    size_t min_run = 4096;         // comparisons that must match to call it a loop
    double max_mismatch = 0.02;    // allowed mismatch rate inside the cycle

    // ---- state ----------------------------------------------------------
    std::vector<int64_t> toks;
    std::string text;
    size_t text_cap = 96 * 1024;
    int  strikes = 0;              // consecutive detections
    int  dup_strikes = 0;          // consecutive long-span repetition hits
    bool tripped = false;

    void reset() {
        toks.clear();
        text.clear();
        strikes = 0;
        tripped = false;
    }

    void add(int64_t tok, const std::string& piece) {
        if (!enabled && !guard) return;
        toks.push_back(tok);
        if (text.size() < text_cap) text += piece;
    }

    size_t size() const { return toks.size(); }

    // Smallest period p in [min_period, max_period] whose tail repeats, or 0.
    // `run` = number of consecutive matching comparisons required.
    int detect(size_t run = 0) const {
        const size_t need = run ? run : min_run;
        const size_t n = toks.size();
        if (n < need + static_cast<size_t>(min_period)) return 0;
        // Use the most recent tokens only: a loop that was broken a moment ago
        // must not keep the guard armed.
        const size_t win = std::min(n, min_run + static_cast<size_t>(max_period));
        const int64_t* t = toks.data() + (n - win);
        for (int p = min_period; p <= static_cast<int>(max_period); ++p) {
            if (win - static_cast<size_t>(p) < need) break;
            size_t bad = 0;
            for (size_t i = static_cast<size_t>(p); i < win; ++i) {
                if (t[i] != t[i - static_cast<size_t>(p)]) ++bad;
            }
            const double rate = static_cast<double>(bad) / (win - static_cast<size_t>(p));
            if (rate <= max_mismatch) return p;
        }
        return 0;
    }

    // Two-strike confirmation: the loop must persist across checks.
    // Returns the confirmed period (0 while unconfirmed).
    // Auto-stop is driven ONLY by the exact/near-exact periodicity rule: it is
    // the one that cannot misfire on ordinary code or prose.  The n-gram rule is
    // reported (see semantic_repeat_ratio) but never stops a request on its own.
    int confirm() {
        if (!enabled && !guard) return 0;
        const int p = detect();
        if (p > 0) {
            ++strikes;
            if (strikes >= 2) { tripped = true; return p; }
        } else {
            strikes = 0;
        }
        return 0;
    }

    // ---- n-gram (semantic) repetition ----------------------------------
    //
    // Not every runaway is an exact period: the model can also re-state the
    // same plan over and over with small variations ("Reduced motion:
    // matchMedia(...) -> running=false initially; ... Let me write the code.")
    // while never emitting a stop.  Such a loop is caught by looking for
    // repeated k-grams in the tail.
    //
    // Returns the number of repeated k-gram occurrences (0 = no repetition).
    size_t ngram_repeats(size_t k = 12) const {
        const size_t n = toks.size();
        if (n < min_run) return 0;
        const size_t win = std::min(n, min_run);
        const int64_t* t = toks.data() + (n - win);
        // hash of the first k-gram -> how many times it occurs in the window
        std::unordered_map<uint64_t, int> cnt;
        cnt.reserve(win);
        for (size_t i = 0; i + k <= win; ++i) {
            uint64_t h = 1469598103934665603ull;
            for (size_t j = 0; j < k; ++j) { h ^= static_cast<uint64_t>(t[i + j]); h *= 1099511628211ull; }
            ++cnt[h];
        }
        // how many tail k-grams are duplicates of an earlier one
        size_t dup = 0;
        std::unordered_map<uint64_t, int> seen;
        seen.reserve(win);
        for (size_t i = 0; i + k <= win; ++i) {
            uint64_t h = 1469598103934665603ull;
            for (size_t j = 0; j < k; ++j) { h ^= static_cast<uint64_t>(t[i + j]); h *= 1099511628211ull; }
            auto it = seen.find(h);
            if (it != seen.end()) { ++dup; ++it->second; }
            else seen.emplace(h, 1);
        }
        return dup;
    }

    // Fraction of the tail covered by duplicated k-grams.
    // Only meaningful once we have a full min_run window: over a short tail the
    // ratio is noisy and produced false positives on ordinary code.
    double ngram_repeat_ratio(size_t k = 12) const {
        const size_t n = toks.size();
        if (n < min_run) return 0.0;
        const size_t win = std::min(n, min_run);
        const size_t grams = win - k + 1;
        const size_t dup = ngram_repeats(k);
        return grams ? static_cast<double>(dup) / grams : 0.0;
    }

    // Heavy n-gram repetition (reported, not used to stop a request).
    double semantic_repeat_ratio() const { return ngram_repeat_ratio(); }

    // Fraction of the last `span` tokens whose k-gram already occurred inside
    // the same span.  This is what separates "the model is reasoning for tens of
    // thousands of tokens" (ratio stays low: the content keeps moving forward)
    // from "the model is not converging" (it rewrites the same plan over and
    // over: the ratio explodes).
    // Requires a *full* span, so short reasoning is never affected.
    double dup_ratio(size_t k = 32, size_t span = 16384) const {
        const size_t n = toks.size();
        if (n < span) return 0.0;
        const int64_t* t = toks.data() + (n - span);
        std::unordered_map<uint64_t, uint32_t> seen;
        seen.reserve(span);
        size_t dup = 0;
        for (size_t i = 0; i + k <= span; ++i) {
            uint64_t h = 1469598103934665603ull;
            for (size_t j = 0; j < k; ++j) { h ^= static_cast<uint64_t>(t[i + j]); h *= 1099511628211ull; }
            auto it = seen.find(h);
            if (it != seen.end()) ++dup; else seen.emplace(h, 1);
        }
        const size_t grams = span - k + 1;
        return grams ? static_cast<double>(dup) / grams : 0.0;
    }

    // Two-strike version of dup_ratio(): the repetition must persist across two
    // consecutive checks before the caller acts on it.
    bool dup_persisting(double threshold, size_t k = 32, size_t span = 16384) {
        if (dup_ratio(k, span) > threshold) {
            ++dup_strikes;
            if (dup_strikes >= 2) { dup_strikes = 0; return true; }
        } else {
            dup_strikes = 0;
        }
        return false;
    }

    // Drop the token history (used after the reasoning phase was closed: the
    // answer phase must not be judged by the reasoning-phase repetition).
    void clear_history() {
        toks.clear();
        strikes = 0;
        dup_strikes = 0;
    }

    // Combined check (diagnostics): exact period OR heavy n-gram repetition.
    // `kind` is 1 for a periodic loop, 2 for an n-gram loop.
    int detect_any(size_t* kind = nullptr) const {
        const int p = detect();
        if (p > 0) { if (kind) *kind = 1; return p; }
        // Long repeated blocks only: 60% of the last 4096 tokens covered by
        // duplicated 24-grams.  Ordinary code can repeat short idioms, but not
        // two thirds of a 4096-token window.
        if (ngram_repeat_ratio() >= 0.45) { if (kind) *kind = 2; return 2; }
        return 0;
    }

    bool is_tripped() const { return tripped; }
};

} // namespace hf
