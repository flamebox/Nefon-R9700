#pragma once

#include <cstddef>
#include <cstdint>

namespace hf {

struct Hash128 {
    uint64_t hi = 0;
    uint64_t lo = 0;
    bool operator==(const Hash128& o) const noexcept { return hi == o.hi && lo == o.lo; }
    bool operator!=(const Hash128& o) const noexcept { return !(*this == o); }
    bool is_zero() const noexcept { return hi == 0 && lo == 0; }
};

struct Hash128Hasher {
    size_t operator()(const Hash128& h) const noexcept {
        return static_cast<size_t>(h.hi ^ (h.lo * 0x9E3779B97F4A7C15ULL));
    }
};

// One multimodal attachment inside a rendered prompt: the contiguous token range
// [start, end) that covers its pad tokens (<|image_pad|>/<|video_pad|>) plus a
// 128-bit digest of the injected ViT embedding rows (and grid layout). Two prompts
// with identical token IDs but different images must never share prefix KV, so the
// rolling prefix hash folds in every marker whose span overlaps the hashed token
// span. Prompts without visual markers hash exactly as before.
struct VisualMarker {
    int start = 0; // absolute prompt token index of the first pad of this attachment
    int end = 0;   // one past the last pad of this attachment
    Hash128 digest{};
};

// Sorted, non-overlapping marker list belonging to one prompt. `markers == nullptr`
// or `count == 0` is the pure-text case (no visual mixing).
struct VisualHashCtx {
    const VisualMarker* markers = nullptr;
    int count = 0;
    bool active() const noexcept { return markers != nullptr && count > 0; }
};

} // namespace hf
