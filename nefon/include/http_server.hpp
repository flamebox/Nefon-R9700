#pragma once

#include <atomic>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <string>
#include <vector>

#include "engine.hpp"
#include "tokenizer.hpp"
#include "chat_encoder.hpp"
#include "vision_tower.hpp"
#include "lsa_auth.hpp"
#include "lsa_memory_bank.hpp"
#include "web_ui.hpp"

namespace hf {

// First token index where two rendered prompts diverge; -1 when either is empty or identical.
inline int compute_first_diff_token_idx(const std::vector<int64_t>& prev, const std::vector<int64_t>& curr) {
    if (prev.empty() || curr.empty() || prev == curr) return -1;
    const size_t n = prev.size() < curr.size() ? prev.size() : curr.size();
    for (size_t i = 0; i < n; ++i) {
        if (prev[i] != curr[i]) return static_cast<int>(i);
    }
    return static_cast<int>(n);
}

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8902;
    std::string model_id = "qwen4-35b-a3b-heretic-exl3-4bpw";
    int default_max_tokens = 4096;
    int cap_max_tokens = 32768;
    int max_context_override = 0; // 0 = use engine_.total_context_capacity()
    std::string model_dir;        // model weights dir; enables the vision tower
    // --- Multimodal (image/video) requests ---
    // --no-vision: never load the vision tower; a request that carries an image
    // or video block then fails with HTTP 400 instead of silently running the
    // placeholder tokens through a text-only model.
    bool vision_enabled = true;
    bool ngram_draft = true;                // --no-ngram-draft: prompt-lookup drafting off (bit-reproducible greedy)
    int vision_max_attachments = 64;       // --vision-max-attachments (per request)
    bool vision_allow_http = false;        // --vision-allow-http: ffmpeg fetches http(s) URLs (SSRF risk)
    bool vision_allow_local_files = false; // --vision-allow-local-files: ffmpeg opens host paths
    int64_t vision_max_pixels = 589824;     // --vision-max-pixels: image budget (Qwen-VL smart_resize), ~576 tokens
    int64_t vision_min_pixels = 65536;      // --vision-min-pixels: floor for small images (256x256); raise it for small text
    int vision_video_side = 448;            // --vision-video-side: longest side for video frames
    double vision_video_fps = 2.0;          // --vision-video-fps: frame sampling rate (0 = spread the cap)
    // Cap on <think> tokens per request, so a turn still ends in an answer or tool call:
    // >0 fixed budget, 0 = half of the request's max_tokens, <0 off (the default: forcing
    // </think> changes what the model writes, so an operator has to ask for it).
    // Default sampling settings used when a request omits them (CLI --temperature/--top-p/--top-k).
    float default_temperature = 0.6f;
    float default_top_p = 0.95f;
    int default_top_k = 64;
    int think_budget = -1;
    // Derive a thinking budget from the request's reasoning_effort (see effort_think_budget) when the
    // request sends no explicit budget. Off by default for the same reason as think_budget.
    bool think_budget_from_effort = false;
    float think_budget_ratio = 0.0f;       // --think-budget-ratio <0..0.95>: cap reasoning as fraction of max_tokens
    int idle_exit_s = 0;                   // --idle-exit-s <sec>: cleanly exit after N idle seconds (0=off)
    int max_queue = 0;                     // --max-queue <N>: return 429 when queue_depth >= N (0=unlimited)
    int photon_threshold = 8192;
    int device_id = 0;                     // GPU device index for cudaSetDevice on worker threads
    bool web_fetch_enabled = false;        // --web-tools / --no-web-tools (opt-in by default)
    bool web_search_enabled = false;       // --web-tools / --web-search / --no-web-search (opt-in by default)
    std::string ext_tools_path;            // --ext-tools <script>: external tool provider (--list / --call <name>)
    // Phase-1 Multi-Tenant PHOTON-LSA Memory Bank
    std::string memory_dir;  // --memory-dir <dir>: enables /v1/memory/* endpoints
    std::string memory_acl;  // --memory-acl <path>: enables Bearer auth + KVGov Boundary Salting
    bool memory_acl_strict_chat = false;  // --memory-acl-strict-chat: require Bearer token on /v1/chat/completions & /v1/messages too
};

// Per-attachment fingerprint of one visual content block as rendered into the prompt:
// its pad-token count and a digest of the injected ViT embedding rows (+ grid layout).
// The engine folds these into the prefix-ring hash so cached KV is only reused when
// the current prompt carries the exact same visual content.
struct VisualAttachmentKey {
    int pads = 0;
    Hash128 digest{};
};

// 100% Standalone C++20 OpenAI-Compatible HTTP/1.1 + SSE Server (zero Python at runtime).
// Exposes:
//   GET  /health
//   GET  /metrics  (Prometheus text: cumulative request/token/time/spec counters and gauges)
//   GET  /v1/models
//   POST /v1/chat/completions  (streaming SSE & non-streaming, reasoning_content, tool_calls, timings)
class OpenAiHttpServer {
public:
    OpenAiHttpServer(HyperFoldEngine& engine,
                     const Qwen4Tokenizer& tokenizer,
                     const ServerConfig& cfg,
                     std::unique_ptr<VisionTower> preloaded_vision = nullptr);
    ~OpenAiHttpServer();

    // Blocking listen loop (handles SIGINT/SIGTERM cleanly).
    void run();
    void stop();

private:
    int64_t sample_token_from_logits(
        const std::vector<float>& logits,
        float temperature,
        float top_p,
        int top_k,
        uint64_t& rng_state) const;

    // Decode + embed every visual attachment found in `messages` (OpenAI
    // image_url / video_url blocks, Anthropic image / video blocks). Returns
    // `out_messages`: a copy of `messages` with each visual block replaced by
    // a text block holding the full vision placeholder
    // (<|vision_start|> + N pad tokens + <|vision_end|>), and `out_rows`: the
    // concatenated ViT embedding rows [N_total, 2048] FP32 in attachment
    // order, and `out_grids`: the merged token grid of each attachment (for the
    // MRoPE positions). Returns false when the request carries no visual attachments.
    bool prepare_visuals(const nlohmann::json& messages,
                         nlohmann::json& out_messages,
                         std::vector<float>& out_rows,
                         std::vector<VisualGrid>& out_grids,
                         std::vector<VisualAttachmentKey>& out_keys) const;

    // Scan rendered prompt IDs for <|image_pad|>/<|video_pad|> and register the
    // ViT embedding rows at those absolute positions via the engine override,
    // and installs the Interleaved-MRoPE (t, h, w) positions of the visual tokens
    // (`grids`, attachment order) via the engine's position override.
    // Must be called under gen_mtx_, right before the prefill that consumes it.
    void apply_visual_override(const std::vector<int64_t>& prompt_ids,
                               const std::vector<float>& visual_rows,
                               const std::vector<VisualGrid>& grids,
                               const std::vector<VisualAttachmentKey>& keys) const;

    HyperFoldEngine& engine_;
    const Qwen4Tokenizer& tok_;
    Qwen4ChatEncoder chat_;
    ServerConfig cfg_;
    std::unique_ptr<VisionTower> vision_;
    // Visual embeddings are deterministic for a given source + resize/temporal options.
    // Chat clients resend the full message history (including image blocks) every turn,
    // so cache the embedded rows to avoid re-decoding/re-embedding every historical image.
    struct CachedVisual {
        VisualTokenPlan plan;
        VisualGrid grid;
        std::vector<float> rows;
        Hash128 digest{}; // content digest of `rows` + grid, computed once per cached entry
    };
    mutable std::mutex visual_cache_mtx_;
    mutable std::unordered_map<std::string, std::shared_ptr<const CachedVisual>> visual_cache_;
    mutable std::deque<std::string> visual_cache_order_; // LRU order, front = least recently used
    std::unique_ptr<LsaMemoryBank> lsa_memory_;
    LsaAuthRegistry lsa_auth_;
    std::mutex gen_mtx_;
    std::vector<int64_t> last_prompt_tokens_;        // guarded by gen_mtx_
    Hash128 last_prompt_tenant_salt_{};              // guarded by gen_mtx_ (isolates multi-tenant diff)
    std::atomic<int> last_prefix_first_diff_{-1};    // updated with last_prompt_tokens_
    std::atomic<uint64_t> req_count_{0};
    std::atomic<uint64_t> err_count_{0};
    std::atomic<bool> busy_{false};
    float calibrated_m1_ms_[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // [0]=<2K, [1]=2K..32K, [2]=32K..128K, [3]=>=128K; guarded by gen_mtx_
    // Cumulative totals for GET /metrics. Times are microseconds so they stay integral atomics.
    struct Stats {
        std::atomic<uint64_t> completed{0}, cancelled{0}, zero_output{0};
        std::atomic<uint64_t> prompt_tokens{0}, prefix_hit_tokens{0}, output_tokens{0}, reasoning_tokens{0};
        std::atomic<uint64_t> prefill_us{0}, decode_us{0}, decode_tokens{0};
        std::atomic<uint64_t> spec_steps{0}, spec_accepted{0}, m1_steps{0}, think_forced{0};
    } stats_;
    std::mutex finish_mtx_;
    std::map<std::string, uint64_t> finish_; // completed requests by finish/stop reason
    LiveTelemetry telemetry_;
    void record_request(size_t in, int hit, int out, double prefill_ms, double decode_ms,
                        int spec_steps, int spec_accepted, int m1_steps,
                        const std::string& reason, bool think_forced, int reasoning,
                        uint64_t req_id = 0, const char* api = "openai", bool stream = false);
    void* svr_ptr_ = nullptr;
    struct BatchScheduler;
    std::unique_ptr<BatchScheduler> scheduler_;
    std::atomic<int> exclusive_waiters_{0};
};

} // namespace hf
