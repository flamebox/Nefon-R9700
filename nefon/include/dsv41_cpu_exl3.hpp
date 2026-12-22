#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "dsv41_weights.cuh"

namespace hf {
namespace dsv41 {

// Persistent multi-threaded AVX2+FMA+F16C CPU executor for cold EXL3 routed experts (decode M <= 16).
// Runs concurrently alongside GPU VRAM experts; computes exact WHT128 + mul1 + clamp_SwiGLU + WHT128 + w2!
class Dsv41CpuExl3Pool {
public:
    Dsv41CpuExl3Pool() = default;
    ~Dsv41CpuExl3Pool();

    Dsv41CpuExl3Pool(const Dsv41CpuExl3Pool&) = delete;
    Dsv41CpuExl3Pool& operator=(const Dsv41CpuExl3Pool&) = delete;

    void init(int num_threads = 0); // 0 = auto (up to 32 hardware threads)
    void shutdown();

    int num_threads() const { return n_threads_; }

    // Execute a list of cold routed experts in parallel on CPU:
    //   x_f32:        [T, H] F32 (already on host)
    //   cold_experts: list of expert IDs with non-null lw.expert_host_ptrs[e]
    //   exp_rows:     exp_rows[e] = token indices [0..T) routed to e
    //   exp_wts:      exp_wts[e]  = router weights matching exp_rows[e]
    //   y_out_f32:    [T, H] F32 accumulator (accumulated in-place!)
    void run_cold_experts(
        const Dsv41DenseLayerWeights& lw,
        const float* x_f32, int T, int H, int inter, float swiglu_limit,
        const std::vector<int>& cold_experts,
        const std::vector<std::vector<int32_t>>& exp_rows,
        const std::vector<std::vector<float>>& exp_wts,
        float* y_out_f32
    );

private:
    struct WorkItem {
        const Dsv41DenseLayerWeights* lw = nullptr;
        const float* x_f32 = nullptr;
        int expert_idx = 0;
        int expert_id = -1;
        const int32_t* rows = nullptr;
        const float* wts = nullptr;
        int M = 0;
        int H = 0;
        int inter = 0;
        float swiglu_limit = 10.0f;
        int block_start = 0; // 128-output block start
        int block_end = 0;   // 128-output block end (exclusive)
        bool is_w3 = false;  // in phase 1: false=w1, true=w3
        float* x_rot_w1 = nullptr;   // [M, H]
        float* x_rot_w3 = nullptr;   // [M, H]
        float* gate_f32 = nullptr;   // [M, inter]
        float* up_f32 = nullptr;     // [M, inter]
        float* inter_rot = nullptr;  // [M, inter]
        float* y_exp = nullptr;      // [M, H]
    };

    void worker_loop(int tid);

    int n_threads_ = 0;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    bool stop_ = false;
    uint64_t epoch_ = 0;
    int active_phase_ = 0;
    std::atomic<int> next_idx_{0};
    std::atomic<int> workers_left_{0};

    std::vector<WorkItem> items_;

    struct ExpertScratch {
        std::vector<float> x_rot_w1, x_rot_w3, gate_f32, up_f32, inter_rot, y_exp;
    };
    std::vector<ExpertScratch> exp_scratch_;
};

} // namespace dsv41
} // namespace hf
