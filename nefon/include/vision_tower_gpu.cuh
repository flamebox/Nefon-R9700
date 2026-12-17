#pragma once

#include <cstddef>
#include <vector>

#include <cuda_runtime.h>

namespace hf {

// GPU mirror of the Qwen4 vision tower weights. Weights are stored on device as
// BF16 (the checkpoint's native dtype) and converted to FP32 in tiles for the
// SGEMM / GEMV path, keeping the VRAM footprint around ~0.9 GiB.
struct VisionGpuLayout {
    int depth = 0;
    int H = 0;
    int I = 0;
    int outH = 0;
    int P = 0;
    int merge = 0;
    int C = 0;
    int TP = 0;
    int pos_grid = 0;
    int nheads = 0;
    float rope_theta = 10000.0f;

    // Absolute element offsets in the packed BF16 weight buffer.
    size_t patch_w = 0, patch_b = 0, pos = 0;
    size_t blocks_start = 0;
    // Block-relative element offsets.
    size_t blk_qkv_w = 0, blk_qkv_b = 0;
    size_t blk_proj_w = 0, blk_proj_b = 0;
    size_t blk_norm1_w = 0, blk_norm1_b = 0;
    size_t blk_norm2_w = 0, blk_norm2_b = 0;
    size_t blk_fc1_w = 0, blk_fc1_b = 0;
    size_t blk_fc2_w = 0, blk_fc2_b = 0;
    size_t blk_stride = 0;

    size_t merger_norm_w = 0, merger_norm_b = 0;
    size_t merger_fc1_w = 0, merger_fc1_b = 0;
    size_t merger_fc2_w = 0, merger_fc2_b = 0;

    size_t conv_in = 0;
    size_t M4 = 0;
    size_t total = 0;
    size_t max_weight_elems = 0;
};

inline VisionGpuLayout make_vision_gpu_layout(
    int depth, int H, int I, int outH, int P, int merge, int C, int TP,
    int pos_grid, int nheads, float rope_theta) {
    VisionGpuLayout L;
    L.depth = depth; L.H = H; L.I = I; L.outH = outH;
    L.P = P; L.merge = merge; L.C = C; L.TP = TP;
    L.pos_grid = pos_grid; L.nheads = nheads; L.rope_theta = rope_theta;
    const size_t hH = static_cast<size_t>(H) * H;
    const size_t hI = static_cast<size_t>(H) * I;
    L.conv_in = static_cast<size_t>(C) * TP * P * P;
    L.M4 = static_cast<size_t>(merge) * merge * H;

    size_t off = 0;
    L.patch_w = off; off += static_cast<size_t>(H) * L.conv_in;
    L.patch_b = off; off += static_cast<size_t>(H);
    L.pos = off; off += static_cast<size_t>(pos_grid) * pos_grid * H;

    L.blocks_start = off;
    size_t boff = 0;
    L.blk_qkv_w = boff;  boff += 3 * hH;
    L.blk_qkv_b = boff;  boff += 3 * static_cast<size_t>(H);
    L.blk_proj_w = boff; boff += hH;
    L.blk_proj_b = boff; boff += static_cast<size_t>(H);
    L.blk_norm1_w = boff; boff += static_cast<size_t>(H);
    L.blk_norm1_b = boff; boff += static_cast<size_t>(H);
    L.blk_norm2_w = boff; boff += static_cast<size_t>(H);
    L.blk_norm2_b = boff; boff += static_cast<size_t>(H);
    L.blk_fc1_w = boff;  boff += hI;
    L.blk_fc1_b = boff;  boff += static_cast<size_t>(I);
    L.blk_fc2_w = boff;  boff += hI;
    L.blk_fc2_b = boff;  boff += static_cast<size_t>(H);
    L.blk_stride = boff;
    off += static_cast<size_t>(depth) * boff;

    L.merger_norm_w = off; off += static_cast<size_t>(H);
    L.merger_norm_b = off; off += static_cast<size_t>(H);
    L.merger_fc1_w = off;  off += L.M4 * L.M4;
    L.merger_fc1_b = off;  off += L.M4;
    L.merger_fc2_w = off;  off += static_cast<size_t>(outH) * L.M4;
    L.merger_fc2_b = off;  off += static_cast<size_t>(outH);

    L.total = off;
    size_t mx = static_cast<size_t>(H) * L.conv_in;
    if (3 * hH > mx) mx = 3 * hH;
    if (hH > mx) mx = hH;
    if (hI > mx) mx = hI;
    if (L.M4 * L.M4 > mx) mx = L.M4 * L.M4;
    if (static_cast<size_t>(outH) * L.M4 > mx) mx = static_cast<size_t>(outH) * L.M4;
    // Tiled GEMM only needs a slice, but phase-1 weight conversion uses this bound.
    L.max_weight_elems = mx;
    return L;
}

struct VisionTowerGpu;

VisionTowerGpu* vision_gpu_create(const VisionGpuLayout& layout, int device_id, int initial_patches);
void vision_gpu_destroy(VisionTowerGpu* gpu);
void vision_gpu_upload_f32(VisionTowerGpu* gpu, size_t offset_elems, const float* host, size_t count);
void vision_gpu_embed(VisionTowerGpu* gpu, const VisionGpuLayout& layout,
                      const float* pixels_host, int width, int height, int temporal_patches,
                      std::vector<float>& out);

} // namespace hf
