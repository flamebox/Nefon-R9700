// GPU implementation of the Qwen4 vision tower (model.visual.*).
// Mirrors nefon/csrc/multimodal/vision_tower.cpp: patch_embed -> 27 pre-norm
// transformer blocks with axial 2D RoPE -> 2x2 merger. Weights live on device
// in BF16; GEMMs use cuBLAS/hipBLAS SGEMM on FP32 tiles, and all elementwise /
// attention stages are small custom kernels. No device allocations happen
// during embed() except an explicitly documented capacity grow fallback.

#include "vision_tower_gpu.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

#include <cuda_bf16.h>
#include <cublas_v2.h>

namespace hf {

namespace {

inline void vcheck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("VisionGPU CUDA error at ") + what + ": " +
                                 cudaGetErrorString(e));
    }
}

inline void blas_check(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("VisionGPU cuBLAS/hipBLAS error at ") + what +
                                 " (status " + std::to_string(static_cast<int>(s)) + ")");
    }
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

__global__ void convert_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src,
                                           float* __restrict__ dst, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        dst[i] = __bfloat162float(src[i]);
    }
}

// Extract a column slice [K, nt] from a row-major BF16 [K, N] matrix into an
// FP32 row-major [K, nt] tile.
__global__ void convert_col_slice_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src,
                                                     float* __restrict__ dst,
                                                     int K, int N, int col0, int nt) {
    const size_t total = static_cast<size_t>(K) * nt;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int r = static_cast<int>(i / nt);
        const int c = static_cast<int>(i % nt);
        dst[i] = __bfloat162float(src[static_cast<size_t>(r) * N + col0 + c]);
    }
}

// Raw pixels [T, TP, height, width, 3] -> patch matrix [N, C*TP*P*P] matching
// the Conv3d weight layout (c * TP + k) * P*P + py*P + px.
__global__ void im2col_patch_kernel(const float* __restrict__ pixels,
                                    float* __restrict__ patch_mat,
                                    int N, int P, int TP, int C, int gh, int gw,
                                    int width, int height) {
    const int p = blockIdx.x;
    if (p >= N) return;
    const int seg = gh * gw;
    const int t = p / seg;
    const int rem = p % seg;
    const int gy = rem / gw;
    const int gx = rem % gw;
    const int conv_in = C * TP * P * P;
    float* dst = patch_mat + static_cast<size_t>(p) * conv_in;
    for (int i = threadIdx.x; i < conv_in; i += blockDim.x) {
        const int px = i % P;
        const int a1 = i / P;
        const int py = a1 % P;
        const int a2 = a1 / P;
        const int k = a2 % TP;
        const int c = a2 / TP;
        const size_t frame = static_cast<size_t>(t) * TP + k;
        const size_t src = ((frame * height + (gy * P + py)) * width + (gx * P + px)) * 3 + c;
        dst[i] = pixels[src];
    }
}

// Add patch_embed bias and the bilinearly interpolated learned position embedding.
__global__ void patch_bias_pos_kernel(float* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ bias,
                                      const __nv_bfloat16* __restrict__ pos_embed,
                                      int N, int H, int gh, int gw, int pos_grid) {
    const int p = blockIdx.x;
    if (p >= N) return;
    const int seg = gh * gw;
    const int rem = p % seg;
    const int gy = rem / gw;
    const int gx = rem % gw;
    const double scale = static_cast<double>(pos_grid - 1);
    const double fy = (gh == 1) ? 0.0 : (scale * gy) / (gh - 1);
    int y0 = static_cast<int>(fy);
    if (y0 < 0) y0 = 0;
    if (y0 > pos_grid - 1) y0 = pos_grid - 1;
    const int y1 = (y0 + 1 < pos_grid) ? y0 + 1 : pos_grid - 1;
    const float wy = static_cast<float>(fy - y0);
    const double fx = (gw == 1) ? 0.0 : (scale * gx) / (gw - 1);
    int x0 = static_cast<int>(fx);
    if (x0 < 0) x0 = 0;
    if (x0 > pos_grid - 1) x0 = pos_grid - 1;
    const int x1 = (x0 + 1 < pos_grid) ? x0 + 1 : pos_grid - 1;
    const float wx = static_cast<float>(fx - x0);

    const __nv_bfloat16* p00 = pos_embed + (static_cast<size_t>(y0) * pos_grid + x0) * H;
    const __nv_bfloat16* p01 = pos_embed + (static_cast<size_t>(y0) * pos_grid + x1) * H;
    const __nv_bfloat16* p10 = pos_embed + (static_cast<size_t>(y1) * pos_grid + x0) * H;
    const __nv_bfloat16* p11 = pos_embed + (static_cast<size_t>(y1) * pos_grid + x1) * H;
    float* xr = x + static_cast<size_t>(p) * H;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        const float top = __bfloat162float(p00[c]) * (1.0f - wx) + __bfloat162float(p01[c]) * wx;
        const float bot = __bfloat162float(p10[c]) * (1.0f - wx) + __bfloat162float(p11[c]) * wx;
        xr[c] += __bfloat162float(bias[c]) + top * (1.0f - wy) + bot * wy;
    }
}

// Per-row affine LayerNorm (matches vision_tower.cpp: FP64 reductions).
__global__ void layernorm_kernel(const float* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ w,
                                 const __nv_bfloat16* __restrict__ b,
                                 float* __restrict__ out, int rows, int cols) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + static_cast<size_t>(r) * cols;
    float* orow = out + static_cast<size_t>(r) * cols;
    __shared__ double red[256];

    double s = 0.0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += xr[c];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    const double mean = red[0] / cols;
    __syncthreads();

    double v = 0.0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const double d = xr[c] - mean;
        v += d * d;
    }
    red[threadIdx.x] = v;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(static_cast<float>(red[0] / cols) + 1e-6f);
    __syncthreads();

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        orow[c] = (xr[c] - static_cast<float>(mean)) * inv * __bfloat162float(w[c]) +
                  __bfloat162float(b[c]);
    }
}

// Add bias to a row-major [rows, cols] matrix.
__global__ void add_bias_kernel(float* __restrict__ x, const __nv_bfloat16* __restrict__ bias,
                                int rows, int cols) {
    const size_t total = static_cast<size_t>(rows) * cols;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(i % cols);
        x[i] += __bfloat162float(bias[c]);
    }
}

// x += y + bias (residual epilogue, row-major [rows, cols]).
__global__ void residual_add_bias_kernel(float* __restrict__ x,
                                         const float* __restrict__ y,
                                         const __nv_bfloat16* __restrict__ bias,
                                         int rows, int cols) {
    const size_t total = static_cast<size_t>(rows) * cols;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(i % cols);
        x[i] += y[i] + __bfloat162float(bias[c]);
    }
}

// QKV bias add + axial 2D RoPE on q/k + transposed key buffer [head][dim][token].
__global__ void qkv_rope_kernel(float* __restrict__ qkv, float* __restrict__ k_t,
                                const __nv_bfloat16* __restrict__ bias,
                                int N, int H, int nheads, int hd, int seg_len, int gw,
                                float rope_theta) {
    const int m = blockIdx.x;
    if (m >= N) return;
    const int tid = threadIdx.x;
    const int hd_half = hd / 2;
    const int n_freq = hd_half / 2;
    extern __shared__ float rope_sh[]; // [2 * hd_half] cos, sin
    float* cs = rope_sh;
    float* sn = rope_sh + hd_half;
    const int rem = m % seg_len;
    const int gy = rem / gw;
    const int gx = rem % gw;
    if (tid < hd_half) {
        const int d = tid;
        const float coord = static_cast<float>((d < n_freq) ? gy : gx);
        const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(d % n_freq) /
                                                     static_cast<float>(hd_half));
        const float ang = coord * inv_freq;
        cs[d] = cosf(ang);
        sn[d] = sinf(ang);
    }
    __syncthreads();

    float* row = qkv + static_cast<size_t>(m) * 3 * H;
    const int pairs = nheads * hd_half;
    for (int idx = tid; idx < pairs; idx += blockDim.x) {
        const int h = idx / hd_half;
        const int d = idx % hd_half;
        const float c = cs[d];
        const float s = sn[d];
        const int off = h * hd;
        const float q1 = row[off + d] + __bfloat162float(bias[off + d]);
        const float q2 = row[off + d + hd_half] + __bfloat162float(bias[off + d + hd_half]);
        row[off + d] = q1 * c - q2 * s;
        row[off + d + hd_half] = q2 * c + q1 * s;

        const int koff = H + off;
        const float k1 = row[koff + d] + __bfloat162float(bias[koff + d]);
        const float k2 = row[koff + d + hd_half] + __bfloat162float(bias[koff + d + hd_half]);
        const float kr1 = k1 * c - k2 * s;
        const float kr2 = k2 * c + k1 * s;
        row[koff + d] = kr1;
        row[koff + d + hd_half] = kr2;
        const size_t kbase = (static_cast<size_t>(h) * hd) * N + m;
        k_t[kbase + static_cast<size_t>(d) * N] = kr1;
        k_t[kbase + static_cast<size_t>(d + hd_half) * N] = kr2;
    }
    // v gets bias only
    float* v = row + 2 * H;
    for (int c = tid; c < H; c += blockDim.x) {
        v[c] += __bfloat162float(bias[2 * H + c]);
    }
}

// Bidirectional attention inside each temporal segment: one block per (token, head).
__global__ void vision_attention_kernel(const float* __restrict__ qkv,
                                        const float* __restrict__ k_t,
                                        float* __restrict__ out,
                                        int N, int H, int nheads, int hd, int seg_len,
                                        float inv_sqrt_hd) {
    extern __shared__ float sc[]; // [seg_len]
    __shared__ float qsh[256];
    __shared__ float red[256];
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int sb = (m / seg_len) * seg_len;
    const float* q = qkv + static_cast<size_t>(m) * 3 * H + h * hd;

    for (int d = tid; d < hd; d += nt) qsh[d] = q[d];
    __syncthreads();

    for (int j = tid; j < seg_len; j += nt) {
        float acc = 0.0f;
        for (int d = 0; d < hd; ++d) {
            acc += qsh[d] * k_t[(static_cast<size_t>(h) * hd + d) * N + sb + j];
        }
        sc[j] = acc;
    }
    __syncthreads();

    float mx = -1e30f;
    for (int j = tid; j < seg_len; j += nt) mx = fmaxf(mx, sc[j]);
    red[tid] = mx;
    __syncthreads();
    for (int stride = nt >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] = fmaxf(red[tid], red[tid + stride]);
        __syncthreads();
    }
    mx = red[0] * inv_sqrt_hd;
    __syncthreads();

    float sum = 0.0f;
    for (int j = tid; j < seg_len; j += nt) {
        const float e = expf(sc[j] * inv_sqrt_hd - mx);
        sc[j] = e;
        sum += e;
    }
    red[tid] = sum;
    __syncthreads();
    for (int stride = nt >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        __syncthreads();
    }
    const float inv_sum = 1.0f / red[0];
    for (int j = tid; j < seg_len; j += nt) sc[j] *= inv_sum;
    __syncthreads();

    if (tid < hd) {
        float acc = 0.0f;
        const float* vbase = qkv + static_cast<size_t>(sb) * 3 * H + 2 * H + h * hd + tid;
        for (int j = 0; j < seg_len; ++j) {
            acc += sc[j] * vbase[static_cast<size_t>(j) * 3 * H];
        }
        out[static_cast<size_t>(m) * H + h * hd + tid] = acc;
    }
}

__global__ void gelu_tanh_bias_kernel(float* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ bias,
                                      size_t rows, int cols) {
    const size_t total = rows * static_cast<size_t>(cols);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(i % cols);
        const float v = x[i] + __bfloat162float(bias[c]);
        x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f *
                                        (v + 0.044715f * v * v * v)));
    }
}

__global__ void bias_gelu_exact_kernel(float* __restrict__ x,
                                       const __nv_bfloat16* __restrict__ bias,
                                       size_t rows, int cols) {
    const size_t total = rows * static_cast<size_t>(cols);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(i % cols);
        const float v = x[i] + __bfloat162float(bias[c]);
        x[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
    }
}

__global__ void merger_concat_kernel(const float* __restrict__ normed,
                                     float* __restrict__ merged,
                                     int N_out, int gh, int gw, int H, int merge,
                                     int mgh, int mgw) {
    const int q = blockIdx.x;
    if (q >= N_out) return;
    const int seg_out = mgh * mgw;
    const int t = q / seg_out;
    const int rem = q % seg_out;
    const int my = rem / mgw;
    const int mx = rem % mgw;
    const int M4 = merge * merge * H;
    float* dst = merged + static_cast<size_t>(q) * M4;
    for (int i = threadIdx.x; i < M4; i += blockDim.x) {
        const int c = i % H;
        const int s = i / H;
        const int sy = s / merge;
        const int sx = s % merge;
        const int gy = my * merge + sy;
        const int gx = mx * merge + sx;
        const size_t src = (static_cast<size_t>(t) * gh * gw + gy * gw + gx) * H + c;
        dst[i] = normed[src];
    }
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

} // namespace

struct VisionTowerGpu {
    VisionGpuLayout L;
    int device_id = 0;
    int capacity = 0;
    __nv_bfloat16* weights = nullptr; // packed, layout.total elements
    float* d_patch = nullptr;         // [capacity, conv_in]
    float* d_patch_raw = nullptr;     // [capacity, conv_in] raw pixel copy
    float* d_x = nullptr;             // [capacity, H]
    float* d_a = nullptr;             // [capacity, H]
    float* d_qkv = nullptr;           // [capacity, 3H]
    float* d_kt = nullptr;            // [capacity, H]
    float* d_mlp = nullptr;           // [capacity, I]
    float* d_out = nullptr;           // [capacity/merge^2, outH]
    float* d_w = nullptr;             // [max_weight_elems] FP32 weight tile
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    std::mutex mu;

    void allocate_scratch(int patches) {
        auto free_if = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        free_if(d_patch); free_if(d_patch_raw); free_if(d_x); free_if(d_a);
        free_if(d_qkv); free_if(d_kt); free_if(d_mlp); free_if(d_out);
        capacity = patches;
        const size_t cap = static_cast<size_t>(patches);
        const int merge2 = L.merge * L.merge;
        const size_t out_rows = (cap + merge2 - 1) / merge2;
        vcheck(cudaMalloc(&d_patch, cap * L.conv_in * sizeof(float)), "alloc patch");
        vcheck(cudaMalloc(&d_patch_raw, cap * L.conv_in * sizeof(float)), "alloc patch_raw");
        vcheck(cudaMalloc(&d_x, cap * L.H * sizeof(float)), "alloc x");
        vcheck(cudaMalloc(&d_a, cap * L.H * sizeof(float)), "alloc a");
        vcheck(cudaMalloc(&d_qkv, cap * 3 * L.H * sizeof(float)), "alloc qkv");
        vcheck(cudaMalloc(&d_kt, cap * L.H * sizeof(float)), "alloc kt");
        vcheck(cudaMalloc(&d_mlp, cap * L.I * sizeof(float)), "alloc mlp");
        vcheck(cudaMalloc(&d_out, out_rows * L.outH * sizeof(float)), "alloc out");
    }

    // Generic row-major GEMM: C[M,N] = A[M,K] @ B[K,N], where B is packed BF16
    // at absolute offset `b_off`. The FP32 tile conversion keeps d_w bounded.
    void gemm_bf16(const float* A, size_t b_off, float* C, int M, int K, int N) {
        const int tile_cols = std::max(1, static_cast<int>(L.max_weight_elems / static_cast<size_t>(K)));
        for (int col0 = 0; col0 < N; col0 += tile_cols) {
            const int nt = std::min(tile_cols, N - col0);
            const size_t slice_elems = static_cast<size_t>(K) * nt;
            const int blocks = static_cast<int>((slice_elems + 255) / 256);
            convert_col_slice_bf16_to_f32_kernel<<<blocks, 256, 0, stream>>>(
                weights + b_off, d_w, K, N, col0, nt);
            vcheck(cudaGetLastError(), "convert_col_slice");
            const float alpha = 1.0f, beta = 0.0f;
            blas_check(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                   nt, M, K, &alpha,
                                   d_w, nt, A, K,
                                   &beta, C + col0, N), "cublasSgemm");
        }
    }

    // Patch embed GEMM where the packed weight is [N_out, K] (out x in).
    void gemm_patch(const float* A, size_t w_off, float* C, int M, int K, int N) {
        const size_t elems = static_cast<size_t>(N) * K;
        const int blocks = static_cast<int>((elems + 255) / 256);
        convert_bf16_to_f32_kernel<<<blocks, 256, 0, stream>>>(weights + w_off, d_w, elems);
        vcheck(cudaGetLastError(), "convert_patch_w");
        const float alpha = 1.0f, beta = 0.0f;
        blas_check(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                               N, M, K, &alpha,
                               d_w, K, A, K,
                               &beta, C, N), "cublasSgemm patch");
    }
};

VisionTowerGpu* vision_gpu_create(const VisionGpuLayout& layout, int device_id, int initial_patches) {
    vcheck(cudaSetDevice(device_id), "set device");
    auto* g = new VisionTowerGpu();
    g->L = layout;
    g->device_id = device_id;
    try {
        vcheck(cudaMalloc(&g->weights, layout.total * sizeof(__nv_bfloat16)), "alloc weights");
        vcheck(cudaMalloc(&g->d_w, layout.max_weight_elems * sizeof(float)), "alloc weight scratch");
        g->allocate_scratch(initial_patches);
        vcheck(cudaStreamCreateWithFlags(&g->stream, cudaStreamNonBlocking), "create stream");
        blas_check(cublasCreate(&g->blas), "cublasCreate");
        blas_check(cublasSetStream(g->blas, g->stream), "cublasSetStream");
    } catch (...) {
        vision_gpu_destroy(g);
        throw;
    }
    return g;
}

void vision_gpu_destroy(VisionTowerGpu* gpu) {
    if (!gpu) return;
    if (gpu->blas) cublasDestroy(gpu->blas);
    if (gpu->stream) cudaStreamDestroy(gpu->stream);
    if (gpu->weights) cudaFree(gpu->weights);
    if (gpu->d_patch) cudaFree(gpu->d_patch);
    if (gpu->d_patch_raw) cudaFree(gpu->d_patch_raw);
    if (gpu->d_x) cudaFree(gpu->d_x);
    if (gpu->d_a) cudaFree(gpu->d_a);
    if (gpu->d_qkv) cudaFree(gpu->d_qkv);
    if (gpu->d_kt) cudaFree(gpu->d_kt);
    if (gpu->d_mlp) cudaFree(gpu->d_mlp);
    if (gpu->d_out) cudaFree(gpu->d_out);
    if (gpu->d_w) cudaFree(gpu->d_w);
    delete gpu;
}

void vision_gpu_upload_f32(VisionTowerGpu* gpu, size_t offset_elems, const float* host, size_t count) {
    if (!gpu || count == 0) return;
    if (offset_elems + count > gpu->L.total) {
        throw std::runtime_error("VisionGPU upload out of packed weight buffer");
    }
    std::vector<uint16_t> tmp(count);
    for (size_t i = 0; i < count; ++i) tmp[i] = f32_to_bf16_bits(host[i]);
    vcheck(cudaSetDevice(gpu->device_id), "upload set device");
    vcheck(cudaMemcpy(gpu->weights + offset_elems, tmp.data(), count * sizeof(uint16_t),
                      cudaMemcpyHostToDevice), "upload weights");
}

void vision_gpu_embed(VisionTowerGpu* gpu, const VisionGpuLayout& L,
                      const float* pixels_host, int width, int height, int temporal_patches,
                      std::vector<float>& out) {
    if (!gpu) throw std::runtime_error("VisionGPU: null state");
    std::lock_guard<std::mutex> lock(gpu->mu);
    vcheck(cudaSetDevice(gpu->device_id), "embed set device");

    const int P = L.P;
    const int gh = height / P;
    const int gw = width / P;
    const int T = temporal_patches;
    const int seg_len = gh * gw;
    const int N = T * seg_len;
    if (gh < 1 || gw < 1 || T < 1) throw std::runtime_error("VisionGPU: degenerate patch grid");
    if (N > gpu->capacity) {
        // Rare oversized-media fallback: grow the cached scratch once and reuse.
        gpu->allocate_scratch(std::max(N, gpu->capacity * 2));
    }

    const int H = L.H;
    const int I = L.I;
    const int nheads = L.nheads;
    const int hd = H / nheads;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(hd));
    const int merge = L.merge;
    const int mgh = gh / merge;
    const int mgw = gw / merge;
    const int N_out = T * mgh * mgw;
    const int M4 = static_cast<int>(L.M4);
    const size_t pix_elems = static_cast<size_t>(N) * L.conv_in;

    vcheck(cudaMemcpyAsync(gpu->d_patch_raw, pixels_host, pix_elems * sizeof(float),
                           cudaMemcpyHostToDevice, gpu->stream), "copy pixels");
    im2col_patch_kernel<<<N, 256, 0, gpu->stream>>>(
        gpu->d_patch_raw, gpu->d_patch, N, P, L.TP, L.C, gh, gw, width, height);
    vcheck(cudaGetLastError(), "im2col");
    gpu->gemm_patch(gpu->d_patch, L.patch_w, gpu->d_x, N, static_cast<int>(L.conv_in), H);
    patch_bias_pos_kernel<<<N, 256, 0, gpu->stream>>>(
        gpu->d_x, gpu->weights + L.patch_b, gpu->weights + L.pos, N, H, gh, gw, L.pos_grid);
    vcheck(cudaGetLastError(), "patch_bias_pos");

    for (int l = 0; l < L.depth; ++l) {
        const size_t b = L.blocks_start + static_cast<size_t>(l) * L.blk_stride;
        // Sublayer A: LN -> qkv -> RoPE -> attention -> proj -> residual.
        layernorm_kernel<<<N, 256, 0, gpu->stream>>>(
            gpu->d_x, gpu->weights + b + L.blk_norm1_w, gpu->weights + b + L.blk_norm1_b,
            gpu->d_a, N, H);
        vcheck(cudaGetLastError(), "ln1");
        gpu->gemm_bf16(gpu->d_a, b + L.blk_qkv_w, gpu->d_qkv, N, H, 3 * H);
        qkv_rope_kernel<<<N, 256, static_cast<int>(2 * (hd / 2) * sizeof(float)), gpu->stream>>>(
            gpu->d_qkv, gpu->d_kt, gpu->weights + b + L.blk_qkv_b,
            N, H, nheads, hd, seg_len, gw, L.rope_theta);
        vcheck(cudaGetLastError(), "qkv_rope");
        vision_attention_kernel<<<dim3(N, nheads), 128,
                                  static_cast<int>(seg_len * sizeof(float)), gpu->stream>>>(
            gpu->d_qkv, gpu->d_kt, gpu->d_a, N, H, nheads, hd, seg_len, inv_sqrt_hd);
        vcheck(cudaGetLastError(), "attention");
        gpu->gemm_bf16(gpu->d_a, b + L.blk_proj_w, gpu->d_kt, N, H, H);
        {
            const size_t total = static_cast<size_t>(N) * H;
            const int blocks = static_cast<int>((total + 255) / 256);
            residual_add_bias_kernel<<<blocks, 256, 0, gpu->stream>>>(
                gpu->d_x, gpu->d_kt, gpu->weights + b + L.blk_proj_b, N, H);
            vcheck(cudaGetLastError(), "proj residual");
        }
        // Sublayer B: LN -> fc1 -> GELU tanh -> fc2 -> residual.
        layernorm_kernel<<<N, 256, 0, gpu->stream>>>(
            gpu->d_x, gpu->weights + b + L.blk_norm2_w, gpu->weights + b + L.blk_norm2_b,
            gpu->d_a, N, H);
        vcheck(cudaGetLastError(), "ln2");
        gpu->gemm_bf16(gpu->d_a, b + L.blk_fc1_w, gpu->d_mlp, N, H, I);
        {
            const size_t total = static_cast<size_t>(N) * I;
            const int blocks = static_cast<int>((total + 255) / 256);
            gelu_tanh_bias_kernel<<<blocks, 256, 0, gpu->stream>>>(
                gpu->d_mlp, gpu->weights + b + L.blk_fc1_b, static_cast<size_t>(N), I);
            vcheck(cudaGetLastError(), "gelu_tanh");
        }
        gpu->gemm_bf16(gpu->d_mlp, b + L.blk_fc2_w, gpu->d_kt, N, I, H);
        {
            const size_t total = static_cast<size_t>(N) * H;
            const int blocks = static_cast<int>((total + 255) / 256);
            residual_add_bias_kernel<<<blocks, 256, 0, gpu->stream>>>(
                gpu->d_x, gpu->d_kt, gpu->weights + b + L.blk_fc2_b, N, H);
            vcheck(cudaGetLastError(), "fc2 residual");
        }
    }

    // Merger: LN -> 2x2 concat -> fc1 -> exact GELU -> fc2.
    layernorm_kernel<<<N, 256, 0, gpu->stream>>>(
        gpu->d_x, gpu->weights + L.merger_norm_w, gpu->weights + L.merger_norm_b,
        gpu->d_a, N, H);
    vcheck(cudaGetLastError(), "merger ln");
    merger_concat_kernel<<<N_out, 256, 0, gpu->stream>>>(
        gpu->d_a, gpu->d_qkv, N_out, gh, gw, H, merge, mgh, mgw);
    vcheck(cudaGetLastError(), "merger concat");
    gpu->gemm_bf16(gpu->d_qkv, L.merger_fc1_w, gpu->d_kt, N_out, M4, M4);
    {
        const size_t total = static_cast<size_t>(N_out) * M4;
        const int blocks = static_cast<int>((total + 255) / 256);
        bias_gelu_exact_kernel<<<blocks, 256, 0, gpu->stream>>>(
            gpu->d_kt, gpu->weights + L.merger_fc1_b, static_cast<size_t>(N_out), M4);
        vcheck(cudaGetLastError(), "merger gelu");
    }
    gpu->gemm_bf16(gpu->d_kt, L.merger_fc2_w, gpu->d_out, N_out, M4, L.outH);
    {
        const size_t total = static_cast<size_t>(N_out) * L.outH;
        const int blocks = static_cast<int>((total + 255) / 256);
        add_bias_kernel<<<blocks, 256, 0, gpu->stream>>>(
            gpu->d_out, gpu->weights + L.merger_fc2_b, N_out, L.outH);
        vcheck(cudaGetLastError(), "merger out bias");
    }

    out.resize(static_cast<size_t>(N_out) * L.outH);
    vcheck(cudaMemcpyAsync(out.data(), gpu->d_out, out.size() * sizeof(float),
                           cudaMemcpyDeviceToHost, gpu->stream), "copy out");
    vcheck(cudaStreamSynchronize(gpu->stream), "embed sync");
}

} // namespace hf
