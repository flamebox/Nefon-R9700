#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace hf {
namespace fused_norm {

namespace detail {

__device__ __forceinline__ float warp_reduce_sum32(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max32(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, off));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float* s_red) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    val = warp_reduce_sum32(val);
    if (lane == 0) s_red[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = warp_reduce_sum32(v);
        if (lane == 0) s_red[0] = v;
    }
    __syncthreads();
    return s_red[0];
}

__global__ void rmsnorm_res_add_norm_i8_kernel(
    float* __restrict__ residual,
    const float* __restrict__ x,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum,
    int M, int H, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xr = x + size_t(m) * size_t(H);
    float* rr = residual + size_t(m) * size_t(H);
    int8_t* yr = out_i8 + size_t(m) * size_t(H);
    const int ng = H >> 5;
    float* sr = out_scale + size_t(m) * size_t(ng);
    float* sumr = out_sum + size_t(m) * size_t(ng);

    float sq_x = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = xr[d];
        sq_x = fmaf(v, v, sq_x);
    }
    __shared__ float s_red[256];
    const float tot_x = block_reduce_sum_256(sq_x, s_red);
    const float inv_x = rsqrtf(tot_x / float(H) + eps);

    float sq_r = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float r_new = rr[d] + xr[d] * inv_x * w_post[d];
        rr[d] = r_new;
        sq_r = fmaf(r_new, r_new, sq_r);
    }
    __syncthreads();
    const float tot_r = block_reduce_sum_256(sq_r, s_red);
    const float inv_r = rsqrtf(tot_r / float(H) + eps);

    for (int g = warp; g < ng; g += 8) {
        const int d = g * 32 + lane;
        const float val = rr[d] * inv_r * w_next[d];
        float mx = warp_reduce_max32(fabsf(val));
        mx = __shfl_sync(0xFFFFFFFFu, mx, 0);
        const float xs = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        const int qi = max(-127, min(127, __float2int_rn(val / xs)));
        yr[d] = static_cast<int8_t>(qi);
        const float qsum = warp_reduce_sum32(float(qi));
        if (lane == 0) {
            sr[g] = xs;
            sumr[g] = qsum * xs;
        }
    }
}

template <typename OutT>
__global__ void rmsnorm_res_add_norm_t_kernel(
    float* __restrict__ residual,
    const float* __restrict__ x,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    OutT* __restrict__ out_norm,
    int M, int H, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* xr = x + size_t(m) * size_t(H);
    float* rr = residual + size_t(m) * size_t(H);
    OutT* yr = out_norm + size_t(m) * size_t(H);

    float sq_x = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = xr[d];
        sq_x = fmaf(v, v, sq_x);
    }
    __shared__ float s_red[256];
    const float tot_x = block_reduce_sum_256(sq_x, s_red);
    const float inv_x = rsqrtf(tot_x / float(H) + eps);

    float sq_r = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float r_new = rr[d] + xr[d] * inv_x * w_post[d];
        rr[d] = r_new;
        sq_r = fmaf(r_new, r_new, sq_r);
    }
    __syncthreads();
    const float tot_r = block_reduce_sum_256(sq_r, s_red);
    const float inv_r = rsqrtf(tot_r / float(H) + eps);
    for (int d = tid; d < H; d += 256) {
        const float val = rr[d] * inv_r * w_next[d];
        if constexpr (std::is_same_v<OutT, __half>) {
            yr[d] = __float2half(val);
        } else {
            yr[d] = __float2bfloat16(val);
        }
    }
}

} // namespace detail

inline void launch_rmsnorm_res_add_norm_i8(
    float* residual, const float* x, const float* w_post, const float* w_next,
    int8_t* out_i8, float* out_scale, float* out_sum,
    int M, int H, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    detail::rmsnorm_res_add_norm_i8_kernel<<<M, 256, 0, stream>>>(
        residual, x, w_post, w_next, out_i8, out_scale, out_sum, M, H, eps);
}

inline void launch_rmsnorm_res_add_norm_bf16(
    float* residual, const float* x, const float* w_post, const float* w_next,
    __nv_bfloat16* out_bf16, int M, int H, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    detail::rmsnorm_res_add_norm_t_kernel<__nv_bfloat16><<<M, 256, 0, stream>>>(
        residual, x, w_post, w_next, out_bf16, M, H, eps);
}

inline void launch_rmsnorm_res_add_norm_f16(
    float* residual, const float* x, const float* w_post, const float* w_next,
    __half* out_f16, int M, int H, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    detail::rmsnorm_res_add_norm_t_kernel<__half><<<M, 256, 0, stream>>>(
        residual, x, w_post, w_next, out_f16, M, H, eps);
}

} // namespace fused_norm
} // namespace hf
