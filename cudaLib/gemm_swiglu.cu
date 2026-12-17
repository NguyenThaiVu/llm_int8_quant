#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <limits>
#include <tuple>

namespace {

// Only thread 0 needs the complete block maximum.
template<int BLOCK_THREADS>
__device__ __forceinline__ float block_reduce_max(float v) {
    static_assert(BLOCK_THREADS % 32 == 0 && BLOCK_THREADS <= 1024,
                  "Expected full warps");
    constexpr int WARPS = BLOCK_THREADS / 32;
    __shared__ float warp_max[WARPS];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));

    if (lane == 0)
        warp_max[warp] = v;

    __syncthreads();

    if (warp == 0) {
        v = lane < WARPS ? warp_max[lane] : 0.0f;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }

    return v;
}

// Assumes finite input scales and positive finite inverse smooth scales,
// with intermediate values and nonzero output scales in normal FP32 range.
template<int BLOCK_THREADS, int ITEMS_PER_THREAD>
__global__ void swiglu_i8_kernel(
    const int8_t* __restrict__ x1_int8,
    const int8_t* __restrict__ x2_int8,
    const float* __restrict__ scale_x1,
    const float* __restrict__ scale_x2,
    int8_t* __restrict__ out_int8,
    float* __restrict__ out_scales,
    const float* __restrict__ inv_smooth_scale,
    int rows, int cols
) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    const int tid = threadIdx.x;
    const int64_t row_offset = int64_t(row) * cols;

    const float sx1 = scale_x1[row];
    const float sx2 = scale_x2[row];

    float values[ITEMS_PER_THREAD];
    float local_max = 0.0f;

    // Compute SwiGLU without the common row factor sx1 * sx2.
    #pragma unroll
    for (int k = 0; k < ITEMS_PER_THREAD; ++k) {
        const int col = tid + k * BLOCK_THREADS;
        float v = 0.0f;

        if (col < cols) {
            const int64_t idx = row_offset + col;
            const float q1 = float(x1_int8[idx]);
            const float q2 = float(x2_int8[idx]);

            v = (q1 * q2) / (1.0f + __expf(-q1 * sx1));
            v *= inv_smooth_scale[col];

            local_max = fmaxf(local_max, fabsf(v));
        }

        values[k] = v;
    }

    const float row_max = block_reduce_max<BLOCK_THREADS>(local_max);
    __shared__ float shared_inv_scale;

    if (tid == 0) {
        const float row_factor = sx1 * sx2;
        const bool nonzero = row_max > 0.0f && row_factor != 0.0f;

        if (nonzero) {
            const float v_scale = row_max / 127.0f;
            out_scales[row] = fabsf(row_factor) * v_scale;
            shared_inv_scale = copysignf(1.0f / v_scale, row_factor);
        } else {
            out_scales[row] = 1.0f;
            shared_inv_scale = 0.0f;
        }
    }

    __syncthreads();

    const float inv_scale = shared_inv_scale;

    // Quantize the cached values using the per-row scale.
    #pragma unroll
    for (int k = 0; k < ITEMS_PER_THREAD; ++k) {
        const int col = tid + k * BLOCK_THREADS;

        if (col < cols) {
            float qf = values[k] * inv_scale;
            if (!isfinite(qf)) qf = 0.0f;

            const int q = max(-127, min(127, __float2int_rn(qf)));
            out_int8[row_offset + col] = int8_t(q);
        }
    }
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor> swiglu_i8_cuda(
    torch::Tensor x1, torch::Tensor sx1,
    torch::Tensor x2, torch::Tensor sx2,
    torch::Tensor inv_smooth_scale
) {
    TORCH_CHECK(x1.is_cuda(), "x1 must be CUDA");
    TORCH_CHECK(x2.device() == x1.device() &&
                sx1.device() == x1.device() &&
                sx2.device() == x1.device() &&
                inv_smooth_scale.device() == x1.device(),
                "All tensors must be on the same CUDA device");

    TORCH_CHECK(x1.scalar_type() == torch::kInt8 &&
                x2.scalar_type() == torch::kInt8,
                "x1 and x2 must be INT8");

    TORCH_CHECK(sx1.scalar_type() == torch::kFloat32 &&
                sx2.scalar_type() == torch::kFloat32 &&
                inv_smooth_scale.scalar_type() == torch::kFloat32,
                "Scales must be FP32");

    TORCH_CHECK(x1.sizes() == x2.sizes(), "Input shapes must match");
    TORCH_CHECK(x1.dim() == 2 || x1.dim() == 3,
                "Expected [T,D] or [B,T,D]");

    auto out_shape = x1.sizes().vec();
    auto scale_shape = out_shape;
    const int64_t cols = scale_shape.back();
    scale_shape.pop_back();

    TORCH_CHECK(cols > 0 && cols <= 24576, "Unsupported D: ", cols);
    TORCH_CHECK(sx1.sizes().vec() == scale_shape &&
                sx2.sizes().vec() == scale_shape,
                "Scale shape must match input leading dimensions");

    TORCH_CHECK(inv_smooth_scale.dim() == 1 &&
                inv_smooth_scale.size(0) == cols,
                "Inverse smooth scale must have shape [D]");

    const int64_t rows = x1.numel() / cols;
    TORCH_CHECK(rows <= std::numeric_limits<int>::max(), "Too many rows");

    c10::cuda::CUDAGuard guard(x1.device());
    x1 = x1.contiguous();
    x2 = x2.contiguous();
    sx1 = sx1.contiguous();
    sx2 = sx2.contiguous();
    inv_smooth_scale = inv_smooth_scale.contiguous();

    auto out = torch::empty(out_shape, x1.options());
    auto scales = torch::empty(scale_shape, x1.options().dtype(torch::kFloat32));
    if (rows == 0) return {out, scales};

    const auto stream = at::cuda::getCurrentCUDAStream(x1.get_device());
    const dim3 grid(static_cast<unsigned int>(rows));

    #define LAUNCH_SILU(THREADS, ITEMS) \
        swiglu_i8_kernel<THREADS, ITEMS> \
            <<<grid, THREADS, 0, stream>>>( \
                x1.data_ptr<int8_t>(), x2.data_ptr<int8_t>(), \
                sx1.data_ptr<float>(), sx2.data_ptr<float>(), \
                out.data_ptr<int8_t>(), scales.data_ptr<float>(), \
                inv_smooth_scale.data_ptr<float>(), \
                static_cast<int>(rows), static_cast<int>(cols))

    if      (cols <= 256 * 4)  { LAUNCH_SILU(256, 4); }
    else if (cols <= 256 * 8)  { LAUNCH_SILU(256, 8); }
    else if (cols <= 256 * 16) { LAUNCH_SILU(256, 16); }
    else if (cols <= 256 * 32) { LAUNCH_SILU(256, 32); }
    else if (cols <= 512 * 24) { LAUNCH_SILU(512, 24); }
    else if (cols <= 512 * 34) { LAUNCH_SILU(512, 34); }
    else                      { LAUNCH_SILU(512, 48); }

    #undef LAUNCH_SILU

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, scales};
}
