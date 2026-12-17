// Qwen3.5 depthwise causal Conv1D, K=4, stride=1, no bias.
// W8A8O8: symmetric per-token activations, per-channel weights.
// x [B,L,C], sx [B,L], w [4,C] (tap-major), sw [C].
// Optional history hx [B,H,C], hs [B,H], 1 <= H <= 3, oldest first.
// Output y [B,L,C], sy [B,L]. Optional fused SiLU (default in Python binding).
// No global floating-point activation buffer. Inference only.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <tuple>
#include <limits>

namespace {
constexpr int K = 4;
constexpr int THREADS = 256;
constexpr int SPLIT_THREADS = 64;
constexpr int TILE = SPLIT_THREADS * 4;

struct ConvRows {
    const int8_t* p[K];
    float s[K];
};

// For PyTorch cross-correlation, tap 0 is the oldest, tap 3 is current.
__device__ __forceinline__ ConvRows get_rows(
    const int8_t* x, const float* sx, const int8_t* hx, const float* hs,
    int64_t row, int L, int C, int H) {
    ConvRows r;
    const int64_t b = row / L;
    const int t = int(row % L);
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const int ti = t - (K - 1 - k);
        if (ti >= 0) {
            const int64_t j = b * L + ti;
            r.p[k] = x + j * C;
            r.s[k] = sx[j];
        } else if (ti >= -H) {
            const int64_t j = b * H + H + ti;
            r.p[k] = hx + j * C;
            r.s[k] = hs[j];
        } else {
            r.p[k] = nullptr;
            r.s[k] = 0.0f;
        }
    }
    return r;
}

__device__ __forceinline__ float silu(float x) {
    // Fast device exponential; stable enough for finite inference activations.
    return x / (1.0f + __expf(-x));
}

// One thread calculates four adjacent channels using 32-bit INT8 loads.
// Different taps have different sx, so a single DP4A across taps is invalid.
// Multiply each exact INT8 product by its own token scale, accumulate in FP32,
// and apply the common per-channel weight scale once at the end.
template<bool SILU>
__device__ __forceinline__ float4 compute4(
    const ConvRows& r, const int8_t* __restrict__ w,
    const float* __restrict__ sw, int c, int C) {
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        if (r.p[k] != nullptr) {
            const char4 xv = *reinterpret_cast<const char4*>(r.p[k] + c);
            const char4 wv = *reinterpret_cast<const char4*>(w + k * C + c);
            const float s = r.s[k];
            a.x = fmaf(float(int(xv.x)*int(wv.x)), s, a.x);
            a.y = fmaf(float(int(xv.y)*int(wv.y)), s, a.y);
            a.z = fmaf(float(int(xv.z)*int(wv.z)), s, a.z);
            a.w = fmaf(float(int(xv.w)*int(wv.w)), s, a.w);
        }
    }
    const float4 ws = *reinterpret_cast<const float4*>(sw + c);
    a.x *= ws.x; a.y *= ws.y; a.z *= ws.z; a.w *= ws.w;
    if (SILU) {
        a.x = silu(a.x); a.y = silu(a.y); a.z = silu(a.z); a.w = silu(a.w);
    }
    return a;
}

__device__ __forceinline__ float absmax4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}
__device__ __forceinline__ float warp_max(float a) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) a = fmaxf(a, __shfl_down_sync(0xffffffffu,a,d));
    return a;
}
__device__ __forceinline__ float output_scale(float a) {
    const float s = a / 127.f;
    return s > 0.f ? s : 1.f;
}
__device__ __forceinline__ signed char q8(float v, float inv) {
    // Clamp prior to conversion. Symmetric range [-127,127], RN-even.
    return static_cast<signed char>(__float2int_rn(fminf(127.f, fmaxf(-127.f, v * inv))));
}
__device__ __forceinline__ void store4(int8_t* y, int c, float4 a, float inv) {
    *reinterpret_cast<char4*>(y+c) = make_char4(q8(a.x,inv), q8(a.y,inv), q8(a.z,inv), q8(a.w,inv));
}

// Prefill: one CTA per output token. 8192 channels -> 32 output values/thread.
// The unrolled array is intended to remain in registers until the amax reduction.
// Shared memory: 8 warp maxima + one reciprocal (36 bytes).
template<int PACKS, bool SILU>
__global__ void conv1d_int8_kernel_opt(
    const int8_t* __restrict__ x, const float* __restrict__ sx,
    const int8_t* __restrict__ w, const float* __restrict__ sw,
    const int8_t* __restrict__ hx, const float* __restrict__ hs,
    int8_t* __restrict__ y, float* __restrict__ sy, int L, int C, int H) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const ConvRows r = get_rows(x,sx,hx,hs,row,L,C,H);
    float4 vals[PACKS];
    float amax = 0.f;
    #pragma unroll
    for (int i=0; i<PACKS; ++i) {
        const int c = (i*THREADS+tid)*4;
        if (c < C) {
            vals[i] = compute4<SILU>(r,w,sw,c,C);
            amax = fmaxf(amax,absmax4(vals[i]));
        }
    }
    __shared__ float warp_stats[THREADS/32];
    __shared__ float inv;
    amax = warp_max(amax);
    if ((tid & 31)==0) warp_stats[tid/32] = amax;
    __syncthreads();
    if (tid<32) {
        float v = tid<THREADS/32 ? warp_stats[tid] : 0.f;
        v = warp_max(v);
        if (tid==0) {
            const float s = output_scale(v);
            sy[row] = s;
            inv = 1.f/s;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i=0; i<PACKS; ++i) {
        const int c = (i*THREADS+tid)*4;
        if (c<C) store4(y+row*C,c,vals[i],inv);
    }
}

// Small batches/decode: more CTAs across channels. First pass emits only
// tile amax values, not an FP32 activation tensor. Second pass recomputes
// Conv1D+SiLU and quantizes using the full-token amax. No atomics or spinlocks.
template<bool SILU>
__global__ void conv1d_tile_max(
    const int8_t* __restrict__ x, const float* __restrict__ sx,
    const int8_t* __restrict__ w, const float* __restrict__ sw,
    const int8_t* __restrict__ hx, const float* __restrict__ hs,
    float* __restrict__ partial, int L, int C, int H, int tiles) {
    const int64_t row = int64_t(blockIdx.x)/tiles;
    const int tile = blockIdx.x % tiles;
    const int tid = threadIdx.x;
    const int c = tile*TILE + tid*4;
    const ConvRows r = get_rows(x,sx,hx,hs,row,L,C,H);
    float a = c<C ? absmax4(compute4<SILU>(r,w,sw,c,C)) : 0.f;
    a = warp_max(a);
    __shared__ float wm[SPLIT_THREADS/32];
    if ((tid&31)==0) wm[tid/32]=a;
    __syncthreads();
    if (tid==0) partial[row*tiles+tile] = fmaxf(wm[0],wm[1]);
}

template<bool SILU>
__global__ void conv1d_tile_quantize(
    const int8_t* __restrict__ x, const float* __restrict__ sx,
    const int8_t* __restrict__ w, const float* __restrict__ sw,
    const int8_t* __restrict__ hx, const float* __restrict__ hs,
    const float* __restrict__ partial, int8_t* __restrict__ y,
    float* __restrict__ sy, int L, int C, int H, int tiles) {
    const int64_t row = int64_t(blockIdx.x)/tiles;
    const int tile = blockIdx.x % tiles;
    const int tid = threadIdx.x, lane = tid&31;
    const int c = tile*TILE + tid*4;
    // At most 32 tiles (C <=8192), each warp reads the same small scale vector.
    float a = lane<tiles ? partial[row*tiles+lane] : 0.f;
    a = warp_max(a);
    a = __shfl_sync(0xffffffffu,a,0);
    const float s = output_scale(a);
    if (tile==0 && tid==0) sy[row] = s;
    if (c<C) {
        const ConvRows r = get_rows(x,sx,hx,hs,row,L,C,H);
        store4(y+row*C,c,compute4<SILU>(r,w,sw,c,C),1.f/s);
    }
}

void check_tensor(const torch::Tensor& t, const torch::Tensor& x,
                  at::ScalarType dtype, const char* name, uintptr_t align) {
    TORCH_CHECK(t.defined() && t.is_cuda() && t.device()==x.device(), name," must be on x's CUDA device");
    TORCH_CHECK(t.scalar_type()==dtype, name," has wrong dtype");
    TORCH_CHECK(t.is_contiguous(),name," must be contiguous");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr())%align==0,name," has unaligned storage; use clone()");
}

template<bool SILU>
void launch(const torch::Tensor& x, const torch::Tensor& sx,
            const torch::Tensor& w, const torch::Tensor& sw,
            const torch::Tensor& hx, const torch::Tensor& hs,
            torch::Tensor& y, torch::Tensor& sy, int L, int C, int H,
            int64_t rows, bool split, cudaStream_t stream) {
    const auto* xp=x.data_ptr<int8_t>(); const auto* sp=sx.data_ptr<float>();
    const auto* wp=w.data_ptr<int8_t>(); const auto* wsp=sw.data_ptr<float>();
    const auto* hp=H ? hx.data_ptr<int8_t>() : nullptr;
    const auto* hsp=H ? hs.data_ptr<float>() : nullptr;
    auto* yp=y.data_ptr<int8_t>(); auto* syp=sy.data_ptr<float>();
    if (split) {
        const int tiles=(C+TILE-1)/TILE;
        const int64_t n=rows*tiles;
        TORCH_CHECK(n<=std::numeric_limits<int>::max(), "split grid too large");
        auto partial=torch::empty({rows,tiles},sx.options());
        conv1d_tile_max<SILU><<<unsigned(n),SPLIT_THREADS,0,stream>>>(
            xp,sp,wp,wsp,hp,hsp,partial.data_ptr<float>(),L,C,H,tiles);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        conv1d_tile_quantize<SILU><<<unsigned(n),SPLIT_THREADS,0,stream>>>(
            xp,sp,wp,wsp,hp,hsp,partial.data_ptr<float>(),yp,syp,L,C,H,tiles);
    } else {
        #define LAUNCH(P) conv1d_int8_kernel_opt<P,SILU><<<unsigned(rows),THREADS,0,stream>>>(xp,sp,wp,wsp,hp,hsp,yp,syp,L,C,H)
        if (C<=1024) { LAUNCH(1); }
        else if (C<=2048) { LAUNCH(2); }
        else if (C<=4096) { LAUNCH(4); }
        else { LAUNCH(8); }
        #undef LAUNCH
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace

// split_mode: -1 = heuristic, 0 = one CTA/token, 1 = split/recompute.
// hx, hs: pass None in Python (or c10::nullopt in C++) for prefill.
// Inputs must be contiguous. No hidden layout conversion or synchronization.
std::tuple<torch::Tensor,torch::Tensor> conv1d_i8_cuda(
    torch::Tensor x, torch::Tensor scale_x, torch::Tensor weight,
    torch::Tensor scale_w, bool fuse_silu=true,
    c10::optional<torch::Tensor> history=c10::nullopt,
    c10::optional<torch::Tensor> history_scale=c10::nullopt,
    int64_t split_mode=-1) {
    TORCH_CHECK(x.is_cuda() && x.dim()==3, "x must be CUDA [B,L,C]");
    const c10::cuda::CUDAGuard guard(x.device());
    check_tensor(x,x,at::kChar,"x",4);
    check_tensor(scale_x,x,at::kFloat,"scale_x",4);
    check_tensor(weight,x,at::kChar,"weight",4);
    check_tensor(scale_w,x,at::kFloat,"scale_w",16);
    const int64_t B=x.size(0), L64=x.size(1), C64=x.size(2);
    TORCH_CHECK(B>0 && L64>0 && L64<=std::numeric_limits<int>::max(),"invalid B or L");
    TORCH_CHECK(C64>0 && C64<=8192 && C64%4==0,"C must be divisible by 4 and <=8192");
    TORCH_CHECK(B<=std::numeric_limits<int>::max()/L64,"grid too large");
    TORCH_CHECK(scale_x.dim()==2 && scale_x.size(0)==B && scale_x.size(1)==L64,"scale_x must be [B,L]");
    TORCH_CHECK(weight.dim()==2 && weight.size(0)==4 && weight.size(1)==C64,"weight must be prepacked [4,C]");
    TORCH_CHECK(scale_w.dim()==1 && scale_w.size(0)==C64,"scale_w must be [C]");
    TORCH_CHECK(history.has_value()==history_scale.has_value(),"provide both history and history_scale or neither");
    torch::Tensor hx,hs;
    int H=0;
    if (history.has_value()) {
        hx=*history; hs=*history_scale;
        check_tensor(hx,x,at::kChar,"history",4);
        check_tensor(hs,x,at::kFloat,"history_scale",4);
        TORCH_CHECK(hx.dim()==3 && hx.size(0)==B && hx.size(2)==C64 && hx.size(1)>=1 && hx.size(1)<=3,"history must be [B,H,C], H=1..3");
        H=int(hx.size(1));
        TORCH_CHECK(hs.dim()==2 && hs.size(0)==B && hs.size(1)==H,"history_scale must be [B,H]");
    }
    TORCH_CHECK(split_mode>=-1 && split_mode<=1,"split_mode must be -1, 0 or 1");
    const int L=int(L64), C=int(C64);
    const int64_t rows=B*L64;
    // Starting heuristic only; benchmark both modes on the target GPU.
    const bool split=split_mode==1 || (split_mode==-1 && rows<=8 && C>=2048);
    auto y=torch::empty_like(x);
    auto sy=torch::empty_like(scale_x);
    const cudaStream_t stream=at::cuda::getCurrentCUDAStream(x.get_device());
    if (fuse_silu) launch<true>(x,scale_x,weight,scale_w,hx,hs,y,sy,L,C,H,rows,split,stream);
    else launch<false>(x,scale_x,weight,scale_w,hx,hs,y,sy,L,C,H,rows,split,stream);
    return {y,sy};
}

