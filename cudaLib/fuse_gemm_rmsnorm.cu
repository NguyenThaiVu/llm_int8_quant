// SM80 CUTLASS W8A8 GEMM + per-head RMSNorm + dynamic INT8 quantization.
// Target CUTLASS 3.8 SM80 EVT API. No intermediate global tensor in fused path.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>

// CUTLASS prerequisites must precede the SM80 visitor headers.
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cutlass/array.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/gemm_coord.h>
#include <cutlass/arch/memory.h>
#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>

namespace fused_norm {
namespace evt = cutlass::epilogue::threadblock;
using namespace cute;
constexpr int H = 128;
using BF16 = cutlass::bfloat16_t;
using I8 = int8_t;

struct NormArgs {
    const float* sx;
    const float* gamma; // preconvert once, outside benchmark / inference
    I8* q;
    float* scale;
    float eps;
};

// Every visit handles 8 contiguous channels per lane. 16 lanes collectively
// hold exactly one complete head. The CUTLASS output thread map (not the MMA
// accumulator layout) establishes this correspondence.
template<class ThreadMap>
struct VisitorRMSNormQuant {
    static constexpr int V = ThreadMap::kElementsPerAccess;
    static constexpr int W = ThreadMap::Detail::kAccessWidth;
    static_assert(V == 8 && W == 16, "Expected 8 values/lane, 16 lanes/head");
    static_assert(ThreadMap::Iterations::kColumn == 1,
                  "A visit must cover the entire head across its subgroup");
    static_assert(ThreadMap::Detail::WarpPartitions::kColumn == 1,
                  "No cross-warp column partition allowed");
    static_assert(W * V == H, "One subgroup must own one head");
    static_assert(ThreadMap::Stages == 1, "Use non-pipelined EVT epilogue");

    using Arguments = NormArgs;
    using Params = Arguments;
    struct SharedStorage {};
    Params const* p;
    CUTLASS_HOST_DEVICE VisitorRMSNormQuant() : p(nullptr) {}
    CUTLASS_HOST_DEVICE VisitorRMSNormQuant(Params const& params, SharedStorage const&)
        : p(&params) {}
    template<class ProblemShape>
    static constexpr Params to_underlying_arguments(ProblemShape const&, Arguments const& a, void*) {
        return a;
    }
    template<class ProblemShape>
    static size_t get_workspace_size(ProblemShape const&, Arguments const&) { return 0; }
    template<class ProblemShape>
    static bool can_implement(ProblemShape const&, Arguments const&) { return true; }

    template<class Coords, class ProblemShape>
    struct Callbacks : evt::EmptyCallbacks {
        Coords coords;
        ProblemShape shape;
        Params const* p;
        CUTLASS_DEVICE Callbacks(Coords c, ProblemShape s, Params const* params)
            : coords(c), shape(s), p(params) {}

        template<class EA, class EI, int F>
        CUTLASS_DEVICE auto visit(int step, int row_idx, int col_idx, int,
                                  cutlass::Array<EA,F> const&,
                                  cutlass::Array<EI,F> const& input) {
            static_assert(F == V, "Unexpected accumulator fragment size");
            // Same (vector, fragment column, fragment row, step) coordinate
            // organization as the CUTLASS SM80 VisitorAuxStore.
            auto coord = coords(0, col_idx, row_idx, step);
            int m = int(cute::get<0>(coord));
            int n = int(cute::get<1>(coord));
            int M = int(cute::get<0>(shape));
            int N = int(cute::get<1>(shape));
            bool valid = m < M && n < N;
            float values[F];
            float sum = 0.0f, amax = 0.0f;
            // input[j] = INT32 accumulator * per-column weight scale.
            // Invalid M-tail lanes still participate in every shuffle.
            #pragma unroll
            for (int j = 0; j < F; ++j) {
                float u = valid ? float(input[j]) : 0.0f;
                float g = valid ? p->gamma[(n+j) % H] : 0.0f;
                values[j] = u * g;
                sum = fmaf(u, u, sum);
                amax = fmaxf(amax, fabsf(values[j]));
            }
            // Two independent 16-lane groups per warp; no CTA barrier or
            // additional shared storage. All 32 lanes execute these shuffles.
            #pragma unroll
            for (int off = W/2; off > 0; off >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, off, W);
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, W));
            }
            if (valid) {
                float sx = p->sx[m];
                bool nonzero = amax > 0.f && sx != 0.f;
                float inv = nonzero ? copysignf(127.f / amax, sx) : 0.f;
                // Only one lane per head writes its scale.
                if (n % H == 0) {
                    float s = nonzero ?
                        (fabsf(sx) * (amax / 127.f)) *
                        rsqrtf(fmaf(sx*sx, sum / float(H), p->eps)) : 1.f;
                    p->scale[int64_t(m)*(N/H) + n/H] = s;
                }
                cutlass::AlignedArray<I8,F> out;
                #pragma unroll
                for (int j = 0; j < F; ++j) {
                    int q = __float2int_rn(values[j] * inv);
                    out[j] = static_cast<I8>(max(-127, min(127,q)));
                }
                // Eight consecutive INT8 values, aligned by construction.
                cutlass::arch::global_store<decltype(out), sizeof(out)>(
                    out, p->q + int64_t(m)*N + n, true);
            }
            return input; // root visitor; value is not consumed by another node
        }
    };
    template<class ProblemShape>
    CUTLASS_DEVICE auto get_callbacks(cutlass::gemm::GemmCoord tile, int tid,
                                      ProblemShape shape) {
        auto identity = make_identity_tensor(shape);
        auto coords = group_modes<3,6>(ThreadMap::partition(identity, tid, tile));
        return Callbacks<decltype(coords), ProblemShape>(coords, shape, p);
    }
};

// A tuned CUTLASS mainloop shared verbatim between BF16-output and fused paths.
// ElementC stays BF16 to preserve the existing accumulator-to-epilogue map.
// The custom visitor controls the *actual* output dtype and destination.
template<class Tile, class Warp, int Stages>
struct Config {
    static_assert(Tile::kN == H, "A CTA must span exactly one complete head");
    static_assert(Tile::kK == Warp::kK, "No warp K partitioning in this variant");
    using Map = evt::OutputTileThreadLayout<Tile,Warp,BF16,8,1>;
    using Accum = evt::VisitorAccFetch;
    using Row = evt::VisitorColBroadcast<Map,float,Stride<_1,_0,int32_t>>;
    using Col = evt::VisitorRowBroadcast<Map,float,Stride<_0,_1,int32_t>>;
    using Mul = evt::VisitorCompute<cutlass::multiplies,float,float,
                                     cutlass::FloatRoundStyle::round_to_nearest>;
    using RowScaled = evt::Sm80EVT<Mul,Accum,Row>;
    using BothScaled = evt::Sm80EVT<Mul,RowScaled,Col>;
    using Store = evt::VisitorAuxStore<Map,BF16,cutlass::FloatRoundStyle::round_to_nearest,
                                       Stride<int64_t,_1,int64_t>>;
    using BaselineEVT = evt::Sm80EVT<Store,BothScaled>;
    using ColScaled = evt::Sm80EVT<Mul,Accum,Col>;
    using FusedEVT = evt::Sm80EVT<VisitorRMSNormQuant<Map>,ColScaled>;
    template<class Visitor>
    using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        I8,cutlass::layout::RowMajor,cutlass::ComplexTransform::kNone,16,
        I8,cutlass::layout::ColumnMajor,cutlass::ComplexTransform::kNone,16,
        BF16,cutlass::layout::RowMajor,8,int32_t,float,
        cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,Tile,Warp,
        cutlass::gemm::GemmShape<16,8,32>,Visitor,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        Stages,cutlass::arch::OpMultiplyAddSaturate,1>::GemmKernel;
};

static void validate(torch::Tensor const& A, torch::Tensor const& B,
                     torch::Tensor const& sx, torch::Tensor const& sw) {
    TORCH_CHECK(A.is_cuda() && B.device()==A.device() && sx.device()==A.device() && sw.device()==A.device(),
                "All inputs must be on the same CUDA device");
    TORCH_CHECK(A.scalar_type()==torch::kInt8 && B.scalar_type()==torch::kInt8,"A/B must be INT8");
    TORCH_CHECK(sx.scalar_type()==torch::kFloat32 && sw.scalar_type()==torch::kFloat32,"scales must be FP32");
    TORCH_CHECK(A.dim()==2 && B.dim()==2 && A.size(1)==B.size(1),"A[M,K], B[N,K] required");
    TORCH_CHECK(A.size(0)>0 && B.size(0)>0 && A.size(1)>0,"empty GEMM");
    TORCH_CHECK(A.size(0)<=INT32_MAX && B.size(0)<=INT32_MAX && A.size(1)<=INT32_MAX,"dimension too large");
    TORCH_CHECK(B.size(0)%H==0 && A.size(1)%32==0,"N multiple of 128, K multiple of 32 required");
    TORCH_CHECK(sx.numel()==A.size(0) && sw.numel()==B.size(0),"invalid scale shapes");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous() && sx.is_contiguous() && sw.is_contiguous(),
                "Use contiguous tensors (prepare outside timing)");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(A.data_ptr())%16==0 &&
                reinterpret_cast<uintptr_t>(B.data_ptr())%16==0,"A/B need 16-byte alignment");
}
static void validate_gamma(torch::Tensor const& gamma, torch::Tensor const& A, double eps) {
    TORCH_CHECK(gamma.device()==A.device() && gamma.scalar_type()==torch::kFloat32 &&
                gamma.is_contiguous() && gamma.numel()==H,"gamma must be contiguous FP32[128] on input device");
    TORCH_CHECK(std::isfinite(eps) && eps>0 && float(eps)>0,"epsilon must be positive and finite");
}

template<class Kernel, class CallbackArgs>
void launch(torch::Tensor const& A, torch::Tensor const& B, CallbackArgs const& cb) {
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
    int M=A.size(0),N=B.size(0),K=A.size(1);
    typename Gemm::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm,
        {M,N,K},1,cb,A.data_ptr<I8>(),B.data_ptr<I8>(),nullptr,nullptr,
        int64_t(M)*K,int64_t(N)*K,0,0,A.stride(0),B.stride(0),0,0);
    Gemm op;
    auto stream=at::cuda::getCurrentCUDAStream(A.get_device());
    auto bytes=Gemm::get_workspace_size(args);
    auto workspace=torch::empty({static_cast<int64_t>(bytes)},A.options().dtype(torch::kUInt8));
    auto status=op.can_implement(args);
    TORCH_CHECK(status==cutlass::Status::kSuccess,"CUTLASS can_implement: ",int(status));
    status=op.initialize(args,bytes?workspace.data_ptr():nullptr,stream.stream());
    TORCH_CHECK(status==cutlass::Status::kSuccess,"CUTLASS initialize: ",int(status));
    status=op(stream.stream());
    TORCH_CHECK(status==cutlass::Status::kSuccess,"CUTLASS run: ",int(status));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

using C0=Config<cutlass::gemm::GemmShape<128, 128, 128>,cutlass::gemm::GemmShape<64, 64, 128>, 3>;
using C1=Config<cutlass::gemm::GemmShape<128, 128, 64>,cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using C2=Config<cutlass::gemm::GemmShape<256, 128, 64>,cutlass::gemm::GemmShape<64, 64, 64>, 3>;

template<class C>
void fused_impl(torch::Tensor const& A,torch::Tensor const& B,torch::Tensor const& sx,
                torch::Tensor const& sw,torch::Tensor const& gamma,torch::Tensor& Q,
                torch::Tensor& S,float eps) {
    int N=B.size(0);
    using E=typename C::FusedEVT;
    typename E::Arguments cb{
        {{},{sw.data_ptr<float>(),0.f,{_0{},_1{},N}},{}},
        {sx.data_ptr<float>(),gamma.data_ptr<float>(),Q.data_ptr<I8>(),S.data_ptr<float>(),eps}
    };
    launch<typename C::template Kernel<E>>(A,B,cb);
}

std::tuple<torch::Tensor,torch::Tensor> fused(torch::Tensor A,torch::Tensor B,torch::Tensor sx,
                  torch::Tensor sw,torch::Tensor gamma,double eps,int config) {
    validate(A,B,sx,sw);validate_gamma(gamma,A,eps);c10::cuda::CUDAGuard guard(A.device());
    auto Q=torch::empty({A.size(0),B.size(0)},A.options());
    auto S=torch::empty({A.size(0),B.size(0)/H},A.options().dtype(torch::kFloat32));
    switch(config) {
        case 0: fused_impl<C0>(A,B,sx,sw,gamma,Q,S,eps);break;
        case 1: fused_impl<C1>(A,B,sx,sw,gamma,Q,S,eps);break;
        case 2: fused_impl<C2>(A,B,sx,sw,gamma,Q,S,eps);break;
        default: fused_impl<C2>(A,B,sx,sw,gamma,Q,S,eps);break;
    }
    return {Q,S};
}
}