// TravAI OLMoE W4A16. No framework, device allocation or stream synchronization.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <type_traits>

namespace {
constexpr int H = 2048, D = 1024, K = 8, Group = 128;
constexpr int Warps = 4;
constexpr unsigned Full = 0xffffffffu;

template<class T> __device__ __forceinline__ T cast16(float x);
template<> __device__ __forceinline__ __half cast16(float x) {
    return __float2half_rn(x);
}
template<> __device__ __forceinline__ __nv_bfloat16 cast16(float x) {
    return __float2bfloat16_rn(x);
}
__device__ __forceinline__ float fp32(__half x) { return __half2float(x); }
__device__ __forceinline__ float fp32(__nv_bfloat16 x) { return __bfloat162float(x); }

template<class T> __device__ __forceinline__ float unpack16(unsigned bits);
template<> __device__ __forceinline__ float unpack16<__half>(unsigned bits) {
    return fp32(__ushort_as_half(static_cast<unsigned short>(bits)));
}
template<> __device__ __forceinline__ float unpack16<__nv_bfloat16>(unsigned bits) {
    return fp32(__ushort_as_bfloat16(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        x += __shfl_down_sync(Full, x, delta);
    return x;
}

// Bits 0..3 and 16..19 are columns i and i+4. In FP16 the bit pattern
// 0x6400 + nibble is exactly 1024 + nibble. Subtract 1032 for signed INT4.
template<class T>
__device__ __forceinline__ float2 weights(unsigned q, __half2 scale) {
    const unsigned u = (q & 0x000f000fu) | 0x64006400u;
    const __half2 raw = __halves2half2(__ushort_as_half(u), __ushort_as_half(u >> 16));
    const __half2 values = __hsub2_rn(raw, __float2half2_rn(1032.f));
    const float2 w = __half22float2(__hmul2(values, scale));
    // Match dequant_int4_batch: FP16 scaling before conversion to x.dtype.
    return make_float2(fp32(cast16<T>(w.x)), fp32(cast16<T>(w.y)));
}

// Each lane owns eight successive columns. A warp reads 128 packed bytes
// per row per iteration. Load each scale once, then broadcast to 16 lanes.
template<class T, int Width, bool GateUp>
__device__ __forceinline__ float2 dot(const T* x, const uint8_t* q, const __half* s) {
    constexpr int Groups = Width / Group;
    const int lane = threadIdx.x & 31;
    const __half zero = __float2half_rn(0.f);
    const __half a = lane < Groups ? s[lane] : zero;
    const __half b = GateUp && lane < Groups ? s[D * Groups + lane] : zero;
    float acc = 0.f, up = 0.f;
    #pragma unroll 2
    for (int i = 0; i < Width / 256; ++i) {
        const int j = i * 32 + lane;
        const uint4 v = reinterpret_cast<const uint4*>(x)[j];
        const unsigned qa = reinterpret_cast<const uint32_t*>(q)[j];
        const unsigned qb = GateUp ? reinterpret_cast<const uint32_t*>(q + D * Width / 2)[j] : 0;
        const int group = 2 * i + (lane >> 4);
        const __half2 sa = __half2half2(__shfl_sync(Full, a, group));
        const __half2 sb = GateUp ? __half2half2(__shfl_sync(Full, b, group)) : sa;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int shift = 16 * (p & 1);
            const float lo = unpack16<T>((p < 2 ? v.x : v.y) >> shift);
            const float hi = unpack16<T>((p < 2 ? v.z : v.w) >> shift);
            const float2 w = weights<T>(qa >> (4 * p), sa);
            acc = fmaf(hi, w.y, fmaf(lo, w.x, acc));
            if (GateUp) {
                const float2 u = weights<T>(qb >> (4 * p), sb);
                up = fmaf(hi, u.y, fmaf(lo, u.x, up));
            }
        }
    }
    return make_float2(warp_sum(acc), GateUp ? warp_sum(up) : 0.f);
}

template<class T>
__global__ void w4a16_gate_up_silu_kernel(
        const T* x, const int32_t* ids, const uint8_t* q, const __half* s,
        int64_t q_stride, int64_t s_stride, int slots, T* h) {
    const int pair = blockIdx.x / (D / Warps);
    const int row = (blockIdx.x % (D / Warps)) * Warps + threadIdx.x / 32;
    const int slot = ids[pair];
    if (static_cast<unsigned>(slot) >= static_cast<unsigned>(slots)) return;
    const float2 gu = dot<T, H, true>(
        x + int64_t(pair / K) * H, q + slot * q_stride + row * (H / 2),
        s + slot * s_stride + row * (H / Group));
    if ((threadIdx.x & 31) == 0) {
        const float g = fp32(cast16<T>(gu.x));
        const float u = fp32(cast16<T>(gu.y));
        const float silu = fp32(cast16<T>(g / (1.f + expf(-g))));
        h[int64_t(pair) * D + row] = cast16<T>(silu * u);
    }
}

// One CTA owns one output. Its eight warps produce eight ordered terms.
// Invalid slots poison the token with NaNs without touching unrelated memory.
template<class T>
__global__ void w4a16_down_combine_kernel(
        const T* h, const int32_t* ids, const float* router, const uint8_t* q,
        const __half* s, int64_t q_stride, int64_t s_stride, int slots, T* out) {
    __shared__ float terms[K];
    const int k = threadIdx.x / 32;
    const int row = blockIdx.x % H;
    const int pair = (blockIdx.x / H) * K + k;
    const int slot = ids[pair];
    float y = __int_as_float(0x7fc00000);
    if (static_cast<unsigned>(slot) < static_cast<unsigned>(slots)) {
        y = dot<T, D, false>(h + int64_t(pair) * D, q + slot * q_stride + row * (D / 2),
                            s + slot * s_stride + row * (D / Group)).x;
    }
    if ((threadIdx.x & 31) == 0)
        terms[k] = fp32(cast16<T>(fp32(cast16<T>(y)) * router[pair]));
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = terms[0];
        // fast_olmoe._combine rounds after EACH expert in sorted route order.
        #pragma unroll
        for (int i = 1; i < K; ++i) sum = fp32(cast16<T>(sum + terms[i]));
        out[blockIdx.x] = cast16<T>(sum);
    }
}
} // namespace

// C ABI for both native stages. All pointers are device pointers on the
// caller's stream. Strides are in elements (bytes for q, halves for scales).
// x/out [T,2048], scratch [T*8,1024] are 16-bit (bf16=1 or fp16=0).
// ids/router [T,8] are int32/float32 in the desired accumulation order.
// Matrix rows are dense, slots may be pitched. No ownership is transferred.
extern "C" cudaError_t travai_w4a16_moe_forward(
        const void* x, const int32_t* ids, const float* router,
        const uint8_t* gu_q, const void* gu_s, const uint8_t* dn_q, const void* dn_s,
        int64_t gu_q_stride, int64_t gu_s_stride, int64_t dn_q_stride, int64_t dn_s_stride,
        int tokens, int slots, int bf16, void* scratch, void* out, cudaStream_t stream) {
    if (tokens == 0) return cudaSuccess;
    if (tokens < 0 || tokens > INT32_MAX / H || slots <= 0 || (bf16 != 0 && bf16 != 1) ||
        !x || !ids || !router || !gu_q || !gu_s || !dn_q || !dn_s || !scratch || !out ||
        (uintptr_t(x) | uintptr_t(scratch)) % 16 ||
        (uintptr_t(gu_q) | uintptr_t(dn_q) | uintptr_t(ids) | uintptr_t(router) |
         gu_q_stride | dn_q_stride) % 4 ||
        (uintptr_t(gu_s) | uintptr_t(dn_s) | uintptr_t(out)) % 2 ||
        gu_q_stride < D * H || gu_s_stride < 2 * D * H / Group ||
        dn_q_stride < H * D / 2 || dn_s_stride < H * D / Group)
        return cudaErrorInvalidValue;

    auto launch = [&](auto* h) {
        using T = typename std::remove_pointer<decltype(h)>::type;
        w4a16_gate_up_silu_kernel<T><<<tokens * K * (D / Warps), 32 * Warps, 0, stream>>>(
            static_cast<const T*>(x), ids, gu_q, static_cast<const __half*>(gu_s),
            gu_q_stride, gu_s_stride, slots, h);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        w4a16_down_combine_kernel<T><<<tokens * H, 32 * K, 0, stream>>>(
            h, ids, router, dn_q, static_cast<const __half*>(dn_s),
            dn_q_stride, dn_s_stride, slots, static_cast<T*>(out));
        return cudaGetLastError();
    };
    return bf16 ? launch(static_cast<__nv_bfloat16*>(scratch))
                : launch(static_cast<__half*>(scratch));
}
