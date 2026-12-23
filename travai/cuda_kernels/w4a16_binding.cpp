#include <torch/csrc/utils/pybind.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

extern "C" cudaError_t travai_w4a16_moe_forward(
    const void* x, const int32_t* ids, const float* router,
    const uint8_t* gu_q, const void* gu_s, const uint8_t* dn_q, const void* dn_s,
    int64_t gu_q_stride, int64_t gu_s_stride, int64_t dn_q_stride, int64_t dn_s_stride,
    int tokens, int slots, int bf16, void* scratch, void* out, cudaStream_t stream);

namespace {
using at::Tensor;
constexpr int H = 2048, D = 1024, K = 8;

Tensor forward(const Tensor& x, const Tensor& slot_ids, const Tensor& router_weights,
               const Tensor& gu_q, const Tensor& gu_s, const Tensor& dn_q, const Tensor& dn_s) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == H &&
                (x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16),
                "Expected CUDA FP16 or BF16 x [T, 2048]");
    const auto tokens = x.size(0);
    TORCH_CHECK(tokens <= INT32_MAX / H, "Too many tokens for the CUDA launch grid");
    const c10::cuda::CUDAGuard guard(x.device());
    auto check_routes = [&](const Tensor& t, const char* name) {
        TORCH_CHECK(t.device() == x.device() && t.layout() == at::kStrided &&
                    ((t.dim() == 1 && t.size(0) == tokens * K) ||
                     (t.dim() == 2 && t.size(0) == tokens && t.size(1) == K)),
                    name, " must have shape [T,8] or [T*8] on x.device");
    };
    check_routes(slot_ids, "slot_ids");
    check_routes(router_weights, "router_weights");
    TORCH_CHECK(slot_ids.scalar_type() == at::kInt || slot_ids.scalar_type() == at::kLong,
                "slot_ids must be int32 or int64");
    TORCH_CHECK(router_weights.scalar_type() == at::kFloat ||
                router_weights.scalar_type() == x.scalar_type(),
                "router_weights must be float32 or match x.dtype");
    TORCH_CHECK(gu_q.dim() == 3 && gu_q.size(0) > 0 && gu_q.size(0) <= INT32_MAX,
                "Expected a nonempty expert pool");
    const auto slots = gu_q.size(0);
    auto check_pool = [&](const Tensor& p, at::ScalarType dtype, int width, const char* name) {
        TORCH_CHECK(p.device() == x.device() && p.scalar_type() == dtype &&
                    p.layout() == at::kStrided && p.dim() == 3 && p.size(0) == slots &&
                    p.size(1) == H && p.size(2) == width && p.stride(2) == 1 &&
                    p.stride(1) == width && p.stride(0) >= H * width,
                    name, " must be ", dtype, " [", slots, ",2048,", width,
                    "] with dense matrices on x.device");
        if (dtype == at::kByte) {
            TORCH_CHECK(p.stride(0) % 4 == 0 && uintptr_t(p.data_ptr()) % 4 == 0,
                        name, " must be 4-byte aligned");
        }
    };
    check_pool(gu_q, at::kByte, H / 2, "pool_gu_q");
    check_pool(gu_s, at::kHalf, H / 128, "pool_gu_s");
    check_pool(dn_q, at::kByte, D / 2, "pool_dn_q");
    check_pool(dn_s, at::kHalf, D / 128, "pool_dn_s");

    auto input = x.contiguous();
    if (uintptr_t(input.data_ptr()) % 16) input = input.clone();
    const auto ids = slot_ids.to(at::kInt).contiguous();
    const auto router = router_weights.to(at::kFloat).contiguous();
    auto h = at::empty({tokens * K, D}, x.options());
    auto out = at::empty({tokens, H}, x.options());
    C10_CUDA_CHECK(travai_w4a16_moe_forward(
        input.data_ptr(), ids.data_ptr<int32_t>(), router.data_ptr<float>(),
        gu_q.data_ptr<uint8_t>(), gu_s.data_ptr(), dn_q.data_ptr<uint8_t>(), dn_s.data_ptr(),
        gu_q.stride(0), gu_s.stride(0), dn_q.stride(0), dn_s.stride(0),
        static_cast<int>(tokens), static_cast<int>(slots), x.scalar_type() == at::kBFloat16,
        h.data_ptr(), out.data_ptr(), c10::cuda::getCurrentCUDAStream(x.get_device()).stream()));
    return out;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward, "TravAI group-128 W4A16 MoE inference");
}
