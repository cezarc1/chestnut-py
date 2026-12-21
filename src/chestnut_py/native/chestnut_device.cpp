// Copyright (c) 2026 chestnut-py contributors
// SPDX-License-Identifier: MIT

#include <ATen/autocast_mode.h>
#include <ATen/native/DispatchStub.h>
#include <ATen/native/transformers/attention.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <cstdint>
#include <mutex>

#include "allocator.hpp"
#include "aten_ops.hpp"
#include "context_bridge.hpp"
#include "copy_ops.hpp"
#include "generator.hpp"
#include "graph.hpp"
#include "guard_events.hpp"
#include "sdpa_autocast.hpp"

namespace at::detail {
C10_REGISTER_GUARD_IMPL(PrivateUse1, chestnut::native::ChestnutGuardImpl);
}

// DeviceTypeName(PrivateUse1) returns the renamed backend's upper-case name ("CHESTNUT"), so
// REGISTER_GRAPH_IMPL(PrivateUse1, ...) would never be found.
namespace at {
C10_REGISTER_CLASS(GraphImplRegistry, CHESTNUT, chestnut::native::ChestnutGraphImpl);
}

REGISTER_ALLOCATOR(at::kPrivateUse1, &chestnut::native::allocator());

namespace at::native {
REGISTER_PRIVATEUSE1_DISPATCH(_fused_sdp_choice_stub, &chestnut::native::chestnut_fused_sdp_choice);
}

// PyTorch 2.15 registers no AutocastPrivateUse1 kernels or fallback; mirror CUDA's public op lists
// inside at::autocast where the macros expect unqualified policy names.
namespace at::autocast {
TORCH_LIBRARY_IMPL(_, AutocastPrivateUse1, m) {
  m.fallback(torch::CppFunction::makeFallthrough());
}

TORCH_LIBRARY_IMPL(aten, AutocastPrivateUse1, m) {
#define CHESTNUT_AUTOCAST_LOWER(...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, lower_precision_fp)
#define CHESTNUT_AUTOCAST_FP32(...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, fp32)
#define CHESTNUT_AUTOCAST_FP32_OPT(...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, fp32_set_opt_dtype)
#define CHESTNUT_AUTOCAST_PROMOTE(...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, promote)
  AT_FORALL_LOWER_PRECISION_FP(CHESTNUT_AUTOCAST_LOWER)
  AT_FORALL_FP32(CHESTNUT_AUTOCAST_FP32)
  AT_FORALL_FP32_SET_OPT_DTYPE(CHESTNUT_AUTOCAST_FP32_OPT)
  AT_FORALL_DIFFERENT_REDISPATCH_SIGNATURE(KERNEL_DIFFERENT_REDISPATCH_SIGNATURE_PRIVATEUSEONE)
  AT_FORALL_PROMOTE(CHESTNUT_AUTOCAST_PROMOTE)
  KERNEL_PRIVATEUSEONE(linalg_matrix_sqrth, fp32)
  m.impl("binary_cross_entropy", TORCH_FN(chestnut_binary_cross_entropy_banned));
#undef CHESTNUT_AUTOCAST_LOWER
#undef CHESTNUT_AUTOCAST_FP32
#undef CHESTNUT_AUTOCAST_FP32_OPT
#undef CHESTNUT_AUTOCAST_PROMOTE
}
}  // namespace at::autocast

// CompositeImplicitAutograd ops (conv2d, max_pool2d, adaptive_avg_pool2d, batch_norm) are
// deliberately not registered: a backend kernel would replace their autograd decomposition.
TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  using namespace chestnut::native;
  m.impl("empty.memory_format", TORCH_FN(empty_memory_format));
  m.impl("rand", TORCH_FN(random_uniform_default));
  m.impl("rand.generator", TORCH_FN(random_uniform));
  m.impl("randn", TORCH_FN(random_normal_default));
  m.impl("randn.generator", TORCH_FN(random_normal));
  m.impl("empty_strided", TORCH_FN(empty_strided));
  m.impl("copy_", TORCH_FN(copy_));
  m.impl("mm", TORCH_FN(mm));
  m.impl("addmm", TORCH_FN(addmm));
  m.impl("_fused_sdp_choice", TORCH_FN(chestnut_fused_sdp_choice));
  m.impl("convolution", TORCH_FN(convolution));
  m.impl("max_pool2d_with_indices", TORCH_FN(max_pool2d_with_indices));
  m.impl("mean.dim", TORCH_FN(mean_dim));
  m.impl("native_batch_norm", TORCH_FN(native_batch_norm));
  m.impl("native_batch_norm_backward", TORCH_FN(native_batch_norm_backward));
  m.impl("convolution_backward", TORCH_FN(convolution_backward));
  m.impl("max_pool2d_with_indices_backward", TORCH_FN(max_pool2d_with_indices_backward));
  m.impl("_adaptive_avg_pool2d", TORCH_FN(adaptive_avg_pool2d));
  m.impl("div.Scalar", TORCH_FN(div_scalar));
  m.impl("add.Tensor", TORCH_FN(add_tensor));
  m.impl("add.Scalar", TORCH_FN(add_scalar));
  m.impl("mul.Tensor", TORCH_FN(mul_tensor));
  m.impl("mul.Scalar", TORCH_FN(mul_scalar));
  m.impl("sub.Tensor", TORCH_FN(sub_tensor));
  m.impl("sub.Scalar", TORCH_FN(sub_scalar));
  m.impl("neg", TORCH_FN(neg));
  m.impl("relu", TORCH_FN(relu));
  m.impl("threshold_backward", TORCH_FN(threshold_backward));
  m.impl("sum", TORCH_FN(sum_all));
  m.impl("sum.dim_IntList", TORCH_FN(sum_dim));
  m.impl("mse_loss", TORCH_FN(mse_loss));
  m.impl("mse_loss_backward", TORCH_FN(mse_loss_backward));
  m.impl("add_.Tensor", TORCH_FN(add_tensor_));
  m.impl("add_.Scalar", TORCH_FN(add_scalar_));
  m.impl("mul_.Tensor", TORCH_FN(mul_tensor_));
  m.impl("mul_.Scalar", TORCH_FN(mul_scalar_));
  m.impl("sub_.Tensor", TORCH_FN(sub_tensor_));
  m.impl("sub_.Scalar", TORCH_FN(sub_scalar_));
  m.impl("neg_", TORCH_FN(neg_));
  m.impl("relu_", TORCH_FN(relu_));
  m.impl("fill_.Scalar", TORCH_FN(fill_scalar));
  m.impl("zero_", TORCH_FN(zero_));
  m.impl("t", TORCH_FN(t));
  m.impl("detach", TORCH_FN(detach));
  m.impl("ones_like", TORCH_FN(ones_like));
  m.impl("view", TORCH_FN(view));
  m.impl("as_strided", TORCH_FN(as_strided));
  m.impl("set_.source_Storage", TORCH_FN(set_source_storage));
  m.impl("set_.source_Storage_storage_offset", TORCH_FN(set_source_storage_offset));
}

namespace {
int register_hooks() {
  at::RegisterPrivateUse1HooksInterface(new chestnut::native::ChestnutHooks());
  return 0;
}

const int hooks_registered = register_hooks();
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using namespace chestnut::native;
  m.def("set_context", &set_context);
  m.def("clear_context", &clear_context);
  m.def("tensor_context", [](const at::Tensor& tensor) { return allocation_for(tensor).context; });
  m.def("is_available", &has_context);
  m.def("has_current_process_context", &has_current_process_context);
  m.def("device_count", []() { return has_context() ? 1 : 0; });
  m.def("current_device", []() { return 0; });
  m.def("set_device", &set_device);
  m.def("synchronize", &synchronize_context);
  m.def("manual_seed_all", [](const py::object& seed) {
    const uint64_t unpacked_seed = unpack_seed(seed);
    auto& generator = default_generator();
    std::lock_guard<std::mutex> lock(generator.mutex());
    generator.set_current_seed(unpacked_seed);
  });
  m.def("get_rng_state", []() {
    auto& generator = default_generator();
    std::lock_guard<std::mutex> lock(generator.mutex());
    return generator.get_state();
  });
  m.def("set_rng_state", [](const at::Tensor& state) {
    auto& generator = default_generator();
    std::lock_guard<std::mutex> lock(generator.mutex());
    generator.set_state(state);
  });
  m.def("reserve_rng_state", [](uint64_t count) {
    auto& generator = default_generator();
    std::lock_guard<std::mutex> lock(generator.mutex());
    auto* impl = at::check_generator<ChestnutGeneratorImpl>(generator);
    return impl->reserve_state(count);
  });
}
