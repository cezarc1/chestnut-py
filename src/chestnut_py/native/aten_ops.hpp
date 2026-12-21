// Copyright (c) 2026 chestnut-py contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <ATen/MemoryOverlap.h>
#include <c10/core/DefaultDtype.h>
#include <c10/core/Layout.h>
#include <c10/core/MemoryFormat.h>
#include <c10/core/Scalar.h>
#include <c10/core/ScalarType.h>
#include <torch/extension.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "allocator.hpp"
#include "context_bridge.hpp"
#include "copy_ops.hpp"
#include "generator.hpp"

namespace chestnut::native {

inline bool fast_elementwise(const at::Tensor& tensor, bool allow_fp16) {
  constexpr int64_t kMaxElementCount = 0xFFFFFFC0LL;
  return tensor.device().type() == kDeviceType && tensor.layout() == c10::kStrided &&
         (tensor.scalar_type() == c10::kFloat ||
          (allow_fp16 && tensor.scalar_type() == c10::kHalf)) &&
         tensor.is_contiguous() && tensor.numel() <= kMaxElementCount;
}

inline bool fast_binary(const at::Tensor& self, const at::Tensor& other, bool allow_fp16) {
  return fast_elementwise(self, allow_fp16) && fast_elementwise(other, allow_fp16) &&
         self.scalar_type() == other.scalar_type() && self.sizes() == other.sizes();
}

inline void check_elementwise_tensor(const at::Tensor& tensor, const char* operation,
                                     bool allow_fp16 = false) {
  check_device(tensor.device());
  TORCH_CHECK(tensor.layout() == c10::kStrided &&
                  (tensor.scalar_type() == c10::kFloat ||
                   (allow_fp16 && tensor.scalar_type() == c10::kHalf)) &&
                  tensor.is_contiguous(),
              "Chestnut ", operation, " supports only contiguous tensors of the documented dtype");
}

inline void check_elementwise_count(const at::Tensor& tensor) {
  constexpr int64_t kMaxElementCount = 0xFFFFFFC0LL;
  TORCH_CHECK(tensor.numel() <= kMaxElementCount,
              "Chestnut elementwise operations support at most ", kMaxElementCount, " elements");
}

inline at::Tensor random_tensor(const char* operation_name, bool normal, c10::IntArrayRef size,
                                std::optional<at::Generator> generator,
                                std::optional<c10::ScalarType> dtype,
                                std::optional<c10::Layout> layout,
                                std::optional<c10::Device> device, std::optional<bool> pin_memory) {
  const c10::ScalarType output_dtype =
      dtype.value_or(c10::typeMetaToScalarType(c10::get_default_dtype()));
  TORCH_CHECK(output_dtype == c10::kFloat, "Chestnut ", operation_name, " supports only float32");
  at::Tensor output = empty_memory_format(size, output_dtype, layout, device, pin_memory,
                                          c10::MemoryFormat::Contiguous);
  auto* generator_impl = generator.has_value() && generator->defined()
                             ? at::check_generator<ChestnutGeneratorImpl>(generator)
                             : default_generator().get<ChestnutGeneratorImpl>();
  if (output.numel() == 0) {
    return output;
  }
  check_elementwise_count(output);

  py::gil_scoped_acquire gil;
  py::object context = allocation_for(output).context;
  TORCH_CHECK(context.is(current_context()), "Chestnut ", operation_name,
              " output must belong to the current memory context");
  generator_impl->dispatch_random(
      context, runtime_operation(normal ? "RANDOM_NORMAL" : "RANDOM_UNIFORM"),
      reinterpret_cast<uintptr_t>(output.data_ptr()), output.numel(), normal ? 2 : 1);
  return output;
}

inline at::Tensor random_uniform(c10::IntArrayRef size, std::optional<at::Generator> generator,
                                 std::optional<c10::ScalarType> dtype,
                                 std::optional<c10::Layout> layout,
                                 std::optional<c10::Device> device,
                                 std::optional<bool> pin_memory) {
  return random_tensor("rand", false, size, std::move(generator), dtype, layout, device,
                       pin_memory);
}

inline at::Tensor random_uniform_default(c10::IntArrayRef size,
                                         std::optional<c10::ScalarType> dtype,
                                         std::optional<c10::Layout> layout,
                                         std::optional<c10::Device> device,
                                         std::optional<bool> pin_memory) {
  return random_uniform(size, std::nullopt, dtype, layout, device, pin_memory);
}

inline at::Tensor random_normal(c10::IntArrayRef size, std::optional<at::Generator> generator,
                                std::optional<c10::ScalarType> dtype,
                                std::optional<c10::Layout> layout,
                                std::optional<c10::Device> device, std::optional<bool> pin_memory) {
  return random_tensor("randn", true, size, std::move(generator), dtype, layout, device,
                       pin_memory);
}

inline at::Tensor random_normal_default(c10::IntArrayRef size, std::optional<c10::ScalarType> dtype,
                                        std::optional<c10::Layout> layout,
                                        std::optional<c10::Device> device,
                                        std::optional<bool> pin_memory) {
  return random_normal(size, std::nullopt, dtype, layout, device, pin_memory);
}

inline void run_elementwise(const char* operation, const char* operation_member,
                            const at::Tensor& input_a, const at::Tensor* input_b,
                            at::Tensor& output, float alpha = 1.0F) {
  at::assert_no_internal_overlap(output);
  at::assert_no_partial_overlap(output, input_a);
  if (input_b != nullptr) {
    at::assert_no_partial_overlap(output, *input_b);
  }
  if (input_a.numel() == 0) {
    return;
  }

  py::gil_scoped_acquire gil;
  if (input_b != nullptr) {
    shared_context(operation, "inputs", {&input_a, input_b});
  }
  py::object context = shared_context(operation, "input and output", {&input_a, &output});
  py::object input_b_address = py::none();
  if (input_b != nullptr) {
    input_b_address = device_va(*input_b);
  }
  context.attr("run_amd_elementwise")(runtime_operation(operation_member), device_va(input_a),
                                      input_b_address, device_va(output), py::int_(input_a.numel()),
                                      py::float_(alpha), runtime_dtype(input_a));
}

inline void check_matmul_tensor(const at::Tensor& tensor) {
  check_device(tensor.device());
  TORCH_CHECK(
      tensor.layout() == c10::kStrided && tensor.scalar_type() == c10::kFloat && tensor.dim() == 2,
      "Chestnut mm supports only dense 2D float32 tensors");
  TORCH_CHECK(tensor.stride(0) >= 0 && tensor.stride(1) >= 0,
              "Chestnut mm requires non-negative input strides");
}

inline bool is_wmma_dtype(const at::Tensor& tensor) {
  return tensor.scalar_type() == c10::kHalf || tensor.scalar_type() == c10::kBFloat16;
}

inline void run_fp32_matmul_2d(const char* operation, const at::Tensor& mat1,
                               const at::Tensor& mat2, const at::Tensor* bias, at::Tensor& output) {
  const int64_t m = mat1.size(0);
  const int64_t k = mat1.size(1);
  const int64_t n = mat2.size(1);
  py::gil_scoped_acquire gil;
  py::object context = bias == nullptr
                           ? shared_context(operation, "tensors", {&mat1, &mat2, &output})
                           : shared_context(operation, "tensors", {&mat1, &mat2, bias, &output});
  py::tuple sizes = py::make_tuple(1, m, n, k);
  py::tuple a = py::make_tuple(device_va(mat1), py::make_tuple(0, mat1.stride(0), mat1.stride(1)));
  py::tuple b = py::make_tuple(device_va(mat2), py::make_tuple(0, mat2.stride(0), mat2.stride(1)));
  py::tuple c = py::make_tuple(device_va(output), py::make_tuple(m * n, n, 1));
  py::object bias_va = bias == nullptr ? py::int_(0) : py::object(device_va(*bias));
  py::int_ bias_stride(bias == nullptr ? 1 : bias->stride(0));
  context.attr("run_amd_fp32_matmul")(sizes, a, b, c, py::arg("bias_va") = bias_va,
                                      py::arg("bias_stride") = bias_stride);
}

inline at::Tensor mm(const at::Tensor& self, const at::Tensor& other) {
  if (is_wmma_dtype(self) || is_wmma_dtype(other)) {
    check_device(self.device());
    check_device(other.device());
    return generic_tensor("wmma_matmul", self, other);
  }
  check_matmul_tensor(self);
  check_matmul_tensor(other);
  const int64_t m = self.size(0);
  const int64_t k = self.size(1);
  TORCH_CHECK(other.size(0) == k, "Chestnut mm inner dimensions must match");
  const int64_t n = other.size(1);
  TORCH_CHECK(m > 0 && k > 0 && n > 0, "Chestnut mm does not support empty dimensions");
  at::Tensor output = at::empty({m, n}, self.options());
  run_fp32_matmul_2d("mm", self, other, nullptr, output);
  return output;
}

inline at::Tensor addmm(const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
                        const c10::Scalar& beta, const c10::Scalar& alpha) {
  TORCH_CHECK(beta.equal(1) && alpha.equal(1), "Chestnut addmm supports only beta=1 and alpha=1");
  if (is_wmma_dtype(mat1) || is_wmma_dtype(mat2)) {
    check_device(self.device());
    check_device(mat1.device());
    check_device(mat2.device());
    return generic_tensor("wmma_addmm", self, mat1, mat2);
  }
  check_device(self.device());
  TORCH_CHECK(self.layout() == c10::kStrided && self.scalar_type() == c10::kFloat,
              "Chestnut addmm supports only float32 bias tensors");
  check_matmul_tensor(mat1);
  check_matmul_tensor(mat2);
  const int64_t m = mat1.size(0);
  const int64_t k = mat1.size(1);
  TORCH_CHECK(mat2.size(0) == k, "Chestnut mm inner dimensions must match");
  const int64_t n = mat2.size(1);
  TORCH_CHECK(m > 0 && k > 0 && n > 0, "Chestnut mm does not support empty dimensions");
  TORCH_CHECK(self.dim() == 1 && self.size(0) == n && self.stride(0) >= 0,
              "Chestnut addmm requires a 1D non-negative-stride bias matching the output columns");
  at::Tensor output = at::empty({m, n}, mat1.options());
  run_fp32_matmul_2d("addmm", mat1, mat2, &self, output);
  return output;
}

inline std::pair<int64_t, int64_t> spatial_pair(c10::IntArrayRef values, const char* name,
                                                bool allow_zero) {
  TORCH_CHECK(values.size() == 1 || values.size() == 2, "Chestnut ", name,
              " must have 1 or 2 values");
  const int64_t first = values[0];
  const int64_t second = values.size() == 2 ? values[1] : first;
  TORCH_CHECK((allow_zero ? first >= 0 && second >= 0 : first > 0 && second > 0), "Chestnut ", name,
              " values are out of range");
  return {first, second};
}

inline void check_conv_tensor(const at::Tensor& tensor) {
  check_device(tensor.device());
  TORCH_CHECK(tensor.layout() == c10::kStrided && tensor.scalar_type() == c10::kFloat &&
                  tensor.dim() == 4 && tensor.is_contiguous(),
              "Chestnut conv2d supports only contiguous 4D float32 tensors");
}

inline void run_spec_operation(const char* operation, const char* operation_member,
                               const at::Tensor& input_a, const at::Tensor* input_b,
                               const at::Tensor& output, const py::object& spec,
                               float alpha = 1.0F) {
  py::object context = input_b == nullptr
                           ? shared_context(operation, "tensors", {&input_a, &output})
                           : shared_context(operation, "tensors", {&input_a, input_b, &output});
  py::object input_b_address = input_b == nullptr ? py::none() : py::object(device_va(*input_b));
  context.attr("run_amd_spec_operation")(runtime_operation(operation_member), device_va(input_a),
                                         input_b_address, device_va(output), spec,
                                         py::float_(alpha));
}

inline bool is_unit_pair(c10::IntArrayRef values) {
  return (values.size() == 1 && values[0] == 1) ||
         (values.size() == 2 && values[0] == 1 && values[1] == 1);
}

inline at::Tensor convolution(const at::Tensor& input, const at::Tensor& weight,
                              const std::optional<at::Tensor>& bias, c10::IntArrayRef stride,
                              c10::IntArrayRef padding, c10::IntArrayRef dilation, bool transposed,
                              c10::IntArrayRef output_padding, int64_t groups) {
  TORCH_CHECK(!transposed, "Chestnut convolution does not support transposed output");
  for (const int64_t pad : output_padding) {
    TORCH_CHECK(pad == 0, "Chestnut convolution supports only zero output_padding");
  }
  check_device(input.device());
  check_device(weight.device());
  if (bias.has_value() && bias->defined()) {
    check_device(bias->device());
  }
  return coverage_tensor("convolution", input, weight, bias, stride, padding, dilation, transposed,
                         output_padding, groups);
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> convolution_backward(
    const at::Tensor& grad_output, const at::Tensor& input, const at::Tensor& weight,
    at::OptionalIntArrayRef bias_sizes, c10::IntArrayRef stride, c10::IntArrayRef padding,
    c10::IntArrayRef dilation, bool transposed, c10::IntArrayRef output_padding, int64_t groups,
    std::array<bool, 3> output_mask) {
  TORCH_CHECK(!transposed, "Chestnut convolution_backward does not support transposed output");
  for (const int64_t pad : output_padding) {
    TORCH_CHECK(pad == 0, "Chestnut convolution_backward supports only zero output_padding");
  }
  check_device(grad_output.device());
  check_device(input.device());
  check_device(weight.device());
  py::gil_scoped_acquire gil;
  py::tuple result =
      call_coverage("convolution_backward", grad_output, input, weight, bias_sizes, stride, padding,
                    dilation, transposed, output_padding, groups, output_mask);
  auto unpack = [&](size_t idx) {
    return result[idx].is_none() ? at::Tensor() : result[idx].cast<at::Tensor>();
  };
  return {unpack(0), unpack(1), unpack(2)};
}

struct MaxPoolGeometry {
  int64_t kernel_h;
  int64_t kernel_w;
  int64_t stride_h;
  int64_t stride_w;
  int64_t pad_h;
  int64_t pad_w;
  int64_t output_h;
  int64_t output_w;
};

inline MaxPoolGeometry max_pool_geometry(const at::Tensor& self, c10::IntArrayRef kernel_size,
                                         c10::IntArrayRef stride, c10::IntArrayRef padding,
                                         c10::IntArrayRef dilation, bool ceil_mode) {
  check_conv_tensor(self);
  const auto [kernel_h, kernel_w] = spatial_pair(kernel_size, "kernel_size", false);
  const auto [stride_h, stride_w] =
      stride.empty() ? std::make_pair(kernel_h, kernel_w) : spatial_pair(stride, "stride", false);
  const auto [pad_h, pad_w] = spatial_pair(padding, "padding", true);
  const auto [dilation_h, dilation_w] = spatial_pair(dilation, "dilation", false);
  TORCH_CHECK(dilation_h == 1 && dilation_w == 1, "Chestnut max_pool2d supports only dilation=1");
  TORCH_CHECK(!ceil_mode, "Chestnut max_pool2d does not support ceil_mode=True");
  TORCH_CHECK(pad_h <= kernel_h / 2 && pad_w <= kernel_w / 2,
              "Chestnut max_pool2d pad should be at most half of kernel size");
  const int64_t padded_h = self.size(2) + 2 * pad_h;
  const int64_t padded_w = self.size(3) + 2 * pad_w;
  TORCH_CHECK(padded_h >= kernel_h && padded_w >= kernel_w,
              "Chestnut max_pool2d kernel exceeds the padded input");
  const int64_t output_h = (padded_h - kernel_h) / stride_h + 1;
  const int64_t output_w = (padded_w - kernel_w) / stride_w + 1;
  return {kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, output_h, output_w};
}

inline py::object max_pool_spec(const at::Tensor& self, const MaxPoolGeometry& geometry) {
  return runtime_attr("AmdConvSpec")(
      self.size(0), self.size(1), self.size(1), self.size(2), self.size(3), geometry.kernel_h,
      geometry.kernel_w, geometry.stride_h, geometry.stride_w, geometry.pad_h, geometry.pad_w);
}

inline std::tuple<at::Tensor, at::Tensor> max_pool2d_with_indices(
    const at::Tensor& self, c10::IntArrayRef kernel_size, c10::IntArrayRef stride,
    c10::IntArrayRef padding, c10::IntArrayRef dilation, bool ceil_mode) {
  const MaxPoolGeometry geometry =
      max_pool_geometry(self, kernel_size, stride, padding, dilation, ceil_mode);
  const std::vector<int64_t> output_sizes = {self.size(0), self.size(1), geometry.output_h,
                                             geometry.output_w};
  at::Tensor output = at::empty(output_sizes, self.options());
  at::Tensor indices = at::empty(output_sizes, self.options().dtype(at::kLong));

  py::gil_scoped_acquire gil;
  py::object context = shared_context("max_pool2d", "outputs", {&self, &output, &indices});
  context.attr("run_amd_max_pool_with_indices")(device_va(self), device_va(output),
                                                device_va(indices), max_pool_spec(self, geometry));
  return {output, indices};
}

inline at::Tensor max_pool2d_with_indices_backward(
    const at::Tensor& grad_output, const at::Tensor& self, c10::IntArrayRef kernel_size,
    c10::IntArrayRef stride, c10::IntArrayRef padding, c10::IntArrayRef dilation, bool ceil_mode,
    const at::Tensor& indices) {
  const MaxPoolGeometry geometry =
      max_pool_geometry(self, kernel_size, stride, padding, dilation, ceil_mode);
  check_conv_tensor(grad_output);
  const std::vector<int64_t> output_sizes = {self.size(0), self.size(1), geometry.output_h,
                                             geometry.output_w};
  TORCH_CHECK(grad_output.sizes() == output_sizes && indices.sizes() == output_sizes,
              "Chestnut max_pool2d backward gradient and indices must match the pooled shape");
  check_device(indices.device());
  TORCH_CHECK(indices.scalar_type() == at::kLong && indices.is_contiguous(),
              "Chestnut max_pool2d backward requires contiguous int64 indices");
  at::Tensor grad_input = at::empty(self.sizes(), self.options());

  py::gil_scoped_acquire gil;
  run_spec_operation("max_pool2d_with_indices_backward", "MAX_POOL_BACKWARD", grad_output, &indices,
                     grad_input, max_pool_spec(self, geometry));
  return grad_input;
}

inline at::Tensor generic_reduction(const char* function, const at::Tensor& self,
                                    at::OptionalIntArrayRef dim, bool keepdim,
                                    std::optional<c10::ScalarType> dtype) {
  at::Tensor output = generic_tensor(function, self, dim, keepdim, dtype);
  return dtype.has_value() && *dtype != output.scalar_type() ? output.to(*dtype) : output;
}

inline at::Tensor adaptive_avg_pool2d(const at::Tensor& self, c10::IntArrayRef output_size) {
  check_device(self.device());
  const bool fast_global = self.layout() == c10::kStrided && self.scalar_type() == c10::kFloat &&
                           self.dim() == 4 && self.is_contiguous() && is_unit_pair(output_size);
  if (!fast_global) {
    return coverage_tensor("adaptive_avg_pool2d", self, output_size);
  }
  const std::array<int64_t, 2> spatial_dims{2, 3};
  return generic_reduction("mean_dims", self, spatial_dims, true, std::nullopt);
}

inline at::Tensor mean_dim(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim,
                           std::optional<c10::ScalarType> dtype) {
  return generic_reduction("mean_dims", self, dim, keepdim, dtype);
}

inline void check_channel_vector(const std::optional<at::Tensor>& tensor, int64_t channels,
                                 const char* name) {
  TORCH_CHECK(tensor.has_value() && tensor->defined(), "Chestnut batch_norm requires ", name);
  check_device(tensor->device());
  TORCH_CHECK(tensor->scalar_type() == c10::kFloat && tensor->dim() == 1 &&
                  tensor->size(0) == channels && tensor->is_contiguous(),
              "Chestnut batch_norm ", name, " must be a contiguous float32 channel vector");
}

inline bool is_wrapped_cpu_scalar(const at::Tensor& tensor) {
  return tensor.device().is_cpu() && tensor.dim() == 0;
}

inline at::Tensor& fill_scalar(at::Tensor& self, const c10::Scalar& value) {
  return generic_inplace(self, "fill_", value);
}

inline at::Tensor add_scalar(const at::Tensor& self, const c10::Scalar& other,
                             const c10::Scalar& alpha) {
  return generic_tensor("add", self, other, alpha);
}

inline at::Tensor& add_scalar_(at::Tensor& self, const c10::Scalar& other,
                               const c10::Scalar& alpha) {
  return generic_inplace(self, "add_", other, alpha);
}

inline at::Tensor mul_scalar(const at::Tensor& self, const c10::Scalar& other) {
  return generic_tensor("mul", self, other);
}

inline at::Tensor& mul_scalar_(at::Tensor& self, const c10::Scalar& other) {
  return generic_inplace(self, "mul_", other);
}

inline at::Tensor sub_scalar(const at::Tensor& self, const c10::Scalar& other,
                             const c10::Scalar& alpha) {
  return generic_tensor("sub", self, other, alpha);
}

inline at::Tensor& sub_scalar_(at::Tensor& self, const c10::Scalar& other,
                               const c10::Scalar& alpha) {
  return generic_inplace(self, "sub_", other, alpha);
}

inline at::Tensor add_tensor(const at::Tensor& self, const at::Tensor& other,
                             const c10::Scalar& alpha) {
  if (is_wrapped_cpu_scalar(other)) {
    return add_scalar(self, other.item(), alpha);
  }
  if (!fast_binary(self, other, true)) {
    return generic_tensor("add", self, other, alpha);
  }
  at::Tensor output = at::empty(self.sizes(), self.options());
  run_elementwise("add", "ADD", self, &other, output, alpha.toFloat());
  return output;
}

inline at::Tensor& add_tensor_(at::Tensor& self, const at::Tensor& other,
                               const c10::Scalar& alpha) {
  if (is_wrapped_cpu_scalar(other)) {
    return add_scalar_(self, other.item(), alpha);
  }
  if (!fast_binary(self, other, true)) {
    return generic_inplace(self, "add_", other, alpha);
  }
  run_elementwise("add_", "ADD", self, &other, self, alpha.toFloat());
  return self;
}

inline at::Tensor mul_tensor(const at::Tensor& self, const at::Tensor& other) {
  if (is_wrapped_cpu_scalar(other)) {
    return mul_scalar(self, other.item());
  }
  if (!fast_binary(self, other, true)) {
    return generic_tensor("mul", self, other);
  }
  at::Tensor output = at::empty(self.sizes(), self.options());
  run_elementwise("mul", "MUL", self, &other, output);
  return output;
}

inline at::Tensor& mul_tensor_(at::Tensor& self, const at::Tensor& other) {
  if (is_wrapped_cpu_scalar(other)) {
    return mul_scalar_(self, other.item());
  }
  if (!fast_binary(self, other, true)) {
    return generic_inplace(self, "mul_", other);
  }
  run_elementwise("mul_", "MUL", self, &other, self);
  return self;
}

inline at::Tensor sub_tensor(const at::Tensor& self, const at::Tensor& other,
                             const c10::Scalar& alpha) {
  if (is_wrapped_cpu_scalar(other)) {
    return sub_scalar(self, other.item(), alpha);
  }
  if (!fast_binary(self, other, false)) {
    return generic_tensor("sub", self, other, alpha);
  }
  at::Tensor output = at::empty(self.sizes(), self.options());
  run_elementwise("sub", "ADD", self, &other, output, -alpha.toFloat());
  return output;
}

inline at::Tensor& sub_tensor_(at::Tensor& self, const at::Tensor& other,
                               const c10::Scalar& alpha) {
  if (is_wrapped_cpu_scalar(other)) {
    return sub_scalar_(self, other.item(), alpha);
  }
  if (!fast_binary(self, other, false)) {
    return generic_inplace(self, "sub_", other, alpha);
  }
  run_elementwise("sub_", "ADD", self, &other, self, -alpha.toFloat());
  return self;
}

inline at::Tensor relu(const at::Tensor& self) {
  if (!fast_elementwise(self, true)) {
    return generic_tensor("relu", self);
  }
  at::Tensor output = at::empty(self.sizes(), self.options());
  run_elementwise("relu", "RELU", self, nullptr, output);
  return output;
}

inline at::Tensor& relu_(at::Tensor& self) {
  if (!fast_elementwise(self, true)) {
    return generic_inplace(self, "relu_");
  }
  run_elementwise("relu_", "RELU", self, nullptr, self);
  return self;
}

inline at::Tensor threshold_backward(const at::Tensor& grad_output, const at::Tensor& self,
                                     const c10::Scalar& threshold) {
  check_device(grad_output.device());
  check_device(self.device());
  if (fast_binary(grad_output, self, false) && threshold.equal(0)) {
    at::Tensor output = at::empty(self.sizes(), self.options());
    run_elementwise("threshold_backward", "THRESHOLD_BACKWARD", grad_output, &self, output);
    return output;
  }
  return at::where(at::le(self, threshold), at::zeros({}, grad_output.options()), grad_output);
}

inline at::Tensor sum_impl(const at::Tensor& self, bool keepdim,
                           std::optional<c10::ScalarType> dtype) {
  return generic_reduction("sum_dims", self, std::nullopt, keepdim, dtype);
}

inline at::Tensor sum_all(const at::Tensor& self, std::optional<c10::ScalarType> dtype) {
  return sum_impl(self, false, dtype);
}

inline at::Tensor sum_dim(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim,
                          std::optional<c10::ScalarType> dtype) {
  if (!dim.has_value() || dim->empty()) {
    return sum_impl(self, keepdim, dtype);
  }
  return generic_reduction("sum_dims", self, dim, keepdim, dtype);
}

inline at::Tensor mul_device_scalar(const at::Tensor& self, const at::Tensor& scalar) {
  check_elementwise_tensor(self, "scalar gradient multiplication");
  check_elementwise_tensor(scalar, "scalar gradient multiplication");
  TORCH_CHECK(scalar.numel() == 1,
              "Chestnut scalar gradient multiplication requires one gradient value");
  check_elementwise_count(self);
  at::Tensor output = at::empty(self.sizes(), self.options());
  run_elementwise("scalar gradient multiplication", "SCALAR_MUL", self, &scalar, output);
  return output;
}

inline void check_mse_reduction(int64_t reduction) {
  TORCH_CHECK(reduction >= 0 && reduction <= 2,
              "Chestnut mse_loss supports reduction 0 (none), 1 (mean), or 2 (sum)");
}

inline at::Tensor mse_loss(const at::Tensor& self, const at::Tensor& target, int64_t reduction) {
  check_device(self.device());
  check_device(target.device());
  check_mse_reduction(reduction);
  TORCH_CHECK(at::isFloatingType(self.scalar_type()) && self.scalar_type() == target.scalar_type(),
              "Chestnut mse_loss requires floating-point tensors of matching dtype");
  if (fast_binary(self, target, false) && self.numel() > 0) {
    at::Tensor difference = sub_tensor(self, target, c10::Scalar(1));
    at::Tensor squared = mul_tensor(difference, difference);
    if (reduction == 0) {
      return squared;
    }
    at::Tensor total = sum_all(squared, std::nullopt);
    if (reduction == 2) {
      return total;
    }
    return mul_scalar(total, c10::Scalar(1.0F / static_cast<float>(self.numel())));
  }
  at::Tensor difference = at::sub(self, target);
  at::Tensor squared = at::mul(difference, difference);
  if (reduction == 0) {
    return squared;
  }
  if (reduction == 2) {
    return at::sum(squared);
  }
  return at::mean(squared);
}

inline at::Tensor mse_loss_backward(const at::Tensor& grad_output, const at::Tensor& self,
                                    const at::Tensor& target, int64_t reduction) {
  check_device(grad_output.device());
  check_device(self.device());
  check_device(target.device());
  check_mse_reduction(reduction);
  TORCH_CHECK(at::isFloatingType(self.scalar_type()) &&
                  self.scalar_type() == target.scalar_type() &&
                  self.scalar_type() == grad_output.scalar_type(),
              "Chestnut mse_loss_backward requires floating-point tensors of matching dtype");
  if (fast_binary(self, target, false) && fast_elementwise(grad_output, false) &&
      self.numel() > 0 && (grad_output.numel() == 1 || grad_output.sizes() == self.sizes())) {
    at::Tensor difference = sub_tensor(self, target, c10::Scalar(1));
    const float divisor = reduction == 1 ? static_cast<float>(self.numel()) : 1.0F;
    at::Tensor scaled = mul_scalar(difference, c10::Scalar(2.0F / divisor));
    if (grad_output.numel() == 1) {
      return mul_device_scalar(scaled, grad_output);
    }
    return mul_tensor(scaled, grad_output);
  }
  at::Tensor difference = at::sub(self, target);
  at::Tensor grad = at::mul(at::mul(difference, grad_output), c10::Scalar(2.0));
  return reduction == 1 ? at::div(grad, c10::Scalar(self.numel())) : grad;
}

inline at::Tensor apply_channel_affine(const at::Tensor& input, const at::Tensor& scale,
                                       const at::Tensor& shift) {
  const std::array<int64_t, 4> ch_view{1, input.size(1), 1, 1};
  at::Tensor output = chestnut::native::mul_tensor(input, scale.view(ch_view));
  chestnut::native::add_tensor_(output, shift.view(ch_view), c10::Scalar(1));
  return output;
}

inline at::Tensor batch_norm(const at::Tensor& input, const std::optional<at::Tensor>& weight,
                             const std::optional<at::Tensor>& bias,
                             const std::optional<at::Tensor>& running_mean,
                             const std::optional<at::Tensor>& running_var, bool training,
                             double momentum, double eps, bool cudnn_enabled) {
  TORCH_CHECK(!training, "Chestnut batch_norm supports only inference with running statistics");
  (void)momentum;
  (void)cudnn_enabled;
  check_conv_tensor(input);
  const int64_t channels = input.size(1);
  check_channel_vector(weight, channels, "weight");
  check_channel_vector(bias, channels, "bias");
  check_channel_vector(running_mean, channels, "running_mean");
  check_channel_vector(running_var, channels, "running_var");
  TORCH_CHECK(eps > 0, "Chestnut batch_norm epsilon must be positive");
  at::Tensor inv_std = at::rsqrt(
      chestnut::native::add_scalar(running_var.value(), c10::Scalar(eps), c10::Scalar(1)));
  at::Tensor scale = chestnut::native::mul_tensor(weight.value(), inv_std);
  at::Tensor mean_scale = chestnut::native::mul_tensor(running_mean.value(), scale);
  at::Tensor shift = chestnut::native::sub_tensor(bias.value(), mean_scale, c10::Scalar(1));
  return apply_channel_affine(input, scale, shift);
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> native_batch_norm(
    const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias, const std::optional<at::Tensor>& running_mean,
    const std::optional<at::Tensor>& running_var, bool training, double momentum, double eps) {
  if (!training) {
    at::Tensor output = chestnut::native::batch_norm(input, weight, bias, running_mean, running_var,
                                                     training, momentum, eps, false);
    at::Tensor inverse_std = at::rsqrt(
        chestnut::native::add_scalar(running_var.value(), c10::Scalar(eps), c10::Scalar(1)));
    return {output, running_mean.value(), inverse_std};
  }
  check_conv_tensor(input);
  const int64_t channels = input.size(1);
  check_channel_vector(weight, channels, "weight");
  check_channel_vector(bias, channels, "bias");
  const bool track_running_stats = running_mean.has_value() && running_mean->defined();
  if (track_running_stats) {
    check_channel_vector(running_mean, channels, "running_mean");
    check_channel_vector(running_var, channels, "running_var");
  }
  TORCH_CHECK(eps > 0, "Chestnut batch_norm epsilon must be positive");
  const int64_t count = input.numel() / channels;
  TORCH_CHECK(count > 1, "Chestnut batch_norm training needs more than one value per channel");

  const std::array<int64_t, 3> reduce_dims{0, 2, 3};
  auto [variance, mean] =
      at::var_mean(input, c10::IntArrayRef(reduce_dims), /*correction=*/0, /*keepdim=*/false);
  at::Tensor inverse_std =
      at::rsqrt(chestnut::native::add_scalar(variance, c10::Scalar(eps), c10::Scalar(1)));
  at::Tensor scale = chestnut::native::mul_tensor(weight.value(), inverse_std);
  at::Tensor mean_scale = chestnut::native::mul_tensor(mean, scale);
  at::Tensor shift = chestnut::native::sub_tensor(bias.value(), mean_scale, c10::Scalar(1));
  at::Tensor output = apply_channel_affine(input, scale, shift);
  if (track_running_stats) {
    const double unbiased = static_cast<double>(count) / static_cast<double>(count - 1);
    running_mean->mul_(1.0 - momentum).add_(mean, momentum);
    running_var->mul_(1.0 - momentum).add_(variance, momentum * unbiased);
  }
  return {output, mean, inverse_std};
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> native_batch_norm_backward(
    const at::Tensor& grad_output, const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& running_mean, const std::optional<at::Tensor>& running_var,
    const std::optional<at::Tensor>& save_mean, const std::optional<at::Tensor>& save_invstd,
    bool train, double eps, std::array<bool, 3> output_mask) {
  check_conv_tensor(input);
  check_device(grad_output.device());
  TORCH_CHECK(grad_output.layout() == c10::kStrided && grad_output.scalar_type() == c10::kFloat &&
                  grad_output.dim() == 4,
              "Chestnut batch_norm backward supports only strided 4D float32 gradients");
  TORCH_CHECK(grad_output.sizes() == input.sizes(),
              "Chestnut batch_norm backward gradient must match the input shape");
  const int64_t channels = input.size(1);
  check_channel_vector(weight, channels, "weight");
  at::Tensor mean;
  at::Tensor inverse_std;
  if (train) {
    check_channel_vector(save_mean, channels, "save_mean");
    check_channel_vector(save_invstd, channels, "save_invstd");
    mean = save_mean.value();
    inverse_std = save_invstd.value();
  } else {
    check_channel_vector(running_mean, channels, "running_mean");
    check_channel_vector(running_var, channels, "running_var");
    mean = running_mean.value();
    inverse_std = at::rsqrt(
        chestnut::native::add_scalar(running_var.value(), c10::Scalar(eps), c10::Scalar(1)));
  }

  const std::array<int64_t, 3> reduce_dims{0, 2, 3};
  const std::array<int64_t, 4> ch_view{1, channels, 1, 1};
  const bool need_grad_bias = output_mask[2] || (output_mask[0] && train);
  const bool need_grad_weight = output_mask[1] || (output_mask[0] && train);
  at::Tensor grad_bias;
  if (need_grad_bias) {
    grad_bias = chestnut::native::sum_dim(grad_output, reduce_dims, false, std::nullopt);
  }
  at::Tensor grad_weight;
  if (need_grad_weight) {
    at::Tensor centered = chestnut::native::sub_tensor(input, mean.view(ch_view), c10::Scalar(1));
    at::Tensor dy_centered = chestnut::native::mul_tensor(grad_output, centered);
    at::Tensor dot = chestnut::native::sum_dim(dy_centered, reduce_dims, false, std::nullopt);
    grad_weight = chestnut::native::mul_tensor(dot, inverse_std);
  }
  at::Tensor grad_input;
  if (output_mask[0]) {
    at::Tensor k = chestnut::native::mul_tensor(weight.value(), inverse_std);
    if (train) {
      const double inv_count = 1.0 / static_cast<double>(input.numel() / channels);
      at::Tensor k_invstd = chestnut::native::mul_tensor(k, inverse_std);
      at::Tensor u = chestnut::native::mul_scalar(
          chestnut::native::mul_tensor(k_invstd, grad_weight), c10::Scalar(-inv_count));
      at::Tensor u_mean = chestnut::native::mul_tensor(u, mean);
      at::Tensor k_sum = chestnut::native::mul_tensor(k, grad_bias);
      at::Tensor v = chestnut::native::mul_scalar(
          chestnut::native::add_tensor(u_mean, k_sum, c10::Scalar(inv_count)), c10::Scalar(-1.0));
      grad_input = apply_channel_affine(grad_output, k, v);
      chestnut::native::add_tensor_(
          grad_input, chestnut::native::mul_tensor(input, u.view(ch_view)), c10::Scalar(1));
    } else {
      grad_input = chestnut::native::mul_tensor(grad_output, k.view(ch_view));
    }
  }
  return {grad_input, output_mask[1] ? grad_weight : at::Tensor(),
          output_mask[2] ? grad_bias : at::Tensor()};
}

inline at::Tensor div_scalar(const at::Tensor& self, const c10::Scalar& other) {
  return generic_tensor("div", self, other);
}

inline at::Tensor neg(const at::Tensor& self) {
  return mul_scalar(self, c10::Scalar(-1));
}

inline at::Tensor& neg_(at::Tensor& self) {
  return mul_scalar_(self, c10::Scalar(-1));
}

inline at::Tensor& zero_(at::Tensor& self) {
  return fill_scalar(self, c10::Scalar(0));
}

inline at::Tensor ones_like(const at::Tensor& self, std::optional<c10::ScalarType> dtype,
                            std::optional<c10::Layout> layout, std::optional<c10::Device> device,
                            std::optional<bool> pin_memory,
                            std::optional<c10::MemoryFormat> memory_format) {
  at::Tensor output = at::empty_like(self, dtype, layout, device, pin_memory, memory_format);
  return output.fill_(1);
}

}  // namespace chestnut::native
