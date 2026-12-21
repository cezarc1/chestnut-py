// Copyright (c) 2026 chestnut-py contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/Device.h>
#include <c10/core/DeviceType.h>
#include <c10/core/Scalar.h>
#include <c10/core/ScalarType.h>
#include <c10/util/ArrayRef.h>
#include <c10/util/Exception.h>
#include <torch/extension.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>

namespace chestnut::native {

inline constexpr c10::DeviceType kDeviceType = c10::DeviceType::PrivateUse1;

class PythonErrorGuard {
 public:
  PythonErrorGuard() noexcept {
#if PY_VERSION_HEX >= 0x030C0000
    exception_ = PyErr_GetRaisedException();
#else
    PyErr_Fetch(&type_, &value_, &traceback_);
#endif
  }

  PythonErrorGuard(const PythonErrorGuard&) = delete;
  PythonErrorGuard& operator=(const PythonErrorGuard&) = delete;

  ~PythonErrorGuard() noexcept {
#if PY_VERSION_HEX >= 0x030C0000
    PyErr_SetRaisedException(exception_);
#else
    PyErr_Restore(type_, value_, traceback_);
#endif
  }

 private:
#if PY_VERSION_HEX >= 0x030C0000
  PyObject* exception_ = nullptr;
#else
  PyObject* type_ = nullptr;
  PyObject* value_ = nullptr;
  PyObject* traceback_ = nullptr;
#endif
};

inline std::atomic<bool>& availability() {
  static auto* available = new std::atomic<bool>(false);
  return *available;
}

inline bool has_context() {
  return availability().load(std::memory_order_acquire);
}

struct ContextState {
  py::object value;
  std::atomic<pid_t> owner_pid{0};
};

inline ContextState& context_state() {
  static auto* state = new ContextState();
  return *state;
}

inline bool has_current_process_context() {
  return has_context() && context_state().owner_pid.load(std::memory_order_acquire) == ::getpid();
}

inline py::object current_context() {
  TORCH_CHECK(has_context(),
              "No Chestnut memory context is registered; call chestnut_py.register_device()");
  TORCH_CHECK(
      context_state().owner_pid.load(std::memory_order_acquire) == ::getpid(),
      "Chestnut memory context cannot be inherited across a fork; register a new context in "
      "this process");
  return context_state().value;
}

inline void set_context(py::object context) {
  for (const char* method : {"allocate",
                             "free",
                             "read_va",
                             "write_va",
                             "record_event",
                             "event_query",
                             "event_wait",
                             "synchronize",
                             "query",
                             "run_amd_elementwise",
                             "run_amd_matmul",
                             "run_amd_row_add",
                             "run_amd_column_sum",
                             "run_amd_conv2d",
                             "run_amd_max_pool",
                             "run_amd_avg_pool",
                             "run_amd_batch_norm",
                             "run_amd_max_pool_with_indices",
                             "run_amd_random",
                             "run_amd_generic",
                             "run_amd_wmma_matmul"}) {
    py::object attr = py::getattr(context, method, py::none());
    TORCH_CHECK(PyCallable_Check(attr.ptr()), "Chestnut memory context must provide a callable ",
                method, " method");
  }
  context_state().value = std::move(context);
  context_state().owner_pid.store(::getpid(), std::memory_order_release);
  availability().store(true, std::memory_order_release);
}

inline void clear_context() {
  availability().store(false, std::memory_order_release);
  context_state().owner_pid.store(0, std::memory_order_release);
  context_state().value = py::none();
}

inline void check_device(c10::Device device) {
  TORCH_CHECK(device.type() == kDeviceType, "Expected a Chestnut device, got ", device.str());
  TORCH_CHECK(!device.has_index() || device.index() == 0,
              "Chestnut supports only device index 0, got ", device.index());
}

using PyObjectCache = std::unordered_map<std::string, py::object>;

// Callers hold the GIL; module and cache are leaked so shutdown never decrefs Python handles late.
inline const py::object& runtime_attr(const char* name) {
  static auto* cache = new PyObjectCache();
  if (const auto found = cache->find(name); found != cache->end()) {
    return found->second;
  }
  static py::object* module = nullptr;
  if (module == nullptr) {
    module = new py::object(py::module_::import("chestnut_runtime"));
  }
  py::object value = module->attr(name);
  return cache->try_emplace(name, std::move(value)).first->second;
}

inline const py::object& runtime_operation(const char* member) {
  static auto* cache = new PyObjectCache();
  if (const auto found = cache->find(member); found != cache->end()) {
    return found->second;
  }
  py::object value = runtime_attr("AmdElementwiseOperation").attr(member);
  return cache->try_emplace(member, std::move(value)).first->second;
}

inline py::object runtime_dtype(const at::Tensor& tensor) {
  const c10::ScalarType type = tensor.scalar_type();
  const char* name = nullptr;
  switch (type) {
    case c10::kFloat:
      name = "FP32";
      break;
    case c10::kHalf:
      name = "FP16";
      break;
    case c10::kBFloat16:
      name = "BF16";
      break;
    case c10::kLong:
      name = "INT64";
      break;
    case c10::kInt:
      name = "INT32";
      break;
    case c10::kByte:
      name = "UINT8";
      break;
    case c10::kBool:
      name = "BOOL";
      break;
    default:
      break;
  }
  TORCH_CHECK_NOT_IMPLEMENTED(name != nullptr, "Chestnut does not support dtype ", type);
  return runtime_attr("AmdElementwiseDType").attr(name);
}

inline py::int_ device_va(const at::Tensor& tensor) {
  return py::int_(reinterpret_cast<uintptr_t>(tensor.data_ptr()));
}

inline py::object to_python(const at::Tensor& tensor) {
  return py::cast(tensor);
}

inline py::object to_python(const c10::Scalar& value) {
  if (value.isBoolean()) {
    return py::bool_(value.toBool());
  }
  if (value.isIntegral(false)) {
    return py::int_(value.toLong());
  }
  return py::float_(value.toDouble());
}

inline py::object to_python(at::OptionalIntArrayRef dim) {
  if (!dim.has_value()) {
    return py::none();
  }
  return py::cast(dim->vec());
}

inline py::object to_python(bool value) {
  return py::bool_(value);
}

inline py::object to_python(std::optional<c10::ScalarType> dtype) {
  if (!dtype.has_value()) {
    return py::none();
  }
  return py::cast(*dtype);
}

inline py::object to_python(int64_t value) {
  return py::int_(value);
}

inline py::object to_python(c10::IntArrayRef values) {
  return py::cast(values.vec());
}

inline py::object to_python(const std::optional<at::Tensor>& tensor) {
  if (!tensor.has_value() || !tensor->defined()) {
    return py::none();
  }
  return py::cast(*tensor);
}

inline py::object to_python(const std::array<bool, 3>& mask) {
  return py::make_tuple(mask[0], mask[1], mask[2]);
}

template <class... Args>
py::object call_generic(const char* function, const Args&... args) {
  static auto* module = new py::object(py::module_::import("chestnut_py._generic"));
  return module->attr(function)(to_python(args)...);
}

template <class... Args>
py::object call_coverage(const char* function, const Args&... args) {
  static auto* module = new py::object(py::module_::import("chestnut_py._coverage"));
  return module->attr(function)(to_python(args)...);
}

template <class... Args>
at::Tensor coverage_tensor(const char* function, const Args&... args) {
  py::gil_scoped_acquire gil;
  return call_coverage(function, args...).template cast<at::Tensor>();
}

template <class... Args>
at::Tensor generic_tensor(const char* function, const Args&... args) {
  py::gil_scoped_acquire gil;
  return call_generic(function, args...).template cast<at::Tensor>();
}

template <class... Args>
at::Tensor& generic_inplace(at::Tensor& self, const char* function, const Args&... args) {
  py::gil_scoped_acquire gil;
  call_generic(function, self, args...);
  return self;
}

}  // namespace chestnut::native
