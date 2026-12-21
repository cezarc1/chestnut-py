// Copyright (c) 2026 chestnut-py contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/Allocator.h>
#include <c10/core/CachingDeviceAllocator.h>
#include <c10/core/Device.h>
#include <c10/core/Stream.h>
#include <torch/extension.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <memory>
#include <utility>

#include "context_bridge.hpp"

namespace chestnut::native {

struct Allocation {
  explicit Allocation(py::object memory_context) : context(std::move(memory_context)) {}

  py::object context;
  uintptr_t va = 0;
};

inline void delete_allocation(void* context) noexcept {
  auto* allocation = static_cast<Allocation*>(context);
  if (allocation == nullptr) {
    return;
  }
  if (!Py_IsInitialized() || Py_IsFinalizing()) {
    allocation->context.release();
    delete allocation;
    return;
  }
  py::gil_scoped_acquire gil;
  if (Py_IsFinalizing()) {
    allocation->context.release();
    delete allocation;
    return;
  }
  PythonErrorGuard error_guard;
  try {
    allocation->context.attr("free")(py::int_(allocation->va));
  } catch (py::error_already_set& error) {
    error.restore();
    PyErr_WriteUnraisable(allocation->context.ptr());
  } catch (const std::exception& error) {
    PyErr_SetString(PyExc_RuntimeError, error.what());
    PyErr_WriteUnraisable(allocation->context.ptr());
  } catch (...) {
    PyErr_SetString(PyExc_RuntimeError, "Unknown error while freeing Chestnut memory");
    PyErr_WriteUnraisable(allocation->context.ptr());
  }
  delete allocation;
}

// DeviceAllocator lets torch.accelerator.empty_cache() (invoked on graph-capture entry) reach the
// memory context; stream recording is a no-op because Chestnut exposes one in-order stream.
class ChestnutAllocator final : public c10::DeviceAllocator {
 public:
  bool initialized() override {
    return has_context();
  }

  void emptyCache(c10::MempoolId_t mempool_id) override {
    TORCH_CHECK_NOT_IMPLEMENTED(mempool_id.first == 0 && mempool_id.second == 0,
                                "Chestnut does not support emptying a specific memory pool");
    py::gil_scoped_acquire gil;
    if (has_context()) {
      current_context().attr("empty_cache")();
    }
  }

  void recordStream(const c10::DataPtr& ptr, c10::Stream stream) override {
    (void)ptr;
    (void)stream;
  }

  c10::CachingDeviceAllocator::DeviceStats getDeviceStats(c10::DeviceIndex device) override {
    (void)device;
    return {};
  }

  void resetAccumulatedStats(c10::DeviceIndex device) override {
    (void)device;
  }

  void resetPeakStats(c10::DeviceIndex device) override {
    (void)device;
  }

  c10::DataPtr allocate(size_t nbytes) override {
    const c10::Device device(kDeviceType, 0);
    if (nbytes == 0) {
      return {nullptr, nullptr, nullptr, device};
    }

    py::gil_scoped_acquire gil;
    auto allocation = std::make_unique<Allocation>(current_context());
    allocation->va = allocation->context.attr("allocate")(py::int_(nbytes)).cast<uintptr_t>();
    TORCH_CHECK(allocation->va != 0, "Chestnut allocate returned VA 0 for a nonzero allocation");
    auto* raw_allocation = allocation.release();
    return {reinterpret_cast<void*>(raw_allocation->va), raw_allocation, &delete_allocation,
            device};
  }

  void copy_data(void* dest, const void* src, std::size_t count) const override {
    (void)dest;
    (void)src;
    (void)count;
    TORCH_CHECK(
        false,
        "Chestnut allocator copy_data is unsupported; use aten::copy_ for dense tensor transfers");
  }
};

inline ChestnutAllocator& allocator() {
  static auto* value = new ChestnutAllocator();
  return *value;
}

inline Allocation& allocation_for(const at::Tensor& tensor) {
  TORCH_CHECK(tensor.device().type() == kDeviceType, "Expected a Chestnut tensor");
  TORCH_CHECK(tensor.has_storage(), "Chestnut tensor has no dense storage");
  auto* context = tensor.storage().data_ptr().get_context();
  TORCH_CHECK(context != nullptr, "Chestnut tensor storage has no allocation context");
  return *static_cast<Allocation*>(context);
}

inline py::object shared_context(const char* operation, const char* subject,
                                 std::initializer_list<const at::Tensor*> tensors) {
  TORCH_INTERNAL_ASSERT(tensors.size() > 0);
  py::object context = allocation_for(**tensors.begin()).context;
  for (const at::Tensor* tensor : tensors) {
    TORCH_CHECK(context.is(allocation_for(*tensor).context), "Chestnut ", operation, " ", subject,
                " must belong to the same memory context");
  }
  return context;
}

}  // namespace chestnut::native
