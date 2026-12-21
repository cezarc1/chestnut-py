// Copyright (c) 2026 chestnut-py contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <ATen/EmptyTensor.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/native/Resize.h>
#include <ATen/ops/as_strided_native.h>
#include <ATen/ops/detach_native.h>
#include <ATen/ops/t_native.h>
#include <ATen/ops/view_native.h>
#include <c10/core/DefaultDtype.h>
#include <c10/core/Layout.h>
#include <c10/core/MemoryFormat.h>
#include <c10/core/ScalarType.h>
#include <c10/core/Storage.h>
#include <c10/util/strides.h>
#include <torch/extension.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <optional>
#include <string>
#include <utility>

#include "allocator.hpp"
#include "context_bridge.hpp"

namespace chestnut::native {

inline at::Tensor empty_memory_format(c10::IntArrayRef size, std::optional<c10::ScalarType> dtype,
                                      std::optional<c10::Layout> layout,
                                      std::optional<c10::Device> device,
                                      std::optional<bool> pin_memory,
                                      std::optional<c10::MemoryFormat> memory_format) {
  TORCH_CHECK(has_context(), "Cannot create a Chestnut tensor before register_device()");
  TORCH_CHECK(!layout.has_value() || *layout == c10::kStrided,
              "Chestnut supports only strided tensors");
  TORCH_CHECK(!pin_memory.value_or(false), "Chestnut does not support pinned empty tensors");
  if (device.has_value()) {
    check_device(*device);
  }
  return at::Tensor(at::detail::empty_generic(
      size, &allocator(), c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
      dtype.value_or(c10::typeMetaToScalarType(c10::get_default_dtype())), memory_format));
}

inline at::Tensor empty_strided(c10::IntArrayRef size, c10::IntArrayRef stride,
                                std::optional<c10::ScalarType> dtype,
                                std::optional<c10::Layout> layout,
                                std::optional<c10::Device> device, std::optional<bool> pin_memory) {
  TORCH_CHECK(has_context(), "Cannot create a Chestnut tensor before register_device()");
  TORCH_CHECK(!layout.has_value() || *layout == c10::kStrided,
              "Chestnut supports only strided tensors");
  TORCH_CHECK(!pin_memory.value_or(false), "Chestnut does not support pinned empty tensors");
  if (device.has_value()) {
    check_device(*device);
  }
  return at::Tensor(at::detail::empty_strided_generic(
      size, stride, &allocator(), c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
      dtype.value_or(c10::typeMetaToScalarType(c10::get_default_dtype()))));
}

inline bool is_copy_broadcastable(c10::IntArrayRef dst_sizes, c10::IntArrayRef src_sizes) {
  if (src_sizes.size() > dst_sizes.size()) {
    return false;
  }
  const size_t offset = dst_sizes.size() - src_sizes.size();
  for (size_t i = 0; i < src_sizes.size(); ++i) {
    const int64_t src_dim = src_sizes[i];
    const int64_t dst_dim = dst_sizes[offset + i];
    if (src_dim != dst_dim && src_dim != 1) {
      return false;
    }
  }
  return true;
}

inline bool is_generic_copy_dtype(c10::ScalarType type) {
  return type == c10::kFloat || type == c10::kHalf || type == c10::kBFloat16 ||
         type == c10::kLong || type == c10::kInt || type == c10::kByte || type == c10::kBool;
}

struct StridedSpan {
  uintptr_t va;
  int64_t element_count;
  int64_t view_offset;
  size_t nbytes;
};

inline StridedSpan strided_span(const at::Tensor& tensor) {
  int64_t min_elem = 0;
  int64_t max_elem = 0;
  for (int64_t d = 0; d < tensor.dim(); ++d) {
    const int64_t extent = tensor.size(d);
    if (extent > 1) {
      const int64_t step = (extent - 1) * tensor.stride(d);
      if (step < 0) {
        min_elem += step;
      } else {
        max_elem += step;
      }
    }
  }
  const size_t itemsize = tensor.dtype().itemsize();
  const auto base_va = reinterpret_cast<uintptr_t>(tensor.storage().data_ptr().get());
  const int64_t start_elem = tensor.storage_offset() + min_elem;
  TORCH_CHECK(start_elem >= 0, "Chestnut tensor span underflows storage base");
  const uintptr_t span_va = base_va + static_cast<size_t>(start_elem) * itemsize;
  const int64_t element_count = (max_elem - min_elem) + 1;
  const size_t nbytes = static_cast<size_t>(element_count) * itemsize;
  return {span_va, element_count, -min_elem, nbytes};
}

struct ScopedStorageBufferObject {
  PyObject_HEAD c10::Storage storage;
  void* ptr;
  Py_ssize_t nbytes;
  Py_ssize_t shape;
  Py_ssize_t strides;
  Py_ssize_t active_exports;
  bool readonly;
  bool closed;
};

inline int scoped_storage_getbuffer(PyObject* self, Py_buffer* view, int flags) noexcept {
  if (view == nullptr) {
    PyErr_SetString(PyExc_BufferError, "NULL Py_buffer in Chestnut ScopedStorageBuffer");
    return -1;
  }
  auto* obj = reinterpret_cast<ScopedStorageBufferObject*>(self);
  if (obj->closed) {
    PyErr_SetString(PyExc_BufferError, "Chestnut ScopedStorageBuffer is closed");
    return -1;
  }
  if (obj->readonly && (flags & PyBUF_WRITABLE) == PyBUF_WRITABLE) {
    PyErr_SetString(PyExc_BufferError, "Chestnut ScopedStorageBuffer is read-only");
    return -1;
  }
  static char kByteFormat[] = "B";
  view->buf = obj->ptr;
  Py_INCREF(self);
  view->obj = self;
  view->len = obj->nbytes;
  view->itemsize = 1;
  view->readonly = obj->readonly ? 1 : 0;
  view->ndim = 1;
  view->format = (flags & PyBUF_FORMAT) == PyBUF_FORMAT ? kByteFormat : nullptr;
  view->shape = (flags & PyBUF_ND) == PyBUF_ND ? &obj->shape : nullptr;
  view->strides = (flags & PyBUF_STRIDES) == PyBUF_STRIDES ? &obj->strides : nullptr;
  view->suboffsets = nullptr;
  view->internal = nullptr;
  ++obj->active_exports;
  return 0;
}

inline void scoped_storage_releasebuffer(PyObject* self, Py_buffer* view) noexcept {
  (void)view;
  auto* obj = reinterpret_cast<ScopedStorageBufferObject*>(self);
  if (obj->active_exports > 0) {
    --obj->active_exports;
  }
}

inline Py_ssize_t scoped_storage_sq_length(PyObject* self) noexcept {
  auto* obj = reinterpret_cast<ScopedStorageBufferObject*>(self);
  if (obj->closed) {
    PyErr_SetString(PyExc_BufferError, "Chestnut ScopedStorageBuffer is closed");
    return -1;
  }
  return obj->nbytes;
}

inline void scoped_storage_dealloc(PyObject* self) noexcept {
  auto* obj = reinterpret_cast<ScopedStorageBufferObject*>(self);
  PyTypeObject* tp = Py_TYPE(self);
  obj->storage.~Storage();
  tp->tp_free(self);
  Py_DECREF(tp);
}

inline PyTypeObject* scoped_storage_buffer_type() {
  static PyTypeObject* type = []() {
    PyType_Slot slots[] = {
        {Py_bf_getbuffer, reinterpret_cast<void*>(&scoped_storage_getbuffer)},
        {Py_bf_releasebuffer, reinterpret_cast<void*>(&scoped_storage_releasebuffer)},
        {Py_sq_length, reinterpret_cast<void*>(&scoped_storage_sq_length)},
        {Py_tp_dealloc, reinterpret_cast<void*>(&scoped_storage_dealloc)},
        {0, nullptr},
    };
    PyType_Spec spec = {
        "chestnut_py._ScopedStorageBuffer",
        static_cast<int>(sizeof(ScopedStorageBufferObject)),
        0,
        static_cast<unsigned int>(Py_TPFLAGS_DEFAULT),
        slots,
    };
    PyObject* created = PyType_FromSpec(&spec);
    if (created == nullptr) {
      throw py::error_already_set();
    }
    return reinterpret_cast<PyTypeObject*>(created);
  }();
  return type;
}

// Pins c10::Storage inside the heap-allocated exporter until the final Py_buffer release so an
// exception frame or leaked subslice cannot outlive the backing CPU buffer.
class ScopedStorageView {
 public:
  ScopedStorageView(const at::Tensor& tensor, size_t nbytes, bool readonly) {
    TORCH_CHECK(tensor.device().is_cpu() && tensor.has_storage() && tensor.is_contiguous(),
                "Chestnut ScopedStorageBuffer requires a dense contiguous CPU tensor");
    TORCH_CHECK(nbytes <= tensor.nbytes(),
                "Chestnut ScopedStorageBuffer byte span exceeds tensor size");
    TORCH_CHECK(nbytes <= static_cast<size_t>(PY_SSIZE_T_MAX),
                "Chestnut CPU transfer size overflows Py_ssize_t");
    void* raw_ptr = tensor.data_ptr();
    static unsigned char kEmpty = 0;
    if (nbytes == 0 && raw_ptr == nullptr) {
      raw_ptr = &kEmpty;
    }
    TORCH_CHECK(raw_ptr != nullptr, "Chestnut CPU transfer tensor has a null data pointer");

    PyTypeObject* type = scoped_storage_buffer_type();
    auto* raw_obj = PyObject_New(ScopedStorageBufferObject, type);
    if (raw_obj == nullptr) {
      throw py::error_already_set();
    }
    new (&raw_obj->storage) c10::Storage(tensor.storage());
    raw_obj->ptr = raw_ptr;
    raw_obj->nbytes = static_cast<Py_ssize_t>(nbytes);
    raw_obj->shape = raw_obj->nbytes;
    raw_obj->strides = 1;
    raw_obj->active_exports = 0;
    raw_obj->readonly = readonly;
    raw_obj->closed = false;

    obj_ = raw_obj;
    owner_ = py::reinterpret_steal<py::object>(reinterpret_cast<PyObject*>(raw_obj));
    PyObject* mv = PyMemoryView_FromObject(owner_.ptr());
    if (mv == nullptr) {
      raw_obj->closed = true;
      throw py::error_already_set();
    }
    view_ = py::reinterpret_steal<py::object>(mv);
  }

  ScopedStorageView(const ScopedStorageView&) = delete;
  ScopedStorageView& operator=(const ScopedStorageView&) = delete;

  ~ScopedStorageView() noexcept {
    if (!released_) {
      close_and_release();
    }
  }

  const py::object& view() const noexcept {
    return view_;
  }

  void finish(const char* op_name) {
    const bool retained_view = Py_REFCNT(view_.ptr()) > 1;
    if (!released_) {
      close_and_release();
    }
    TORCH_CHECK(!retained_view && obj_->active_exports == 0, "Chestnut ", op_name,
                " retained a memoryview after returning");
  }

 private:
  void close_and_release() noexcept {
    released_ = true;
    if (obj_ != nullptr) {
      obj_->closed = true;
    }
    if (view_.ptr() != nullptr) {
      PythonErrorGuard error_guard;
      PyObject* result = PyObject_CallMethod(view_.ptr(), "release", nullptr);
      if (result == nullptr) {
        PyErr_Clear();
      } else {
        Py_DECREF(result);
      }
    }
  }

  ScopedStorageBufferObject* obj_ = nullptr;
  py::object owner_;
  py::object view_;
  bool released_ = false;
};

inline void read_device_va_into(const at::Tensor& device_tensor, uintptr_t va,
                                const at::Tensor& cpu_dst, size_t nbytes) {
  auto& allocation = allocation_for(device_tensor);
  static PyObject* attr_name = PyUnicode_InternFromString("read_va_into");
  TORCH_CHECK(attr_name != nullptr, "Failed to intern read_va_into attribute name");
  // PyObject_GenericGetAttr skips __getattr__ so legacy test doubles stay on read_va.
  PyObject* raw_method = PyObject_GenericGetAttr(allocation.context.ptr(), attr_name);
  if (raw_method == nullptr) {
    if (!PyErr_ExceptionMatches(PyExc_AttributeError)) {
      throw py::error_already_set();
    }
    PyErr_Clear();
    const std::string data =
        allocation.context.attr("read_va")(py::int_(va), py::int_(nbytes)).cast<std::string>();
    TORCH_CHECK(data.size() == nbytes, "Chestnut read_va returned ", data.size(),
                " bytes; expected ", nbytes);
    if (nbytes > 0) {
      std::memcpy(cpu_dst.data_ptr(), data.data(), nbytes);
    }
    return;
  }
  py::object method = py::reinterpret_steal<py::object>(raw_method);
  ScopedStorageView guard(cpu_dst, nbytes, /*readonly=*/false);
  py::object result = method(py::int_(va), guard.view());
  guard.finish("read_va_into");
  TORCH_CHECK(!PyBool_Check(result.ptr()) && PyLong_Check(result.ptr()),
              "Chestnut read_va_into must return an integer byte count");
  const size_t actual = result.cast<size_t>();
  TORCH_CHECK(actual == nbytes, "Chestnut read_va_into transferred ", actual, " bytes; expected ",
              nbytes);
}

inline void read_device_into(const at::Tensor& device_tensor, const at::Tensor& cpu_dst,
                             size_t nbytes) {
  read_device_va_into(device_tensor, reinterpret_cast<uintptr_t>(device_tensor.data_ptr()), cpu_dst,
                      nbytes);
}

inline void write_device_va_from(at::Tensor& device_tensor, uintptr_t va, const at::Tensor& cpu_src,
                                 size_t nbytes) {
  auto& allocation = allocation_for(device_tensor);
  ScopedStorageView guard(cpu_src, nbytes, /*readonly=*/true);
  allocation.context.attr("write_va")(py::int_(va), guard.view());
  guard.finish("write_va");
}

inline void write_device_from(at::Tensor& device_tensor, const at::Tensor& cpu_src, size_t nbytes) {
  write_device_va_from(device_tensor, reinterpret_cast<uintptr_t>(device_tensor.data_ptr()),
                       cpu_src, nbytes);
}

inline at::Tensor& copy_(at::Tensor& self, const at::Tensor& src, bool non_blocking) {
  TORCH_CHECK(!non_blocking, "Chestnut copy_ does not support asynchronous transfers");
  const bool self_is_device = self.device().type() == kDeviceType;
  const bool src_is_device = src.device().type() == kDeviceType;
  TORCH_CHECK(self_is_device || src_is_device,
              "Chestnut copy_ requires a Chestnut source or destination");
  TORCH_CHECK(
      (self_is_device || self.device().is_cpu()) && (src_is_device || src.device().is_cpu()),
      "Chestnut copy_ supports only CPU and Chestnut tensors");
  TORCH_CHECK(is_copy_broadcastable(self.sizes(), src.sizes()),
              "Chestnut copy_ cannot broadcast a ", src.sizes(), " source to ", self.sizes());
  if (self_is_device && src_is_device) {
    const bool identical_view = self.is_alias_of(src) && self.data_ptr() == src.data_ptr() &&
                                self.sizes() == src.sizes() && self.strides() == src.strides() &&
                                self.scalar_type() == src.scalar_type();
    if (identical_view) {
      return self;
    }
    at::assert_no_internal_overlap(self);
    if (self.numel() == 0) {
      return self;
    }
    return generic_inplace(self, "copy_", src);
  }

  at::assert_no_internal_overlap(self);
  if (self.numel() == 0) {
    return self;
  }

  if (self_is_device) {
    at::Tensor src_contig =
        (src.scalar_type() == self.scalar_type() ? src : src.to(self.scalar_type())).contiguous();
    if (self.is_contiguous() && self.sizes() == src_contig.sizes()) {
      py::gil_scoped_acquire gil;
      write_device_from(self, src_contig, src_contig.nbytes());
      return self;
    }
    if (is_generic_copy_dtype(self.scalar_type())) {
      at::Tensor staged_device =
          empty_memory_format(src_contig.sizes(), self.scalar_type(), c10::kStrided, self.device(),
                              false, c10::MemoryFormat::Contiguous);
      {
        py::gil_scoped_acquire gil;
        write_device_from(staged_device, src_contig, src_contig.nbytes());
      }
      return generic_inplace(self, "copy_", staged_device);
    }
    const StridedSpan span = strided_span(self);
    at::Tensor span_cpu = at::empty({span.element_count},
                                    at::TensorOptions().dtype(self.scalar_type()).device(at::kCPU));
    {
      py::gil_scoped_acquire gil;
      read_device_va_into(self, span.va, span_cpu, span.nbytes);
    }
    span_cpu.as_strided(self.sizes(), self.strides(), span.view_offset).copy_(src_contig);
    {
      py::gil_scoped_acquire gil;
      write_device_va_from(self, span.va, span_cpu, span.nbytes);
    }
    return self;
  }

  if (!src.is_contiguous() && !is_generic_copy_dtype(src.scalar_type())) {
    const StridedSpan span = strided_span(src);
    at::Tensor span_cpu = at::empty({span.element_count},
                                    at::TensorOptions().dtype(src.scalar_type()).device(at::kCPU));
    {
      py::gil_scoped_acquire gil;
      read_device_va_into(src, span.va, span_cpu, span.nbytes);
    }
    self.copy_(span_cpu.as_strided(src.sizes(), src.strides(), span.view_offset));
    return self;
  }

  at::Tensor contiguous_src = src;
  if (!src.is_contiguous()) {
    contiguous_src = empty_memory_format(src.sizes(), src.scalar_type(), c10::kStrided,
                                         src.device(), false, c10::MemoryFormat::Contiguous);
    generic_inplace(contiguous_src, "copy_", src);
  }
  const size_t nbytes = contiguous_src.nbytes();
  if (self.is_contiguous() && self.scalar_type() == contiguous_src.scalar_type() &&
      self.sizes() == contiguous_src.sizes()) {
    py::gil_scoped_acquire gil;
    read_device_into(contiguous_src, self, nbytes);
    return self;
  }
  at::Tensor cpu_src =
      at::empty(contiguous_src.sizes(),
                at::TensorOptions().dtype(contiguous_src.scalar_type()).device(at::kCPU));
  {
    py::gil_scoped_acquire gil;
    read_device_into(contiguous_src, cpu_src, nbytes);
  }
  self.copy_(cpu_src);
  return self;
}

inline at::Tensor t(const at::Tensor& self) {
  return at::native::t(self);
}

inline at::Tensor detach(const at::Tensor& self) {
  return at::native::detach(self);
}

inline at::Tensor view(const at::Tensor& self, c10::IntArrayRef size) {
  return at::native::view(self, size);
}

inline at::Tensor as_strided(const at::Tensor& self, c10::IntArrayRef size, c10::IntArrayRef stride,
                             std::optional<int64_t> storage_offset) {
  return at::native::as_strided_tensorimpl(self, size, stride, storage_offset);
}

// Check bounds against the new storage before checkSetStorage swaps it in; a failure after that
// would leave self's sizes pointing past its new storage.
inline at::Tensor& set_source_storage_offset(at::Tensor& self, c10::Storage source,
                                             int64_t storage_offset, c10::IntArrayRef size,
                                             c10::IntArrayRef stride) {
  if (stride.data() != nullptr) {
    TORCH_CHECK(size.size() == stride.size(), "unequal size length (", size.size(),
                ") and stride length (", stride.size(), ")");
    at::native::checkInBoundsForStorage(size, stride, storage_offset, self.dtype(), source);
  } else {
    const auto contiguous = c10::contiguous_strides(size);
    at::native::checkInBoundsForStorage(size, c10::IntArrayRef(contiguous), storage_offset,
                                        self.dtype(), source);
  }
  at::native::checkSetStorage(self, source, storage_offset, size, stride);
  self.unsafeGetTensorImpl()->set_storage_offset(storage_offset);
  const at::OptionalIntArrayRef strides =
      stride.data() != nullptr ? at::OptionalIntArrayRef(stride) : std::nullopt;
  at::native::resize_impl_cpu_(self.unsafeGetTensorImpl(), size, strides, /*resize_storage=*/false);
  return self;
}

inline at::Tensor& set_source_storage(at::Tensor& self, c10::Storage source) {
  const int64_t elements = static_cast<int64_t>(source.nbytes() / self.dtype().itemsize());
  const std::array<int64_t, 1> size{elements};
  const std::array<int64_t, 1> stride{1};
  return set_source_storage_offset(self, std::move(source), 0, size, stride);
}

}  // namespace chestnut::native
