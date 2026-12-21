// Copyright (c) 2026 chestnut-py contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <c10/core/Device.h>
#include <c10/core/Stream.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch/extension.h>

#include <cstdint>
#include <memory>
#include <utility>

#include "context_bridge.hpp"

namespace chestnut::native {

struct ChestnutEventRecord {
  ChestnutEventRecord(py::object memory_context, uint64_t completion_token)
      : context(std::move(memory_context)), token(completion_token) {}

  py::object context;
  uint64_t token;
};

inline void wait_for_event(void* event) {
  if (event == nullptr) {
    return;
  }
  auto* record = static_cast<ChestnutEventRecord*>(event);
  py::gil_scoped_acquire gil;
  record->context.attr("event_wait")(py::int_(record->token));
}

inline void synchronize_context() {
  py::gil_scoped_acquire gil;
  current_context().attr("synchronize")();
}

inline void set_device(int64_t device_index) {
  TORCH_CHECK(device_index == 0, "Chestnut supports only device index 0");
  TORCH_CHECK(has_context(), "No Chestnut memory context is registered");
}

class ChestnutGuardImpl final : public c10::impl::DeviceGuardImplInterface {
 public:
  c10::DeviceType type() const override {
    return kDeviceType;
  }

  c10::Device exchangeDevice(c10::Device device) const override {
    check_device(device);
    auto previous = getDevice();
    current_device() = 0;
    return previous;
  }

  c10::Device getDevice() const override {
    return c10::Device(kDeviceType, current_device());
  }

  void setDevice(c10::Device device) const override {
    check_device(device);
    current_device() = 0;
  }

  void uncheckedSetDevice(c10::Device device) const noexcept override {
    if (device.type() == kDeviceType && (!device.has_index() || device.index() == 0)) {
      current_device() = 0;
    }
  }

  c10::Stream getStream(c10::Device device) const override {
    check_device(device);
    return c10::Stream(c10::Stream::DEFAULT, c10::Device(kDeviceType, 0));
  }

  c10::Stream getDefaultStream(c10::Device device) const override {
    return getStream(device);
  }

  c10::Stream getStreamFromGlobalPool(c10::Device device,
                                      bool isHighPriority = false) const override {
    (void)isHighPriority;
    check_device(device);
    TORCH_CHECK(false, "Chestnut does not support stream-pool allocation");
  }

  c10::Stream getNewStream(c10::Device device, int priority = 0) const override {
    (void)priority;
    check_device(device);
    TORCH_CHECK(false, "Chestnut does not support additional streams");
  }

  c10::Stream exchangeStream(c10::Stream stream) const noexcept override {
    (void)stream;
    return c10::Stream(c10::Stream::DEFAULT, c10::Device(kDeviceType, 0));
  }

  c10::DeviceIndex deviceCount() const noexcept override {
    return has_context() ? 1 : 0;
  }

  void destroyEvent(void* event, const c10::DeviceIndex device_index) const noexcept override {
    (void)device_index;
    auto* record = static_cast<ChestnutEventRecord*>(event);
    if (record == nullptr) {
      return;
    }
    if (!Py_IsInitialized() || Py_IsFinalizing()) {
      record->context.release();
      delete record;
      return;
    }
    py::gil_scoped_acquire gil;
    if (Py_IsFinalizing()) {
      record->context.release();
      delete record;
      return;
    }
    PythonErrorGuard error_guard;
    delete record;
  }

  void record(void** event, const c10::Stream& stream, const c10::DeviceIndex device_index,
              const c10::EventFlag flag) const override {
    TORCH_CHECK(event != nullptr, "Chestnut event record storage is null");
    check_device(stream.device());
    TORCH_CHECK(device_index == -1 || device_index == 0,
                "Chestnut supports only device index 0, got ", device_index);
    (void)flag;

    py::gil_scoped_acquire gil;
    py::object context = current_context();
    const uint64_t token = context.attr("record_event")().cast<uint64_t>();
    auto replacement = std::make_unique<ChestnutEventRecord>(std::move(context), token);
    auto* previous = static_cast<ChestnutEventRecord*>(*event);
    *event = replacement.release();
    delete previous;
  }

  void block(void* event, const c10::Stream& stream) const override {
    check_device(stream.device());
    wait_for_event(event);
  }

  bool queryEvent(void* event) const override {
    if (event == nullptr) {
      return true;
    }
    auto* record = static_cast<ChestnutEventRecord*>(event);
    py::gil_scoped_acquire gil;
    return record->context.attr("event_query")(py::int_(record->token)).cast<bool>();
  }

  bool queryStream(const c10::Stream& stream) const override {
    check_device(stream.device());
    py::gil_scoped_acquire gil;
    return current_context().attr("query")().cast<bool>();
  }

  void synchronizeStream(const c10::Stream& stream) const override {
    check_device(stream.device());
    synchronize_context();
  }

  void synchronizeEvent(void* event) const override {
    wait_for_event(event);
  }

  void synchronizeDevice(const c10::DeviceIndex device_index) const override {
    TORCH_CHECK(device_index == 0, "Chestnut supports only device index 0");
    synchronize_context();
  }

  bool isStreamCapturing(const c10::Stream& stream) const override {
    check_device(stream.device());
    py::gil_scoped_acquire gil;
    return has_context() && current_context().attr("is_capturing")().cast<bool>();
  }

  double elapsedTime(void* event1, void* event2,
                     const c10::DeviceIndex device_index) const override {
    (void)event1;
    (void)event2;
    (void)device_index;
    TORCH_CHECK(false, "Chestnut event elapsed_time is unsupported");
  }

 private:
  static c10::DeviceIndex& current_device() {
    thread_local c10::DeviceIndex index = 0;
    return index;
  }
};

}  // namespace chestnut::native
