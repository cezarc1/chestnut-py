// Copyright (c) 2026 chestnut-py contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <ATen/EmptyTensor.h>
#include <ATen/core/Generator.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <c10/core/Device.h>
#include <c10/core/DispatchKeySet.h>
#include <c10/core/GeneratorImpl.h>
#include <c10/core/TensorImpl.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstring>
#include <mutex>
#include <utility>

#include "context_bridge.hpp"

namespace chestnut::native {

// THPGenerator locks c10::GeneratorImpl::mutex_ under the GIL before invoking virtual hooks,
// so state_lock_mutex_ is a leaf lock that never acquires or drops the GIL.
class ChestnutGeneratorImpl final : public c10::GeneratorImpl {
 public:
  static constexpr int64_t kRngStateBytes = static_cast<int64_t>(2 * sizeof(uint64_t));

  explicit ChestnutGeneratorImpl(uint64_t seed = c10::default_rng_seed_val, uint64_t offset = 0)
      : c10::GeneratorImpl(c10::Device(kDeviceType, 0),
                           c10::DispatchKeySet(c10::DispatchKey::PrivateUse1)),
        seed_(seed),
        offset_(offset) {}

  static c10::DeviceType device_type() {
    return kDeviceType;
  }

  void set_current_seed(uint64_t seed) override {
    std::lock_guard<std::recursive_mutex> state_lock(state_lock_mutex_);
    seed_ = seed;
    offset_ = 0;
    ++reset_epoch_;
  }

  void set_offset(uint64_t offset) override {
    std::lock_guard<std::recursive_mutex> state_lock(state_lock_mutex_);
    offset_ = offset;
    ++reset_epoch_;
  }

  uint64_t get_offset() const override {
    std::lock_guard<std::recursive_mutex> state_lock(state_lock_mutex_);
    return offset_;
  }

  uint64_t current_seed() const override {
    std::lock_guard<std::recursive_mutex> state_lock(state_lock_mutex_);
    return seed_;
  }

  uint64_t seed() override {
    const uint64_t next_seed = c10::detail::getNonDeterministicRandom();
    std::lock_guard<std::recursive_mutex> state_lock(state_lock_mutex_);
    seed_ = next_seed;
    offset_ = 0;
    ++reset_epoch_;
    return seed_;
  }

  void set_state(const c10::TensorImpl& new_state) override {
    at::detail::check_rng_state(new_state);
    TORCH_CHECK(new_state.numel() == kRngStateBytes,
                "Chestnut RNG state must contain exactly 16 bytes");
    TORCH_CHECK(new_state.is_contiguous(), "Chestnut RNG state must be contiguous");
    uint64_t seed = 0;
    uint64_t offset = 0;
    const auto* data = static_cast<const char*>(new_state.data());
    std::memcpy(&seed, data, sizeof(seed));
    std::memcpy(&offset, data + sizeof(seed), sizeof(offset));
    std::lock_guard<std::recursive_mutex> state_lock(state_lock_mutex_);
    seed_ = seed;
    offset_ = offset;
    ++reset_epoch_;
  }

  c10::intrusive_ptr<c10::TensorImpl> get_state() const override {
    uint64_t seed = 0;
    uint64_t offset = 0;
    {
      std::lock_guard<std::recursive_mutex> state_lock(state_lock_mutex_);
      seed = seed_;
      offset = offset_;
    }
    auto state = at::detail::empty_cpu({kRngStateBytes}, c10::ScalarType::Byte);
    auto* data = static_cast<char*>(state.data_ptr());
    std::memcpy(data, &seed, sizeof(seed));
    std::memcpy(data + sizeof(seed), &offset, sizeof(offset));
    return state.getIntrusivePtr();
  }

  void dispatch_random(const py::object& context, const py::object& operation, uintptr_t output_va,
                       int64_t element_count, uint64_t counters_per_element) {
    const uint64_t count = static_cast<uint64_t>(element_count) * counters_per_element;
    uint64_t seed = 0;
    uint64_t offset = 0;
    uint64_t epoch = 0;
    {
      std::lock_guard<std::recursive_mutex> state_lock(state_lock_mutex_);
      seed = seed_;
      offset = offset_;
      offset_ = offset + count;
      epoch = reset_epoch_;
    }
    try {
      py::object spec = runtime_attr("AmdRandomSpec")(py::int_(seed), py::int_(offset));
      context.attr("run_amd_random")(operation, py::int_(output_va), py::int_(element_count), spec);
    } catch (...) {
      std::lock_guard<std::recursive_mutex> state_lock(state_lock_mutex_);
      if (reset_epoch_ == epoch && offset_ == offset + count) {
        offset_ = offset;
      }
      throw;
    }
  }

  std::pair<uint64_t, uint64_t> reserve_state(uint64_t count) {
    std::lock_guard<std::recursive_mutex> state_lock(state_lock_mutex_);
    const uint64_t seed = seed_;
    const uint64_t offset = offset_;
    offset_ = offset + count;
    return {seed, offset};
  }

 private:
  ChestnutGeneratorImpl* clone_impl() const override {
    uint64_t seed = 0;
    uint64_t offset = 0;
    {
      std::lock_guard<std::recursive_mutex> state_lock(state_lock_mutex_);
      seed = seed_;
      offset = offset_;
    }
    return new ChestnutGeneratorImpl(seed, offset);
  }

  mutable std::recursive_mutex state_lock_mutex_;
  uint64_t seed_;
  uint64_t offset_;
  uint64_t reset_epoch_ = 0;
};

inline at::Generator& default_generator(c10::DeviceIndex device_index = 0) {
  TORCH_CHECK(device_index == 0, "Chestnut supports only device index 0");
  static auto* generator = new at::Generator(
      at::make_generator<ChestnutGeneratorImpl>(c10::detail::getNonDeterministicRandom()));
  return *generator;
}

inline at::Generator new_generator(c10::DeviceIndex device_index = -1) {
  TORCH_CHECK(device_index == -1 || device_index == 0, "Chestnut supports only device index 0");
  return at::make_generator<ChestnutGeneratorImpl>();
}

inline uint64_t unpack_seed(py::handle value) {
  if (!PyLong_Check(value.ptr())) {
    throw py::type_error("Chestnut manual_seed_all expected an integer seed");
  }
  const unsigned long long unsigned_seed = PyLong_AsUnsignedLongLong(value.ptr());
  if (!PyErr_Occurred()) {
    return static_cast<uint64_t>(unsigned_seed);
  }
  if (!PyErr_ExceptionMatches(PyExc_OverflowError)) {
    throw py::error_already_set();
  }
  PyErr_Clear();
  const long long signed_seed = PyLong_AsLongLong(value.ptr());
  if (PyErr_Occurred()) {
    throw py::error_already_set();
  }
  return static_cast<uint64_t>(signed_seed);
}

class ChestnutHooks final : public at::PrivateUse1HooksInterface {
 public:
  bool isBuilt() const override {
    return true;
  }

  bool isAvailable() const override {
    return has_context();
  }

  const at::Generator& getDefaultGenerator(c10::DeviceIndex device_index) const override {
    return default_generator(device_index);
  }

  at::Generator getNewGenerator(c10::DeviceIndex device_index = -1) const override {
    return new_generator(device_index);
  }

  bool hasPrimaryContext(c10::DeviceIndex device_index) const override {
    return device_index == 0 && has_context();
  }

  at::Device getDeviceFromPtr(void* data) const override {
    (void)data;
    return at::Device(kDeviceType, 0);
  }
};

}  // namespace chestnut::native
