// Copyright (c) 2026 chestnut-py contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <ATen/core/GraphImplInterface.h>
#include <c10/core/Allocator.h>
#include <torch/extension.h>

#include <exception>
#include <mutex>
#include <string>
#include <utility>

#include "context_bridge.hpp"

namespace chestnut::native {

class ChestnutGraphImpl final : public at::GraphImplInterface {
 public:
  explicit ChestnutGraphImpl(const at::GraphImplArgs& args) {
    (void)args.keep_graph;
  }

  ChestnutGraphImpl(const ChestnutGraphImpl&) = delete;
  ChestnutGraphImpl& operator=(const ChestnutGraphImpl&) = delete;

  ~ChestnutGraphImpl() override {
    if (!Py_IsInitialized() || Py_IsFinalizing()) {
      std::lock_guard<std::mutex> lock(mutex_);
      graph_.release();
      context_.release();
      return;
    }
    py::gil_scoped_acquire gil;
    if (Py_IsFinalizing()) {
      std::lock_guard<std::mutex> lock(mutex_);
      graph_.release();
      context_.release();
      return;
    }
    PythonErrorGuard error_guard;
    try {
      reset_with_gil();
    } catch (py::error_already_set& error) {
      error.restore();
      PyErr_WriteUnraisable(nullptr);
    } catch (const std::exception& error) {
      PyErr_SetString(PyExc_RuntimeError, error.what());
      PyErr_WriteUnraisable(nullptr);
    } catch (...) {
      PyErr_SetString(PyExc_RuntimeError, "Chestnut graph reset failed during destruction");
      PyErr_WriteUnraisable(nullptr);
    }
    // Drop the Python references while the GIL is held; empty handles destruct as no-ops.
    std::lock_guard<std::mutex> lock(mutex_);
    graph_ = py::object();
    context_ = py::object();
  }

  void capture_begin(c10::MempoolId_t pool, at::GraphCaptureMode mode) override {
    py::gil_scoped_acquire gil;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      TORCH_CHECK(graph_.is_none() && !capturing_,
                  "This Chestnut graph already holds a capture; call reset() first");
      capturing_ = true;
    }
    py::object context;
    py::object graph;
    try {
      context = current_context();
      graph = context.attr("graph_capture_begin")(py::int_(pool.first), py::int_(pool.second),
                                                  py::int_(static_cast<int>(mode)));
    } catch (...) {
      std::lock_guard<std::mutex> lock(mutex_);
      capturing_ = false;
      throw;
    }
    bool enable_debug = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      graph_ = graph;
      context_ = context;
      captured_ = false;
      capturing_ = false;
      enable_debug = debug_;
    }
    if (enable_debug) {
      context.attr("graph_enable_debug_mode")(graph);
    }
  }

  void capture_end() override {
    py::gil_scoped_acquire gil;
    py::object graph;
    py::object context;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      TORCH_CHECK(!graph_.is_none(), "capture_end() needs a capture started with capture_begin()");
      graph = graph_;
      context = context_;
    }
    try {
      context.attr("graph_capture_end")(graph);
    } catch (...) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (graph_.is(graph)) {
        graph_ = py::none();
        context_ = py::none();
        captured_ = false;
      }
      throw;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (graph_.is(graph)) {
      captured_ = true;
    }
  }

  void instantiate() override {
    std::lock_guard<std::mutex> lock(mutex_);
    TORCH_CHECK(captured_, "instantiate() needs a completed capture");
  }

  void replay() override {
    py::gil_scoped_acquire gil;
    py::object graph;
    py::object context;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      TORCH_CHECK(captured_, "replay() needs a completed capture");
      graph = graph_;
      context = context_;
    }
    context.attr("graph_replay")(graph);
  }

  void reset() override {
    py::gil_scoped_acquire gil;
    reset_with_gil();
  }

  c10::MempoolId_t pool() const override {
    py::gil_scoped_acquire gil;
    py::object graph;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      TORCH_CHECK(captured_, "pool() needs a completed capture");
      graph = graph_;
    }
    return {graph.attr("graph_id").cast<c10::CaptureId_t>(), 0};
  }

  void enable_debug_mode() override {
    py::gil_scoped_acquire gil;
    py::object graph = py::none();
    py::object context = py::none();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      debug_ = true;
      graph = graph_;
      context = context_;
    }
    if (!graph.is_none() && !context.is_none()) {
      context.attr("graph_enable_debug_mode")(graph);
    }
  }

  void debug_dump(const std::string& path) override {
    py::gil_scoped_acquire gil;
    py::object graph;
    py::object context;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      TORCH_CHECK(captured_, "debug_dump() needs a completed capture");
      graph = graph_;
      context = context_;
    }
    context.attr("graph_debug_dump")(graph, path);
  }

 private:
  void reset_with_gil() {
    py::object graph = py::none();
    py::object context = py::none();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      graph = std::exchange(graph_, py::none());
      context = std::exchange(context_, py::none());
      captured_ = false;
      capturing_ = false;
    }
    if (!graph.is_none() && !context.is_none()) {
      context.attr("graph_reset")(graph);
    }
  }

  mutable std::mutex mutex_;
  py::object graph_ = py::none();
  py::object context_ = py::none();
  bool captured_ = false;
  bool capturing_ = false;
  bool debug_ = false;
};

}  // namespace chestnut::native
