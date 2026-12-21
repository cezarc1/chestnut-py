import functools
import struct
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, assert_never

from chestnut_pci.mmio import get_mmio_region
from chestnut_pci.pci import setup_pci_bars
from chestnut_runtime.amd_bar_memory import get_bar0_page_table_memory
from chestnut_runtime.amd_compiler import (
    AmdKernelImage,
    comgr_version,
    compile_hip,
    load_hsaco,
)
from chestnut_runtime.amd_gfx import AmdGfxReadiness, read_amd_gfx
from chestnut_runtime.amd_gmc import init_gc_hub, read_mc_base
from chestnut_runtime.amd_mapping import plan_amd_scratch_carve_out
from chestnut_runtime.amd_page_tables import PAGE_TABLE_SIZE
from chestnut_runtime.amd_pm4 import DispatchSpec, encode_dispatch, write_ring
from chestnut_runtime.amd_queue import (
    _DWORD_SIZE,
    _PHYSICAL_ADDRESS_MASK,
    _RING_DWORD_COUNT,
    _U32_MAX,
    AmdQueueController,
    AmdQueueStateError,
    _QueueMapping,
    _validate_completion_value,
    _validate_timeout,
    _validated_instances,
)
from chestnut_runtime.amd_state import BootState, read_amd_state
from chestnut_runtime.amd_tlb import flush_gc_tlb, flush_mm_tlb, read_vmid0_state
from chestnut_runtime.amd_vm import (
    VIRTUAL_ADDRESS_BASE,
    VIRTUAL_ADDRESS_LIMIT,
    align_up,
)
from chestnut_runtime.memory import MemorySpan

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from chestnut_pci.pci import PciBarInfo
    from chestnut_pci.usb_session import PciTransport
    from chestnut_runtime.amd_discovery import AmdDiscovery
    from chestnut_runtime.amd_mapping import ScratchCarveOut
    from chestnut_runtime.amd_persistent_vector import AmdPersistentVectorController
    from chestnut_runtime.memory import TLSFAllocator


class AmdElementwiseOperation(StrEnum):
    ADD = "add"
    MUL = "mul"
    RELU = "relu"
    THRESHOLD_BACKWARD = "threshold_backward"
    SUM = "sum"
    SCALAR_MUL = "scalar_mul"
    MATMUL = "matmul"
    ROW_ADD = "row_add"
    COLUMN_SUM = "column_sum"
    CONV2D = "conv2d"
    MAX_POOL = "max_pool"
    AVG_POOL = "avg_pool"
    BATCH_NORM = "batch_norm"
    RSQRT = "rsqrt"
    MAX_POOL_WITH_INDICES = "max_pool_with_indices"
    RANDOM_UNIFORM = "random_uniform"
    RANDOM_NORMAL = "random_normal"
    CONV2D_BACKWARD_INPUT = "conv2d_backward_input"
    CONV2D_BACKWARD_WEIGHT = "conv2d_backward_weight"
    MAX_POOL_BACKWARD = "max_pool_backward"
    BATCH_NORM_STATS = "batch_norm_stats"
    BATCH_NORM_BACKWARD_REDUCE = "batch_norm_backward_reduce"
    CHANNEL_AFFINE = "channel_affine"
    PLANE_BROADCAST = "plane_broadcast"


@dataclass(frozen=True, slots=True)
class AmdRandomSpec:
    seed: int
    offset: int

    def validate(self) -> None:
        for value in (self.seed, self.offset):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 1 << 64:
                msg = f"random seed and offset must be u64 values, got {self!r}"
                raise ValueError(msg)


class AmdElementwiseDType(StrEnum):
    FP32 = "float32"
    FP16 = "float16"
    BF16 = "bfloat16"
    INT64 = "int64"
    INT32 = "int32"
    UINT8 = "uint8"
    BOOL = "bool"

    @property
    def element_size(self) -> int:
        match self:
            case AmdElementwiseDType.FP32 | AmdElementwiseDType.INT32:
                return 4
            case AmdElementwiseDType.FP16 | AmdElementwiseDType.BF16:
                return 2
            case AmdElementwiseDType.INT64:
                return 8
            case AmdElementwiseDType.UINT8 | AmdElementwiseDType.BOOL:
                return 1
            case unreachable:
                assert_never(unreachable)

    @property
    def source_type(self) -> str:
        match self:
            case AmdElementwiseDType.FP32:
                return "float"
            case AmdElementwiseDType.FP16:
                return "__fp16"
            case AmdElementwiseDType.BF16:
                return "__bf16"
            case AmdElementwiseDType.INT64:
                return "long long"
            case AmdElementwiseDType.INT32:
                return "int"
            case AmdElementwiseDType.UINT8 | AmdElementwiseDType.BOOL:
                return "unsigned char"
            case unreachable:
                assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class AmdMatmulSpec:
    m: int
    k: int
    n: int
    a_stride0: int
    a_stride1: int
    b_stride0: int
    b_stride1: int

    @property
    def output_element_count(self) -> int:
        return self.m * self.n

    @property
    def input_a_element_count(self) -> int:
        return (self.m - 1) * self.a_stride0 + (self.k - 1) * self.a_stride1 + 1

    @property
    def input_b_element_count(self) -> int:
        return (self.k - 1) * self.b_stride0 + (self.n - 1) * self.b_stride1 + 1

    def validate(self) -> None:
        values = (
            self.m,
            self.k,
            self.n,
            self.a_stride0,
            self.a_stride1,
            self.b_stride0,
            self.b_stride1,
        )
        for value in values:
            if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= _U32_MAX:
                msg = f"matmul dimensions and strides must be positive u32 values, got {self!r}"
                raise ValueError(msg)
        if self.output_element_count > _MAX_ELEMENT_COUNT:
            msg = f"matmul output is too large for 64-thread dispatch rounding: {self!r}"
            raise ValueError(msg)
        if max(self.input_a_element_count, self.input_b_element_count) > _U32_MAX:
            msg = f"matmul strided input range exceeds u32 addressing: {self!r}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class AmdConvSpec:
    batch: int
    in_channels: int
    out_channels: int
    input_height: int
    input_width: int
    kernel_height: int
    kernel_width: int
    stride_height: int
    stride_width: int
    pad_height: int
    pad_width: int

    @property
    def output_height(self) -> int:
        padded_height = self.input_height + 2 * self.pad_height - self.kernel_height
        return padded_height // self.stride_height + 1

    @property
    def output_width(self) -> int:
        return (self.input_width + 2 * self.pad_width - self.kernel_width) // self.stride_width + 1

    @property
    def input_element_count(self) -> int:
        return self.batch * self.in_channels * self.input_height * self.input_width

    @property
    def weight_element_count(self) -> int:
        return self.out_channels * self.in_channels * self.kernel_height * self.kernel_width

    @property
    def output_element_count(self) -> int:
        return self.batch * self.out_channels * self.output_height * self.output_width

    def validate(self) -> None:
        positive = (
            self.batch,
            self.in_channels,
            self.out_channels,
            self.input_height,
            self.input_width,
            self.kernel_height,
            self.kernel_width,
            self.stride_height,
            self.stride_width,
        )
        values = (*positive, self.pad_height, self.pad_width)
        for value in values:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                msg = f"convolution dimensions must be integers, got {self!r}"
                raise ValueError(msg)
        if any(value <= 0 for value in positive) or max(values) > _U32_MAX:
            msg = f"convolution dimensions/strides must be positive u32 values, got {self!r}"
            raise ValueError(msg)
        if self.output_height <= 0 or self.output_width <= 0:
            msg = f"convolution kernel exceeds the padded input, got {self!r}"
            raise ValueError(msg)
        if self.output_element_count > _MAX_ELEMENT_COUNT:
            msg = f"convolution output is too large for dispatch rounding: {self!r}"
            raise ValueError(msg)


VECTOR_ADD_SOURCE = r"""
extern "C" __attribute__((global, amdgpu_flat_work_group_size(64, 64))) void vector_add(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c,
    unsigned int n) {
  unsigned int i = __builtin_amdgcn_workitem_id_x() +
                   __builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x();
  if (i < n) c[i] = a[i] + b[i];
}
"""

_ELEMENTWISE_SOURCE = r"""
#include "chestnut_common.hip.h"

extern "C" __attribute__((global, amdgpu_flat_work_group_size(64, 64))) void elementwise(
    const AMD_ELEMENTWISE_TYPE* a, void* b_raw,
    AMD_ELEMENTWISE_TYPE* c, unsigned int n, float alpha,
    unsigned long long random_seed, unsigned long long random_offset) {
#if AMD_ELEMENTWISE_OPERATION == 14
  void* b = b_raw;
#else
  const AMD_ELEMENTWISE_TYPE* b = (const AMD_ELEMENTWISE_TYPE*)b_raw;
#endif
  (void)a;
  (void)b;
  (void)alpha;
  (void)random_seed;
  (void)random_offset;
  unsigned int i = __builtin_amdgcn_workitem_id_x() +
                   __builtin_amdgcn_workgroup_id_x() * 64U;
  if (i < n) {
#if AMD_ELEMENTWISE_OPERATION == 0 && AMD_ELEMENTWISE_INTEGER
    c[i] = a[i] + (AMD_ELEMENTWISE_TYPE)alpha * b[i];
#elif AMD_ELEMENTWISE_OPERATION == 0 && AMD_ELEMENTWISE_HALF
    c[i] = (__fp16)((float)a[i] + alpha * (float)b[i]);
#elif AMD_ELEMENTWISE_OPERATION == 0
    c[i] = a[i] + alpha * b[i];
#elif AMD_ELEMENTWISE_OPERATION == 1 && AMD_ELEMENTWISE_HALF
    c[i] = (__fp16)((float)a[i] * (float)b[i]);
#elif AMD_ELEMENTWISE_OPERATION == 1
    c[i] = a[i] * b[i];
#elif AMD_ELEMENTWISE_OPERATION == 2 && AMD_ELEMENTWISE_HALF
    c[i] = !((float)a[i] < 0.0f) ? a[i] : (__fp16)0.0f;
#elif AMD_ELEMENTWISE_OPERATION == 2
    c[i] = !(a[i] < 0.0f) ? a[i] : 0.0f;
#elif AMD_ELEMENTWISE_OPERATION == 3
    c[i] = !(b[i] <= 0.0f) ? a[i] : 0.0f;
#elif AMD_ELEMENTWISE_OPERATION == 4
    if (i == 0) {
      float total = 0.0f;
      for (unsigned int j = 0; j < n; ++j) total += a[j];
      c[0] = total;
    }
#elif AMD_ELEMENTWISE_OPERATION == 5
    c[i] = a[i] * b[0];
#elif AMD_ELEMENTWISE_OPERATION == 6
    unsigned long long row = i / AMD_MATMUL_N;
    unsigned long long column = i % AMD_MATMUL_N;
    float total = 0.0f;
    for (unsigned int j = 0; j < AMD_MATMUL_K; ++j) {
      total += a[row * (unsigned long long)AMD_MATMUL_A_STRIDE0 +
                 (unsigned long long)j * (unsigned long long)AMD_MATMUL_A_STRIDE1] *
               b[(unsigned long long)j * (unsigned long long)AMD_MATMUL_B_STRIDE0 +
                 column * (unsigned long long)AMD_MATMUL_B_STRIDE1];
    }
    c[i] = total;
#elif AMD_ELEMENTWISE_OPERATION == 7
    c[i] = a[i] + alpha * b[i % AMD_MATMUL_N];
#elif AMD_ELEMENTWISE_OPERATION == 8
    if (i < AMD_MATMUL_N) {
      float total = 0.0f;
      for (unsigned int j = 0; j < AMD_MATMUL_M; ++j) {
        total += a[(unsigned long long)j * (unsigned long long)AMD_MATMUL_A_STRIDE0 +
                   (unsigned long long)i * (unsigned long long)AMD_MATMUL_A_STRIDE1];
      }
      c[i] = total;
    }
#elif AMD_ELEMENTWISE_OPERATION == 9
    long long output_x = (long long)(i % AMD_CONV_OUTPUT_WIDTH);
    long long output_y = (long long)((i / AMD_CONV_OUTPUT_WIDTH) % AMD_CONV_OUTPUT_HEIGHT);
    long long output_channel = (long long)(
        (i / (AMD_CONV_OUTPUT_WIDTH * AMD_CONV_OUTPUT_HEIGHT)) % AMD_CONV_OUT_CHANNELS);
    long long batch = (long long)(
        i / (AMD_CONV_OUTPUT_WIDTH * AMD_CONV_OUTPUT_HEIGHT * AMD_CONV_OUT_CHANNELS));
    float total = 0.0f;
    for (long long channel = 0; channel < (long long)AMD_CONV_IN_CHANNELS; ++channel) {
      for (long long kernel_y = 0; kernel_y < (long long)AMD_CONV_KERNEL_HEIGHT; ++kernel_y) {
        for (long long kernel_x = 0; kernel_x < (long long)AMD_CONV_KERNEL_WIDTH; ++kernel_x) {
          long long input_y = output_y * (long long)AMD_CONV_STRIDE_HEIGHT + kernel_y -
                              (long long)AMD_CONV_PAD_HEIGHT;
          long long input_x = output_x * (long long)AMD_CONV_STRIDE_WIDTH + kernel_x -
                              (long long)AMD_CONV_PAD_WIDTH;
          if (input_y >= 0 && input_y < (long long)AMD_CONV_INPUT_HEIGHT &&
              input_x >= 0 && input_x < (long long)AMD_CONV_INPUT_WIDTH) {
            total += a[((batch * (long long)AMD_CONV_IN_CHANNELS + channel) *
                            (long long)AMD_CONV_INPUT_HEIGHT + input_y) *
                           (long long)AMD_CONV_INPUT_WIDTH + input_x] *
                     b[((output_channel * (long long)AMD_CONV_IN_CHANNELS + channel) *
                            (long long)AMD_CONV_KERNEL_HEIGHT + kernel_y) *
                           (long long)AMD_CONV_KERNEL_WIDTH + kernel_x];
          }
        }
      }
    }
    c[i] = total;
#elif AMD_ELEMENTWISE_OPERATION == 10
    long long output_x = (long long)(i % AMD_CONV_OUTPUT_WIDTH);
    long long output_y = (long long)((i / AMD_CONV_OUTPUT_WIDTH) % AMD_CONV_OUTPUT_HEIGHT);
    long long output_channel = (long long)(
        (i / (AMD_CONV_OUTPUT_WIDTH * AMD_CONV_OUTPUT_HEIGHT)) % AMD_CONV_OUT_CHANNELS);
    long long batch = (long long)(
        i / (AMD_CONV_OUTPUT_WIDTH * AMD_CONV_OUTPUT_HEIGHT * AMD_CONV_OUT_CHANNELS));
    float best = -__builtin_inff();
    bool has_best = false;
    for (long long kernel_y = 0; kernel_y < (long long)AMD_CONV_KERNEL_HEIGHT; ++kernel_y) {
      for (long long kernel_x = 0; kernel_x < (long long)AMD_CONV_KERNEL_WIDTH; ++kernel_x) {
        long long input_y = output_y * (long long)AMD_CONV_STRIDE_HEIGHT + kernel_y -
                            (long long)AMD_CONV_PAD_HEIGHT;
        long long input_x = output_x * (long long)AMD_CONV_STRIDE_WIDTH + kernel_x -
                            (long long)AMD_CONV_PAD_WIDTH;
        if (input_y >= 0 && input_y < (long long)AMD_CONV_INPUT_HEIGHT &&
            input_x >= 0 && input_x < (long long)AMD_CONV_INPUT_WIDTH) {
          float value = a[((batch * (long long)AMD_CONV_IN_CHANNELS + output_channel) *
                               (long long)AMD_CONV_INPUT_HEIGHT + input_y) *
                              (long long)AMD_CONV_INPUT_WIDTH + input_x];
          if (!has_best || value > best || (value != value && best == best)) {
            best = value;
            has_best = true;
          }
        }
      }
    }
    c[i] = best;
#elif AMD_ELEMENTWISE_OPERATION == 11
    unsigned long long output_channel =
        (i / (AMD_CONV_OUTPUT_WIDTH * AMD_CONV_OUTPUT_HEIGHT)) % AMD_CONV_OUT_CHANNELS;
    unsigned long long batch =
        i / (AMD_CONV_OUTPUT_WIDTH * AMD_CONV_OUTPUT_HEIGHT * AMD_CONV_OUT_CHANNELS);
    float total = 0.0f;
    for (unsigned long long input_y = 0; input_y < (unsigned long long)AMD_CONV_INPUT_HEIGHT;
         ++input_y) {
      for (unsigned long long input_x = 0; input_x < (unsigned long long)AMD_CONV_INPUT_WIDTH;
           ++input_x) {
        total += a[((batch * (unsigned long long)AMD_CONV_IN_CHANNELS + output_channel) *
                        (unsigned long long)AMD_CONV_INPUT_HEIGHT + input_y) *
                       (unsigned long long)AMD_CONV_INPUT_WIDTH + input_x];
      }
    }
    c[i] = total / (float)((unsigned long long)AMD_CONV_INPUT_HEIGHT *
                           (unsigned long long)AMD_CONV_INPUT_WIDTH);
#elif AMD_ELEMENTWISE_OPERATION == 12
    const float* weight = b;
    const float* bias = b + AMD_CONV_IN_CHANNELS;
    const float* running_mean = b + 2 * AMD_CONV_IN_CHANNELS;
    const float* running_var = b + 3 * AMD_CONV_IN_CHANNELS;
    unsigned long long input_x = i % AMD_CONV_OUTPUT_WIDTH;
    unsigned long long input_y = (i / AMD_CONV_OUTPUT_WIDTH) % AMD_CONV_OUTPUT_HEIGHT;
    unsigned long long channel =
        (i / (AMD_CONV_OUTPUT_WIDTH * AMD_CONV_OUTPUT_HEIGHT)) % AMD_CONV_OUT_CHANNELS;
    unsigned long long batch =
        i / (AMD_CONV_OUTPUT_WIDTH * AMD_CONV_OUTPUT_HEIGHT * AMD_CONV_OUT_CHANNELS);
    unsigned long long input_index =
        ((batch * (unsigned long long)AMD_CONV_IN_CHANNELS + channel) *
             (unsigned long long)AMD_CONV_INPUT_HEIGHT + input_y) *
            (unsigned long long)AMD_CONV_INPUT_WIDTH + input_x;
    c[i] = weight[channel] * (a[input_index] - running_mean[channel]) /
               __builtin_sqrtf(running_var[channel] + alpha) + bias[channel];
#elif AMD_ELEMENTWISE_OPERATION == 13
    c[i] = 1.0f / __builtin_sqrtf(a[i]);
#elif AMD_ELEMENTWISE_OPERATION == 14
    long long output_x = (long long)(i % AMD_CONV_OUTPUT_WIDTH);
    long long output_y = (long long)((i / AMD_CONV_OUTPUT_WIDTH) % AMD_CONV_OUTPUT_HEIGHT);
    long long output_channel = (long long)(
        (i / (AMD_CONV_OUTPUT_WIDTH * AMD_CONV_OUTPUT_HEIGHT)) % AMD_CONV_OUT_CHANNELS);
    long long batch = (long long)(
        i / (AMD_CONV_OUTPUT_WIDTH * AMD_CONV_OUTPUT_HEIGHT * AMD_CONV_OUT_CHANNELS));
    float best = -__builtin_inff();
    long long best_index = 0;
    bool has_best = false;
    for (long long kernel_y = 0; kernel_y < (long long)AMD_CONV_KERNEL_HEIGHT; ++kernel_y) {
      for (long long kernel_x = 0; kernel_x < (long long)AMD_CONV_KERNEL_WIDTH; ++kernel_x) {
        long long input_y = output_y * (long long)AMD_CONV_STRIDE_HEIGHT + kernel_y -
                            (long long)AMD_CONV_PAD_HEIGHT;
        long long input_x = output_x * (long long)AMD_CONV_STRIDE_WIDTH + kernel_x -
                            (long long)AMD_CONV_PAD_WIDTH;
        if (input_y >= 0 && input_y < (long long)AMD_CONV_INPUT_HEIGHT &&
            input_x >= 0 && input_x < (long long)AMD_CONV_INPUT_WIDTH) {
          long long input_index =
              ((batch * (long long)AMD_CONV_IN_CHANNELS + output_channel) *
                   (long long)AMD_CONV_INPUT_HEIGHT + input_y) *
                  (long long)AMD_CONV_INPUT_WIDTH + input_x;
          float value = a[input_index];
          if (!has_best || value > best || (value != value && best == best)) {
            best = value;
            best_index = input_y * (long long)AMD_CONV_INPUT_WIDTH + input_x;
            has_best = true;
          }
        }
      }
    }
    c[i] = best;
    ((long long*)b)[i] = best_index;
#elif AMD_ELEMENTWISE_OPERATION == 15
    unsigned long long z = chestnut_splitmix64(random_seed + random_offset + i);
    c[i] = (z >> 40) * 0x1.0p-24f;
#elif AMD_ELEMENTWISE_OPERATION == 16
    unsigned long long z1 = chestnut_splitmix64(random_seed + random_offset + 2ULL * i);
    unsigned long long z2 = chestnut_splitmix64(random_seed + random_offset + 2ULL * i + 1ULL);
    float u1 = 1.0f - (z1 >> 40) * 0x1.0p-24f;
    float u2 = (z2 >> 40) * 0x1.0p-24f;
    c[i] = __builtin_sqrtf(-2.0f * __builtin_logf(u1)) *
           __builtin_cosf(6.283185307179586f * u2);
#elif AMD_ELEMENTWISE_OPERATION == 17
    long long input_x = (long long)(i % AMD_CONV_INPUT_WIDTH);
    long long input_y = (long long)((i / AMD_CONV_INPUT_WIDTH) % AMD_CONV_INPUT_HEIGHT);
    long long channel = (long long)(
        (i / (AMD_CONV_INPUT_WIDTH * AMD_CONV_INPUT_HEIGHT)) % AMD_CONV_IN_CHANNELS);
    long long batch = (long long)(
        i / (AMD_CONV_INPUT_WIDTH * AMD_CONV_INPUT_HEIGHT * AMD_CONV_IN_CHANNELS));
    float total = 0.0f;
    for (long long output_channel = 0; output_channel < (long long)AMD_CONV_OUT_CHANNELS;
         ++output_channel) {
      for (long long kernel_y = 0; kernel_y < (long long)AMD_CONV_KERNEL_HEIGHT; ++kernel_y) {
        long long scaled_y = input_y + (long long)AMD_CONV_PAD_HEIGHT - kernel_y;
        if (scaled_y < 0 || scaled_y % (long long)AMD_CONV_STRIDE_HEIGHT != 0) continue;
        long long output_y = scaled_y / (long long)AMD_CONV_STRIDE_HEIGHT;
        if (output_y >= (long long)AMD_CONV_OUTPUT_HEIGHT) continue;
        for (long long kernel_x = 0; kernel_x < (long long)AMD_CONV_KERNEL_WIDTH; ++kernel_x) {
          long long scaled_x = input_x + (long long)AMD_CONV_PAD_WIDTH - kernel_x;
          if (scaled_x < 0 || scaled_x % (long long)AMD_CONV_STRIDE_WIDTH != 0) continue;
          long long output_x = scaled_x / (long long)AMD_CONV_STRIDE_WIDTH;
          if (output_x >= (long long)AMD_CONV_OUTPUT_WIDTH) continue;
          total += a[((batch * (long long)AMD_CONV_OUT_CHANNELS + output_channel) *
                          (long long)AMD_CONV_OUTPUT_HEIGHT + output_y) *
                         (long long)AMD_CONV_OUTPUT_WIDTH + output_x] *
                   b[((output_channel * (long long)AMD_CONV_IN_CHANNELS + channel) *
                          (long long)AMD_CONV_KERNEL_HEIGHT + kernel_y) *
                         (long long)AMD_CONV_KERNEL_WIDTH + kernel_x];
        }
      }
    }
    c[i] = total;
#elif AMD_ELEMENTWISE_OPERATION == 18
    long long kernel_x = (long long)(i % AMD_CONV_KERNEL_WIDTH);
    long long kernel_y = (long long)((i / AMD_CONV_KERNEL_WIDTH) % AMD_CONV_KERNEL_HEIGHT);
    long long channel = (long long)(
        (i / (AMD_CONV_KERNEL_WIDTH * AMD_CONV_KERNEL_HEIGHT)) % AMD_CONV_IN_CHANNELS);
    long long output_channel = (long long)(
        i / (AMD_CONV_KERNEL_WIDTH * AMD_CONV_KERNEL_HEIGHT * AMD_CONV_IN_CHANNELS));
    float total = 0.0f;
    for (long long batch = 0; batch < (long long)AMD_CONV_BATCH; ++batch) {
      for (long long output_y = 0; output_y < (long long)AMD_CONV_OUTPUT_HEIGHT; ++output_y) {
        long long input_y = output_y * (long long)AMD_CONV_STRIDE_HEIGHT + kernel_y -
                            (long long)AMD_CONV_PAD_HEIGHT;
        if (input_y < 0 || input_y >= (long long)AMD_CONV_INPUT_HEIGHT) continue;
        for (long long output_x = 0; output_x < (long long)AMD_CONV_OUTPUT_WIDTH; ++output_x) {
          long long input_x = output_x * (long long)AMD_CONV_STRIDE_WIDTH + kernel_x -
                              (long long)AMD_CONV_PAD_WIDTH;
          if (input_x < 0 || input_x >= (long long)AMD_CONV_INPUT_WIDTH) continue;
          total += a[((batch * (long long)AMD_CONV_OUT_CHANNELS + output_channel) *
                          (long long)AMD_CONV_OUTPUT_HEIGHT + output_y) *
                         (long long)AMD_CONV_OUTPUT_WIDTH + output_x] *
                   b[((batch * (long long)AMD_CONV_IN_CHANNELS + channel) *
                          (long long)AMD_CONV_INPUT_HEIGHT + input_y) *
                         (long long)AMD_CONV_INPUT_WIDTH + input_x];
        }
      }
    }
    c[i] = total;
#elif AMD_ELEMENTWISE_OPERATION == 19
    // Gather form: each input element sums the gradients of every window that chose it.
    long long input_x = (long long)(i % AMD_CONV_INPUT_WIDTH);
    long long input_y = (long long)((i / AMD_CONV_INPUT_WIDTH) % AMD_CONV_INPUT_HEIGHT);
    long long plane = (long long)(i / (AMD_CONV_INPUT_WIDTH * AMD_CONV_INPUT_HEIGHT));
    long long target = input_y * (long long)AMD_CONV_INPUT_WIDTH + input_x;
    const long long* indices = (const long long*)b;
    float total = 0.0f;
    for (long long output_y = 0; output_y < (long long)AMD_CONV_OUTPUT_HEIGHT; ++output_y) {
      long long start_y =
          output_y * (long long)AMD_CONV_STRIDE_HEIGHT - (long long)AMD_CONV_PAD_HEIGHT;
      if (input_y < start_y || input_y >= start_y + (long long)AMD_CONV_KERNEL_HEIGHT) continue;
      for (long long output_x = 0; output_x < (long long)AMD_CONV_OUTPUT_WIDTH; ++output_x) {
        long long start_x =
            output_x * (long long)AMD_CONV_STRIDE_WIDTH - (long long)AMD_CONV_PAD_WIDTH;
        if (input_x < start_x || input_x >= start_x + (long long)AMD_CONV_KERNEL_WIDTH) continue;
        long long output_index =
            (plane * (long long)AMD_CONV_OUTPUT_HEIGHT + output_y) *
                (long long)AMD_CONV_OUTPUT_WIDTH + output_x;
        if (indices[output_index] == target) total += a[output_index];
      }
    }
    c[i] = total;
#elif AMD_ELEMENTWISE_OPERATION == 20
    // One thread per channel writes [mean | biased variance], two passes for stability.
    if (i < AMD_CONV_IN_CHANNELS) {
      const unsigned long long plane_size =
          (unsigned long long)AMD_CONV_INPUT_HEIGHT * (unsigned long long)AMD_CONV_INPUT_WIDTH;
      const float count = (float)((unsigned long long)AMD_CONV_BATCH * plane_size);
      float total = 0.0f;
      for (unsigned long long batch = 0; batch < (unsigned long long)AMD_CONV_BATCH; ++batch) {
        unsigned long long base =
            (batch * (unsigned long long)AMD_CONV_IN_CHANNELS + (unsigned long long)i) * plane_size;
#pragma unroll 1
        for (unsigned long long j = 0; j < plane_size; ++j) total += a[base + j];
      }
      float mean = total / count;
      float squares = 0.0f;
      for (unsigned long long batch = 0; batch < (unsigned long long)AMD_CONV_BATCH; ++batch) {
        unsigned long long base =
            (batch * (unsigned long long)AMD_CONV_IN_CHANNELS + (unsigned long long)i) * plane_size;
#pragma unroll 1
        for (unsigned long long j = 0; j < plane_size; ++j) {
          float centered = a[base + j] - mean;
          squares += centered * centered;
        }
      }
      c[i] = mean;
      c[AMD_CONV_IN_CHANNELS + i] = squares / count;
    }
#elif AMD_ELEMENTWISE_OPERATION == 21
    // The caller prefills c with [mean | inverse std]; each channel's thread reads its two
    // slots before replacing them with [sum(dy) | sum(dy * x_hat)].
    if (i < AMD_CONV_IN_CHANNELS) {
      const unsigned long long plane_size =
          (unsigned long long)AMD_CONV_INPUT_HEIGHT * (unsigned long long)AMD_CONV_INPUT_WIDTH;
      float mean = c[i];
      float inverse_std = c[AMD_CONV_IN_CHANNELS + i];
      float grad_total = 0.0f;
      float grad_dot = 0.0f;
      for (unsigned long long batch = 0; batch < (unsigned long long)AMD_CONV_BATCH; ++batch) {
        unsigned long long base =
            (batch * (unsigned long long)AMD_CONV_IN_CHANNELS + (unsigned long long)i) * plane_size;
#pragma unroll 1
        for (unsigned long long j = 0; j < plane_size; ++j) {
          float grad = a[base + j];
          grad_total += grad;
          grad_dot += grad * (b[base + j] - mean);
        }
      }
      c[i] = grad_total;
      c[AMD_CONV_IN_CHANNELS + i] = grad_dot * inverse_std;
    }
#elif AMD_ELEMENTWISE_OPERATION == 22
    unsigned int channel =
        (i / (AMD_CONV_INPUT_HEIGHT * AMD_CONV_INPUT_WIDTH)) % AMD_CONV_IN_CHANNELS;
    c[i] = a[i] * b[channel] + b[AMD_CONV_IN_CHANNELS + channel];
#elif AMD_ELEMENTWISE_OPERATION == 23
    c[i] = a[i / (AMD_CONV_INPUT_HEIGHT * AMD_CONV_INPUT_WIDTH)] * alpha;
#else
#error "Unsupported AMD elementwise operation"
#endif
  }
}
"""
_VECTOR_FLOAT_COUNT = 256
_VECTOR_BYTES = _VECTOR_FLOAT_COUNT * 4
_FLOAT_BYTES = 4
_LOCAL_THREADS = 64
_DEFAULT_TIMEOUT_SECONDS = 1.0
_DEFAULT_COMPLETION_VALUE = 1
_MAX_ELEMENT_COUNT = _U32_MAX & -_LOCAL_THREADS
_WORKGROUP_SIZE_KERNARG_OFFSET = 0x2C
_MIN_KERNARG_SIZE = _WORKGROUP_SIZE_KERNARG_OFFSET + 3 * _DWORD_SIZE
_EXPLICIT_KERNARG_SIZE = struct.calcsize("<QQQIfQQ")
_OperationSpec = AmdMatmulSpec | AmdConvSpec | AmdRandomSpec


def _same_size(_spec: object, element_count: int) -> tuple[int, int]:
    return element_count, element_count


@dataclass(frozen=True, slots=True)
class _Operation:
    code: int
    spec: type[_OperationSpec] | None = None
    inputs: "Callable[[Any, int], tuple[int, int]]" = _same_size
    elements: "Callable[[Any], int] | None" = None
    unary: bool = False
    dtypes: frozenset[AmdElementwiseDType] = frozenset({AmdElementwiseDType.FP32})
    reduces: bool = False
    in_place: bool = True


def _matmul_output(spec: AmdMatmulSpec) -> int:
    return spec.output_element_count


def _conv_output(spec: AmdConvSpec) -> int:
    return spec.output_element_count


def _conv_unary(spec: AmdConvSpec, _count: int) -> tuple[int, int]:
    return spec.input_element_count, spec.input_element_count


def _channel_pair(spec: AmdConvSpec) -> int:
    return 2 * spec.in_channels


_FLOAT_DTYPES = frozenset({AmdElementwiseDType.FP32, AmdElementwiseDType.FP16})

_OPERATIONS: dict[AmdElementwiseOperation, _Operation] = {
    AmdElementwiseOperation.ADD: _Operation(0, dtypes=_FLOAT_DTYPES | {AmdElementwiseDType.INT64}),
    AmdElementwiseOperation.MUL: _Operation(1, dtypes=_FLOAT_DTYPES),
    AmdElementwiseOperation.RELU: _Operation(2, unary=True, dtypes=_FLOAT_DTYPES),
    AmdElementwiseOperation.THRESHOLD_BACKWARD: _Operation(3),
    AmdElementwiseOperation.SUM: _Operation(4, unary=True, reduces=True),
    AmdElementwiseOperation.SCALAR_MUL: _Operation(5, inputs=lambda _spec, count: (count, 1)),
    AmdElementwiseOperation.MATMUL: _Operation(
        6,
        AmdMatmulSpec,
        lambda spec, _count: (spec.input_a_element_count, spec.input_b_element_count),
        _matmul_output,
        in_place=False,
    ),
    AmdElementwiseOperation.ROW_ADD: _Operation(
        7,
        AmdMatmulSpec,
        lambda spec, _count: (spec.output_element_count, spec.n),
        _matmul_output,
    ),
    AmdElementwiseOperation.COLUMN_SUM: _Operation(
        8,
        AmdMatmulSpec,
        lambda spec, _count: (spec.input_a_element_count, spec.input_a_element_count),
        lambda spec: spec.n,
        unary=True,
    ),
    AmdElementwiseOperation.CONV2D: _Operation(
        9,
        AmdConvSpec,
        lambda spec, _count: (spec.input_element_count, spec.weight_element_count),
        _conv_output,
    ),
    AmdElementwiseOperation.MAX_POOL: _Operation(
        10, AmdConvSpec, _conv_unary, _conv_output, unary=True
    ),
    AmdElementwiseOperation.AVG_POOL: _Operation(
        11, AmdConvSpec, _conv_unary, _conv_output, unary=True
    ),
    AmdElementwiseOperation.BATCH_NORM: _Operation(
        12,
        AmdConvSpec,
        lambda spec, _count: (spec.input_element_count, 4 * spec.in_channels),
        _conv_output,
    ),
    AmdElementwiseOperation.RSQRT: _Operation(13, unary=True),
    AmdElementwiseOperation.MAX_POOL_WITH_INDICES: _Operation(
        14,
        AmdConvSpec,
        lambda spec, _count: (spec.input_element_count, 2 * spec.output_element_count),
        _conv_output,
    ),
    AmdElementwiseOperation.RANDOM_UNIFORM: _Operation(15, AmdRandomSpec, unary=True),
    AmdElementwiseOperation.RANDOM_NORMAL: _Operation(16, AmdRandomSpec, unary=True),
    AmdElementwiseOperation.CONV2D_BACKWARD_INPUT: _Operation(
        17,
        AmdConvSpec,
        lambda spec, _count: (spec.output_element_count, spec.weight_element_count),
        lambda spec: spec.input_element_count,
        in_place=False,
    ),
    AmdElementwiseOperation.CONV2D_BACKWARD_WEIGHT: _Operation(
        18,
        AmdConvSpec,
        lambda spec, _count: (spec.output_element_count, spec.input_element_count),
        lambda spec: spec.weight_element_count,
        in_place=False,
    ),
    AmdElementwiseOperation.MAX_POOL_BACKWARD: _Operation(
        19,
        AmdConvSpec,
        lambda spec, _count: (spec.output_element_count, 2 * spec.output_element_count),
        lambda spec: spec.input_element_count,
        in_place=False,
    ),
    AmdElementwiseOperation.BATCH_NORM_STATS: _Operation(
        20, AmdConvSpec, _conv_unary, _channel_pair, unary=True, in_place=False
    ),
    AmdElementwiseOperation.BATCH_NORM_BACKWARD_REDUCE: _Operation(
        21,
        AmdConvSpec,
        lambda spec, _count: (spec.input_element_count, spec.input_element_count),
        _channel_pair,
        in_place=False,
    ),
    AmdElementwiseOperation.CHANNEL_AFFINE: _Operation(
        22,
        AmdConvSpec,
        lambda spec, _count: (spec.input_element_count, 2 * spec.in_channels),
        lambda spec: spec.input_element_count,
    ),
    AmdElementwiseOperation.PLANE_BROADCAST: _Operation(
        23,
        AmdConvSpec,
        lambda spec, _count: (spec.batch * spec.in_channels,) * 2,
        lambda spec: spec.input_element_count,
        unary=True,
        in_place=False,
    ),
}


def _operation(operation: AmdElementwiseOperation, dtype: AmdElementwiseDType) -> _Operation:
    if not isinstance(operation, AmdElementwiseOperation):
        msg = f"Unsupported AMD elementwise operation: {operation!r}"
        raise TypeError(msg)
    if not isinstance(dtype, AmdElementwiseDType):
        msg = f"Unsupported elementwise dtype: {dtype!r}"
        raise TypeError(msg)
    info = _OPERATIONS[operation]
    if dtype not in info.dtypes:
        msg = f"{dtype.name} is not supported for {operation.name}"
        raise ValueError(msg)
    return info


def _implied_element_count(operation: AmdElementwiseOperation, spec: object) -> int:
    info = _operation(operation, AmdElementwiseDType.FP32)
    if info.spec is None or info.elements is None:
        msg = f"{operation.name} does not derive its element count from a spec"
        raise ValueError(msg)
    if not isinstance(spec, info.spec):
        msg = f"{operation.name} requires an {info.spec.__name__}"
        raise TypeError(msg)
    spec.validate()
    return info.elements(spec)


def _matmul_defines(spec: AmdMatmulSpec) -> str:
    return (
        f"#define AMD_MATMUL_M {spec.m}U\n"
        f"#define AMD_MATMUL_K {spec.k}U\n"
        f"#define AMD_MATMUL_N {spec.n}U\n"
        f"#define AMD_MATMUL_A_STRIDE0 {spec.a_stride0}U\n"
        f"#define AMD_MATMUL_A_STRIDE1 {spec.a_stride1}U\n"
        f"#define AMD_MATMUL_B_STRIDE0 {spec.b_stride0}U\n"
        f"#define AMD_MATMUL_B_STRIDE1 {spec.b_stride1}U\n"
    )


def _conv_defines(spec: AmdConvSpec) -> str:
    return (
        f"#define AMD_CONV_BATCH {spec.batch}U\n"
        f"#define AMD_CONV_IN_CHANNELS {spec.in_channels}U\n"
        f"#define AMD_CONV_OUT_CHANNELS {spec.out_channels}U\n"
        f"#define AMD_CONV_INPUT_HEIGHT {spec.input_height}U\n"
        f"#define AMD_CONV_INPUT_WIDTH {spec.input_width}U\n"
        f"#define AMD_CONV_KERNEL_HEIGHT {spec.kernel_height}U\n"
        f"#define AMD_CONV_KERNEL_WIDTH {spec.kernel_width}U\n"
        f"#define AMD_CONV_STRIDE_HEIGHT {spec.stride_height}U\n"
        f"#define AMD_CONV_STRIDE_WIDTH {spec.stride_width}U\n"
        f"#define AMD_CONV_PAD_HEIGHT {spec.pad_height}U\n"
        f"#define AMD_CONV_PAD_WIDTH {spec.pad_width}U\n"
        f"#define AMD_CONV_OUTPUT_HEIGHT {spec.output_height}U\n"
        f"#define AMD_CONV_OUTPUT_WIDTH {spec.output_width}U\n"
    )


def _elementwise_kernel_source(
    operation: AmdElementwiseOperation,
    matmul_spec: AmdMatmulSpec | None = None,
    conv_spec: AmdConvSpec | None = None,
    dtype: AmdElementwiseDType = AmdElementwiseDType.FP32,
) -> str:
    info = _operation(operation, dtype)
    defines = (
        f"#define AMD_ELEMENTWISE_TYPE {dtype.source_type}\n"
        f"#define AMD_ELEMENTWISE_OPERATION {info.code}\n"
        f"#define AMD_ELEMENTWISE_INTEGER {int(dtype is AmdElementwiseDType.INT64)}\n"
        f"#define AMD_ELEMENTWISE_HALF {int(dtype is AmdElementwiseDType.FP16)}\n"
    )
    if info.spec is AmdMatmulSpec:
        if matmul_spec is None:
            msg = f"{operation.name} requires a matmul_spec"
            raise ValueError(msg)
        matmul_spec.validate()
        defines += _matmul_defines(matmul_spec)
    elif info.spec is AmdConvSpec:
        if conv_spec is None:
            msg = f"{operation.name} requires a conv_spec"
            raise ValueError(msg)
        conv_spec.validate()
        defines += _conv_defines(conv_spec)
    elif matmul_spec is not None:
        msg = f"matmul_spec is not valid for {operation.name}"
        raise ValueError(msg)
    if info.spec is not AmdConvSpec and conv_spec is not None:
        msg = f"conv_spec is not valid for {operation.name}"
        raise ValueError(msg)
    return defines + _ELEMENTWISE_SOURCE


@functools.lru_cache(maxsize=16)
def _compile_elementwise_kernel(
    operation: AmdElementwiseOperation,
    arch: str,
    _comgr_version: tuple[int, int],
    matmul_spec: AmdMatmulSpec | None = None,
    conv_spec: AmdConvSpec | None = None,
    dtype: AmdElementwiseDType = AmdElementwiseDType.FP32,
) -> AmdKernelImage:
    source = _elementwise_kernel_source(operation, matmul_spec, conv_spec, dtype)
    return load_hsaco(compile_hip(source, arch=arch))


def _elementwise_kernel(
    operation: AmdElementwiseOperation,
    arch: str,
    matmul_spec: AmdMatmulSpec | None = None,
    conv_spec: AmdConvSpec | None = None,
    dtype: AmdElementwiseDType = AmdElementwiseDType.FP32,
) -> AmdKernelImage:
    return _compile_elementwise_kernel(
        operation, arch, comgr_version(), matmul_spec, conv_spec, dtype
    )


def _validate_buffer_range(
    name: str,
    virtual_address: int,
    element_count: int,
    element_size: int = 4,
) -> None:
    if (
        isinstance(virtual_address, bool)
        or not isinstance(virtual_address, int)
        or not VIRTUAL_ADDRESS_BASE <= virtual_address < VIRTUAL_ADDRESS_LIMIT
    ):
        msg = f"{name} must be a gfx1200 virtual address, got {virtual_address!r}"
        raise ValueError(msg)
    if virtual_address % element_size:
        msg = f"{name} 0x{virtual_address:X} must be aligned to {element_size} bytes"
        raise ValueError(msg)
    byte_count = element_count * element_size
    if byte_count > VIRTUAL_ADDRESS_LIMIT - virtual_address:
        msg = f"{name} range at 0x{virtual_address:X} exceeds the gfx1200 VM aperture"
        raise ValueError(msg)


def _validate_element_count(element_count: int) -> None:
    if (
        isinstance(element_count, bool)
        or not isinstance(element_count, int)
        or not 0 < element_count <= _MAX_ELEMENT_COUNT
    ):
        msg = (
            "element_count must be a positive u32 no greater than "
            f"{_MAX_ELEMENT_COUNT} for 64-thread dispatch rounding, got {element_count!r}"
        )
        raise ValueError(msg)


def _reject_partial_overlap(
    info: _Operation,
    output: MemorySpan,
    name: str,
    source: MemorySpan,
) -> None:
    if output.overlaps(source) and (not info.in_place or output.va != source.va):
        msg = f"output_va may equal {name} for in-place execution but must not partially overlap it"
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class _Operands:
    input_b_va: int
    input_a_count: int
    input_b_count: int
    output_count: int


def _check_spec(
    operation: AmdElementwiseOperation,
    info: _Operation,
    spec_type: type[_OperationSpec],
    spec: object,
    argument: str,
) -> bool:
    if info.spec is spec_type:
        if not isinstance(spec, spec_type):
            msg = f"{operation.name} requires an {spec_type.__name__}"
            raise TypeError(msg)
        spec.validate()
        return True
    if spec is not None:
        msg = f"{argument} is not valid for {operation.name}"
        raise ValueError(msg)
    return False


def _elementwise_operands(  # noqa: PLR0913, PLR0917
    operation: AmdElementwiseOperation,
    input_a_va: int,
    input_b_va: int | None,
    output_va: int,
    element_count: int,
    matmul_spec: AmdMatmulSpec | None = None,
    conv_spec: AmdConvSpec | None = None,
    dtype: AmdElementwiseDType = AmdElementwiseDType.FP32,
    random_spec: AmdRandomSpec | None = None,
) -> _Operands:
    info = _operation(operation, dtype)
    _validate_element_count(element_count)
    if (
        _check_spec(operation, info, AmdRandomSpec, random_spec, "random_spec")
        and input_a_va != output_va
    ):
        msg = f"{operation.name} uses output_va as its dummy input address"
        raise ValueError(msg)
    if info.unary:
        if input_b_va is not None:
            msg = f"input_b_va must be None for {operation.name}"
            raise ValueError(msg)
        input_b_va = input_a_va
    elif input_b_va is None:
        msg = f"input_b_va is required for {operation.name}"
        raise ValueError(msg)
    spec: object = None
    for spec_type, value, argument in (
        (AmdMatmulSpec, matmul_spec, "matmul_spec"),
        (AmdConvSpec, conv_spec, "conv_spec"),
    ):
        if _check_spec(operation, info, spec_type, value, argument):
            spec = value
            if info.elements is not None and info.elements(spec) != element_count:
                msg = f"{operation.name} output element count does not match its dimensions"
                raise ValueError(msg)
    input_a_count, input_b_count = info.inputs(spec, element_count)
    output_count = 1 if info.reduces else element_count
    element_size = dtype.element_size
    _validate_buffer_range("input_a_va", input_a_va, input_a_count, element_size)
    _validate_buffer_range("input_b_va", input_b_va, input_b_count, element_size)
    _validate_buffer_range("output_va", output_va, output_count, element_size)
    if info.reduces and output_va == input_a_va:
        msg = f"output_va must not alias input_a_va for {operation.name}"
        raise ValueError(msg)
    output_range = MemorySpan(output_va, output_count * element_size)
    _reject_partial_overlap(
        info, output_range, "input_a_va", MemorySpan(input_a_va, input_a_count * element_size)
    )
    _reject_partial_overlap(
        info, output_range, "input_b_va", MemorySpan(input_b_va, input_b_count * element_size)
    )
    return _Operands(input_b_va, input_a_count, input_b_count, output_count)


def _validate_elementwise_arguments(  # noqa: PLR0913, PLR0917
    operation: AmdElementwiseOperation,
    input_a_va: int,
    input_b_va: int | None,
    output_va: int,
    element_count: int,
    matmul_spec: AmdMatmulSpec | None = None,
    conv_spec: AmdConvSpec | None = None,
    dtype: AmdElementwiseDType = AmdElementwiseDType.FP32,
    random_spec: AmdRandomSpec | None = None,
) -> int:
    return _elementwise_operands(
        operation,
        input_a_va,
        input_b_va,
        output_va,
        element_count,
        matmul_spec,
        conv_spec,
        dtype,
        random_spec,
    ).input_b_va


def _elementwise_kernargs(  # noqa: PLR0913
    kernel: AmdKernelImage,
    *,
    input_a_va: int,
    input_b_va: int,
    output_va: int,
    element_count: int,
    alpha: float,
    random_spec: AmdRandomSpec | None,
) -> bytes:
    random_seed = random_spec.seed if random_spec is not None else 0
    random_offset = random_spec.offset if random_spec is not None else 0
    return struct.pack(
        "<QQQIfQQ",
        input_a_va,
        input_b_va,
        output_va,
        element_count,
        alpha,
        random_seed,
        random_offset,
    ).ljust(kernel.kernarg_segment_size, b"\0")


def _elementwise_global_threads(operation: AmdElementwiseOperation, element_count: int) -> int:
    if _OPERATIONS[operation].reduces:
        return _LOCAL_THREADS
    return (element_count + _LOCAL_THREADS - 1) // _LOCAL_THREADS * _LOCAL_THREADS


@dataclass(frozen=True, slots=True)
class AmdVectorResult:
    output: tuple[float, ...]
    dispatch: DispatchSpec
    wptr: int
    remaining_table_physical_addresses: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class AmdElementwiseResult:
    operation: AmdElementwiseOperation
    element_count: int
    dispatch: DispatchSpec
    wptr: int
    remaining_table_physical_addresses: tuple[int, ...]


class AmdVectorController(AmdQueueController):
    def _submit_dispatch(
        self,
        spec: DispatchSpec,
        ring_physical_address: int,
        wptr_physical_address: int,
        doorbell_bar2_byte_offset: int,
    ) -> int:
        commands = encode_dispatch(spec)
        submission = write_ring(commands, ring_dwords=_RING_DWORD_COUNT, wptr=0)
        return self._write_submission(
            submission,
            ring_physical_address,
            wptr_physical_address,
            doorbell_bar2_byte_offset,
        )

    def execute(
        self,
        kernel: AmdKernelImage,
        input_a: bytes,
        input_b: bytes,
        *,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        completion_value: int = _DEFAULT_COMPLETION_VALUE,
    ) -> AmdVectorResult:
        _validate_timeout(timeout)
        _validate_completion_value(completion_value)
        if len(input_a) != _VECTOR_BYTES or len(input_b) != _VECTOR_BYTES:
            msg = f"AMD vector-add inputs must each contain {_VECTOR_BYTES} bytes"
            raise AmdQueueStateError(msg)
        self._validate_kernel(kernel, label="vector-add", min_kernarg=_MIN_KERNARG_SIZE)
        resources = self._begin()
        try:
            pages = self._allocate_queue_pages(resources)
            image_size = align_up(len(kernel.image), PAGE_TABLE_SIZE)
            image_physical = self._allocate(resources, image_size, PAGE_TABLE_SIZE)
            a_physical, b_physical, output_physical, kernarg_physical = (
                self._allocate(resources, PAGE_TABLE_SIZE, PAGE_TABLE_SIZE) for _ in range(4)
            )

            image_virtual = self._queue_end_virtual_address
            a_virtual = image_virtual + image_size
            b_virtual = a_virtual + PAGE_TABLE_SIZE
            output_virtual = b_virtual + PAGE_TABLE_SIZE
            kernarg_virtual = output_virtual + PAGE_TABLE_SIZE
            kernargs = struct.pack(
                "<QQQI",
                a_virtual,
                b_virtual,
                output_virtual,
                _VECTOR_FLOAT_COUNT,
            ).ljust(_WORKGROUP_SIZE_KERNARG_OFFSET, b"\0")
            kernargs += struct.pack("<III", _LOCAL_THREADS, 1, 1)
            kernargs = kernargs.ljust(kernel.kernarg_segment_size, b"\0")
            plan = self._open_queue(
                resources,
                pages,
                extra_mappings=(
                    *(
                        _QueueMapping(image_virtual + offset, image_physical + offset)
                        for offset in range(0, image_size, PAGE_TABLE_SIZE)
                    ),
                    _QueueMapping(a_virtual, a_physical),
                    _QueueMapping(b_virtual, b_physical),
                    _QueueMapping(output_virtual, output_physical),
                    _QueueMapping(kernarg_virtual, kernarg_physical),
                ),
                uploads=(
                    (image_physical, kernel.image),
                    (a_physical, input_a),
                    (b_physical, input_b),
                    (output_physical, bytes(_VECTOR_BYTES)),
                    (kernarg_physical, kernargs),
                ),
            )
            spec = DispatchSpec(
                program_base=image_virtual,
                entry_point=kernel.entry_point,
                kernarg_address=kernarg_virtual,
                completion_address=self._completion_virtual_address,
                rsrc1=kernel.rsrc1,
                rsrc2=kernel.rsrc2,
                rsrc3=kernel.rsrc3,
                global_size=(_VECTOR_FLOAT_COUNT, 1, 1),
                local_size=(_LOCAL_THREADS, 1, 1),
                wave32=kernel.wave32,
                completion_value=completion_value,
            )
            wptr = self._submit_dispatch(
                spec,
                pages.ring_physical_address,
                pages.wptr_physical_address,
                plan.doorbell_bar2_byte_offset,
            )
            self._poll_value(
                pages.completion_physical_address,
                completion_value,
                timeout,
                label="PM4 dispatch completion",
            )
            output_bytes = self._vram.read(output_physical, _VECTOR_BYTES)
        finally:
            self._teardown(resources, timeout)

        return AmdVectorResult(
            output=struct.unpack(f"<{_VECTOR_FLOAT_COUNT}f", output_bytes),
            dispatch=spec,
            wptr=wptr,
            remaining_table_physical_addresses=resources.manager.table_physical_addresses,
        )

    def execute_elementwise(  # noqa: PLR0913, PLR0917
        self,
        kernel: AmdKernelImage,
        operation: AmdElementwiseOperation,
        input_a_va: int,
        input_b_va: int | None,
        output_va: int,
        element_count: int,
        *,
        alpha: float = 1.0,
        matmul_spec: AmdMatmulSpec | None = None,
        conv_spec: AmdConvSpec | None = None,
        dtype: AmdElementwiseDType = AmdElementwiseDType.FP32,
        random_spec: AmdRandomSpec | None = None,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        completion_value: int = _DEFAULT_COMPLETION_VALUE,
    ) -> AmdElementwiseResult:
        _validate_timeout(timeout)
        _validate_completion_value(completion_value)
        input_b_va = _validate_elementwise_arguments(
            operation,
            input_a_va,
            input_b_va,
            output_va,
            element_count,
            matmul_spec,
            conv_spec,
            dtype,
            random_spec,
        )
        self._validate_kernel(kernel, label="vector-add", min_kernarg=_EXPLICIT_KERNARG_SIZE)
        resources = self._begin()
        try:
            pages = self._allocate_queue_pages(resources)
            image_size = align_up(len(kernel.image), PAGE_TABLE_SIZE)
            image_physical = self._allocate(resources, image_size, PAGE_TABLE_SIZE)
            kernarg_physical = self._allocate(resources, PAGE_TABLE_SIZE, PAGE_TABLE_SIZE)

            image_virtual = self._queue_end_virtual_address
            kernarg_virtual = image_virtual + image_size
            kernargs = _elementwise_kernargs(
                kernel,
                input_a_va=input_a_va,
                input_b_va=input_b_va,
                output_va=output_va,
                element_count=element_count,
                alpha=alpha,
                random_spec=random_spec,
            )
            plan = self._open_queue(
                resources,
                pages,
                extra_mappings=(
                    *(
                        _QueueMapping(image_virtual + offset, image_physical + offset)
                        for offset in range(0, image_size, PAGE_TABLE_SIZE)
                    ),
                    _QueueMapping(kernarg_virtual, kernarg_physical),
                ),
                uploads=((image_physical, kernel.image), (kernarg_physical, kernargs)),
            )
            global_threads = _elementwise_global_threads(operation, element_count)
            spec = DispatchSpec(
                program_base=image_virtual,
                entry_point=kernel.entry_point,
                kernarg_address=kernarg_virtual,
                completion_address=self._completion_virtual_address,
                rsrc1=kernel.rsrc1,
                rsrc2=kernel.rsrc2,
                rsrc3=kernel.rsrc3,
                global_size=(global_threads, 1, 1),
                local_size=(_LOCAL_THREADS, 1, 1),
                wave32=kernel.wave32,
                completion_value=completion_value,
            )
            wptr = self._submit_dispatch(
                spec,
                pages.ring_physical_address,
                pages.wptr_physical_address,
                plan.doorbell_bar2_byte_offset,
            )
            self._poll_value(
                pages.completion_physical_address,
                completion_value,
                timeout,
                label="PM4 dispatch completion",
            )
        finally:
            self._teardown(resources, timeout)

        return AmdElementwiseResult(
            operation=operation,
            element_count=element_count,
            dispatch=spec,
            wptr=wptr,
            remaining_table_physical_addresses=resources.manager.table_physical_addresses,
        )


def _pack_input(values: "Sequence[float]", name: str) -> bytes:
    if len(values) != _VECTOR_FLOAT_COUNT:
        msg = f"{name} must contain exactly {_VECTOR_FLOAT_COUNT} floats, got {len(values)}"
        raise ValueError(msg)
    return struct.pack(f"<{_VECTOR_FLOAT_COUNT}f", *values)


def run_amd_vector_add(  # noqa: PLR0913
    session: "PciTransport",
    discovery: "AmdDiscovery",
    input_a: "Sequence[float]",
    input_b: "Sequence[float]",
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
    completion_value: int = _DEFAULT_COMPLETION_VALUE,
) -> AmdVectorResult:
    packed_a = _pack_input(input_a, "input_a")
    packed_b = _pack_input(input_b, "input_b")
    gc, nbif = _validated_instances(discovery)
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    state = read_amd_state(session, discovery, bars=prepared_bars)
    if state.boot_state is not BootState.AM_PARTIAL_BOOT_CANDIDATE:
        msg = f"AMD queue creation requires a valid partial boot, got {state.boot_state.value}"
        raise AmdQueueStateError(msg)
    health = read_amd_gfx(session, discovery, bars=prepared_bars)
    if health.reset_readiness is not AmdGfxReadiness.READY:
        blockers = ", ".join(blocker.value for blocker in health.reset_blockers)
        msg = f"AMD queue creation is not ready: {blockers}"
        raise AmdQueueStateError(msg)

    kernel = load_hsaco(compile_hip(VECTOR_ADD_SOURCE, arch="gfx1200"))
    vmid0 = read_vmid0_state(session, discovery, bars=prepared_bars)
    memory = get_bar0_page_table_memory(session, prepared_bars)
    root_physical_address = vmid0.mm_base & _PHYSICAL_ADDRESS_MASK
    carve_out = plan_amd_scratch_carve_out(
        memory,
        root_physical_address,
        vram_size=discovery.vram_size,
        bar0_size=memory.region.bar.size,
    )

    def gc_flush() -> None:
        init_gc_hub(
            session,
            discovery,
            root_physical_address,
            bars=prepared_bars,
        )
        flush_gc_tlb(
            session,
            discovery,
            bars=prepared_bars,
            timeout=timeout,
        )

    controller = AmdVectorController(
        memory,
        carve_out,
        root_physical_address=root_physical_address,
        gc=gc,
        nbif=nbif,
        vram=memory.region,
        doorbell=get_mmio_region(session, prepared_bars, 2),
        mmio=get_mmio_region(session, prepared_bars, 5),
        mc_base=read_mc_base(session, discovery, bars=prepared_bars),
        gc_flush=gc_flush,
        mm_flush=lambda: flush_mm_tlb(
            session,
            discovery,
            bars=prepared_bars,
            timeout=timeout,
        ),
    )
    return controller.execute(
        kernel,
        packed_a,
        packed_b,
        timeout=timeout,
        completion_value=completion_value,
    )


def run_amd_elementwise(  # noqa: C901, PLR0913, PLR0917
    session: "PciTransport",
    discovery: "AmdDiscovery",
    operation: AmdElementwiseOperation,
    input_a_va: int,
    input_b_va: int | None,
    output_va: int,
    element_count: int,
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
    allocator: "TLSFAllocator | None" = None,
    carve_out: "ScratchCarveOut | None" = None,
    alpha: float = 1.0,
    matmul_spec: AmdMatmulSpec | None = None,
    conv_spec: AmdConvSpec | None = None,
    dtype: AmdElementwiseDType = AmdElementwiseDType.FP32,
    random_spec: AmdRandomSpec | None = None,
    persistent_controller: "AmdPersistentVectorController | None" = None,
    wait: bool = True,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
    completion_value: int = _DEFAULT_COMPLETION_VALUE,
) -> AmdElementwiseResult:
    _validate_elementwise_arguments(
        operation,
        input_a_va,
        input_b_va,
        output_va,
        element_count,
        matmul_spec,
        conv_spec,
        dtype,
        random_spec,
    )
    if allocator is None or carve_out is None:
        msg = "generic elementwise execution requires an owned allocator and carve_out"
        raise AmdQueueStateError(msg)
    if not isinstance(wait, bool):
        msg = f"wait must be a bool, got {type(wait).__name__}"
        raise TypeError(msg)
    if persistent_controller is None and not wait:
        msg = "asynchronous execution requires a persistent controller"
        raise AmdQueueStateError(msg)
    if persistent_controller is not None:
        if persistent_controller._allocator is not allocator:  # noqa: SLF001
            msg = "persistent controller and elementwise allocator do not match"
            raise AmdQueueStateError(msg)
        if persistent_controller._vram.session is not session:  # noqa: SLF001
            msg = "persistent controller and elementwise USB session do not match"
            raise AmdQueueStateError(msg)
        if completion_value != _DEFAULT_COMPLETION_VALUE:
            msg = "persistent elementwise execution uses internal completion values"
            raise AmdQueueStateError(msg)
        kernel = _elementwise_kernel(operation, "gfx1200", matmul_spec, conv_spec, dtype)
        return persistent_controller.execute_elementwise(
            kernel,
            operation,
            input_a_va,
            input_b_va,
            output_va,
            element_count,
            alpha=alpha,
            matmul_spec=matmul_spec,
            conv_spec=conv_spec,
            dtype=dtype,
            random_spec=random_spec,
            wait=wait,
            timeout=timeout,
        )
    gc, nbif = _validated_instances(discovery)
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    state = read_amd_state(session, discovery, bars=prepared_bars)
    if state.boot_state is not BootState.AM_PARTIAL_BOOT_CANDIDATE:
        msg = f"AMD queue creation requires a valid partial boot, got {state.boot_state.value}"
        raise AmdQueueStateError(msg)
    health = read_amd_gfx(session, discovery, bars=prepared_bars)
    if health.reset_readiness is not AmdGfxReadiness.READY:
        blockers = ", ".join(blocker.value for blocker in health.reset_blockers)
        msg = f"AMD queue creation is not ready: {blockers}"
        raise AmdQueueStateError(msg)

    kernel = _elementwise_kernel(operation, "gfx1200", matmul_spec, conv_spec, dtype)
    vmid0 = read_vmid0_state(session, discovery, bars=prepared_bars)
    memory = get_bar0_page_table_memory(session, prepared_bars)
    root_physical_address = vmid0.mm_base & _PHYSICAL_ADDRESS_MASK

    def gc_flush() -> None:
        init_gc_hub(
            session,
            discovery,
            root_physical_address,
            bars=prepared_bars,
        )
        flush_gc_tlb(
            session,
            discovery,
            bars=prepared_bars,
            timeout=timeout,
        )

    controller = AmdVectorController(
        memory,
        carve_out,
        root_physical_address=root_physical_address,
        gc=gc,
        nbif=nbif,
        vram=memory.region,
        doorbell=get_mmio_region(session, prepared_bars, 2),
        mmio=get_mmio_region(session, prepared_bars, 5),
        mc_base=read_mc_base(session, discovery, bars=prepared_bars),
        gc_flush=gc_flush,
        mm_flush=lambda: flush_mm_tlb(
            session,
            discovery,
            bars=prepared_bars,
            timeout=timeout,
        ),
        allocator=allocator,
    )
    return controller.execute_elementwise(
        kernel,
        operation,
        input_a_va,
        input_b_va,
        output_va,
        element_count,
        alpha=alpha,
        matmul_spec=matmul_spec,
        conv_spec=conv_spec,
        dtype=dtype,
        random_spec=random_spec,
        timeout=timeout,
        completion_value=completion_value,
    )
