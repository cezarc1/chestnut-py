import functools
import math
import struct
from dataclasses import dataclass, replace
from enum import IntEnum

from chestnut_runtime.amd_compiler import AmdKernelImage, comgr_version, compile_hip, load_hsaco
from chestnut_runtime.amd_generic import AmdGenericOperand
from chestnut_runtime.amd_vector import AmdElementwiseDType, _validate_buffer_range

AMD_REDUCE_MAX_RANK = 6
AMD_REDUCE_LOCAL_THREADS = 256
AMD_REDUCE_LDS_BYTES = 4096

_KERNARG_FORMAT = "<4Q2q4I6I6q6q"
AMD_REDUCE_KERNARG_SIZE = struct.calcsize(_KERNARG_FORMAT)

_U32_MAX = 0xFFFFFFFF
_MAX_WORKGROUPS = _U32_MAX // AMD_REDUCE_LOCAL_THREADS
_SPLIT_EXTENT_THRESHOLD = 4096
_SPLIT_MIN_OUTPUT_WGS = 64
_SPLIT_TARGET_CHUNK = 2048
_SPLIT_MAX_SPLITS = 256
_SPLIT_MAX_TOTAL_WGS = 4096
_FLOATING = frozenset(
    {AmdElementwiseDType.FP32, AmdElementwiseDType.FP16, AmdElementwiseDType.BF16}
)


class AmdReduceOperation(IntEnum):
    SUM = 0
    SUM_PARTIAL = 1
    SUM_COMBINE = 2
    AMAX = 3
    AMIN = 4
    ARGMAX = 5
    ARGMIN = 6
    ARGMAX_PARTIAL = 7
    ARGMIN_PARTIAL = 8
    ARGMAX_COMBINE = 9
    ARGMIN_COMBINE = 10
    PROD = 11


_NONEMPTY_OPS = frozenset(
    {
        AmdReduceOperation.AMAX,
        AmdReduceOperation.AMIN,
        AmdReduceOperation.ARGMAX,
        AmdReduceOperation.ARGMIN,
        AmdReduceOperation.ARGMAX_PARTIAL,
        AmdReduceOperation.ARGMIN_PARTIAL,
        AmdReduceOperation.ARGMAX_COMBINE,
        AmdReduceOperation.ARGMIN_COMBINE,
    }
)
_PARTIAL_OPS = frozenset(
    {
        AmdReduceOperation.SUM_PARTIAL,
        AmdReduceOperation.ARGMAX_PARTIAL,
        AmdReduceOperation.ARGMIN_PARTIAL,
    }
)
_ARG_PARTIAL_OPS = frozenset({AmdReduceOperation.ARGMAX_PARTIAL, AmdReduceOperation.ARGMIN_PARTIAL})
_ARG_COMBINE_OPS = frozenset({AmdReduceOperation.ARGMAX_COMBINE, AmdReduceOperation.ARGMIN_COMBINE})
_ARG_FINAL_OPS = frozenset(
    {
        AmdReduceOperation.ARGMAX,
        AmdReduceOperation.ARGMIN,
        AmdReduceOperation.ARGMAX_COMBINE,
        AmdReduceOperation.ARGMIN_COMBINE,
    }
)


@dataclass(frozen=True, slots=True)
class AmdReduceSpec:
    operation: AmdReduceOperation
    sizes: tuple[int, ...]
    output: AmdGenericOperand
    source: AmdGenericOperand
    extent: int
    stride: int
    splits: int = 1
    out_aux_va: int = 0
    in1_va: int = 0

    @property
    def output_elements(self) -> int:
        return math.prod(self.sizes) if self.sizes else 1


def recommend_reduce_splits(output_elements: int, extent: int) -> int:
    if extent <= _SPLIT_EXTENT_THRESHOLD or output_elements >= _SPLIT_MIN_OUTPUT_WGS:
        return 1
    max_for_grid = max(1, _SPLIT_MAX_TOTAL_WGS // max(output_elements, 1))
    desired = (extent + _SPLIT_TARGET_CHUNK - 1) // _SPLIT_TARGET_CHUNK
    splits = min(_SPLIT_MAX_SPLITS, max_for_grid, desired)
    if splits <= 1:
        return 1
    chunk = (extent + splits - 1) // splits
    return (extent + chunk - 1) // chunk


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _span(sizes: tuple[int, ...], strides: tuple[int, ...]) -> int:
    return 1 + sum((size - 1) * stride for size, stride in zip(sizes, strides, strict=True))


def reduce_compute_dtype(spec: AmdReduceSpec) -> AmdElementwiseDType:
    if spec.operation in {AmdReduceOperation.SUM_PARTIAL, AmdReduceOperation.SUM_COMBINE}:
        return AmdElementwiseDType.FP32
    if spec.operation in (_ARG_FINAL_OPS | _ARG_PARTIAL_OPS):
        return (
            AmdElementwiseDType.FP32
            if spec.source.dtype in _FLOATING
            else AmdElementwiseDType.INT64
        )
    if spec.source.dtype in _FLOATING or spec.output.dtype in _FLOATING:
        return AmdElementwiseDType.FP32
    return AmdElementwiseDType.INT64


def _check_operand(name: str, operand: AmdGenericOperand, rank: int) -> None:
    if not isinstance(operand, AmdGenericOperand):
        msg = f"reduce {name} must be an AmdGenericOperand, got {operand!r}"
        raise TypeError(msg)
    if not isinstance(operand.dtype, AmdElementwiseDType):
        msg = f"reduce {name} has unsupported dtype {operand.dtype!r}"
        raise TypeError(msg)
    if len(operand.strides) != rank or not all(
        _is_int(stride) and 0 <= stride <= _U32_MAX for stride in operand.strides
    ):
        msg = f"reduce {name} needs {rank} nonnegative u32 strides, got {operand.strides!r}"
        raise ValueError(msg)


def _check_reduce_constraints(spec: AmdReduceSpec) -> None:
    op = spec.operation
    if op in _NONEMPTY_OPS and spec.extent == 0:
        msg = f"{op.name} needs a nonempty reduction extent"
        raise ValueError(msg)
    if op is AmdReduceOperation.SUM_PARTIAL and spec.output.dtype is not AmdElementwiseDType.FP32:
        msg = "SUM_PARTIAL requires an FP32 output buffer"
        raise ValueError(msg)
    if op is AmdReduceOperation.SUM_COMBINE and (
        spec.source.dtype is not AmdElementwiseDType.FP32 or spec.splits != 1
    ):
        msg = "SUM_COMBINE requires FP32 input pairs and splits=1"
        raise ValueError(msg)
    if op in _ARG_FINAL_OPS and (
        spec.output.dtype is not AmdElementwiseDType.INT64 or spec.splits != 1
    ):
        msg = f"{op.name} requires INT64 output and splits=1"
        raise ValueError(msg)
    if op in _ARG_PARTIAL_OPS:
        if spec.output.dtype is not reduce_compute_dtype(spec):
            msg = f"{op.name} requires output dtype matching compute dtype"
            raise ValueError(msg)
        if spec.out_aux_va == 0:
            msg = f"{op.name} requires a nonzero out_aux_va for partial indices"
            raise ValueError(msg)
    if op in _ARG_COMBINE_OPS and spec.in1_va == 0:
        msg = f"{op.name} requires a nonzero in1_va for partial indices"
        raise ValueError(msg)
    if spec.splits > 1 and op in {
        AmdReduceOperation.SUM_COMBINE,
        *_ARG_FINAL_OPS,
    }:
        msg = f"{op.name} does not support splits > 1"
        raise ValueError(msg)


def _check_reduce_shape(spec: AmdReduceSpec) -> None:
    if not isinstance(spec.operation, AmdReduceOperation):
        msg = f"Unsupported reduction operation: {spec.operation!r}"
        raise TypeError(msg)
    rank = len(spec.sizes)
    if rank > AMD_REDUCE_MAX_RANK:
        msg = f"reduce supports rank <= {AMD_REDUCE_MAX_RANK}, got {rank}"
        raise ValueError(msg)
    if not all(_is_int(size) and 0 < size <= _U32_MAX for size in spec.sizes):
        msg = f"reduce sizes must be positive u32 values, got {spec.sizes!r}"
        raise ValueError(msg)
    if not _is_int(spec.extent) or not 0 <= spec.extent <= _U32_MAX:
        msg = f"reduce extent must be a nonnegative u32 value, got {spec.extent!r}"
        raise ValueError(msg)
    if not _is_int(spec.stride) or not 0 <= spec.stride <= _U32_MAX:
        msg = f"reduce stride must be a nonnegative u32 value, got {spec.stride!r}"
        raise ValueError(msg)
    if not _is_int(spec.splits) or not 1 <= spec.splits <= _SPLIT_MAX_SPLITS:
        msg = f"reduce splits must be in 1..{_SPLIT_MAX_SPLITS}, got {spec.splits!r}"
        raise ValueError(msg)
    if spec.output_elements * spec.splits > _MAX_WORKGROUPS:
        msg = (
            f"reduce needs {spec.output_elements * spec.splits} workgroups; limit {_MAX_WORKGROUPS}"
        )
        raise ValueError(msg)


def _reduce_output_spans(spec: AmdReduceSpec) -> list[tuple[int, int]]:
    op = spec.operation
    spans: list[tuple[int, int]] = []
    if op is AmdReduceOperation.SUM_PARTIAL:
        out_elems = spec.output_elements * spec.splits * 2
    elif spec.splits > 1 or op in _PARTIAL_OPS:
        out_elems = spec.output_elements * spec.splits
    else:
        if any(
            stride == 0 and size > 1
            for size, stride in zip(spec.sizes, spec.output.strides, strict=True)
        ):
            msg = "reduce output must not overlap itself through a zero stride"
            raise ValueError(msg)
        out_elems = _span(spec.sizes, spec.output.strides)
    _validate_buffer_range("output", spec.output.va, out_elems, spec.output.dtype.element_size)
    spans.append((spec.output.va, out_elems * spec.output.dtype.element_size))
    if op in _ARG_PARTIAL_OPS:
        aux_elems = spec.output_elements * spec.splits
        _validate_buffer_range("out_aux", spec.out_aux_va, aux_elems, 8)
        spans.append((spec.out_aux_va, aux_elems * 8))
    return spans


def _reduce_input_spans(spec: AmdReduceSpec) -> list[tuple[int, int]]:
    op = spec.operation
    extra = (spec.extent - 1) * spec.stride if spec.extent > 0 else 0
    if op is AmdReduceOperation.SUM_COMBINE and spec.extent > 0:
        extra += 1
    in_elems = _span(spec.sizes, spec.source.strides) + extra
    _validate_buffer_range("source", spec.source.va, in_elems, spec.source.dtype.element_size)
    spans: list[tuple[int, int]] = [(spec.source.va, in_elems * spec.source.dtype.element_size)]
    if op in _ARG_COMBINE_OPS:
        _validate_buffer_range("in1", spec.in1_va, in_elems, 8)
        spans.append((spec.in1_va, in_elems * 8))
    return spans


def validate_reduce_spec(spec: AmdReduceSpec) -> tuple[tuple[int, int], ...]:
    _check_reduce_shape(spec)
    rank = len(spec.sizes)
    _check_operand("output", spec.output, rank)
    _check_operand("source", spec.source, rank)
    _check_reduce_constraints(spec)
    out_spans = _reduce_output_spans(spec)
    in_spans = _reduce_input_spans(spec)
    for out_va, out_bytes in out_spans:
        for in_va, in_bytes in in_spans:
            if out_va < in_va + in_bytes and in_va < out_va + out_bytes:
                msg = "reduce output must not overlap input"
                raise ValueError(msg)
    _dual_outputs = 2
    if len(out_spans) == _dual_outputs:
        va0, b0 = out_spans[0]
        va1, b1 = out_spans[1]
        if va0 < va1 + b1 and va1 < va0 + b0:
            msg = "reduce partial value and index buffers must not overlap"
            raise ValueError(msg)
    return (*out_spans, *in_spans)


def coalesce_reduce_spec(spec: AmdReduceSpec) -> AmdReduceSpec:
    keep = [dim for dim, size in enumerate(spec.sizes) if size != 1]
    sizes = [spec.sizes[dim] for dim in keep]
    out_strides = [spec.output.strides[dim] for dim in keep]
    in_strides = [spec.source.strides[dim] for dim in keep]
    flat_out = spec.splits > 1 or spec.operation in _PARTIAL_OPS
    dim = len(sizes) - 1
    while dim > 0:
        in_ok = in_strides[dim - 1] == in_strides[dim] * sizes[dim]
        out_ok = flat_out or (out_strides[dim - 1] == out_strides[dim] * sizes[dim])
        if in_ok and out_ok:
            sizes[dim - 1] *= sizes[dim]
            del sizes[dim]
            in_strides[dim - 1] = in_strides[dim]
            del in_strides[dim]
            out_strides[dim - 1] = out_strides[dim]
            del out_strides[dim]
        dim -= 1
    return replace(
        spec,
        sizes=tuple(sizes),
        output=replace(spec.output, strides=tuple(out_strides)),
        source=replace(spec.source, strides=tuple(in_strides)),
    )


_REDUCE_SOURCE = r"""
#include "chestnut_common.hip.h"

#define AMD_REDUCE_MAX_RANK 6
#define AMD_REDUCE_BLOCK 256

struct ChestnutReduceArgs {
  unsigned long long out;
  unsigned long long out_aux;
  unsigned long long in0;
  unsigned long long in1;
  long long reduce_extent;
  long long reduce_stride;
  unsigned int out_elements;
  unsigned int splits;
  unsigned int rank;
  unsigned int opcode;
  unsigned int sizes[AMD_REDUCE_MAX_RANK];
  long long out_strides[AMD_REDUCE_MAX_RANK];
  long long in_strides[AMD_REDUCE_MAX_RANK];
};

typedef AMD_REDUCE_COMPUTE_TYPE compute_t;
typedef AMD_REDUCE_OUT_TYPE out_t;
typedef AMD_REDUCE_IN0_TYPE in0_t;

#if AMD_REDUCE_IS_FLOAT
static __attribute__((device, always_inline)) inline bool reduce_isnan(float x) {
  return __builtin_isnan(x);
}

static __attribute__((device, always_inline)) inline void store_reduce_out(
    out_t* __restrict__ out_ptr, long long dst, float val) {
#if AMD_REDUCE_OUT_BOOL
  out_ptr[dst] = (out_t)(val != 0.0f ? 1U : 0U);
#elif AMD_REDUCE_OUT_UINT8
  out_ptr[dst] = chestnut_to_u8(val);
#elif AMD_REDUCE_OUT_INT32
  out_ptr[dst] = chestnut_to_i32(val);
#elif AMD_REDUCE_OUT_INT64
  out_ptr[dst] = chestnut_to_i64(val);
#else
  out_ptr[dst] = (out_t)val;
#endif
}
#else
static __attribute__((device, always_inline)) inline bool reduce_isnan(long long x) {
  (void)x;
  return false;
}

static __attribute__((device, always_inline)) inline void store_reduce_out(
    out_t* __restrict__ out_ptr, long long dst, long long val) {
#if AMD_REDUCE_OUT_BOOL
  out_ptr[dst] = (out_t)(val != 0LL ? 1U : 0U);
#else
  out_ptr[dst] = (out_t)val;
#endif
}
#endif

static __attribute__((device, always_inline)) inline bool minmax_better(
    compute_t va, long long valid_a, compute_t vb, long long valid_b, bool is_max) {
  if (!valid_b) return false;
  if (!valid_a) return true;
  if (reduce_isnan(va)) return false;
  if (reduce_isnan(vb)) return true;
  return is_max ? (vb > va) : (vb < va);
}

static __attribute__((device, always_inline)) inline bool arg_better(
    compute_t va, long long ia, compute_t vb, long long ib, bool is_max) {
  if (ib < 0) return false;
  if (ia < 0) return true;
  bool na = reduce_isnan(va);
  bool nb = reduce_isnan(vb);
  if (na && nb) return ib < ia;
  if (na) return false;
  if (nb) return true;
  if (va == vb) return ib < ia;
  return is_max ? (vb > va) : (vb < va);
}

extern "C" __attribute__((global, amdgpu_flat_work_group_size(AMD_REDUCE_BLOCK, AMD_REDUCE_BLOCK)))
void reduce_kernel(ChestnutReduceArgs args) {
  __attribute__((shared, aligned(16))) compute_t lds_val[AMD_REDUCE_BLOCK];
#if AMD_REDUCE_IS_FLOAT
  __attribute__((shared, aligned(16))) float lds_comp[AMD_REDUCE_BLOCK];
#endif
  __attribute__((shared, aligned(16))) long long lds_idx[AMD_REDUCE_BLOCK];

  const unsigned int tid = __builtin_amdgcn_workitem_id_x();
  const unsigned int wg = __builtin_amdgcn_workgroup_id_x();
  const unsigned int out_idx = wg / args.splits;
  const unsigned int split_idx = wg % args.splits;
  if (out_idx >= args.out_elements) return;

  unsigned int rem = out_idx;
  long long out_offset = 0;
  long long in_offset = 0;
#pragma unroll
  for (int d = AMD_REDUCE_MAX_RANK - 1; d >= 0; --d) {
    if (d < (int)args.rank) {
      unsigned int size = args.sizes[d];
      long long coord = rem % size;
      rem /= size;
      out_offset += coord * args.out_strides[d];
      in_offset += coord * args.in_strides[d];
    }
  }

  const long long extent = args.reduce_extent;
  const long long stride = args.reduce_stride;
  const long long chunk = (extent + (long long)args.splits - 1LL) / (long long)args.splits;
  const long long start = (long long)split_idx * chunk;
  long long end = start + chunk;
  if (end > extent) end = extent;
  const in0_t* __restrict__ in0 = (const in0_t*)args.in0;
  const long long flat = (long long)out_idx * (long long)args.splits + (long long)split_idx;

  if (args.opcode <= 2U) {
#if AMD_REDUCE_IS_FLOAT
    float s = 0.0f;
    float c = 0.0f;
    if (args.opcode == 2U) {
      const float* __restrict__ pairs = (const float*)args.in0;
      for (long long k = start + (long long)tid; k < end; k += (long long)AMD_REDUCE_BLOCK) {
        long long p = in_offset + k * stride;
        chestnut_neumaier_add(s, c, pairs[p]);
        if (__builtin_isfinite(s)) c += pairs[p + 1];
      }
    } else {
      for (long long k = start + (long long)tid; k < end; k += (long long)AMD_REDUCE_BLOCK) {
        chestnut_neumaier_add(s, c, (float)in0[in_offset + k * stride]);
      }
    }
    lds_val[tid] = s;
    lds_comp[tid] = c;
    chestnut_sync_wg();
    for (unsigned int step = AMD_REDUCE_BLOCK >> 1; step > 0U; step >>= 1) {
      if (tid < step) {
        float s0 = lds_val[tid];
        float c0 = lds_comp[tid];
        chestnut_neumaier_add(s0, c0, lds_val[tid + step]);
        if (__builtin_isfinite(s0)) c0 += lds_comp[tid + step];
        lds_val[tid] = s0;
        lds_comp[tid] = c0;
      }
      chestnut_sync_wg();
    }
    if (tid == 0U) {
      float s0 = lds_val[0];
      float c0 = lds_comp[0];
      if (args.opcode == 1U) {
        float* __restrict__ pout = (float*)args.out;
        long long base = flat * 2LL;
        pout[base] = s0;
        pout[base + 1LL] = c0;
      } else {
        float total = __builtin_isfinite(s0) ? (s0 + c0) : s0;
        long long dst = args.splits > 1U ? flat : out_offset;
        store_reduce_out((out_t*)args.out, dst, total);
      }
    }
#else
    long long s = 0LL;
    for (long long k = start + (long long)tid; k < end; k += (long long)AMD_REDUCE_BLOCK) {
      s = chestnut_i64_add(s, (long long)in0[in_offset + k * stride]);
    }
    lds_val[tid] = s;
    chestnut_sync_wg();
    for (unsigned int step = AMD_REDUCE_BLOCK >> 1; step > 0U; step >>= 1) {
      if (tid < step) lds_val[tid] = chestnut_i64_add(lds_val[tid], lds_val[tid + step]);
      chestnut_sync_wg();
    }
    if (tid == 0U) {
      long long dst = args.splits > 1U ? flat : out_offset;
      store_reduce_out((out_t*)args.out, dst, lds_val[0]);
    }
#endif
    return;
  }

  if (args.opcode == 3U || args.opcode == 4U) {
    const bool is_max = (args.opcode == 3U);
    compute_t best = (compute_t)0;
    long long valid = 0LL;
    for (long long k = start + (long long)tid; k < end; k += (long long)AMD_REDUCE_BLOCK) {
      compute_t v = (compute_t)in0[in_offset + k * stride];
      if (minmax_better(best, valid, v, 1LL, is_max)) {
        best = v;
        valid = 1LL;
      }
    }
    lds_val[tid] = best;
    lds_idx[tid] = valid;
    chestnut_sync_wg();
    for (unsigned int step = AMD_REDUCE_BLOCK >> 1; step > 0U; step >>= 1) {
      if (tid < step) {
        unsigned int o = tid + step;
        if (minmax_better(lds_val[tid], lds_idx[tid], lds_val[o], lds_idx[o], is_max)) {
          lds_val[tid] = lds_val[o];
          lds_idx[tid] = lds_idx[o];
        }
      }
      chestnut_sync_wg();
    }
    if (tid == 0U) {
      long long dst = args.splits > 1U ? flat : out_offset;
      store_reduce_out((out_t*)args.out, dst, lds_val[0]);
    }
    return;
  }

  if (args.opcode == 11U) {
#if AMD_REDUCE_IS_FLOAT
    float p = 1.0f;
    for (long long k = start + (long long)tid; k < end; k += (long long)AMD_REDUCE_BLOCK) {
      p *= (float)in0[in_offset + k * stride];
    }
    lds_val[tid] = p;
    chestnut_sync_wg();
    for (unsigned int step = AMD_REDUCE_BLOCK >> 1; step > 0U; step >>= 1) {
      if (tid < step) lds_val[tid] *= lds_val[tid + step];
      chestnut_sync_wg();
    }
    if (tid == 0U) {
      long long dst = args.splits > 1U ? flat : out_offset;
      store_reduce_out((out_t*)args.out, dst, lds_val[0]);
    }
#else
    long long p = 1LL;
    for (long long k = start + (long long)tid; k < end; k += (long long)AMD_REDUCE_BLOCK) {
      p = chestnut_i64_mul(p, (long long)in0[in_offset + k * stride]);
    }
    lds_val[tid] = p;
    chestnut_sync_wg();
    for (unsigned int step = AMD_REDUCE_BLOCK >> 1; step > 0U; step >>= 1) {
      if (tid < step) lds_val[tid] = chestnut_i64_mul(lds_val[tid], lds_val[tid + step]);
      chestnut_sync_wg();
    }
    if (tid == 0U) {
      long long dst = args.splits > 1U ? flat : out_offset;
      store_reduce_out((out_t*)args.out, dst, lds_val[0]);
    }
#endif
    return;
  }

  const bool is_max = (args.opcode == 5U || args.opcode == 7U || args.opcode == 9U);
  const bool is_partial = (args.opcode == 7U || args.opcode == 8U);
  const bool is_combine = (args.opcode == 9U || args.opcode == 10U);
  const long long* __restrict__ in1 = (const long long*)args.in1;
  compute_t best_val = (compute_t)0;
  long long best_idx = -1LL;
  for (long long k = start + (long long)tid; k < end; k += (long long)AMD_REDUCE_BLOCK) {
    long long pos = in_offset + k * stride;
    compute_t v = (compute_t)in0[pos];
    long long idx = is_combine ? in1[pos] : k;
    if (arg_better(best_val, best_idx, v, idx, is_max)) {
      best_val = v;
      best_idx = idx;
    }
  }
  lds_val[tid] = best_val;
  lds_idx[tid] = best_idx;
  chestnut_sync_wg();
  for (unsigned int step = AMD_REDUCE_BLOCK >> 1; step > 0U; step >>= 1) {
    if (tid < step) {
      unsigned int o = tid + step;
      if (arg_better(lds_val[tid], lds_idx[tid], lds_val[o], lds_idx[o], is_max)) {
        lds_val[tid] = lds_val[o];
        lds_idx[tid] = lds_idx[o];
      }
    }
    chestnut_sync_wg();
  }
  if (tid == 0U) {
    if (is_partial) {
      store_reduce_out((out_t*)args.out, flat, lds_val[0]);
      long long* __restrict__ out_aux = (long long*)args.out_aux;
      out_aux[flat] = lds_idx[0];
    } else {
      long long* __restrict__ out_idx_ptr = (long long*)args.out;
      out_idx_ptr[out_offset] = lds_idx[0];
    }
  }
}
"""


@dataclass(frozen=True, slots=True)
class _ReduceSignature:
    output: AmdElementwiseDType
    source: AmdElementwiseDType
    compute: AmdElementwiseDType


def reduce_signature(spec: AmdReduceSpec) -> _ReduceSignature:
    return _ReduceSignature(spec.output.dtype, spec.source.dtype, reduce_compute_dtype(spec))


def reduce_kernel_source(signature: _ReduceSignature) -> str:
    is_float = int(signature.compute is AmdElementwiseDType.FP32)
    out_bool = int(signature.output is AmdElementwiseDType.BOOL)
    out_uint8 = int(signature.output is AmdElementwiseDType.UINT8)
    out_int32 = int(signature.output is AmdElementwiseDType.INT32)
    out_int64 = int(signature.output is AmdElementwiseDType.INT64)
    return (
        f"#define AMD_REDUCE_COMPUTE_TYPE {signature.compute.source_type}\n"
        f"#define AMD_REDUCE_OUT_TYPE {signature.output.source_type}\n"
        f"#define AMD_REDUCE_IN0_TYPE {signature.source.source_type}\n"
        f"#define AMD_REDUCE_IS_FLOAT {is_float}\n"
        f"#define AMD_REDUCE_OUT_BOOL {out_bool}\n"
        f"#define AMD_REDUCE_OUT_UINT8 {out_uint8}\n"
        f"#define AMD_REDUCE_OUT_INT32 {out_int32}\n"
        f"#define AMD_REDUCE_OUT_INT64 {out_int64}\n" + _REDUCE_SOURCE
    )


@functools.lru_cache(maxsize=128)
def _compile_reduce_kernel(
    signature: _ReduceSignature, arch: str, _comgr_version: tuple[int, int]
) -> AmdKernelImage:
    return load_hsaco(compile_hip(reduce_kernel_source(signature), arch=arch))


def reduce_kernel(signature: _ReduceSignature, arch: str = "gfx1200") -> AmdKernelImage:
    return _compile_reduce_kernel(signature, arch, comgr_version())


def reduce_kernargs(kernel: AmdKernelImage, spec: AmdReduceSpec) -> bytes:
    if kernel.kernarg_segment_size < AMD_REDUCE_KERNARG_SIZE:
        msg = (
            f"reduce kernel kernarg segment {kernel.kernarg_segment_size} is smaller "
            f"than {AMD_REDUCE_KERNARG_SIZE}"
        )
        raise ValueError(msg)
    rank = len(spec.sizes)
    pad = AMD_REDUCE_MAX_RANK - rank
    sizes = (*spec.sizes, *(1,) * pad)
    out_strides = (*spec.output.strides, *(0,) * pad)
    in_strides = (*spec.source.strides, *(0,) * pad)
    return struct.pack(
        _KERNARG_FORMAT,
        spec.output.va,
        spec.out_aux_va,
        spec.source.va,
        spec.in1_va,
        spec.extent,
        spec.stride,
        spec.output_elements,
        spec.splits,
        rank,
        int(spec.operation),
        *sizes,
        *out_strides,
        *in_strides,
    ).ljust(kernel.kernarg_segment_size, b"\0")


def reduce_launch(spec: AmdReduceSpec) -> tuple[int, int]:
    workgroups = spec.output_elements * spec.splits
    return workgroups * AMD_REDUCE_LOCAL_THREADS, AMD_REDUCE_LOCAL_THREADS


__all__ = [
    "AMD_REDUCE_KERNARG_SIZE",
    "AMD_REDUCE_LDS_BYTES",
    "AMD_REDUCE_LOCAL_THREADS",
    "AMD_REDUCE_MAX_RANK",
    "AmdReduceOperation",
    "AmdReduceSpec",
    "coalesce_reduce_spec",
    "recommend_reduce_splits",
    "reduce_compute_dtype",
    "reduce_kernargs",
    "reduce_kernel",
    "reduce_kernel_source",
    "reduce_launch",
    "reduce_signature",
    "validate_reduce_spec",
]
