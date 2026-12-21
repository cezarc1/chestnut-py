import functools
import math
import struct
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, assert_never

from chestnut_runtime.amd_compiler import comgr_version, compile_hip, load_hsaco
from chestnut_runtime.amd_generic import AmdGenericOperand
from chestnut_runtime.amd_queue import _U32_MAX
from chestnut_runtime.amd_vector import AmdElementwiseDType, _validate_buffer_range

if TYPE_CHECKING:
    from chestnut_runtime.amd_compiler import AmdKernelImage

AMD_SCATTER_MAX_RANK = 6
_MAX_OUTER_DIMS = AMD_SCATTER_MAX_RANK - 1
AMD_SCATTER_SRC_LOCAL_THREADS = 32
AMD_SCATTER_REDUCE_LOCAL_THREADS = 32
AMD_SCATTER_MAX_LDS_BYTES = 1024

_KERNARG_FORMAT = f"<6Q5q{3 * _MAX_OUTER_DIMS}q{_MAX_OUTER_DIMS}I5I"
AMD_SCATTER_KERNARG_SIZE = struct.calcsize(_KERNARG_FORMAT)


class AmdScatterOperation(StrEnum):
    SCATTER_SRC = "scatter_src"
    SCATTER_ADD = "scatter_add"
    REDUCE_SUM = "reduce_sum"
    REDUCE_PROD = "reduce_prod"
    REDUCE_AMAX = "reduce_amax"
    REDUCE_AMIN = "reduce_amin"
    REDUCE_MEAN = "reduce_mean"


def _scatter_opcode(operation: AmdScatterOperation) -> int:
    match operation:
        case AmdScatterOperation.SCATTER_SRC:
            return 0
        case AmdScatterOperation.SCATTER_ADD:
            return 1
        case AmdScatterOperation.REDUCE_SUM:
            return 2
        case AmdScatterOperation.REDUCE_PROD:
            return 3
        case AmdScatterOperation.REDUCE_AMAX:
            return 4
        case AmdScatterOperation.REDUCE_AMIN:
            return 5
        case AmdScatterOperation.REDUCE_MEAN:
            return 6
        case unreachable:
            assert_never(unreachable)


_FLOATING_DTYPES: frozenset[AmdElementwiseDType] = frozenset(
    {
        AmdElementwiseDType.FP32,
        AmdElementwiseDType.BF16,
        AmdElementwiseDType.FP16,
    }
)

_SCATTER_SRC_DTYPES: tuple[AmdElementwiseDType, ...] = (
    AmdElementwiseDType.FP32,
    AmdElementwiseDType.BF16,
    AmdElementwiseDType.FP16,
    AmdElementwiseDType.INT64,
    AmdElementwiseDType.INT32,
    AmdElementwiseDType.UINT8,
    AmdElementwiseDType.BOOL,
)

_SCATTER_REDUCE_DTYPES: tuple[AmdElementwiseDType, ...] = (
    AmdElementwiseDType.FP32,
    AmdElementwiseDType.BF16,
    AmdElementwiseDType.FP16,
    AmdElementwiseDType.INT64,
    AmdElementwiseDType.INT32,
)


@dataclass(frozen=True, slots=True)
class AmdScatterSignature:
    is_reduce: bool
    dtype: AmdElementwiseDType


@dataclass(frozen=True, slots=True)
class AmdScatterSpec:
    operation: AmdScatterOperation
    dim: int
    out_sizes: tuple[int, ...]
    idx_sizes: tuple[int, ...]
    output: AmdGenericOperand
    index: AmdGenericOperand
    src: AmdGenericOperand
    include_self: bool = True
    acc_va: int = 0
    count_va: int = 0
    error_va: int = 0

    @property
    def rank(self) -> int:
        return len(self.out_sizes)

    @property
    def dim_size(self) -> int:
        return self.out_sizes[self.dim]

    @property
    def idx_dim_size(self) -> int:
        return self.idx_sizes[self.dim]

    @property
    def outer_sizes(self) -> tuple[int, ...]:
        return tuple(size for d, size in enumerate(self.idx_sizes) if d != self.dim)

    @property
    def outer_elements(self) -> int:
        outer = self.outer_sizes
        return math.prod(outer) if outer else 1

    @property
    def index_elements(self) -> int:
        return math.prod(self.idx_sizes)

    @property
    def output_elements(self) -> int:
        return math.prod(self.out_sizes)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _span(sizes: tuple[int, ...], strides: tuple[int, ...]) -> int:
    if any(size == 0 for size in sizes):
        return 0
    return 1 + sum((size - 1) * stride for size, stride in zip(sizes, strides, strict=True))


def scatter_compute_dtype(dtype: AmdElementwiseDType) -> AmdElementwiseDType:
    if not isinstance(dtype, AmdElementwiseDType):
        msg = f"scatter dtype must be an AmdElementwiseDType, got {dtype!r}"
        raise TypeError(msg)
    return AmdElementwiseDType.FP32 if dtype in _FLOATING_DTYPES else AmdElementwiseDType.INT64


def scatter_workspace_sizes(spec: AmdScatterSpec) -> tuple[int, int]:
    if spec.operation is AmdScatterOperation.SCATTER_SRC:
        return 0, 0
    if spec.index_elements == 0 or spec.dim_size == 0:
        return 0, 0
    cells = spec.outer_elements * spec.dim_size
    acc_dtype = scatter_compute_dtype(spec.output.dtype)
    return cells * acc_dtype.element_size, cells * 4


def _check_operand(name: str, operand: object, rank: int) -> AmdGenericOperand:
    if not isinstance(operand, AmdGenericOperand):
        msg = f"scatter {name} must be an AmdGenericOperand, got {operand!r}"
        raise TypeError(msg)
    if not isinstance(operand.dtype, AmdElementwiseDType):
        msg = f"scatter {name} dtype must be an AmdElementwiseDType, got {operand.dtype!r}"
        raise TypeError(msg)
    if (
        not isinstance(operand.strides, tuple)
        or len(operand.strides) != rank
        or not all(_is_int(stride) and 0 <= stride <= _U32_MAX for stride in operand.strides)
    ):
        msg = f"scatter {name} needs {rank} nonnegative u32 strides, got {operand.strides!r}"
        raise ValueError(msg)
    return operand


def _check_non_aliasing_output(sizes: tuple[int, ...], strides: tuple[int, ...]) -> None:
    if any(size == 0 for size in sizes):
        return
    for size, stride in zip(sizes, strides, strict=True):
        if size > 1 and stride == 0:
            msg = f"scatter output must not have a zero stride on size > 1, got {strides!r}"
            raise ValueError(msg)
    dims = sorted((stride, size) for size, stride in zip(sizes, strides, strict=True) if size > 1)
    span = 1
    for stride, size in dims:
        if stride < span:
            msg = f"scatter output overlaps itself with strides {strides!r}"
            raise ValueError(msg)
        span = stride * (size - 1) + span


def _check_scatter_flags(spec: AmdScatterSpec) -> None:
    if not isinstance(spec.operation, AmdScatterOperation):
        msg = f"Unsupported scatter operation: {spec.operation!r}"
        raise TypeError(msg)
    if not isinstance(spec.include_self, bool):
        msg = f"scatter include_self must be a bool, got {spec.include_self!r}"
        raise TypeError(msg)
    if spec.operation in {AmdScatterOperation.SCATTER_SRC, AmdScatterOperation.SCATTER_ADD} and (
        not spec.include_self
    ):
        msg = f"{spec.operation.name} requires include_self=True"
        raise ValueError(msg)


def _check_scatter_geometry(spec: AmdScatterSpec) -> None:
    _check_scatter_flags(spec)
    if not isinstance(spec.out_sizes, tuple) or not isinstance(spec.idx_sizes, tuple):
        msg = "scatter out_sizes and idx_sizes must be tuples of ints"
        raise TypeError(msg)
    rank = len(spec.out_sizes)
    if not 1 <= rank <= AMD_SCATTER_MAX_RANK:
        msg = f"scatter rank must be in 1..{AMD_SCATTER_MAX_RANK}, got {rank}"
        raise ValueError(msg)
    if len(spec.idx_sizes) != rank:
        msg = f"scatter idx_sizes rank {len(spec.idx_sizes)} must match out_sizes rank {rank}"
        raise ValueError(msg)
    if not _is_int(spec.dim) or not 0 <= spec.dim < rank:
        msg = f"scatter dim must be in 0..{rank - 1}, got {spec.dim!r}"
        raise ValueError(msg)
    if not all(_is_int(s) and 0 <= s <= _U32_MAX for s in (*spec.out_sizes, *spec.idx_sizes)):
        msg = (
            f"scatter out_sizes and idx_sizes must be nonnegative u32 ints, got "
            f"{spec.out_sizes!r}, {spec.idx_sizes!r}"
        )
        raise ValueError(msg)
    for d in range(rank):
        if d != spec.dim and spec.idx_sizes[d] > spec.out_sizes[d]:
            msg = (
                f"scatter idx_sizes[{d}]={spec.idx_sizes[d]} exceeds "
                f"out_sizes[{d}]={spec.out_sizes[d]}"
            )
            raise ValueError(msg)


def _check_scatter_dtypes_and_grid(spec: AmdScatterSpec) -> None:
    rank = spec.rank
    out = _check_operand("output", spec.output, rank)
    idx = _check_operand("index", spec.index, rank)
    src = _check_operand("src", spec.src, rank)
    allowed = (
        _SCATTER_SRC_DTYPES
        if spec.operation is AmdScatterOperation.SCATTER_SRC
        else _SCATTER_REDUCE_DTYPES
    )
    if out.dtype not in allowed:
        msg = f"{out.dtype.name} is not supported for {spec.operation.name}"
        raise ValueError(msg)
    if idx.dtype is not AmdElementwiseDType.INT64:
        msg = f"scatter index must have INT64 dtype, got {idx.dtype!r}"
        raise ValueError(msg)
    if src.dtype is not out.dtype:
        msg = f"scatter src dtype {src.dtype!r} must match output dtype {out.dtype!r}"
        raise ValueError(msg)
    _check_non_aliasing_output(spec.out_sizes, out.strides)

    local_threads = (
        AMD_SCATTER_SRC_LOCAL_THREADS
        if spec.operation is AmdScatterOperation.SCATTER_SRC
        else AMD_SCATTER_REDUCE_LOCAL_THREADS
    )
    workgroups = max(spec.outer_elements, 1)
    if workgroups * local_threads > _U32_MAX:
        msg = f"scatter needs {workgroups} workgroups; exceeds u32 global_threads limit"
        raise ValueError(msg)


def _check_scatter_workspaces(
    spec: AmdScatterSpec,
) -> list[tuple[str, int, int]]:
    mutated: list[tuple[str, int, int]] = []
    out_elems = _span(spec.out_sizes, spec.output.strides)
    _validate_buffer_range(
        "scatter output", spec.output.va, out_elems, spec.output.dtype.element_size
    )
    mutated.append(("output", spec.output.va, out_elems * spec.output.dtype.element_size))

    acc_nbytes, count_nbytes = scatter_workspace_sizes(spec)
    if spec.operation is AmdScatterOperation.SCATTER_SRC:
        if spec.acc_va != 0 or spec.count_va != 0:
            msg = "SCATTER_SRC requires acc_va=0 and count_va=0"
            raise ValueError(msg)
    elif acc_nbytes > 0:
        acc_dtype = scatter_compute_dtype(spec.output.dtype)
        cells = spec.outer_elements * spec.dim_size
        _validate_buffer_range("scatter acc", spec.acc_va, cells, acc_dtype.element_size)
        _validate_buffer_range("scatter count", spec.count_va, cells, 4)
        mutated.append(("acc", spec.acc_va, acc_nbytes))
        mutated.append(("count", spec.count_va, count_nbytes))
    else:
        if not _is_int(spec.acc_va) or not _is_int(spec.count_va):
            msg = "scatter acc_va and count_va must be integers"
            raise TypeError(msg)
        if spec.acc_va != 0:
            acc_dtype = scatter_compute_dtype(spec.output.dtype)
            _validate_buffer_range("scatter acc", spec.acc_va, 0, acc_dtype.element_size)
        if spec.count_va != 0:
            _validate_buffer_range("scatter count", spec.count_va, 0, 4)

    if not _is_int(spec.error_va):
        msg = f"scatter error_va must be an int, got {spec.error_va!r}"
        raise TypeError(msg)
    if spec.error_va != 0:
        _validate_buffer_range("scatter error_va", spec.error_va, 1, 4)
        mutated.append(("error", spec.error_va, 4))
    return mutated


def _ranges_overlap(va_a: int, bytes_a: int, va_b: int, bytes_b: int) -> bool:
    return bytes_a > 0 and bytes_b > 0 and va_a < va_b + bytes_b and va_b < va_a + bytes_a


def validate_scatter_spec(spec: AmdScatterSpec) -> tuple[tuple[int, int], ...]:
    _check_scatter_geometry(spec)
    _check_scatter_dtypes_and_grid(spec)
    mutated = _check_scatter_workspaces(spec)

    idx_elems = _span(spec.idx_sizes, spec.index.strides)
    src_elems = _span(spec.idx_sizes, spec.src.strides)
    _validate_buffer_range("scatter index", spec.index.va, idx_elems, 8)
    _validate_buffer_range("scatter src", spec.src.va, src_elems, spec.src.dtype.element_size)
    readonly = [
        ("index", spec.index.va, idx_elems * 8),
        ("src", spec.src.va, src_elems * spec.src.dtype.element_size),
    ]

    for i, (name_a, va_a, bytes_a) in enumerate(mutated):
        for name_b, va_b, bytes_b in mutated[i + 1 :]:
            if _ranges_overlap(va_a, bytes_a, va_b, bytes_b):
                msg = f"scatter {name_a} buffer must not overlap {name_b} buffer"
                raise ValueError(msg)
        for name_r, va_r, bytes_r in readonly:
            if _ranges_overlap(va_a, bytes_a, va_r, bytes_r):
                msg = f"scatter {name_a} buffer must not overlap {name_r} buffer"
                raise ValueError(msg)

    return tuple((va, nbytes) for _, va, nbytes in (*mutated, *readonly))


def scatter_signature(spec: AmdScatterSpec) -> AmdScatterSignature:
    return AmdScatterSignature(
        is_reduce=spec.operation is not AmdScatterOperation.SCATTER_SRC,
        dtype=spec.output.dtype,
    )


def all_scatter_signatures() -> tuple[AmdScatterSignature, ...]:
    src_sigs = tuple(AmdScatterSignature(is_reduce=False, dtype=dt) for dt in _SCATTER_SRC_DTYPES)
    red_sigs = tuple(AmdScatterSignature(is_reduce=True, dtype=dt) for dt in _SCATTER_REDUCE_DTYPES)
    return (*src_sigs, *red_sigs)


_SCATTER_COMMON_HEADER = r"""
#include "chestnut_common.hip.h"

#define AMD_SCATTER_MAX_OUTER 5

struct ChestnutScatterArgs {
  unsigned long long out_va;
  unsigned long long idx_va;
  unsigned long long src_va;
  unsigned long long acc_va;
  unsigned long long count_va;
  unsigned long long error_va;
  long long dim_size;
  long long idx_dim_size;
  long long out_dim_stride;
  long long idx_dim_stride;
  long long src_dim_stride;
  long long out_outer_strides[AMD_SCATTER_MAX_OUTER];
  long long idx_outer_strides[AMD_SCATTER_MAX_OUTER];
  long long src_outer_strides[AMD_SCATTER_MAX_OUTER];
  unsigned int outer_sizes[AMD_SCATTER_MAX_OUTER];
  unsigned int outer_elements;
  unsigned int outer_rank;
  unsigned int opcode;
  unsigned int include_self;
  unsigned int reserved;
};

typedef AMD_SCATTER_SCALAR_TYPE scalar_t;

static __attribute__((device, always_inline)) inline void decompose_outer(
    unsigned int wg,
    const ChestnutScatterArgs& args,
    long long& out_base,
    long long& idx_base,
    long long& src_base) {
  unsigned int rem = wg;
  out_base = 0LL;
  idx_base = 0LL;
  src_base = 0LL;
#pragma unroll
  for (int d = AMD_SCATTER_MAX_OUTER - 1; d >= 0; --d) {
    if (d < static_cast<int>(args.outer_rank)) {
      const unsigned int sz = args.outer_sizes[d];
      const unsigned int coord = (sz > 0U) ? (rem % sz) : 0U;
      rem = (sz > 0U) ? (rem / sz) : 0U;
      const long long c64 = static_cast<long long>(coord);
      out_base += c64 * args.out_outer_strides[d];
      idx_base += c64 * args.idx_outer_strides[d];
      src_base += c64 * args.src_outer_strides[d];
    }
  }
}
"""

_SCATTER_SRC_BODY = r"""
#define AMD_SCATTER_BLOCK 32U

extern "C" __attribute__((
    global, amdgpu_flat_work_group_size(AMD_SCATTER_BLOCK, AMD_SCATTER_BLOCK)))
void scatter_src_kernel(ChestnutScatterArgs args) {
  __attribute__((shared, aligned(16))) long long lds_idx[AMD_SCATTER_BLOCK];
  __attribute__((shared, aligned(16))) scalar_t lds_val[AMD_SCATTER_BLOCK];

  const unsigned int tid = static_cast<unsigned int>(__builtin_amdgcn_workitem_id_x());
  const unsigned int wg = static_cast<unsigned int>(__builtin_amdgcn_workgroup_id_x());
  if (wg >= args.outer_elements || args.idx_dim_size <= 0LL) {
    return;
  }

  long long out_base = 0LL;
  long long idx_base = 0LL;
  long long src_base = 0LL;
  decompose_outer(wg, args, out_base, idx_base, src_base);

  scalar_t* __restrict__ out_ptr = reinterpret_cast<scalar_t*>(args.out_va);
  const long long* __restrict__ idx_ptr = reinterpret_cast<const long long*>(args.idx_va);
  const scalar_t* __restrict__ src_ptr = reinterpret_cast<const scalar_t*>(args.src_va);
  const long long dim_size = args.dim_size;
  const long long idx_extent = args.idx_dim_size;

  for (long long base = 0LL; base < idx_extent; base += static_cast<long long>(AMD_SCATTER_BLOCK)) {
    const long long k = base + static_cast<long long>(tid);
    if (k < idx_extent) {
      const long long idx = idx_ptr[idx_base + k * args.idx_dim_stride];
      if (idx < 0LL || idx >= dim_size) {
        if (args.error_va != 0ULL) {
          __atomic_store_n(reinterpret_cast<unsigned int*>(args.error_va), 1U, __ATOMIC_RELAXED);
        }
        lds_idx[tid] = -1LL;
      } else {
        lds_idx[tid] = idx;
        const scalar_t raw = src_ptr[src_base + k * args.src_dim_stride];
#if AMD_SCATTER_IS_BOOL
        lds_val[tid] = (raw != static_cast<scalar_t>(0)) ? static_cast<scalar_t>(1)
                                                         : static_cast<scalar_t>(0);
#else
        lds_val[tid] = raw;
#endif
      }
    }
    chestnut_sync_wg();
    if (tid == 0U) {
      long long chunk = idx_extent - base;
      if (chunk > static_cast<long long>(AMD_SCATTER_BLOCK)) {
        chunk = static_cast<long long>(AMD_SCATTER_BLOCK);
      }
      for (long long l = 0LL; l < chunk; ++l) {
        const long long idx = lds_idx[l];
        if (idx >= 0LL) {
          out_ptr[out_base + idx * args.out_dim_stride] = lds_val[l];
        }
      }
    }
    chestnut_sync_wg();
  }
}
"""

_SCATTER_REDUCE_BODY = r"""
#define AMD_SCATTER_BLOCK 32U
typedef AMD_SCATTER_ACC_TYPE acc_t;

static __attribute__((device, always_inline)) inline acc_t combine_acc(
    acc_t a, acc_t b, unsigned int opcode) {
#if AMD_SCATTER_IS_FLOAT
  if (opcode == 3U) {
    return a * b;
  }
  if (opcode == 4U) {
    if (__builtin_isnan(a)) return a;
    if (__builtin_isnan(b)) return b;
    return (b > a) ? b : a;
  }
  if (opcode == 5U) {
    if (__builtin_isnan(a)) return a;
    if (__builtin_isnan(b)) return b;
    return (b < a) ? b : a;
  }
  return a + b;
#else
  if (opcode == 3U) {
    return chestnut_i64_mul(a, b);
  }
  if (opcode == 4U) {
    return (b > a) ? b : a;
  }
  if (opcode == 5U) {
    return (b < a) ? b : a;
  }
  return chestnut_i64_add(a, b);
#endif
}

extern "C" __attribute__((
    global, amdgpu_flat_work_group_size(AMD_SCATTER_BLOCK, AMD_SCATTER_BLOCK)))
void scatter_reduce_kernel(ChestnutScatterArgs args) {
  __attribute__((shared, aligned(16))) long long lds_idx[AMD_SCATTER_BLOCK];
  __attribute__((shared, aligned(16))) acc_t lds_val[AMD_SCATTER_BLOCK];

  const unsigned int tid = static_cast<unsigned int>(__builtin_amdgcn_workitem_id_x());
  const unsigned int wg = static_cast<unsigned int>(__builtin_amdgcn_workgroup_id_x());
  if (wg >= args.outer_elements || args.idx_dim_size <= 0LL) {
    return;
  }

  long long out_base = 0LL;
  long long idx_base = 0LL;
  long long src_base = 0LL;
  decompose_outer(wg, args, out_base, idx_base, src_base);

  scalar_t* __restrict__ out_ptr = reinterpret_cast<scalar_t*>(args.out_va);
  const long long* __restrict__ idx_ptr = reinterpret_cast<const long long*>(args.idx_va);
  const scalar_t* __restrict__ src_ptr = reinterpret_cast<const scalar_t*>(args.src_va);
  const long long dim_size = args.dim_size;
  const long long idx_extent = args.idx_dim_size;

  acc_t* __restrict__ acc_row = (dim_size > 0LL)
                                    ? (reinterpret_cast<acc_t*>(args.acc_va) +
                                       static_cast<long long>(wg) * dim_size)
                                    : nullptr;
  unsigned int* __restrict__ count_row = (dim_size > 0LL)
                                             ? (reinterpret_cast<unsigned int*>(args.count_va) +
                                                static_cast<long long>(wg) * dim_size)
                                             : nullptr;

  for (long long d = static_cast<long long>(tid); d < dim_size;
       d += static_cast<long long>(AMD_SCATTER_BLOCK)) {
    acc_row[d] = static_cast<acc_t>(0);
    count_row[d] = 0U;
  }
  chestnut_sync_wg_global();

  for (long long base = 0LL; base < idx_extent; base += static_cast<long long>(AMD_SCATTER_BLOCK)) {
    const long long k = base + static_cast<long long>(tid);
    if (k < idx_extent) {
      const long long idx = idx_ptr[idx_base + k * args.idx_dim_stride];
      if (idx < 0LL || idx >= dim_size) {
        if (args.error_va != 0ULL) {
          __atomic_store_n(reinterpret_cast<unsigned int*>(args.error_va), 1U, __ATOMIC_RELAXED);
        }
        lds_idx[tid] = -1LL;
      } else {
        lds_idx[tid] = idx;
        lds_val[tid] = static_cast<acc_t>(src_ptr[src_base + k * args.src_dim_stride]);
      }
    }
    chestnut_sync_wg();
    if (tid == 0U) {
      long long chunk = idx_extent - base;
      if (chunk > static_cast<long long>(AMD_SCATTER_BLOCK)) {
        chunk = static_cast<long long>(AMD_SCATTER_BLOCK);
      }
      for (long long l = 0LL; l < chunk; ++l) {
        const long long idx = lds_idx[l];
        if (idx >= 0LL) {
          const acc_t val = lds_val[l];
          const unsigned int prev = count_row[idx];
          if (prev == 0U) {
            acc_row[idx] = val;
          } else {
            acc_row[idx] = combine_acc(acc_row[idx], val, args.opcode);
          }
          count_row[idx] = prev + 1U;
        }
      }
    }
    chestnut_sync_wg();
  }
  chestnut_sync_wg_global();

  for (long long d = static_cast<long long>(tid); d < dim_size;
       d += static_cast<long long>(AMD_SCATTER_BLOCK)) {
    const unsigned int cnt = count_row[d];
    if (cnt > 0U) {
      const long long out_pos = out_base + d * args.out_dim_stride;
      acc_t v = acc_row[d];
      if (args.include_self != 0U) {
        const acc_t self_v = static_cast<acc_t>(out_ptr[out_pos]);
        v = combine_acc(self_v, v, args.opcode);
      }
      if (args.opcode == 6U) {
#if AMD_SCATTER_IS_FLOAT
        const unsigned long long denom =
            static_cast<unsigned long long>(cnt) + (args.include_self != 0U ? 1ULL : 0ULL);
        v = v / static_cast<float>(denom);
#else
        if (sizeof(scalar_t) == 4U) {
          v = static_cast<long long>(
              static_cast<int>(static_cast<unsigned int>(static_cast<unsigned long long>(v))));
        }
        long long denom = static_cast<long long>(cnt) + (args.include_self != 0U ? 1LL : 0LL);
        if (denom <= 0LL) {
          denom = 1LL;
        }
        long long q = v / denom;
        const long long r = v % denom;
        if (r < 0LL) {
          q -= 1LL;
        }
        v = q;
#endif
      }
      out_ptr[out_pos] = static_cast<scalar_t>(v);
    }
  }
}
"""


def scatter_kernel_source(signature: AmdScatterSignature) -> str:
    if not isinstance(signature, AmdScatterSignature) or not isinstance(
        signature.dtype, AmdElementwiseDType
    ):
        msg = f"Invalid scatter signature: {signature!r}"
        raise TypeError(msg)
    allowed = _SCATTER_REDUCE_DTYPES if signature.is_reduce else _SCATTER_SRC_DTYPES
    if signature.dtype not in allowed:
        msg = f"Unsupported scatter signature {signature!r}"
        raise ValueError(msg)

    if signature.is_reduce:
        acc_dtype = scatter_compute_dtype(signature.dtype)
        is_float = int(acc_dtype is AmdElementwiseDType.FP32)
        return (
            f"#define AMD_SCATTER_SCALAR_TYPE {signature.dtype.source_type}\n"
            f"#define AMD_SCATTER_ACC_TYPE {acc_dtype.source_type}\n"
            f"#define AMD_SCATTER_IS_FLOAT {is_float}\n"
            + _SCATTER_COMMON_HEADER
            + _SCATTER_REDUCE_BODY
        )

    is_bool = int(signature.dtype is AmdElementwiseDType.BOOL)
    return (
        f"#define AMD_SCATTER_SCALAR_TYPE {signature.dtype.source_type}\n"
        f"#define AMD_SCATTER_IS_BOOL {is_bool}\n" + _SCATTER_COMMON_HEADER + _SCATTER_SRC_BODY
    )


@functools.lru_cache(maxsize=32)
def _compile_scatter_kernel(
    signature: AmdScatterSignature,
    arch: str,
    _comgr_version: tuple[int, int],
) -> "AmdKernelImage":
    return load_hsaco(compile_hip(scatter_kernel_source(signature), arch=arch))


def scatter_kernel(signature: AmdScatterSignature, arch: str = "gfx1200") -> "AmdKernelImage":
    return _compile_scatter_kernel(signature, arch, comgr_version())


def scatter_kernargs(kernel: "AmdKernelImage", spec: AmdScatterSpec) -> bytes:
    if kernel.kernarg_segment_size < AMD_SCATTER_KERNARG_SIZE:
        msg = (
            f"scatter kernel kernarg segment {kernel.kernarg_segment_size} is smaller "
            f"than {AMD_SCATTER_KERNARG_SIZE}"
        )
        raise ValueError(msg)
    outer_dims = [d for d in range(spec.rank) if d != spec.dim]
    outer_rank = len(outer_dims)
    pad = _MAX_OUTER_DIMS - outer_rank
    outer_sizes = (*(spec.idx_sizes[d] for d in outer_dims), *(1,) * pad)
    out_outer_strides = (*(spec.output.strides[d] for d in outer_dims), *(0,) * pad)
    idx_outer_strides = (*(spec.index.strides[d] for d in outer_dims), *(0,) * pad)
    src_outer_strides = (*(spec.src.strides[d] for d in outer_dims), *(0,) * pad)

    return struct.pack(
        _KERNARG_FORMAT,
        spec.output.va,
        spec.index.va,
        spec.src.va,
        spec.acc_va,
        spec.count_va,
        spec.error_va,
        spec.dim_size,
        spec.idx_dim_size,
        spec.output.strides[spec.dim],
        spec.index.strides[spec.dim],
        spec.src.strides[spec.dim],
        *out_outer_strides,
        *idx_outer_strides,
        *src_outer_strides,
        *outer_sizes,
        spec.outer_elements,
        outer_rank,
        _scatter_opcode(spec.operation),
        int(spec.include_self),
        0,
    ).ljust(kernel.kernarg_segment_size, b"\0")


def scatter_launch(spec: AmdScatterSpec) -> tuple[int, int]:
    local_threads = (
        AMD_SCATTER_SRC_LOCAL_THREADS
        if spec.operation is AmdScatterOperation.SCATTER_SRC
        else AMD_SCATTER_REDUCE_LOCAL_THREADS
    )
    workgroups = max(spec.outer_elements, 1)
    return workgroups * local_threads, local_threads


__all__ = [
    "AMD_SCATTER_KERNARG_SIZE",
    "AMD_SCATTER_MAX_LDS_BYTES",
    "AMD_SCATTER_MAX_RANK",
    "AMD_SCATTER_REDUCE_LOCAL_THREADS",
    "AMD_SCATTER_SRC_LOCAL_THREADS",
    "AmdScatterOperation",
    "AmdScatterSignature",
    "AmdScatterSpec",
    "all_scatter_signatures",
    "scatter_compute_dtype",
    "scatter_kernargs",
    "scatter_kernel",
    "scatter_kernel_source",
    "scatter_launch",
    "scatter_signature",
    "scatter_workspace_sizes",
    "validate_scatter_spec",
]
