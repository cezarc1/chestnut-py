import functools
import math
import struct
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import NamedTuple, assert_never

from chestnut_runtime.amd_compiler import AmdKernelImage, comgr_version, compile_hip, load_hsaco
from chestnut_runtime.amd_generic import AmdGenericOperand
from chestnut_runtime.amd_vector import AmdElementwiseDType, _validate_buffer_range
from chestnut_runtime.memory import MemorySpan

AMD_SORT_MAX_RANK = 6
AMD_SORT_LOCAL_THREADS = 256
AMD_SORT_BLOCK_ELEMENTS = 512
AMD_SORT_LDS_BYTES = 8192

_KERNARG_FORMAT = "<7Q6q6I6I6I6I6I"
AMD_SORT_KERNARG_SIZE = struct.calcsize(_KERNARG_FORMAT)

_U32_MAX = 0xFFFFFFFF
_MAX_WORKGROUPS = _U32_MAX // AMD_SORT_LOCAL_THREADS


class AmdSortOperation(IntEnum):
    SORT_LDS = 0
    SORT_BLOCK_INIT = 1
    SORT_MERGE_PASS = 2
    SORT_SCATTER_OUT = 3


@dataclass(frozen=True, slots=True, init=False)
class AmdSortSpec:
    operation: AmdSortOperation
    sizes: tuple[int, ...]
    source: AmdGenericOperand
    sort_extent: int
    in_sort_stride: int
    descending: bool
    out_values: AmdGenericOperand | None
    out_val_sort_stride: int
    out_indices: AmdGenericOperand | None
    out_idx_sort_stride: int
    output_k: int
    run_width: int
    keys_src_va: int
    idx_src_va: int
    keys_dst_va: int
    idx_dst_va: int

    def __init__(  # noqa: PLR0913
        self,
        operation: AmdSortOperation,
        sizes: tuple[int, ...],
        source: AmdGenericOperand,
        sort_extent: int,
        in_sort_stride: int = 1,
        *,
        descending: bool = False,
        out_values: AmdGenericOperand | None = None,
        out_val_sort_stride: int = 1,
        out_indices: AmdGenericOperand | None = None,
        out_idx_sort_stride: int = 1,
        output_k: int | None = None,
        run_width: int = AMD_SORT_BLOCK_ELEMENTS,
        keys_src_va: int = 0,
        idx_src_va: int = 0,
        keys_dst_va: int = 0,
        idx_dst_va: int = 0,
    ) -> None:
        object.__setattr__(self, "operation", operation)
        object.__setattr__(self, "sizes", sizes)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "sort_extent", sort_extent)
        object.__setattr__(self, "in_sort_stride", in_sort_stride)
        object.__setattr__(self, "descending", descending)
        object.__setattr__(self, "out_values", out_values)
        object.__setattr__(self, "out_val_sort_stride", out_val_sort_stride)
        object.__setattr__(self, "out_indices", out_indices)
        object.__setattr__(self, "out_idx_sort_stride", out_idx_sort_stride)
        object.__setattr__(self, "output_k", sort_extent if output_k is None else output_k)
        object.__setattr__(self, "run_width", run_width)
        object.__setattr__(self, "keys_src_va", keys_src_va)
        object.__setattr__(self, "idx_src_va", idx_src_va)
        object.__setattr__(self, "keys_dst_va", keys_dst_va)
        object.__setattr__(self, "idx_dst_va", idx_dst_va)

    @property
    def outer_elements(self) -> int:
        return math.prod(self.sizes) if self.sizes else 1

    @property
    def tiles_per_slice(self) -> int:
        return (self.sort_extent + AMD_SORT_BLOCK_ELEMENTS - 1) // AMD_SORT_BLOCK_ELEMENTS

    @property
    def scatter_tiles_per_slice(self) -> int:
        return (self.output_k + AMD_SORT_BLOCK_ELEMENTS - 1) // AMD_SORT_BLOCK_ELEMENTS


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _span(sizes: tuple[int, ...], strides: tuple[int, ...]) -> int:
    return 1 + sum((size - 1) * stride for size, stride in zip(sizes, strides, strict=True))


def plan_sort_passes(sort_extent: int) -> tuple[int, ...]:
    if not _is_int(sort_extent) or not 1 <= sort_extent <= _U32_MAX:
        msg = f"sort_extent must be a positive u32 integer, got {sort_extent!r}"
        raise ValueError(msg)
    widths: list[int] = []
    width = AMD_SORT_BLOCK_ELEMENTS
    while width < sort_extent:
        widths.append(width)
        width *= 2
    return tuple(widths)


def _check_operand(name: str, operand: AmdGenericOperand, rank: int) -> None:
    if not isinstance(operand, AmdGenericOperand):
        msg = f"sort {name} must be an AmdGenericOperand, got {operand!r}"
        raise TypeError(msg)
    if not isinstance(operand.dtype, AmdElementwiseDType):
        msg = f"sort {name} has unsupported dtype {operand.dtype!r}"
        raise TypeError(msg)
    if len(operand.strides) != rank or not all(
        _is_int(stride) and 0 <= stride <= _U32_MAX for stride in operand.strides
    ):
        msg = f"sort {name} needs {rank} nonnegative u32 strides, got {operand.strides!r}"
        raise ValueError(msg)


def _check_sort_types(spec: AmdSortSpec) -> None:
    if not isinstance(spec, AmdSortSpec):
        msg = f"spec must be an AmdSortSpec, got {spec!r}"
        raise TypeError(msg)
    if not isinstance(spec.operation, AmdSortOperation):
        msg = f"Unsupported sort operation: {spec.operation!r}"
        raise TypeError(msg)
    if not isinstance(spec.descending, bool):
        msg = f"sort descending must be a bool, got {spec.descending!r}"
        raise TypeError(msg)
    if not isinstance(spec.sizes, tuple):
        msg = f"sort sizes must be a tuple of ints, got {spec.sizes!r}"
        raise TypeError(msg)


def _check_sort_shape(spec: AmdSortSpec) -> None:
    _check_sort_types(spec)
    rank = len(spec.sizes)
    if rank > AMD_SORT_MAX_RANK:
        msg = f"sort supports outer rank <= {AMD_SORT_MAX_RANK}, got {rank}"
        raise ValueError(msg)
    if not all(_is_int(size) and 0 < size <= _U32_MAX for size in spec.sizes):
        msg = f"sort sizes must be positive u32 values, got {spec.sizes!r}"
        raise ValueError(msg)
    if not _is_int(spec.sort_extent) or not 1 <= spec.sort_extent <= _U32_MAX:
        msg = f"sort_extent must be a positive u32 value, got {spec.sort_extent!r}"
        raise ValueError(msg)
    if not _is_int(spec.output_k) or not 1 <= spec.output_k <= spec.sort_extent:
        msg = f"output_k must be in 1..{spec.sort_extent}, got {spec.output_k!r}"
        raise ValueError(msg)
    for name, stride in (
        ("in_sort_stride", spec.in_sort_stride),
        ("out_val_sort_stride", spec.out_val_sort_stride),
        ("out_idx_sort_stride", spec.out_idx_sort_stride),
    ):
        if not _is_int(stride) or not 0 <= stride <= _U32_MAX:
            msg = f"sort {name} must be a nonnegative u32 value, got {stride!r}"
            raise ValueError(msg)


def _check_sort_operands(spec: AmdSortSpec) -> None:
    rank = len(spec.sizes)
    _check_operand("source", spec.source, rank)
    if spec.out_values is not None:
        _check_operand("out_values", spec.out_values, rank)
        if spec.out_values.dtype is not spec.source.dtype:
            msg = (
                f"sort out_values dtype {spec.out_values.dtype} must match "
                f"source dtype {spec.source.dtype}"
            )
            raise ValueError(msg)
    if spec.out_indices is not None:
        _check_operand("out_indices", spec.out_indices, rank)
        if spec.out_indices.dtype is not AmdElementwiseDType.INT64:
            msg = f"sort out_indices dtype must be INT64, got {spec.out_indices.dtype}"
            raise ValueError(msg)
    for name, va in (
        ("keys_src_va", spec.keys_src_va),
        ("idx_src_va", spec.idx_src_va),
        ("keys_dst_va", spec.keys_dst_va),
        ("idx_dst_va", spec.idx_dst_va),
    ):
        if not _is_int(va) or va < 0:
            msg = f"sort {name} must be a nonnegative int address, got {va!r}"
            raise ValueError(msg)


def _workgroup_count(spec: AmdSortSpec) -> int:
    if spec.operation is AmdSortOperation.SORT_LDS:
        return spec.outer_elements
    if spec.operation is AmdSortOperation.SORT_SCATTER_OUT:
        return spec.outer_elements * spec.scatter_tiles_per_slice
    return spec.outer_elements * spec.tiles_per_slice


def _check_sort_operation_constraints(spec: AmdSortSpec) -> None:  # noqa: C901, PLR0912
    op = spec.operation
    workgroups = _workgroup_count(spec)
    if workgroups > _MAX_WORKGROUPS:
        msg = f"sort needs {workgroups} workgroups; limit {_MAX_WORKGROUPS}"
        raise ValueError(msg)
    if op is AmdSortOperation.SORT_LDS:
        if spec.sort_extent > AMD_SORT_BLOCK_ELEMENTS:
            msg = (
                f"SORT_LDS supports sort_extent <= {AMD_SORT_BLOCK_ELEMENTS}, "
                f"got {spec.sort_extent}"
            )
            raise ValueError(msg)
        if spec.out_values is None and spec.out_indices is None:
            msg = "SORT_LDS requires at least one of out_values or out_indices"
            raise ValueError(msg)
        if any(
            va != 0 for va in (spec.keys_src_va, spec.idx_src_va, spec.keys_dst_va, spec.idx_dst_va)
        ):
            msg = "SORT_LDS does not use temporary ping-pong buffers"
            raise ValueError(msg)
    elif op is AmdSortOperation.SORT_BLOCK_INIT:
        if spec.keys_dst_va == 0 or spec.idx_dst_va == 0:
            msg = "SORT_BLOCK_INIT requires nonzero keys_dst_va and idx_dst_va"
            raise ValueError(msg)
        if spec.keys_src_va != 0 or spec.idx_src_va != 0:
            msg = "SORT_BLOCK_INIT does not read keys_src_va or idx_src_va"
            raise ValueError(msg)
    elif op is AmdSortOperation.SORT_MERGE_PASS:
        if (
            not _is_int(spec.run_width)
            or spec.run_width < AMD_SORT_BLOCK_ELEMENTS
            or (spec.run_width & (spec.run_width - 1)) != 0
            or spec.run_width >= spec.sort_extent
        ):
            msg = (
                f"SORT_MERGE_PASS run_width must be a power-of-two >= "
                f"{AMD_SORT_BLOCK_ELEMENTS} and < {spec.sort_extent}, got {spec.run_width!r}"
            )
            raise ValueError(msg)
        if 0 in (spec.keys_src_va, spec.idx_src_va, spec.keys_dst_va, spec.idx_dst_va):
            msg = "SORT_MERGE_PASS requires nonzero keys_src/idx_src and keys_dst/idx_dst VAs"
            raise ValueError(msg)
    else:
        if spec.out_values is None and spec.out_indices is None:
            msg = "SORT_SCATTER_OUT requires at least one of out_values or out_indices"
            raise ValueError(msg)
        if spec.out_values is not None and spec.keys_src_va == 0:
            msg = "SORT_SCATTER_OUT with out_values requires a nonzero keys_src_va"
            raise ValueError(msg)
        if spec.out_indices is not None and spec.idx_src_va == 0:
            msg = "SORT_SCATTER_OUT with out_indices requires a nonzero idx_src_va"
            raise ValueError(msg)
        if spec.keys_dst_va != 0 or spec.idx_dst_va != 0:
            msg = "SORT_SCATTER_OUT does not use keys_dst_va or idx_dst_va"
            raise ValueError(msg)


def _strided_output_span(
    name: str,
    operand: AmdGenericOperand,
    sizes: tuple[int, ...],
    output_k: int,
    sort_stride: int,
) -> MemorySpan:
    if any(stride == 0 and size > 1 for size, stride in zip(sizes, operand.strides, strict=True)):
        msg = f"sort {name} must not overlap itself through a zero outer stride"
        raise ValueError(msg)
    if output_k > 1 and sort_stride == 0:
        msg = f"sort {name} must not overlap itself through a zero sort stride"
        raise ValueError(msg)
    elems = _span(sizes, operand.strides) + (output_k - 1) * sort_stride
    _validate_buffer_range(name, operand.va, elems, operand.dtype.element_size)
    return MemorySpan(operand.va, elems * operand.dtype.element_size)


def _exact_in_place_lds(spec: AmdSortSpec) -> bool:
    out_val = spec.out_values
    if out_val is None:
        return False
    if spec.sort_extent > 1 and spec.in_sort_stride == 0:
        return False
    return (
        out_val.va == spec.source.va
        and out_val.dtype is spec.source.dtype
        and out_val.strides == spec.source.strides
        and spec.out_val_sort_stride == spec.in_sort_stride
    )


def _sort_output_spans(spec: AmdSortSpec) -> list[tuple[str, MemorySpan]]:
    if spec.operation in {AmdSortOperation.SORT_LDS, AmdSortOperation.SORT_SCATTER_OUT}:
        spans: list[tuple[str, MemorySpan]] = []
        if spec.out_values is not None:
            spans.append(
                (
                    "out_values",
                    _strided_output_span(
                        "out_values",
                        spec.out_values,
                        spec.sizes,
                        spec.output_k,
                        spec.out_val_sort_stride,
                    ),
                )
            )
        if spec.out_indices is not None:
            spans.append(
                (
                    "out_indices",
                    _strided_output_span(
                        "out_indices",
                        spec.out_indices,
                        spec.sizes,
                        spec.output_k,
                        spec.out_idx_sort_stride,
                    ),
                )
            )
        return spans
    key_size = spec.source.dtype.element_size
    temp_elems = spec.outer_elements * spec.sort_extent
    _validate_buffer_range("keys_dst_va", spec.keys_dst_va, temp_elems, key_size)
    _validate_buffer_range("idx_dst_va", spec.idx_dst_va, temp_elems, 8)
    return [
        ("keys_dst_va", MemorySpan(spec.keys_dst_va, temp_elems * key_size)),
        ("idx_dst_va", MemorySpan(spec.idx_dst_va, temp_elems * 8)),
    ]


def _sort_input_spans(spec: AmdSortSpec) -> list[tuple[str, MemorySpan]]:
    key_size = spec.source.dtype.element_size
    if spec.operation in {AmdSortOperation.SORT_LDS, AmdSortOperation.SORT_BLOCK_INIT}:
        src_elems = (
            _span(spec.sizes, spec.source.strides) + (spec.sort_extent - 1) * spec.in_sort_stride
        )
        _validate_buffer_range("source", spec.source.va, src_elems, key_size)
        return [("source", MemorySpan(spec.source.va, src_elems * key_size))]
    temp_elems = spec.outer_elements * spec.sort_extent
    spans: list[tuple[str, MemorySpan]] = []
    if spec.keys_src_va != 0:
        _validate_buffer_range("keys_src_va", spec.keys_src_va, temp_elems, key_size)
        spans.append(("keys_src_va", MemorySpan(spec.keys_src_va, temp_elems * key_size)))
    if spec.idx_src_va != 0:
        _validate_buffer_range("idx_src_va", spec.idx_src_va, temp_elems, 8)
        spans.append(("idx_src_va", MemorySpan(spec.idx_src_va, temp_elems * 8)))
    return spans


def _reject_sort_overlaps(
    spec: AmdSortSpec,
    out_spans: list[tuple[str, MemorySpan]],
    in_spans: list[tuple[str, MemorySpan]],
) -> None:
    _paired_spans = 2
    if len(out_spans) == _paired_spans and out_spans[0][1].overlaps(out_spans[1][1]):
        msg = f"sort outputs {out_spans[0][0]} and {out_spans[1][0]} must not overlap"
        raise ValueError(msg)
    if len(in_spans) == _paired_spans and in_spans[0][1].overlaps(in_spans[1][1]):
        msg = f"sort inputs {in_spans[0][0]} and {in_spans[1][0]} must not overlap"
        raise ValueError(msg)
    for out_name, out_span in out_spans:
        for in_name, in_span in in_spans:
            if not out_span.overlaps(in_span):
                continue
            if (
                spec.operation is AmdSortOperation.SORT_LDS
                and out_name == "out_values"
                and in_name == "source"
                and _exact_in_place_lds(spec)
            ):
                continue
            msg = f"sort {out_name} must not overlap {in_name}"
            raise ValueError(msg)


def validate_sort_spec(spec: AmdSortSpec) -> tuple[MemorySpan, ...]:
    _check_sort_shape(spec)
    _check_sort_operands(spec)
    _check_sort_operation_constraints(spec)
    out_spans = _sort_output_spans(spec)
    in_spans = _sort_input_spans(spec)
    _reject_sort_overlaps(spec, out_spans, in_spans)
    return (*(span for _, span in out_spans), *(span for _, span in in_spans))


def coalesce_sort_spec(spec: AmdSortSpec) -> AmdSortSpec:
    operands: list[AmdGenericOperand] = [spec.source]
    if spec.out_values is not None:
        operands.append(spec.out_values)
    if spec.out_indices is not None:
        operands.append(spec.out_indices)

    keep = [dim for dim, size in enumerate(spec.sizes) if size != 1]
    sizes = [spec.sizes[dim] for dim in keep]
    strides = [[operand.strides[dim] for dim in keep] for operand in operands]

    dim = len(sizes) - 1
    while dim > 0:
        if all(row[dim - 1] == row[dim] * sizes[dim] for row in strides):
            sizes[dim - 1] *= sizes[dim]
            del sizes[dim]
            for row in strides:
                row[dim - 1] = row[dim]
                del row[dim]
        dim -= 1

    rebuilt = iter(
        replace(operand, strides=tuple(row)) for operand, row in zip(operands, strides, strict=True)
    )
    new_source = next(rebuilt)
    new_out_val = None if spec.out_values is None else next(rebuilt)
    new_out_idx = None if spec.out_indices is None else next(rebuilt)
    return replace(
        spec,
        sizes=tuple(sizes),
        source=new_source,
        out_values=new_out_val,
        out_indices=new_out_idx,
    )


_SORT_SOURCE = r"""
#include "chestnut_common.hip.h"

#define AMD_SORT_MAX_RANK 6
#define AMD_SORT_LOCAL_THREADS 256U
#define AMD_SORT_BLOCK_ELEMENTS 512U

struct ChestnutSortArgs {
  unsigned long long out_val;
  unsigned long long out_idx;
  unsigned long long src;
  unsigned long long keys_src;
  unsigned long long idx_src;
  unsigned long long keys_dst;
  unsigned long long idx_dst;
  long long sort_extent;
  long long output_k;
  long long in_sort_stride;
  long long out_val_sort_stride;
  long long out_idx_sort_stride;
  long long run_width;
  unsigned int outer_elements;
  unsigned int tiles_per_slice;
  unsigned int rank;
  unsigned int opcode;
  unsigned int descending;
  unsigned int reserved;
  unsigned int sizes[AMD_SORT_MAX_RANK];
  unsigned int src_strides[AMD_SORT_MAX_RANK];
  unsigned int out_val_strides[AMD_SORT_MAX_RANK];
  unsigned int out_idx_strides[AMD_SORT_MAX_RANK];
};

typedef AMD_SORT_MEM_TYPE mem_t;
typedef AMD_SORT_LDS_KEY_TYPE lds_key_t;

static __attribute__((device, always_inline)) inline bool comes_before(
    lds_key_t va, long long ia, lds_key_t vb, long long ib, bool descending) {
  if (ib < 0LL) return ia >= 0LL;
  if (ia < 0LL) return false;
#if AMD_SORT_KIND == 0
  unsigned int abs_a = va & AMD_SORT_ABS_MASK;
  unsigned int abs_b = vb & AMD_SORT_ABS_MASK;
  bool na = abs_a > AMD_SORT_INF_BITS;
  bool nb = abs_b > AMD_SORT_INF_BITS;
  if (na && nb) return ia < ib;
  if (na != nb) return descending ? na : nb;
  if (((abs_a | abs_b) == 0U) || (va == vb)) return ia < ib;
  unsigned int sa = (va >> AMD_SORT_SIGN_SHIFT) & 1U;
  unsigned int sb = (vb >> AMD_SORT_SIGN_SHIFT) & 1U;
  bool a_less_b;
  if (sa != sb) {
    a_less_b = sa > sb;
  } else if (sa == 0U) {
    a_less_b = abs_a < abs_b;
  } else {
    a_less_b = abs_a > abs_b;
  }
  return descending ? (!a_less_b) : a_less_b;
#elif AMD_SORT_KIND == 1
  if (va == vb) return ia < ib;
  return descending ? (va > vb) : (va < vb);
#elif AMD_SORT_KIND == 2
  if (va == vb) return ia < ib;
  return descending ? (va > vb) : (va < vb);
#else
  bool ba = (va != 0U);
  bool bb = (vb != 0U);
  if (ba == bb) return ia < ib;
  return descending ? ba : bb;
#endif
}

static __attribute__((device, always_inline)) inline void bitonic_sort_512(
    lds_key_t* lds_key, long long* lds_idx, unsigned int tid, bool descending) {
  for (unsigned int k = 2U; k <= AMD_SORT_BLOCK_ELEMENTS; k <<= 1U) {
    for (unsigned int step = k >> 1U; step > 0U; step >>= 1U) {
      unsigned int low = tid & (step - 1U);
      unsigned int i = ((tid - low) << 1U) + low;
      unsigned int j = i ^ step;
      bool dir = ((i & k) == 0U);
      lds_key_t ki = lds_key[i];
      long long ii = lds_idx[i];
      lds_key_t kj = lds_key[j];
      long long ij = lds_idx[j];
      bool swap = dir ? comes_before(kj, ij, ki, ii, descending)
                      : comes_before(ki, ii, kj, ij, descending);
      if (swap) {
        lds_key[i] = kj;
        lds_idx[i] = ij;
        lds_key[j] = ki;
        lds_idx[j] = ii;
      }
      chestnut_sync_wg();
    }
  }
}

static __attribute__((device, always_inline)) inline long long merge_path_global(
    const mem_t* ks,
    const long long* is,
    long long a_base,
    long long len_a,
    long long b_base,
    long long len_b,
    long long diag,
    bool descending) {
  long long lo = (diag > len_b) ? (diag - len_b) : 0LL;
  long long hi = (diag < len_a) ? diag : len_a;
  while (lo < hi) {
    long long a_mid = lo + ((hi - lo) / 2LL);
    long long b_mid = diag - a_mid;
    lds_key_t ka = (lds_key_t)ks[a_base + a_mid];
    long long ia = is[a_base + a_mid];
    lds_key_t kb = (lds_key_t)ks[b_base + b_mid - 1LL];
    long long ib = is[b_base + b_mid - 1LL];
    if (!comes_before(kb, ib, ka, ia, descending)) {
      lo = a_mid + 1LL;
    } else {
      hi = a_mid;
    }
  }
  return lo;
}

static __attribute__((device, always_inline)) inline unsigned int merge_path_lds(
    const lds_key_t* lds_key,
    const long long* lds_idx,
    unsigned int sub_a,
    unsigned int sub_b,
    unsigned int diag,
    bool descending) {
  unsigned int lo = (diag > sub_b) ? (diag - sub_b) : 0U;
  unsigned int hi = (diag < sub_a) ? diag : sub_a;
  while (lo < hi) {
    unsigned int a_mid = lo + ((hi - lo) >> 1U);
    unsigned int b_mid = diag - a_mid;
    unsigned int b_slot = sub_a + b_mid - 1U;
    if (!comes_before(
            lds_key[b_slot], lds_idx[b_slot], lds_key[a_mid], lds_idx[a_mid], descending)) {
      lo = a_mid + 1U;
    } else {
      hi = a_mid;
    }
  }
  return lo;
}

extern "C" __attribute__((global, amdgpu_flat_work_group_size(256, 256)))
void sort_kernel(ChestnutSortArgs args) {
  __attribute__((shared, aligned(16))) lds_key_t lds_key[AMD_SORT_BLOCK_ELEMENTS];
  __attribute__((shared, aligned(16))) long long lds_idx[AMD_SORT_BLOCK_ELEMENTS];

  const unsigned int tid = __builtin_amdgcn_workitem_id_x();
  const unsigned int wg = __builtin_amdgcn_workgroup_id_x();
  const unsigned int tiles = args.tiles_per_slice > 0U ? args.tiles_per_slice : 1U;
  const unsigned int outer_idx = (args.opcode == 0U) ? wg : (wg / tiles);
  const unsigned int tile_idx = (args.opcode == 0U) ? 0U : (wg % tiles);
  if (outer_idx >= args.outer_elements) return;

  unsigned int rem = outer_idx;
  long long src_base = 0LL;
  long long out_val_base = 0LL;
  long long out_idx_base = 0LL;
#pragma unroll
  for (int d = AMD_SORT_MAX_RANK - 1; d >= 0; --d) {
    if (d < (int)args.rank) {
      unsigned int sz = args.sizes[d] > 0U ? args.sizes[d] : 1U;
      long long coord = (long long)(rem % sz);
      rem /= sz;
      src_base += coord * (long long)args.src_strides[d];
      out_val_base += coord * (long long)args.out_val_strides[d];
      out_idx_base += coord * (long long)args.out_idx_strides[d];
    }
  }

  const bool descending = (args.descending != 0U);

  if (args.opcode == 0U) {
    const mem_t* src_ptr = (const mem_t*)args.src;
    for (unsigned int s = tid; s < AMD_SORT_BLOCK_ELEMENTS; s += AMD_SORT_LOCAL_THREADS) {
      long long pos = (long long)s;
      if (pos < args.sort_extent) {
        lds_key[s] = (lds_key_t)src_ptr[src_base + pos * args.in_sort_stride];
        lds_idx[s] = pos;
      } else {
        lds_key[s] = (lds_key_t)0;
        lds_idx[s] = -1LL;
      }
    }
    chestnut_sync_wg();
    bitonic_sort_512(lds_key, lds_idx, tid, descending);

    mem_t* out_val_ptr = (mem_t*)args.out_val;
    long long* out_idx_ptr = (long long*)args.out_idx;
    for (unsigned int s = tid; s < AMD_SORT_BLOCK_ELEMENTS; s += AMD_SORT_LOCAL_THREADS) {
      long long pos = (long long)s;
      if (pos < args.output_k) {
        if (args.out_val != 0ULL) {
          out_val_ptr[out_val_base + pos * args.out_val_sort_stride] = (mem_t)lds_key[s];
        }
        if (args.out_idx != 0ULL) {
          out_idx_ptr[out_idx_base + pos * args.out_idx_sort_stride] = lds_idx[s];
        }
      }
    }
    return;
  }

  const long long slice_offset = (long long)outer_idx * args.sort_extent;

  if (args.opcode == 1U) {
    const mem_t* src_ptr = (const mem_t*)args.src;
    const long long tile_start = (long long)tile_idx * (long long)AMD_SORT_BLOCK_ELEMENTS;
    for (unsigned int s = tid; s < AMD_SORT_BLOCK_ELEMENTS; s += AMD_SORT_LOCAL_THREADS) {
      long long pos = tile_start + (long long)s;
      if (pos < args.sort_extent) {
        lds_key[s] = (lds_key_t)src_ptr[src_base + pos * args.in_sort_stride];
        lds_idx[s] = pos;
      } else {
        lds_key[s] = (lds_key_t)0;
        lds_idx[s] = -1LL;
      }
    }
    chestnut_sync_wg();
    bitonic_sort_512(lds_key, lds_idx, tid, descending);

    mem_t* kd_ptr = (mem_t*)args.keys_dst;
    long long* id_ptr = (long long*)args.idx_dst;
    for (unsigned int s = tid; s < AMD_SORT_BLOCK_ELEMENTS; s += AMD_SORT_LOCAL_THREADS) {
      long long pos = tile_start + (long long)s;
      if (pos < args.sort_extent) {
        kd_ptr[slice_offset + pos] = (mem_t)lds_key[s];
        id_ptr[slice_offset + pos] = lds_idx[s];
      }
    }
    return;
  }

  if (args.opcode == 2U) {
    const long long w = args.run_width > 0LL ? args.run_width : (long long)AMD_SORT_BLOCK_ELEMENTS;
    const long long pair_w = 2LL * w;
    const long long out_pos0 = (long long)tile_idx * (long long)AMD_SORT_BLOCK_ELEMENTS;
    if (out_pos0 >= args.sort_extent) return;
    long long out_pos1 = out_pos0 + (long long)AMD_SORT_BLOCK_ELEMENTS;
    if (out_pos1 > args.sort_extent) out_pos1 = args.sort_extent;

    const long long run_start = (out_pos0 / pair_w) * pair_w;
    long long mid = run_start + w;
    if (mid > args.sort_extent) mid = args.sort_extent;
    long long run_end = run_start + pair_w;
    if (run_end > args.sort_extent) run_end = args.sort_extent;

    const long long len_a = mid - run_start;
    const long long len_b = run_end - mid;
    const long long diag0 = out_pos0 - run_start;
    const long long diag1 = out_pos1 - run_start;
    const unsigned int tile_count = (unsigned int)(diag1 - diag0);

    const mem_t* ks_ptr = (const mem_t*)args.keys_src;
    const long long* is_ptr = (const long long*)args.idx_src;
    const long long a_base = slice_offset + run_start;
    const long long b_base = slice_offset + mid;
    const long long a0 =
        merge_path_global(ks_ptr, is_ptr, a_base, len_a, b_base, len_b, diag0, descending);
    const long long a1 =
        merge_path_global(ks_ptr, is_ptr, a_base, len_a, b_base, len_b, diag1, descending);
    const long long b0 = diag0 - a0;
    const unsigned int sub_a = (unsigned int)(a1 - a0);
    const unsigned int sub_b = tile_count - sub_a;

    for (unsigned int s = tid; s < AMD_SORT_BLOCK_ELEMENTS; s += AMD_SORT_LOCAL_THREADS) {
      if (s < sub_a) {
        long long g = slice_offset + run_start + a0 + (long long)s;
        lds_key[s] = (lds_key_t)ks_ptr[g];
        lds_idx[s] = is_ptr[g];
      } else if (s < tile_count) {
        long long g = slice_offset + mid + b0 + (long long)(s - sub_a);
        lds_key[s] = (lds_key_t)ks_ptr[g];
        lds_idx[s] = is_ptr[g];
      }
    }
    chestnut_sync_wg();

    mem_t* kd_ptr = (mem_t*)args.keys_dst;
    long long* id_ptr = (long long*)args.idx_dst;
    for (unsigned int s = tid; s < AMD_SORT_BLOCK_ELEMENTS; s += AMD_SORT_LOCAL_THREADS) {
      if (s < tile_count) {
        unsigned int la = merge_path_lds(lds_key, lds_idx, sub_a, sub_b, s, descending);
        unsigned int lb = s - la;
        unsigned int pick;
        if (la >= sub_a) {
          pick = sub_a + lb;
        } else if (lb >= sub_b) {
          pick = la;
        } else {
          unsigned int b_pos = sub_a + lb;
          pick = comes_before(
                     lds_key[b_pos], lds_idx[b_pos], lds_key[la], lds_idx[la], descending)
                     ? b_pos
                     : la;
        }
        long long dst_pos = slice_offset + out_pos0 + (long long)s;
        kd_ptr[dst_pos] = (mem_t)lds_key[pick];
        id_ptr[dst_pos] = lds_idx[pick];
      }
    }
    return;
  }

  if (args.opcode == 3U) {
    const mem_t* ks_ptr = (const mem_t*)args.keys_src;
    const long long* is_ptr = (const long long*)args.idx_src;
    mem_t* out_val_ptr = (mem_t*)args.out_val;
    long long* out_idx_ptr = (long long*)args.out_idx;
    const long long tile_start = (long long)tile_idx * (long long)AMD_SORT_BLOCK_ELEMENTS;
    for (unsigned int s = tid; s < AMD_SORT_BLOCK_ELEMENTS; s += AMD_SORT_LOCAL_THREADS) {
      long long pos = tile_start + (long long)s;
      if (pos < args.output_k) {
        if (args.out_val != 0ULL) {
          out_val_ptr[out_val_base + pos * args.out_val_sort_stride] =
              ks_ptr[slice_offset + pos];
        }
        if (args.out_idx != 0ULL) {
          out_idx_ptr[out_idx_base + pos * args.out_idx_sort_stride] =
              is_ptr[slice_offset + pos];
        }
      }
    }
  }
}
"""


class _SortKeyKind(IntEnum):
    FLOAT = 0
    SIGNED = 1
    UNSIGNED = 2
    BOOL = 3


class _SortDTypeDefines(NamedTuple):
    mem_type: str
    lds_key_type: str
    kind: _SortKeyKind
    sign_shift: str = "0U"
    abs_mask: str = "0U"
    inf_bits: str = "0U"


def _sort_dtype_defines(dtype: AmdElementwiseDType) -> _SortDTypeDefines:
    match dtype:
        case AmdElementwiseDType.FP32:
            return _SortDTypeDefines(
                mem_type="unsigned int",
                lds_key_type="unsigned int",
                kind=_SortKeyKind.FLOAT,
                sign_shift="31U",
                abs_mask="0x7FFFFFFFU",
                inf_bits="0x7F800000U",
            )
        case AmdElementwiseDType.FP16:
            return _SortDTypeDefines(
                mem_type="unsigned short",
                lds_key_type="unsigned int",
                kind=_SortKeyKind.FLOAT,
                sign_shift="15U",
                abs_mask="0x7FFFU",
                inf_bits="0x7C00U",
            )
        case AmdElementwiseDType.BF16:
            return _SortDTypeDefines(
                mem_type="unsigned short",
                lds_key_type="unsigned int",
                kind=_SortKeyKind.FLOAT,
                sign_shift="15U",
                abs_mask="0x7FFFU",
                inf_bits="0x7F80U",
            )
        case AmdElementwiseDType.INT64:
            return _SortDTypeDefines("long long", "long long", _SortKeyKind.SIGNED)
        case AmdElementwiseDType.INT32:
            return _SortDTypeDefines("int", "int", _SortKeyKind.SIGNED)
        case AmdElementwiseDType.UINT8:
            return _SortDTypeDefines("unsigned char", "unsigned int", _SortKeyKind.UNSIGNED)
        case AmdElementwiseDType.BOOL:
            return _SortDTypeDefines("unsigned char", "unsigned int", _SortKeyKind.BOOL)
        case unreachable:
            assert_never(unreachable)


def sort_kernel_source(dtype: AmdElementwiseDType) -> str:
    if not isinstance(dtype, AmdElementwiseDType):
        msg = f"Unsupported sort key dtype: {dtype!r}"
        raise TypeError(msg)
    defines = _sort_dtype_defines(dtype)
    return (
        f"#define AMD_SORT_MEM_TYPE {defines.mem_type}\n"
        f"#define AMD_SORT_LDS_KEY_TYPE {defines.lds_key_type}\n"
        f"#define AMD_SORT_KIND {int(defines.kind)}\n"
        f"#define AMD_SORT_SIGN_SHIFT {defines.sign_shift}\n"
        f"#define AMD_SORT_ABS_MASK {defines.abs_mask}\n"
        f"#define AMD_SORT_INF_BITS {defines.inf_bits}\n" + _SORT_SOURCE
    )


@functools.lru_cache(maxsize=16)
def _compile_sort_kernel(
    dtype: AmdElementwiseDType, arch: str, _comgr_version: tuple[int, int]
) -> AmdKernelImage:
    return load_hsaco(compile_hip(sort_kernel_source(dtype), arch=arch))


def sort_kernel(dtype: AmdElementwiseDType, arch: str = "gfx1200") -> AmdKernelImage:
    if not isinstance(dtype, AmdElementwiseDType):
        msg = f"Unsupported sort key dtype: {dtype!r}"
        raise TypeError(msg)
    return _compile_sort_kernel(dtype, arch, comgr_version())


def sort_kernargs(kernel: AmdKernelImage, spec: AmdSortSpec) -> bytes:
    if kernel.kernarg_segment_size < AMD_SORT_KERNARG_SIZE:
        msg = (
            f"sort kernel kernarg segment {kernel.kernarg_segment_size} is smaller "
            f"than {AMD_SORT_KERNARG_SIZE}"
        )
        raise ValueError(msg)
    rank = len(spec.sizes)
    pad = AMD_SORT_MAX_RANK - rank
    sizes = (*spec.sizes, *(1,) * pad)
    src_strides = (*spec.source.strides, *(0,) * pad)
    out_val_va = 0 if spec.out_values is None else spec.out_values.va
    out_idx_va = 0 if spec.out_indices is None else spec.out_indices.va
    out_val_strides = (
        (0,) * AMD_SORT_MAX_RANK
        if spec.out_values is None
        else (*spec.out_values.strides, *(0,) * pad)
    )
    out_idx_strides = (
        (0,) * AMD_SORT_MAX_RANK
        if spec.out_indices is None
        else (*spec.out_indices.strides, *(0,) * pad)
    )
    if spec.operation is AmdSortOperation.SORT_LDS:
        tiles = 1
    elif spec.operation is AmdSortOperation.SORT_SCATTER_OUT:
        tiles = spec.scatter_tiles_per_slice
    else:
        tiles = spec.tiles_per_slice
    return struct.pack(
        _KERNARG_FORMAT,
        out_val_va,
        out_idx_va,
        spec.source.va,
        spec.keys_src_va,
        spec.idx_src_va,
        spec.keys_dst_va,
        spec.idx_dst_va,
        spec.sort_extent,
        spec.output_k,
        spec.in_sort_stride,
        spec.out_val_sort_stride,
        spec.out_idx_sort_stride,
        spec.run_width,
        spec.outer_elements,
        tiles,
        rank,
        int(spec.operation),
        int(spec.descending),
        0,
        *sizes,
        *src_strides,
        *out_val_strides,
        *out_idx_strides,
    ).ljust(kernel.kernarg_segment_size, b"\0")


def sort_launch(spec: AmdSortSpec) -> tuple[int, int]:
    return _workgroup_count(spec) * AMD_SORT_LOCAL_THREADS, AMD_SORT_LOCAL_THREADS


__all__ = [
    "AMD_SORT_BLOCK_ELEMENTS",
    "AMD_SORT_KERNARG_SIZE",
    "AMD_SORT_LDS_BYTES",
    "AMD_SORT_LOCAL_THREADS",
    "AMD_SORT_MAX_RANK",
    "AmdSortOperation",
    "AmdSortSpec",
    "coalesce_sort_spec",
    "plan_sort_passes",
    "sort_kernargs",
    "sort_kernel",
    "sort_kernel_source",
    "sort_launch",
    "validate_sort_spec",
]
