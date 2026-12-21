import ctypes
import functools
import math
import struct
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import TYPE_CHECKING

from chestnut_runtime.amd_compiler import comgr_version, compile_hip, load_hsaco
from chestnut_runtime.amd_queue import _U32_MAX
from chestnut_runtime.amd_vector import (
    _LOCAL_THREADS,
    _MAX_ELEMENT_COUNT,
    AmdElementwiseDType,
    _validate_buffer_range,
)
from chestnut_runtime.memory import MemorySpan

if TYPE_CHECKING:
    from chestnut_runtime.amd_compiler import AmdKernelImage

AMD_GENERIC_MAX_RANK = 6

_POINTWISE_LIMIT = 70
_KERNARG_FORMAT = f"<QQQQQQIIIiIIII{AMD_GENERIC_MAX_RANK}I{4 * AMD_GENERIC_MAX_RANK}I"
AMD_GENERIC_KERNARG_SIZE = struct.calcsize(_KERNARG_FORMAT)

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_U64_MASK = 0xFFFF_FFFF_FFFF_FFFF


class AmdGenericOperation(IntEnum):
    COPY = 0
    FILL = 1
    NEG = 2
    ABS = 3
    EXP = 4
    LOG = 5
    SQRT = 6
    RSQRT = 7
    SIGMOID = 8
    RECIPROCAL = 9
    TANH = 10
    SIN = 11
    COS = 12
    LOGICAL_NOT = 13
    POW_SCALAR = 14
    ERF = 15
    ARANGE = 16
    CEIL = 17
    FLOOR = 18
    TRUNC = 19
    ROUND = 20
    ASIN = 21
    ACOS = 22
    ATAN = 23
    BITWISE_NOT = 24
    ADD = 30
    SUB = 31
    MUL = 32
    DIV = 33
    MAXIMUM = 34
    MINIMUM = 35
    EQ = 36
    NE = 37
    LT = 38
    LE = 39
    GT = 40
    GE = 41
    LOGICAL_AND = 42
    LOGICAL_OR = 43
    POW = 44
    ATAN2 = 45
    FMOD = 46
    REMAINDER = 47
    BITWISE_AND = 48
    BITWISE_OR = 49
    BITWISE_XOR = 50
    BITWISE_LEFT_SHIFT = 51
    BITWISE_RIGHT_SHIFT = 52
    DIV_TRUNC = 53
    DIV_FLOOR = 54
    WHERE = 55
    DROPOUT = 56
    DROPOUT_MASK = 57
    MASKED_SCALE = 58
    SUM = 70
    AMAX = 71
    AMIN = 72
    DOT = 73
    GATHER = 74
    SCATTER_VALUE = 75
    INDEX_PUT = 76
    ARGMAX = 77
    ARGMIN = 78
    RANK = 79


_FLOAT_DTYPES = frozenset(
    {AmdElementwiseDType.FP32, AmdElementwiseDType.FP16, AmdElementwiseDType.BF16}
)
_FLOAT_ONLY = frozenset(
    {
        AmdGenericOperation.EXP,
        AmdGenericOperation.LOG,
        AmdGenericOperation.SQRT,
        AmdGenericOperation.RSQRT,
        AmdGenericOperation.SIGMOID,
        AmdGenericOperation.RECIPROCAL,
        AmdGenericOperation.TANH,
        AmdGenericOperation.SIN,
        AmdGenericOperation.COS,
        AmdGenericOperation.POW_SCALAR,
        AmdGenericOperation.ERF,
        AmdGenericOperation.ASIN,
        AmdGenericOperation.ACOS,
        AmdGenericOperation.ATAN,
        AmdGenericOperation.DIV,
        AmdGenericOperation.POW,
        AmdGenericOperation.ATAN2,
        AmdGenericOperation.DROPOUT,
    }
)
_BITWISE_SHIFTS = frozenset(
    {
        AmdGenericOperation.BITWISE_LEFT_SHIFT,
        AmdGenericOperation.BITWISE_RIGHT_SHIFT,
    }
)
_INTEGER_ONLY = _BITWISE_SHIFTS | {
    AmdGenericOperation.BITWISE_NOT,
    AmdGenericOperation.BITWISE_AND,
    AmdGenericOperation.BITWISE_OR,
    AmdGenericOperation.BITWISE_XOR,
}
_UNARY = frozenset(op for op in AmdGenericOperation if op < AmdGenericOperation.ADD) - {
    AmdGenericOperation.FILL,
    AmdGenericOperation.ARANGE,
}
# Inputs each operation requires; True means a tensor, False a scalar-capable slot.
_INPUTS: dict[AmdGenericOperation, tuple[bool, ...]] = {
    **dict.fromkeys(_UNARY, (True,)),
    AmdGenericOperation.FILL: (),
    AmdGenericOperation.ARANGE: (),
    **{
        op: (True, False)
        for op in AmdGenericOperation
        if AmdGenericOperation.ADD <= op < AmdGenericOperation.WHERE
    },
    AmdGenericOperation.WHERE: (True, True, True),
    AmdGenericOperation.DROPOUT: (True, False),
    AmdGenericOperation.DROPOUT_MASK: (),
    AmdGenericOperation.MASKED_SCALE: (True, True),
    AmdGenericOperation.SUM: (True,),
    AmdGenericOperation.AMAX: (True,),
    AmdGenericOperation.AMIN: (True,),
    AmdGenericOperation.DOT: (True, True),
    AmdGenericOperation.GATHER: (True, True),
    AmdGenericOperation.SCATTER_VALUE: (True, True),
    AmdGenericOperation.INDEX_PUT: (True, True, True),
    AmdGenericOperation.ARGMAX: (True,),
    AmdGenericOperation.ARGMIN: (True,),
    AmdGenericOperation.RANK: (True,),
}
# Operations that read the coordinate of output dimension ``e3`` cannot coalesce dims.
_SELECTS_DIMENSION = frozenset({AmdGenericOperation.SCATTER_VALUE, AmdGenericOperation.INDEX_PUT})
# RANK also reads that coordinate but, unlike the scatters, may never run in place.
_READS_COORDINATE = _SELECTS_DIMENSION | {AmdGenericOperation.RANK}
_REDUCTIONS = frozenset(
    {
        AmdGenericOperation.SUM,
        AmdGenericOperation.AMAX,
        AmdGenericOperation.AMIN,
        AmdGenericOperation.ARGMAX,
        AmdGenericOperation.ARGMIN,
    }
)
_NONEMPTY_SOURCE = frozenset(
    {
        AmdGenericOperation.AMAX,
        AmdGenericOperation.AMIN,
        AmdGenericOperation.ARGMAX,
        AmdGenericOperation.ARGMIN,
        AmdGenericOperation.GATHER,
    }
)
# FP32 compute represents indices exactly only up to 2**24.
_MAX_ARG_EXTENT = 1 << 24
# Input slots holding int64 indices rather than values.
_INDEX_INPUTS = {
    AmdGenericOperation.GATHER: 1,
    AmdGenericOperation.SCATTER_VALUE: 1,
    AmdGenericOperation.INDEX_PUT: 1,
}


@dataclass(frozen=True, slots=True)
class AmdGenericOperand:
    va: int
    dtype: AmdElementwiseDType
    strides: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class AmdGenericSpec:
    operation: AmdGenericOperation
    sizes: tuple[int, ...]
    output: AmdGenericOperand
    inputs: tuple[AmdGenericOperand | None, ...] = ()
    scalars: tuple[int | float, int | float] = (1, 0)
    extras: tuple[int, int, int, int] = (0, 0, 0, 0)

    @property
    def element_count(self) -> int:
        return math.prod(self.sizes)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _span(sizes: tuple[int, ...], strides: tuple[int, ...]) -> int:
    return 1 + sum((size - 1) * stride for size, stride in zip(sizes, strides, strict=True))


def _extra_span(spec: AmdGenericSpec, slot: int) -> int:
    op = spec.operation
    e0, e1, e2, _ = spec.extras
    if op in _REDUCTIONS:
        return (e0 - 1) * e1 if slot == 0 else 0
    if op is AmdGenericOperation.DOT:
        return (e0 - 1) * (e1 if slot == 0 else e2)
    if op is AmdGenericOperation.GATHER:
        return (e1 - 1) * e0 if slot == 0 else 0
    if op is AmdGenericOperation.SCATTER_VALUE:
        return (e0 - 1) * e1 if slot == 1 else 0
    if op is AmdGenericOperation.INDEX_PUT:
        return (e0 - 1) * (e1 if slot == 1 else e2) if slot else 0
    return 0


def generic_compute_dtype(spec: AmdGenericSpec) -> AmdElementwiseDType:
    index_slot = _INDEX_INPUTS.get(spec.operation)
    values = [spec.output.dtype]
    for slot, operand in enumerate(spec.inputs):
        if operand is None or slot == index_slot:
            continue
        if spec.operation is AmdGenericOperation.WHERE and slot == 0:
            continue
        values.append(operand.dtype)
    if any(dtype in _FLOAT_DTYPES for dtype in values):
        return AmdElementwiseDType.FP32
    return AmdElementwiseDType.INT64


def _check_operand(name: str, operand: AmdGenericOperand, rank: int) -> None:
    if not isinstance(operand, AmdGenericOperand):
        msg = f"{name} must be an AmdGenericOperand, got {operand!r}"
        raise TypeError(msg)
    if not isinstance(operand.dtype, AmdElementwiseDType):
        msg = f"{name} dtype must be an AmdElementwiseDType, got {operand.dtype!r}"
        raise TypeError(msg)
    if len(operand.strides) != rank or not all(
        _is_int(stride) and 0 <= stride <= _U32_MAX for stride in operand.strides
    ):
        msg = f"{name} needs {rank} nonnegative u32 strides, got {operand.strides!r}"
        raise ValueError(msg)


def _check_shape(spec: AmdGenericSpec) -> None:
    rank = len(spec.sizes)
    if rank > AMD_GENERIC_MAX_RANK:
        msg = f"generic operations support rank <= {AMD_GENERIC_MAX_RANK}, got {rank}"
        raise ValueError(msg)
    if not all(_is_int(size) and 0 < size <= _U32_MAX for size in spec.sizes):
        msg = f"generic sizes must be positive u32 values, got {spec.sizes!r}"
        raise ValueError(msg)
    if spec.element_count > _MAX_ELEMENT_COUNT:
        msg = f"generic output has {spec.element_count} elements; limit {_MAX_ELEMENT_COUNT}"
        raise ValueError(msg)
    if not all(_is_int(extra) and 0 <= extra <= _U32_MAX for extra in spec.extras[:3]):
        msg = f"generic extents and strides must be nonnegative u32 values, got {spec.extras!r}"
        raise ValueError(msg)
    if not _is_int(spec.extras[3]) or not -1 <= spec.extras[3] < max(rank, 1):
        msg = f"generic selected dimension must be -1 or an output dim, got {spec.extras[3]!r}"
        raise ValueError(msg)
    _scalar_slots = 2
    if len(spec.scalars) != _scalar_slots or not all(
        isinstance(value, (int, float)) and not isinstance(value, bool) for value in spec.scalars
    ):
        msg = f"generic scalars must be two numbers, got {spec.scalars!r}"
        raise TypeError(msg)


def _check_operands(spec: AmdGenericSpec) -> None:
    op, rank = spec.operation, len(spec.sizes)
    required = _INPUTS[op]
    if len(spec.inputs) != len(required):
        msg = f"{op.name} takes {len(required)} inputs, got {len(spec.inputs)}"
        raise ValueError(msg)
    _check_operand("output", spec.output, rank)
    if any(
        stride == 0 and size > 1
        for size, stride in zip(spec.sizes, spec.output.strides, strict=True)
    ):
        msg = "generic output must not overlap itself through a zero stride"
        raise ValueError(msg)
    for slot, (operand, tensor) in enumerate(zip(spec.inputs, required, strict=True)):
        if operand is not None:
            _check_operand(f"input {slot}", operand, rank)
        elif tensor:
            msg = f"{op.name} input {slot} must be a tensor"
            raise ValueError(msg)


def _input_dtype(spec: AmdGenericSpec, slot: int) -> AmdElementwiseDType | None:
    operand = spec.inputs[slot]
    return None if operand is None else operand.dtype


def _check_bool_operands(spec: AmdGenericSpec) -> None:
    op = spec.operation
    if op is AmdGenericOperation.WHERE and _input_dtype(spec, 0) is not AmdElementwiseDType.BOOL:
        msg = "WHERE condition must be BOOL"
        raise ValueError(msg)
    if (
        op is AmdGenericOperation.MASKED_SCALE
        and _input_dtype(spec, 1) is not AmdElementwiseDType.BOOL
    ):
        msg = "MASKED_SCALE mask must be BOOL"
        raise ValueError(msg)
    if op is AmdGenericOperation.DROPOUT_MASK and spec.output.dtype is not AmdElementwiseDType.BOOL:
        msg = "DROPOUT_MASK output must be BOOL"
        raise ValueError(msg)
    if op in _BITWISE_SHIFTS and spec.output.dtype is AmdElementwiseDType.BOOL:
        msg = f"{op.name} output must not be BOOL"
        raise ValueError(msg)


def _scalars_use_float_bits(spec: AmdGenericSpec) -> bool:
    return (
        spec.operation is AmdGenericOperation.DROPOUT_MASK
        or generic_compute_dtype(spec) is AmdElementwiseDType.FP32
    )


def _encode_f32_scalar_bits(value: float) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"generic scalar must be an int or float, got {value!r}"
        raise TypeError(msg)
    try:
        f_val = ctypes.c_float(float(value)).value
    except OverflowError:
        f_val = -math.inf if value < 0 else math.inf
    return int(struct.unpack("<I", struct.pack("<f", f_val))[0])


def _coerce_i64_scalar(value: float) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"generic scalar must be an int or float, got {value!r}"
        raise TypeError(msg)
    if isinstance(value, int):
        if not _INT64_MIN <= value <= _INT64_MAX:
            msg = f"generic int64 scalar {value} out of range [{_INT64_MIN}, {_INT64_MAX}]"
            raise ValueError(msg)
        return value
    if math.isnan(value):
        return 0
    if value <= -float(1 << 63):
        return _INT64_MIN
    if value >= float(1 << 63):
        return _INT64_MAX
    return math.trunc(value)


def _encode_generic_scalars(spec: AmdGenericSpec) -> tuple[int, int]:
    s0, s1 = spec.scalars
    if _scalars_use_float_bits(spec):
        return _encode_f32_scalar_bits(s0), _encode_f32_scalar_bits(s1)
    return _coerce_i64_scalar(s0) & _U64_MASK, _coerce_i64_scalar(s1) & _U64_MASK


def _check_compute_dtype(spec: AmdGenericSpec) -> None:
    op = spec.operation
    compute = generic_compute_dtype(spec)
    if op in _FLOAT_ONLY and compute is not AmdElementwiseDType.FP32:
        msg = f"{op.name} requires a floating operand or output"
        raise ValueError(msg)
    if op in _INTEGER_ONLY and compute is not AmdElementwiseDType.INT64:
        msg = f"{op.name} requires integer or bool operands and output"
        raise ValueError(msg)
    _encode_generic_scalars(spec)


def _check_operation(spec: AmdGenericSpec) -> None:
    op = spec.operation
    _check_compute_dtype(spec)
    index_slot = _INDEX_INPUTS.get(op)
    if index_slot is not None and _input_dtype(spec, index_slot) is not AmdElementwiseDType.INT64:
        msg = f"{op.name} indices must be INT64"
        raise ValueError(msg)
    _check_bool_operands(spec)
    extent = spec.extras[1] if op is AmdGenericOperation.GATHER else spec.extras[0]
    if op in _NONEMPTY_SOURCE and extent == 0:
        msg = f"{op.name} needs a nonempty source extent"
        raise ValueError(msg)
    arg = op in {AmdGenericOperation.ARGMAX, AmdGenericOperation.ARGMIN, AmdGenericOperation.RANK}
    if arg and spec.output.dtype is not AmdElementwiseDType.INT64:
        msg = f"{op.name} writes INT64 indices"
        raise ValueError(msg)
    if arg and extent > _MAX_ARG_EXTENT:
        msg = f"{op.name} supports reduction extents up to {_MAX_ARG_EXTENT}, got {extent}"
        raise ValueError(msg)
    if op in _READS_COORDINATE and spec.extras[3] < 0:
        msg = f"{op.name} needs a selected output dimension"
        raise ValueError(msg)
    if op is AmdGenericOperation.RANK:
        _check_rank_row(spec)


def _check_rank_row(spec: AmdGenericSpec) -> None:
    e0, e1, _, dim = spec.extras
    source = spec.inputs[0]
    if source is None or e0 != spec.sizes[dim] or e1 != source.strides[dim]:
        msg = "RANK extent and stride must match the input's selected dimension"
        raise ValueError(msg)


def validate_generic_spec(spec: AmdGenericSpec) -> tuple[MemorySpan, ...]:
    if not isinstance(spec.operation, AmdGenericOperation):
        msg = f"Unsupported generic operation: {spec.operation!r}"
        raise TypeError(msg)
    _check_shape(spec)
    _check_operands(spec)
    _check_operation(spec)
    ranges = [_operand_range("output", spec.output, spec.sizes, 0)]
    for slot, operand in enumerate(spec.inputs):
        if operand is not None:
            extra = max(_extra_span(spec, slot), 0)
            ranges.append(_operand_range(f"input {slot}", operand, spec.sizes, extra))
    _reject_generic_overlap(spec, ranges)
    return tuple(ranges)


def _operand_range(
    name: str, operand: AmdGenericOperand, sizes: tuple[int, ...], extra: int
) -> MemorySpan:
    elements = _span(sizes, operand.strides) + extra
    _validate_buffer_range(name, operand.va, elements, operand.dtype.element_size)
    return MemorySpan(operand.va, elements * operand.dtype.element_size)


def _reject_generic_overlap(spec: AmdGenericSpec, ranges: list[MemorySpan]) -> None:
    output_span = ranges[0]
    tensor_slots = [slot for slot, operand in enumerate(spec.inputs) if operand is not None]
    for slot, input_span in zip(tensor_slots, ranges[1:], strict=True):
        if not output_span.overlaps(input_span):
            continue
        operand = spec.inputs[slot]
        reusable = spec.operation < _POINTWISE_LIMIT or (
            slot == 0 and spec.operation in _SELECTS_DIMENSION
        )
        exact = (
            reusable
            and operand is not None
            and input_span.va == output_span.va
            and operand.strides == spec.output.strides
            and operand.dtype is spec.output.dtype
        )
        if not exact:
            msg = f"generic output overlaps input {slot}; only exact in-place reuse is allowed"
            raise ValueError(msg)


def coalesce_generic_spec(spec: AmdGenericSpec) -> AmdGenericSpec:
    if spec.operation in _READS_COORDINATE:
        return spec
    operands = [spec.output, *(operand for operand in spec.inputs if operand is not None)]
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
    output = next(rebuilt)
    inputs = tuple(None if operand is None else next(rebuilt) for operand in spec.inputs)
    return replace(spec, sizes=tuple(sizes), output=output, inputs=inputs)


_GENERIC_SOURCE = r"""
#include "chestnut_common.hip.h"

#define AMD_GENERIC_MAX_RANK 6
extern "C" __attribute__((device)) float __ocml_asin_f32(float);
extern "C" __attribute__((device)) float __ocml_acos_f32(float);
extern "C" __attribute__((device)) float __ocml_atan_f32(float);
extern "C" __attribute__((device)) float __ocml_atan2_f32(float, float);

struct ChestnutGenericArgs {
  unsigned long long out;
  unsigned long long in0;
  unsigned long long in1;
  unsigned long long in2;
  unsigned long long s0_bits;
  unsigned long long s1_bits;
  unsigned int e0;
  unsigned int e1;
  unsigned int e2;
  int e3;
  unsigned int n;
  unsigned int rank;
  unsigned int opcode;
  unsigned int reserved;
  unsigned int sizes[AMD_GENERIC_MAX_RANK];
  unsigned int strides[4][AMD_GENERIC_MAX_RANK];
};

typedef AMD_GENERIC_COMPUTE_TYPE compute_t;
typedef AMD_GENERIC_OUT_TYPE out_t;
typedef AMD_GENERIC_IN0_TYPE in0_t;
typedef AMD_GENERIC_IN1_TYPE in1_t;
typedef AMD_GENERIC_IN2_TYPE in2_t;

static __attribute__((device, unused)) inline bool chestnut_isnan(float v) {
  return v != v;
}
static __attribute__((device, unused)) inline bool chestnut_isnan(long long) {
  return false;
}

static __attribute__((device, unused)) inline float chestnut_unpack_scalar(
    unsigned long long bits, float) {
  return __builtin_bit_cast(float, (unsigned int)bits);
}
static __attribute__((device, unused)) inline long long chestnut_unpack_scalar(
    unsigned long long bits, long long) {
  return (long long)bits;
}

static __attribute__((device, unused)) inline float chestnut_neg(float x) {
  return -x;
}
static __attribute__((device, unused)) inline long long chestnut_neg(long long x) {
  return (long long)(-(unsigned long long)x);
}

static __attribute__((device, unused)) inline float chestnut_abs(float x) {
  return __builtin_fabsf(x);
}
static __attribute__((device, unused)) inline long long chestnut_abs(long long x) {
  return x < 0LL ? (long long)(-(unsigned long long)x) : x;
}

static __attribute__((device, unused)) inline float chestnut_add(float x, float y) {
  return x + y;
}
static __attribute__((device, unused)) inline long long chestnut_add(long long x, long long y) {
  return chestnut_i64_add(x, y);
}

static __attribute__((device, unused)) inline float chestnut_sub(float x, float y) {
  return x - y;
}
static __attribute__((device, unused)) inline long long chestnut_sub(long long x, long long y) {
  return (long long)(((unsigned long long)x) - ((unsigned long long)y));
}

static __attribute__((device, unused)) inline float chestnut_mul(float x, float y) {
  return x * y;
}
static __attribute__((device, unused)) inline long long chestnut_mul(long long x, long long y) {
  return chestnut_i64_mul(x, y);
}

static __attribute__((device, unused)) inline float chestnut_div(float x, float y) {
  return x / y;
}
static __attribute__((device, unused)) inline long long chestnut_div(long long, long long) {
  return 0LL;
}

static __attribute__((device, unused)) inline float chestnut_ceil(float x) {
  return __builtin_ceilf(x);
}
static __attribute__((device, unused)) inline long long chestnut_ceil(long long x) {
  return x;
}

static __attribute__((device, unused)) inline float chestnut_floor(float x) {
  return __builtin_floorf(x);
}
static __attribute__((device, unused)) inline long long chestnut_floor(long long x) {
  return x;
}

static __attribute__((device, unused)) inline float chestnut_trunc(float x) {
  return __builtin_truncf(x);
}
static __attribute__((device, unused)) inline long long chestnut_trunc(long long x) {
  return x;
}

static __attribute__((device, unused)) inline float chestnut_round(float x) {
  return __builtin_rintf(x);
}
static __attribute__((device, unused)) inline long long chestnut_round(long long x) {
  return x;
}

static __attribute__((device, unused)) inline float chestnut_asin(float x) {
  return __ocml_asin_f32(x);
}
static __attribute__((device, unused)) inline long long chestnut_asin(long long) {
  return 0LL;
}

static __attribute__((device, unused)) inline float chestnut_acos(float x) {
  return __ocml_acos_f32(x);
}
static __attribute__((device, unused)) inline long long chestnut_acos(long long) {
  return 0LL;
}

static __attribute__((device, unused)) inline float chestnut_atan(float x) {
  return __ocml_atan_f32(x);
}
static __attribute__((device, unused)) inline long long chestnut_atan(long long) {
  return 0LL;
}

static __attribute__((device, unused)) inline float chestnut_atan2(float x, float y) {
  return __ocml_atan2_f32(x, y);
}
static __attribute__((device, unused)) inline long long chestnut_atan2(long long, long long) {
  return 0LL;
}

// Exact IEEE-754 binary32 fmod in 32-bit integer arithmetic: __ocml_fmod_f32 widens to f64
// for v_frexp_exp_i32_f64, emitting 1/16-rate FP64 instructions on gfx1200.
static __attribute__((device, unused)) inline float chestnut_fmod(float x, float y) {
  unsigned int ux = __builtin_bit_cast(unsigned int, x);
  unsigned int uy = __builtin_bit_cast(unsigned int, y);
  unsigned int sx = ux & 0x80000000U;
  unsigned int ax = ux & 0x7FFFFFFFU;
  unsigned int ay = uy & 0x7FFFFFFFU;
  if (ay == 0U || ax >= 0x7F800000U || ay > 0x7F800000U) return __builtin_nanf("");
  if (ax < ay) return x;
  if (ax == ay) return __builtin_bit_cast(float, sx);
  int ex = (int)(ax >> 23);
  unsigned int mx = ax & 0x7FFFFFU;
  if (ex == 0) {
    int sh = __builtin_clz(mx) - 8;
    mx <<= (unsigned int)sh;
    ex = 1 - sh;
  } else {
    mx |= 0x800000U;
  }
  int ey = (int)(ay >> 23);
  unsigned int my = ay & 0x7FFFFFU;
  if (ey == 0) {
    int sh = __builtin_clz(my) - 8;
    my <<= (unsigned int)sh;
    ey = 1 - sh;
  } else {
    my |= 0x800000U;
  }
  for (; ex > ey; --ex) {
    if (mx >= my) mx -= my;
    mx <<= 1U;
  }
  if (mx >= my) mx -= my;
  if (mx == 0U) return __builtin_bit_cast(float, sx);
  int sh = __builtin_clz(mx) - 8;
  mx <<= (unsigned int)sh;
  ey -= sh;
  if (ey > 0) {
    return __builtin_bit_cast(float, sx | ((unsigned int)ey << 23) | (mx & 0x7FFFFFU));
  }
  int rsh = 1 - ey;
  return __builtin_bit_cast(float, sx | (rsh >= 24 ? 0U : (mx >> (unsigned int)rsh)));
}
static __attribute__((device, unused)) inline long long chestnut_fmod(
    long long x, long long y) {
  if (y == 0LL || (x == (-9223372036854775807LL - 1LL) && y == -1LL)) return 0LL;
  return x % y;
}

static __attribute__((device, unused)) inline float chestnut_remainder(float x, float y) {
  float mod = chestnut_fmod(x, y);
  if (mod != 0.0f && ((y < 0.0f) != (mod < 0.0f))) mod += y;
  return mod;
}
static __attribute__((device, unused)) inline long long chestnut_remainder(
    long long x, long long y) {
  if (y == 0LL || (x == (-9223372036854775807LL - 1LL) && y == -1LL)) return 0LL;
  long long mod = x % y;
  if (mod != 0LL && ((mod < 0LL) != (y < 0LL))) mod += y;
  return mod;
}

static __attribute__((device, unused)) inline float chestnut_div_trunc(float x, float y) {
  return __builtin_truncf(x / y);
}
static __attribute__((device, unused)) inline long long chestnut_div_trunc(
    long long x, long long y) {
  if (y == 0LL) return 0LL;
  if (x == (-9223372036854775807LL - 1LL) && y == -1LL) return x;
  return x / y;
}

static __attribute__((device, unused)) inline float chestnut_div_floor(float x, float y) {
  return __builtin_floorf(x / y);
}
static __attribute__((device, unused)) inline long long chestnut_div_floor(
    long long x, long long y) {
  if (y == 0LL) return 0LL;
  if (x == (-9223372036854775807LL - 1LL) && y == -1LL) return x;
  long long q = x / y;
  long long r = x % y;
  if (r != 0LL && ((r < 0LL) != (y < 0LL))) q -= 1LL;
  return q;
}

static __attribute__((device, unused)) inline float chestnut_bitwise_not(float) {
  return 0.0f;
}
static __attribute__((device, unused)) inline long long chestnut_bitwise_not(long long x) {
#if AMD_GENERIC_IN0_BOOL
  return x == 0LL ? 1LL : 0LL;
#else
  return (long long)(~(unsigned long long)x);
#endif
}

static __attribute__((device, unused)) inline float chestnut_bitwise_and(float, float) {
  return 0.0f;
}
static __attribute__((device, unused)) inline long long chestnut_bitwise_and(
    long long x, long long y) {
#if AMD_GENERIC_IN0_BOOL && AMD_GENERIC_IN1_BOOL
  return (x != 0LL && y != 0LL) ? 1LL : 0LL;
#else
  return (long long)(((unsigned long long)x) & ((unsigned long long)y));
#endif
}

static __attribute__((device, unused)) inline float chestnut_bitwise_or(float, float) {
  return 0.0f;
}
static __attribute__((device, unused)) inline long long chestnut_bitwise_or(
    long long x, long long y) {
#if AMD_GENERIC_IN0_BOOL && AMD_GENERIC_IN1_BOOL
  return (x != 0LL || y != 0LL) ? 1LL : 0LL;
#else
  return (long long)(((unsigned long long)x) | ((unsigned long long)y));
#endif
}

static __attribute__((device, unused)) inline float chestnut_bitwise_xor(float, float) {
  return 0.0f;
}
static __attribute__((device, unused)) inline long long chestnut_bitwise_xor(
    long long x, long long y) {
#if AMD_GENERIC_IN0_BOOL && AMD_GENERIC_IN1_BOOL
  return ((x != 0LL) != (y != 0LL)) ? 1LL : 0LL;
#else
  return (long long)(((unsigned long long)x) ^ ((unsigned long long)y));
#endif
}

static __attribute__((device, unused)) inline unsigned int chestnut_shift_bytes(bool has_in1) {
  unsigned int b0 = (unsigned int)sizeof(in0_t);
  unsigned int b1 = (unsigned int)sizeof(in1_t);
  return has_in1 ? (b0 >= b1 ? b0 : b1) : b0;
}

static __attribute__((device, unused)) inline float chestnut_lshift(float, float, bool) {
  return 0.0f;
}
static __attribute__((device, unused)) inline long long chestnut_lshift(
    long long x, long long y, bool has_in1) {
  unsigned int width_bytes = chestnut_shift_bytes(has_in1);
  long long bits = (long long)(width_bytes * 8U);
  if (y < 0LL || y >= bits) return 0LL;
  unsigned int sh = (unsigned int)y;
  if (width_bytes == 1U) {
    return (long long)(unsigned char)(((unsigned int)(unsigned char)x) << sh);
  }
  if (width_bytes == 4U) {
    return (long long)(int)(((unsigned int)(int)x) << sh);
  }
  return (long long)(((unsigned long long)x) << sh);
}

static __attribute__((device, unused)) inline float chestnut_rshift(float, float, bool) {
  return 0.0f;
}
static __attribute__((device, unused)) inline long long chestnut_rshift(
    long long x, long long y, bool has_in1) {
  unsigned int width_bytes = chestnut_shift_bytes(has_in1);
  long long bits = (long long)(width_bytes * 8U);
  if (y < 0LL) return 0LL;
  if (width_bytes == 1U) {
    if (y >= bits) return 0LL;
    return (long long)(((unsigned int)(unsigned char)x) >> (unsigned int)y);
  }
  if (y >= bits) return x < 0LL ? -1LL : 0LL;
  if (width_bytes == 4U) {
    return (long long)(((int)x) >> (unsigned int)y);
  }
  return x >> (unsigned int)y;
}

static __attribute__((device, unused)) inline float chestnut_pow(float x, float y) {
  if (y == 2.0f) return x * x;
  if (y == 1.0f) return x;
  if (y == 0.0f) return 1.0f;
  if (y == 0.5f) return __builtin_sqrtf(x);
  if (y == -1.0f) return 1.0f / x;
  if (y == -0.5f) return 1.0f / __builtin_sqrtf(x);
  if (y == 3.0f) return x * x * x;
  float magnitude = __builtin_exp2f(y * __builtin_log2f(__builtin_fabsf(x)));
  if (x > 0.0f || x != x || y != y) return magnitude;
  if (x == 0.0f) return y > 0.0f ? 0.0f : __builtin_inff();
  float whole = __builtin_truncf(y);
  if (whole != y) return __builtin_nanf("");
  if (__builtin_fabsf(whole) >= 0x1.0p24f) return magnitude;
  return ((long long)whole & 1LL) ? -magnitude : magnitude;
}
static __attribute__((device, unused)) inline long long chestnut_pow(long long, long long) {
  return 0LL;
}

static __attribute__((device, unused)) inline float chestnut_tanh(float x) {
  float magnitude = __builtin_fabsf(x);
  if (magnitude < 0.004f) return x - x * x * x / 3.0f;
  float t = __builtin_expf(-2.0f * magnitude);
  float value = (1.0f - t) / (1.0f + t);
  return x < 0.0f ? -value : value;
}
static __attribute__((device, unused)) inline long long chestnut_tanh(long long) {
  return 0LL;
}

// Abramowitz and Stegun 7.1.26; absolute error below 1.5e-7.
static __attribute__((device, unused)) inline float chestnut_erf(float x) {
  float magnitude = __builtin_fabsf(x);
  float t = 1.0f / (1.0f + 0.3275911f * magnitude);
  float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f +
               t * (-1.453152027f + t * 1.061405429f))));
  float value = 1.0f - poly * __builtin_expf(-magnitude * magnitude);
  return x < 0.0f ? -value : value;
}
static __attribute__((device, unused)) inline long long chestnut_erf(long long) {
  return 0LL;
}

static __attribute__((device, unused)) inline float chestnut_sigmoid(float x) {
  if (x >= 0.0f) return 1.0f / (1.0f + __builtin_expf(-x));
  float e = __builtin_expf(x);
  return e / (1.0f + e);
}
static __attribute__((device, unused)) inline long long chestnut_sigmoid(long long) {
  return 0LL;
}

static __attribute__((device, unused)) inline float chestnut_exp(float x) {
  return __builtin_expf(x);
}
static __attribute__((device, unused)) inline long long chestnut_exp(long long) {
  return 0LL;
}

static __attribute__((device, unused)) inline float chestnut_log(float x) {
  return __builtin_logf(x);
}
static __attribute__((device, unused)) inline long long chestnut_log(long long) {
  return 0LL;
}

static __attribute__((device, unused)) inline float chestnut_sqrt(float x) {
  return __builtin_sqrtf(x);
}
static __attribute__((device, unused)) inline long long chestnut_sqrt(long long) {
  return 0LL;
}

static __attribute__((device, unused)) inline float chestnut_rsqrt(float x) {
  return 1.0f / __builtin_sqrtf(x);
}
static __attribute__((device, unused)) inline long long chestnut_rsqrt(long long) {
  return 0LL;
}

static __attribute__((device, unused)) inline float chestnut_rcp(float x) {
  return 1.0f / x;
}
static __attribute__((device, unused)) inline long long chestnut_rcp(long long) {
  return 0LL;
}

static __attribute__((device, unused)) inline float chestnut_sin(float x) {
  return __builtin_sinf(x);
}
static __attribute__((device, unused)) inline long long chestnut_sin(long long) {
  return 0LL;
}

static __attribute__((device, unused)) inline float chestnut_cos(float x) {
  return __builtin_cosf(x);
}
static __attribute__((device, unused)) inline long long chestnut_cos(long long) {
  return 0LL;
}

static __attribute__((device, unused)) inline float chestnut_splitmix_u01(
    unsigned int lo, unsigned int hi, unsigned int i) {
  unsigned long long base =
      ((unsigned long long)lo) | (((unsigned long long)hi) << 32);
  unsigned long long z = chestnut_splitmix64(base + (unsigned long long)i);
  return (float)(z >> 40) * 0x1.0p-24f;
}

extern "C" __attribute__((global, amdgpu_flat_work_group_size(64, 64)))
void generic(ChestnutGenericArgs args) {
  unsigned int i = __builtin_amdgcn_workitem_id_x() + __builtin_amdgcn_workgroup_id_x() * 64U;
  if (i >= args.n) return;
  unsigned int rem = i;
  long long out_offset = 0, offset0 = 0, offset1 = 0, offset2 = 0, selected = 0;
#pragma unroll
  for (int d = AMD_GENERIC_MAX_RANK - 1; d >= 0; --d) {
    if (d < (int)args.rank) {
      unsigned int size = args.sizes[d];
      long long coordinate = rem % size;
      rem /= size;
      out_offset += coordinate * (long long)args.strides[0][d];
      offset0 += coordinate * (long long)args.strides[1][d];
      offset1 += coordinate * (long long)args.strides[2][d];
      offset2 += coordinate * (long long)args.strides[3][d];
      if (d == args.e3) selected = coordinate;
    }
  }
  const in0_t* in0 = (const in0_t*)args.in0;
  const in1_t* in1 = (const in1_t*)args.in1;
  const in2_t* in2 = (const in2_t*)args.in2;
  compute_t r = (compute_t)0;
  compute_t s0 = chestnut_unpack_scalar(args.s0_bits, r);
  compute_t s1 = chestnut_unpack_scalar(args.s1_bits, r);
  if (args.opcode < 70U) {
    compute_t x = args.in0 ? (compute_t)in0[offset0] : (compute_t)0;
    compute_t y = args.in1 ? (compute_t)in1[offset1] : s1;
    compute_t z = args.in2 ? (compute_t)in2[offset2] : (compute_t)0;
    switch (args.opcode) {
      case 0: r = x; break;
      case 1: r = s0; break;
      case 2: r = chestnut_neg(x); break;
      case 3: r = chestnut_abs(x); break;
      case 4: r = chestnut_exp(x); break;
      case 5: r = chestnut_log(x); break;
      case 6: r = chestnut_sqrt(x); break;
      case 7: r = chestnut_rsqrt(x); break;
      case 8: r = chestnut_sigmoid(x); break;
      case 9: r = chestnut_rcp(x); break;
      case 10: r = chestnut_tanh(x); break;
      case 11: r = chestnut_sin(x); break;
      case 12: r = chestnut_cos(x); break;
      case 13: r = x == (compute_t)0; break;
      case 14: r = chestnut_pow(x, s0); break;
      case 15: r = chestnut_erf(x); break;
      case 16: r = chestnut_add(s0, chestnut_mul((compute_t)i, s1)); break;
      case 17: r = chestnut_ceil(x); break;
      case 18: r = chestnut_floor(x); break;
      case 19: r = chestnut_trunc(x); break;
      case 20: r = chestnut_round(x); break;
      case 21: r = chestnut_asin(x); break;
      case 22: r = chestnut_acos(x); break;
      case 23: r = chestnut_atan(x); break;
      case 24: r = chestnut_bitwise_not(x); break;
      case 30: r = chestnut_add(x, chestnut_mul(s0, y)); break;
      case 31: r = chestnut_sub(x, chestnut_mul(s0, y)); break;
      case 32: r = chestnut_mul(x, y); break;
      case 33: r = chestnut_div(x, y); break;
      case 34: r = (x > y || chestnut_isnan(x)) ? x : y; break;
      case 35: r = (x < y || chestnut_isnan(x)) ? x : y; break;
      case 36: r = x == y; break;
      case 37: r = x != y; break;
      case 38: r = x < y; break;
      case 39: r = x <= y; break;
      case 40: r = x > y; break;
      case 41: r = x >= y; break;
      case 42: r = x != (compute_t)0 && y != (compute_t)0; break;
      case 43: r = x != (compute_t)0 || y != (compute_t)0; break;
      case 44: r = chestnut_pow(x, y); break;
      case 45: r = chestnut_atan2(x, y); break;
      case 46: r = chestnut_fmod(x, y); break;
      case 47: r = chestnut_remainder(x, y); break;
      case 48: r = chestnut_bitwise_and(x, y); break;
      case 49: r = chestnut_bitwise_or(x, y); break;
      case 50: r = chestnut_bitwise_xor(x, y); break;
      case 51: r = chestnut_lshift(x, y, args.in1 != 0ULL); break;
      case 52: r = chestnut_rshift(x, y, args.in1 != 0ULL); break;
      case 53: r = chestnut_div_trunc(x, y); break;
      case 54: r = chestnut_div_floor(x, y); break;
      case 55: r = x != (compute_t)0 ? y : z; break;
      case 56: {
        float u = chestnut_splitmix_u01(args.e0, args.e1, i);
        float p = chestnut_unpack_scalar(args.s0_bits, 0.0f);
        compute_t val = args.in1 ? chestnut_mul(x, y) : x;
        r = u > p ? chestnut_mul(val, s1) : (compute_t)0;
        break;
      }
      case 57: {
        float u = chestnut_splitmix_u01(args.e0, args.e1, i);
        float p = chestnut_unpack_scalar(args.s0_bits, 0.0f);
        r = u > p ? (compute_t)1 : (compute_t)0;
        break;
      }
      case 58: r = y != (compute_t)0 ? chestnut_mul(x, s0) : (compute_t)0; break;
      default: break;
    }
  } else {
    switch (args.opcode) {
      case 70: {
        compute_t total = (compute_t)0;
        for (long long k = 0; k < (long long)args.e0; ++k) {
          total = chestnut_add(total, (compute_t)in0[offset0 + k * (long long)args.e1]);
        }
        r = total;
        break;
      }
      case 71:
      case 72: {
        compute_t best = (compute_t)in0[offset0];
        for (long long k = 1; k < (long long)args.e0; ++k) {
          compute_t value = (compute_t)in0[offset0 + k * (long long)args.e1];
          bool better = args.opcode == 71U ? value > best : value < best;
          if (!chestnut_isnan(best) && (better || chestnut_isnan(value))) best = value;
        }
        r = best;
        break;
      }
      case 73: {
        compute_t total = (compute_t)0;
        for (long long k = 0; k < (long long)args.e0; ++k) {
          total = chestnut_add(
              total,
              chestnut_mul(
                  (compute_t)in0[offset0 + k * (long long)args.e1],
                  (compute_t)in1[offset1 + k * (long long)args.e2]));
        }
        r = total;
        break;
      }
      case 74: {
        long long index = (long long)in1[offset1];
        r = index >= 0 && index < (long long)args.e1
                ? (compute_t)in0[offset0 + index * (long long)args.e0]
                : (compute_t)0;
        break;
      }
      case 75: {
        r = (compute_t)in0[offset0];
        for (long long k = 0; k < (long long)args.e0; ++k) {
          if ((long long)in1[offset1 + k * (long long)args.e1] == selected) {
            r = s0;
          }
        }
        break;
      }
      case 76: {
        r = (compute_t)in0[offset0];
        for (long long k = 0; k < (long long)args.e0; ++k) {
          if ((long long)in1[offset1 + k * (long long)args.e1] == selected) {
            compute_t value = (compute_t)in2[offset2 + k * (long long)args.e2];
            r = s0 != (compute_t)0 ? chestnut_add(r, value) : value;
          }
        }
        break;
      }
      case 77:
      case 78: {
        compute_t best = (compute_t)in0[offset0];
        long long best_index = 0;
        for (long long k = 1; k < (long long)args.e0; ++k) {
          compute_t value = (compute_t)in0[offset0 + k * (long long)args.e1];
          bool better = args.opcode == 77U ? value > best : value < best;
          if (!chestnut_isnan(best) && (better || chestnut_isnan(value))) {
            best = value;
            best_index = k;
          }
        }
        r = (compute_t)best_index;
        break;
      }
      case 79: {
        // Stable rank of this element in its row; s0 != 0 sorts descending. NaN is largest.
        long long base = offset0 - selected * (long long)args.e1;
        compute_t x = (compute_t)in0[offset0];
        bool x_nan = chestnut_isnan(x), descending = s0 != (compute_t)0;
        long long rank = 0;
        for (long long k = 0; k < (long long)args.e0; ++k) {
          compute_t v = (compute_t)in0[base + k * (long long)args.e1];
          bool v_nan = chestnut_isnan(v), before;
          if (v_nan != x_nan) before = descending ? v_nan : x_nan;
          else if (v_nan) before = k < selected;
          else before = (descending ? v > x : v < x) || (v == x && k < selected);
          rank += before ? 1 : 0;
        }
        r = (compute_t)rank;
        break;
      }
      default: break;
    }
  }
#if AMD_GENERIC_OUT_BOOL
  ((out_t*)args.out)[out_offset] = (out_t)(r != (compute_t)0 ? 1U : 0U);
#elif AMD_GENERIC_OUT_UINT8
  ((out_t*)args.out)[out_offset] = chestnut_to_u8(r);
#elif AMD_GENERIC_OUT_INT32
  ((out_t*)args.out)[out_offset] = chestnut_to_i32(r);
#elif AMD_GENERIC_OUT_INT64
  ((out_t*)args.out)[out_offset] = chestnut_to_i64(r);
#else
  ((out_t*)args.out)[out_offset] = (out_t)r;
#endif
}
"""


@dataclass(frozen=True, slots=True)
class _Signature:
    output: AmdElementwiseDType
    input0: AmdElementwiseDType
    input1: AmdElementwiseDType
    input2: AmdElementwiseDType
    compute: AmdElementwiseDType


def generic_signature(spec: AmdGenericSpec) -> _Signature:
    dtypes = [
        spec.output.dtype if operand is None else operand.dtype
        for operand in (*spec.inputs, None, None, None)[:3]
    ]
    return _Signature(spec.output.dtype, *dtypes, generic_compute_dtype(spec))


def generic_kernel_source(signature: _Signature) -> str:
    return (
        f"#define AMD_GENERIC_COMPUTE_TYPE {signature.compute.source_type}\n"
        f"#define AMD_GENERIC_OUT_TYPE {signature.output.source_type}\n"
        f"#define AMD_GENERIC_IN0_TYPE {signature.input0.source_type}\n"
        f"#define AMD_GENERIC_IN1_TYPE {signature.input1.source_type}\n"
        f"#define AMD_GENERIC_IN2_TYPE {signature.input2.source_type}\n"
        f"#define AMD_GENERIC_IN0_BOOL {int(signature.input0 is AmdElementwiseDType.BOOL)}\n"
        f"#define AMD_GENERIC_IN1_BOOL {int(signature.input1 is AmdElementwiseDType.BOOL)}\n"
        f"#define AMD_GENERIC_OUT_BOOL {int(signature.output is AmdElementwiseDType.BOOL)}\n"
        f"#define AMD_GENERIC_OUT_UINT8 {int(signature.output is AmdElementwiseDType.UINT8)}\n"
        f"#define AMD_GENERIC_OUT_INT32 {int(signature.output is AmdElementwiseDType.INT32)}\n"
        f"#define AMD_GENERIC_OUT_INT64 {int(signature.output is AmdElementwiseDType.INT64)}\n"
        + _GENERIC_SOURCE
    )


@functools.lru_cache(maxsize=256)
def _compile_generic_kernel(
    signature: _Signature, arch: str, _comgr_version: tuple[int, int]
) -> "AmdKernelImage":
    return load_hsaco(compile_hip(generic_kernel_source(signature), arch=arch))


def generic_kernel(signature: _Signature, arch: str = "gfx1200") -> "AmdKernelImage":
    return _compile_generic_kernel(signature, arch, comgr_version())


def generic_kernargs(kernel: "AmdKernelImage", spec: AmdGenericSpec) -> bytes:
    if kernel.kernarg_segment_size < AMD_GENERIC_KERNARG_SIZE:
        msg = (
            f"generic kernel kernarg segment {kernel.kernarg_segment_size} is smaller "
            f"than {AMD_GENERIC_KERNARG_SIZE}"
        )
        raise ValueError(msg)
    rank = len(spec.sizes)
    padding = AMD_GENERIC_MAX_RANK - rank
    sizes = (*spec.sizes, *(1,) * padding)
    operands = (spec.output, *(spec.inputs + (None,) * 3)[:3])
    addresses = [0 if operand is None else operand.va for operand in operands]
    strides = [
        stride
        for operand in operands
        for stride in ((0,) * rank if operand is None else operand.strides) + (0,) * padding
    ]
    s0_bits, s1_bits = _encode_generic_scalars(spec)
    return struct.pack(
        _KERNARG_FORMAT,
        *addresses,
        s0_bits,
        s1_bits,
        *spec.extras,
        spec.element_count,
        rank,
        int(spec.operation),
        0,
        *sizes,
        *strides,
    ).ljust(kernel.kernarg_segment_size, b"\0")


def generic_global_threads(spec: AmdGenericSpec) -> int:
    return (spec.element_count + _LOCAL_THREADS - 1) // _LOCAL_THREADS * _LOCAL_THREADS
