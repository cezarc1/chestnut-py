import math
import struct
from typing import TYPE_CHECKING, cast

import torch

from chestnut_runtime import AmdElementwiseDType, AmdGenericOperand, AmdGenericOperation
from chestnut_runtime.amd_generic import (
    AmdGenericSpec,
    _encode_generic_scalars,
    _scalars_use_float_bits,
    coalesce_generic_spec,
    generic_compute_dtype,
    validate_generic_spec,
)
from chestnut_runtime.amd_reduce import (
    AmdReduceOperation,
    AmdReduceSpec,
    coalesce_reduce_spec,
    reduce_compute_dtype,
    validate_reduce_spec,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_FORMATS = {
    AmdElementwiseDType.FP32: "<f",
    AmdElementwiseDType.FP16: "<e",
    AmdElementwiseDType.BF16: "<f",
    AmdElementwiseDType.INT64: "<q",
    AmdElementwiseDType.INT32: "<i",
    AmdElementwiseDType.UINT8: "<B",
    AmdElementwiseDType.BOOL: "<B",
}
_OP = AmdGenericOperation
_U64_MASK = 0xFFFF_FFFF_FFFF_FFFF
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


def _s64(val: int) -> int:
    u = val & _U64_MASK
    return u - (1 << 64) if u >= (1 << 63) else u


def _s32(val: int) -> int:
    u = val & 0xFFFF_FFFF
    return u - (1 << 32) if u >= (1 << 31) else u


def _is_nan(val: float) -> bool:
    return isinstance(val, float) and math.isnan(val)


def _unpack_scalars(spec: AmdGenericSpec) -> tuple[int | float, int | float]:
    s0_bits, s1_bits = _encode_generic_scalars(spec)
    if _scalars_use_float_bits(spec):
        s0_f = float(struct.unpack("<f", struct.pack("<I", s0_bits))[0])
        s1_f = float(struct.unpack("<f", struct.pack("<I", s1_bits))[0])
        return s0_f, s1_f
    return _s64(s0_bits), _s64(s1_bits)


def _bf16_bytes(value: float) -> bytes:
    rounded = torch.tensor(value, dtype=torch.float32).to(torch.bfloat16)
    return struct.pack("<f", float(rounded.float()))[2:]


def _pow(x: float, y: float) -> float:
    try:
        return math.pow(x, y)
    except (ValueError, ZeroDivisionError):
        if x == 0:
            return math.inf
        return math.nan
    except OverflowError:
        return math.inf


def _exp(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _log(x: float) -> float:
    if x < 0 or math.isnan(x):
        return math.nan
    return -math.inf if x == 0 else math.log(x)


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + _exp(-x))
    e = _exp(x)
    return e / (1.0 + e)


def _divide(x: float, y: float) -> float:
    if y == 0:
        if x == 0 or math.isnan(x):
            return math.nan
        return math.copysign(math.inf, x) * math.copysign(1.0, y)
    return x / y


def _sqrt(x: float) -> float:
    return math.nan if x < 0 or math.isnan(x) else math.sqrt(x)


def _round_even(x: float) -> float:
    if math.isnan(x) or math.isinf(x) or x == 0.0:
        return x
    return math.copysign(float(round(x)), x)


def _ceil_f(x: float) -> float:
    if math.isnan(x) or math.isinf(x) or x == 0.0:
        return x
    return math.copysign(float(math.ceil(x)), math.ceil(x) if math.ceil(x) != 0 else x)


def _floor_f(x: float) -> float:
    if math.isnan(x) or math.isinf(x) or x == 0.0:
        return x
    return math.copysign(float(math.floor(x)), math.floor(x) if math.floor(x) != 0 else x)


def _trunc_f(x: float) -> float:
    if math.isnan(x) or math.isinf(x) or x == 0.0:
        return x
    return math.copysign(float(math.trunc(x)), x)


def _asin_f(x: float) -> float:
    if math.isnan(x) or abs(x) > 1.0:
        return math.nan
    return x if x == 0.0 else math.asin(x)


def _acos_f(x: float) -> float:
    if math.isnan(x) or abs(x) > 1.0:
        return math.nan
    return math.acos(x)


def _atan_f(x: float) -> float:
    if math.isnan(x) or x == 0.0:
        return x
    return math.atan(x)


def _atan2_f(x: float, y: float) -> float:
    if math.isnan(x) or math.isnan(y):
        return math.nan
    return math.atan2(x, y)


def _fmod_f(x: float, y: float) -> float:
    if math.isnan(x) or math.isnan(y) or math.isinf(x) or y == 0.0:
        return math.nan
    return math.fmod(x, y)


def _remainder_f(x: float, y: float) -> float:
    mod = _fmod_f(x, y)
    if mod != 0.0 and ((y < 0.0) != (mod < 0.0)):
        mod += y
    return mod


def _splitmix_u01(lo: int, hi: int, linear: int) -> float:
    mask64 = 0xFFFFFFFFFFFFFFFF
    base = ((lo & 0xFFFFFFFF) | ((hi & 0xFFFFFFFF) << 32)) & mask64
    z = (base + linear) & mask64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
    z = (z ^ (z >> 31)) & mask64
    return float((z >> 40) * (2.0**-24))


_POINTWISE: "dict[AmdGenericOperation, Callable[[float, float, float, float], float]]" = {
    _OP.COPY: lambda x, _y, _z, _s: x,
    _OP.NEG: lambda x, _y, _z, _s: -x,
    _OP.ABS: lambda x, _y, _z, _s: abs(x),
    _OP.EXP: lambda x, _y, _z, _s: _exp(x),
    _OP.LOG: lambda x, _y, _z, _s: _log(x),
    _OP.SQRT: lambda x, _y, _z, _s: _sqrt(x),
    _OP.RSQRT: lambda x, _y, _z, _s: _divide(1.0, _sqrt(x)),
    _OP.SIGMOID: lambda x, _y, _z, _s: _sigmoid(x),
    _OP.RECIPROCAL: lambda x, _y, _z, _s: _divide(1.0, x),
    _OP.TANH: lambda x, _y, _z, _s: math.tanh(x),
    _OP.SIN: lambda x, _y, _z, _s: math.sin(x),
    _OP.COS: lambda x, _y, _z, _s: math.cos(x),
    _OP.LOGICAL_NOT: lambda x, _y, _z, _s: float(x == 0),
    _OP.POW_SCALAR: lambda x, _y, _z, s: _pow(x, s),
    _OP.ERF: lambda x, _y, _z, _s: math.erf(x),
    _OP.CEIL: lambda x, _y, _z, _s: _ceil_f(x),
    _OP.FLOOR: lambda x, _y, _z, _s: _floor_f(x),
    _OP.TRUNC: lambda x, _y, _z, _s: _trunc_f(x),
    _OP.ROUND: lambda x, _y, _z, _s: _round_even(x),
    _OP.ASIN: lambda x, _y, _z, _s: _asin_f(x),
    _OP.ACOS: lambda x, _y, _z, _s: _acos_f(x),
    _OP.ATAN: lambda x, _y, _z, _s: _atan_f(x),
    _OP.ADD: lambda x, y, _z, s: x + s * y,
    _OP.SUB: lambda x, y, _z, s: x - s * y,
    _OP.MUL: lambda x, y, _z, _s: x * y,
    _OP.DIV: lambda x, y, _z, _s: _divide(x, y),
    _OP.MAXIMUM: lambda x, y, _z, _s: x if (x > y or _is_nan(x)) else y,
    _OP.MINIMUM: lambda x, y, _z, _s: x if (x < y or _is_nan(x)) else y,
    _OP.EQ: lambda x, y, _z, _s: float(x == y),
    _OP.NE: lambda x, y, _z, _s: float(x != y),
    _OP.LT: lambda x, y, _z, _s: float(x < y),
    _OP.LE: lambda x, y, _z, _s: float(x <= y),
    _OP.GT: lambda x, y, _z, _s: float(x > y),
    _OP.GE: lambda x, y, _z, _s: float(x >= y),
    _OP.LOGICAL_AND: lambda x, y, _z, _s: float(x != 0 and y != 0),
    _OP.LOGICAL_OR: lambda x, y, _z, _s: float(x != 0 or y != 0),
    _OP.POW: lambda x, y, _z, _s: _pow(x, y),
    _OP.ATAN2: lambda x, y, _z, _s: _atan2_f(x, y),
    _OP.FMOD: lambda x, y, _z, _s: _fmod_f(x, y),
    _OP.REMAINDER: lambda x, y, _z, _s: _remainder_f(x, y),
    _OP.DIV_TRUNC: lambda x, y, _z, _s: _trunc_f(_divide(x, y)),
    _OP.DIV_FLOOR: lambda x, y, _z, _s: _floor_f(_divide(x, y)),
    _OP.WHERE: lambda x, y, z, _s: y if x != 0 else z,
    _OP.MASKED_SCALE: lambda x, y, _z, s: (x * s) if y != 0 else 0.0,
}

_INT_SPECIAL_POINTWISE = frozenset(
    {
        _OP.BITWISE_NOT,
        _OP.BITWISE_AND,
        _OP.BITWISE_OR,
        _OP.BITWISE_XOR,
        _OP.BITWISE_LEFT_SHIFT,
        _OP.BITWISE_RIGHT_SHIFT,
        _OP.FMOD,
        _OP.REMAINDER,
        _OP.DIV_TRUNC,
        _OP.DIV_FLOOR,
    }
)


class GenericReference:
    def __init__(
        self,
        load: "Callable[[int, int], bytes]",
        store: "Callable[[int, bytes], None]",
    ) -> None:
        self._load = load
        self._store = store
        self.calls: list[AmdGenericSpec] = []

    def _read(self, operand: AmdGenericOperand, offset: int) -> float:
        fmt = _FORMATS[operand.dtype]
        size = operand.dtype.element_size
        if operand.dtype is AmdElementwiseDType.BF16:
            raw = self._load(operand.va + offset * size, size)
            return cast("float", struct.unpack(fmt, b"\x00\x00" + raw)[0])
        return cast("float", struct.unpack(fmt, self._load(operand.va + offset * size, size))[0])

    def _write(  # noqa: C901, PLR0912
        self, operand: AmdGenericOperand, offset: int, value: float
    ) -> None:
        dtype = operand.dtype
        if dtype is AmdElementwiseDType.BOOL:
            packed = struct.pack("<B", 0 if _is_nan(value) else int(value != 0))
        elif dtype is AmdElementwiseDType.UINT8:
            if isinstance(value, int):
                packed = struct.pack("<B", value & 0xFF)
            elif math.isnan(value) or value <= -float(1 << 63):
                packed = b"\x00"
            elif value >= float(1 << 63):
                packed = b"\xff"
            else:
                packed = struct.pack("<B", math.trunc(value) & 0xFF)
        elif dtype is AmdElementwiseDType.INT32:
            if isinstance(value, int):
                packed = struct.pack("<i", _s32(value))
            elif math.isnan(value):
                packed = struct.pack("<i", 0)
            elif value <= float(_INT32_MIN):
                packed = struct.pack("<i", _INT32_MIN)
            elif value >= float(_INT32_MAX + 1):
                packed = struct.pack("<i", _INT32_MAX)
            else:
                packed = struct.pack("<i", math.trunc(value))
        elif dtype is AmdElementwiseDType.INT64:
            if isinstance(value, int):
                packed = struct.pack("<q", _s64(value))
            elif math.isnan(value):
                packed = struct.pack("<q", 0)
            elif value <= -float(1 << 63):
                packed = struct.pack("<q", _INT64_MIN)
            elif value >= float(1 << 63):
                packed = struct.pack("<q", _INT64_MAX)
            else:
                packed = struct.pack("<q", math.trunc(value))
        elif dtype is AmdElementwiseDType.BF16:
            packed = _bf16_bytes(float(value))
        else:
            packed = struct.pack(_FORMATS[dtype], float(value))
        self._store(operand.va + offset * dtype.element_size, packed)

    def run(  # noqa: PLR0913, PLR0917 - mirrors MemoryContext.run_amd_generic
        self,
        operation: int,
        sizes: tuple[int, ...],
        output: tuple[int, AmdElementwiseDType, tuple[int, ...]],
        inputs: tuple[tuple[int, AmdElementwiseDType, tuple[int, ...]] | None, ...],
        scalars: tuple[int | float, int | float] = (1, 0),
        extras: tuple[int, int, int, int] = (0, 0, 0, -1),
    ) -> None:
        spec = AmdGenericSpec(
            AmdGenericOperation(operation),
            tuple(sizes),
            AmdGenericOperand(output[0], output[1], tuple(output[2])),
            tuple(
                None if operand is None else AmdGenericOperand(*operand[:2], tuple(operand[2]))
                for operand in inputs
            ),
            scalars,
            extras,
        )
        validate_generic_spec(spec)
        spec = coalesce_generic_spec(spec)
        validate_generic_spec(spec)
        self.calls.append(spec)
        integer = generic_compute_dtype(spec) is AmdElementwiseDType.INT64
        results = [
            self._element(spec, coordinates, integer=integer)
            for coordinates in _coordinates(spec.sizes)
        ]
        # Kernel threads read inputs before any write lands only for exact in-place reuse,
        # where each thread touches its own element; buffering all results is equivalent.
        for coordinates, value in zip(_coordinates(spec.sizes), results, strict=True):
            self._write(spec.output, _offset(coordinates, spec.output.strides), value)

    def _element(
        self, spec: AmdGenericSpec, coordinates: tuple[int, ...], *, integer: bool
    ) -> int | float:
        element = _Element(self, spec, coordinates, integer=integer)
        s0, s1 = element.scalars
        op = spec.operation
        if op is _OP.FILL:
            return s0
        if op is _OP.ARANGE:
            linear = _offset(coordinates, _row_major(spec.sizes))
            if integer:
                return _s64(int(s0) + linear * int(s1))
            return float(s0) + float(linear) * float(s1)
        if op is _OP.DROPOUT:
            linear = _offset(coordinates, _row_major(spec.sizes))
            u = _splitmix_u01(spec.extras[0], spec.extras[1], linear)
            val = element.read(0) * element.read(1) if element.present(1) else element.read(0)
            return float(val) * float(s1) if u > float(s0) else 0.0
        if op is _OP.DROPOUT_MASK:
            linear = _offset(coordinates, _row_major(spec.sizes))
            u = _splitmix_u01(spec.extras[0], spec.extras[1], linear)
            return 1 if u > float(s0) else 0
        if integer and op in _INT_SPECIAL_POINTWISE:
            return element.int_pointwise()
        if op in _POINTWISE:
            return element.pointwise()
        return element.special()

    def run_reduce(  # noqa: PLR0913, PLR0917, C901, PLR0912, PLR0915 - mirrors MemoryContext.run_amd_reduce
        self,
        operation: int,
        sizes: tuple[int, ...],
        output: tuple[int, AmdElementwiseDType, tuple[int, ...]],
        source: tuple[int, AmdElementwiseDType, tuple[int, ...]],
        extent: int,
        stride: int,
        *,
        splits: int = 1,
        out_aux_va: int = 0,
        in1_va: int = 0,
    ) -> None:
        spec = AmdReduceSpec(
            AmdReduceOperation(operation),
            tuple(sizes),
            AmdGenericOperand(output[0], output[1], tuple(output[2])),
            AmdGenericOperand(source[0], source[1], tuple(source[2])),
            int(extent),
            int(stride),
            int(splits),
            int(out_aux_va),
            int(in1_va),
        )
        validate_reduce_spec(spec)
        spec = coalesce_reduce_spec(spec)
        validate_reduce_spec(spec)
        op = spec.operation
        integer = reduce_compute_dtype(spec) is AmdElementwiseDType.INT64
        chunk = (spec.extent + spec.splits - 1) // spec.splits if spec.extent > 0 else 0
        aux_out = AmdGenericOperand(spec.out_aux_va, AmdElementwiseDType.INT64, ())
        in1_op = AmdGenericOperand(spec.in1_va, AmdElementwiseDType.INT64, ())

        for out_idx, coordinates in enumerate(_coordinates(spec.sizes)):
            out_offset = _offset(coordinates, spec.output.strides)
            in_offset = _offset(coordinates, spec.source.strides)
            for split_idx in range(spec.splits):
                start = split_idx * chunk
                end = min(spec.extent, start + chunk)
                flat = out_idx * spec.splits + split_idx
                if op in {
                    AmdReduceOperation.SUM,
                    AmdReduceOperation.SUM_PARTIAL,
                    AmdReduceOperation.SUM_COMBINE,
                }:
                    if op is AmdReduceOperation.SUM_COMBINE:
                        total = sum(
                            self._read(spec.source, in_offset + k * spec.stride)
                            + self._read(spec.source, in_offset + k * spec.stride + 1)
                            for k in range(start, end)
                        )
                    else:
                        total = sum(
                            int(self._read(spec.source, in_offset + k * spec.stride))
                            if integer
                            else float(self._read(spec.source, in_offset + k * spec.stride))
                            for k in range(start, end)
                        )
                    if op is AmdReduceOperation.SUM_PARTIAL:
                        s_val = float(struct.unpack("<f", struct.pack("<f", total))[0])
                        c_val = 0.0 if not math.isfinite(s_val) else float(total - s_val)
                        self._write(spec.output, flat * 2, s_val)
                        self._write(spec.output, flat * 2 + 1, c_val)
                    else:
                        dst = flat if spec.splits > 1 else out_offset
                        self._write(spec.output, dst, total)
                elif op is AmdReduceOperation.PROD:
                    prod_val: float | int = 1 if integer else 1.0
                    for k in range(start, end):
                        v_elem = self._read(spec.source, in_offset + k * spec.stride)
                        if integer:
                            prod_val = _s64(int(prod_val) * int(v_elem))
                        else:
                            prod_val = float(prod_val) * float(v_elem)
                    dst = flat if spec.splits > 1 else out_offset
                    self._write(spec.output, dst, prod_val)
                elif op in {AmdReduceOperation.AMAX, AmdReduceOperation.AMIN}:
                    vals = [
                        int(self._read(spec.source, in_offset + k * spec.stride))
                        if integer
                        else float(self._read(spec.source, in_offset + k * spec.stride))
                        for k in range(start, end)
                    ]
                    if any(math.isnan(v) for v in vals):
                        res: float = math.nan
                    else:
                        res = max(vals) if op is AmdReduceOperation.AMAX else min(vals)
                    dst = flat if spec.splits > 1 else out_offset
                    self._write(spec.output, dst, res)
                else:
                    is_max = op in {
                        AmdReduceOperation.ARGMAX,
                        AmdReduceOperation.ARGMAX_PARTIAL,
                        AmdReduceOperation.ARGMAX_COMBINE,
                    }
                    is_partial = op in {
                        AmdReduceOperation.ARGMAX_PARTIAL,
                        AmdReduceOperation.ARGMIN_PARTIAL,
                    }
                    is_combine = op in {
                        AmdReduceOperation.ARGMAX_COMBINE,
                        AmdReduceOperation.ARGMIN_COMBINE,
                    }
                    best_val: float = 0.0
                    best_idx = -1
                    for k in range(start, end):
                        pos = in_offset + k * spec.stride
                        v = (
                            int(self._read(spec.source, pos))
                            if integer
                            else float(self._read(spec.source, pos))
                        )
                        idx = int(self._read(in1_op, pos)) if is_combine else k
                        if best_idx < 0:
                            best_val, best_idx = v, idx
                            continue
                        na, nb = math.isnan(best_val), math.isnan(v)
                        if na and nb:
                            better = idx < best_idx
                        elif na:
                            better = False
                        elif nb:
                            better = True
                        elif v == best_val:
                            better = idx < best_idx
                        else:
                            better = (v > best_val) if is_max else (v < best_val)
                        if better:
                            best_val, best_idx = v, idx
                    if is_partial:
                        self._write(spec.output, flat, best_val)
                        self._write(aux_out, flat, best_idx)
                    else:
                        self._write(spec.output, out_offset, best_idx)


class _Element:
    def __init__(
        self,
        reference: GenericReference,
        spec: AmdGenericSpec,
        coordinates: tuple[int, ...],
        *,
        integer: bool,
    ) -> None:
        self.reference = reference
        self.spec = spec
        self.coordinates = coordinates
        self.integer = integer
        self.scalars = _unpack_scalars(spec)
        self.offsets = [
            0 if operand is None else _offset(coordinates, operand.strides)
            for operand in spec.inputs
        ]

    def present(self, slot: int) -> bool:
        return slot < len(self.spec.inputs) and self.spec.inputs[slot] is not None

    def raw(self, slot: int, extra: int = 0) -> float:
        operand = self.spec.inputs[slot]
        assert operand is not None
        return self.reference._read(operand, self.offsets[slot] + extra)

    def read(self, slot: int, extra: int = 0) -> int | float:
        value = self.raw(slot, extra)
        return int(value) if self.integer else float(value)

    def pointwise(self) -> int | float:
        op = self.spec.operation
        s0, s1 = self.scalars
        x = self.read(0) if self.present(0) else (0 if self.integer else 0.0)
        y = self.read(1) if self.present(1) else (int(s1) if self.integer else float(s1))
        z = self.read(2) if self.present(2) else (0 if self.integer else 0.0)
        alpha = int(s0) if self.integer else float(s0)
        value = _POINTWISE[op](x, y, z, alpha)
        if self.integer and op != _OP.DIV:
            return _s64(int(value))
        return value

    def int_pointwise(self) -> int:  # noqa: C901, PLR0912
        op = self.spec.operation
        in0 = self.spec.inputs[0]
        in1 = self.spec.inputs[1] if len(self.spec.inputs) > 1 else None
        assert in0 is not None
        x = int(self.raw(0))
        y = int(self.raw(1)) if in1 is not None else int(self.scalars[1])
        in0_bool = in0.dtype is AmdElementwiseDType.BOOL
        in1_bool = in1 is not None and in1.dtype is AmdElementwiseDType.BOOL

        if op is _OP.BITWISE_NOT:
            return int(x == 0) if in0_bool else _s64(~(x & _U64_MASK))
        if op is _OP.BITWISE_AND:
            if in0_bool and in1_bool:
                return int(x != 0 and y != 0)
            return _s64((x & _U64_MASK) & (y & _U64_MASK))
        if op is _OP.BITWISE_OR:
            if in0_bool and in1_bool:
                return int(x != 0 or y != 0)
            return _s64((x & _U64_MASK) | (y & _U64_MASK))
        if op is _OP.BITWISE_XOR:
            if in0_bool and in1_bool:
                return int((x != 0) != (y != 0))
            return _s64((x & _U64_MASK) ^ (y & _U64_MASK))
        if op in {_OP.BITWISE_LEFT_SHIFT, _OP.BITWISE_RIGHT_SHIFT}:
            shift_bytes = (
                in0.dtype.element_size
                if in1 is None
                else max(in0.dtype.element_size, in1.dtype.element_size)
            )
            bits = shift_bytes * 8
            if op is _OP.BITWISE_LEFT_SHIFT:
                if y < 0 or y >= bits:
                    return 0
                if shift_bytes == 1:
                    return ((x & 0xFF) << y) & 0xFF
                if shift_bytes == 4:
                    return _s32((x & 0xFFFF_FFFF) << y)
                return _s64((x & _U64_MASK) << y)
            if y < 0:
                return 0
            if shift_bytes == 1:
                return 0 if y >= bits else ((x & 0xFF) >> y)
            if y >= bits:
                return -1 if x < 0 else 0
            if shift_bytes == 4:
                return _s32(x) >> y
            return x >> y
        if y == 0:
            return 0
        if x == _INT64_MIN and y == -1:
            return x if op in {_OP.DIV_TRUNC, _OP.DIV_FLOOR} else 0
        trunc_q = -(abs(x) // abs(y)) if (x < 0) != (y < 0) else (abs(x) // abs(y))
        trunc_r = x - trunc_q * y
        if op is _OP.FMOD:
            return trunc_r
        if op is _OP.REMAINDER:
            if trunc_r != 0 and ((trunc_r < 0) != (y < 0)):
                return trunc_r + y
            return trunc_r
        if op is _OP.DIV_TRUNC:
            return trunc_q
        if trunc_r != 0 and ((trunc_r < 0) != (y < 0)):
            return trunc_q - 1
        return trunc_q

    def special(self) -> float:
        op = self.spec.operation
        e0, e1, e2, e3 = self.spec.extras
        if op is _OP.SUM:
            return sum(self.read(0, k * e1) for k in range(e0))
        if op in {_OP.AMAX, _OP.AMIN}:
            values = [self.read(0, k * e1) for k in range(e0)]
            if any(math.isnan(value) for value in values):
                return math.nan
            return max(values) if op is _OP.AMAX else min(values)
        if op in {_OP.ARGMAX, _OP.ARGMIN}:
            values = [self.read(0, k * e1) for k in range(e0)]
            nans = [k for k, value in enumerate(values) if math.isnan(value)]
            if nans:
                return nans[0]
            best = max(values) if op is _OP.ARGMAX else min(values)
            return values.index(best)
        if op is _OP.DOT:
            return sum(self.read(0, k * e1) * self.read(1, k * e2) for k in range(e0))
        if op is _OP.GATHER:
            index = int(self.raw(1))
            return self.read(0, index * e0) if 0 <= index < e1 else 0.0
        if op is _OP.RANK:
            return self.rank(e0, e1, self.coordinates[e3], descending=self.scalars[0] != 0)
        return self.scatter(e0, e1, e2, self.coordinates[e3])

    def rank(self, extent: int, stride: int, selected: int, *, descending: bool) -> int:
        row = [self.read(0, (k - selected) * stride) for k in range(extent)]

        def key(k: int) -> tuple[bool, int | float, int]:
            value = row[k]
            nan = _is_nan(value)
            ordered = 0.0 if nan else (-value if descending else value)
            return (nan != descending, ordered, k)

        return sorted(range(extent), key=key).index(selected)

    def scatter(
        self, extent: int, index_stride: int, value_stride: int, selected: int
    ) -> int | float:
        result = self.read(0)
        s0 = self.scalars[0]
        accumulate = s0 != 0
        for k in range(extent):
            if int(self.raw(1, k * index_stride)) != selected:
                continue
            if self.spec.operation is _OP.SCATTER_VALUE:
                result = s0
            else:
                value = self.read(2, k * value_stride)
                if accumulate:
                    result = (
                        _s64(int(result) + int(value))
                        if self.integer
                        else float(result) + float(value)
                    )
                else:
                    result = value
        return result


def _coordinates(sizes: tuple[int, ...]) -> list[tuple[int, ...]]:
    count = math.prod(sizes)
    coordinates = []
    for linear in range(count):
        remainder = linear
        coordinate = []
        for size in reversed(sizes):
            coordinate.append(remainder % size)
            remainder //= size
        coordinates.append(tuple(reversed(coordinate)))
    return coordinates


def _row_major(sizes: tuple[int, ...]) -> tuple[int, ...]:
    strides: list[int] = []
    running = 1
    for size in reversed(sizes):
        strides.append(running)
        running *= size
    return tuple(reversed(strides))


def _offset(coordinates: tuple[int, ...], strides: tuple[int, ...]) -> int:
    return sum(c * s for c, s in zip(coordinates, strides, strict=True))
