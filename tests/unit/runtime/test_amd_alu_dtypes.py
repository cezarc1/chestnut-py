import math
import struct
from typing import TYPE_CHECKING

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from chestnut_runtime import AmdElementwiseDType, AmdGenericOperand, AmdGenericOperation
from chestnut_runtime.amd_generic import (
    _GENERIC_SOURCE,
    AMD_GENERIC_KERNARG_SIZE,
    AmdGenericSpec,
    _compile_generic_kernel,
    _Signature,
    coalesce_generic_spec,
    generic_compute_dtype,
    generic_kernel_source,
    validate_generic_spec,
)
from chestnut_runtime.amd_kernel_lint import (
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_MAX_KERNARG_BYTES,
    lint_hip_kernel,
)
from chestnut_runtime.amd_vm import VIRTUAL_ADDRESS_BASE

if TYPE_CHECKING:
    from collections.abc import Callable

D = AmdElementwiseDType
OP = AmdGenericOperation
BASE = VIRTUAL_ADDRESS_BASE

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_U64_MASK = (1 << 64) - 1
_U32_MASK = (1 << 32) - 1
_U8_MASK = 0xFF

_TORCH_DTYPES: dict[AmdElementwiseDType, torch.dtype] = {
    D.FP32: torch.float32,
    D.FP16: torch.float16,
    D.BF16: torch.bfloat16,
    D.INT64: torch.int64,
    D.INT32: torch.int32,
    D.UINT8: torch.uint8,
    D.BOOL: torch.bool,
}

_AUDIT_SIGNATURES: tuple[tuple[str, _Signature], ...] = (
    ("fp32", _Signature(D.FP32, D.FP32, D.FP32, D.FP32, D.FP32)),
    ("fp16", _Signature(D.FP16, D.FP16, D.FP16, D.FP16, D.FP32)),
    ("bf16", _Signature(D.BF16, D.BF16, D.BF16, D.BF16, D.FP32)),
    ("int64", _Signature(D.INT64, D.INT64, D.INT64, D.INT64, D.INT64)),
    ("int32", _Signature(D.INT32, D.INT32, D.INT32, D.INT32, D.INT64)),
    ("uint8", _Signature(D.UINT8, D.UINT8, D.UINT8, D.UINT8, D.INT64)),
    ("bool_int64", _Signature(D.BOOL, D.BOOL, D.BOOL, D.BOOL, D.INT64)),
    ("bool_from_float", _Signature(D.BOOL, D.FP32, D.FP16, D.BF16, D.FP32)),
    ("u8_from_fp32", _Signature(D.UINT8, D.FP32, D.FP32, D.FP32, D.FP32)),
    ("i32_from_fp32", _Signature(D.INT32, D.FP32, D.FP32, D.FP32, D.FP32)),
    ("i64_from_fp32", _Signature(D.INT64, D.FP32, D.FP32, D.FP32, D.FP32)),
    ("fp32_from_ints", _Signature(D.FP32, D.INT32, D.UINT8, D.BOOL, D.FP32)),
    ("i64_from_mixed_ints", _Signature(D.INT64, D.INT32, D.UINT8, D.BOOL, D.INT64)),
    ("i32_where_bool", _Signature(D.INT32, D.BOOL, D.INT32, D.INT32, D.INT64)),
)


@pytest.fixture(scope="module")
def _comgr() -> None:
    try:
        lint_hip_kernel(
            'extern "C" __attribute__((global)) void nop(unsigned int x) { (void)x; }',
            include_isa=False,
        )
    except Exception as error:  # noqa: BLE001 - skip only when COMGR/device libs are absent
        pytest.skip(f"COMGR cannot compile gfx1200 kernels here: {error}")


def _f32(value: float) -> float:
    try:
        return float(struct.unpack("<f", struct.pack("<f", value))[0])
    except OverflowError:
        return math.copysign(math.inf, value)


def _s64(unsigned_val: int) -> int:
    masked = unsigned_val & _U64_MASK
    return masked - (1 << 64) if masked & (1 << 63) else masked


def _s32(unsigned_val: int) -> int:
    masked = unsigned_val & _U32_MASK
    return masked - (1 << 32) if masked & (1 << 31) else masked


def _from_double_i64(s: float) -> int:
    if math.isnan(s):
        return 0
    if s <= -float(1 << 63):
        return _INT64_MIN
    if s >= float(1 << 63):
        return _INT64_MAX
    return math.trunc(s)


def _float_to_u8(r: float) -> int:
    if math.isnan(r) or r <= -float(1 << 63) or r >= float(1 << 63):
        return 0
    return math.trunc(r) & _U8_MASK


def _float_to_i32(r: float) -> int:
    if math.isnan(r):
        return 0
    if r <= -2147483648.0:
        return _INT32_MIN
    if r >= 2147483648.0:
        return _INT32_MAX
    return math.trunc(r)


def _float_to_i64(r: float) -> int:
    if math.isnan(r):
        return 0
    if r <= -float(1 << 63):
        return _INT64_MIN
    if r >= float(1 << 63):
        return _INT64_MAX
    return math.trunc(r)


def _ceil_f32(x: float) -> float:
    if math.isnan(x) or math.isinf(x) or x == 0.0:
        return x
    return _f32(math.copysign(float(math.ceil(x)), x))


def _floor_f32(x: float) -> float:
    if math.isnan(x) or math.isinf(x) or x == 0.0:
        return x
    return _f32(float(math.floor(x)))


def _trunc_f32(x: float) -> float:
    if math.isnan(x) or math.isinf(x) or x == 0.0:
        return x
    return _f32(math.copysign(float(math.trunc(x)), x))


def _round_f32(x: float) -> float:
    if math.isnan(x) or math.isinf(x) or x == 0.0:
        return x
    return _f32(math.copysign(float(round(x)), x))


def _asin_f32(x: float) -> float:
    if math.isnan(x) or abs(x) > 1.0:
        return math.nan
    if x == 0.0:
        return x
    return _f32(math.asin(x))


def _acos_f32(x: float) -> float:
    if math.isnan(x) or abs(x) > 1.0:
        return math.nan
    return _f32(math.acos(x))


def _atan_f32(x: float) -> float:
    if math.isnan(x) or x == 0.0:
        return x
    return _f32(math.atan(x))


def _atan2_f32(x: float, y: float) -> float:
    if math.isnan(x) or math.isnan(y):
        return math.nan
    return _f32(math.atan2(x, y))


def _fmod_f32(x: float, y: float) -> float:
    if math.isnan(x) or math.isnan(y) or math.isinf(x) or y == 0.0:
        return math.nan
    return _f32(math.fmod(x, y))


def _remainder_f32(x: float, y: float) -> float:
    mod = _fmod_f32(x, y)
    if mod != 0.0 and ((y < 0.0) != (mod < 0.0)):
        mod = _f32(mod + y)
    return mod


def _trunc_mod_i64(x: int, y: int) -> int:
    mag = abs(x) % abs(y)
    return -mag if x < 0 else mag


def _fmod_i64(x: int, y: int) -> int:
    if y == 0 or (x == _INT64_MIN and y == -1):
        return 0
    return _trunc_mod_i64(x, y)


def _remainder_i64(x: int, y: int) -> int:
    if y == 0 or (x == _INT64_MIN and y == -1):
        return 0
    mod = _trunc_mod_i64(x, y)
    if mod != 0 and ((mod < 0) != (y < 0)):
        mod += y
    return mod


def _div_trunc_f32(x: float, y: float) -> float:
    return (
        _trunc_f32(_f32(x / y))
        if y != 0.0
        else (
            math.nan
            if x == 0.0 or math.isnan(x)
            else math.copysign(math.inf, x) * (1.0 if math.copysign(1.0, y) > 0 else -1.0)
        )
    )


def _div_floor_f32(x: float, y: float) -> float:
    return _floor_f32(_f32(x / y)) if y != 0.0 else _div_trunc_f32(x, y)


def _div_trunc_i64(x: int, y: int) -> int:
    if y == 0:
        return 0
    if x == _INT64_MIN and y == -1:
        return x
    q = abs(x) // abs(y)
    return -q if (x < 0) != (y < 0) else q


def _div_floor_i64(x: int, y: int) -> int:
    if y == 0:
        return 0
    if x == _INT64_MIN and y == -1:
        return x
    return x // y


def _eval_float_op(op: AmdGenericOperation, x: float, y: float, s0: float) -> float:
    unary: dict[AmdGenericOperation, Callable[[float], float]] = {
        OP.COPY: lambda v: v,
        OP.NEG: lambda v: -v,
        OP.ABS: abs,
        OP.CEIL: _ceil_f32,
        OP.FLOOR: _floor_f32,
        OP.TRUNC: _trunc_f32,
        OP.ROUND: _round_f32,
        OP.ASIN: _asin_f32,
        OP.ACOS: _acos_f32,
        OP.ATAN: _atan_f32,
    }
    if op in unary:
        return unary[op](x)
    binary: dict[AmdGenericOperation, Callable[[float, float], float]] = {
        OP.ADD: lambda a, b: _f32(a + _f32(s0 * b)),
        OP.SUB: lambda a, b: _f32(a - _f32(s0 * b)),
        OP.MUL: lambda a, b: _f32(a * b),
        OP.ATAN2: _atan2_f32,
        OP.FMOD: _fmod_f32,
        OP.REMAINDER: _remainder_f32,
        OP.DIV_TRUNC: _div_trunc_f32,
        OP.DIV_FLOOR: _div_floor_f32,
    }
    return binary[op](x, y)


def _eval_int_op(  # noqa: C901, PLR0912, PLR0913, PLR0917
    op: AmdGenericOperation,
    x: int,
    y: int,
    s0: int,
    in0_dtype: AmdElementwiseDType,
    in1_dtype: AmdElementwiseDType | None,
) -> int:
    in0_bool = in0_dtype is D.BOOL
    in1_bool = in1_dtype is D.BOOL
    shift_bytes = (
        in0_dtype.element_size
        if in1_dtype is None
        else max(in0_dtype.element_size, in1_dtype.element_size)
    )
    bitwidth = shift_bytes * 8
    if op in {OP.COPY, OP.CEIL, OP.FLOOR, OP.TRUNC, OP.ROUND}:
        return x
    if op is OP.NEG:
        return _s64(-x)
    if op is OP.ABS:
        return _s64(-x) if x < 0 else x
    if op is OP.ADD:
        return _s64(x + _s64(s0 * y))
    if op is OP.SUB:
        return _s64(x - _s64(s0 * y))
    if op is OP.MUL:
        return _s64(x * y)
    if op is OP.FMOD:
        return _fmod_i64(x, y)
    if op is OP.REMAINDER:
        return _remainder_i64(x, y)
    if op is OP.DIV_TRUNC:
        return _div_trunc_i64(x, y)
    if op is OP.DIV_FLOOR:
        return _div_floor_i64(x, y)
    if op is OP.BITWISE_NOT:
        return int(x == 0) if in0_bool else _s64(~(x & _U64_MASK))
    if op is OP.BITWISE_AND:
        return (
            int(x != 0 and y != 0)
            if (in0_bool and in1_bool)
            else _s64((x & _U64_MASK) & (y & _U64_MASK))
        )
    if op is OP.BITWISE_OR:
        return (
            int(x != 0 or y != 0)
            if (in0_bool and in1_bool)
            else _s64((x & _U64_MASK) | (y & _U64_MASK))
        )
    if op is OP.BITWISE_XOR:
        return (
            int((x != 0) != (y != 0))
            if (in0_bool and in1_bool)
            else _s64((x & _U64_MASK) ^ (y & _U64_MASK))
        )
    if op is OP.BITWISE_LEFT_SHIFT:
        if y < 0 or y >= bitwidth:
            return 0
        if shift_bytes == 1:
            return ((x & _U8_MASK) << y) & _U8_MASK
        if shift_bytes == 4:
            return _s32((x & 0xFFFF_FFFF) << y)
        return _s64((x & _U64_MASK) << y)
    if op is OP.BITWISE_RIGHT_SHIFT:
        if y < 0:
            return 0
        if shift_bytes == 1:
            return 0 if y >= bitwidth else ((x & _U8_MASK) >> y)
        if y >= bitwidth:
            return -1 if x < 0 else 0
        if shift_bytes == 4:
            return _s32(x) >> y
        return x >> y
    if op in {OP.EQ, OP.NE, OP.LT, OP.LE, OP.GT, OP.GE}:
        cmp_map: dict[AmdGenericOperation, bool] = {
            OP.EQ: x == y,
            OP.NE: x != y,
            OP.LT: x < y,
            OP.LE: x <= y,
            OP.GT: x > y,
            OP.GE: x >= y,
        }
        return int(cmp_map[op])
    msg = f"Unsupported integer test opcode: {op}"
    raise ValueError(msg)


class _HostAluHarness:
    def __init__(self, capacity: int = 0x10000) -> None:
        self._buf = bytearray(capacity)

    def _slice_offset(self, va: int, elem_offset: int, dtype: AmdElementwiseDType) -> int:
        return (va - BASE) + elem_offset * dtype.element_size

    def write_tensor(self, va: int, tensor: torch.Tensor, dtype: AmdElementwiseDType) -> None:
        flat = tensor.reshape(-1)
        for idx in range(flat.numel()):
            pos = self._slice_offset(va, idx, dtype)
            item = flat[idx]
            if dtype is D.FP32:
                raw = struct.pack("<f", float(item.item()))
            elif dtype is D.FP16:
                raw = struct.pack("<e", float(item.item()))
            elif dtype is D.BF16:
                bf = item.to(torch.bfloat16).float()
                raw = struct.pack("<f", float(bf.item()))[2:]
            elif dtype is D.INT64:
                raw = struct.pack("<q", int(item.item()))
            elif dtype is D.INT32:
                raw = struct.pack("<i", int(item.item()))
            elif dtype is D.UINT8:
                raw = struct.pack("<B", int(item.item()))
            else:
                raw = struct.pack("<B", int(bool(item.item())))
            self._buf[pos : pos + len(raw)] = raw

    def read_elem(self, operand: AmdGenericOperand, elem_offset: int) -> float | int:
        dtype = operand.dtype
        pos = self._slice_offset(operand.va, elem_offset, dtype)
        raw = bytes(self._buf[pos : pos + dtype.element_size])
        if dtype is D.FP32:
            return float(struct.unpack("<f", raw)[0])
        if dtype is D.FP16:
            return float(struct.unpack("<e", raw)[0])
        if dtype is D.BF16:
            return float(struct.unpack("<f", b"\x00\x00" + raw)[0])
        if dtype is D.INT64:
            return int(struct.unpack("<q", raw)[0])
        if dtype is D.INT32:
            return int(struct.unpack("<i", raw)[0])
        return int(struct.unpack("<B", raw)[0])

    def write_elem(
        self,
        operand: AmdGenericOperand,
        elem_offset: int,
        value: float,
        *,
        float_compute: bool,
    ) -> None:
        dtype = operand.dtype
        pos = self._slice_offset(operand.va, elem_offset, dtype)
        if dtype is D.BOOL:
            raw = struct.pack("<B", 1 if value != 0 else 0)
        elif dtype is D.UINT8:
            u8 = _float_to_u8(float(value)) if float_compute else (int(value) & _U8_MASK)
            raw = struct.pack("<B", u8)
        elif dtype is D.INT32:
            i32 = _float_to_i32(float(value)) if float_compute else _s32(int(value))
            raw = struct.pack("<i", i32)
        elif dtype is D.INT64:
            i64 = _float_to_i64(float(value)) if float_compute else _s64(int(value))
            raw = struct.pack("<q", i64)
        elif dtype is D.FP32:
            raw = struct.pack("<f", _f32(float(value)))
        elif dtype is D.FP16:
            raw = struct.pack("<e", float(torch.tensor(float(value), dtype=torch.float16).item()))
        else:
            bf = torch.tensor(float(value), dtype=torch.float32).to(torch.bfloat16).float()
            raw = struct.pack("<f", float(bf.item()))[2:]
        self._buf[pos : pos + len(raw)] = raw

    def read_tensor(
        self, va: int, sizes: tuple[int, ...], dtype: AmdElementwiseDType
    ) -> torch.Tensor:
        count = math.prod(sizes)
        operand = AmdGenericOperand(va, dtype, (1,))
        vals = [self.read_elem(operand, idx) for idx in range(count)]
        if dtype is D.BOOL:
            return torch.tensor([bool(v) for v in vals], dtype=torch.bool).reshape(sizes)
        return torch.tensor(vals, dtype=_TORCH_DTYPES[dtype]).reshape(sizes)

    def execute(self, spec: AmdGenericSpec) -> None:
        validate_generic_spec(spec)
        coalesced = coalesce_generic_spec(spec)
        validate_generic_spec(coalesced)
        float_compute = generic_compute_dtype(coalesced) is D.FP32
        coords_list = _all_coords(coalesced.sizes)
        results: list[float | int] = []
        for coords in coords_list:
            op0 = coalesced.inputs[0] if len(coalesced.inputs) >= 1 else None
            op1 = coalesced.inputs[1] if len(coalesced.inputs) >= 2 else None
            raw0 = 0 if op0 is None else self.read_elem(op0, _dot_coords(coords, op0.strides))
            if float_compute:
                s0_f = _f32(coalesced.scalars[0])
                s1_f = _f32(coalesced.scalars[1])
                x_f = _f32(float(raw0))
                y_f = (
                    s1_f
                    if op1 is None
                    else _f32(float(self.read_elem(op1, _dot_coords(coords, op1.strides))))
                )
                results.append(_eval_float_op(coalesced.operation, x_f, y_f, s0_f))
            else:
                s0_i = _from_double_i64(coalesced.scalars[0])
                s1_i = _from_double_i64(coalesced.scalars[1])
                x_i = int(raw0)
                y_i = (
                    s1_i
                    if op1 is None
                    else int(self.read_elem(op1, _dot_coords(coords, op1.strides)))
                )
                in0_dt = coalesced.output.dtype if op0 is None else op0.dtype
                in1_dt = None if op1 is None else op1.dtype
                eff_in1_dt = coalesced.output.dtype if op1 is None else op1.dtype
                results.append(
                    _eval_int_op(
                        coalesced.operation,
                        x_i,
                        y_i,
                        s0_i,
                        in0_dt,
                        eff_in1_dt
                        if coalesced.operation in {OP.BITWISE_AND, OP.BITWISE_OR, OP.BITWISE_XOR}
                        else in1_dt,
                    )
                )
        for coords, res in zip(coords_list, results, strict=True):
            out_off = _dot_coords(coords, coalesced.output.strides)
            self.write_elem(coalesced.output, out_off, res, float_compute=float_compute)


def _all_coords(sizes: tuple[int, ...]) -> list[tuple[int, ...]]:
    total = math.prod(sizes)
    out: list[tuple[int, ...]] = []
    for linear in range(total):
        rem = linear
        row: list[int] = []
        for size in reversed(sizes):
            row.append(rem % size)
            rem //= size
        out.append(tuple(reversed(row)))
    return out


def _dot_coords(coords: tuple[int, ...], strides: tuple[int, ...]) -> int:
    return sum(c * s for c, s in zip(coords, strides, strict=True))


def _run_unary(
    op: AmdGenericOperation,
    x: torch.Tensor,
    in_dtype: AmdElementwiseDType,
    out_dtype: AmdElementwiseDType | None = None,
) -> torch.Tensor:
    target_dtype = in_dtype if out_dtype is None else out_dtype
    harness = _HostAluHarness()
    out_va = BASE
    in_va = BASE + 0x2000
    n = x.numel()
    harness.write_tensor(in_va, x, in_dtype)
    spec = AmdGenericSpec(
        op,
        (n,),
        AmdGenericOperand(out_va, target_dtype, (1,)),
        (AmdGenericOperand(in_va, in_dtype, (1,)),),
    )
    harness.execute(spec)
    return harness.read_tensor(out_va, tuple(x.shape), target_dtype)


def _run_binary(  # noqa: PLR0913 - explicit dtype/scalar test helper
    op: AmdGenericOperation,
    x: torch.Tensor,
    y: torch.Tensor | float,
    dtype: AmdElementwiseDType,
    *,
    out_dtype: AmdElementwiseDType | None = None,
    s0: float = 1.0,
) -> torch.Tensor:
    target_dtype = dtype if out_dtype is None else out_dtype
    harness = _HostAluHarness()
    out_va = BASE
    in0_va = BASE + 0x2000
    in1_va = BASE + 0x4000
    n = x.numel()
    harness.write_tensor(in0_va, x, dtype)
    if isinstance(y, torch.Tensor):
        harness.write_tensor(in1_va, y, dtype)
        in1_op: AmdGenericOperand | None = AmdGenericOperand(in1_va, dtype, (1,))
        scalars = (s0, 0.0)
    else:
        in1_op = None
        scalars = (s0, float(y))
    spec = AmdGenericSpec(
        op,
        (n,),
        AmdGenericOperand(out_va, target_dtype, (1,)),
        (AmdGenericOperand(in0_va, dtype, (1,)), in1_op),
        scalars=scalars,
    )
    harness.execute(spec)
    return harness.read_tensor(out_va, tuple(x.shape), target_dtype)


def _assert_f32_bits_equal(got: torch.Tensor, want: torch.Tensor) -> None:
    got_list = got.reshape(-1).tolist()
    want_list = want.reshape(-1).tolist()
    assert len(got_list) == len(want_list)
    for g, w in zip(got_list, want_list, strict=True):
        if math.isnan(w):
            assert math.isnan(g)
        else:
            assert struct.pack("<f", g) == struct.pack("<f", w), (g, w)


def _assert_f32_close(got: torch.Tensor, want: torch.Tensor, *, atol: float = 2e-6) -> None:
    got_list = got.reshape(-1).tolist()
    want_list = want.reshape(-1).tolist()
    assert len(got_list) == len(want_list)
    for g, w in zip(got_list, want_list, strict=True):
        if math.isnan(w):
            assert math.isnan(g)
        elif math.isinf(w):
            assert g == w
        elif w == 0.0 and g == 0.0:
            assert struct.pack("<f", g) == struct.pack("<f", w), (g, w)
        else:
            assert abs(g - w) < atol, (g, w, abs(g - w))


@pytest.mark.usefixtures("_comgr")
@pytest.mark.parametrize(
    ("label", "signature"), _AUDIT_SIGNATURES, ids=[x[0] for x in _AUDIT_SIGNATURES]
)
def test_lint_generic_alu_and_dtype_signatures(label: str, signature: _Signature) -> None:
    report = lint_hip_kernel(generic_kernel_source(signature), kernel_name=f"generic_{label}")
    assert report.wave32 is True
    assert report.vgpr_spill_count == 0
    assert report.sgpr_spill_count == 0
    assert report.private_segment_bytes == 0
    assert report.enable_private_segment_sgpr == 0
    assert report.enable_dispatch_ptr == 0
    assert report.kernarg_bytes == AMD_GENERIC_KERNARG_SIZE
    assert report.kernarg_bytes <= DEFAULT_MAX_KERNARG_BYTES
    assert report.image_bytes <= DEFAULT_MAX_IMAGE_BYTES
    assert report.lds_bytes == 0
    assert "spills=0" in report.summary_line()


def test_generic_kernel_lru_cache_capacity_and_opcode_table() -> None:
    assert _compile_generic_kernel.cache_info().maxsize == 256
    assert AMD_GENERIC_KERNARG_SIZE == 200
    for op in AmdGenericOperation:
        assert _GENERIC_SOURCE.count(f"case {int(op)}:") == 1, op


@pytest.mark.parametrize(
    ("op", "in_dtype", "out_dtype", "inputs_len", "match"),
    [
        (OP.ASIN, D.INT64, D.INT64, 1, "requires a floating"),
        (OP.ACOS, D.INT32, D.INT32, 1, "requires a floating"),
        (OP.ATAN, D.UINT8, D.UINT8, 1, "requires a floating"),
        (OP.ATAN2, D.INT64, D.INT64, 2, "requires a floating"),
        (OP.BITWISE_NOT, D.FP32, D.FP32, 1, "requires integer or bool"),
        (OP.BITWISE_AND, D.FP16, D.FP16, 2, "requires integer or bool"),
        (OP.BITWISE_OR, D.BF16, D.BF16, 2, "requires integer or bool"),
        (OP.BITWISE_XOR, D.FP32, D.INT32, 2, "requires integer or bool"),
        (OP.BITWISE_LEFT_SHIFT, D.FP32, D.FP32, 2, "requires integer or bool"),
        (OP.BITWISE_RIGHT_SHIFT, D.FP32, D.FP32, 2, "requires integer or bool"),
        (OP.BITWISE_LEFT_SHIFT, D.BOOL, D.BOOL, 2, "output must not be BOOL"),
        (OP.BITWISE_RIGHT_SHIFT, D.BOOL, D.BOOL, 2, "output must not be BOOL"),
    ],
)
def test_validation_rejects_invalid_dtype_combinations(
    op: AmdGenericOperation,
    in_dtype: AmdElementwiseDType,
    out_dtype: AmdElementwiseDType,
    inputs_len: int,
    match: str,
) -> None:
    in0 = AmdGenericOperand(BASE + 0x1000, in_dtype, (1,))
    in1 = AmdGenericOperand(BASE + 0x2000, in_dtype, (1,))
    inputs = (in0,) if inputs_len == 1 else (in0, in1)
    spec = AmdGenericSpec(op, (4,), AmdGenericOperand(BASE, out_dtype, (1,)), inputs)
    with pytest.raises(ValueError, match=match):
        validate_generic_spec(spec)


def test_int32_and_uint8_spans_and_in_place_validation() -> None:
    i32_spec = AmdGenericSpec(
        OP.BITWISE_XOR,
        (5,),
        AmdGenericOperand(BASE, D.INT32, (1,)),
        (AmdGenericOperand(BASE, D.INT32, (1,)), None),
        scalars=(1.0, 7.0),
    )
    assert generic_compute_dtype(i32_spec) is D.INT64
    assert validate_generic_spec(i32_spec) == ((BASE, 20), (BASE, 20))

    u8_spec = AmdGenericSpec(
        OP.REMAINDER,
        (3, 4),
        AmdGenericOperand(BASE, D.UINT8, (4, 1)),
        (
            AmdGenericOperand(BASE + 0x1000, D.UINT8, (4, 1)),
            AmdGenericOperand(BASE + 0x2000, D.UINT8, (0, 1)),
        ),
    )
    assert generic_compute_dtype(u8_spec) is D.INT64
    assert validate_generic_spec(u8_spec) == (
        (BASE, 12),
        (BASE + 0x1000, 12),
        (BASE + 0x2000, 4),
    )

    bool_shift_to_i64 = AmdGenericSpec(
        OP.BITWISE_LEFT_SHIFT,
        (4,),
        AmdGenericOperand(BASE, D.INT64, (1,)),
        (AmdGenericOperand(BASE + 0x1000, D.BOOL, (1,)), None),
        scalars=(1.0, 3.0),
    )
    assert validate_generic_spec(bool_shift_to_i64) == ((BASE, 32), (BASE + 0x1000, 4))


def test_round_ceil_floor_trunc_ieee_edge_cases() -> None:
    edge = torch.tensor(
        [
            -3.5,
            -2.5,
            -1.5,
            -0.5,
            -0.0,
            0.0,
            0.5,
            1.5,
            2.5,
            3.5,
            -1e-20,
            1e-20,
            float("-inf"),
            float("inf"),
            float("nan"),
        ],
        dtype=torch.float32,
    )
    for op, torch_fn in (
        (OP.CEIL, torch.ceil),
        (OP.FLOOR, torch.floor),
        (OP.TRUNC, torch.trunc),
        (OP.ROUND, torch.round),
    ):
        got = _run_unary(op, edge, D.FP32)
        want = torch_fn(edge)
        _assert_f32_bits_equal(got, want)

    rounded = _run_unary(
        OP.ROUND, torch.tensor([-0.5, -1.5, 0.5, 1.5], dtype=torch.float32), D.FP32
    )
    assert struct.pack("<f", float(rounded[0].item())) == struct.pack("<f", -0.0)
    assert float(rounded[1].item()) == -2.0
    assert struct.pack("<f", float(rounded[2].item())) == struct.pack("<f", 0.0)
    assert float(rounded[3].item()) == 2.0


@settings(max_examples=50, deadline=None)
@given(
    values=st.lists(
        st.floats(width=32, allow_nan=True, allow_infinity=True, allow_subnormal=True),
        min_size=1,
        max_size=32,
    )
)
def test_hypothesis_float_rounding_ops_match_torch(values: list[float]) -> None:
    x = torch.tensor(values, dtype=torch.float32)
    for op, torch_fn in (
        (OP.CEIL, torch.ceil),
        (OP.FLOOR, torch.floor),
        (OP.TRUNC, torch.trunc),
        (OP.ROUND, torch.round),
    ):
        _assert_f32_bits_equal(_run_unary(op, x, D.FP32), torch_fn(x))


@pytest.mark.parametrize("dtype", [D.INT64, D.INT32, D.UINT8])
def test_integer_rounding_ops_are_identity(dtype: AmdElementwiseDType) -> None:
    raw = [0, 1, 42, 255] if dtype is D.UINT8 else [-1024, -1, 0, 1, 1024]
    x = torch.tensor(raw, dtype=_TORCH_DTYPES[dtype])
    for op, torch_fn in (
        (OP.CEIL, torch.ceil),
        (OP.FLOOR, torch.floor),
        (OP.TRUNC, torch.trunc),
        (OP.ROUND, torch.round),
    ):
        got = _run_unary(op, x, dtype)
        assert torch.equal(got, torch_fn(x))


def test_inverse_trig_special_values_and_atan2_quadrants() -> None:
    unit_and_oob = torch.tensor(
        [-2.0, -1.0001, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 1.0001, 2.0, float("nan"), float("inf")],
        dtype=torch.float32,
    )
    _assert_f32_close(_run_unary(OP.ASIN, unit_and_oob, D.FP32), torch.asin(unit_and_oob))
    _assert_f32_close(_run_unary(OP.ACOS, unit_and_oob, D.FP32), torch.acos(unit_and_oob))

    atan_inputs = torch.tensor(
        [-float("inf"), -100.0, -1.0, -0.0, 0.0, 1.0, 100.0, float("inf"), float("nan")],
        dtype=torch.float32,
    )
    _assert_f32_close(_run_unary(OP.ATAN, atan_inputs, D.FP32), torch.atan(atan_inputs))

    specials = [0.0, -0.0, 1.0, -1.0, float("inf"), float("-inf"), float("nan")]
    ys = torch.tensor([y for y in specials for _ in specials], dtype=torch.float32)
    xs = torch.tensor([x for _ in specials for x in specials], dtype=torch.float32)
    got_atan2 = _run_binary(OP.ATAN2, ys, xs, D.FP32)
    want_atan2 = torch.atan2(ys, xs)
    _assert_f32_close(got_atan2, want_atan2)

    got_scalar = _run_binary(OP.ATAN2, torch.tensor([1.0, -1.0], dtype=torch.float32), -1.0, D.FP32)
    want_scalar = torch.atan2(
        torch.tensor([1.0, -1.0], dtype=torch.float32),
        torch.tensor([-1.0, -1.0], dtype=torch.float32),
    )
    _assert_f32_close(got_scalar, want_scalar)


@settings(max_examples=50, deadline=None)
@given(
    unit_vals=st.lists(
        st.floats(min_value=-1.0, max_value=1.0, width=32, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=24,
    ),
    pairs=st.lists(
        st.tuples(
            st.floats(width=32, allow_nan=True, allow_infinity=True),
            st.floats(width=32, allow_nan=True, allow_infinity=True),
        ),
        min_size=1,
        max_size=24,
    ),
)
def test_hypothesis_inverse_trig_matches_torch(
    unit_vals: list[float], pairs: list[tuple[float, float]]
) -> None:
    u = torch.tensor(unit_vals, dtype=torch.float32)
    _assert_f32_close(_run_unary(OP.ASIN, u, D.FP32), torch.asin(u))
    _assert_f32_close(_run_unary(OP.ACOS, u, D.FP32), torch.acos(u))
    ys = torch.tensor([p[0] for p in pairs], dtype=torch.float32)
    xs = torch.tensor([p[1] for p in pairs], dtype=torch.float32)
    _assert_f32_close(_run_unary(OP.ATAN, ys, D.FP32), torch.atan(ys))
    _assert_f32_close(_run_binary(OP.ATAN2, ys, xs, D.FP32), torch.atan2(ys, xs))


def test_float_fmod_and_remainder_edge_cases() -> None:
    pairs = [
        (-7.5, 2.5),
        (7.5, -2.5),
        (-7.5, -2.5),
        (7.5, 2.5),
        (-3.0, 2.0),
        (3.0, -2.0),
        (-3.0, -2.0),
        (0.0, -2.0),
        (-0.0, 2.0),
        (-0.0, -2.0),
        (1.0, 0.0),
        (1.0, -0.0),
        (float("inf"), 2.0),
        (float("-inf"), 2.0),
        (2.0, float("inf")),
        (2.0, float("-inf")),
        (-2.0, float("inf")),
        (-2.0, float("-inf")),
        (float("nan"), 2.0),
        (2.0, float("nan")),
    ]
    xs = torch.tensor([p[0] for p in pairs], dtype=torch.float32)
    ys = torch.tensor([p[1] for p in pairs], dtype=torch.float32)
    got_fmod = _run_binary(OP.FMOD, xs, ys, D.FP32)
    got_rem = _run_binary(OP.REMAINDER, xs, ys, D.FP32)
    _assert_f32_bits_equal(got_fmod, torch.fmod(xs, ys))
    _assert_f32_bits_equal(got_rem, torch.remainder(xs, ys))

    assert struct.pack("<f", float(got_rem[0].item())) == struct.pack("<f", -0.0)
    assert struct.pack("<f", float(got_rem[1].item())) == struct.pack("<f", 0.0)
    assert float(got_rem[4].item()) == 1.0
    assert math.isnan(float(got_rem[10].item()))


_FMOD_FLOAT = st.one_of(
    st.floats(
        min_value=2.0**-40, max_value=2.0**20, width=32, allow_nan=False, allow_infinity=False
    ),
    st.floats(
        min_value=-(2.0**20), max_value=-(2.0**-40), width=32, allow_nan=False, allow_infinity=False
    ),
    st.sampled_from([0.0, -0.0, float("inf"), float("-inf"), float("nan")]),
)


@settings(max_examples=50, deadline=None)
@given(pairs=st.lists(st.tuples(_FMOD_FLOAT, _FMOD_FLOAT), min_size=1, max_size=24))
def test_hypothesis_float_fmod_and_remainder_match_torch(pairs: list[tuple[float, float]]) -> None:
    xs = torch.tensor([p[0] for p in pairs], dtype=torch.float32)
    ys = torch.tensor([p[1] for p in pairs], dtype=torch.float32)
    _assert_f32_bits_equal(_run_binary(OP.FMOD, xs, ys, D.FP32), torch.fmod(xs, ys))
    _assert_f32_bits_equal(_run_binary(OP.REMAINDER, xs, ys, D.FP32), torch.remainder(xs, ys))


def test_integer_fmod_and_remainder_ub_guards() -> None:
    xs_i64 = torch.tensor([_INT64_MIN, _INT64_MIN, -7, 7, 0, _INT64_MAX], dtype=torch.int64)
    ys_i64 = torch.tensor([-1, 0, 0, 0, -1, 0], dtype=torch.int64)
    assert _run_binary(OP.FMOD, xs_i64, ys_i64, D.INT64).tolist() == [0, 0, 0, 0, 0, 0]
    assert _run_binary(OP.REMAINDER, xs_i64, ys_i64, D.INT64).tolist() == [0, 0, 0, 0, 0, 0]

    min_t = torch.tensor([_INT64_MIN], dtype=torch.int64)
    assert _run_binary(OP.FMOD, min_t, -1.0, D.INT64).tolist() == [0]
    assert _run_binary(OP.REMAINDER, min_t, -1.0, D.INT64).tolist() == [0]
    assert _run_binary(OP.FMOD, min_t, 0.0, D.INT64).tolist() == [0]
    assert _run_binary(OP.REMAINDER, min_t, 0.0, D.INT64).tolist() == [0]

    xs_i32 = torch.tensor([_INT32_MIN, -7, 7], dtype=torch.int32)
    ys_i32 = torch.tensor([-1, 3, -3], dtype=torch.int32)
    assert _run_binary(OP.FMOD, xs_i32, ys_i32, D.INT32).tolist() == [0, -1, 1]
    assert _run_binary(OP.REMAINDER, xs_i32, ys_i32, D.INT32).tolist() == [0, 2, -2]


@settings(max_examples=50, deadline=None)
@given(
    pairs_i64=st.lists(
        st.tuples(
            st.integers(min_value=_INT64_MIN + 1, max_value=_INT64_MAX),
            st.integers(min_value=-100000, max_value=100000).filter(lambda v: v != 0),
        ),
        min_size=1,
        max_size=24,
    ),
    pairs_i32=st.lists(
        st.tuples(
            st.integers(min_value=_INT32_MIN + 1, max_value=_INT32_MAX),
            st.integers(min_value=-10000, max_value=10000).filter(lambda v: v != 0),
        ),
        min_size=1,
        max_size=24,
    ),
    pairs_u8=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=255),
            st.integers(min_value=1, max_value=255),
        ),
        min_size=1,
        max_size=24,
    ),
)
def test_hypothesis_integer_fmod_and_remainder_match_torch(
    pairs_i64: list[tuple[int, int]],
    pairs_i32: list[tuple[int, int]],
    pairs_u8: list[tuple[int, int]],
) -> None:
    for dtype, pairs in ((D.INT64, pairs_i64), (D.INT32, pairs_i32), (D.UINT8, pairs_u8)):
        th_dt = _TORCH_DTYPES[dtype]
        xs = torch.tensor([p[0] for p in pairs], dtype=th_dt)
        ys = torch.tensor([p[1] for p in pairs], dtype=th_dt)
        assert torch.equal(_run_binary(OP.FMOD, xs, ys, dtype), torch.fmod(xs, ys))
        assert torch.equal(_run_binary(OP.REMAINDER, xs, ys, dtype), torch.remainder(xs, ys))


def test_bitwise_bool_and_shift_ub_guards() -> None:
    a_bool = torch.tensor([False, False, True, True], dtype=torch.bool)
    b_bool = torch.tensor([False, True, False, True], dtype=torch.bool)
    assert torch.equal(_run_unary(OP.BITWISE_NOT, a_bool, D.BOOL), ~a_bool)
    assert torch.equal(_run_binary(OP.BITWISE_AND, a_bool, b_bool, D.BOOL), a_bool & b_bool)
    assert torch.equal(_run_binary(OP.BITWISE_OR, a_bool, b_bool, D.BOOL), a_bool | b_bool)
    assert torch.equal(_run_binary(OP.BITWISE_XOR, a_bool, b_bool, D.BOOL), a_bool ^ b_bool)

    x64 = torch.tensor([_INT64_MIN, -8, -1, 0, 1, 7], dtype=torch.int64)
    assert _run_binary(OP.BITWISE_LEFT_SHIFT, x64, -1.0, D.INT64).tolist() == [0] * 6
    assert _run_binary(OP.BITWISE_LEFT_SHIFT, x64, 64.0, D.INT64).tolist() == [0] * 6
    assert _run_binary(OP.BITWISE_LEFT_SHIFT, x64, 100.0, D.INT64).tolist() == [0] * 6
    assert _run_binary(OP.BITWISE_LEFT_SHIFT, x64, 1.0, D.INT64).tolist() == [0, -16, -2, 0, 2, 14]
    assert _run_binary(OP.BITWISE_RIGHT_SHIFT, x64, -1.0, D.INT64).tolist() == [0] * 6
    assert _run_binary(OP.BITWISE_RIGHT_SHIFT, x64, 64.0, D.INT64).tolist() == [-1, -1, -1, 0, 0, 0]
    assert _run_binary(OP.BITWISE_RIGHT_SHIFT, x64, 99.0, D.INT64).tolist() == [-1, -1, -1, 0, 0, 0]

    x32 = torch.tensor([_INT32_MIN, -8, -1, 0, 1, 7], dtype=torch.int32)
    assert _run_binary(OP.BITWISE_LEFT_SHIFT, x32, -5.0, D.INT32).tolist() == [0] * 6
    assert _run_binary(OP.BITWISE_LEFT_SHIFT, x32, 32.0, D.INT32).tolist() == [0] * 6
    assert _run_binary(OP.BITWISE_RIGHT_SHIFT, x32, -5.0, D.INT32).tolist() == [0] * 6
    assert _run_binary(OP.BITWISE_RIGHT_SHIFT, x32, 32.0, D.INT32).tolist() == [-1, -1, -1, 0, 0, 0]

    xu8 = torch.tensor([0, 1, 128, 255], dtype=torch.uint8)
    assert _run_binary(OP.BITWISE_RIGHT_SHIFT, xu8, 1.0, D.UINT8).tolist() == [0, 0, 64, 127]
    assert _run_binary(OP.BITWISE_RIGHT_SHIFT, xu8, 8.0, D.UINT8).tolist() == [0, 0, 0, 0]
    assert _run_binary(OP.BITWISE_RIGHT_SHIFT, xu8, -1.0, D.UINT8).tolist() == [0, 0, 0, 0]
    assert _run_binary(OP.BITWISE_LEFT_SHIFT, xu8, 8.0, D.UINT8).tolist() == [0, 0, 0, 0]
    assert _run_binary(OP.BITWISE_LEFT_SHIFT, xu8, -1.0, D.UINT8).tolist() == [0, 0, 0, 0]


@settings(max_examples=50, deadline=None)
@given(
    i64_pairs=st.lists(
        st.tuples(
            st.integers(min_value=_INT64_MIN, max_value=_INT64_MAX),
            st.integers(min_value=_INT64_MIN, max_value=_INT64_MAX),
        ),
        min_size=1,
        max_size=24,
    ),
    i32_pairs=st.lists(
        st.tuples(
            st.integers(min_value=_INT32_MIN, max_value=_INT32_MAX),
            st.integers(min_value=_INT32_MIN, max_value=_INT32_MAX),
        ),
        min_size=1,
        max_size=24,
    ),
    u8_pairs=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=255),
            st.integers(min_value=0, max_value=255),
        ),
        min_size=1,
        max_size=24,
    ),
    shifts64=st.lists(st.integers(min_value=0, max_value=70), min_size=1, max_size=24),
    shifts32=st.lists(st.integers(min_value=0, max_value=40), min_size=1, max_size=24),
    shifts8=st.lists(st.integers(min_value=0, max_value=16), min_size=1, max_size=24),
)
def test_hypothesis_bitwise_and_shifts_match_torch(  # noqa: PLR0913, PLR0917 - per-dtype strategies
    i64_pairs: list[tuple[int, int]],
    i32_pairs: list[tuple[int, int]],
    u8_pairs: list[tuple[int, int]],
    shifts64: list[int],
    shifts32: list[int],
    shifts8: list[int],
) -> None:
    cases = (
        (D.INT64, i64_pairs, shifts64),
        (D.INT32, i32_pairs, shifts32),
        (D.UINT8, u8_pairs, shifts8),
    )
    for dtype, pairs, shifts in cases:
        th_dt = _TORCH_DTYPES[dtype]
        xs = torch.tensor([p[0] for p in pairs], dtype=th_dt)
        ys = torch.tensor([p[1] for p in pairs], dtype=th_dt)
        assert torch.equal(_run_unary(OP.BITWISE_NOT, xs, dtype), torch.bitwise_not(xs))
        assert torch.equal(_run_binary(OP.BITWISE_AND, xs, ys, dtype), torch.bitwise_and(xs, ys))
        assert torch.equal(_run_binary(OP.BITWISE_OR, xs, ys, dtype), torch.bitwise_or(xs, ys))
        assert torch.equal(_run_binary(OP.BITWISE_XOR, xs, ys, dtype), torch.bitwise_xor(xs, ys))

        count = min(len(pairs), len(shifts))
        sx = xs[:count]
        sh = torch.tensor(shifts[:count], dtype=th_dt)
        assert torch.equal(
            _run_binary(OP.BITWISE_LEFT_SHIFT, sx, sh, dtype),
            torch.bitwise_left_shift(sx, sh),
        )
        assert torch.equal(
            _run_binary(OP.BITWISE_RIGHT_SHIFT, sx, sh, dtype),
            torch.bitwise_right_shift(sx, sh),
        )


def test_float_to_uint8_int32_int64_bool_casts_match_torch() -> None:
    src = torch.tensor(
        [-300.0, -1.9, -1.0, -0.5, -0.0, 0.0, 0.5, 1.9, 255.0, 256.0, 300.0, float("nan")],
        dtype=torch.float32,
    )
    for out_dt in (D.UINT8, D.INT32, D.INT64, D.BOOL):
        got = _run_unary(OP.COPY, src, D.FP32, out_dtype=out_dt)
        want = src.to(_TORCH_DTYPES[out_dt])
        assert torch.equal(got, want), (out_dt, got.tolist(), want.tolist())

    extreme = torch.tensor(
        [-3e9, -2147483648.0, 2147483648.0, 3e9, float("nan")], dtype=torch.float32
    )
    assert torch.equal(
        _run_unary(OP.COPY, extreme, D.FP32, out_dtype=D.INT32), extreme.to(torch.int32)
    )
    assert _run_unary(OP.COPY, extreme, D.FP32, out_dtype=D.UINT8).tolist() == [0, 0, 0, 0, 0]


def test_strided_broadcast_int32_and_uint8_arithmetic() -> None:
    harness = _HostAluHarness()
    a_i32 = torch.tensor([[_INT32_MAX, -10, 0], [5, _INT32_MIN, 12]], dtype=torch.int32)
    b_i32 = torch.tensor([[2, 3, -4]], dtype=torch.int32)
    harness.write_tensor(BASE + 0x2000, a_i32, D.INT32)
    harness.write_tensor(BASE + 0x4000, b_i32, D.INT32)
    spec = AmdGenericSpec(
        OP.ADD,
        (2, 3),
        AmdGenericOperand(BASE, D.INT32, (3, 1)),
        (
            AmdGenericOperand(BASE + 0x2000, D.INT32, (3, 1)),
            AmdGenericOperand(BASE + 0x4000, D.INT32, (0, 1)),
        ),
        scalars=(2.0, 0.0),
    )
    harness.execute(spec)
    got_i32 = harness.read_tensor(BASE, (2, 3), D.INT32)
    want_i32 = (a_i32.to(torch.int64) + 2 * b_i32.to(torch.int64)).to(torch.int32)
    assert torch.equal(got_i32, want_i32)

    a_u8 = torch.tensor([[250, 10], [0, 200]], dtype=torch.uint8)
    b_u8 = torch.tensor([[10, 20]], dtype=torch.uint8)
    harness.write_tensor(BASE + 0x6000, a_u8, D.UINT8)
    harness.write_tensor(BASE + 0x8000, b_u8, D.UINT8)
    spec_u8 = AmdGenericSpec(
        OP.SUB,
        (2, 2),
        AmdGenericOperand(BASE + 0x1000, D.UINT8, (2, 1)),
        (
            AmdGenericOperand(BASE + 0x6000, D.UINT8, (2, 1)),
            AmdGenericOperand(BASE + 0x8000, D.UINT8, (0, 1)),
        ),
    )
    harness.execute(spec_u8)
    got_u8 = harness.read_tensor(BASE + 0x1000, (2, 2), D.UINT8)
    want_u8 = (a_u8.to(torch.int64) - b_u8.to(torch.int64)).to(torch.uint8)
    assert torch.equal(got_u8, want_u8)


def test_mixed_dtype_bitwise_and_shifts_match_torch_out_semantics() -> None:
    b = torch.tensor([True, False, True], dtype=torch.bool)
    out_i64 = (~b).to(torch.int64)
    assert torch.equal(_run_unary(OP.BITWISE_NOT, b, D.BOOL, out_dtype=D.INT64), out_i64)

    harness = _HostAluHarness()
    x_i32 = torch.tensor([2, 2, 0], dtype=torch.int32)
    y_i32 = torch.tensor([1, 3, 1], dtype=torch.int32)
    harness.write_tensor(BASE + 0x2000, x_i32, D.INT32)
    harness.write_tensor(BASE + 0x4000, y_i32, D.INT32)
    harness.execute(
        AmdGenericSpec(
            OP.BITWISE_AND,
            (3,),
            AmdGenericOperand(BASE, D.BOOL, (1,)),
            (
                AmdGenericOperand(BASE + 0x2000, D.INT32, (1,)),
                AmdGenericOperand(BASE + 0x4000, D.INT32, (1,)),
            ),
        )
    )
    assert harness.read_tensor(BASE, (3,), D.BOOL).tolist() == [False, True, False]

    u1 = torch.tensor([1, 255, 255], dtype=torch.uint8)
    u2 = torch.tensor([1, 1, 8], dtype=torch.uint8)
    harness.write_tensor(BASE + 0x2000, u1, D.UINT8)
    harness.write_tensor(BASE + 0x4000, u2, D.UINT8)
    harness.execute(
        AmdGenericSpec(
            OP.BITWISE_LEFT_SHIFT,
            (3,),
            AmdGenericOperand(BASE, D.INT32, (1,)),
            (
                AmdGenericOperand(BASE + 0x2000, D.UINT8, (1,)),
                AmdGenericOperand(BASE + 0x4000, D.UINT8, (1,)),
            ),
        )
    )
    want_l = torch.empty(3, dtype=torch.int32)
    torch.bitwise_left_shift(u1, u2, out=want_l)
    assert torch.equal(harness.read_tensor(BASE, (3,), D.INT32), want_l)

    s1 = torch.tensor([-1, -256, 255], dtype=torch.int32)
    s2 = torch.tensor([1, 8, 8], dtype=torch.int32)
    harness.write_tensor(BASE + 0x2000, s1, D.INT32)
    harness.write_tensor(BASE + 0x4000, s2, D.INT32)
    harness.execute(
        AmdGenericSpec(
            OP.BITWISE_RIGHT_SHIFT,
            (3,),
            AmdGenericOperand(BASE, D.UINT8, (1,)),
            (
                AmdGenericOperand(BASE + 0x2000, D.INT32, (1,)),
                AmdGenericOperand(BASE + 0x4000, D.INT32, (1,)),
            ),
        )
    )
    want_r = torch.empty(3, dtype=torch.uint8)
    torch.bitwise_right_shift(s1, s2, out=want_r)
    assert torch.equal(harness.read_tensor(BASE, (3,), D.UINT8), want_r)


def test_div_trunc_and_div_floor_float_and_int() -> None:
    fx = torch.tensor([-7.5, 7.5, -7.5, 7.5, -0.0, 1.0, float("nan")], dtype=torch.float32)
    fy = torch.tensor([2.5, -2.5, -2.5, 2.0, 2.0, 0.0, 2.0], dtype=torch.float32)
    _assert_f32_bits_equal(
        _run_binary(OP.DIV_TRUNC, fx, fy, D.FP32), torch.div(fx, fy, rounding_mode="trunc")
    )
    _assert_f32_bits_equal(
        _run_binary(OP.DIV_FLOOR, fx, fy, D.FP32), torch.div(fx, fy, rounding_mode="floor")
    )

    for dtype in (D.INT64, D.INT32, D.UINT8):
        th_dt = _TORCH_DTYPES[dtype]
        raw_x = [0, 7, 255] if dtype is D.UINT8 else [-7, 7, -7, 0]
        raw_y = [1, 2, 10] if dtype is D.UINT8 else [2, -2, -2, 3]
        ix = torch.tensor(raw_x, dtype=th_dt)
        iy = torch.tensor(raw_y, dtype=th_dt)
        assert torch.equal(
            _run_binary(OP.DIV_TRUNC, ix, iy, dtype), torch.div(ix, iy, rounding_mode="trunc")
        )
        assert torch.equal(
            _run_binary(OP.DIV_FLOOR, ix, iy, dtype), torch.div(ix, iy, rounding_mode="floor")
        )

    ub_x = torch.tensor([_INT64_MIN, -7, 7], dtype=torch.int64)
    ub_y = torch.tensor([-1, 0, 0], dtype=torch.int64)
    assert _run_binary(OP.DIV_TRUNC, ub_x, ub_y, D.INT64).tolist() == [_INT64_MIN, 0, 0]
    assert _run_binary(OP.DIV_FLOOR, ub_x, ub_y, D.INT64).tolist() == [_INT64_MIN, 0, 0]
