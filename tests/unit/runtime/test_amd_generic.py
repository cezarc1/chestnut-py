import math
import struct
from dataclasses import dataclass, replace

import pytest
import torch

from chestnut_runtime import AmdElementwiseDType, AmdGenericOperand, AmdGenericOperation
from chestnut_runtime.amd_generic import (
    _GENERIC_SOURCE,
    AMD_GENERIC_KERNARG_SIZE,
    AMD_GENERIC_MAX_RANK,
    AmdGenericSpec,
    _Signature,
    coalesce_generic_spec,
    generic_compute_dtype,
    generic_global_threads,
    generic_kernargs,
    generic_signature,
    validate_generic_spec,
)
from chestnut_runtime.amd_vm import VIRTUAL_ADDRESS_BASE
from tests.fakes.generic_reference import GenericReference

FP32 = AmdElementwiseDType.FP32
INT64 = AmdElementwiseDType.INT64
BOOL = AmdElementwiseDType.BOOL
OP = AmdGenericOperation
BASE = VIRTUAL_ADDRESS_BASE


def _operand(
    va: int, strides: tuple[int, ...], dtype: AmdElementwiseDType = FP32
) -> AmdGenericOperand:
    return AmdGenericOperand(va, dtype, strides)


def _add(
    *, out_strides: tuple[int, ...] = (4, 1), b_strides: tuple[int, ...] = (0, 1)
) -> AmdGenericSpec:
    return AmdGenericSpec(
        OP.ADD,
        (3, 4),
        _operand(BASE, out_strides),
        (_operand(BASE + 0x1000, (4, 1)), _operand(BASE + 0x2000, b_strides)),
    )


def test_broadcast_add_reports_each_operand_span() -> None:
    assert validate_generic_spec(_add()) == (
        (BASE, 48),
        (BASE + 0x1000, 48),
        (BASE + 0x2000, 16),
    )


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (replace(_add(), sizes=(3, 0)), "positive u32"),
        (replace(_add(), sizes=(1,) * (AMD_GENERIC_MAX_RANK + 1)), "rank <="),
        (_add(out_strides=(0, 1)), "overlap itself"),
        (_add(b_strides=(-1, 1)), "nonnegative u32 strides"),
        (_add(b_strides=(1,)), "needs 2 nonnegative"),
        (replace(_add(), inputs=(None, None)), "input 0 must be a tensor"),
        (replace(_add(), inputs=(_operand(BASE + 0x1000, (4, 1)),)), "takes 2 inputs"),
        (replace(_add(), extras=(0, 0, 0, 5)), "selected dimension"),
        (
            AmdGenericSpec(
                OP.EXP, (4,), _operand(BASE, (1,), INT64), (_operand(BASE + 64, (1,), INT64),)
            ),
            "requires a floating",
        ),
        (
            AmdGenericSpec(
                OP.WHERE,
                (4,),
                _operand(BASE, (1,)),
                (_operand(BASE + 64, (1,)), _operand(BASE + 128, (1,)), _operand(BASE + 192, (1,))),
            ),
            "condition must be BOOL",
        ),
        (
            AmdGenericSpec(
                OP.GATHER,
                (4,),
                _operand(BASE, (1,)),
                (_operand(BASE + 64, (0,)), _operand(BASE + 128, (1,))),
            ),
            "indices must be INT64",
        ),
        (
            AmdGenericSpec(OP.AMAX, (), _operand(BASE, ()), (_operand(BASE + 64, ()),)),
            "nonempty source",
        ),
        (
            AmdGenericSpec(
                OP.ARGMAX, (), _operand(BASE, ()), (_operand(BASE + 64, ()),), extras=(4, 1, 0, -1)
            ),
            "writes INT64",
        ),
        (
            AmdGenericSpec(
                OP.SCATTER_VALUE,
                (2, 3),
                _operand(BASE, (3, 1)),
                (_operand(BASE + 64, (3, 1)), _operand(BASE + 128, (1, 0), INT64)),
                extras=(1, 1, 0, -1),
            ),
            "selected output dimension",
        ),
    ],
)
def test_invalid_specs_raise_before_dispatch(spec: AmdGenericSpec, message: str) -> None:
    with pytest.raises((ValueError, TypeError), match=message):
        validate_generic_spec(spec)


def test_out_of_aperture_operand_is_rejected() -> None:
    spec = replace(_add(), output=_operand(0x1000, (4, 1)))
    with pytest.raises(ValueError, match="gfx1200 virtual address"):
        validate_generic_spec(spec)


def test_overlap_allows_only_exact_in_place_reuse() -> None:
    spec = _add()
    in_place_b = replace(spec, inputs=(spec.inputs[0], _operand(BASE, (4, 1))))
    validate_generic_spec(in_place_b)
    shifted = replace(spec, inputs=(_operand(BASE + 4, (4, 1)), spec.inputs[1]))
    with pytest.raises(ValueError, match="overlaps input 0"):
        validate_generic_spec(shifted)
    retyped = replace(spec, output=_operand(BASE + 0x1000, (4, 1), AmdElementwiseDType.FP16))
    with pytest.raises(ValueError, match="overlaps input 0"):
        validate_generic_spec(retyped)
    reduction = AmdGenericSpec(
        OP.SUM, (4,), _operand(BASE, (1,)), (_operand(BASE, (1,)),), extras=(3, 4, 0, -1)
    )
    with pytest.raises(ValueError, match="overlaps input 0"):
        validate_generic_spec(reduction)


def test_reduction_dot_gather_and_scatter_spans_include_their_loops() -> None:
    total = AmdGenericSpec(
        OP.SUM, (2,), _operand(BASE, (1,)), (_operand(BASE + 64, (5,)),), extras=(5, 1, 0, -1)
    )
    assert validate_generic_spec(total)[1] == (BASE + 64, 40)
    dot = AmdGenericSpec(
        OP.DOT,
        (2, 3),
        _operand(BASE, (3, 1)),
        (_operand(BASE + 64, (4, 0)), _operand(BASE + 256, (0, 1))),
        extras=(4, 1, 3, -1),
    )
    assert validate_generic_spec(dot)[1:] == ((BASE + 64, 32), (BASE + 256, 48))
    gather = AmdGenericSpec(
        OP.GATHER,
        (3,),
        _operand(BASE, (1,)),
        (_operand(BASE + 64, (0,)), _operand(BASE + 128, (1,), INT64)),
        extras=(2, 7, 0, -1),
    )
    assert validate_generic_spec(gather)[1] == (BASE + 64, 4 * 13)
    scatter = AmdGenericSpec(
        OP.SCATTER_VALUE,
        (2, 3),
        _operand(BASE, (3, 1)),
        (_operand(BASE + 64, (3, 1)), _operand(BASE + 128, (2, 0), INT64)),
        extras=(2, 1, 0, 1),
    )
    assert validate_generic_spec(scatter)[2] == (BASE + 128, 8 * 4)


def test_coalescing_merges_contiguous_dims_and_drops_unit_dims() -> None:
    contiguous = AmdGenericSpec(
        OP.COPY,
        (2, 1, 3, 4),
        _operand(BASE, (12, 12, 4, 1)),
        (_operand(BASE + 256, (12, 7, 4, 1)),),
    )
    merged = coalesce_generic_spec(contiguous)
    assert merged.sizes == (24,)
    merged_input = merged.inputs[0]
    assert merged_input is not None
    assert merged.output.strides == merged_input.strides == (1,)
    broadcast = coalesce_generic_spec(_add())
    assert broadcast.sizes == (3, 4)
    scatter = AmdGenericSpec(
        OP.SCATTER_VALUE,
        (2, 1, 3),
        _operand(BASE, (3, 3, 1)),
        (_operand(BASE + 64, (3, 3, 1)), _operand(BASE + 128, (1, 1, 0), INT64)),
        extras=(1, 1, 0, 2),
    )
    assert coalesce_generic_spec(scatter) is scatter


def test_compute_dtype_and_signature_ignore_index_and_condition_operands() -> None:
    compare = AmdGenericSpec(
        OP.LT, (4,), _operand(BASE, (1,), BOOL), (_operand(BASE + 64, (1,), INT64), None)
    )
    assert generic_compute_dtype(compare) is INT64
    where = AmdGenericSpec(
        OP.WHERE,
        (4,),
        _operand(BASE, (1,), INT64),
        (
            _operand(BASE + 64, (1,), BOOL),
            _operand(BASE + 128, (1,), INT64),
            _operand(BASE + 192, (1,), INT64),
        ),
    )
    assert generic_compute_dtype(where) is INT64
    gather = AmdGenericSpec(
        OP.GATHER,
        (3,),
        _operand(BASE, (1,)),
        (_operand(BASE + 64, (0,)), _operand(BASE + 128, (1,), INT64)),
        extras=(1, 4, 0, -1),
    )
    assert generic_signature(gather) == _Signature(FP32, FP32, INT64, FP32, FP32)
    fill = AmdGenericSpec(OP.FILL, (4,), _operand(BASE, (1,), BOOL))
    assert generic_signature(fill) == _Signature(BOOL, BOOL, BOOL, BOOL, INT64)


@dataclass(frozen=True)
class _Kernel:
    kernarg_segment_size: int


def test_kernargs_pack_the_kernel_struct_layout() -> None:
    spec = AmdGenericSpec(
        OP.ADD,
        (3, 4),
        _operand(BASE, (4, 1)),
        (_operand(BASE + 0x1000, (4, 1)), None),
        scalars=(-0.5, 2.0),
        extras=(7, 8, 9, -1),
    )
    packed = generic_kernargs(_Kernel(AMD_GENERIC_KERNARG_SIZE + 64), spec)  # ty: ignore[invalid-argument-type]
    assert len(packed) == AMD_GENERIC_KERNARG_SIZE + 64
    assert AMD_GENERIC_KERNARG_SIZE == 200
    out, in0, in1, in2, s0_bits, s1_bits, e0, e1, e2, e3 = struct.unpack_from("<QQQQQQIIIi", packed)
    assert (out, in0, in1, in2) == (BASE, BASE + 0x1000, 0, 0)
    expected_s0 = struct.unpack("<I", struct.pack("<f", -0.5))[0]
    expected_s1 = struct.unpack("<I", struct.pack("<f", 2.0))[0]
    assert (s0_bits, s1_bits, e0, e1, e2, e3) == (expected_s0, expected_s1, 7, 8, 9, -1)
    n, rank, opcode, reserved = struct.unpack_from("<IIII", packed, 64)
    assert (n, rank, opcode, reserved) == (12, 2, int(OP.ADD), 0)
    assert struct.unpack_from("<6I", packed, 80) == (3, 4, 1, 1, 1, 1)
    strides = struct.unpack_from("<24I", packed, 104)
    assert strides[0:6] == (4, 1, 0, 0, 0, 0)
    assert strides[6:12] == (4, 1, 0, 0, 0, 0)
    assert strides[12:] == (0,) * 12
    assert packed[AMD_GENERIC_KERNARG_SIZE:] == b"\0" * 64
    with pytest.raises(ValueError, match="kernarg segment"):
        generic_kernargs(_Kernel(64), spec)  # ty: ignore[invalid-argument-type]
    assert generic_global_threads(spec) == 64


def test_kernel_source_opcodes_match_the_enum() -> None:
    for operation in AmdGenericOperation:
        assert _GENERIC_SOURCE.count(f"case {int(operation)}:") == 1, operation


def _rank(
    *, extras: tuple[int, int, int, int] = (4, 1, 0, 1), out: AmdGenericOperand | None = None
) -> AmdGenericSpec:
    return AmdGenericSpec(
        OP.RANK,
        (3, 4),
        out or _operand(BASE, (4, 1), INT64),
        (_operand(BASE + 0x1000, (4, 1)),),
        (1.0, 0.0),
        extras,
    )


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (_rank(out=_operand(BASE, (4, 1))), "writes INT64"),
        (_rank(extras=(4, 1, 0, -1)), "selected output dimension"),
        (_rank(extras=(5, 1, 0, 1)), "extent and stride must match"),
        (_rank(extras=(4, 4, 0, 1)), "extent and stride must match"),
        (
            replace(
                _rank(out=_operand(BASE + 0x1000, (4, 1), INT64)),
                inputs=(_operand(BASE + 0x1000, (4, 1), INT64),),
            ),
            "overlaps input 0",
        ),
    ],
)
def test_rank_specs_are_validated(spec: AmdGenericSpec, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_generic_spec(spec)


def test_rank_reads_one_row_per_thread_and_never_coalesces() -> None:
    spec = _rank()
    assert validate_generic_spec(spec) == ((BASE, 96), (BASE + 0x1000, 48))
    assert coalesce_generic_spec(spec) == spec


def test_bf16_enum_and_compute_dtype() -> None:
    bf16 = AmdElementwiseDType.BF16
    assert bf16.value == "bfloat16"
    assert bf16.element_size == AmdElementwiseDType.FP16.element_size
    assert bf16.source_type == "__bf16"
    spec = AmdGenericSpec(
        OP.COPY, (4,), _operand(BASE + 0x1000, (1,), INT64), (_operand(BASE, (1,), bf16),)
    )
    assert generic_compute_dtype(spec) is FP32
    assert generic_compute_dtype(replace(spec, output=_operand(BASE, (1,), bf16))) is FP32


def test_reference_bf16_rounding_matches_torch() -> None:
    memory = bytearray(16)

    def load(address: int, size: int) -> bytes:
        return bytes(memory[address - BASE : address - BASE + size])

    def store(address: int, data: bytes) -> None:
        memory[address - BASE : address - BASE + len(data)] = data

    reference = GenericReference(load, store)
    operand = _operand(BASE, (1,), AmdElementwiseDType.BF16)
    values = [0.0, -0.0, 1.0, 1.00390625, 1.01171875, 3.4e38, 3.39e38, math.inf, math.nan, 1e-40]
    for value in values:
        reference._write(operand, 0, value)
        got = reference._read(operand, 0)
        want = float(torch.tensor(value, dtype=torch.float32).to(torch.bfloat16).float())
        if math.isnan(want):
            assert math.isnan(got)
        else:
            assert struct.pack("<f", got) == struct.pack("<f", want), value


def test_int64_scalars_beyond_2_pow_53_and_float_overflow_encoding() -> None:
    i64_min = -(1 << 63)
    i64_max = (1 << 63) - 1
    high_pos = (1 << 53) + 1
    high_neg = -(1 << 53) - 7

    for s0, s1 in ((high_pos, high_neg), (i64_max, i64_min)):
        spec = AmdGenericSpec(
            OP.ADD,
            (4,),
            _operand(BASE, (1,), INT64),
            (_operand(BASE + 64, (1,), INT64), None),
            scalars=(s0, s1),
        )
        validate_generic_spec(spec)
        packed = generic_kernargs(_Kernel(AMD_GENERIC_KERNARG_SIZE), spec)  # ty: ignore[invalid-argument-type]
        _, _, _, _, s0_bits, s1_bits = struct.unpack_from("<6Q", packed)
        assert s0_bits == (s0 & 0xFFFF_FFFF_FFFF_FFFF)
        assert s1_bits == (s1 & 0xFFFF_FFFF_FFFF_FFFF)

    for bad_scalar in (i64_max + 1, i64_min - 1):
        bad_spec = AmdGenericSpec(
            OP.FILL, (1,), _operand(BASE, (1,), INT64), (), scalars=(bad_scalar, 0)
        )
        with pytest.raises(ValueError, match="out of range"):
            validate_generic_spec(bad_spec)

    bool_spec = AmdGenericSpec(OP.FILL, (1,), _operand(BASE, (1,), INT64), (), scalars=(True, 0))
    with pytest.raises(TypeError, match="two numbers"):
        validate_generic_spec(bool_spec)

    huge_fp_spec = AmdGenericSpec(
        OP.FILL, (1,), _operand(BASE, (1,), FP32), (), scalars=(1e300, -1e300)
    )
    packed_fp = generic_kernargs(_Kernel(AMD_GENERIC_KERNARG_SIZE), huge_fp_spec)  # ty: ignore[invalid-argument-type]
    _, _, _, _, inf_pos_bits, inf_neg_bits = struct.unpack_from("<6Q", packed_fp)
    assert inf_pos_bits == struct.unpack("<I", struct.pack("<f", math.inf))[0]
    assert inf_neg_bits == struct.unpack("<I", struct.pack("<f", -math.inf))[0]

    dropout_mask_spec = AmdGenericSpec(
        OP.DROPOUT_MASK, (4,), _operand(BASE, (1,), BOOL), (), scalars=(0.25, 0.0)
    )
    packed_dm = generic_kernargs(_Kernel(AMD_GENERIC_KERNARG_SIZE), dropout_mask_spec)  # ty: ignore[invalid-argument-type]
    _, _, _, _, p_bits, _ = struct.unpack_from("<6Q", packed_dm)
    assert p_bits == struct.unpack("<I", struct.pack("<f", 0.25))[0]


def test_reference_int64_large_scalars_and_float_to_uint8_match_torch() -> None:
    memory = bytearray(512)

    def load(address: int, size: int) -> bytes:
        return bytes(memory[address - BASE : address - BASE + size])

    def store(address: int, data: bytes) -> None:
        memory[address - BASE : address - BASE + len(data)] = data

    ref = GenericReference(load, store)
    i64_min = -(1 << 63)
    i64_max = (1 << 63) - 1
    vals = [(1 << 53) + 1, -(1 << 53) - 7, i64_max, i64_min]

    for v in vals:
        ref.run(int(OP.FILL), (1,), (BASE, INT64, (1,)), (), scalars=(v, 0))
        assert struct.unpack("<q", load(BASE, 8))[0] == v

    store(BASE + 64, struct.pack("<4q", *vals))
    ref.run(
        int(OP.ADD),
        (4,),
        (BASE, INT64, (1,)),
        ((BASE + 64, INT64, (1,)), None),
        scalars=(1, 2),
    )
    got_add = struct.unpack("<4q", load(BASE, 32))
    want_add = tuple(int(x) for x in (torch.tensor(vals, dtype=torch.int64) + 2).tolist())
    assert got_add == want_add

    ref.run(
        int(OP.EQ),
        (4,),
        (BASE + 128, BOOL, (1,)),
        ((BASE + 64, INT64, (1,)), None),
        scalars=(1, (1 << 53) + 1),
    )
    assert list(load(BASE + 128, 4)) == [1, 0, 0, 0]

    ref.run(
        int(OP.ARANGE),
        (3,),
        (BASE + 192, INT64, (1,)),
        (),
        scalars=((1 << 53) + 1, 2),
    )
    assert struct.unpack("<3q", load(BASE + 192, 24)) == (
        (1 << 53) + 1,
        (1 << 53) + 3,
        (1 << 53) + 5,
    )

    f_vals = [-math.inf, -1e20, -300.0, 0.0, 255.0, 300.0, 1e20, math.inf, math.nan]
    store(BASE + 256, struct.pack(f"<{len(f_vals)}f", *f_vals))
    ref.run(
        int(OP.COPY),
        (len(f_vals),),
        (BASE + 384, AmdElementwiseDType.UINT8, (1,)),
        ((BASE + 256, FP32, (1,)),),
    )
    got_u8 = list(load(BASE + 384, len(f_vals)))
    want_u8 = torch.tensor(f_vals, dtype=torch.float32).to(torch.uint8).tolist()
    assert got_u8 == want_u8
