import math
import struct
from dataclasses import replace

import pytest

from chestnut_runtime.amd_generic import AmdGenericOperand
from chestnut_runtime.amd_reduce import (
    AMD_REDUCE_KERNARG_SIZE,
    AMD_REDUCE_LDS_BYTES,
    AMD_REDUCE_LOCAL_THREADS,
    AmdReduceOperation,
    AmdReduceSpec,
    coalesce_reduce_spec,
    recommend_reduce_splits,
    reduce_compute_dtype,
    reduce_kernargs,
    reduce_kernel,
    reduce_launch,
    reduce_signature,
    validate_reduce_spec,
)
from chestnut_runtime.amd_vector import AmdElementwiseDType
from tests.fakes.generic_reference import GenericReference

_VA_OUT = 0x7000_0000_0000
_VA_AUX = 0x7000_0100_0000
_VA_IN0 = 0x7000_0200_0000
_VA_IN1 = 0x7000_0300_0000


def test_recommend_reduce_splits_nonempty_and_bounded() -> None:
    assert recommend_reduce_splits(1, 1024) == 1
    assert recommend_reduce_splits(1, 4096) == 1
    assert recommend_reduce_splits(64, 262_144) == 1
    assert recommend_reduce_splits(384, 16_384) == 1

    for out_elems, extent in (
        (1, 4097),
        (1, 262_144),
        (1, 393_216),
        (1, 589_824),
        (1, 1_048_576),
        (8, 16_384),
        (17, 100_003),
    ):
        splits = recommend_reduce_splits(out_elems, extent)
        assert 2 <= splits <= 256
        chunk = (extent + splits - 1) // splits
        assert (splits - 1) * chunk < extent <= splits * chunk


def test_validate_reduce_spec_rejects_invalid_configs() -> None:
    op_out = AmdGenericOperand(_VA_OUT, AmdElementwiseDType.FP32, (1,))
    op_in = AmdGenericOperand(_VA_IN0, AmdElementwiseDType.FP32, (4,))
    good = AmdReduceSpec(AmdReduceOperation.SUM, (4,), op_out, op_in, extent=4, stride=1)
    spans = validate_reduce_spec(good)
    assert spans == ((_VA_OUT, 16), (_VA_IN0, 64))

    overlap = replace(good, source=AmdGenericOperand(_VA_OUT, AmdElementwiseDType.FP32, (4,)))
    with pytest.raises(ValueError, match="overlap"):
        validate_reduce_spec(overlap)

    for bad_op in (AmdReduceOperation.AMAX, AmdReduceOperation.AMIN, AmdReduceOperation.ARGMAX):
        out_dt = (
            AmdElementwiseDType.INT64
            if bad_op is AmdReduceOperation.ARGMAX
            else AmdElementwiseDType.FP32
        )
        bad = replace(
            good,
            operation=bad_op,
            output=AmdGenericOperand(_VA_OUT, out_dt, (1,)),
            extent=0,
        )
        with pytest.raises(ValueError, match="nonempty"):
            validate_reduce_spec(bad)

    zero_stride = replace(good, output=AmdGenericOperand(_VA_OUT, AmdElementwiseDType.FP32, (0,)))
    with pytest.raises(ValueError, match="zero stride"):
        validate_reduce_spec(zero_stride)

    arg_partial = AmdReduceSpec(
        AmdReduceOperation.ARGMAX_PARTIAL,
        (),
        AmdGenericOperand(_VA_OUT, AmdElementwiseDType.FP32, ()),
        AmdGenericOperand(_VA_IN0, AmdElementwiseDType.FP32, ()),
        extent=100,
        stride=1,
        splits=4,
        out_aux_va=0,
    )
    with pytest.raises(ValueError, match="out_aux_va"):
        validate_reduce_spec(arg_partial)

    bad_combine = AmdReduceSpec(
        AmdReduceOperation.SUM_COMBINE,
        (),
        AmdGenericOperand(_VA_OUT, AmdElementwiseDType.FP32, ()),
        AmdGenericOperand(_VA_IN0, AmdElementwiseDType.BF16, ()),
        extent=4,
        stride=2,
        splits=1,
    )
    with pytest.raises(ValueError, match="SUM_COMBINE"):
        validate_reduce_spec(bad_combine)


def test_coalesce_reduce_spec_merges_contiguous_outer_dims() -> None:
    spec = AmdReduceSpec(
        AmdReduceOperation.SUM,
        (2, 1, 4, 8),
        AmdGenericOperand(_VA_OUT, AmdElementwiseDType.FP32, (32, 32, 8, 1)),
        AmdGenericOperand(_VA_IN0, AmdElementwiseDType.FP32, (128, 128, 32, 4)),
        extent=4,
        stride=1,
    )
    merged = coalesce_reduce_spec(spec)
    assert merged.sizes == (64,)
    assert merged.output.strides == (1,)
    assert merged.source.strides == (4,)


@pytest.mark.parametrize(
    ("out_dt", "in_dt", "expected_compute"),
    [
        (AmdElementwiseDType.FP32, AmdElementwiseDType.FP32, AmdElementwiseDType.FP32),
        (AmdElementwiseDType.BF16, AmdElementwiseDType.BF16, AmdElementwiseDType.FP32),
        (AmdElementwiseDType.FP16, AmdElementwiseDType.FP16, AmdElementwiseDType.FP32),
        (AmdElementwiseDType.INT64, AmdElementwiseDType.FP32, AmdElementwiseDType.FP32),
        (AmdElementwiseDType.INT64, AmdElementwiseDType.INT64, AmdElementwiseDType.INT64),
        (AmdElementwiseDType.BOOL, AmdElementwiseDType.BOOL, AmdElementwiseDType.INT64),
    ],
)
def test_reduce_kernel_compiles_for_all_dtype_signatures(
    out_dt: AmdElementwiseDType,
    in_dt: AmdElementwiseDType,
    expected_compute: AmdElementwiseDType,
) -> None:
    op = (
        AmdReduceOperation.ARGMAX
        if out_dt is AmdElementwiseDType.INT64 and in_dt is AmdElementwiseDType.FP32
        else AmdReduceOperation.SUM
    )
    spec = AmdReduceSpec(
        op,
        (4,),
        AmdGenericOperand(_VA_OUT, out_dt, (1,)),
        AmdGenericOperand(_VA_IN0, in_dt, (8,)),
        extent=8,
        stride=1,
    )
    assert reduce_compute_dtype(spec) is expected_compute
    kernel = reduce_kernel(reduce_signature(spec))
    assert kernel.group_segment_size <= AMD_REDUCE_LDS_BYTES
    assert kernel.kernarg_segment_size >= AMD_REDUCE_KERNARG_SIZE
    assert kernel.private_segment_size == 0
    packed = reduce_kernargs(kernel, spec)
    assert len(packed) == kernel.kernarg_segment_size
    assert reduce_launch(spec) == (4 * AMD_REDUCE_LOCAL_THREADS, AMD_REDUCE_LOCAL_THREADS)


def test_generic_reference_two_stage_sum_and_argmax_semantics() -> None:
    mem: dict[int, bytearray] = {
        _VA_OUT: bytearray(4096),
        _VA_AUX: bytearray(4096),
        _VA_IN0: bytearray(4096),
        _VA_IN1: bytearray(4096),
    }

    def load(va: int, nbytes: int) -> bytes:
        for base, buf in mem.items():
            if base <= va < base + len(buf):
                off = va - base
                return bytes(buf[off : off + nbytes])
        raise KeyError(va)

    def store(va: int, data: bytes) -> None:
        for base, buf in mem.items():
            if base <= va < base + len(buf):
                off = va - base
                buf[off : off + len(data)] = data
                return
        raise KeyError(va)

    ref = GenericReference(load, store)

    values = [1e6, 0.25, -1e6, 0.75, 1.5, -0.5, 2.0, 3.0]
    store(_VA_IN0, struct.pack(f"<{len(values)}f", *values))
    ref.run_reduce(
        int(AmdReduceOperation.SUM_PARTIAL),
        (),
        (_VA_AUX, AmdElementwiseDType.FP32, ()),
        (_VA_IN0, AmdElementwiseDType.FP32, ()),
        len(values),
        1,
        splits=2,
    )
    ref.run_reduce(
        int(AmdReduceOperation.SUM_COMBINE),
        (),
        (_VA_OUT, AmdElementwiseDType.FP32, ()),
        (_VA_AUX, AmdElementwiseDType.FP32, ()),
        2,
        2,
    )
    assert struct.unpack("<f", load(_VA_OUT, 4))[0] == pytest.approx(sum(values), rel=1e-6)

    nan_vals = [1.0, 5.0, math.nan, 10.0, math.nan, 5.0]
    store(_VA_IN0, struct.pack(f"<{len(nan_vals)}f", *nan_vals))
    ref.run_reduce(
        int(AmdReduceOperation.ARGMAX_PARTIAL),
        (),
        (_VA_AUX, AmdElementwiseDType.FP32, ()),
        (_VA_IN0, AmdElementwiseDType.FP32, ()),
        len(nan_vals),
        1,
        splits=2,
        out_aux_va=_VA_IN1,
    )
    ref.run_reduce(
        int(AmdReduceOperation.ARGMAX_COMBINE),
        (),
        (_VA_OUT, AmdElementwiseDType.INT64, ()),
        (_VA_AUX, AmdElementwiseDType.FP32, ()),
        2,
        1,
        in1_va=_VA_IN1,
    )
    assert struct.unpack("<q", load(_VA_OUT, 8))[0] == 2
