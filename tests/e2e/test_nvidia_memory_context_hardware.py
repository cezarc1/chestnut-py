r"""``NvMemoryContext`` on the RTX 4090: what nanoGPT calls, against the fake card's references.

One boot. Every case makes the same call on ``NvMemoryContext`` (the card) and on
``tests/fakes/memory_context.py``'s ``FakeMemoryContext`` (float64 references per generic
opcode and reduction, PyTorch's CPU matmul), with the same buffers filled with the same bytes,
outputs included, and compares the whole output buffer. The shapes, strides, dtypes, scalars and
extras are those of one nanoGPT training step on the fake card (``.superpowers/nanogpt-4090/
trace/REPORT.md``, step 3): the first call of each generic opcode and dtype signature (all 30
opcodes, all 11 signatures), the elementwise ADD (alpha 1 and -1, and in place) and MUL calls,
every distinct reduce shape (with AMIN beside AMAX, and the split SUM as its PARTIAL and COMBINE
pair) and every distinct FP32 matmul shape (one with a bias added). One generic case is rank 4
and does not coalesce. Inputs are random and inexact, so a wrong offset, stride, tile or
opcode reads or computes other values and errs far beyond the tolerance. An ulp or two of
difference (rounding order, a fused multiply-add, CUDA's own exp or erf) stays inside it and
shows only in the largest error printed; with alpha 1 or -1 a fused multiply-add cannot change
an elementwise result at all.

Tolerances, as the AMD hardware tests hold the same families: generic and elementwise FP32
outputs rtol 1e-4, atol 1e-5 (``tests/e2e/hardware/test_decomposed_ops.py``, pointwise ops),
BOOL and INT64 outputs exact; reduce rtol 1e-6, atol 1e-6
(``tests/e2e/hardware/test_parallel_reductions.py``); FP32 matmul rtol 1e-5, atol 1e-6
(``tests/e2e/hardware/test_pytorch_device.py``, ``torch.mm``). Each case prints its name and
how many values are outside the tolerance; every case runs before the final assert.

Then the pool: 1,214 allocations in the step's size histogram (28 sizes, 1 byte to 1.57 MB),
in a fixed shuffled order, each freed 40 allocations later, twice; the second pass is timed and
must map nothing new. Skipped with no dock, or with another card in it (refused untouched).
Needs the compiler image or the 16 kernels cached. Run alone:

    CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware -s \
        tests/e2e/test_nvidia_memory_context_hardware.py
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from chestnut_pci.usb import discover_usb_devices
from chestnut_runtime import amd_generic, amd_matmul, amd_reduce, amd_vector
from chestnut_runtime.amd_generic import AmdGenericOperand, AmdGenericOperation, AmdGenericSpec
from chestnut_runtime.amd_matmul import AmdFp32MatmulSpec, AmdMatmulOperand
from chestnut_runtime.amd_reduce import AmdReduceOperation, AmdReduceSpec
from chestnut_runtime.amd_vector import AmdElementwiseDType, AmdElementwiseOperation
from chestnut_runtime.amd_vm import VIRTUAL_ADDRESS_BASE
from chestnut_runtime.nv_card import NV_PFB_PRI_MMU_WPR2_ADDR_HI
from chestnut_runtime.nv_kernels import NvKernelSource, amd_kernel, compile_kernel
from chestnut_runtime.supported_card import unsupported_card_in
from tests.e2e.nv_hardware import assert_tinygrad_came_from_the_copy, rtx_4090_in_the_dock
from tests.fakes.memory_context import FakeMemoryContext

pytestmark = pytest.mark.hardware

F, I64, B = AmdElementwiseDType.FP32, AmdElementwiseDType.INT64, AmdElementwiseDType.BOOL
_NUMPY = {F: np.float32, I64: np.int64, B: np.uint8}
_INF = float("-inf")
_APART = 1 << 32  # placeholder addresses for sizing a spec's buffers, far enough apart
Operand = tuple[AmdElementwiseDType, tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class Tolerance:
    rtol: float
    atol: float
    where: str


POINTWISE = Tolerance(1e-4, 1e-5, "test_decomposed_ops.py")
REDUCE = Tolerance(1e-6, 1e-6, "test_parallel_reductions.py")
MATMUL = Tolerance(1e-5, 1e-6, "test_pytorch_device.py")


@dataclass(frozen=True, slots=True)
class Case:
    """Buffers (their first contents), the calls to make on them, and which one to compare."""

    name: str
    buffers: tuple[np.ndarray, ...]
    calls: Callable[[Any, tuple[int, ...]], None]  # (context, the buffers' addresses)
    output: int
    tolerance: Tolerance


# -- generic: the first call of each opcode and signature in step 3 ----------------------------
GENERIC: tuple[tuple[str, tuple[int, ...], Operand, tuple[Operand | None, ...], Any, Any], ...] = (
    ("ARANGE", (64,), (I64, (1,)), (), (0, 1), (0, 0, 0, -1)),
    ("AMIN", (), (I64, ()), ((I64, ()),), (1, 0), (768, 1, 0, -1)),
    ("AMAX", (), (I64, ()), ((I64, ()),), (1, 0), (768, 1, 0, -1)),
    ("GATHER", (768, 128), (F, (128, 1)), ((F, (0, 1)), (I64, (1, 0))), (1, 0), (128, 65, 0, -1)),
    (
        "ADD",
        (12, 64, 128),
        (F, (8192, 128, 1)),
        ((F, (8192, 128, 1)), (F, (0, 128, 1))),
        (1, 0),
        None,
    ),
    ("DIV", (12, 64, 1), (F, (64, 1, 1)), ((F, (64, 1, 1)), None), (1, 128), None),
    (
        "SUB",
        (12, 64, 128),
        (F, (8192, 128, 1)),
        ((F, (8192, 128, 1)), (F, (64, 1, 0))),
        (1, 0),
        None,
    ),
    (
        "MUL",
        (12, 64, 128),
        (F, (8192, 128, 1)),
        ((F, (8192, 128, 1)), (F, (8192, 128, 1))),
        (1, 0),
        None,
    ),
    ("ADD", (12, 64, 1), (F, (64, 1, 1)), ((F, (64, 1, 1)), None), (1, 1e-05), None),
    ("RSQRT", (12, 64, 1), (F, (64, 1, 1)), ((F, (64, 1, 1)),), (0.0, 0.0), None),
    # rank 4, the input read with its middle dimensions swapped: no two dimensions coalesce
    (
        "MUL",
        (12, 4, 64, 32),
        (F, (8192, 2048, 32, 1)),
        ((F, (24576, 32, 384, 1)), None),
        (1, 0.42044820762685725),
        None,
    ),
    ("FILL", (64, 64), (B, (64, 1)), (), (1.0, 0), None),
    ("SUB", (64, 64), (I64, (64, 1)), ((I64, (0, 1)), (I64, (1, 0))), (1, 0), None),
    ("LE", (64, 64), (B, (64, 1)), ((I64, (64, 1)), None), (1, 0), None),
    ("LOGICAL_AND", (64, 64), (B, (64, 1)), ((B, (64, 1)), (B, (64, 1))), (1, 0), None),
    ("COPY", (64, 64), (B, (64, 1)), ((B, (64, 1)),), (1, 0), None),
    ("FILL", (), (F, ()), (), (_INF, 0), None),
    ("WHERE", (64, 64), (F, (64, 1)), ((B, (64, 1)), (F, (0, 0)), (F, (0, 0))), (1, 0), None),
    (
        "EXP",
        (12, 4, 64, 64),
        (F, (16384, 4096, 64, 1)),
        ((F, (16384, 4096, 64, 1)),),
        (0.0, 0.0),
        None,
    ),
    (
        "DIV",
        (12, 4, 64, 64),
        (F, (16384, 4096, 64, 1)),
        ((F, (16384, 4096, 64, 1)), (F, (256, 64, 1, 0))),
        (1, 0),
        None,
    ),
    (
        "COPY",
        (12, 4, 64, 64),
        (F, (16384, 4096, 64, 1)),
        ((F, (16384, 4096, 64, 1)),),
        (1, 0),
        None,
    ),
    (
        "EQ",
        (12, 4, 64, 64),
        (B, (16384, 4096, 64, 1)),
        ((F, (16384, 4096, 64, 1)), None),
        (1, _INF),
        None,
    ),
    (
        "LOGICAL_NOT",
        (12, 4, 64, 64),
        (B, (16384, 4096, 64, 1)),
        ((B, (16384, 4096, 64, 1)),),
        (0.0, 0.0),
        None,
    ),
    ("NE", (12, 4, 64, 1), (B, (256, 64, 1, 1)), ((I64, (256, 64, 1, 1)), None), (1, 0), None),
    ("ERF", (12, 64, 512), (F, (32768, 512, 1)), ((F, (32768, 512, 1)),), (0.0, 0.0), None),
    ("LOG", (768, 1), (F, (1, 1)), ((F, (1, 1)),), (0.0, 0.0), None),
    ("FILL", (), (I64, ()), (), (0, 0), None),
    ("WHERE", (768,), (I64, (1,)), ((B, (1,)), (I64, (1,)), (I64, (0,))), (1, 0), None),
    ("COPY", (), (F, ()), ((I64, ()),), (1, 0), None),
    (
        "SCATTER_VALUE",
        (768, 65),
        (F, (65, 1)),
        ((F, (65, 1)), (I64, (1, 0))),
        (-1.0, 0),
        (1, 1, 0, 1),
    ),
    ("GE", (64,), (B, (1,)), ((I64, (1,)), None), (1, 0), None),
    ("LT", (64,), (B, (1,)), ((I64, (1,)), None), (1, 64), None),
    ("BITWISE_AND", (64,), (B, (1,)), ((B, (1,)), (B, (1,))), (1, 0), None),
    ("NE", (64,), (B, (1,)), ((I64, (1,)), (I64, (1,))), (1, 0), None),
    ("BITWISE_OR", (64,), (B, (1,)), ((B, (1,)), (B, (1,))), (1, 0), None),
    ("COPY", (64,), (I64, (1,)), ((I64, (1,)),), (1, 0), None),
    (
        "INDEX_PUT",
        (64, 128),
        (F, (128, 1)),
        ((F, (128, 1)), (I64, (0, 0)), (F, (0, 1))),
        (1.0, 0.0),
        (64, 1, 128, 0),
    ),
    ("POW_SCALAR", (65, 128), (F, (128, 1)), ((F, (128, 1)),), (2.0, 0.0), None),
    ("RECIPROCAL", (), (F, ()), ((F, ()),), (0.0, 0.0), None),
    ("NE", (), (B, ()), ((F, ()), (F, ())), (1, 0), None),
    ("LE", (), (B, ()), ((F, ()), None), (1, 1.0), None),
    ("ABS", (), (F, ()), ((F, ()),), (0.0, 0.0), None),
    ("GE", (), (B, ()), ((F, ()), None), (1, 0.5), None),
    ("SUB", (), (F, ()), ((F, ()), None), (1, 1), None),
    ("SQRT", (65, 128), (F, (128, 1)), ((F, (128, 1)),), (0.0, 0.0), None),
)
_POSITIVE = frozenset({"RSQRT", "LOG", "SQRT", "POW_SCALAR", "RECIPROCAL"})
# The rows an index input selects from (the extras' row count, or the selected dimension's size).
_ROWS = {"GATHER": 65, "SCATTER_VALUE": 65, "INDEX_PUT": 64}


def _fill(rng: np.random.Generator, dtype: AmdElementwiseDType, count: int, op: str) -> np.ndarray:
    """Return ``count`` inexact values for ``dtype``: valid indices for an index input."""
    match dtype:
        case AmdElementwiseDType.FP32:
            values = rng.standard_normal(count) * 2
            return (np.abs(values) + 0.1 if op in _POSITIVE else values).astype(np.float32)
        case AmdElementwiseDType.INT64:
            return (
                rng.integers(0, _ROWS[op], count) if op in _ROWS else rng.integers(-50, 50, count)
            )
        case _:
            return rng.integers(0, 2, count).astype(np.uint8)


def _placeholder(row: tuple[Any, ...]) -> AmdGenericSpec:
    """Return a trace row as a spec on addresses far apart, to size its buffers by."""
    op_name, sizes, out, inputs, scalars, extras = row
    return AmdGenericSpec(
        AmdGenericOperation[op_name],
        sizes,
        AmdGenericOperand(VIRTUAL_ADDRESS_BASE, *out),
        tuple(
            None if i is None else AmdGenericOperand(VIRTUAL_ADDRESS_BASE + (s + 1) * _APART, *i)
            for s, i in enumerate(inputs)
        ),
        scalars,
        extras or (0, 0, 0, -1),
    )


def _generic_case(number: int, row: tuple[Any, ...], rng: np.random.Generator) -> Case:
    op_name, sizes, (out_dtype, out_strides), inputs, scalars, _extras = row
    placeholder = _placeholder(row)
    op, extras = placeholder.operation, placeholder.extras
    spans = amd_generic.validate_generic_spec(placeholder)
    dtypes = [out_dtype, *(i[0] for i in inputs if i is not None)]
    buffers = tuple(
        _fill(rng, d, span.size // d.element_size, op_name if at else "")
        for at, (d, span) in enumerate(zip(dtypes, spans, strict=True))
    )
    if number == 10:  # the rank-4 one: say so, and keep it that way
        assert len(amd_generic.coalesce_generic_spec(placeholder).sizes) == 4

    def calls(context: Any, vas: tuple[int, ...]) -> None:  # noqa: ANN401 - either context
        given = iter(vas[1:])
        operands = tuple(None if i is None else (next(given), *i) for i in inputs)
        context.run_amd_generic(
            int(op), sizes, (vas[0], out_dtype, out_strides), operands, scalars, extras
        )

    tolerance = POINTWISE if out_dtype is F else Tolerance(0, 0, "exact")
    return Case(f"generic {op_name} #{number}", buffers, calls, 0, tolerance)


# -- elementwise ------------------------------------------------------------------------------
def _elementwise_case(
    operation: AmdElementwiseOperation,
    count: int,
    alpha: float,
    rng: np.random.Generator,
    *,
    in_place: bool,
) -> Case:
    buffers = tuple(_fill(rng, F, count, "") for _ in range(2 if in_place else 3))

    def calls(context: Any, vas: tuple[int, ...]) -> None:  # noqa: ANN401 - either context
        a, b = vas[0], vas[1]
        context.run_amd_elementwise(operation, a, b, a if in_place else vas[2], count, alpha)

    name = f"elementwise {operation.name} {count} alpha {alpha}{' in place' if in_place else ''}"
    return Case(name, buffers, calls, 0 if in_place else 2, POINTWISE)


# -- reduce -----------------------------------------------------------------------------------
ReduceRow = tuple[str, tuple[int, ...], Operand, Operand, int, int]
REDUCES: tuple[ReduceRow, ...] = (
    ("SUM", (12, 64), (F, (64, 1)), (F, (8192, 128)), 128, 1),
    ("AMAX", (12, 4, 64), (F, (256, 64, 1)), (F, (16384, 4096, 64)), 64, 1),
    ("AMIN", (12, 4, 64), (F, (256, 64, 1)), (F, (16384, 4096, 64)), 64, 1),
    ("SUM", (12, 4, 64), (F, (256, 64, 1)), (F, (16384, 4096, 64)), 64, 1),
    ("SUM", (12, 4, 64), (I64, (256, 64, 1)), (B, (16384, 4096, 64)), 64, 1),
    ("AMAX", (768,), (F, (1,)), (F, (65,)), 65, 1),
    ("SUM", (768,), (F, (1,)), (F, (65,)), 65, 1),
    ("SUM", (), (I64, ()), (B, ()), 768, 1),
    ("SUM", (), (F, ()), (F, ()), 768, 1),
    ("SUM", (128,), (F, (1,)), (F, (1,)), 768, 128),
    ("SUM", (64, 128), (F, (128, 1)), (F, (128, 1)), 12, 8192),
)


def _reduce_spans(row: ReduceRow) -> tuple[int, int]:
    """Return how many elements a reduce row's output and source buffers hold."""
    op, sizes, out, source, extent, stride = row
    spec = AmdReduceSpec(
        AmdReduceOperation[op],
        sizes,
        AmdGenericOperand(VIRTUAL_ADDRESS_BASE, *out),
        AmdGenericOperand(VIRTUAL_ADDRESS_BASE + _APART, *source),
        extent,
        stride,
    )
    (_, out_bytes), (_, in_bytes) = amd_reduce.validate_reduce_spec(spec)
    return out_bytes // out[0].element_size, in_bytes // source[0].element_size


def _reduce_case(number: int, row: ReduceRow, rng: np.random.Generator) -> Case:
    op, sizes, out, source, extent, stride = row
    out_count, in_count = _reduce_spans(row)
    # SUM over positive values: no cancellation to make an absolute tolerance meaningless.
    values = _fill(rng, source[0], in_count, "RSQRT" if op == "SUM" else "")
    buffers = (_fill(rng, out[0], out_count, ""), values)

    def calls(context: Any, vas: tuple[int, ...]) -> None:  # noqa: ANN401 - either context
        context.run_amd_reduce(
            int(AmdReduceOperation[op]), sizes, (vas[0], *out), (vas[1], *source), extent, stride
        )

    exact = out[0] is not F
    return Case(
        f"reduce {op} #{number}", buffers, calls, 0, Tolerance(0, 0, "exact") if exact else REDUCE
    )


def _split_sum_case(extent: int, splits: int, rng: np.random.Generator) -> Case:
    """Sum by the step's SUM_PARTIAL into ``splits`` pairs, then its SUM_COMBINE of them."""
    source = (np.abs(rng.standard_normal(extent)) + 0.1).astype(np.float32)
    pairs, total = np.zeros(2 * splits, np.float32), np.zeros(1, np.float32)

    def calls(context: Any, vas: tuple[int, ...]) -> None:  # noqa: ANN401 - either context
        source_va, pairs_va, total_va = vas
        partial = int(AmdReduceOperation.SUM_PARTIAL)
        context.run_amd_reduce(
            partial, (), (pairs_va, F, ()), (source_va, F, ()), extent, 1, splits=splits
        )
        combine = int(AmdReduceOperation.SUM_COMBINE)
        context.run_amd_reduce(combine, (), (total_va, F, ()), (pairs_va, F, ()), splits, 2)

    return Case(
        f"reduce SUM_PARTIAL {splits} + SUM_COMBINE", (source, pairs, total), calls, 2, REDUCE
    )


# -- FP32 matmul: every distinct shape of step 3 ------------------------------------------------
MATMULS: tuple[tuple[tuple[int, int, int, int], tuple[tuple[int, int, int], ...]], ...] = (
    ((1, 768, 384, 128), ((0, 128, 1), (0, 1, 128), (294912, 384, 1))),
    ((48, 64, 64, 32), ((2048, 32, 1), (2048, 64, 1), (4096, 64, 1))),
    ((48, 64, 32, 64), ((4096, 64, 1), (2048, 32, 1), (2048, 32, 1))),
    ((1, 768, 128, 128), ((0, 128, 1), (0, 1, 128), (98304, 128, 1))),
    ((1, 768, 512, 128), ((0, 128, 1), (0, 1, 128), (393216, 512, 1))),
    ((1, 768, 128, 512), ((0, 512, 1), (0, 1, 512), (98304, 128, 1))),
    ((1, 128, 512, 768), ((0, 1, 128), (0, 512, 1), (65536, 512, 1))),
    ((1, 768, 512, 128), ((0, 128, 1), (0, 512, 1), (393216, 512, 1))),
    ((1, 512, 128, 768), ((0, 1, 512), (0, 128, 1), (65536, 128, 1))),
    ((1, 768, 128, 512), ((0, 512, 1), (0, 128, 1), (98304, 128, 1))),
    ((1, 128, 128, 768), ((0, 1, 128), (0, 128, 1), (16384, 128, 1))),
    ((1, 768, 128, 128), ((0, 128, 1), (0, 128, 1), (98304, 128, 1))),
    ((48, 64, 32, 64), ((4096, 1, 64), (2048, 32, 1), (2048, 32, 1))),
    ((48, 64, 64, 32), ((2048, 32, 1), (2048, 1, 32), (4096, 64, 1))),
    ((48, 32, 64, 64), ((2048, 1, 32), (4096, 64, 1), (2048, 64, 1))),
    ((48, 64, 32, 64), ((4096, 64, 1), (2048, 1, 64), (2048, 32, 1))),
    ((1, 384, 128, 768), ((0, 1, 384), (0, 128, 1), (49152, 128, 1))),
    ((1, 768, 128, 384), ((0, 384, 1), (0, 128, 1), (98304, 128, 1))),
    ((1, 768, 65, 128), ((0, 128, 1), (0, 1, 128), (49920, 65, 1))),
    ((1, 65, 128, 768), ((0, 1, 65), (0, 128, 1), (8320, 128, 1))),
    ((1, 768, 128, 65), ((0, 65, 1), (0, 128, 1), (98304, 128, 1))),
)


def _matmul_case(
    number: int, row: tuple[Any, ...], rng: np.random.Generator, *, bias: bool
) -> Case:
    sizes, strides = row
    batch, m, n, k = sizes
    placeholder = AmdFp32MatmulSpec(
        *sizes,
        *(AmdMatmulOperand(VIRTUAL_ADDRESS_BASE + i * _APART, s) for i, s in enumerate(strides)),
        bias_va=VIRTUAL_ADDRESS_BASE + 3 * _APART if bias else 0,
    )
    spans = amd_matmul.validate_fp32_matmul_spec(placeholder)  # c, a, b[, bias]
    # Positive inexact values: the sums have no cancellation for the absolute tolerance to hide.
    buffers = tuple(_fill(rng, F, span[1] // 4, "RSQRT") for span in spans)

    def calls(context: Any, vas: tuple[int, ...]) -> None:  # noqa: ANN401 - either context
        c, a, b = vas[:3]
        context.run_amd_fp32_matmul(
            sizes, (a, strides[0]), (b, strides[1]), (c, strides[2]), bias_va=vas[3] if bias else 0
        )

    name = f"fp32_matmul #{number} {batch} x {m} x {n} x {k}{' + bias' if bias else ''}"
    return Case(name, buffers, calls, 0, MATMUL)


def cases() -> list[Case]:
    rng = np.random.default_rng(20261220)
    made = [_generic_case(i, row, rng) for i, row in enumerate(GENERIC)]
    add, mul = AmdElementwiseOperation.ADD, AmdElementwiseOperation.MUL
    made += [
        _elementwise_case(add, 98304, 1.0, rng, in_place=False),
        _elementwise_case(add, 49920, -1.0, rng, in_place=False),
        _elementwise_case(mul, 393216, 1.0, rng, in_place=False),
        _elementwise_case(add, 98304, 1.0, rng, in_place=True),
        _elementwise_case(add, 128, -1.0, rng, in_place=False),
    ]
    made += [_reduce_case(i, row, rng) for i, row in enumerate(REDUCES)]
    made += [_split_sum_case(65536, 32, rng), _split_sum_case(8320, 5, rng)]
    made += [_matmul_case(i, row, rng, bias=False) for i, row in enumerate(MATMULS)]
    made.append(_matmul_case(len(MATMULS), MATMULS[0], rng, bias=True))
    return made


def kernels() -> list[NvKernelSource]:
    """Every kernel the cases launch: the 16 of nanoGPT's FP32 step."""
    signatures = {amd_generic.generic_signature(_placeholder(row)) for row in GENERIC}
    assert len(signatures) == 11  # the step's 11
    made = [amd_kernel("generic", amd_generic.generic_kernel_source(s)) for s in signatures]
    for out, source in ((F, F), (I64, B)):
        spec = AmdReduceSpec(
            AmdReduceOperation.SUM,
            (),
            AmdGenericOperand(0, out, ()),
            AmdGenericOperand(0, source, ()),
            1,
            1,
        )
        made.append(
            amd_kernel(
                "reduce_kernel", amd_reduce.reduce_kernel_source(amd_reduce.reduce_signature(spec))
            )
        )
    made += [
        amd_kernel("elementwise", amd_vector._elementwise_kernel_source(operation, dtype=F))
        for operation in (AmdElementwiseOperation.ADD, AmdElementwiseOperation.MUL)
    ]
    made.append(amd_kernel("fp32_matmul", amd_matmul.fp32_matmul_kernel_source()))
    return made


def run(context: Any, case: Case) -> np.ndarray:  # noqa: ANN401 - either context
    """Make the case's buffers on ``context``, run its calls, return the output; free them."""
    vas = tuple(context.allocate(max(buffer.nbytes, 1)) for buffer in case.buffers)
    try:
        for va, buffer in zip(vas, case.buffers, strict=True):
            context.write_va(va, buffer.tobytes())
        case.calls(context, vas)
        out = case.buffers[case.output]
        return np.frombuffer(context.read_va(vas[case.output], out.nbytes), dtype=out.dtype)
    finally:
        for va in vas:
            context.free(va)


def wrong(got: np.ndarray, want: np.ndarray, tolerance: Tolerance) -> tuple[int, float]:
    """Return how many values are outside the tolerance, and the largest error."""
    if got.dtype != np.float32:
        return int((got != want).sum()), float(np.abs(got.astype(np.float64) - want).max(initial=0))
    close = np.isclose(got, want, rtol=tolerance.rtol, atol=tolerance.atol, equal_nan=True)
    finite = np.isfinite(want) & np.isfinite(got)
    error = float(np.abs(got[finite].astype(np.float64) - want[finite]).max(initial=0))
    return int((~close).sum()), error


# -- the pool -----------------------------------------------------------------------------------
_HISTOGRAM = {  # step 3's allocation sizes, bytes: count (1,214 in all)
    1: 31, 4: 223, 8: 9, 16: 6, 32: 1, 40: 1, 64: 18, 108: 2, 192: 4, 256: 8, 512: 129, 768: 19,
    3072: 105, 4096: 16, 6144: 5, 12288: 12, 16384: 4, 24576: 4, 32768: 21, 33280: 16,
    65536: 52, 196608: 64, 199680: 13, 262144: 104, 393216: 219, 786432: 40, 1179648: 8,
    1572864: 80,
}  # fmt: skip
_LIVE = 40  # each allocation is freed this many allocations later


def allocation_pass(context: Any, sizes: list[int]) -> float:  # noqa: ANN401 - NvMemoryContext
    """Allocate ``sizes`` in order, freeing each ``_LIVE`` later; return the seconds taken."""
    began, live = time.perf_counter(), []
    for size in sizes:
        live.append(context.allocate(size))
        if len(live) > _LIVE:
            context.free(live.pop(0))
    for va in live:
        context.free(va)
    return time.perf_counter() - began


def test_nvmemorycontext_matches_the_fake_cards_references_on_the_rtx_4090() -> None:
    # Build every case and compile every kernel before the dock is opened: a missing image fails
    # here, with nothing held.
    made = cases()
    assert len(made) == 85  # 45 generic, 5 elementwise, 13 reduce, 22 matmul
    for kernel in kernels():
        compile_kernel(kernel)
    devices = discover_usb_devices()
    if not devices:
        pytest.skip("no Chestnut dock is connected")
    from chestnut_runtime.nv_memory_context import NvMemoryContext  # noqa: PLC0415 - TinyGrad

    try:
        gpu = NvMemoryContext.open()
    except Exception as error:
        if (refused := unsupported_card_in(error)) is None:
            raise
        pytest.skip(f"the card in the dock is not an RTX 4090: {refused}")  # left untouched
    reference = FakeMemoryContext()
    failed: dict[str, tuple[int, float]] = {}
    compared: list[str] = []
    with gpu:
        began = time.perf_counter()
        for case in made:
            want = run(reference, case)
            got = run(gpu, case)
            bad, error = wrong(got, want, case.tolerance)
            line = f"{case.name}: {bad} of {want.size} outside rtol {case.tolerance.rtol:g}"
            print(f"{line} atol {case.tolerance.atol:g}, largest error {error:.3g}")  # noqa: T201
            compared.append(case.name)
            if bad:
                failed[case.name] = (bad, error)
        print(f"{len(compared)} cases in {time.perf_counter() - began:.1f} s")  # noqa: T201
        sizes = [size for size, count in _HISTOGRAM.items() for _ in range(count)]
        np.random.default_rng(1214).shuffle(sizes)
        first = allocation_pass(gpu, sizes)
        mapped = len(gpu._card._allocations)
        second = allocation_pass(gpu, sizes)
        print(  # noqa: T201
            f"{len(sizes)} allocate/free pairs: first pass {first:.2f} s, second {second:.3f} s; "
            f"{mapped} blocks mapped, {len(gpu._card._allocations) - mapped} more in the second"
        )
        new_maps = len(gpu._card._allocations) - mapped
        began = time.perf_counter()
        gpu.empty_cache()
        print(f"empty_cache: {time.perf_counter() - began:.2f} s")  # noqa: T201
        after = gpu.read_telemetry()
        assert after.gpu is not None
        print(f"after: {after.gpu.temperature_c} C, {after.gpu.power_w} W")  # noqa: T201
        assert_tinygrad_came_from_the_copy()
    with rtx_4090_in_the_dock() as (session, endpoint):
        wpr2 = session.pcie_peek_u32(endpoint.bar(0).base + NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        print(f"after the context's close: WPR2 0x{wpr2:08X}")  # noqa: T201
        assert wpr2 == 0, "the context's close did not reset the card"
    assert failed == {}
    assert len(compared) == 85
    assert new_maps == 0
    assert len(sizes) == 1214
