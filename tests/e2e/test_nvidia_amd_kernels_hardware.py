r"""AMD kernel text on the RTX 4090: each family once, launched with the AMD packers' bytes.

One boot. Every case builds its spec as ``MemoryContext`` does (``validate_*``, ``coalesce_*``,
the signature), compiles the AMD module's own source through ``nv_kernels.amd_kernel``, packs the
arguments with the AMD packer, turns AMD's thread counts into a grid (``nv_launch.amd_geometry``)
and launches through ``NvContext.launch`` with those bytes. The result is read back whole and
compared with NumPy. Inputs are chosen so a wrong argument offset or stride shows: every element
distinct, operands read transposed or broadcast, outputs written with gaps that must stay
untouched, a matmul that is neither square nor contiguous in A, and values whose sums and
products are exact in FP32, so the comparisons are exact where nothing is rounded.

Cases: generic ADD (alpha 0.75, a transposed and a broadcast input), generic MUL (a transposed
input, an output with gaps), generic WHERE (a BOOL mask, a broadcast column), generic GATHER
(INT64 indices, two of them out of range: 0), reduce SUM (300 values per output, more than a
block's 256 threads, a transposed output), elementwise ADD with alpha -1.5 and MUL (200 values,
a partial last block), and ``fp32_matmul`` at 64 x 48 x 32 in two batches, A read along m, with a
bias. Skipped with no dock, or with another card in it (refused untouched). Needs the compiler
image or the kernels cached. Run alone:

    CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware -s \\
        tests/e2e/test_nvidia_amd_kernels_hardware.py
"""

import struct
from collections.abc import Callable
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from chestnut_pci.usb import discover_usb_devices
from chestnut_runtime import amd_generic, amd_matmul, amd_reduce, amd_vector
from chestnut_runtime.amd_generic import AmdGenericOperand, AmdGenericOperation, AmdGenericSpec
from chestnut_runtime.amd_matmul import AmdFp32MatmulSpec, AmdMatmulOperand
from chestnut_runtime.amd_reduce import AmdReduceOperation, AmdReduceSpec
from chestnut_runtime.amd_vector import AmdElementwiseDType, AmdElementwiseOperation
from chestnut_runtime.nv_card import NV_PFB_PRI_MMU_WPR2_ADDR_HI
from chestnut_runtime.nv_kernels import NvKernelSource, amd_kernel, compile_kernel
from chestnut_runtime.supported_card import unsupported_card_in
from tests.e2e.nv_hardware import assert_tinygrad_came_from_the_copy, rtx_4090_in_the_dock

if TYPE_CHECKING:
    from chestnut_runtime.nv_context import NvContext

pytestmark = pytest.mark.hardware

F32, I64, BOOL = AmdElementwiseDType.FP32, AmdElementwiseDType.INT64, AmdElementwiseDType.BOOL
GAP = -7.5  # what an output's gaps hold before and after: a write there shows


def _image(fmt: str) -> Any:  # noqa: ANN401 - stands in for AmdKernelImage
    """Return what the AMD packers read of a compiled AMD kernel: its argument segment's size.

    The exact size of the format, so the bytes are the parameter block nvcc compiled, unpadded.
    """
    return SimpleNamespace(kernarg_segment_size=struct.calcsize(fmt))


class Card:
    """The context, and the buffers one case made: written, read back, freed."""

    def __init__(self, context: "NvContext") -> None:
        self.context = context
        self.made: list[int] = []

    def put(self, array: np.ndarray) -> int:
        va = self.context.allocate(array.nbytes)
        self.made.append(va)
        self.context.write_va(va, array.tobytes())
        return va

    def get(self, va: int, like: np.ndarray) -> np.ndarray:
        return np.frombuffer(self.context.read_va(va, like.nbytes), dtype=like.dtype).reshape(
            like.shape
        )

    def launch(self, kernel: NvKernelSource, args: bytes, global_local: tuple[int, int]) -> None:
        from chestnut_runtime.nv_launch import amd_geometry  # noqa: PLC0415 - loads TinyGrad

        grid, block = amd_geometry(*global_local)
        print(f"  {kernel.name}: grid {grid}, block {block}, {len(args)} bytes")  # noqa: T201
        self.context.launch(kernel, args, grid=grid, block=block)

    def free(self) -> None:
        for va in self.made:
            self.context.free(va)
        self.made.clear()


def _generic(card: Card, spec: AmdGenericSpec) -> None:
    """Run ``spec`` as ``MemoryContext.run_amd_generic`` would, on the RTX 4090."""
    amd_generic.validate_generic_spec(spec)
    spec = amd_generic.coalesce_generic_spec(spec)
    source = amd_generic.generic_kernel_source(amd_generic.generic_signature(spec))
    args = amd_generic.generic_kernargs(_image(amd_generic._KERNARG_FORMAT), spec)
    card.launch(amd_kernel("generic", source), args, (amd_generic.generic_global_threads(spec), 64))


def _operand(va: int, dtype: AmdElementwiseDType, strides: tuple[int, ...]) -> AmdGenericOperand:
    return AmdGenericOperand(va, dtype, strides)


Result = tuple[np.ndarray, np.ndarray]  # what the card wrote, what NumPy says


def generic_add(card: Card) -> Result:
    # out[i, j] = in0[i, j] + 0.75 * in1[i, j]; in0 is an 11 x 13 buffer read transposed, in1 one
    # row of 11 read for every i. 143 values: two blocks of 64 and a partial third.
    x = (np.arange(143, dtype=np.float32) * 0.5 + 1).reshape(11, 13)
    y = np.arange(11, dtype=np.float32) * 0.25 - 1
    out = np.full((13, 11), GAP, dtype=np.float32)
    x_va, y_va, out_va = card.put(x), card.put(y), card.put(out)
    spec = AmdGenericSpec(
        AmdGenericOperation.ADD,
        (13, 11),
        _operand(out_va, F32, (11, 1)),
        (_operand(x_va, F32, (1, 13)), _operand(y_va, F32, (0, 1))),
        (0.75, 0),
        (0, 0, 0, -1),
    )
    _generic(card, spec)
    return card.get(out_va, out), x.T + np.float32(0.75) * y[None, :]


def generic_mul(card: Card) -> Result:
    # out[i, j] = in0[i, j] * in1[i, j], written at 2 * i + 18 * j: every odd place is a gap.
    x = np.arange(63, dtype=np.float32).reshape(9, 7) * 0.25 + 0.5
    y = (np.arange(63, dtype=np.float32) - 20).reshape(7, 9)  # read transposed
    out = np.full(126, GAP, dtype=np.float32)
    x_va, y_va, out_va = card.put(x), card.put(y), card.put(out)
    spec = AmdGenericSpec(
        AmdGenericOperation.MUL,
        (9, 7),
        _operand(out_va, F32, (2, 18)),
        (_operand(x_va, F32, (7, 1)), _operand(y_va, F32, (1, 9))),
        (1, 0),
        (0, 0, 0, -1),
    )
    _generic(card, spec)
    want = out.copy()
    i, j = np.meshgrid(np.arange(9), np.arange(7), indexing="ij")
    want[2 * i + 18 * j] = x * y.T
    return card.get(out_va, out), want


def generic_where(card: Card) -> Result:
    # out[i, j] = in1[i, j] if mask[i, j] else in2[i] (one value per row, broadcast).
    mask = ((np.arange(150) * 7) % 3 == 0).astype(np.uint8).reshape(5, 30)
    when = np.arange(150, dtype=np.float32).reshape(5, 30) + 1000
    other = -np.arange(1, 6, dtype=np.float32)
    out = np.full((5, 30), GAP, dtype=np.float32)
    mask_va, when_va, other_va = card.put(mask), card.put(when), card.put(other)
    out_va = card.put(out)
    spec = AmdGenericSpec(
        AmdGenericOperation.WHERE,
        (5, 30),
        _operand(out_va, F32, (30, 1)),
        (
            _operand(mask_va, BOOL, (30, 1)),
            _operand(when_va, F32, (30, 1)),
            _operand(other_va, F32, (1, 0)),
        ),
        (1, 0),
        (0, 0, 0, -1),
    )
    _generic(card, spec)
    return card.get(out_va, out), np.where(mask != 0, when, other[:, None])


def generic_gather(card: Card) -> Result:
    # An embedding: out[t, d] = weight[index[t], d], 0 for an index outside 0..9.
    weight = (np.arange(60, dtype=np.float32) * 1.5 - 30).reshape(10, 6)
    index = np.array([3, 0, 9, 9, -1, 10, 5], dtype=np.int64)
    out = np.full((7, 6), GAP, dtype=np.float32)
    weight_va, index_va, out_va = card.put(weight), card.put(index), card.put(out)
    spec = AmdGenericSpec(
        AmdGenericOperation.GATHER,
        (7, 6),
        _operand(out_va, F32, (6, 1)),
        (_operand(weight_va, F32, (0, 1)), _operand(index_va, I64, (1, 0))),
        (1, 0),
        (6, 10, 0, -1),  # a row is 6 apart; 10 rows
    )
    _generic(card, spec)
    inside = (index >= 0) & (index < 10)
    want = np.where(inside[:, None], weight[np.clip(index, 0, 9)], np.float32(0))
    return card.get(out_va, out), want


def reduce_sum(card: Card) -> Result:
    # source is (300, 5, 3); out[i, j] = sum over k of source[k, i, j], written transposed.
    source = ((np.arange(4500) % 17 - 8) * 0.5).astype(np.float32).reshape(300, 5, 3)
    out = np.full((3, 5), GAP, dtype=np.float32)
    source_va, out_va = card.put(source), card.put(out)
    spec = AmdReduceSpec(
        AmdReduceOperation.SUM,
        (5, 3),
        _operand(out_va, F32, (1, 5)),
        _operand(source_va, F32, (3, 1)),
        extent=300,
        stride=15,
    )
    amd_reduce.validate_reduce_spec(spec)
    spec = amd_reduce.coalesce_reduce_spec(spec)
    source_text = amd_reduce.reduce_kernel_source(amd_reduce.reduce_signature(spec))
    args = amd_reduce.reduce_kernargs(_image(amd_reduce._KERNARG_FORMAT), spec)
    card.launch(amd_kernel("reduce_kernel", source_text), args, amd_reduce.reduce_launch(spec))
    return card.get(out_va, out), source.sum(axis=0).T


def _elementwise(card: Card, operation: AmdElementwiseOperation, alpha: float) -> Result:
    n = 200  # three blocks of 64 and a partial fourth
    a = np.arange(n, dtype=np.float32) * 0.5 - 37
    b = (np.arange(n, dtype=np.float32)[::-1] * 0.25 + 3).copy()
    out = np.full(n + 64, GAP, dtype=np.float32)  # 64 past the end must stay untouched
    a_va, b_va, out_va = card.put(a), card.put(b), card.put(out)
    amd_vector._validate_elementwise_arguments(operation, a_va, b_va, out_va, n)
    image = _image("<QQQIfQQ")
    args = amd_vector._elementwise_kernargs(
        image,
        input_a_va=a_va,
        input_b_va=b_va,
        output_va=out_va,
        element_count=n,
        alpha=alpha,
        random_spec=None,
    )
    source = amd_vector._elementwise_kernel_source(operation, dtype=F32)
    threads = amd_vector._elementwise_global_threads(operation, n)
    card.launch(amd_kernel("elementwise", source), args, (threads, 64))
    want = out.copy()
    match operation:
        case AmdElementwiseOperation.ADD:
            want[:n] = a + np.float32(alpha) * b
        case AmdElementwiseOperation.MUL:
            want[:n] = a * b
        case _:
            raise AssertionError(operation)
    return card.get(out_va, out), want


def elementwise_add(card: Card) -> Result:
    return _elementwise(card, AmdElementwiseOperation.ADD, -1.5)


def elementwise_mul(card: Card) -> Result:
    return _elementwise(card, AmdElementwiseOperation.MUL, 1.0)


def fp32_matmul(card: Card) -> Result:
    # c[b] = a[b] @ w[b] + bias, m 64, n 48, k 32, two batches; a is stored k-major (read along
    # m), c has 8 columns of gap after each row's 48.
    batch, m, n, k = 2, 64, 48, 32
    rng = np.random.default_rng(64_48_32)
    a_km = rng.integers(-8, 9, (batch, k, m)).astype(np.float32)  # a[b, i, l] = a_km[b, l, i]
    w = rng.integers(-8, 9, (batch, k, n)).astype(np.float32)
    bias = np.arange(n, dtype=np.float32) - 24
    c = np.full((batch, m, n + 8), GAP, dtype=np.float32)
    a_va, w_va, bias_va, c_va = card.put(a_km), card.put(w), card.put(bias), card.put(c)
    spec = AmdFp32MatmulSpec(
        batch,
        m,
        n,
        k,
        AmdMatmulOperand(a_va, (k * m, 1, m)),
        AmdMatmulOperand(w_va, (k * n, n, 1)),
        AmdMatmulOperand(c_va, (m * (n + 8), n + 8, 1)),
        bias_va=bias_va,
        bias_stride=1,
    )
    amd_matmul.validate_fp32_matmul_spec(spec)
    args = amd_matmul.fp32_matmul_kernargs(_image(amd_matmul._FP32_KERNARG_FORMAT), spec)
    source = amd_matmul.fp32_matmul_kernel_source()
    card.launch(amd_kernel("fp32_matmul", source), args, amd_matmul.fp32_matmul_launch(spec))
    want = c.copy()
    want[:, :, :n] = np.transpose(a_km, (0, 2, 1)) @ w + bias
    return card.get(c_va, c), want


KERNELS = (  # every kernel the cases launch
    *(
        amd_kernel("generic", amd_generic.generic_kernel_source(amd_generic._Signature(*dtypes)))
        for dtypes in ((F32,) * 5, (F32, BOOL, F32, F32, F32), (F32, F32, I64, F32, F32))
    ),
    amd_kernel(
        "reduce_kernel",
        amd_reduce.reduce_kernel_source(amd_reduce._ReduceSignature(F32, F32, F32)),
    ),
    *(
        amd_kernel("elementwise", amd_vector._elementwise_kernel_source(operation, dtype=F32))
        for operation in (AmdElementwiseOperation.ADD, AmdElementwiseOperation.MUL)
    ),
    amd_kernel("fp32_matmul", amd_matmul.fp32_matmul_kernel_source()),
)
CASES: dict[str, Callable[[Card], Result]] = {
    "generic ADD": generic_add,
    "generic MUL": generic_mul,
    "generic WHERE": generic_where,
    "generic GATHER": generic_gather,
    "reduce SUM": reduce_sum,
    "elementwise ADD": elementwise_add,
    "elementwise MUL": elementwise_mul,
    "fp32_matmul": fp32_matmul,
}


def test_amd_kernel_text_gives_numpys_answers_on_the_rtx_4090() -> None:
    # Compile before the dock is opened: a missing image fails here, with nothing held.
    for kernel in KERNELS:
        compile_kernel(kernel)
    devices = discover_usb_devices()
    if not devices:
        pytest.skip("no Chestnut dock is connected")
    from chestnut_runtime.nv_context import NvContext  # noqa: PLC0415 - loads TinyGrad

    try:
        context = NvContext.open()
    except Exception as error:
        if (refused := unsupported_card_in(error)) is None:
            raise
        pytest.skip(f"the card in the dock is not an RTX 4090: {refused}")  # left untouched
    wrong: dict[str, int] = {}
    with context:
        card = Card(context)
        for name, case in CASES.items():
            print(name)  # noqa: T201
            got, want = case(card)
            card.free()
            # Exact: every value here is a sum or product FP32 holds exactly.
            bad = int((got != want).sum())
            print(f"  {bad} of {want.size} wrong")  # noqa: T201
            if bad:
                wrong[name] = bad
        after = context.read_telemetry()
        assert after.gpu is not None
        print(f"after: {after.gpu.temperature_c} C, {after.gpu.power_w} W")  # noqa: T201
        assert_tinygrad_came_from_the_copy()
    with rtx_4090_in_the_dock() as (session, endpoint):
        wpr2 = session.pcie_peek_u32(endpoint.bar(0).base + NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        print(f"after the context's close: WPR2 0x{wpr2:08X}")  # noqa: T201
        assert wpr2 == 0, "the context's close did not reset the card"
    assert wrong == {}
