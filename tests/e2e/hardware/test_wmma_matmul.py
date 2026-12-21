import statistics
import zlib
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch's conventional alias
from torch.nn.attention import SDPBackend, sdpa_kernel

from chestnut_py import register_device
from chestnut_runtime import (
    DEFAULT_STREAM_OPTIONS,
    AmdElementwiseDType,
    AmdMatmulOperand,
    AmdWmmaMatmulSpec,
    MemoryContext,
)
from chestnut_runtime.amd_matmul import wmma_matmul_flags
from chestnut_runtime.amd_smu import AmdSmuClock

if TYPE_CHECKING:
    from collections.abc import Generator

    from chestnut_runtime.stream_trace import LaunchRecord

_TICKS_PER_SECOND = 100_000_000
_RTOL = 1.6e-2
_ATOL = 1e-2
_SENTINEL = 7.0
_WARMUPS = 3
_ITERATIONS = 10
_DTYPES = {
    AmdElementwiseDType.BF16: torch.bfloat16,
    AmdElementwiseDType.FP16: torch.float16,
}
_VECTOR_ELEMENTS = 8
_A_VEC, _B_VEC, _C_VEC = 2, 8, 16  # wmma_matmul_flags bits of the 16-byte vector paths
_FP32_RTOL = 1e-5
_FP32_ATOL = 1e-4


@pytest.fixture(scope="module")
def context() -> "Generator[MemoryContext]":
    with MemoryContext.open(
        timeout=60.0, stream_options=replace(DEFAULT_STREAM_OPTIONS, trace=True)
    ) as opened:
        yield opened


@dataclass(frozen=True, slots=True)
class _Matrix:
    view: torch.Tensor
    storage: torch.Tensor


def _pad8(n: int) -> int:
    return -(-n // _VECTOR_ELEMENTS) * _VECTOR_ELEMENTS


def _input(  # noqa: C901 - one return per layout
    layout: str, batch: int, rows: int, cols: int, generator: torch.Generator
) -> _Matrix:
    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator)

    match layout:
        case "row":
            storage = randn(batch, rows, cols)
            return _Matrix(storage, storage)
        case "t":
            storage = randn(batch, cols, rows)
            return _Matrix(storage.transpose(1, 2), storage)
        case "bcast":
            storage = randn(rows, cols)
            return _Matrix(storage.expand(batch, rows, cols), storage)
        case "pad":
            storage = randn(batch, rows, cols + 3)
            return _Matrix(storage[:, :, :cols], storage)
        case "pad8":
            storage = randn(batch, rows, _pad8(cols))
            return _Matrix(storage[:, :, :cols], storage)
        case "t8":
            storage = randn(batch, cols, _pad8(rows))
            return _Matrix(storage[:, :, :rows].transpose(1, 2), storage)
        case "strided":
            storage = randn(batch, rows, 2 * cols)
            return _Matrix(storage[:, :, ::2], storage)
        case "off":
            storage = randn(batch * rows * cols + 1)
            return _Matrix(storage[1:].view(batch, rows, cols), storage)
        case "zero":
            storage = randn(1, 1, 1)
            return _Matrix(storage.expand(batch, rows, cols), storage)
        case _:
            raise AssertionError(layout)


def _output(layout: str, batch: int, rows: int, cols: int) -> _Matrix:
    def full(*shape: int) -> torch.Tensor:
        return torch.full(shape, _SENTINEL)

    match layout:
        case "row":
            storage = full(batch, rows, cols)
            return _Matrix(storage, storage)
        case "pad":
            storage = full(batch, rows, cols + 5)
            return _Matrix(storage[:, :, :cols], storage)
        case "pad8":
            storage = full(batch, rows, _pad8(cols))
            return _Matrix(storage[:, :, :cols], storage)
        case "t":
            storage = full(batch, cols, rows)
            return _Matrix(storage.transpose(1, 2), storage)
        case "off":
            storage = full(batch * rows * cols + 1)
            return _Matrix(storage[1:].view(batch, rows, cols), storage)
        case _:
            raise AssertionError(layout)


@dataclass(frozen=True, slots=True)
class _Run:
    expected: torch.Tensor
    actual: torch.Tensor
    gaps_untouched: bool
    flags: int


def _run(  # noqa: PLR0913 - one matmul's operands and options
    context: MemoryContext,
    dtype: AmdElementwiseDType,
    sizes: tuple[int, int, int, int],
    layouts: tuple[str, str, str],
    *,
    repeat: int = 1,
    out_dtype: AmdElementwiseDType | None = None,
) -> _Run:
    batch, m, n, k = sizes
    torch_dtype = _DTYPES[dtype]
    out_torch_dtype = torch.float32 if out_dtype is AmdElementwiseDType.FP32 else torch_dtype
    generator = torch.Generator().manual_seed(zlib.crc32(repr((sizes, layouts)).encode()))
    a = _input(layouts[0], batch, m, k, generator)
    b = _input(layouts[1], batch, k, n, generator)
    c = _output(layouts[2], batch, m, n)
    vas: list[int] = []
    try:
        operands: list[tuple[int, tuple[int, int, int]]] = []
        stored_c = c.storage.to(out_torch_dtype).contiguous()
        for matrix, matrix_dtype in ((a, torch_dtype), (b, torch_dtype), (c, out_torch_dtype)):
            stored = matrix.storage.to(matrix_dtype).contiguous()
            payload = bytes(stored.view(torch.uint8).numpy().tobytes())
            va = context.allocate(len(payload))
            vas.append(va)
            context.write_va(va, payload)
            batch_stride, row_stride, column_stride = matrix.view.stride()
            first = va + int(matrix.view.storage_offset()) * stored.element_size()
            operands.append((first, (batch_stride, row_stride, column_stride)))
        flags = wmma_matmul_flags(
            AmdWmmaMatmulSpec(
                dtype, batch, m, n, k, *(AmdMatmulOperand(va, s) for va, s in operands), out_dtype
            )
        )
        for _ in range(repeat):
            context.run_amd_wmma_matmul(
                dtype, sizes, operands[0], operands[1], operands[2], out_dtype=out_dtype
            )
        raw = bytearray(context.read_va(vas[2], stored_c.numel() * stored_c.element_size()))
    finally:
        for va in vas:
            context.free(va)
    flat = torch.frombuffer(raw, dtype=out_torch_dtype)
    c_strides = c.view.stride()
    offset = int(c.view.storage_offset())
    actual = flat.as_strided((batch, m, n), c_strides, offset)
    expected = (a.view.to(torch_dtype).float() @ b.view.to(torch_dtype).float()).to(out_torch_dtype)
    mask = torch.ones(flat.numel(), dtype=torch.bool)
    mask.as_strided((batch, m, n), c_strides, offset).fill_(value=False)
    gaps_untouched = bool((flat[mask] == _SENTINEL).all())
    return _Run(expected, actual, gaps_untouched, flags)


_CASES = [
    # (batch, m, n, k), (a, b, c) layouts
    ((1, 256, 256, 256), ("row", "row", "row")),
    ((1, 65, 65, 65), ("row", "row", "row")),
    ((1, 1, 384, 1), ("row", "row", "row")),
    ((1, 17, 16, 300), ("row", "row", "row")),
    ((1, 64, 48, 1), ("row", "row", "row")),
    ((1, 200, 136, 72), ("t", "row", "row")),
    ((1, 200, 136, 72), ("row", "t", "row")),
    ((1, 200, 136, 72), ("t", "t", "row")),
    ((3, 130, 70, 96), ("row", "bcast", "row")),
    ((3, 130, 70, 96), ("bcast", "t", "row")),
    ((2, 129, 257, 33), ("row", "row", "row")),
    ((2, 96, 80, 40), ("pad", "strided", "pad")),
    ((2, 96, 80, 40), ("strided", "pad", "t")),
    ((1, 16384, 65, 384), ("row", "t", "row")),
    ((1, 16384, 384, 65), ("row", "row", "row")),
    ((1, 16384, 1152, 384), ("row", "t", "row")),  # nanoGPT QKV projection
    ((384, 256, 64, 256), ("row", "row", "row")),  # nanoGPT attention P @ V, full size
    ((384, 256, 256, 64), ("row", "t", "row")),  # nanoGPT attention Q @ K^T, full size
    ((2, 40, 24, 16), ("zero", "row", "row")),  # all-zero strides
    ((2, 40, 24, 16), ("row", "zero", "pad")),
    ((2, 40, 24, 16), ("t", "zero", "t")),
]


@pytest.mark.parametrize("dtype", list(_DTYPES), ids=str)
@pytest.mark.parametrize(("sizes", "layouts"), _CASES, ids=str)
def test_wmma_matmul_matches_cpu(
    context: MemoryContext,
    dtype: AmdElementwiseDType,
    sizes: tuple[int, int, int, int],
    layouts: tuple[str, str, str],
) -> None:
    run = _run(context, dtype, sizes, layouts)
    torch.testing.assert_close(run.actual.float(), run.expected.float(), rtol=_RTOL, atol=_ATOL)
    assert run.gaps_untouched


_FALLBACK_CASES = [
    # (batch, m, n, k), (a, b, c) layouts, expected vector bits of wmma_matmul_flags.
    # Vector-flagged operands whose last run of eight straddles the M/N/K edge (size 67):
    # a K-major A and an N-major B and C, then an M-major A and a K-major B.
    ((1, 67, 67, 67), ("pad8", "pad8", "pad8"), _A_VEC | _B_VEC | _C_VEC),
    ((2, 67, 67, 67), ("t8", "t8", "pad8"), _A_VEC | _B_VEC | _C_VEC),
    ((1, 67, 64, 67), ("pad8", "pad8", "row"), _A_VEC | _B_VEC | _C_VEC),
    # A base address one element past 16-byte alignment disables that operand's vector path.
    ((1, 64, 64, 64), ("off", "row", "row"), _B_VEC | _C_VEC),
    ((1, 64, 64, 64), ("row", "off", "row"), _A_VEC | _C_VEC),
    ((1, 64, 64, 64), ("row", "row", "off"), _A_VEC | _B_VEC),
    ((2, 70, 72, 40), ("off", "off", "off"), 0),
]


@pytest.mark.parametrize("dtype", list(_DTYPES), ids=str)
@pytest.mark.parametrize(("sizes", "layouts", "vector_bits"), _FALLBACK_CASES, ids=str)
def test_wmma_matmul_vector_fallbacks_match_cpu(
    context: MemoryContext,
    dtype: AmdElementwiseDType,
    sizes: tuple[int, int, int, int],
    layouts: tuple[str, str, str],
    vector_bits: int,
) -> None:
    run = _run(context, dtype, sizes, layouts)
    assert run.flags & (_A_VEC | _B_VEC | _C_VEC) == vector_bits
    torch.testing.assert_close(run.actual.float(), run.expected.float(), rtol=_RTOL, atol=_ATOL)
    assert run.gaps_untouched


_FP32_OUT_CASES = [
    ((1, 65, 65, 65), ("row", "row", "row")),
    ((2, 129, 257, 33), ("row", "t", "row")),
    ((2, 96, 80, 40), ("strided", "pad", "t")),
    ((3, 130, 70, 96), ("bcast", "t", "pad")),
    ((384, 256, 256, 64), ("row", "t", "row")),  # nanoGPT attention scores, full size
]


@pytest.mark.parametrize("dtype", list(_DTYPES), ids=str)
@pytest.mark.parametrize(("sizes", "layouts"), _FP32_OUT_CASES, ids=str)
def test_wmma_matmul_fp32_output_matches_cpu(
    context: MemoryContext,
    dtype: AmdElementwiseDType,
    sizes: tuple[int, int, int, int],
    layouts: tuple[str, str, str],
) -> None:
    run = _run(context, dtype, sizes, layouts, out_dtype=AmdElementwiseDType.FP32)
    assert run.actual.dtype is torch.float32
    torch.testing.assert_close(run.actual, run.expected, rtol=_FP32_RTOL, atol=_FP32_ATOL)
    assert run.gaps_untouched


_TIMED = [
    ((1, 16384, 1152, 384), ("row", "t", "row")),  # attention QKV projection, forward
    ((1, 16384, 1152, 384), ("row", "row", "row")),  # the same with row-major B
    ((1, 16384, 1536, 384), ("row", "t", "row")),  # MLP up projection, forward
    ((1, 16384, 384, 1536), ("row", "row", "row")),  # MLP down projection input gradient
    ((1, 1152, 384, 16384), ("t", "row", "row")),  # QKV weight gradient: grad^T @ x
    ((1, 4096, 4096, 4096), ("row", "t", "row")),
]


def _device_mm(context: MemoryContext, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    register_device(context)
    return torch.mm(a.to("chestnut"), b.to("chestnut")).cpu()


def _bf16_round(values: torch.Tensor, mode: str) -> torch.Tensor:
    bits = values.contiguous().view(torch.int32)
    if mode == "half_away":
        bits = bits + 0x8000  # sign-magnitude: adding half an ulp rounds the magnitude up
    return (bits & ~0xFFFF).view(torch.float32).to(torch.bfloat16)


def test_bf16_mm_output_rounds_to_nearest_even_on_wmma(context: MemoryContext) -> None:
    size = 64
    left = torch.zeros(size, size)
    for row in range(size):
        if row < 32:
            base, ones, sign = 256.0, row, 1.0
        elif row < 48:
            base, ones, sign = 512.0, 2 * (row - 32), 1.0
        else:
            base, ones, sign = -256.0, row - 48, -1.0
        left[row, 0] = base
        left[row, 1 : 1 + ones] = sign
    left = left.to(torch.bfloat16)
    right = torch.ones(size, size, dtype=torch.bfloat16)
    exact = left.float() @ right.float()
    expected = exact.to(torch.bfloat16)
    assert float(expected[1, 0]) == 256.0  # 257 ties to even
    assert float(expected[3, 0]) == 260.0  # 259 ties to even
    assert float(expected[33, 0]) == 512.0  # 514
    assert float(expected[35, 0]) == 520.0  # 518
    assert float(expected[49, 0]) == -256.0  # -257
    for mode in ("truncate", "half_away"):
        assert not torch.equal(_bf16_round(exact, mode), expected), mode
    register_device(context)
    device_left = left.to("chestnut")
    device_right = right.to("chestnut")
    context.synchronize()
    trace = context.stream_trace()
    before = 0 if trace is None else len(trace.records())
    product = torch.mm(device_left, device_right)
    context.synchronize()
    trace = context.stream_trace()
    assert trace is not None
    launched = [record.kernel for record in trace.records()[before:]]
    assert launched.count("WMMA_MATMUL") == 1, launched
    actual = product.cpu()
    assert actual.dtype is torch.bfloat16
    mismatched = (actual.view(torch.int16) != expected.view(torch.int16)).nonzero()
    assert mismatched.numel() == 0, [
        (int(r), float(exact[r, c]), float(actual[r, c]), float(expected[r, c]))
        for r, c in mismatched[:8].tolist()
    ]
    del product, device_left, device_right


@pytest.mark.parametrize("torch_dtype", [torch.bfloat16, torch.float16], ids=str)
def test_wmma_inf_nan_propagate_like_cpu(context: MemoryContext, torch_dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(11)
    a = torch.randn(33, 40, generator=generator)
    b = torch.rand(40, 37, generator=generator) + 0.5  # strictly positive
    big = 3e38 if torch_dtype is torch.bfloat16 else 6e4
    a[0, 3] = torch.inf  # +inf row
    a[1, 5] = -torch.inf
    a[2, :] = torch.nan
    a[3, 1] = torch.inf  # inf * 0 in column 3, inf * 1 elsewhere
    a[4, 1], a[4, 2] = torch.inf, -torch.inf  # inf - inf
    a[6, 0] = a[6, 1] = big  # overflows FP32 for bfloat16; finite in FP16's accumulator
    b[0, :] = b[1, :] = 1.0
    b[1, 3] = 0.0  # after the ones above, so row 3 really computes inf * 0
    b[7, 9] = torch.nan  # NaN column entry
    a, b = a.to(torch_dtype), b.to(torch_dtype)
    actual = _device_mm(context, a, b)
    expected = torch.mm(a, b)
    assert actual.dtype is expected.dtype
    assert torch.equal(actual.isnan(), expected.isnan())
    assert torch.equal(actual.isinf(), expected.isinf())
    torch.testing.assert_close(actual, expected, rtol=_RTOL, atol=_ATOL, equal_nan=True)
    assert bool(expected[3, 3].isnan()), "inf * 0 must produce NaN in the reference"
    assert bool(expected[3, 4].isinf()), "inf * 1 must stay inf"
    assert bool(expected.isnan().any())
    assert bool(expected.isinf().any())
    assert bool(expected.isfinite().any())


@pytest.mark.parametrize(
    ("torch_dtype", "scale", "k", "tiny", "terms", "tile_tiny"),
    [
        (torch.bfloat16, 1000.0, 2048, 2.0**-9, 1023, 2.0**-13),
        (torch.float16, 1.0, 8192, 2.0**-12, 2047, 2.0**-16),
    ],
    ids=["bf16", "fp16"],
)
def test_wmma_large_magnitude_accumulates_in_fp32(  # noqa: PLR0913, PLR0917 - one case's numbers
    context: MemoryContext,
    torch_dtype: torch.dtype,
    scale: float,
    k: int,
    tiny: float,
    terms: int,
    tile_tiny: float,
) -> None:
    a = torch.zeros(32, k)
    a[0, :] = scale
    a[1, 0] = 1.0
    a[1, 1 : 1 + terms] = tiny
    a[2, 0] = 1.0
    a[2, 1:] = tile_tiny
    b = torch.ones(k, 35)
    a, b = a.to(torch_dtype), b.to(torch_dtype)
    actual = _device_mm(context, a, b)
    fp32_reference = (a.float() @ b.float()).to(torch_dtype)

    def tiled_sum(row: int, tile: int) -> float:
        total = torch.zeros((), dtype=torch_dtype)
        for start in range(0, k, tile):
            partial = a[row, start : start + tile].float().sum()
            total = (total.float() + partial).to(torch_dtype)
        return float(total)

    for row in (0, 1, 2):
        reference = float(fp32_reference[row, 0])
        tolerance = _RTOL * abs(reference) + _ATOL
        # Rows 0 and 1 defeat an element-wise reduced-precision sum; row 2 also defeats
        # FP32 accumulation per K tile with rounding between tiles.
        emulated = {"element": tiled_sum(row, 1)}
        if row == 2:
            emulated |= {"tile16": tiled_sum(row, 16), "tile32": tiled_sum(row, 32)}
        for name, value in emulated.items():
            assert abs(value - reference) > 2 * tolerance, (row, name, value, reference)
    torch.testing.assert_close(actual, fp32_reference, rtol=_RTOL, atol=_ATOL)
    assert float(actual[0, 0]) == pytest.approx(scale * k, rel=_RTOL)
    assert float(actual[1, 0]) == pytest.approx(1.0 + terms * tiny, rel=_RTOL)
    assert float(actual[2, 0]) == pytest.approx(1.0 + (k - 1) * tile_tiny, rel=_RTOL)


def _clocks(context: MemoryContext) -> str:
    pinned = {entry.clock: entry.megahertz for entry in context.clock_frequencies}
    gfx = pinned.get(AmdSmuClock.GFXCLK)
    uclk = pinned.get(AmdSmuClock.UCLK)
    return f"[pinned GFX {gfx} MHz, UCLK {uclk} MHz]"


def _time_wmma(
    context: MemoryContext, sizes: tuple[int, int, int, int], layouts: tuple[str, str, str]
) -> None:
    trace = context.stream_trace()
    before = 0 if trace is None else len(trace.records())
    run = _run(context, AmdElementwiseDType.BF16, sizes, layouts, repeat=_WARMUPS + _ITERATIONS)
    torch.testing.assert_close(run.actual.float(), run.expected.float(), rtol=_RTOL, atol=_ATOL)
    trace = context.stream_trace()
    assert trace is not None
    records = [r for r in trace.records()[before:] if r.kernel == "WMMA_MATMUL"]
    assert len(records) == _WARMUPS + _ITERATIONS
    ticks = []
    for record in records[_WARMUPS:]:
        assert record.gpu_start_ticks is not None
        assert record.gpu_end_ticks is not None
        ticks.append(record.gpu_end_ticks - record.gpu_start_ticks)
    batch, m, n, k = sizes
    flops = 2 * batch * m * n * k
    best = min(ticks) / _TICKS_PER_SECOND
    median = statistics.median(ticks) / _TICKS_PER_SECOND
    print(  # noqa: T201 - the measurement is this test's output
        f"WMMA BF16 {sizes} {layouts}: best {best * 1e6:.1f} us "
        f"({flops / best / 1e12:.2f} TFLOPS), median {median * 1e6:.1f} us "
        f"({flops / median / 1e12:.2f} TFLOPS) over {_ITERATIONS} runs after {_WARMUPS} "
        f"warmups {_clocks(context)}"
    )


@pytest.mark.parametrize(("sizes", "layouts"), _TIMED, ids=str)
def test_wmma_matmul_gpu_time(
    context: MemoryContext,
    sizes: tuple[int, int, int, int],
    layouts: tuple[str, str, str],
) -> None:
    _time_wmma(context, sizes, layouts)


def test_wmma_time_for_attention_bmm(context: MemoryContext) -> None:
    _time_wmma(context, (384, 256, 64, 256), ("row", "row", "row"))


_SDPA_SHAPES = {
    # nanoGPT (batch, heads, length, head size)
    "laptop": (12, 4, 64, 32),
    "full": (64, 6, 256, 64),
}
_SDPA_TIMED_RUNS = 3
_OVERRIDEABLE_LABEL = "aten._scaled_dot_product_fused_attention_overrideable"
_DROPOUT = 0.2  # the v0.1 nanoGPT goal's dropout


def _sdpa_inputs(size: str) -> tuple[list[torch.Tensor], torch.Tensor]:
    batch, heads, length, head_size = _SDPA_SHAPES[size]
    generator = torch.Generator().manual_seed(zlib.crc32(size.encode()))
    sources = [
        torch.randn(batch, length, heads, head_size, generator=generator).to(torch.bfloat16)
        for _ in range(3)
    ]
    grad = torch.randn(batch, heads, length, head_size, generator=generator).to(torch.bfloat16)
    return sources, grad


def _sdpa_run(
    context: MemoryContext,
    sources: list[torch.Tensor],
    grad: torch.Tensor,
    *,
    dropout_p: float = 0.0,
) -> "tuple[torch.Tensor, list[torch.Tensor], list[LaunchRecord]]":
    inputs = [source.to("chestnut").requires_grad_() for source in sources]
    device_grad = grad.to("chestnut")
    context.synchronize()
    trace = context.stream_trace()  # None until the context's first dispatch
    before = 0 if trace is None else len(trace.records())
    q, k, v = (tensor.transpose(1, 2) for tensor in inputs)
    with torch.autocast("chestnut", dtype=torch.bfloat16):
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
    out.backward(device_grad)
    context.synchronize()
    trace = context.stream_trace()
    assert trace is not None
    grads = []
    for tensor in inputs:
        assert tensor.grad is not None
        grads.append(tensor.grad)
    return out.detach(), grads, list(trace.records()[before:])


def _report(context: MemoryContext, name: str, runs: "list[list[LaunchRecord]]") -> None:
    totals = []
    for index, records in enumerate(runs, 1):
        ticks: dict[str, int] = {}
        for record in records:
            assert record.gpu_start_ticks is not None
            assert record.gpu_end_ticks is not None
            key = f"{record.label or '-'}:{record.kernel}"
            elapsed = record.gpu_end_ticks - record.gpu_start_ticks
            ticks[key] = ticks.get(key, 0) + elapsed
        total = sum(ticks.values()) / _TICKS_PER_SECOND
        first, last = records[0].gpu_start_ticks, records[-1].gpu_end_ticks
        assert first is not None
        assert last is not None
        span_ticks = last - first
        totals.append(total)
        print(  # noqa: T201 - the measurement is this test's output
            f"{name} run {index}: {len(records)} launches, GPU {total * 1e3:.2f} ms summed, "
            f"span {span_ticks / _TICKS_PER_SECOND * 1e3:.2f} ms {_clocks(context)}"
        )
        for key, value in sorted(ticks.items(), key=lambda item: -item[1])[:8]:
            print(f"    {key}: {value / _TICKS_PER_SECOND * 1e3:.3f} ms")  # noqa: T201
    print(  # noqa: T201
        f"{name}: best {min(totals) * 1e3:.2f} ms, median "
        f"{statistics.median(totals) * 1e3:.2f} ms summed GPU time over {len(totals)} runs "
        f"{_clocks(context)}"
    )


def _emulate_rounding(
    sources: list[torch.Tensor], grad: torch.Tensor
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    q, k, v = (source.double().transpose(1, 2) for source in sources)
    g = grad.double()
    scale = 1.0 / q.size(-1) ** 0.5
    length = q.size(2)
    hidden = torch.ones(length, length, dtype=torch.bool).triu(1)
    scores = (q @ k.mT).float().double() * scale
    probs = torch.softmax(scores.masked_fill(hidden, -torch.inf), -1)
    probs_low = probs.to(torch.bfloat16).double()
    out = (probs_low @ v).to(torch.bfloat16)
    delta = (g * out.double()).sum(-1, keepdim=True)
    grad_scores = (probs * (g @ v.mT - delta) * scale).to(torch.bfloat16).double()
    grads = [grad_scores @ k, grad_scores.mT @ q, probs_low.mT @ g]
    return out, [t.to(torch.bfloat16).transpose(1, 2) for t in grads]


def _relative_frobenius(actual: torch.Tensor, reference: torch.Tensor) -> float:
    reference = reference.double()
    return float((actual.double() - reference).norm() / reference.norm())


@pytest.mark.parametrize("size", list(_SDPA_SHAPES))
def test_bf16_sdpa_matches_cpu_and_gpu_time(context: MemoryContext, size: str) -> None:
    register_device(context)
    sources, grad = _sdpa_inputs(size)
    leaves = [source.float().requires_grad_() for source in sources]
    q, k, v = (leaf.transpose(1, 2) for leaf in leaves)
    with sdpa_kernel(SDPBackend.MATH):
        math_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    math_out.backward(grad.float())
    math_results = [math_out.detach(), *(leaf.grad for leaf in leaves)]
    if size == "full":
        model_out, model_grads = _emulate_rounding(sources, grad)
        expected = [model_out, *model_grads]
    else:
        expected = [t.to(torch.bfloat16) for t in math_results]  # ty: ignore[missing-union-attribute]

    runs = []
    for _ in range(1 + _SDPA_TIMED_RUNS):
        out, grads, records = _sdpa_run(context, sources, grad)
        runs.append(([out.cpu(), *(g.cpu() for g in grads)], records))
    _report(
        context,
        f"SDPA BF16 overrideable {size} {_SDPA_SHAPES[size]} causal fwd+bwd",
        [records for _, records in runs[1:]],
    )

    for results, records in runs:
        kernels = {record.kernel for record in records}
        assert "DOT" not in kernels, kernels
        assert sum(record.kernel == "WMMA_MATMUL" for record in records) == 7
        assert any(record.label == _OVERRIDEABLE_LABEL for record in records)
        for actual, wanted, reference in zip(results, expected, math_results, strict=True):
            assert actual.dtype is torch.bfloat16
            torch.testing.assert_close(actual, wanted, rtol=_RTOL, atol=_ATOL)
            if size == "full":
                error = _relative_frobenius(actual, reference)  # ty: ignore[invalid-argument-type]
                print(f"    relative Frobenius error against FP32 math: {error:.2e}")  # noqa: T201
                assert error <= 1e-2, error


def _splitmix_dropout_mask(
    seed: int, offset: int, shape: tuple[int, ...], p: float
) -> torch.Tensor:
    mask64 = 0xFFFFFFFFFFFFFFFF
    base = ((seed & mask64) + (offset & mask64)) & mask64
    total = 1
    for dim in shape:
        total *= dim
    vals = []
    for i in range(total):
        z = (base + i) & mask64
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
        z = (z ^ (z >> 31)) & mask64
        vals.append(1.0 if ((z >> 40) * (2.0**-24)) > p else 0.0)
    return torch.tensor(vals, dtype=torch.float64).view(*shape)


def test_bf16_sdpa_overrideable_dropout_parity_and_gpu_time(context: MemoryContext) -> None:
    register_device(context)
    gen = torch.Generator().manual_seed(17)
    b, h, length, size = 2, 4, 32, 32
    q_cpu, k_cpu, v_cpu, grad_cpu = (
        torch.randn(b, h, length, size, generator=gen).to(torch.bfloat16) for _ in range(4)
    )

    chestnut_mod = torch.chestnut  # ty: ignore[missing-attribute]
    chestnut_mod.manual_seed_all(2026)
    seed, offset = (int(x) for x in chestnut_mod.get_rng_state().view(torch.int64).tolist())
    p = _DROPOUT
    scale = 1.0 / (1.0 - p)
    drop_mask = _splitmix_dropout_mask(seed, offset, (b, h, length, length), p)

    leaves = [t.to("chestnut").requires_grad_() for t in (q_cpu, k_cpu, v_cpu)]
    out = F.scaled_dot_product_attention(*leaves, dropout_p=p, is_causal=True)
    out.backward(grad_cpu.to("chestnut"))

    qd, kd, vd, gd = (t.double() for t in (q_cpu, k_cpu, v_cpu, grad_cpu))
    causal = torch.triu(torch.full((length, length), float("-inf"), dtype=torch.float64), 1)
    attn_scale = 1.0 / (size**0.5)
    probs = torch.softmax(qd @ kd.mT * attn_scale + causal, dim=-1)
    p_drop = (probs * drop_mask * scale).to(torch.bfloat16).double()
    o_ref = (p_drop @ vd).to(torch.bfloat16)
    dv_ref = (p_drop.mT @ gd).to(torch.bfloat16)
    dp_ref = (gd @ vd.mT) * drop_mask * scale
    delta_ref = (gd * o_ref.double()).sum(-1, keepdim=True)
    ds_ref = (probs * (dp_ref - delta_ref) * attn_scale).to(torch.bfloat16).double()
    dq_ref = (ds_ref @ kd).to(torch.bfloat16)
    dk_ref = (ds_ref.mT @ qd).to(torch.bfloat16)

    torch.testing.assert_close(out.cpu(), o_ref, rtol=_RTOL, atol=_ATOL)
    torch.testing.assert_close(leaves[0].grad.cpu(), dq_ref, rtol=_RTOL, atol=_ATOL)  # ty: ignore[missing-union-attribute]
    torch.testing.assert_close(leaves[1].grad.cpu(), dk_ref, rtol=_RTOL, atol=_ATOL)  # ty: ignore[missing-union-attribute]
    torch.testing.assert_close(leaves[2].grad.cpu(), dv_ref, rtol=_RTOL, atol=_ATOL)  # ty: ignore[missing-union-attribute]
    del out, leaves

    sources, grad = _sdpa_inputs("full")
    timed = []
    for run in range(1 + _SDPA_TIMED_RUNS):
        out_full, grads_full, records = _sdpa_run(context, sources, grad, dropout_p=_DROPOUT)
        assert out_full.dtype is torch.bfloat16
        assert bool(torch.isfinite(out_full.cpu()).all())
        assert all(bool(torch.isfinite(g.cpu()).all()) for g in grads_full)
        kernels = {record.kernel for record in records}
        assert "DOT" not in kernels, kernels
        assert sum(record.kernel == "WMMA_MATMUL" for record in records) == 7
        assert any(record.label == _OVERRIDEABLE_LABEL for record in records)
        if run:
            timed.append(records)
        del out_full, grads_full
    _report(
        context,
        f"SDPA BF16 overrideable (dropout {_DROPOUT}) full {_SDPA_SHAPES['full']} causal fwd+bwd",
        timed,
    )


@pytest.mark.parametrize("dropout_p", [0.0, _DROPOUT], ids=["math", "math-dropout"])
def test_bf16_sdpa_math_path_gpu_time(context: MemoryContext, dropout_p: float) -> None:
    register_device(context)
    size = "full"
    sources, grad = _sdpa_inputs(size)
    timed = []
    for run in range(1 + _SDPA_TIMED_RUNS):
        with sdpa_kernel(SDPBackend.MATH):
            out, grads, records = _sdpa_run(context, sources, grad, dropout_p=dropout_p)
        if dropout_p:
            assert out.dtype is torch.bfloat16
            assert bool(torch.isfinite(out.cpu()).all())
            assert all(bool(torch.isfinite(g.cpu()).all()) for g in grads)
        elif run == 0:
            leaves = [source.float().requires_grad_() for source in sources]
            q, k, v = (leaf.transpose(1, 2) for leaf in leaves)
            with sdpa_kernel(SDPBackend.MATH):
                expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            expected.backward(grad.float())
            torch.testing.assert_close(
                out.cpu(), expected.detach().to(torch.bfloat16), rtol=_RTOL, atol=_ATOL
            )
            for actual, leaf in zip(grads, leaves, strict=True):
                assert leaf.grad is not None
                wanted = leaf.grad.to(torch.bfloat16)
                torch.testing.assert_close(actual.cpu(), wanted, rtol=_RTOL, atol=_ATOL)
        kernels = {record.kernel for record in records}
        assert "FP32_MATMUL" in kernels, kernels
        assert "WMMA_MATMUL" not in kernels, kernels
        assert not any(record.label == _OVERRIDEABLE_LABEL for record in records)
        if run:
            timed.append(records)
    label = f"forced, dropout {dropout_p}" if dropout_p else "forced, dropout 0"
    _report(context, f"SDPA BF16 math ({label}) full {_SDPA_SHAPES[size]} causal fwd+bwd", timed)
