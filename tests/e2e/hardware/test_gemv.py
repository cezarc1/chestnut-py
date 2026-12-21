import statistics
import time
import zlib
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch

from chestnut_runtime import (
    DEFAULT_STREAM_OPTIONS,
    GEMV_ROWS_PER_GROUP,
    AmdElementwiseDType,
    MemoryContext,
)
from chestnut_runtime.amd_smu import AmdSmuClock

if TYPE_CHECKING:
    from collections.abc import Generator

    from chestnut_runtime.stream_trace import LaunchRecord

BF16 = AmdElementwiseDType.BF16
FP16 = AmdElementwiseDType.FP16
FP32 = AmdElementwiseDType.FP32
_TORCH = {BF16: torch.bfloat16, FP16: torch.float16, FP32: torch.float32}
_TICKS_PER_SECOND = 100_000_000
_GUARD = 64  # output elements of sentinel on each side of y
_SENTINEL = -7.0
_KS = (1, 7, 8, 9, 31, 33, 2048, 6144)
_NS = (1, 2, GEMV_ROWS_PER_GROUP - 1, GEMV_ROWS_PER_GROUP + 1, 2048, 6144)
# The four decoder shapes, (n, k): attention square, MLP up, MLP down, tied head.
_DECODER_SHAPES = ((2048, 2048), (6144, 2048), (2048, 6144), (151936, 2048))
_COLD_BYTES = 160 << 20  # five times the 32 MB Infinity Cache: timed reads come from DRAM
_EVICT_BYTES = 64 << 20
_WARMUPS = 3
_ITERATIONS = 20
_FLOOR_GB_PER_SECOND = 100.0


@pytest.fixture(scope="module")
def context() -> "Generator[MemoryContext]":
    with MemoryContext.open(
        timeout=60.0, stream_options=replace(DEFAULT_STREAM_OPTIONS, trace=True)
    ) as opened:
        yield opened


def _bytes(tensor: torch.Tensor) -> bytes:
    return bytes(tensor.contiguous().view(torch.uint8).numpy().tobytes())


def _records(context: MemoryContext) -> "tuple[LaunchRecord, ...]":
    trace = context.stream_trace()  # None until the context's first dispatch
    return () if trace is None else trace.records()


def _gemv(
    context: MemoryContext,
    weights: torch.Tensor,
    x: torch.Tensor,
    out_dtype: AmdElementwiseDType | None,
) -> tuple[torch.Tensor, bool]:
    """Run on the device with sentinel guard bands around y; return y and whether they held."""
    dtype = BF16 if weights.dtype is torch.bfloat16 else FP16
    out_torch = _TORCH[FP32 if out_dtype is FP32 else dtype]
    n, k = weights.shape
    padded = torch.full((n + 2 * _GUARD,), _SENTINEL, dtype=out_torch)
    size = padded.element_size()
    vas = [context.allocate(n * k * 2), context.allocate(k * 2), context.allocate(padded.nbytes)]
    try:
        for va, tensor in zip(vas, (weights, x, padded), strict=True):
            context.write_va(va, _bytes(tensor))
        before = len(_records(context))
        context.run_amd_gemv(
            dtype, (n, k), vas[0], vas[1], vas[2] + _GUARD * size, out_dtype=out_dtype
        )
        raw = bytearray(context.read_va(vas[2], padded.nbytes))
        launched = [record.kernel for record in _records(context)[before:]]
        assert launched == ["GEMV"], launched
    finally:
        for va in vas:
            context.free(va)
    result = torch.frombuffer(raw, dtype=out_torch)
    guards = torch.cat((result[:_GUARD], result[-_GUARD:]))
    return result[_GUARD:-_GUARD].clone(), bool((guards == _SENTINEL).all())


def _small_integers(shape: tuple[int, ...], bound: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-bound, bound + 1, shape, generator=generator).float()


@pytest.mark.parametrize("dtype", [BF16, FP16], ids=str)
@pytest.mark.parametrize("out_dtype", [None, FP32], ids=["same", "fp32"])
def test_gemv_matches_cpu_bitwise_on_every_edge_shape(
    context: MemoryContext, dtype: AmdElementwiseDType, out_dtype: AmdElementwiseDType | None
) -> None:
    # Integers with |w| <= 3 and |x| <= 2: every partial sum is an integer below 2**24 (and
    # below FP16's maximum), so FP32 accumulation is exact in any order and the one rounding
    # to the output dtype is fully determined. Tolerance zero: a dropped, repeated or
    # misplaced element, or a wrong row, changes the bits.
    torch_dtype = _TORCH[dtype]
    out_torch = _TORCH[FP32 if out_dtype is FP32 else dtype]
    failures = []
    for k in _KS:
        for n in _NS:
            seed = zlib.crc32(repr((dtype, k, n)).encode())
            weights = _small_integers((n, k), 3, seed).to(torch_dtype)
            x = _small_integers((k,), 2, seed + 1).to(torch_dtype)
            expected = (weights.float() @ x.float()).to(out_torch)
            actual, guards_held = _gemv(context, weights, x, out_dtype)
            if not guards_held:
                failures.append((n, k, "guard band written"))
            mismatched = (actual.view(torch.uint8) != expected.view(torch.uint8)).nonzero()
            if mismatched.numel():
                failures.append((n, k, f"{mismatched.numel()} bytes differ"))
    assert failures == []


def test_gemv_reads_weights_that_start_off_a_16_byte_boundary(context: MemoryContext) -> None:
    # k is a multiple of 8, but w starts 2 bytes into its allocation, so the rows are not
    # 16-byte aligned and the kernel must take its one-element-per-lane path.
    n, k = 40, 2048
    weights = _small_integers((n, k), 3, 7).to(torch.bfloat16)
    x = _small_integers((k,), 2, 8).to(torch.bfloat16)
    w_va, x_va, y_va = (
        context.allocate(n * k * 2 + 2),
        context.allocate(k * 2),
        context.allocate(n * 2),
    )
    try:
        context.write_va(w_va + 2, _bytes(weights))
        context.write_va(x_va, _bytes(x))
        context.run_amd_gemv(BF16, (n, k), w_va + 2, x_va, y_va)
        raw = bytearray(context.read_va(y_va, n * 2))
    finally:
        for va in (w_va, x_va, y_va):
            context.free(va)
    expected = (weights.float() @ x.float()).to(torch.bfloat16)
    assert torch.equal(torch.frombuffer(raw, dtype=torch.bfloat16), expected)


@pytest.mark.parametrize("dtype", [BF16, FP16], ids=str)
@pytest.mark.parametrize("k", [64, 67], ids=["vector-rows", "element-rows"])
def test_gemv_output_rounds_to_nearest_even(
    context: MemoryContext, dtype: AmdElementwiseDType, k: int
) -> None:
    # Row r sums to base + r exactly (FP32 holds it), so odd r land exactly halfway between
    # two output values: 2**8 + r in BF16 and 2**11 + r in FP16 have spacing 2.
    torch_dtype = _TORCH[dtype]
    base = 256.0 if dtype is BF16 else 2048.0
    n = 48
    weights = torch.zeros(n, k)
    weights[:, 0] = base
    for row in range(n):
        ones = row % 24
        weights[row, 1 : 1 + ones] = 1.0
        if row >= 24:
            weights[row] = -weights[row]
    weights = weights.to(torch_dtype)
    x = torch.ones(k, dtype=torch_dtype)
    exact = weights.float() @ x.float()
    expected = exact.to(torch_dtype)
    assert float(expected[1]) == base  # base + 1 ties to the even neighbour below
    assert float(expected[3]) == base + 4  # base + 3 ties to the even neighbour above
    assert float(expected[25]) == -base
    # Every |sum| lies in [base, 2 * base), where the output spacing is 2: the other common
    # roundings of the odd sums give different bits, so the test tells them apart.
    truncated = exact.sign() * 2 * torch.floor(exact.abs() / 2)
    half_away = exact.sign() * 2 * torch.ceil(exact.abs() / 2)
    for other in (truncated, half_away):
        assert not torch.equal(other.to(torch_dtype), expected)
    actual, guards_held = _gemv(context, weights, x, None)
    assert guards_held
    mismatched = (actual.view(torch.int16) != expected.view(torch.int16)).nonzero().flatten()
    assert mismatched.numel() == 0, [
        (int(r), float(exact[r]), float(actual[r]), float(expected[r])) for r in mismatched[:8]
    ]


@pytest.mark.parametrize("dtype", [BF16, FP16], ids=str)
@pytest.mark.parametrize("out_dtype", [None, FP32], ids=["same", "fp32"])
@pytest.mark.parametrize(("n", "k"), [(33, 9), (2048, 2048), (2048, 6144)], ids=str)
def test_gemv_random_values_accumulate_in_fp32(
    context: MemoryContext,
    dtype: AmdElementwiseDType,
    out_dtype: AmdElementwiseDType | None,
    n: int,
    k: int,
) -> None:
    # Normal values exercise the conversions of every mantissa bit. Reference: the exact sum
    # in FP64 (each product of two 16-bit values is exact in FP64; the FP64 sum's own error is
    # far below the bound). Tolerance: FP32 accumulation of k terms in any order stays within
    # k * 2**-24 * sum |w x| of the exact sum (the standard recursive-summation bound), and a
    # 16-bit output adds one rounding: half an ulp of its own, at most 2**-8 (BF16) or 2**-11
    # (FP16) of the value, plus FP16's subnormal spacing.
    torch_dtype = _TORCH[dtype]
    generator = torch.Generator().manual_seed(zlib.crc32(repr((dtype, n, k)).encode()))
    weights = (torch.randn(n, k, generator=generator) * 0.05).to(torch_dtype)
    x = torch.randn(k, generator=generator).to(torch_dtype)
    exact = weights.double() @ x.double()
    bound = k * 2.0**-24 * (weights.double().abs() @ x.double().abs())
    if out_dtype is not FP32:
        half_ulp = 2.0**-8 if dtype is BF16 else 2.0**-11
        bound = bound + half_ulp * (exact.abs() + bound) + (2.0**-25 if dtype is FP16 else 0.0)
    actual, guards_held = _gemv(context, weights, x, out_dtype)
    assert guards_held
    error = (actual.double() - exact).abs()
    worst = int(torch.argmax(error / bound))
    assert bool((error <= bound).all()), (worst, float(error[worst]), float(bound[worst]))


def test_gemv_capture_and_replay_give_the_eager_bytes(context: MemoryContext) -> None:
    n, k = 6144, 2048
    generator = torch.Generator().manual_seed(20261218)
    weights = (torch.randn(n, k, generator=generator) * 0.05).to(torch.bfloat16)
    x = torch.randn(k, generator=generator).to(torch.bfloat16)
    w_va, x_va = context.allocate(n * k * 2), context.allocate(k * 2)
    y_eager, y_graph = context.allocate(n * 4), context.allocate(n * 4)
    try:
        context.write_va(w_va, _bytes(weights))
        context.write_va(x_va, _bytes(x))
        context.write_va(y_graph, b"\xff" * (n * 4))
        context.run_amd_gemv(BF16, (n, k), w_va, x_va, y_eager, out_dtype=FP32)
        eager = context.read_va(y_eager, n * 4)
        graph = context.graph_capture_begin()
        try:
            context.run_amd_gemv(BF16, (n, k), w_va, x_va, y_graph, out_dtype=FP32)
            context.graph_capture_end(graph)
            assert context.read_va(y_graph, n * 4) == b"\xff" * (n * 4)  # capture never runs
            for _ in range(3):
                context.graph_replay(graph)
            context.synchronize()
            assert context.read_va(y_graph, n * 4) == eager
        finally:
            context.graph_reset(graph)
    finally:
        for va in (w_va, x_va, y_eager, y_graph):
            context.free(va)
    # The eager result itself, against the FP32-accumulation bound of the random-value test.
    exact = weights.double() @ x.double()
    bound = k * 2.0**-24 * (weights.double().abs() @ x.double().abs())
    actual = torch.frombuffer(bytearray(eager), dtype=torch.float32).double()
    assert bool(((actual - exact).abs() <= bound).all())


def _clocks(context: MemoryContext) -> str:
    pinned = {entry.clock: entry.megahertz for entry in context.clock_frequencies}
    return f"[GFX {pinned.get(AmdSmuClock.GFXCLK)} MHz, UCLK {pinned.get(AmdSmuClock.UCLK)} MHz]"


@pytest.mark.parametrize(("n", "k"), _DECODER_SHAPES, ids=str)
def test_gemv_gpu_time_on_decoder_shapes(context: MemoryContext, n: int, k: int) -> None:
    # Weights are read from several copies in turn, more bytes than the Infinity Cache holds,
    # as a decode step reads each weight once. Bandwidth is weight bytes over GPU time from
    # the stream trace's per-launch timestamps.
    weight_bytes = n * k * 2
    copies = max(1, -(-_COLD_BYTES // weight_bytes))
    weights = _small_integers((n, k), 3, n + k).to(torch.bfloat16)
    x = _small_integers((k,), 2, n + k + 1).to(torch.bfloat16)
    payload = _bytes(weights)
    w_vas = [context.allocate(weight_bytes) for _ in range(copies)]
    x_va, y_va = context.allocate(k * 2), context.allocate(n * 2)
    evict = context.allocate(_EVICT_BYTES)
    try:
        for va in w_vas:
            context.write_va(va, payload)
        # The last weights written can still sit in the Infinity Cache; writing another
        # cache's worth after them leaves every timed read to DRAM.
        context.write_va(evict, bytes(_EVICT_BYTES))
        context.write_va(x_va, _bytes(x))
        context.synchronize()
        before = len(_records(context))
        counters = context.stream_counters()
        started = time.perf_counter()
        for index in range(_WARMUPS + _ITERATIONS):
            context.run_amd_gemv(BF16, (n, k), w_vas[index % copies], x_va, y_va)
        context.synchronize()
        wall = time.perf_counter() - started
        spent = context.stream_counters().diff(counters)
        raw = bytearray(context.read_va(y_va, n * 2))
        records = [r for r in _records(context)[before:] if r.kernel == "GEMV"]
    finally:
        for va in (*w_vas, x_va, y_va, evict):
            context.free(va)
    expected = (weights.float() @ x.float()).to(torch.bfloat16)
    assert torch.equal(torch.frombuffer(raw, dtype=torch.bfloat16), expected)
    assert len(records) == _WARMUPS + _ITERATIONS
    ticks = []
    for record in records[_WARMUPS:]:
        assert record.gpu_start_ticks is not None
        assert record.gpu_end_ticks is not None
        ticks.append(record.gpu_end_ticks - record.gpu_start_ticks)
    median = statistics.median(ticks) / _TICKS_PER_SECOND
    best = min(ticks) / _TICKS_PER_SECOND
    median_rate = weight_bytes / median / 1e9
    print(  # noqa: T201 - the measurement is this test's output
        f"GEMV BF16 {k}->{n}: GPU median {median * 1e6:.1f} us ({median_rate:.1f} GB/s), "
        f"best {best * 1e6:.1f} us ({weight_bytes / best / 1e9:.1f} GB/s) over {_ITERATIONS} "
        f"launches after {_WARMUPS} warmups, {copies} weight copies; wall "
        f"{wall * 1e3:.1f} ms for {spent.launches} launches, {spent.usb_writes} USB writes, "
        f"{spent.usb_reads} USB reads, sync waits {dict(spent.sync_waits)} {_clocks(context)}"
    )
    if weight_bytes > 2048 * 2048 * 2:
        assert median_rate >= _FLOOR_GB_PER_SECOND
