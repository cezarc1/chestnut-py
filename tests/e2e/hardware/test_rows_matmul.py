import statistics
import struct
import time
import zlib
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch

from chestnut_runtime import (
    DEFAULT_STREAM_OPTIONS,
    ROWS_MATMUL_BLOCK_SOURCE,
    ROWS_MATMUL_LOCAL_THREADS,
    ROWS_MATMUL_TILE_N,
    AmdCustomLaunchSpec,
    AmdElementwiseDType,
    MemoryContext,
)
from chestnut_runtime.amd_compiler import compile_hip, load_hsaco
from chestnut_runtime.amd_smu import AmdSmuClock

if TYPE_CHECKING:
    from collections.abc import Generator

    from chestnut_runtime.stream_trace import LaunchRecord

BF16 = AmdElementwiseDType.BF16
FP16 = AmdElementwiseDType.FP16
FP32 = AmdElementwiseDType.FP32
_TORCH = {BF16: torch.bfloat16, FP16: torch.float16, FP32: torch.float32}
_TICKS_PER_SECOND = 100_000_000
# Elements of guard band on each side of every buffer: 128 bytes of 16-bit values, so the
# data inside keeps the allocation's 16-byte alignment. Inputs are guarded with NaN: a read
# past an input that reached a stored sum would turn it into NaN. The output is guarded with
# a value no sum of the integer inputs can produce.
_GUARD = 64
_OUT_SENTINEL = -7.25
_MS = (2, 15, 16, 17, 32)
_KS = (1, 7, 8, 9, 31, 33, 72, 2056)
_NS = (1, 2, 15, 17, 33, 2048)
# The four decoder shapes, (n, k): attention square, MLP up, MLP down, tied head.
_DECODER_SHAPES = ((2048, 2048), (6144, 2048), (2048, 6144), (151936, 2048))
_COLD_BYTES = 160 << 20  # five times the 32 MB Infinity Cache: timed reads come from DRAM
_EVICT_BYTES = 64 << 20
_WARMUPS = 3
_ITERATIONS = 20
_FLOOR_GB_PER_SECOND = 150.0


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


def _guarded(values: torch.Tensor, sentinel: float) -> torch.Tensor:
    band = torch.full((_GUARD,), sentinel, dtype=values.dtype)
    return torch.cat((band, values.flatten(), band))


def _rows_matmul(
    context: MemoryContext,
    x: torch.Tensor,
    weights: torch.Tensor,
    out_dtype: AmdElementwiseDType | None,
) -> tuple[torch.Tensor, bool]:
    """Run on the device with guard bands around x, w and y; return y and whether all held."""
    dtype = BF16 if weights.dtype is torch.bfloat16 else FP16
    out_torch = _TORCH[FP32 if out_dtype is FP32 else dtype]
    (m, k), n = x.shape, weights.shape[0]
    buffers = (
        _guarded(x, float("nan")),
        _guarded(weights, float("nan")),
        _guarded(torch.zeros(m * n, dtype=out_torch), _OUT_SENTINEL),
    )
    vas = [context.allocate(buffer.nbytes) for buffer in buffers]
    try:
        for va, buffer in zip(vas, buffers, strict=True):
            context.write_va(va, _bytes(buffer))
        x_va, w_va, y_va = (
            va + _GUARD * buffer.element_size() for va, buffer in zip(vas, buffers, strict=True)
        )
        before = len(_records(context))
        context.run_amd_rows_matmul(dtype, (m, n, k), x_va, w_va, y_va, out_dtype=out_dtype)
        raws = [
            bytearray(context.read_va(va, buffer.nbytes))
            for va, buffer in zip(vas, buffers, strict=True)
        ]
        launched = [record.kernel for record in _records(context)[before:]]
        assert launched == ["ROWS_MATMUL"], launched
    finally:
        for va in vas:
            context.free(va)
    after = [torch.frombuffer(raw, dtype=b.dtype) for raw, b in zip(raws, buffers, strict=True)]
    # Inputs: every byte unchanged, guard bands included. Output: guard bands unchanged.
    inputs_held = all(
        _bytes(now) == _bytes(was) for now, was in zip(after[:2], buffers[:2], strict=True)
    )
    y = after[2]
    guards = torch.cat((y[:_GUARD], y[-_GUARD:]))
    held = inputs_held and bool((guards == _OUT_SENTINEL).all())
    return y[_GUARD:-_GUARD].reshape(m, n).clone(), held


def _small_integers(shape: tuple[int, ...], bound: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-bound, bound + 1, shape, generator=generator).float()


def test_rows_matmul_smallest_case_first(context: MemoryContext) -> None:
    # Two activation rows, one weight row, k = 1: the first launch of a new kernel.
    x = torch.tensor([[2.0], [-3.0]], dtype=torch.bfloat16)
    weights = torch.tensor([[5.0]], dtype=torch.bfloat16)
    actual, held = _rows_matmul(context, x, weights, None)
    assert held
    assert actual.tolist() == [[10.0], [-15.0]]


@pytest.mark.parametrize("dtype", [BF16, FP16], ids=str)
@pytest.mark.parametrize("out_dtype", [None, FP32], ids=["same", "fp32"])
def test_rows_matmul_matches_cpu_bitwise_on_every_edge_shape(
    context: MemoryContext, dtype: AmdElementwiseDType, out_dtype: AmdElementwiseDType | None
) -> None:
    # Integers with |w| <= 3 and |x| <= 2: every partial sum is an integer below 2**24, so
    # FP32 accumulation is exact in any order and the one rounding to the output dtype is
    # fully determined. Tolerance zero: a dropped, repeated or misplaced element, a wrong
    # row or column, or a read of a guard band (NaN) changes the bits. k covers one value,
    # values short of a 16-byte load (1, 7, 9, 31, 33), a multiple of 8 short of a full block
    # (72, 2056) and n covers tiles of 16 that are full, partial and single.
    # The sign of a zero sum is not part of the contract: the kernel's sums start from +0 and
    # pad short steps with +0 products, so where the CPU's sum is -0 (k = 1, a product with
    # a zero) the kernel's is +0. Adding +0 to both sides maps -0 to +0 and nothing else.
    torch_dtype = _TORCH[dtype]
    out_torch = _TORCH[FP32 if out_dtype is FP32 else dtype]
    failures = []
    for m in _MS:
        for k in _KS:
            for n in _NS:
                seed = zlib.crc32(repr((dtype, m, k, n)).encode())
                x = _small_integers((m, k), 2, seed).to(torch_dtype)
                weights = _small_integers((n, k), 3, seed + 1).to(torch_dtype)
                expected = (x.float() @ weights.float().T).to(out_torch) + 0.0
                actual, held = _rows_matmul(context, x, weights, out_dtype)
                actual = actual + 0.0
                if not held:
                    failures.append((m, n, k, "guard band changed"))
                mismatched = (actual.view(torch.uint8) != expected.view(torch.uint8)).nonzero()
                if mismatched.numel():
                    failures.append((m, n, k, f"{mismatched.numel()} bytes differ"))
    assert failures == []


@pytest.mark.parametrize("offset", ["x", "w"])
def test_rows_matmul_reads_rows_that_start_off_a_16_byte_boundary(
    context: MemoryContext, offset: str
) -> None:
    # k is a multiple of 8, but one operand starts 2 bytes into its allocation, so its rows
    # are not 16-byte aligned and the kernel must take its element-by-element path.
    m, n, k = 17, 40, 2048
    x = _small_integers((m, k), 2, 7).to(torch.bfloat16)
    weights = _small_integers((n, k), 3, 8).to(torch.bfloat16)
    x_shift, w_shift = (2, 0) if offset == "x" else (0, 2)
    x_va = context.allocate(m * k * 2 + 2)
    w_va = context.allocate(n * k * 2 + 2)
    y_va = context.allocate(m * n * 2)
    try:
        context.write_va(x_va + x_shift, _bytes(x))
        context.write_va(w_va + w_shift, _bytes(weights))
        context.run_amd_rows_matmul(BF16, (m, n, k), x_va + x_shift, w_va + w_shift, y_va)
        raw = bytearray(context.read_va(y_va, m * n * 2))
    finally:
        for va in (x_va, w_va, y_va):
            context.free(va)
    expected = (x.float() @ weights.float().T).to(torch.bfloat16)
    assert torch.equal(torch.frombuffer(raw, dtype=torch.bfloat16).reshape(m, n), expected)


@pytest.mark.parametrize("dtype", [BF16, FP16], ids=str)
@pytest.mark.parametrize("k", [64, 67], ids=["vector-rows", "element-rows"])
def test_rows_matmul_output_rounds_to_nearest_even(
    context: MemoryContext, dtype: AmdElementwiseDType, k: int
) -> None:
    # Weight row r sums to base + r exactly (FP32 holds it) against a row of ones, so odd r
    # land exactly halfway between two output values: 2**8 + r in BF16 and 2**11 + r in FP16
    # have spacing 2. Activation rows alternate +1 and -1, so both signs are tied.
    torch_dtype = _TORCH[dtype]
    base = 256.0 if dtype is BF16 else 2048.0
    m, n = 17, 48
    weights = torch.zeros(n, k)
    weights[:, 0] = base
    for row in range(n):
        weights[row, 1 : 1 + row % 24] = 1.0
        if row >= 24:
            weights[row] = -weights[row]
    weights = weights.to(torch_dtype)
    signs = torch.tensor([1.0 if row % 2 == 0 else -1.0 for row in range(m)])
    x = (signs[:, None] * torch.ones(m, k)).to(torch_dtype)
    exact = x.float() @ weights.float().T
    expected = exact.to(torch_dtype)
    assert float(expected[0, 1]) == base  # base + 1 ties to the even neighbour below
    assert float(expected[0, 3]) == base + 4  # base + 3 ties to the even neighbour above
    assert float(expected[1, 3]) == -base - 4
    # Every |sum| lies in [base, 2 * base), where the output spacing is 2: the other common
    # roundings of the odd sums give different bits, so the test tells them apart.
    truncated = exact.sign() * 2 * torch.floor(exact.abs() / 2)
    half_away = exact.sign() * 2 * torch.ceil(exact.abs() / 2)
    for other in (truncated, half_away):
        assert not torch.equal(other.to(torch_dtype), expected)
    actual, held = _rows_matmul(context, x, weights, None)
    assert held
    mismatched = (actual.view(torch.int16) != expected.view(torch.int16)).nonzero()
    assert mismatched.numel() == 0, [
        (tuple(index.tolist()), float(exact[tuple(index)]), float(actual[tuple(index)]))
        for index in mismatched[:8]
    ]


@pytest.mark.parametrize("dtype", [BF16, FP16], ids=str)
@pytest.mark.parametrize("out_dtype", [None, FP32], ids=["same", "fp32"])
@pytest.mark.parametrize(
    ("m", "n", "k"), [(17, 33, 9), (16, 2048, 2048), (32, 2048, 6144)], ids=str
)
def test_rows_matmul_random_values_accumulate_in_fp32(  # noqa: PLR0913, PLR0917 - shape and dtypes
    context: MemoryContext,
    dtype: AmdElementwiseDType,
    out_dtype: AmdElementwiseDType | None,
    m: int,
    n: int,
    k: int,
) -> None:
    # Normal values exercise the conversions of every mantissa bit. Reference: the exact sum
    # in FP64 (each product of two 16-bit values is exact in FP64; the FP64 sum's own error is
    # far below the bound). Tolerance: FP32 accumulation of k terms in any order stays within
    # k * 2**-24 * sum |x w| of the exact sum (the standard recursive-summation bound), and a
    # 16-bit output adds one rounding: half an ulp of its own, at most 2**-8 (BF16) or 2**-11
    # (FP16) of the value, plus FP16's subnormal spacing.
    torch_dtype = _TORCH[dtype]
    generator = torch.Generator().manual_seed(zlib.crc32(repr((dtype, m, n, k)).encode()))
    x = torch.randn(m, k, generator=generator).to(torch_dtype)
    weights = (torch.randn(n, k, generator=generator) * 0.05).to(torch_dtype)
    exact = x.double() @ weights.double().T
    bound = k * 2.0**-24 * (x.double().abs() @ weights.double().abs().T)
    if out_dtype is not FP32:
        half_ulp = 2.0**-8 if dtype is BF16 else 2.0**-11
        bound = bound + half_ulp * (exact.abs() + bound) + (2.0**-25 if dtype is FP16 else 0.0)
    actual, held = _rows_matmul(context, x, weights, out_dtype)
    assert held
    error = (actual.double() - exact).abs()
    worst = int(torch.argmax(error / bound))
    assert bool((error <= bound).all()), (worst, float(error.flatten()[worst]))


# A kernel built on the exported block as its docstring says, with row strides of its own:
# the shape of use a fused kernel makes of it (rows of a wider buffer).
_STRIDED_ENTRY = r"""
struct StridedRowsArgs {
  rows_u64 x, w, y;
  rows_u32 m, n, k, ldx, ldw, reserved;
};

extern "C" __attribute__((global, amdgpu_flat_work_group_size(ROWS_THREADS, ROWS_THREADS)))
void strided_rows(StridedRowsArgs args) {
  __attribute__((shared, aligned(16))) float scratch[ROWS_SCRATCH_FLOATS];
  const rows_u32 n0 = __builtin_amdgcn_workgroup_id_x() * ROWS_TILE_N;
  const rows_u32 n_rows = args.n - n0 < ROWS_TILE_N ? args.n - n0 : ROWS_TILE_N;
  const rows_u32 m = args.m, k = args.k, ldx = args.ldx, ldw = args.ldw;
  const ROWS_GLOBAL rows_u16* x = (const ROWS_GLOBAL rows_u16*)args.x;
  const ROWS_GLOBAL rows_u16* w = (const ROWS_GLOBAL rows_u16*)args.w + (rows_u64)n0 * ldw;
  const bool vec = rows_vector_ok(x, ldx, w, ldw, k);
  rows_f32x8 acc[2] = {};
  if (m > 16u) {
    if (vec) rows_wave_partial<2, true>(acc, x, ldx, m, w, ldw, n_rows, k);
    else rows_wave_partial<2, false>(acc, x, ldx, m, w, ldw, n_rows, k);
  } else {
    if (vec) rows_wave_partial<1, true>(acc, x, ldx, m, w, ldw, n_rows, k);
    else rows_wave_partial<1, false>(acc, x, ldx, m, w, ldw, n_rows, k);
  }
  for (rows_u32 t = 0; 16u * t < m; t++) {
    if (t > 0u) chestnut_sync_wg();
    rows_store_partial(scratch, t == 0u ? acc[0] : acc[1]);
    chestnut_sync_wg();
    for (rows_u32 idx = __builtin_amdgcn_workitem_id_x(); idx < 256u; idx += ROWS_THREADS) {
      const rows_u32 row = 16u * t + rows_element_m(idx), col = rows_element_n(idx);
      if (row < m && col < n_rows)
        ((ROWS_GLOBAL float*)args.y)[(rows_u64)row * args.n + n0 + col] =
            rows_group_sum(scratch, idx);
    }
  }
}
"""
_PAD_SENTINEL = 0.375  # exact in BF16, not an integer: any of it in a sum shows


@pytest.mark.parametrize(("k", "stride"), [(67, 72), (2047, 2048)], ids=str)
def test_the_exported_block_reads_nothing_past_k_with_wider_rows(
    context: MemoryContext, k: int, stride: int
) -> None:
    # Row strides that are multiples of 8 with k that is not: every row of x and w is padded
    # from k to its stride, and after the last row, with a non-integer sentinel inside these
    # allocations. Any value at or past k that reached a sum makes it non-integer; a 16-byte
    # tail load at k - k % 8 would read k % 8 values of k and 8 - k % 8 of padding.
    m, n = 17, 20
    x = _small_integers((m, k), 2, k).to(torch.bfloat16)
    weights = _small_integers((n, k), 3, k + 1).to(torch.bfloat16)
    tail = torch.full((_GUARD,), _PAD_SENTINEL, dtype=torch.bfloat16)

    def padded(rows: torch.Tensor) -> torch.Tensor:
        wide = torch.full((rows.shape[0], stride), _PAD_SENTINEL, dtype=torch.bfloat16)
        wide[:, :k] = rows
        return torch.cat((wide.flatten(), tail))

    x_buffer, w_buffer = padded(x), padded(weights)
    y_buffer = _guarded(torch.zeros(m * n), _OUT_SENTINEL)
    source = "#define ROWS_BF16 1\n" + ROWS_MATMUL_BLOCK_SOURCE + _STRIDED_ENTRY
    kernel = load_hsaco(compile_hip(source, arch="gfx1200"))
    vas = [context.allocate(b.nbytes) for b in (x_buffer, w_buffer, y_buffer)]
    try:
        for va, buffer in zip(vas, (x_buffer, w_buffer, y_buffer), strict=True):
            context.write_va(va, _bytes(buffer))
        y_va = vas[2] + _GUARD * 4
        args = struct.pack("<3Q6I", vas[0], vas[1], y_va, m, n, k, stride, stride, 0)
        context.run_amd_custom_kernel(
            AmdCustomLaunchSpec(
                kernel,
                args.ljust(kernel.kernarg_segment_size, b"\0"),
                global_threads=-(-n // ROWS_MATMUL_TILE_N) * ROWS_MATMUL_LOCAL_THREADS,
                local_threads=ROWS_MATMUL_LOCAL_THREADS,
                read_spans=((vas[0], x_buffer.nbytes), (vas[1], w_buffer.nbytes)),
                write_spans=((y_va, m * n * 4),),
                kernel_name="strided_rows",
            )
        )
        raw = bytearray(context.read_va(vas[2], y_buffer.nbytes))
    finally:
        for va in vas:
            context.free(va)
    y = torch.frombuffer(raw, dtype=torch.float32)
    guards = torch.cat((y[:_GUARD], y[-_GUARD:]))
    assert bool((guards == _OUT_SENTINEL).all())
    actual = y[_GUARD:-_GUARD].reshape(m, n)
    expected = x.float() @ weights.float().T
    mismatched = (actual != expected).nonzero()
    assert mismatched.numel() == 0, [
        (tuple(i.tolist()), float(actual[tuple(i)]), float(expected[tuple(i)]))
        for i in mismatched[:4]
    ]


def test_rows_matmul_refuses_an_output_overlapping_an_input(context: MemoryContext) -> None:
    m, n, k = 4, 8, 16
    x_va, w_va = context.allocate(m * k * 2), context.allocate(n * k * 2)
    try:
        before = len(_records(context))
        with pytest.raises(ValueError, match="output overlaps input x"):
            context.run_amd_rows_matmul(BF16, (m, n, k), x_va, w_va, x_va + 16)
        with pytest.raises(ValueError, match="output overlaps input w"):
            context.run_amd_rows_matmul(BF16, (m, n, k), x_va, w_va, w_va)
        assert len(_records(context)) == before  # refused before any launch
    finally:
        for va in (x_va, w_va):
            context.free(va)


def test_rows_matmul_capture_and_replay_give_the_eager_bytes(context: MemoryContext) -> None:
    m, n, k = 16, 6144, 2048
    generator = torch.Generator().manual_seed(20261218)
    x = torch.randn(m, k, generator=generator).to(torch.bfloat16)
    weights = (torch.randn(n, k, generator=generator) * 0.05).to(torch.bfloat16)
    x_va, w_va = context.allocate(m * k * 2), context.allocate(n * k * 2)
    y_eager, y_graph = context.allocate(m * n * 4), context.allocate(m * n * 4)
    try:
        context.write_va(x_va, _bytes(x))
        context.write_va(w_va, _bytes(weights))
        context.write_va(y_graph, b"\xff" * (m * n * 4))
        context.run_amd_rows_matmul(BF16, (m, n, k), x_va, w_va, y_eager, out_dtype=FP32)
        eager = context.read_va(y_eager, m * n * 4)
        graph = context.graph_capture_begin()
        try:
            context.run_amd_rows_matmul(BF16, (m, n, k), x_va, w_va, y_graph, out_dtype=FP32)
            context.graph_capture_end(graph)
            assert context.read_va(y_graph, m * n * 4) == b"\xff" * (m * n * 4)
            for _ in range(3):
                context.graph_replay(graph)
            context.synchronize()
            assert context.read_va(y_graph, m * n * 4) == eager
        finally:
            context.graph_reset(graph)
    finally:
        for va in (x_va, w_va, y_eager, y_graph):
            context.free(va)
    exact = x.double() @ weights.double().T
    bound = k * 2.0**-24 * (x.double().abs() @ weights.double().abs().T)
    actual = torch.frombuffer(bytearray(eager), dtype=torch.float32).double().reshape(m, n)
    assert bool(((actual - exact).abs() <= bound).all())


def _clocks(context: MemoryContext) -> str:
    pinned = {entry.clock: entry.megahertz for entry in context.clock_frequencies}
    return f"[GFX {pinned.get(AmdSmuClock.GFXCLK)} MHz, UCLK {pinned.get(AmdSmuClock.UCLK)} MHz]"


@pytest.mark.parametrize("m", [16, 32])
@pytest.mark.parametrize(("n", "k"), _DECODER_SHAPES, ids=str)
def test_rows_matmul_gpu_time_on_decoder_shapes(
    context: MemoryContext, m: int, n: int, k: int
) -> None:
    # Weights are read from several copies in turn, more bytes than the Infinity Cache holds,
    # as a decode step reads each weight once. Bandwidth is weight bytes over GPU time from
    # the stream trace's per-launch timestamps.
    weight_bytes = n * k * 2
    copies = max(1, -(-_COLD_BYTES // weight_bytes))
    x = _small_integers((m, k), 2, n + k + 1).to(torch.bfloat16)
    weights = _small_integers((n, k), 3, n + k).to(torch.bfloat16)
    payload = _bytes(weights)
    w_vas = [context.allocate(weight_bytes) for _ in range(copies)]
    x_va, y_va = context.allocate(m * k * 2), context.allocate(m * n * 2)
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
            context.run_amd_rows_matmul(BF16, (m, n, k), x_va, w_vas[index % copies], y_va)
        context.synchronize()
        wall = time.perf_counter() - started
        spent = context.stream_counters().diff(counters)
        raw = bytearray(context.read_va(y_va, m * n * 2))
        records = [r for r in _records(context)[before:] if r.kernel == "ROWS_MATMUL"]
    finally:
        for va in (*w_vas, x_va, y_va, evict):
            context.free(va)
    expected = (x.float() @ weights.float().T).to(torch.bfloat16)
    assert torch.equal(torch.frombuffer(raw, dtype=torch.bfloat16).reshape(m, n), expected)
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
        f"ROWS_MATMUL BF16 m={m} {k}->{n}: GPU median {median * 1e6:.1f} us "
        f"({median_rate:.1f} GB/s), best {best * 1e6:.1f} us "
        f"({weight_bytes / best / 1e9:.1f} GB/s) over {_ITERATIONS} launches after "
        f"{_WARMUPS} warmups, {copies} weight copies; wall {wall * 1e3:.1f} ms for "
        f"{spent.launches} launches, {spent.usb_writes} USB writes, {spent.usb_reads} USB "
        f"reads, sync waits {dict(spent.sync_waits)} {_clocks(context)}"
    )
    if weight_bytes > 2048 * 2048 * 2:
        assert median_rate >= _FLOOR_GB_PER_SECOND
