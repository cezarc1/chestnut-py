"""Queued launches: many to a doorbell, one wait, in the order they were queued.

On the recorded boot and the stand-in card (``tests/fakes/nv_card_model.py``), with the real
``NvContext``, ``NvQueue``, ``NvLauncher`` and ``NvTransfer`` underneath. The stand-in follows a
chain of launch blocks as the card did in the queue probe (2026-12-20: each block's dependent
started once it finished, up to 64), runs each block's emulator with that block's own constants
and writes a release only where a block asks for one. Its emulators write what the kernels
would; nothing here is the card. Set ``CHESTNUT_NV_BOOT_TRACE`` to the recorded boot; the kernels
need Docker and the compiler image, or the disk cache, and skip without them.

The chain kernels are the probe's: launch k reads half k % 2 of one buffer back to front and
writes the other half, two kernels that do not commute taking turns, so a launch run out of
order, skipped or twice leaves a different answer.
"""

import struct
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from chestnut_runtime.nv_compute import NvLaunchError
from chestnut_runtime.nv_kernels import NvKernelSource, NvParam

WORDS = 300  # a half: two blocks of 256 threads, the second partly idle
BLOCK = 256
_STEP = """extern "C" __global__ void {name}(unsigned *dst, const unsigned *src, unsigned n) {{
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {{ unsigned v = src[n - 1u - i]; dst[i] = {body}; }}
}}
"""
STEP_A = NvKernelSource(
    "queue_step_a",
    (NvParam.PTR, NvParam.PTR, NvParam.U32),
    _STEP.format(name="queue_step_a", body="v * 3u + 1u"),
)
STEP_B = NvKernelSource(
    "queue_step_b",
    (NvParam.PTR, NvParam.PTR, NvParam.U32),
    _STEP.format(name="queue_step_b", body="v ^ (v >> 7)"),
)


def host_step(x: np.ndarray, k: int) -> np.ndarray:
    """Return what launch ``k`` of the chain writes, given the half it reads."""
    r = x[::-1]
    if k % 2 == 0:
        return (r * np.uint32(3) + np.uint32(1)).astype(np.uint32)
    return (r ^ (r >> np.uint32(7))).astype(np.uint32)


def _emulator(k: int) -> Callable[[Any, bytes, list[int], list[int]], None]:
    def emulate(model: Any, constants: bytes, grid: list[int], block: list[int]) -> None:  # noqa: ANN401
        dst, src, n = struct.unpack_from("<QQI", constants, 0x160)
        assert grid[0] * block[0] >= n, "launched with too few threads"
        x = np.frombuffer(model.va_read(src, 4 * n), dtype=np.uint32)
        model.va_write(dst, host_step(x, k).tobytes())

    return emulate


class Chain:
    """Two halves of one card buffer, the launches queued on them, and the host's answer."""

    def __init__(self, context: Any) -> None:  # noqa: ANN401 - NvContext
        self.context = context
        self.base = int(context.allocate(2 * WORDS * 4))
        self.host = (np.arange(WORDS, dtype=np.uint64) * 2654435761 + 12345).astype(np.uint32)
        context.write_va(self.base, self.host.tobytes())
        self.steps = 0

    def half(self, parity: int) -> int:
        return self.base + parity % 2 * WORDS * 4

    def enqueue(self, count: int) -> None:
        for _ in range(count):
            k = self.steps
            kernel = (STEP_A, STEP_B)[k % 2]
            args = [self.half(k + 1), self.half(k), WORDS]
            self.context.enqueue(kernel, args, grid=(-(-WORDS // BLOCK), 1, 1), block=(BLOCK, 1, 1))
            self.host = host_step(self.host, k)
            self.steps += 1

    def wrong(self) -> int:
        got = np.frombuffer(self.context.read_va(self.half(self.steps), WORDS * 4), np.uint32)
        return int(np.count_nonzero(got != self.host))


@pytest.fixture
def queued(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> tuple[Any, Any]:  # noqa: ANN401
    from tests.unit.runtime.test_nv_compute import compiled  # noqa: PLC0415 - loads TinyGrad
    from tests.unit.runtime.test_nv_context import context_on_the_stand_in  # noqa: PLC0415

    cubins = [compiled(kernel) for kernel in (STEP_A, STEP_B)]  # skip before the boot replays
    context, model = context_on_the_stand_in(monkeypatch, tmp_path)  # skips without the trace
    for k, (kernel, cubin) in enumerate(zip((STEP_A, STEP_B), cubins, strict=True)):
        model.register(kernel.name, cubin, _emulator(k))
    return context, model


def _doorbells_by_channel(context: Any, model: Any, monkeypatch: pytest.MonkeyPatch) -> list[str]:  # noqa: ANN401
    """Record each doorbell as "compute" or "copy", by the channel's token."""
    rung: list[str] = []
    compute = context._compute
    names = {compute.compute_channel.token: "compute", compute.copy_channel.token: "copy"}
    doorbell = model.doorbell

    def recorded(token: int) -> None:
        rung.append(names[token & 0xFFFF])
        doorbell(token)

    monkeypatch.setattr(model, "doorbell", recorded)
    return rung


def _frozen_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    from chestnut_runtime import nv_context  # noqa: PLC0415

    now = [1000.0]
    monkeypatch.setattr(nv_context, "time", SimpleNamespace(monotonic=lambda: now[0]))
    return now


# -- one doorbell, one wait, in order --------------------------------------------------------
@pytest.mark.parametrize("count", [1, 2, 5, 64])
def test_queued_launches_ring_one_compute_doorbell_and_run_in_the_order_queued(
    queued: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    context, model = queued
    chain = Chain(context)
    launches = len(model.launches)
    rung = _doorbells_by_channel(context, model, monkeypatch)
    chain.enqueue(count)
    assert (rung, len(model.launches)) == ([], launches)  # queued: nothing has run
    context.flush()
    assert rung.count("compute") == 1
    assert len(model.launches) - launches == count
    assert chain.wrong() == 0


def test_a_flush_waits_once_for_the_last_launch_blocks_own_release(
    queued: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    context, _model = queued
    chain = Chain(context)
    chain.enqueue(3)
    compute, waits = context._compute, []
    wait = compute.wait

    def recorded(va: int, value: int, what: str, timeout_s: float) -> None:
        waits.append(what)
        wait(va, value, what, timeout_s)

    monkeypatch.setattr(compute, "wait", recorded)
    context.flush()
    assert waits == ["a flush of 3 launches (queue_step_a to queue_step_a): the last's release"]


def test_launch_is_a_flush_of_one_and_sends_fewer_dock_writes_than_the_launch_it_replaced(
    queued: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The launch it replaced made 8 writes: constants, two semaphores, the launch block, the
    # pushbuffer, the ring entry, GPPut and the doorbell. A flush of one makes 6: its semaphore,
    # its launch block and constants in one write, the pushbuffer, ring entry, GPPut, doorbell.
    _frozen_clock(monkeypatch)
    context, model = queued
    chain = Chain(context)
    args = [chain.half(1), chain.half(0), WORDS]
    context.launch(STEP_A, args, grid=(2, 1, 1), block=(BLOCK, 1, 1))  # loads, maps the region
    writes, copies = model.writes, model.copies
    context.launch(STEP_A, args, grid=(2, 1, 1), block=(BLOCK, 1, 1))
    assert (model.writes - writes, model.copies - copies) == (6, 0)


def test_a_65th_enqueue_flushes_the_64_before_it_and_no_chain_passes_64(
    queued: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chestnut_runtime import nv_queue  # noqa: PLC0415

    context, model = queued
    assert nv_queue.MOST == 64  # the longest chain run on the card
    chain = Chain(context)
    launches = len(model.launches)
    rung = _doorbells_by_channel(context, model, monkeypatch)
    chain.enqueue(64)
    assert rung.count("compute") == 0
    chain.enqueue(1)
    assert (rung.count("compute"), len(model.launches) - launches) == (1, 64)
    chain.enqueue(64 + 37)  # a chain that crosses two more flushes of its own
    assert chain.wrong() == 0  # the read flushed the rest: 166 in all, in order
    assert rung.count("compute") == 3
    assert len(model.launches) - launches == 166


@pytest.mark.parametrize(("count", "by_ring"), [(4, False), (8, True), (64, True)])
def test_the_launch_blocks_go_by_the_window_when_small_and_by_one_ring_round_above(
    queued: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch, count: int, by_ring: bool
) -> None:
    # Each of these launches is a 256-byte launch block and 512 bytes of constants: 4 make 3 KB,
    # under nv_queue.RING_FROM; 8 make 6 KB. Within the health check's second the ring round
    # does not check the card again (no 512 KB read of the dock).
    from chestnut_runtime import nv_queue  # noqa: PLC0415

    now = _frozen_clock(monkeypatch)
    context, model = queued
    chain = Chain(context)
    chain.enqueue(count)
    reads, copies = model.whole_dock_reads, model.copies
    rung = _doorbells_by_channel(context, model, monkeypatch)
    context.flush()
    assert (count * 0x300 >= nv_queue.RING_FROM) is by_ring
    assert model.copies - copies == (1 if by_ring else 0)
    assert rung == (["copy", "compute"] if by_ring else ["compute"])
    assert model.whole_dock_reads == reads
    now[0] += 1.0  # a second later the flush checks the card first, once
    chain.enqueue(count)
    context.flush()
    assert model.whole_dock_reads == reads + 1
    assert chain.wrong() == 0


def test_each_launch_block_has_its_own_constants_and_only_the_last_releases(
    queued: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chestnut_runtime.nv_tinygrad import load  # noqa: PLC0415

    qmd_type = load("tinygrad.runtime.support.nv.program").QMD
    context, model = queued
    chain = Chain(context)
    chain.enqueue(3)
    blocks: list[Any] = []
    run = model.run_launch_block

    def seen(qmd_va: int) -> int | None:
        blocks.append((qmd_va, qmd_type("NV", bytearray(model.va_read(qmd_va, 0x100)))))
        following = run(qmd_va)
        assert following is None or isinstance(following, int)
        return following

    monkeypatch.setattr(model, "run_launch_block", seen)
    context.flush()
    vas = [va for va, _ in blocks]
    assert len(vas) == 3
    assert all(va % 256 == 0 for va in vas)
    for i, (va, qmd) in enumerate(blocks):
        bank0 = int(qmd.read("constant_buffer_addr_lower_0"))
        bank0 |= int(qmd.read("constant_buffer_addr_upper_0")) << 32
        assert bank0 == va + 0x100  # its own, right after it
        last = i == len(blocks) - 1
        assert int(qmd.read("release0_enable")) == last
        assert int(qmd.read("dependent_qmd0_enable")) == (not last)
        if not last:
            assert int(qmd.read("dependent_qmd0_pointer")) << 8 == vas[i + 1]
    assert chain.wrong() == 0


# -- what flushes first ----------------------------------------------------------------------
@pytest.mark.parametrize("call", ["read_va", "read_va_into", "write_va", "synchronize", "close"])
def test_a_call_that_needs_the_queued_work_done_flushes_it_first(
    queued: tuple[Any, Any], call: str
) -> None:
    context, model = queued
    chain = Chain(context)
    chain.enqueue(3)
    launches = len(model.launches)
    out = chain.half(chain.steps)
    {
        "read_va": lambda: context.read_va(out, 4),
        "read_va_into": lambda: context.read_va_into(out, bytearray(4)),
        # the third launch reads half 0, so the write must come after it
        "write_va": lambda: context.write_va(chain.half(0), b"\x00" * 4),
        "synchronize": context.synchronize,
        "close": context.close,
    }[call]()
    assert len(model.launches) - launches == 3
    if call != "close":
        assert chain.wrong() == 0
        context.close()


def test_free_of_a_block_a_queued_launch_writes_flushes_before_it_unmaps(
    queued: tuple[Any, Any],
) -> None:
    # Without the flush the stand-in refuses the launch's write: the page is no longer mapped.
    context, model = queued
    chain = Chain(context)
    chain.enqueue(2)
    launches = len(model.launches)
    context.free(chain.base)
    assert len(model.launches) - launches == 2


def test_telemetry_allocate_and_launch_bound_leave_the_queue_alone(
    queued: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    context, model = queued
    chain = Chain(context)
    chain.enqueue(2)
    rung = _doorbells_by_channel(context, model, monkeypatch)
    context.read_telemetry()
    context.allocate(4096)
    context.launch_bound(STEP_A)
    assert rung == []
    assert chain.wrong() == 0


# -- refusals and failures -------------------------------------------------------------------
@pytest.mark.parametrize(
    ("args", "block", "error"),
    [
        ([0x1000, 0x1000], (BLOCK, 1, 1), "takes 3 arguments, got 2"),
        (b"\x00" * 20, (BLOCK, 1, 1), "declares its parameters' kinds"),
        ([0x1000, 0x1000, 4], (1025, 1, 1), "1025 threads"),
    ],
    ids=["wrong count", "bytes for kinds", "1,025 threads"],
)
def test_a_refusal_at_enqueue_sends_nothing_and_leaves_the_queue_as_it_was(
    queued: tuple[Any, Any], args: list[int] | bytes, block: tuple[int, int, int], error: str
) -> None:
    context, model = queued
    chain = Chain(context)
    chain.enqueue(2)
    writes = model.writes
    with pytest.raises(NvLaunchError, match=error):
        context.enqueue(STEP_A, args, grid=(1, 1, 1), block=block)
    assert model.writes == writes
    launches = len(model.launches)
    assert chain.wrong() == 0
    assert len(model.launches) - launches == 2  # the two queued before it, no more


def test_bytes_of_the_wrong_length_are_refused_at_enqueue_with_nothing_sent(
    queued: tuple[Any, Any],
) -> None:
    from chestnut_runtime.nv_kernels import amd_kernel  # noqa: PLC0415
    from tests.unit.runtime.test_nv_compute import compiled  # noqa: PLC0415

    kernel = amd_kernel(
        "elementwise",
        'extern "C" __global__ void __launch_bounds__(64) elementwise(unsigned long long a) {}',
    )
    compiled(kernel)
    context, model = queued
    chain = Chain(context)
    chain.enqueue(1)
    writes = model.writes
    with pytest.raises(NvLaunchError, match="9 bytes of parameters; nvcc's end at 8"):
        context.enqueue(kernel, bytes(9), grid=(1, 1, 1), block=(64, 1, 1))
    assert model.writes == writes
    assert chain.wrong() == 0


@pytest.mark.parametrize("failure", ["an MMU fault", "no release"])
def test_a_launch_that_fails_inside_a_flush_raises_there_and_every_later_call_is_refused(
    queued: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    # Review Focus 5. Which launch failed is not known on the card: one value is waited for.
    from chestnut_runtime.nv_card import NvGspRequestError  # noqa: PLC0415
    from chestnut_runtime.nv_gsp_rpc import GspFunction  # noqa: PLC0415

    context, model = queued
    chain = Chain(context)
    monkeypatch.setattr(context._compute, "_timeout_s", 0.3)  # as NvContext.open(timeout=0.3)
    ran = model.run_launch_block
    blocks = [0]

    def the_fifth_fails(qmd_va: int) -> int | None:
        blocks[0] += 1
        if blocks[0] == 5:  # its writes are lost and nothing after it releases a value
            model.launch_block_releases = False
            if failure == "an MMU fault":
                model.send(GspFunction.MMU_FAULT_QUEUED, bytes(16))
        following = ran(qmd_va)
        assert following is None or isinstance(following, int)
        return following

    monkeypatch.setattr(model, "run_launch_block", the_fifth_fails)
    chain.enqueue(9)
    error = NvGspRequestError if failure == "an MMU fault" else NvLaunchError
    with pytest.raises(error, match="MMU fault" if failure == "an MMU fault" else "flush of 9"):
        context.flush()
    model.launch_block_releases = True  # the card would answer now: the context must not ask
    writes, doorbells = model.writes, model.doorbells
    va = chain.half(0)
    for call in (
        context.flush,
        context.synchronize,
        lambda: context.enqueue(STEP_A, [va, va, 4], grid=(1, 1, 1), block=(4, 1, 1)),
        lambda: context.launch(STEP_A, [va, va, 4], grid=(1, 1, 1), block=(4, 1, 1)),
        lambda: context.read_va(va, 4),
        lambda: context.write_va(va, b"\x00" * 4),
        lambda: context.allocate(4096),
        lambda: context.free(chain.base),
    ):
        with pytest.raises(NvLaunchError, match="reset the card"):
            call()
    assert (model.writes, model.doorbells) == (writes, doorbells)
    context.close()  # still resets: the bridge's reset bit set and released
    assert model.writes == writes + 2


def test_a_health_stop_at_a_flush_sends_nothing_and_keeps_the_queue_for_the_next(
    queued: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A flush refused before anything is sent is no failed flush: the card is untouched and the
    # launches stay queued, in order, for a later flush that passes the check.
    from tests.unit.runtime.test_nv_context import _card_memory_writes  # noqa: PLC0415

    now = _frozen_clock(monkeypatch)
    context, model = queued
    chain = Chain(context)
    chain.enqueue(3)
    now[0] += 1.0
    model.temperature_c = 85.0
    written, launches = _card_memory_writes(model, monkeypatch), len(model.launches)
    with pytest.raises(NvLaunchError, match=r"85\.0 C"):
        context.flush()
    assert (written, len(model.launches)) == ([], launches)  # the check's own dock read only
    model.temperature_c = 40.0
    assert chain.wrong() == 0
    assert len(model.launches) - launches == 3


def test_the_wait_is_the_contexts_timeout_for_the_whole_flush(
    queued: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    context, model = queued
    chain = Chain(context)
    monkeypatch.setattr(context._compute, "_timeout_s", 0.3)
    model.launch_block_releases = False
    chain.enqueue(4)
    with pytest.raises(NvLaunchError, match=r"flush of 4 .*after 0\.3 s"):
        context.flush()


# -- PyTorch's context: its launches queue -----------------------------------------------------
def _adding(model: Any, constants: bytes, grid: list[int], block: list[int]) -> None:  # noqa: ANN401
    """Write what AMD's FP32 elementwise ADD writes: c = a + alpha * b (its bytes at 0x160)."""
    a, b, c, n, alpha = struct.unpack_from("<QQQIf", constants, 0x160)
    assert grid[0] * block[0] >= n, "launched with too few threads"
    left = np.frombuffer(model.va_read(a, 4 * n), np.float32)
    right = np.frombuffer(model.va_read(b, 4 * n), np.float32)
    model.va_write(c, (left + np.float32(alpha) * right).astype(np.float32).tobytes())


@pytest.fixture
def pytorchs(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> tuple[Any, Any]:  # noqa: ANN401
    from chestnut_runtime import amd_vector  # noqa: PLC0415
    from chestnut_runtime.amd_vector import AmdElementwiseDType  # noqa: PLC0415
    from chestnut_runtime.nv_kernels import amd_kernel  # noqa: PLC0415
    from chestnut_runtime.nv_memory_context import NvMemoryContext  # noqa: PLC0415
    from tests.unit.runtime.test_nv_compute import compiled  # noqa: PLC0415
    from tests.unit.runtime.test_nv_context import context_on_the_stand_in  # noqa: PLC0415

    add = amd_vector.AmdElementwiseOperation.ADD
    text = amd_vector._elementwise_kernel_source(add, dtype=AmdElementwiseDType.FP32)
    cubin = compiled(amd_kernel("elementwise", text))
    context, model = context_on_the_stand_in(monkeypatch, tmp_path)  # skips without the trace
    model.register("elementwise", cubin, _adding)
    return NvMemoryContext.on(context), model


def test_free_and_reuse_between_queued_launches_give_the_results_of_the_calls_in_order(
    pytorchs: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Review Focus 4. NvMemoryContext.free only pools the block (no card traffic, the mapping
    # stays), so the launches queued before it still run on it before the next owner's.
    from chestnut_runtime.amd_vector import AmdElementwiseOperation  # noqa: PLC0415

    add, n = AmdElementwiseOperation.ADD, 100
    gpu, model = pytorchs
    x0 = np.arange(n, dtype=np.float32)
    y0 = np.full(n, 0.5, dtype=np.float32)
    x, y, a = (gpu.allocate(4 * n) for _ in range(3))
    gpu.write_va(x, x0.tobytes())
    gpu.write_va(y, y0.tobytes())
    launches = len(model.launches)
    gpu.run_amd_elementwise(add, x, y, a, n)  # a = x + y
    gpu.run_amd_elementwise(add, a, a, x, n)  # x = 2a
    writes, rung = model.writes, _doorbells_by_channel(gpu._card, model, monkeypatch)
    gpu.free(a)  # pooled: nothing sent, nothing flushed
    b = gpu.allocate(4 * n)
    assert (b, model.writes, rung) == (a, writes, [])
    gpu.run_amd_elementwise(add, y, y, b, n, -3.0)  # the block's next owner: b = y - 3y
    assert len(model.launches) == launches  # all three still queued
    got_x = np.frombuffer(gpu.read_va(x, 4 * n), np.float32)
    got_b = np.frombuffer(gpu.read_va(b, 4 * n), np.float32)
    assert rung == ["compute"]  # the read flushed the three in one chain
    np.testing.assert_array_equal(got_x, 2 * (x0 + y0))
    np.testing.assert_array_equal(got_b, -2 * y0)
    # A write into the reused block waits for the launches queued before it that read it.
    gpu.run_amd_elementwise(add, b, b, x, n)  # x = 2b, from the block as it is now
    gpu.free(b)
    c = gpu.allocate(4 * n)
    gpu.write_va(c, np.ones(n, np.float32).tobytes())
    np.testing.assert_array_equal(np.frombuffer(gpu.read_va(x, 4 * n), np.float32), -4 * y0)
    gpu.close()


def test_empty_cache_flushes_before_it_unmaps_a_block_a_queued_launch_writes(
    pytorchs: tuple[Any, Any],
) -> None:
    # Without the flush the stand-in refuses the launch's write: the page is no longer mapped.
    from chestnut_runtime.amd_vector import AmdElementwiseOperation  # noqa: PLC0415

    gpu, model = pytorchs
    x, out = gpu.allocate(64), gpu.allocate(64)
    gpu.run_amd_elementwise(AmdElementwiseOperation.ADD, x, x, out, 16)
    gpu.free(out)
    launches = len(model.launches)
    gpu.empty_cache()
    assert len(model.launches) - launches == 1
    gpu.close()


@pytest.mark.parametrize(
    "call", ["synchronize", "query", "record_event", "event_query", "event_wait"]
)
def test_pytorchs_synchronize_query_and_events_flush_before_they_answer(
    pytorchs: tuple[Any, Any], call: str
) -> None:
    from chestnut_runtime.amd_vector import AmdElementwiseOperation  # noqa: PLC0415

    gpu, model = pytorchs
    x = gpu.allocate(64)
    gpu.run_amd_elementwise(AmdElementwiseOperation.ADD, x, x, x, 16)
    launches = len(model.launches)
    answer = {
        "synchronize": gpu.synchronize,
        "query": gpu.query,
        "record_event": gpu.record_event,
        "event_query": lambda: gpu.event_query(0),
        "event_wait": lambda: gpu.event_wait(0),
    }[call]()
    assert answer == {"query": True, "record_event": 0, "event_query": True}.get(call)
    assert len(model.launches) - launches == 1
    gpu.close()


def test_the_queue_itself_refuses_a_65th_launch_the_context_did_not_flush(
    queued: tuple[Any, Any],
) -> None:
    context, _model = queued
    chain = Chain(context)
    chain.enqueue(64)
    with pytest.raises(NvLaunchError, match="64 launches are queued"):
        context._queue.enqueue(STEP_A, [chain.base, chain.base, 4], grid=(1, 1, 1), block=(4, 1, 1))
    assert len(context._queue) == 64
    assert chain.wrong() == 0


def test_close_resets_the_card_even_when_the_flush_it_starts_with_fails(
    queued: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chestnut_runtime import nv_context  # noqa: PLC0415

    context, model = queued
    chain = Chain(context)
    chain.enqueue(2)
    monkeypatch.setattr(context._compute, "_timeout_s", 0.3)
    model.launch_block_releases = False
    put_back, reset = nv_context.put_card_back, []

    def recorded(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - put_card_back's
        reset.append(len(model.launches))
        return put_back(*args, **kwargs)

    monkeypatch.setattr(nv_context, "put_card_back", recorded)
    launches = len(model.launches)
    with pytest.raises(NvLaunchError, match="flush of 2 launches"):
        context.close()
    assert reset == [launches + 2]  # the reset came after the two had run, and once
    context.close()
    assert len(reset) == 1


# -- the way out with launches queued --------------------------------------------------------
def _recording_resets(monkeypatch: pytest.MonkeyPatch, model: Any) -> list[int]:  # noqa: ANN401
    """Record, at each reset of the card, how many launches the stand-in had run."""
    from chestnut_runtime import nv_context  # noqa: PLC0415

    put_back, resets = nv_context.put_card_back, list[int]()

    def recorded(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - put_card_back's
        resets.append(len(model.launches))
        return put_back(*args, **kwargs)

    monkeypatch.setattr(nv_context, "put_card_back", recorded)
    return resets


class BodyError(Exception):
    """What the body of a ``with`` raised."""


@pytest.mark.parametrize("which", ["NvContext", "NvMemoryContext"])
def test_a_body_that_raises_drops_the_queue_and_resets_with_its_own_error(
    queued: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    # Review minor 1: the body's error is the one raised, and the reset is not delayed by up to
    # 64 launches (and their timeout) that nobody will read.
    from chestnut_runtime.nv_memory_context import NvMemoryContext  # noqa: PLC0415

    context, model = queued
    chain = Chain(context)
    chain.enqueue(3)
    resets, launches = _recording_resets(monkeypatch, model), len(model.launches)
    opened = context if which == "NvContext" else NvMemoryContext.on(context)
    with pytest.raises(BodyError), opened:
        raise BodyError
    assert resets == [launches]  # reset once, with none of the three run


@pytest.mark.parametrize("which", ["NvContext", "NvMemoryContext"])
def test_a_body_that_ends_normally_still_flushes_before_the_reset(
    queued: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    from chestnut_runtime.nv_memory_context import NvMemoryContext  # noqa: PLC0415

    context, model = queued
    chain = Chain(context)
    chain.enqueue(3)
    resets, launches = _recording_resets(monkeypatch, model), len(model.launches)
    with context if which == "NvContext" else NvMemoryContext.on(context):
        pass
    assert resets == [launches + 3]


# -- the launch-block region -----------------------------------------------------------------
@pytest.mark.parametrize("failure", [KeyboardInterrupt, RuntimeError])
def test_a_failure_while_the_region_is_made_marks_the_session_and_drops_the_queue(
    queued: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch, failure: type[BaseException]
) -> None:
    # Review minor 2: the region is unmapped and mapped again on the card; a failure there may
    # leave it half done, so the session is refused until the card is reset.
    context, model = queued
    chain = Chain(context)
    chain.enqueue(64)  # more than any region so far holds: the region grows

    def interrupted(_size: int) -> Any:  # noqa: ANN401 - NvCompute.alloc's
        raise failure

    monkeypatch.setattr(context._compute, "alloc", interrupted)
    launches = len(model.launches)
    with pytest.raises(failure):
        context.flush()
    assert len(context._queue) == 0
    assert len(model.launches) == launches
    with pytest.raises(NvLaunchError, match="reset the card"):
        context.flush()


def test_a_region_at_or_past_2_40_is_refused_before_a_launch_block_is_written(
    queued: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Review minor 3: launch-block pointers are stored >> 8 in 32 bits, and TinyGrad's QMD.write
    # does not mask a value that is too wide: it would overwrite the fields beside it.
    from chestnut_runtime.nv_compute import NvAlloc  # noqa: PLC0415

    context, model = queued
    chain = Chain(context)
    chain.enqueue(2)
    alloc = context._compute.alloc

    def high(size: int) -> NvAlloc:
        made = alloc(size)
        return NvAlloc(va=(1 << 40) - 0x1000, paddr=made.paddr, size=made.size)

    monkeypatch.setattr(context._compute, "alloc", high)
    rung, launches = _doorbells_by_channel(context, model, monkeypatch), len(model.launches)
    with pytest.raises(NvLaunchError, match=r"2\*\*40"):
        context.flush()
    assert (rung, len(model.launches)) == ([], launches)


def test_chained_lays_out_launches_of_different_sizes_each_after_the_last() -> None:
    # Review minor 4: pure, no card. Constants of 0x174 and 0x400 bytes take 0x200 and 0x400.
    from chestnut_runtime.nv_launch import NvPacked  # noqa: PLC0415 - loads TinyGrad
    from chestnut_runtime.nv_queue import chained  # noqa: PLC0415
    from chestnut_runtime.nv_tinygrad import load  # noqa: PLC0415

    qmd_type = load("tinygrad.runtime.support.nv.program").QMD
    launches = [
        NvPacked("small", bytes(0x100), b"\x11" * 0x174, 0),
        NvPacked("large", bytes(0x100), b"\x22" * 0x400, 0),
        NvPacked("small", bytes(0x100), b"\x33" * 0x174, 0),
    ]
    at, done, value = 0x10_0000_0000, 0x10_0001_0000, 0x0F110007
    image = chained(launches, at, done, value)
    starts = [0, 0x300, 0x800]
    assert len(image) == 0xB00
    for i, (start, launch) in enumerate(zip(starts, launches, strict=True)):
        qmd = qmd_type("NV", bytearray(image[start : start + 0x100]))
        bank0 = int(qmd.read("constant_buffer_addr_lower_0"))
        bank0 |= int(qmd.read("constant_buffer_addr_upper_0")) << 32
        assert bank0 == at + start + 0x100
        assert image[start + 0x100 : start + 0x100 + len(launch.constants)] == launch.constants
        last = i == len(launches) - 1
        assert int(qmd.read("dependent_qmd0_enable")) == (not last)
        assert int(qmd.read("release0_enable")) == last
        if not last:
            assert int(qmd.read("dependent_qmd0_pointer")) << 8 == at + starts[i + 1]
            assert int(qmd.read("dependent_qmd0_action")) == 1
            assert int(qmd.read("dependent_qmd0_prefetch")) == 1
    released = qmd_type("NV", bytearray(image[0x800:0x900]))
    assert int(released.read("release0_address_lower")) == done & 0xFFFFFFFF
    assert int(released.read("release0_payload_lower")) == value
