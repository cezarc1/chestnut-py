r"""Queued launches on the RTX 4090: chains of up to 64 launches a doorbell, in the order queued.

Two tests, one boot each, each card reset after (the context's close) and checked reset.

* ``NvContext``: 512 launches queued with ``enqueue`` and read back once, so the queue flushes
  itself at the 65th, 129th, ... (seven times) and the read flushes the last 64; then 100 more
  (a self-flush and a short last chain). The launches form one order-dependent chain over two
  halves of one buffer, the queue probe's: launch k reads half k % 2 back to front and writes
  the other half, ``v * 3 + 1`` and ``v ^ (v >> 7)`` taking turns (unsigned 32-bit), so a launch
  run out of order, skipped, run twice or started before the one before it finished leaves
  other words. Every word is compared with the host's chain.
* ``NvMemoryContext`` (PyTorch's): 130 of AMD's own FP32 elementwise kernels, as bytes, taking
  turns: ``x = c_k - x`` (ADD, alpha -1, row k of a table) and ``x = x * m`` (MUL, m all -1),
  exact in float32. Before anything is read, the table is freed and the next allocation of its
  size, the same block, is written with zeros: the queued launches must have read the table as
  it was (Review Focus 4). Every value is compared with the host's.

Each phase prints ``N wrong of M`` and its times. Skipped with no dock, or with another card in
it (refused untouched). Needs the compiler image or the kernels cached. Run alone:

    CHESTNUT_RUN_HARDWARE_TESTS=1 uv run --no-sync pytest -n 0 -m hardware -s \
        tests/e2e/test_nvidia_queue_hardware.py
"""

import time
from typing import Any

import numpy as np
import pytest

from chestnut_pci.usb import discover_usb_devices
from chestnut_runtime import amd_vector
from chestnut_runtime.amd_vector import AmdElementwiseDType, AmdElementwiseOperation
from chestnut_runtime.nv_card import NV_PFB_PRI_MMU_WPR2_ADDR_HI
from chestnut_runtime.nv_kernels import NvKernelSource, NvParam, amd_kernel, compile_kernel
from chestnut_runtime.supported_card import unsupported_card_in
from tests.e2e.nv_hardware import assert_tinygrad_came_from_the_copy, rtx_4090_in_the_dock

pytestmark = pytest.mark.hardware

WORDS = 1 << 18  # a half of the chain's buffer, as the probe's
BLOCK = 256
_STEP = """extern "C" __global__ void {name}(unsigned *dst, const unsigned *src, unsigned n) {{
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {{ unsigned v = src[n - 1u - i]; dst[i] = {body}; }}
}}
"""
_KINDS = (NvParam.PTR, NvParam.PTR, NvParam.U32)
STEPS = (
    NvKernelSource("queue_step_a", _KINDS, _STEP.format(name="queue_step_a", body="v * 3u + 1u")),
    NvKernelSource("queue_step_b", _KINDS, _STEP.format(name="queue_step_b", body="v ^ (v >> 7)")),
)
VALUES = 4096  # the PyTorch chain's buffer
LINKS = 130  # two chains of 64 and one of 2


def host_step(x: np.ndarray, k: int) -> np.ndarray:
    """Return what launch ``k`` of the chain writes, given the half it reads."""
    r = x[::-1]
    if k % 2 == 0:
        return (r * np.uint32(3) + np.uint32(1)).astype(np.uint32)
    return (r ^ (r >> np.uint32(7))).astype(np.uint32)


def _open(opener: Any) -> Any:  # noqa: ANN401 - NvContext.open or NvMemoryContext.open
    """Open the RTX 4090, or skip: no dock, or another card in it (refused untouched)."""
    if not discover_usb_devices():
        pytest.skip("no Chestnut dock is connected")
    try:
        return opener()
    except Exception as error:
        if (refused := unsupported_card_in(error)) is None:
            raise
        pytest.skip(f"the card in the dock is not an RTX 4090: {refused}")


def _temperature(context: Any, when: str) -> None:  # noqa: ANN401 - either context
    gpu = context.read_telemetry().gpu
    print(f"{when}: {gpu.temperature_c} C, {gpu.power_w} W")  # noqa: T201


def _assert_reset() -> None:
    with rtx_4090_in_the_dock() as (session, endpoint):
        wpr2 = session.pcie_peek_u32(endpoint.bar(0).base + NV_PFB_PRI_MMU_WPR2_ADDR_HI)
        print(f"after the context's close: WPR2 0x{wpr2:08X}")  # noqa: T201
        assert wpr2 == 0, "the context's close did not reset the card"


def _chain(context: Any, base: int, host: np.ndarray, steps: int) -> tuple[int, float, float]:  # noqa: ANN401
    """Queue ``steps`` launches of the chain from ``host``; read; return wrong, queue s, read s."""
    began = time.perf_counter()
    for k in range(steps):
        dst, src = base + (k + 1) % 2 * WORDS * 4, base + k % 2 * WORDS * 4
        grid = (-(-WORDS // BLOCK), 1, 1)
        context.enqueue(STEPS[k % 2], [dst, src, WORDS], grid=grid, block=(BLOCK, 1, 1))
        host = host_step(host, k)
    queued = time.perf_counter() - began
    began = time.perf_counter()
    got = np.frombuffer(context.read_va(base + steps % 2 * WORDS * 4, WORDS * 4), np.uint32)
    read = time.perf_counter() - began
    return int(np.count_nonzero(got != host)), queued, read


def test_512_queued_launches_run_in_order_through_their_self_flushes_on_the_rtx_4090() -> None:
    for kernel in STEPS:  # before the dock is opened: a missing image fails here
        compile_kernel(kernel)
    from chestnut_runtime.nv_context import NvContext  # noqa: PLC0415 - loads TinyGrad
    from chestnut_runtime.nv_queue import MOST  # noqa: PLC0415

    context = _open(NvContext.open)
    wrong: dict[int, int] = {}
    with context:
        _temperature(context, "before")
        base = context.allocate(2 * WORDS * 4)
        for steps in (512, 100):
            start = (np.arange(WORDS, dtype=np.uint64) * 2654435761 + steps).astype(np.uint32)
            context.write_va(base, start.tobytes())
            context.write_va(base + WORDS * 4, b"\xee" * (WORDS * 4))  # no answer left over
            bad, queued, read = _chain(context, base, start, steps)
            flushes = -(-steps // MOST)
            print(  # noqa: T201
                f"{steps} launches in {flushes} flushes: {bad} wrong of {WORDS}; queued in "
                f"{queued * 1e3:.1f} ms (the self-flushes included), the read and the last "
                f"flush {read * 1e3:.1f} ms; {(queued + read) / steps * 1e3:.3f} ms a launch"
            )
            wrong[steps] = bad
        _temperature(context, "after")
        assert_tinygrad_came_from_the_copy()
    _assert_reset()
    assert wrong == {512: 0, 100: 0}


def test_pytorchs_queued_amd_launches_keep_call_order_across_a_free_on_the_rtx_4090() -> None:
    add, mul = AmdElementwiseOperation.ADD, AmdElementwiseOperation.MUL
    for operation in (add, mul):  # before the dock is opened: a missing image fails here
        text = amd_vector._elementwise_kernel_source(operation, dtype=AmdElementwiseDType.FP32)
        compile_kernel(amd_kernel("elementwise", text))
    from chestnut_runtime.nv_memory_context import NvMemoryContext  # noqa: PLC0415 - TinyGrad

    i = np.arange(VALUES, dtype=np.float32)
    x0 = (i % 101 - 50).astype(np.float32)
    table = np.stack([(k + 1) + i % 7 for k in range(LINKS)]).astype(np.float32)
    host = x0.copy()
    for k in range(LINKS):
        host = table[k] - host if k % 2 == 0 else host * np.float32(-1)
    gpu = _open(NvMemoryContext.open)
    with gpu:
        _temperature(gpu, "before")
        x, rows, minus = (gpu.allocate(size) for size in (4 * VALUES, table.nbytes, 4 * VALUES))
        gpu.write_va(x, x0.tobytes())
        gpu.write_va(rows, table.tobytes())
        gpu.write_va(minus, np.full(VALUES, -1, np.float32).tobytes())
        began = time.perf_counter()
        for k in range(LINKS):
            if k % 2 == 0:
                gpu.run_amd_elementwise(add, rows + 4 * VALUES * k, x, x, VALUES, -1.0)
            else:
                gpu.run_amd_elementwise(mul, x, minus, x, VALUES)
        queued = time.perf_counter() - began
        gpu.free(rows)  # pooled: no card traffic, the mapping kept
        again = gpu.allocate(table.nbytes)
        began = time.perf_counter()
        gpu.write_va(again, bytes(table.nbytes))  # flushes the queued launches first
        flushed = time.perf_counter() - began
        got = np.frombuffer(gpu.read_va(x, 4 * VALUES), np.float32)
        bad = int(np.count_nonzero(got != host))
        same = "the same block" if again == rows else "ANOTHER block"
        print(  # noqa: T201
            f"{LINKS} elementwise launches: {bad} wrong of {VALUES}; queued in "
            f"{queued * 1e3:.1f} ms (two self-flushes included), the write into {same} after "
            f"the free, with its flush, {flushed * 1e3:.1f} ms"
        )
        _temperature(gpu, "after")
        assert_tinygrad_came_from_the_copy()
    _assert_reset()
    assert again == rows, "the pool did not hand the freed block out again: nothing was tested"
    assert bad == 0
