import traceback
from typing import TYPE_CHECKING

import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext, StreamOptions, SyncReason
from chestnut_runtime.amd_state import read_amd_state

if TYPE_CHECKING:
    from collections.abc import Callable

D = "chestnut"
_HOST_WRITE_ITERATIONS = 4096
_CHAIN_ITERATIONS = 2048
_ELEMENTS = 1024
_SCALE = 1.0001
# A product this size keeps the GPU busy for about 2 ms: it is still running a full
# millisecond after it is queued, where a status read over USB takes a fifth of one.
_BUSY_SIZE = 1536


def _on_device(options: StreamOptions, body: "Callable[[MemoryContext], None]") -> None:
    with MemoryContext.open(stream_options=options) as context:
        register_device(context)
        failure = None
        # Format failures as text so traceback frames do not retain device tensors across close().
        try:
            body(context)
        except Exception:  # noqa: BLE001 - re-raised below without the frames
            failure = traceback.format_exc()
        if failure is not None:
            raise AssertionError(failure)


def test_host_write_then_reader_without_host_flush() -> None:
    def body(context: MemoryContext) -> None:
        source = torch.zeros(_ELEMENTS).to(D)
        output = torch.zeros(_ELEMENTS).to(D)
        base = torch.arange(_ELEMENTS, dtype=torch.float32)
        torch.add(source, 0.5, out=output)  # start the queue; its first flush is expected
        context.synchronize()
        context.reset_stream_counters()
        for iteration in range(_HOST_WRITE_ITERATIONS):
            pattern = base + float(iteration)
            source.copy_(pattern)
            torch.add(source, 0.5, out=output)
            torch.testing.assert_close(output.cpu(), pattern + 0.5, rtol=0, atol=0)
        assert context.stream_counters().host_flushes == 0
        del source, output

    _on_device(StreamOptions(in_stream_visibility=True), body)


def _chain_reference(start: torch.Tensor, iterations: int) -> torch.Tensor:
    value = start.clone()
    for _ in range(iterations):
        value = value.mul(_SCALE).add(1.0)
    return value


def test_dependent_gpu_chain_without_host_wait() -> None:
    def body(context: MemoryContext) -> None:
        start = torch.linspace(-1.0, 1.0, _ELEMENTS)
        x, y = start.to(D), torch.zeros(_ELEMENTS).to(D)
        y.add_(0.0)  # start the queue; its first flush is expected
        context.synchronize()
        context.reset_stream_counters()
        for _ in range(_CHAIN_ITERATIONS):
            y.copy_(x).mul_(_SCALE).add_(1.0)
            x, y = y, x
        counters = context.stream_counters()
        expected = _chain_reference(start, _CHAIN_ITERATIONS)
        torch.testing.assert_close(x.cpu(), expected, rtol=1e-6, atol=1e-6)
        assert set(counters.sync_waits) <= {SyncReason.KERNARG_REUSE}
        assert counters.host_flushes == 0

        reused = start.to(D)
        for _ in range(_CHAIN_ITERATIONS // 4):
            reused = reused * _SCALE + 1.0
        expected = _chain_reference(start, _CHAIN_ITERATIONS // 4)
        torch.testing.assert_close(reused.cpu(), expected, rtol=1e-6, atol=1e-6)
        del x, y, reused

    _on_device(StreamOptions(in_stream_visibility=True, async_submit=True), body)


def test_host_flush_while_gpu_busy() -> None:
    def body(context: MemoryContext) -> None:
        generator = torch.Generator().manual_seed(20261102)
        matrix = torch.randn(1, _BUSY_SIZE, _BUSY_SIZE, generator=generator)
        device_matrix = matrix.to(D)
        context.synchronize()
        product = torch.bmm(device_matrix, device_matrix)
        controller = context._persistent_vector
        assert controller is not None
        busy = not controller.query()
        flush = controller._gc_flush
        assert flush is not None
        flush()
        assert busy, "the bmm finished before the flush; enlarge it so the flush overlaps"
        torch.testing.assert_close(product.cpu(), torch.bmm(matrix, matrix), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close((device_matrix + 1).cpu(), matrix + 1, rtol=0, atol=0)
        state = read_amd_state(
            context._session,
            context._discovery,
            bars=context._bars,
        )
        assert state.gc_protection_fault_status == 0
        del device_matrix, product

    _on_device(StreamOptions(host_flush_requires_idle=False, async_submit=True), body)
