import statistics
from dataclasses import replace

import torch

from chestnut_py import register_device
from chestnut_runtime import DEFAULT_STREAM_OPTIONS, MemoryContext

_SIZE = 2048
_RUNS = 8
_TICKS_PER_MICROSECOND = 100
_UNPINNED_SLOWDOWN = 1.2  # measured 1.41 after a restore, 1.00 with the pin left in place


def _wmma_microseconds(*, high_performance: bool) -> list[float]:
    generator = torch.Generator().manual_seed(0x5EED)
    left = torch.randn(_SIZE, _SIZE, generator=generator).to(torch.bfloat16)
    right = torch.randn(_SIZE, _SIZE, generator=generator).to(torch.bfloat16)
    times = []
    with MemoryContext.open(
        timeout=30.0,
        stream_options=replace(DEFAULT_STREAM_OPTIONS, trace=True),
        high_performance=high_performance,
    ) as context:
        register_device(context)
        device_left = left.to("chestnut")
        device_right = right.to("chestnut")
        context.synchronize()
        for _ in range(_RUNS):
            trace = context.stream_trace()
            before = 0 if trace is None else len(trace.records())
            product = device_left @ device_right
            context.synchronize()
            trace = context.stream_trace()
            assert trace is not None
            records = [r for r in trace.records()[before:] if r.kernel == "WMMA_MATMUL"]
            assert len(records) == 1, [r.kernel for r in trace.records()[before:]]
            start, end = records[0].gpu_start_ticks, records[0].gpu_end_ticks
            assert start is not None
            assert end is not None
            times.append((end - start) / _TICKS_PER_MICROSECOND)
            del product
        del device_left, device_right
    return times


def test_close_hands_pinned_clocks_back_to_the_smu() -> None:
    pinned = _wmma_microseconds(high_performance=True)
    after = _wmma_microseconds(high_performance=False)
    pinned_median = statistics.median(pinned)
    after_median = statistics.median(after)
    print(  # noqa: T201 - the measurement is this test's output
        f"BF16 {_SIZE}^3 WMMA GPU us: pinned {[round(t) for t in pinned]} "
        f"median {pinned_median:.0f}; unpinned after close {[round(t) for t in after]} "
        f"median {after_median:.0f} ({after_median / pinned_median:.2f}x)"
    )
    assert after_median > _UNPINNED_SLOWDOWN * pinned_median, (pinned, after)
