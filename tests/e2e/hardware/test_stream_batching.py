import traceback
from typing import TYPE_CHECKING

import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext, StreamOptions
from chestnut_runtime.amd_persistent_vector import AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT

if TYPE_CHECKING:
    from collections.abc import Callable

D = "chestnut"
_BATCH_SIZES = (1, 16, 128)
_MIXED_STEPS = 250
_CHAIN = 1024
_SCALE = 1.0001
_ONE_SECOND_TICKS = 100_000_000  # the GPU clock counter runs at 100 MHz


def _on_device(
    options: StreamOptions, body: "Callable[[MemoryContext], torch.Tensor]"
) -> torch.Tensor:
    with MemoryContext.open(stream_options=options) as context:
        register_device(context)
        failure = None
        result = None
        # Format failures as text so traceback frames do not retain device tensors across close().
        try:
            result = body(context)
        except Exception:  # noqa: BLE001 - re-raised below without the frames
            failure = traceback.format_exc()
        if failure is not None:
            raise AssertionError(failure)
        assert result is not None
        return result


def _options(batch: int) -> StreamOptions:
    return StreamOptions(
        in_stream_visibility=True,
        host_flush_requires_idle=False,
        async_submit=True,
        async_free=True,
        batch_dispatches=batch,
    )


def _mixed(context: MemoryContext) -> torch.Tensor:
    del context
    generator = torch.Generator().manual_seed(20261102)
    a = torch.randn(64, 48, generator=generator).to(D)
    b = torch.randn(48, generator=generator).to(D)
    for step in range(_MIXED_STEPS):
        a = torch.where(a > 0, a * 0.5 + b, a.exp() - 1.0)
        a = a - a.amax(dim=1, keepdim=True)
        if step % 10 == 0:
            a = a / (a.abs().sum(dim=0) + 1.0)
    return a.cpu()


def test_batches_match_unbatched_results() -> None:
    results = [_on_device(_options(batch), _mixed) for batch in _BATCH_SIZES]
    for result in results[1:]:
        torch.testing.assert_close(result, results[0], rtol=0, atol=0)


def _chain(context: MemoryContext) -> torch.Tensor:
    x = torch.linspace(-1.0, 1.0, 1024).to(D)
    y = torch.zeros(1024).to(D)
    for _ in range(_CHAIN):
        y.copy_(x).mul_(_SCALE).add_(1.0)
        x, y = y, x
    counters = context.stream_counters()
    assert counters.batches > 0
    return x.cpu()


def test_dependent_chain_inside_batches_matches_cpu() -> None:
    expected = torch.linspace(-1.0, 1.0, 1024)
    for _ in range(_CHAIN):
        expected = expected.mul(_SCALE).add(1.0)
    for batch in (16, 128):
        torch.testing.assert_close(
            _on_device(_options(batch), _chain), expected, rtol=1e-6, atol=1e-6
        )


def _many_images(context: MemoryContext) -> torch.Tensor:
    outputs = []
    for w in range(2, AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT + 6):
        x = torch.linspace(-0.5, 0.5, 2 * w).reshape(1, 1, 2, w).to(D)
        outputs.append(torch.nn.functional.max_pool2d(x, kernel_size=2, stride=1))
    assert context.stream_counters().queue_recycles >= 1
    return torch.cat([output.cpu().flatten() for output in outputs])


def test_image_slot_recycle_mid_batch() -> None:
    expected = torch.cat(
        [
            torch.nn.functional.max_pool2d(
                torch.linspace(-0.5, 0.5, 2 * w).reshape(1, 1, 2, w),
                kernel_size=2,
                stride=1,
            ).flatten()
            for w in range(2, AMD_PERSISTENT_VECTOR_IMAGE_SLOT_COUNT + 6)
        ]
    )
    torch.testing.assert_close(
        _on_device(_options(16), _many_images), expected, rtol=1e-5, atol=1e-6
    )


def _traced(context: MemoryContext) -> torch.Tensor:
    x = torch.linspace(-1.0, 1.0, 4096).to(D)
    for _ in range(64):
        x = x * 0.5 + 1.0
    result = x.sigmoid().cpu()
    trace = context.stream_trace()
    assert trace is not None
    records = [r for r in trace.records() if r.gpu_start_ticks is not None]
    assert len(records) >= 128
    starts = [r.gpu_start_ticks or 0 for r in records]
    assert starts == sorted(starts)
    for record in records:
        assert record.gpu_end_ticks is not None
        assert record.gpu_start_ticks is not None
        assert 0 <= record.gpu_end_ticks - record.gpu_start_ticks < _ONE_SECOND_TICKS
    # Python-registered ops carry their ATen name; native fast paths their kernel name.
    assert {r.label for r in records} >= {"aten.sigmoid", "MUL", "ADD"}
    return result


def test_gpu_timestamps_monotonic_and_plausible() -> None:
    options = StreamOptions(
        in_stream_visibility=True,
        host_flush_requires_idle=False,
        async_submit=True,
        async_free=True,
        batch_dispatches=64,
        trace=True,
    )
    expected = torch.linspace(-1.0, 1.0, 4096)
    for _ in range(64):
        expected = expected * 0.5 + 1.0
    torch.testing.assert_close(
        _on_device(options, _traced), expected.sigmoid(), rtol=1e-6, atol=1e-6
    )


def test_verify_mode_passes_on_transformer_step() -> None:
    from tests.e2e.hardware.test_transformer_training import _block, _forward  # noqa: PLC0415

    def step(context: MemoryContext) -> torch.Tensor:
        torch.manual_seed(20261102)
        model = _block().to(D)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        generator = torch.Generator().manual_seed(20261102)
        tokens = torch.randint(0, 32, (2, 8), generator=generator).to(D)
        targets = torch.randint(0, 32, (2, 8), generator=generator).to(D)
        logits = _forward(model, tokens).flatten(0, 1)
        loss = torch.nn.functional.cross_entropy(logits, targets.flatten())
        loss.backward()
        optimizer.step()
        result = loss.detach().cpu()
        counters = context.stream_counters()
        assert counters.verify_checked > 0
        assert counters.verify_skipped > 0
        del model, optimizer, tokens, targets, logits, loss
        return result

    options = StreamOptions(
        in_stream_visibility=True,
        host_flush_requires_idle=False,
        async_submit=True,
        async_free=True,
        batch_dispatches=64,
        verify=True,
    )
    assert torch.isfinite(_on_device(options, step))
