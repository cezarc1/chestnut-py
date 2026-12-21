import threading

import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext

_WORKERS = 4
_DRAWS_PER_WORKER = 10
_DISPATCHES_PER_WORKER = 10


def test_concurrent_rng_calls_complete_with_disjoint_counter_ranges() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        generator = torch.Generator(device="chestnut").manual_seed(123)
        barrier = threading.Barrier(_WORKERS)
        errors: list[Exception] = []
        values: list[torch.Tensor] = []

        def work() -> None:
            nonlocal generator, values
            try:
                barrier.wait()
                for _ in range(_DRAWS_PER_WORKER):
                    values.append(torch.rand(16, device="chestnut", generator=generator).cpu())
            except Exception as error:  # noqa: BLE001 - retain worker failure for the main thread
                errors.append(error)

        threads = [threading.Thread(target=work, daemon=True) for _ in range(_WORKERS)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)

        assert all(not thread.is_alive() for thread in threads)
        assert not errors
        assert len(values) == _WORKERS * _DRAWS_PER_WORKER
        assert generator.get_offset() == 16 * _WORKERS * _DRAWS_PER_WORKER
        assert any(not torch.equal(values[0], other) for other in values[1:])
        del generator, values


def test_concurrent_dispatch_and_readback_are_serialized() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.linspace(-1, 1, 65, dtype=torch.float32).to("chestnut")
        expected = source.cpu() + 0.5
        barrier = threading.Barrier(_WORKERS)
        result_lock = threading.Lock()
        errors: list[Exception] = []
        outputs: list[torch.Tensor] = []

        def work() -> None:
            nonlocal source, outputs
            try:
                barrier.wait()
                for _ in range(_DISPATCHES_PER_WORKER):
                    result = source + 0.5
                    actual = result.detach().cpu()
                    with result_lock:
                        outputs.append(actual)
                    del result
            except Exception as error:  # noqa: BLE001 - retain worker failure for the main thread
                errors.append(error)

        threads = [threading.Thread(target=work, daemon=True) for _ in range(_WORKERS)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)

        assert all(not thread.is_alive() for thread in threads)
        assert not errors
        assert len(outputs) == _WORKERS * _DISPATCHES_PER_WORKER
        for actual in outputs:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        del source, outputs
