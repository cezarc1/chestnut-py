import copy
from statistics import median
from time import perf_counter

import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext

_MODEL_CYCLES = 100


def test_stress_one_hundred_model_context_cycles() -> None:
    queue_block_counts: list[int] = []
    durations: list[float] = []
    for cycle in range(_MODEL_CYCLES):
        started = perf_counter()
        with torch.random.fork_rng(devices=()):
            torch.manual_seed(cycle)
            model = torch.nn.Linear(2, 2)
        reference = copy.deepcopy(model)
        source = torch.tensor([[0.25, -0.5], [1.0, 2.0]], dtype=torch.float32)
        expected = reference(source)
        with MemoryContext.open() as context:
            register_device(context)
            model = model.to("chestnut")
            device_source = source.to("chestnut")
            result = model(device_source)
            actual = result.detach().cpu()
            del result, device_source, model
            assert not context._allocations
            queue_block_counts.append(len(context._physical_allocator.blocks))
        durations.append(perf_counter() - started)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    assert len(queue_block_counts) == _MODEL_CYCLES
    assert len(set(queue_block_counts)) == 1
    print(  # noqa: T201 - serial hardware evidence records measured lifecycle latency
        f"{_MODEL_CYCLES} model/context cycles (seconds): total={sum(durations):.3f} "
        f"min={min(durations):.4f} median={median(durations):.4f} "
        f"max={max(durations):.4f}; post-cleanup allocator blocks={queue_block_counts[0]}"
    )
