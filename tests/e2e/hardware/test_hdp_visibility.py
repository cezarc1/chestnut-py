import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext

_ITERATIONS = 256
_ELEMENT_COUNT = 65


def test_hdp_visibility_repeated_host_writes() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.zeros(_ELEMENT_COUNT, dtype=torch.float32).to("chestnut")
        warmup = source + 0.5
        torch.testing.assert_close(
            warmup.detach().cpu(), torch.full((_ELEMENT_COUNT,), 0.5), rtol=0, atol=0
        )
        del warmup
        initial_block_count = len(context._physical_allocator.blocks)

        for iteration in range(_ITERATIONS):
            value = float(iteration % 13)
            source.fill_(value)
            result = source + 0.5
            actual = result.detach().cpu()
            del result
            torch.testing.assert_close(
                actual, torch.full((_ELEMENT_COUNT,), value + 0.5), rtol=0, atol=0
            )

        assert len(context._physical_allocator.blocks) == initial_block_count
        del source
