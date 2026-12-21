import pytest
import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext


def test_same_pointer_copy_does_not_skip_unsupported_views() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        value = source.to("chestnut")
        value.copy_(value)
        torch.testing.assert_close(value.cpu(), source, rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="single memory location"):
            value.copy_(value.t())
        with pytest.raises(RuntimeError, match="cannot broadcast"):
            value.copy_(value.view(torch.float16))
        torch.testing.assert_close(value.cpu(), source, rtol=0, atol=0)
        del value


def test_partial_overlap_raises_and_full_alias_mutates() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        source = torch.arange(8, dtype=torch.float32)
        value = source.to("chestnut")
        with pytest.raises(RuntimeError, match="single memory location"):
            value[1:].add_(value[:-1])
        value.add_(value)
        torch.testing.assert_close(value.cpu(), source + source, rtol=0, atol=0)
        del value
