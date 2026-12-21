import pytest
import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext


def test_core_eager_pooling_matches_cpu() -> None:
    generator = torch.Generator().manual_seed(20261030)
    source = torch.randn(2, 3, 8, 7, generator=generator)
    with MemoryContext.open() as context:
        register_device(context)
        device_source = source.to("chestnut")
        result = torch.nn.functional.max_pool2d(device_source, 3, stride=2, padding=1)
        expected = torch.nn.functional.max_pool2d(source, 3, stride=2, padding=1)
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        del result

        result = torch.nn.functional.adaptive_avg_pool2d(device_source, (1, 1))
        expected = torch.nn.functional.adaptive_avg_pool2d(source, (1, 1))
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-6, atol=1e-6)
        result_2x2 = torch.nn.functional.adaptive_avg_pool2d(device_source, (2, 2))
        expected_2x2 = torch.nn.functional.adaptive_avg_pool2d(source, (2, 2))
        torch.testing.assert_close(result_2x2.cpu(), expected_2x2, rtol=1e-6, atol=1e-6)
        with pytest.raises(RuntimeError, match="dilation=1"):
            torch.nn.functional.max_pool2d(device_source, 3, dilation=2)
        with pytest.raises(RuntimeError, match="ceil_mode"):
            torch.nn.functional.max_pool2d(device_source, 3, ceil_mode=True)
        del result, result_2x2, device_source
