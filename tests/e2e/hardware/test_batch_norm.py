import pytest
import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext


def test_core_eager_batch_norm_inference_matches_cpu() -> None:
    generator = torch.Generator().manual_seed(20261030)
    source = torch.randn(2, 3, 4, 5, generator=generator)
    weight = torch.randn(3, generator=generator)
    bias = torch.randn(3, generator=generator)
    running_mean = torch.randn(3, generator=generator)
    running_var = torch.rand(3, generator=generator) + 0.5
    with MemoryContext.open() as context:
        register_device(context)
        tensors = [
            item.to("chestnut") for item in (source, weight, bias, running_mean, running_var)
        ]
        device_source, device_weight, device_bias, device_mean, device_var = tensors
        result = torch.nn.functional.batch_norm(
            device_source,
            device_mean,
            device_var,
            device_weight,
            device_bias,
            training=False,
            eps=1e-5,
        )
        expected = torch.nn.functional.batch_norm(
            source, running_mean, running_var, weight, bias, training=False, eps=1e-5
        )
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-5, atol=1e-6)
        del result

        module = torch.nn.BatchNorm2d(3, eps=1e-5)
        assert module.running_mean is not None
        assert module.running_var is not None
        with torch.no_grad():
            module.weight.copy_(weight)
            module.bias.copy_(bias)
            module.running_mean.copy_(running_mean)
            module.running_var.copy_(running_var)
        module = module.to("chestnut").eval()
        result = module(device_source)
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-5, atol=1e-6)
        with pytest.raises(RuntimeError, match="requires weight"):
            torch.nn.functional.batch_norm(
                device_source, device_mean, device_var, None, device_bias, training=True
            )
        del (
            result,
            module,
            device_source,
            device_weight,
            device_bias,
            device_mean,
            device_var,
            tensors,
        )
