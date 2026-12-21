from copy import deepcopy

import pytest
import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext

_RTOL = 1e-4
_ATOL = 1e-5


def _device_leaf(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to("chestnut").requires_grad_()


def _assert_gradients(device: torch.Tensor, cpu: torch.Tensor) -> None:
    assert device.grad is not None
    assert cpu.grad is not None
    torch.testing.assert_close(device.grad.cpu(), cpu.grad, rtol=_RTOL, atol=_ATOL)


def _assert_parameter_gradients(device: torch.nn.Module, cpu: torch.nn.Module) -> None:
    for device_parameter, cpu_parameter in zip(device.parameters(), cpu.parameters(), strict=True):
        _assert_gradients(device_parameter, cpu_parameter)


def _assert_state_matches(device: torch.nn.Module, cpu: torch.nn.Module) -> None:
    for device_tensor, cpu_tensor in zip(
        device.state_dict().values(), cpu.state_dict().values(), strict=True
    ):
        torch.testing.assert_close(device_tensor.cpu(), cpu_tensor, rtol=_RTOL, atol=_ATOL)


@pytest.mark.parametrize(
    ("stride", "padding", "kernel"), [(1, 1, 3), (2, 1, 3), (2, 0, 2), (1, 0, 1)]
)
def test_conv2d_input_and_weight_gradients_match_cpu(
    stride: int, padding: int, kernel: int
) -> None:
    generator = torch.Generator().manual_seed(20261101)
    source = torch.randn(2, 3, 7, 6, generator=generator, requires_grad=True)
    weight = torch.randn(4, 3, kernel, kernel, generator=generator, requires_grad=True)
    upstream = None
    with MemoryContext.open() as context:
        register_device(context)
        device_source, device_weight = _device_leaf(source), _device_leaf(weight)
        expected = torch.nn.functional.conv2d(source, weight, stride=stride, padding=padding)
        upstream = torch.randn(expected.shape, generator=generator)
        result = torch.nn.functional.conv2d(
            device_source, device_weight, stride=stride, padding=padding
        )
        torch.testing.assert_close(result.detach().cpu(), expected.detach(), rtol=_RTOL, atol=_ATOL)
        expected.backward(upstream)
        result.backward(upstream.to("chestnut"))
        _assert_gradients(device_source, source)
        _assert_gradients(device_weight, weight)
        del result, device_source, device_weight


def test_max_pool_indices_and_overlapping_window_gradients_match_cpu() -> None:
    generator = torch.Generator().manual_seed(20261101)
    source = torch.randn(2, 3, 8, 7, generator=generator, requires_grad=True)
    with MemoryContext.open() as context:
        register_device(context)
        device_source = _device_leaf(source)
        expected, expected_indices = torch.nn.functional.max_pool2d(
            source, 3, stride=2, padding=1, return_indices=True
        )
        result, indices = torch.nn.functional.max_pool2d(
            device_source, 3, stride=2, padding=1, return_indices=True
        )
        torch.testing.assert_close(indices.cpu(), expected_indices, rtol=0, atol=0)
        upstream = torch.randn(expected.shape, generator=generator)
        expected.backward(upstream)
        result.backward(upstream.to("chestnut"))
        _assert_gradients(device_source, source)
        del result, indices, device_source


def test_global_average_pool_gradient_matches_cpu() -> None:
    generator = torch.Generator().manual_seed(20261101)
    source = torch.randn(2, 3, 5, 4, generator=generator, requires_grad=True)
    with MemoryContext.open() as context:
        register_device(context)
        device_source = _device_leaf(source)
        expected = torch.nn.functional.adaptive_avg_pool2d(source, 1)
        result = torch.nn.functional.adaptive_avg_pool2d(device_source, 1)
        upstream = torch.randn(expected.shape, generator=generator)
        expected.backward(upstream)
        result.backward(upstream.to("chestnut"))
        _assert_gradients(device_source, source)
        del result, device_source


@pytest.mark.parametrize("training", [True, False])
def test_batch_norm_forward_statistics_and_gradients_match_cpu(*, training: bool) -> None:
    generator = torch.Generator().manual_seed(20261101)
    source = (3.0 + 2.0 * torch.randn(4, 3, 5, 6, generator=generator)).requires_grad_()
    cpu_norm = torch.nn.BatchNorm2d(3, momentum=0.3)
    assert cpu_norm.running_mean is not None
    assert cpu_norm.running_var is not None
    with torch.no_grad():
        cpu_norm.weight.copy_(torch.randn(3, generator=generator))
        cpu_norm.bias.copy_(torch.randn(3, generator=generator))
        cpu_norm.running_mean.copy_(torch.randn(3, generator=generator))
        cpu_norm.running_var.copy_(torch.rand(3, generator=generator) + 0.5)
    cpu_norm.train(training)
    with MemoryContext.open() as context:
        register_device(context)
        device_norm = deepcopy(cpu_norm).to("chestnut")
        device_source = _device_leaf(source)
        expected = cpu_norm(source)
        result = device_norm(device_source)
        torch.testing.assert_close(result.detach().cpu(), expected.detach(), rtol=_RTOL, atol=_ATOL)
        _assert_state_matches(device_norm, cpu_norm)
        upstream = torch.randn(expected.shape, generator=generator)
        expected.backward(upstream)
        result.backward(upstream.to("chestnut"))
        _assert_gradients(device_source, source)
        _assert_parameter_gradients(device_norm, cpu_norm)
        del result, device_source, device_norm


def test_conv_bias_groups_and_dilation_gradients_match_cpu() -> None:
    generator = torch.Generator().manual_seed(20261101)
    cpu_layer = torch.nn.Conv2d(4, 6, 3, padding=2, dilation=2, groups=2, bias=True)
    source = torch.randn(2, 4, 7, 7, generator=generator, requires_grad=True)
    with MemoryContext.open() as context:
        register_device(context)
        device_layer = deepcopy(cpu_layer).to("chestnut")
        device_source = _device_leaf(source)
        expected = cpu_layer(source)
        result = device_layer(device_source)
        torch.testing.assert_close(result.detach().cpu(), expected.detach(), rtol=_RTOL, atol=_ATOL)
        upstream = torch.randn(expected.shape, generator=generator)
        expected.backward(upstream)
        result.backward(upstream.to("chestnut"))
        _assert_gradients(device_source, source)
        _assert_parameter_gradients(device_layer, cpu_layer)
        transposed = torch.nn.ConvTranspose2d(4, 4, 3).to("chestnut")
        with pytest.raises(RuntimeError, match="transposed"):
            transposed(device_source)
        del result, device_layer, device_source, transposed


def test_small_cnn_sgd_training_matches_cpu() -> None:
    generator = torch.Generator().manual_seed(20261101)
    cpu_model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, 3, padding=1, bias=False),
        torch.nn.BatchNorm2d(8),
        torch.nn.ReLU(),
        torch.nn.MaxPool2d(2),
        torch.nn.Conv2d(8, 8, 3, padding=1, bias=False),
        torch.nn.BatchNorm2d(8),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(8, 2),
    )
    inputs = torch.randn(4, 3, 8, 8, generator=generator)
    targets = torch.randn(4, 2, generator=generator)
    cpu_optimizer = torch.optim.SGD(cpu_model.parameters(), lr=0.05)
    with MemoryContext.open() as context:
        register_device(context)
        device_model = deepcopy(cpu_model).to("chestnut")
        device_optimizer = torch.optim.SGD(device_model.parameters(), lr=0.05)
        device_inputs, device_targets = inputs.to("chestnut"), targets.to("chestnut")
        losses = []
        for _step in range(4):
            cpu_optimizer.zero_grad(set_to_none=True)
            device_optimizer.zero_grad(set_to_none=True)
            cpu_loss = torch.nn.functional.mse_loss(cpu_model(inputs), targets)
            device_loss = torch.nn.functional.mse_loss(device_model(device_inputs), device_targets)
            torch.testing.assert_close(
                device_loss.detach().cpu(), cpu_loss.detach(), rtol=_RTOL, atol=_ATOL
            )
            cpu_loss.backward()
            device_loss.backward()
            cpu_optimizer.step()
            device_optimizer.step()
            losses.append(cpu_loss.item())
            _assert_state_matches(device_model, cpu_model)
            del device_loss
        assert losses[-1] < losses[0]
        device_optimizer.zero_grad(set_to_none=True)
        del device_model, device_optimizer, device_inputs, device_targets
