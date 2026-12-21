from copy import deepcopy
from typing import NamedTuple

import torch

from chestnut_py import register_device
from chestnut_runtime import BlockState, MemoryContext


class TrainingMetrics(NamedTuple):
    steps: int
    learning_rate: float
    max_forward_error: float
    max_input_gradient_error: float
    max_parameter_error: float


class ResourceSnapshot(NamedTuple):
    live_allocations: int
    allocated_bytes: int


def _resource_snapshot(context: MemoryContext) -> ResourceSnapshot:
    return ResourceSnapshot(
        len(context._allocations),
        sum(
            block.size
            for block in context._physical_allocator.blocks
            if block.state is BlockState.ALLOCATED
        ),
    )


def _assert_parameters_match(
    cpu_model: torch.nn.Module,
    device_model: torch.nn.Module,
) -> float:
    maximum_error = 0.0
    for cpu_parameter, device_parameter in zip(
        cpu_model.parameters(), device_model.parameters(), strict=True
    ):
        actual = device_parameter.detach().cpu()
        torch.testing.assert_close(actual, cpu_parameter.detach(), rtol=1e-4, atol=1e-6)
        maximum_error = max(maximum_error, (actual - cpu_parameter.detach()).abs().max().item())
    return maximum_error


def test_mlp_forward_backward_and_repeated_sgd_match_cpu() -> None:  # noqa: PLR0915
    generator = torch.Generator().manual_seed(20261030)
    cpu_model = torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 1),
    )
    for parameter in cpu_model.parameters():
        with torch.no_grad():
            parameter.copy_(0.1 * torch.randn(parameter.shape, generator=generator))
    inputs = torch.randn(6, 4, generator=generator, requires_grad=True)
    targets = torch.randn(6, 1, generator=generator)
    cpu_optimizer = torch.optim.SGD(cpu_model.parameters(), lr=0.05)
    max_forward_error = 0.0
    max_input_gradient_error = 0.0
    max_parameter_error = 0.0

    with MemoryContext.open() as context:
        register_device(context)
        device_model = deepcopy(cpu_model).to("chestnut")
        device_inputs = inputs.detach().to("chestnut")
        device_inputs.requires_grad_()
        device_targets = targets.to("chestnut")
        device_optimizer = torch.optim.SGD(device_model.parameters(), lr=0.05)
        stable_resources: ResourceSnapshot | None = None
        for _step in range(3):
            cpu_optimizer.zero_grad(set_to_none=True)
            device_optimizer.zero_grad(set_to_none=True)
            inputs.grad = None
            device_inputs.grad = None
            cpu_output = cpu_model(inputs)
            device_output = device_model(device_inputs)
            actual_output = device_output.detach().cpu()
            torch.testing.assert_close(actual_output, cpu_output, rtol=1e-4, atol=1e-6)
            max_forward_error = max(
                max_forward_error, (actual_output - cpu_output).abs().max().item()
            )
            cpu_loss = torch.nn.functional.mse_loss(cpu_output, targets)
            device_loss = torch.nn.functional.mse_loss(device_output, device_targets)
            torch.testing.assert_close(device_loss.cpu(), cpu_loss, rtol=1e-4, atol=1e-6)
            cpu_loss.backward()
            device_loss.backward()
            assert inputs.grad is not None
            assert device_inputs.grad is not None
            actual_input_gradient = device_inputs.grad.cpu()
            torch.testing.assert_close(actual_input_gradient, inputs.grad, rtol=1e-4, atol=1e-6)
            max_input_gradient_error = max(
                max_input_gradient_error,
                (actual_input_gradient - inputs.grad).abs().max().item(),
            )
            cpu_optimizer.step()
            device_optimizer.step()
            max_parameter_error = max(
                max_parameter_error, _assert_parameters_match(cpu_model, device_model)
            )
            del device_loss, device_output
            if _step == 0:
                cpu_optimizer.zero_grad(set_to_none=True)
                device_optimizer.zero_grad(set_to_none=True)
                inputs.grad = None
                device_inputs.grad = None
                stable_resources = _resource_snapshot(context)

        cpu_optimizer.zero_grad(set_to_none=True)
        device_optimizer.zero_grad(set_to_none=True)
        inputs.grad = None
        device_inputs.grad = None
        metrics = TrainingMetrics(
            3, 0.05, max_forward_error, max_input_gradient_error, max_parameter_error
        )
        print(f"seed=20261030 MLP=Linear(4,8)->ReLU->Linear(8,1) metrics={metrics}")  # noqa: T201
        del device_optimizer
        assert stable_resources is not None
        assert _resource_snapshot(context) == stable_resources
        del device_model, device_inputs, device_targets
