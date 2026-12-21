import time
from copy import deepcopy
from typing import cast

import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention
from torch import nn

from chestnut_py import register_device
from chestnut_runtime import MemoryContext

_RTOL = 1e-4
_ATOL = 1e-5
_STEPS = 4


def _block(vocab: int = 32, width: int = 16, hidden: int = 32) -> nn.ModuleDict:
    return nn.ModuleDict(
        {
            "embed": nn.Embedding(vocab, width),
            "norm": nn.RMSNorm(width),
            "qkv": nn.Linear(width, 3 * width, bias=False),
            "proj": nn.Linear(width, width, bias=False),
            "gate": nn.Linear(width, hidden, bias=False),
            "up": nn.Linear(width, hidden, bias=False),
            "down": nn.Linear(hidden, width, bias=False),
            "head": nn.Linear(width, vocab, bias=False),
        }
    )


def _forward(model: nn.ModuleDict, tokens: torch.Tensor, heads: int = 2) -> torch.Tensor:
    x = model["embed"](tokens)
    batch, length, width = x.shape
    q, k, v = (
        t.view(batch, length, heads, -1).transpose(1, 2)
        for t in model["qkv"](model["norm"](x)).split(width, -1)
    )
    scores = (q @ k.transpose(-1, -2)) * (width // heads) ** -0.5
    causal = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
    attention = scores.masked_fill(causal.logical_not(), float("-inf")).softmax(-1)
    x = x + model["proj"]((attention @ v).transpose(1, 2).reshape(batch, length, width))
    h = model["norm"](x)
    x = x + model["down"](F.silu(model["gate"](h)) * model["up"](h))
    return cast("torch.Tensor", model["head"](model["norm"](x)))


def _assert_close(device: torch.Tensor, cpu: torch.Tensor) -> None:
    torch.testing.assert_close(device.detach().cpu(), cpu.detach(), rtol=_RTOL, atol=_ATOL)


def _train(cpu_model: nn.ModuleDict) -> list[float]:
    device_model = deepcopy(cpu_model).to("chestnut")
    cpu_optimizer = torch.optim.AdamW(cpu_model.parameters(), lr=1e-2)
    device_optimizer = torch.optim.AdamW(device_model.parameters(), lr=1e-2)
    generator = torch.Generator().manual_seed(20261102)
    tokens = torch.randint(0, 32, (2, 8), generator=generator)
    targets = torch.randint(0, 32, (2, 8), generator=generator)
    device_tokens, device_targets = tokens.to("chestnut"), targets.to("chestnut")
    losses = []
    for step in range(_STEPS):
        started = time.perf_counter()
        cpu_loss = F.cross_entropy(_forward(cpu_model, tokens).flatten(0, 1), targets.flatten())
        device_loss = F.cross_entropy(
            _forward(device_model, device_tokens).flatten(0, 1), device_targets.flatten()
        )
        _assert_close(device_loss, cpu_loss)
        cpu_loss.backward()
        device_loss.backward()
        for device_parameter, cpu_parameter in zip(
            device_model.parameters(), cpu_model.parameters(), strict=True
        ):
            assert device_parameter.grad is not None
            assert cpu_parameter.grad is not None
            _assert_close(device_parameter.grad, cpu_parameter.grad)
        cpu_optimizer.step()
        device_optimizer.step()
        cpu_optimizer.zero_grad(set_to_none=True)
        device_optimizer.zero_grad(set_to_none=True)
        for device_tensor, cpu_tensor in zip(
            device_model.state_dict().values(), cpu_model.state_dict().values(), strict=True
        ):
            _assert_close(device_tensor, cpu_tensor)
        losses.append(cpu_loss.item())
        print(f"step {step}: loss {losses[-1]:.4f}, wall {time.perf_counter() - started:.1f}s")  # noqa: T201
    return losses


def test_tiny_transformer_adamw_training_matches_cpu() -> None:
    torch.manual_seed(20261102)
    cpu_model = _block()
    with MemoryContext.open() as context:
        register_device(context)
        losses = _train(cpu_model)
    assert losses[-1] < losses[0]
