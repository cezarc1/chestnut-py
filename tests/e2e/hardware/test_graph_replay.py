import functools
import importlib.util
import traceback
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - PyTorch convention

from chestnut_py import register_device
from chestnut_runtime import MemoryContext, StreamCaptureError

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

D = "chestnut"
_SCALE = 1.0001
_REPLAYS = 32
_RTOL = 1e-4
_ATOL = 1e-5


def _on_device(body: "Callable[[MemoryContext], None]") -> None:
    with MemoryContext.open() as context:
        register_device(context)
        failure = None
        # Format failures as text so traceback frames do not retain device tensors across close().
        try:
            body(context)
        except Exception:  # noqa: BLE001 - re-raised below without the frames
            failure = traceback.format_exc()
        if failure is not None:
            raise AssertionError(failure)


def _transformer_module() -> "ModuleType":
    path = Path(__file__).with_name("test_transformer_training.py")
    spec = importlib.util.spec_from_file_location("_graph_transformer_model", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_replayed_chain_matches_cpu_and_capture_does_not_run() -> None:
    def body(context: MemoryContext) -> None:
        start = torch.linspace(-1.0, 1.0, 1024)
        x, y = start.to(D), torch.zeros(1024, device=D)
        graph = torch.accelerator.Graph()
        with graph:
            y.copy_(x).mul_(_SCALE).add_(1.0)
            x.copy_(y)
        torch.testing.assert_close(x.cpu(), start, rtol=0, atol=0)
        expected = start.clone()
        for _ in range(_REPLAYS):
            graph.replay()
            expected = expected.mul(_SCALE).add(1.0)
        torch.testing.assert_close(x.cpu(), expected, rtol=1e-6, atol=1e-6)
        counters = context.stream_counters()
        assert counters.graph_replays == _REPLAYS
        assert counters.graph_launches == 4 * _REPLAYS
        graph.reset()
        del x, y

    _on_device(body)


def test_static_inputs_copied_between_replays_drive_new_results() -> None:
    def body(context: MemoryContext) -> None:
        del context
        generator = torch.Generator().manual_seed(20261103)
        static_input = torch.zeros(64, 32, device=D)
        weight = torch.randn(32, 16, generator=generator)
        device_weight = weight.to(D)
        graph = torch.accelerator.Graph()
        with graph:
            hidden = (static_input @ device_weight).relu() * 2.0 + 1.0
            output = hidden.sum(dim=1)
        for _ in range(4):
            batch = torch.randn(64, 32, generator=generator)
            static_input.copy_(batch)
            graph.replay()
            expected = ((batch @ weight).relu() * 2.0 + 1.0).sum(dim=1)
            torch.testing.assert_close(output.cpu(), expected, rtol=_RTOL, atol=1e-4)
        graph.reset()
        del static_input, device_weight, hidden, output

    _on_device(body)


def test_captured_training_step_matches_cpu_every_replay() -> None:
    module = _transformer_module()

    def step(
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        tokens: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        logits = module._forward(model, tokens)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()
        optimizer.step()
        return loss.detach()

    def body(context: MemoryContext) -> None:
        torch.manual_seed(20261102)
        cpu_model = module._block()
        generator = torch.Generator().manual_seed(20261102)
        tokens = torch.randint(0, 32, (2, 8), generator=generator)
        targets = torch.randint(0, 32, (2, 8), generator=generator)
        cpu_optimizer = torch.optim.AdamW(cpu_model.parameters(), lr=1e-2)
        model = deepcopy(cpu_model).to(D)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, capturable=True)
        static_tokens, static_targets = tokens.to(D), targets.to(D)
        for _ in range(2):  # warm up: compile kernels and create optimizer state eagerly
            step(cpu_model, cpu_optimizer, tokens, targets)
            step(model, optimizer, static_tokens, static_targets)
            cpu_optimizer.zero_grad(set_to_none=True)
            optimizer.zero_grad(set_to_none=True)
        graph = torch.accelerator.Graph()
        with graph:
            static_loss = step(model, optimizer, static_tokens, static_targets)
        for _ in range(6):
            expected = step(cpu_model, cpu_optimizer, tokens, targets)
            cpu_optimizer.zero_grad(set_to_none=True)
            static_tokens.copy_(tokens)
            static_targets.copy_(targets)
            graph.replay()
            torch.testing.assert_close(static_loss.cpu(), expected, rtol=_RTOL, atol=_ATOL)
        for device_parameter, cpu_parameter in zip(
            model.parameters(), cpu_model.parameters(), strict=True
        ):
            torch.testing.assert_close(
                device_parameter.detach().cpu(), cpu_parameter.detach(), rtol=_RTOL, atol=_ATOL
            )
        assert context.stream_counters().graph_replays == 6
        graph.reset()
        del model, optimizer, static_tokens, static_targets, static_loss

    _on_device(body)


@pytest.mark.parametrize("call", ["cpu", "item", "randn", "synchronize", "upload"])
def test_capture_refuses_host_transfers_waits_and_rng(call: str) -> None:
    def body(context: MemoryContext) -> None:
        del context
        x = torch.ones(8, device=D)
        actions: dict[str, Callable[[], object]] = {
            "cpu": functools.partial(torch.Tensor.cpu, x),
            "item": lambda: x.sum().item(),
            "randn": functools.partial(torch.randn, 8, device=D),
            "synchronize": torch.accelerator.synchronize,
            "upload": lambda: x.copy_(torch.zeros(8)),
        }
        graph = torch.accelerator.Graph()
        with pytest.raises(StreamCaptureError, match="invalidated"), graph:
            actions[call]()
        retry = torch.accelerator.Graph()
        with retry:
            x.add_(1.0)
        retry.replay()
        torch.testing.assert_close(x.cpu(), torch.full((8,), 2.0), rtol=0, atol=0)
        retry.reset()

    _on_device(body)


def test_out_of_range_index_in_a_graph_raises_at_the_next_sync() -> None:
    def body(context: MemoryContext) -> None:
        del context
        table = torch.randn(5, 3)
        device_table = table.to(D)
        index = torch.tensor([4, 0, -1]).to(D)
        graph = torch.accelerator.Graph()
        with graph:
            rows = device_table[index]
        graph.replay()
        torch.testing.assert_close(rows.cpu(), table[torch.tensor([4, 0, -1])], rtol=0, atol=0)
        index.copy_(torch.tensor([1, 9, 2]))
        graph.replay()
        with pytest.raises(IndexError, match="out of range"):
            rows.cpu()
        index.copy_(torch.tensor([3, 2, 1]))
        graph.replay()
        torch.testing.assert_close(rows.cpu(), table[torch.tensor([3, 2, 1])], rtol=0, atol=0)
        graph.reset()
        del device_table, index, rows

    _on_device(body)


def test_graph_survives_a_queue_recycle_and_reset_blocks_replay() -> None:
    def body(context: MemoryContext) -> None:
        x = torch.zeros(256, device=D)
        graph = torch.accelerator.Graph()
        with graph:
            x.add_(1.0)
        graph.replay()
        controller = context._persistent_vector
        assert controller is not None
        controller._recycle()
        (x * 1.0).sum()  # eager work re-uploads its images into fresh slots
        graph.replay()
        torch.testing.assert_close(x.cpu(), torch.full((256,), 2.0), rtol=0, atol=0)
        graph.reset()
        with pytest.raises(RuntimeError, match="completed capture"):
            graph.replay()
        del x

    _on_device(body)


def test_capture_state_and_cache_hooks_on_device() -> None:
    def body(context: MemoryContext) -> None:
        del context
        torch.accelerator.empty_cache()
        torch.accelerator.empty_host_cache()
        x = torch.zeros(4, device=D)
        graph = torch.accelerator.Graph()
        with graph:
            assert torch.accelerator.current_stream().is_capturing()
            x.add_(3.0)
        assert not torch.accelerator.current_stream().is_capturing()
        graph.replay()
        torch.testing.assert_close(x.cpu(), torch.full((4,), 3.0), rtol=0, atol=0)
        graph.reset()
        del x

    _on_device(body)
