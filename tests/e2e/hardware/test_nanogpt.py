import importlib.util
import io
import math
import traceback
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

D = "chestnut"
_RTOL = 1e-4
_ATOL = 1e-5
_STEPS = 4
_ROOT = Path(__file__).resolve().parents[3]
_MODEL = _ROOT / "examples" / "nanogpt" / "model.py"
_BENCHMARK = _ROOT / "benchmarks" / "nanogpt_step.py"
_BF16_RTOL = 2e-2
_BF16_STEPS = 3
_DROPOUT_LOSS_GAP = 1e-4  # measured gap 1.2e-3; repeated runs of one model agree exactly
_GRAPH_RTOL = 1e-4  # the existing graph tolerance, see test_graph_replay.py
_GRAPH_ATOL = 1e-5


def _nanogpt() -> "ModuleType":
    spec = importlib.util.spec_from_file_location("_vendored_nanogpt_model", _MODEL)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gpt(module: "ModuleType", dropout: float = 0.0) -> Any:  # noqa: ANN401 - nanoGPT's GPT
    torch.manual_seed(20261104)
    config = module.GPTConfig(
        block_size=16, vocab_size=65, n_layer=2, n_head=2, n_embd=32, dropout=dropout, bias=True
    )
    return module.GPT(config)


def _on_device(body: "Callable[[], None]") -> None:
    with MemoryContext.open() as context:
        register_device(context)
        failure = None
        # Format failures as text so traceback frames do not retain device tensors across close().
        try:
            body()
        except Exception:  # noqa: BLE001 - re-raised below without the frames
            failure = traceback.format_exc()
        if failure is not None:
            raise AssertionError(failure)


def _close(device: torch.Tensor | None, cpu: torch.Tensor | None) -> None:
    assert device is not None
    assert cpu is not None
    torch.testing.assert_close(device.detach().cpu(), cpu.detach(), rtol=_RTOL, atol=_ATOL)


def _batch(generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = torch.randint(0, 65, (4, 17), generator=generator)
    return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


def test_nanogpt_training_steps_match_cpu() -> None:
    module = _nanogpt()

    def body() -> None:
        cpu_model = _gpt(module)
        model = deepcopy(cpu_model).to(D)
        assert model.lm_head.weight is model.transformer.wte.weight
        cpu_optimizer = cpu_model.configure_optimizers(0.1, 1e-3, (0.9, 0.99), "cpu")
        optimizer = model.configure_optimizers(0.1, 1e-3, (0.9, 0.99), "cpu")
        assert len(optimizer.param_groups[0]["params"]) == len(
            cpu_optimizer.param_groups[0]["params"]
        )
        x, y = _batch(torch.Generator().manual_seed(20261104))  # one batch, so loss must fall
        losses = []
        for _ in range(_STEPS):
            _, cpu_loss = cpu_model(x, y)
            _, loss = model(x.to(D), y.to(D))
            _close(loss, cpu_loss)
            cpu_loss.backward()
            loss.backward()
            cpu_norm = torch.nn.utils.clip_grad_norm_(cpu_model.parameters(), 1.0)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            _close(norm, cpu_norm)
            for device_parameter, cpu_parameter in zip(
                model.parameters(), cpu_model.parameters(), strict=True
            ):
                _close(device_parameter.grad, cpu_parameter.grad)
            cpu_optimizer.step()
            optimizer.step()
            cpu_optimizer.zero_grad(set_to_none=True)
            optimizer.zero_grad(set_to_none=True)
            for device_tensor, cpu_tensor in zip(
                model.state_dict().values(), cpu_model.state_dict().values(), strict=True
            ):
                _close(device_tensor, cpu_tensor)
            losses.append(cpu_loss.item())
        assert losses[-1] < losses[0]

    _on_device(body)


def test_dropout_trains_on_the_device_and_eval_matches_cpu() -> None:
    module = _nanogpt()

    def body() -> None:
        cpu_model = _gpt(module, dropout=0.2)
        model = deepcopy(cpu_model).to(D)
        x, y = _batch(torch.Generator().manual_seed(7))
        first = model(x.to(D), y.to(D))[1]
        second = model(x.to(D), y.to(D))[1]
        assert first.item() != second.item()
        assert math.isfinite(first.item())
        first.backward()
        assert all(p.grad is not None for p in model.parameters())
        model.eval()
        cpu_model.eval()
        _close(model(x.to(D), y.to(D))[1], cpu_model(x, y)[1])

    _on_device(body)


def test_topk_and_multinomial_match_cpu_semantics_on_the_device() -> None:
    def body() -> None:
        logits = torch.randn(8, 65, generator=torch.Generator().manual_seed(3))
        values, indices = torch.topk(logits.to(D), 10)
        expected_values, expected_indices = torch.topk(logits, 10)
        _close(values, expected_values)
        assert torch.equal(indices.cpu(), expected_indices)
        torch.manual_seed(11)
        probs = torch.tensor([[0.0, 0.7, 0.0, 0.3]])
        draws = torch.multinomial(probs.to(D), 2000, replacement=True).cpu()
        assert set(draws.unique().tolist()) <= {1, 3}
        share = (draws == 1).double().mean().item()
        assert 0.65 < share < 0.75, share
        distinct = torch.multinomial(torch.rand(1, 65).to(D), 65).cpu()
        assert sorted(distinct[0].tolist()) == list(range(65))

    _on_device(body)


def test_checkpoint_round_trip_and_generation() -> None:
    module = _nanogpt()

    def body() -> None:
        model = _gpt(module).to(D)
        optimizer = model.configure_optimizers(0.1, 1e-3, (0.9, 0.99), "cpu")
        x, y = _batch(torch.Generator().manual_seed(5))
        model(x.to(D), y.to(D))[1].backward()
        optimizer.step()
        buffer = io.BytesIO()
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, buffer)
        buffer.seek(0)
        loaded = torch.load(buffer, map_location="cpu")
        for name, tensor in model.state_dict().items():
            assert torch.equal(loaded["model"][name], tensor.cpu()), name
        restored = _gpt(module)
        restored.load_state_dict(loaded["model"])
        restored.to(D).eval()
        torch.manual_seed(1)
        tokens = restored.generate(torch.zeros((1, 1), dtype=torch.long, device=D), 20, top_k=5)
        assert tokens.shape == (1, 21)
        assert tokens.device.type == "chestnut"
        assert int(tokens.min()) >= 0
        assert int(tokens.max()) < 65

    _on_device(body)


def _benchmark() -> "ModuleType":
    spec = importlib.util.spec_from_file_location("_nanogpt_step_benchmark", _BENCHMARK)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _laptop_gpt(bench: "ModuleType", dropout: float = 0.0) -> tuple[Any, int, int]:
    layers, heads, width, block, batch = bench._SIZES["laptop"]
    torch.manual_seed(1337)
    config = bench._load_model_module().GPTConfig(
        block_size=block,
        vocab_size=bench._VOCAB,
        n_layer=layers,
        n_head=heads,
        n_embd=width,
        dropout=dropout,
        bias=False,
    )
    return bench._load_model_module().GPT(config), block, batch


def test_bf16_autocast_step_matches_cpu_bf16() -> None:
    bench = _benchmark()

    def body() -> None:
        cpu_model, block, batch = _laptop_gpt(bench)
        cpu_optimizer = bench._optimizer(cpu_model, capturable=False)
        model = deepcopy(cpu_model).to(D)
        optimizer = bench._optimizer(model, capturable=False)
        losses = []
        for x, y in bench._batches(_BF16_STEPS, batch, block):
            expected = bench._step(
                cpu_model,
                cpu_optimizer,
                x,
                y,
                bench._autocast("cpu", bfloat16=True),
            ).item()
            loss = bench._step(
                model,
                optimizer,
                x.to(D),
                y.to(D),
                bench._autocast(D, bfloat16=True),
            ).item()
            assert math.isfinite(loss)
            assert abs(loss - expected) <= _BF16_RTOL * abs(expected), (loss, expected)
            losses.append(loss)
        assert len(set(losses)) == _BF16_STEPS  # each step moved the weights

    _on_device(body)


def test_bf16_autocast_step_replays_like_eager() -> None:
    bench = _benchmark()

    def body() -> None:
        cpu_model, block, batch = _laptop_gpt(bench)
        batches = bench._batches(_BF16_STEPS + 1, batch, block)
        eager_model = deepcopy(cpu_model).to(D)
        eager_optimizer = bench._optimizer(eager_model, capturable=True)
        eager = [
            bench._step(
                eager_model,
                eager_optimizer,
                x.to(D),
                y.to(D),
                bench._autocast(D, bfloat16=True, cache_enabled=False),
            ).item()
            for x, y in batches
        ]
        model = deepcopy(cpu_model).to(D)
        optimizer = bench._optimizer(model, capturable=True)
        static_x = torch.empty((batch, block), dtype=torch.long, device=D)
        static_y = torch.empty_like(static_x)
        static_x.copy_(batches[0][0])
        static_y.copy_(batches[0][1])
        replayed = [
            bench._step(
                model,
                optimizer,
                static_x,
                static_y,
                bench._autocast(D, bfloat16=True, cache_enabled=False),
            ).item()
        ]
        graph = torch.accelerator.Graph()
        with graph:
            static_loss = bench._step(
                model,
                optimizer,
                static_x,
                static_y,
                bench._autocast(D, bfloat16=True, cache_enabled=False),
            )
        for x, y in batches[1:]:
            static_x.copy_(x)
            static_y.copy_(y)
            graph.replay()
            replayed.append(float(static_loss.item()))
        assert len(set(eager)) == len(eager)
        torch.testing.assert_close(
            torch.tensor(replayed), torch.tensor(eager), rtol=_GRAPH_RTOL, atol=_GRAPH_ATOL
        )
        graph.reset()
        del model, optimizer, static_x, static_y, static_loss

    _on_device(body)


def test_bf16_autocast_weight_cast_is_not_cached_across_replays() -> None:
    def body() -> None:
        generator = torch.Generator().manual_seed(9)
        weight = torch.randn(32, 64, generator=generator).to(D)
        x = torch.randn(16, 64, generator=generator).to(D)
        graph = torch.accelerator.Graph()
        with graph, torch.autocast(D, dtype=torch.bfloat16, cache_enabled=False):
            out = torch.nn.functional.linear(x, weight)
        previous = None
        for scale in (1.0, -3.0):
            weight.copy_(torch.randn(32, 64, generator=generator) * scale)
            graph.replay()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                expected = torch.nn.functional.linear(x.cpu(), weight.cpu())
            torch.testing.assert_close(out.cpu().float(), expected.float(), rtol=2e-2, atol=2e-2)
            assert previous is None or not torch.equal(previous, expected)  # weights mattered
            previous = expected
        graph.reset()
        del weight, x, out

    _on_device(body)


def test_bf16_dropout_step_trains() -> None:
    bench = _benchmark()
    rate = 0.2

    def body() -> None:
        cpu_model, block, batch = _laptop_gpt(bench, dropout=rate)
        model = deepcopy(cpu_model).to(D)
        optimizer = bench._optimizer(model, capturable=False)
        # The same weights with the model's dropout at 0.0, to show the step's dropout fires.
        plain = _laptop_gpt(bench, dropout=0.0)[0]
        plain.load_state_dict(cpu_model.state_dict())
        plain = plain.to(D)
        torch.manual_seed(2026)
        ones = torch.ones((64, 64), dtype=torch.bfloat16, device=D)
        with torch.autocast(D, dtype=torch.bfloat16):
            masks = [torch.nn.functional.dropout(ones, rate, training=True).cpu() for _ in range(2)]
        for mask in masks:
            assert mask.dtype == torch.bfloat16
            assert abs((mask == 0).float().mean().item() - rate) < 0.05
            assert set(mask.unique().tolist()) <= {0.0, 1.25}  # survivors scale by 1 / (1 - rate)
        assert not torch.equal(masks[0], masks[1])  # the RNG advanced between calls
        x, y = next(iter(bench._batches(1, batch, block)))
        x, y = x.to(D), y.to(D)  # one repeated batch, so the loss must fall

        def first_loss(candidate: Any, seed: int) -> float:  # noqa: ANN401 - nanoGPT's GPT
            torch.manual_seed(seed)
            with bench._autocast(D, bfloat16=True):
                return float(candidate(x, y)[1].item())

        # Dropout inside the model fires: identical weights, batch and seed, yet the loss differs
        # from the dropout-free model, and a different seed gives a different mask and loss.
        with_dropout = first_loss(model, 7)
        assert first_loss(model, 7) == with_dropout  # same seed, same mask
        assert first_loss(model, 8) != with_dropout  # new seed, new mask
        without_dropout = first_loss(plain, 7)
        assert first_loss(plain, 8) == without_dropout  # nothing random without dropout
        assert abs(with_dropout - without_dropout) > _DROPOUT_LOSS_GAP, (
            with_dropout,
            without_dropout,
        )
        losses = [
            bench._step(model, optimizer, x, y, bench._autocast(D, bfloat16=True)).item()
            for _ in range(_BF16_STEPS)
        ]
        assert all(math.isfinite(loss) for loss in losses), losses
        assert len(set(losses)) == _BF16_STEPS, losses  # weights and masks moved every step
        assert losses[-1] < losses[0], losses

    _on_device(body)
