from typing import Protocol, cast

import pytest
import torch

from chestnut_py import register_device
from chestnut_runtime import MemoryContext

_GENERATOR_STATE_BYTES = 16
_UNIFORM_MEAN_TOLERANCE = 0.05
_NORMAL_MEAN_TOLERANCE = 0.05
_NORMAL_STDDEV_TOLERANCE = 0.05


class _ChestnutBackend(Protocol):
    def manual_seed_all(self, seed: int) -> None: ...

    def get_rng_state(self) -> torch.Tensor: ...

    def set_rng_state(self, state: torch.Tensor) -> None: ...


def _backend() -> _ChestnutBackend:
    return cast("_ChestnutBackend", getattr(torch, "chestnut"))  # noqa: B009 - plugin module


def _assert_replayed(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


def test_rng_uniform_reproducibility_and_half_open_range() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        generator = torch.Generator(device="chestnut")
        generator.manual_seed(0x123456789ABCDEF0)
        first = torch.rand(4097, device="chestnut", generator=generator)
        second = torch.rand(4097, device="chestnut", generator=generator)
        generator.manual_seed(0x123456789ABCDEF0)
        replay_first = torch.rand(4097, device="chestnut", generator=generator)
        replay_second = torch.rand(4097, device="chestnut", generator=generator)

        assert first.device.type == "chestnut"
        assert first.dtype is torch.float32
        _assert_replayed(replay_first, first)
        _assert_replayed(replay_second, second)
        assert not torch.equal(first.cpu(), second.cpu())
        first_cpu = first.cpu()
        assert bool((first_cpu >= 0).all())
        assert bool((first_cpu < 1).all())
        assert (
            0.5 - _UNIFORM_MEAN_TOLERANCE < first_cpu.mean().item() < 0.5 + _UNIFORM_MEAN_TOLERANCE
        )
        del replay_second, replay_first, second, first, generator


def test_rng_normal_reproducibility_and_finite_moments() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        generator = torch.Generator(device="chestnut")
        generator.manual_seed(42)
        first = torch.randn((65, 63), device="chestnut", generator=generator)
        generator.manual_seed(42)
        replay = torch.randn((65, 63), device="chestnut", generator=generator)

        _assert_replayed(replay, first)
        values = first.cpu()
        assert bool(values.isfinite().all())
        assert abs(values.mean().item()) < _NORMAL_MEAN_TOLERANCE
        assert 1.0 - _NORMAL_STDDEV_TOLERANCE < values.std().item() < 1.0 + _NORMAL_STDDEV_TOLERANCE
        del replay, first, values, generator


def test_rng_state_restore_and_explicit_generator_independence() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        backend = _backend()
        backend.manual_seed_all(20261030)
        state = backend.get_rng_state()
        assert state.device.type == "cpu"
        assert state.dtype is torch.uint8
        assert state.numel() == _GENERATOR_STATE_BYTES
        first = torch.rand(65, device="chestnut")
        second = torch.randn(65, device="chestnut")
        backend.set_rng_state(state)
        replay_first = torch.rand(65, device="chestnut")
        replay_second = torch.randn(65, device="chestnut")
        _assert_replayed(replay_first, first)
        _assert_replayed(replay_second, second)
        state_after_replay = backend.get_rng_state()

        left = torch.Generator(device="chestnut").manual_seed(99)
        right = torch.Generator(device="chestnut").manual_seed(99)
        left_first = torch.rand(65, device="chestnut", generator=left)
        right_first = torch.rand(65, device="chestnut", generator=right)
        _assert_replayed(right_first, left_first)
        left_second = torch.rand(65, device="chestnut", generator=left)
        right_second = torch.rand(65, device="chestnut", generator=right)
        _assert_replayed(right_second, left_second)
        assert torch.equal(backend.get_rng_state(), state_after_replay)
        del right_second, left_second, right_first, left_first, right, left
        del state_after_replay, replay_second, replay_first, second, first, state


def test_rng_unsupported_dtype_does_not_advance_generator() -> None:
    with MemoryContext.open() as context:
        register_device(context)
        backend = _backend()
        backend.manual_seed_all(7)
        state = backend.get_rng_state()
        with pytest.raises(RuntimeError, match="float32"):
            torch.rand(4, dtype=torch.float16, device="chestnut")
        with pytest.raises(RuntimeError, match="float32"):
            torch.randn(4, dtype=torch.float64, device="chestnut")
        with pytest.raises(NotImplementedError, match=r"aten\.random_\.from"):
            torch.randint(10, (4,), device="chestnut")
        assert torch.equal(backend.get_rng_state(), state)
        del state
