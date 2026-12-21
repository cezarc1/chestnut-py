import subprocess
import sys
import textwrap

_FAKE_CONTEXT = """
from __future__ import annotations

import struct
import threading
import time
from collections.abc import Callable

import pytest
import torch

from chestnut_py import register_device
from chestnut_runtime import AmdElementwiseOperation, AmdRandomSpec


class FakeContext:
    def __init__(self) -> None:
        self.storage: dict[int, bytearray] = {}
        self.random_calls: list[
            tuple[AmdElementwiseOperation, int, int, AmdRandomSpec]
        ] = []
        self.fail_random = False
        self.random_delay = 0.0
        self.random_started: threading.Event | None = None
        self._next_va = 0x10000

    def allocate(self, nbytes: int) -> int:
        va = self._next_va
        self._next_va += max(256, (nbytes + 255) & ~255)
        self.storage[va] = bytearray(nbytes)
        return va

    def free(self, va: int) -> None:
        self.storage.pop(va, None)

    def read_va(self, va: int, nbytes: int) -> bytes:
        return bytes(self.storage[va][:nbytes])

    def write_va(self, va: int, data: bytes) -> None:
        self.storage[va][: len(data)] = data

    def run_amd_random(
        self,
        operation: AmdElementwiseOperation,
        output_va: int,
        element_count: int,
        spec: AmdRandomSpec,
    ) -> None:
        if self.random_started is not None:
            self.random_started.set()
        if self.random_delay:
            time.sleep(self.random_delay)
        if self.fail_random:
            raise RuntimeError("injected random dispatch failure")
        self.random_calls.append((operation, output_va, element_count, spec))
        step = 2 if operation is AmdElementwiseOperation.RANDOM_NORMAL else 1
        values = [
            float((spec.seed + spec.offset + index * step) & 0xFFFFFF)
            for index in range(element_count)
        ]
        self.write_va(output_va, struct.pack(f"<{element_count}f", *values))

    def __getattr__(self, name: str) -> Callable[..., object]:
        def unsupported(*args: object, **kwargs: object) -> object:
            raise AssertionError(f"unexpected fake-context call: {name}")

        return unsupported


context = FakeContext()
register_device(context)
"""


def _run_in_subprocess(source: str) -> None:
    result = subprocess.run(  # noqa: S603 - fixed interpreter and test-owned source
        [sys.executable, "-c", _FAKE_CONTEXT + textwrap.dedent(source)],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_default_and_explicit_generators_are_independent() -> None:
    _run_in_subprocess(
        """
        torch.chestnut.manual_seed_all(-1)
        state = torch.chestnut.get_rng_state()
        assert struct.unpack("=QQ", bytes(state.tolist())) == (2**64 - 1, 0)
        with pytest.raises(OverflowError):
            torch.chestnut.manual_seed_all(2**64)
        with pytest.raises(OverflowError):
            torch.chestnut.manual_seed_all(-2**63 - 1)

        torch.chestnut.manual_seed_all(123)
        explicit = torch.Generator(device="chestnut").manual_seed(123)
        assert explicit.device.type == "chestnut"
        assert explicit.device.index == 0
        assert explicit.initial_seed() == 123

        explicit_values = torch.rand(4, device="chestnut", generator=explicit)
        assert explicit.get_offset() == 4
        assert torch.chestnut.get_rng_state().numel() == 16
        assert struct.unpack("=QQ", bytes(torch.chestnut.get_rng_state().tolist())) == (123, 0)

        default_values = torch.rand(4, device="chestnut")
        assert explicit.get_offset() == 4
        assert struct.unpack("=QQ", bytes(torch.chestnut.get_rng_state().tolist())) == (123, 4)
        torch.testing.assert_close(explicit_values.cpu(), default_values.cpu(), rtol=0, atol=0)
        """
    )


def test_explicit_generators_reproduce_uniform_and_normal_sequences() -> None:
    _run_in_subprocess(
        """
        first = torch.Generator(device="chestnut").manual_seed(777)
        second = torch.Generator(device="chestnut").manual_seed(777)
        first_uniform = torch.rand((2, 2), device="chestnut", generator=first)
        second_uniform = torch.rand((2, 2), device="chestnut", generator=second)
        first_normal = torch.randn(3, device="chestnut", generator=first)
        second_normal = torch.randn(3, device="chestnut", generator=second)

        torch.testing.assert_close(first_uniform.cpu(), second_uniform.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(first_normal.cpu(), second_normal.cpu(), rtol=0, atol=0)
        assert first.get_offset() == second.get_offset() == 10

        first.manual_seed(777)
        assert first.get_offset() == 0
        repeated = torch.rand((2, 2), device="chestnut", generator=first)
        torch.testing.assert_close(first_uniform.cpu(), repeated.cpu(), rtol=0, atol=0)
        """
    )


def test_empty_outputs_and_u64_offset_accounting() -> None:
    _run_in_subprocess(
        """
        generator = torch.Generator(device="chestnut").manual_seed(2**64 - 1)
        generator.set_offset(2**64 - 2)
        torch.rand(0, device="chestnut", generator=generator)
        torch.randn((0, 3), device="chestnut", generator=generator)
        assert generator.get_offset() == 2**64 - 2
        assert context.random_calls == []

        torch.rand(3, device="chestnut", generator=generator)
        operation, _, count, spec = context.random_calls[-1]
        assert operation is AmdElementwiseOperation.RANDOM_UNIFORM
        assert count == 3
        assert spec == AmdRandomSpec(2**64 - 1, 2**64 - 2)
        assert generator.get_offset() == 1

        generator.set_offset(2**64 - 2)
        torch.randn(2, device="chestnut", generator=generator)
        operation, _, count, spec = context.random_calls[-1]
        assert operation is AmdElementwiseOperation.RANDOM_NORMAL
        assert count == 2
        assert spec.offset == 2**64 - 2
        assert generator.get_offset() == 2
        """
    )


def test_generator_and_module_state_restore() -> None:
    _run_in_subprocess(
        """
        generator = torch.Generator(device="chestnut").manual_seed(99)
        torch.rand(5, device="chestnut", generator=generator)
        state = generator.get_state()
        assert state.device.type == "cpu"
        assert state.dtype is torch.uint8
        assert state.numel() == 16
        assert struct.unpack("=QQ", bytes(state.tolist())) == (99, 5)

        cloned = generator.clone_state()
        cloned_expected = torch.randn(4, device="chestnut", generator=cloned)
        assert cloned.get_offset() == 13
        assert generator.get_offset() == 5
        expected = torch.randn(4, device="chestnut", generator=generator)
        generator.set_state(state)
        actual = torch.randn(4, device="chestnut", generator=generator)
        torch.testing.assert_close(expected.cpu(), actual.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(expected.cpu(), cloned_expected.cpu(), rtol=0, atol=0)

        torch.chestnut.manual_seed_all(42)
        module_state = torch.chestnut.get_rng_state()
        module_expected = torch.rand(3, device="chestnut")
        torch.chestnut.set_rng_state(module_state)
        module_actual = torch.rand(3, device="chestnut")
        torch.testing.assert_close(module_expected.cpu(), module_actual.cpu(), rtol=0, atol=0)
        """
    )


def test_validation_and_failed_dispatch_do_not_consume_offsets() -> None:
    _run_in_subprocess(
        """
        generator = torch.Generator(device="chestnut").manual_seed(1234)
        with pytest.raises(RuntimeError, match="only float32"):
            torch.rand(2, device="chestnut", dtype=torch.float64, generator=generator)
        with pytest.raises(RuntimeError, match="only float32"):
            torch.randn(2, device="chestnut", dtype=torch.float16, generator=generator)
        with pytest.raises(RuntimeError, match="pinned"):
            torch.rand(2, device="chestnut", pin_memory=True, generator=generator)
        with pytest.raises(RuntimeError, match="strided|Sparsechestnut|layout|not implemented"):
            torch.rand(2, device="chestnut", layout=torch.sparse_coo, generator=generator)
        with pytest.raises(RuntimeError, match="device type for generator"):
            torch.rand(2, device="chestnut", generator=torch.Generator(device="cpu"))
        with pytest.raises(RuntimeError, match="only device index 0"):
            torch.Generator(device="chestnut:1")
        assert generator.get_offset() == 0
        assert context.random_calls == []

        with pytest.raises(TypeError, match="torch.ByteTensor"):
            generator.set_state(torch.empty(16, dtype=torch.int32))
        with pytest.raises(RuntimeError, match="exactly 16 bytes"):
            generator.set_state(torch.empty(15, dtype=torch.uint8))
        with pytest.raises(RuntimeError, match="contiguous"):
            generator.set_state(torch.empty(32, dtype=torch.uint8)[::2])
        with pytest.raises(RuntimeError, match="contiguous"):
            generator.set_state(torch.zeros(1, dtype=torch.uint8).expand(16))

        import chestnut_py

        ext = chestnut_py._load_extension()
        torch.chestnut.manual_seed_all(4321)
        baseline_state = torch.chestnut.get_rng_state()
        for non_contiguous in (
            torch.empty(32, dtype=torch.uint8)[::2],
            torch.zeros(1, dtype=torch.uint8).expand(16),
        ):
            with pytest.raises(RuntimeError, match="RNG state must be contiguous"):
                ext.set_rng_state(non_contiguous)
        assert torch.equal(torch.chestnut.get_rng_state(), baseline_state)

        generator.set_offset(9)
        context.fail_random = True
        with pytest.raises(RuntimeError, match="injected random dispatch failure"):
            torch.randn(4, device="chestnut", generator=generator)
        assert generator.get_offset() == 9
        assert context.random_calls == []
        """
    )


def test_threaded_dispatch_serializes_counters_without_deadlock() -> None:
    _run_in_subprocess(
        """
        import faulthandler

        faulthandler.dump_traceback_later(20, exit=True)
        torch.chestnut.manual_seed_all(123)
        context.random_delay = 0.05
        errors: list[BaseException] = []

        def work() -> None:
            try:
                for _ in range(5):
                    torch.rand(16, device="chestnut")
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=work) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []
        assert len(context.random_calls) == 10
        offsets = sorted(call[3].offset for call in context.random_calls)
        assert offsets == list(range(0, 160, 16))
        assert all(call[3].seed == 123 for call in context.random_calls)
        assert struct.unpack("=QQ", bytes(torch.chestnut.get_rng_state().tolist())) == (123, 160)

        state_before_failure = bytes(torch.chestnut.get_rng_state().tolist())
        context.fail_random = True
        with pytest.raises(RuntimeError, match="injected random dispatch failure"):
            torch.rand(4, device="chestnut")
        assert bytes(torch.chestnut.get_rng_state().tolist()) == state_before_failure
        assert len(context.random_calls) == 10

        context.fail_random = False
        context.random_delay = 0.0
        torch.rand(2, device="chestnut")
        assert context.random_calls[-1][3] == AmdRandomSpec(123, 160)
        assert struct.unpack("=QQ", bytes(torch.chestnut.get_rng_state().tolist())) == (123, 162)
        faulthandler.cancel_dump_traceback_later()
        """
    )


def test_reseed_and_state_restore_win_against_inflight_dispatch() -> None:
    _run_in_subprocess(
        """
        import faulthandler

        faulthandler.dump_traceback_later(20, exit=True)
        torch.chestnut.manual_seed_all(11)
        context.random_delay = 0.05
        context.random_started = threading.Event()
        errors: list[BaseException] = []

        def draw(element_count: int) -> None:
            try:
                torch.rand(element_count, device="chestnut")
            except BaseException as error:
                errors.append(error)

        worker = threading.Thread(target=draw, args=(4,))
        worker.start()
        assert context.random_started.wait(5)
        torch.chestnut.manual_seed_all(99)
        worker.join()
        assert not worker.is_alive()
        assert errors == []
        assert struct.unpack("=QQ", bytes(torch.chestnut.get_rng_state().tolist())) == (99, 0)

        restored = torch.Generator(device="chestnut").manual_seed(5150)
        restored.set_offset(7)
        restored_state = restored.get_state()
        assert restored_state.numel() == 16
        context.random_started.clear()
        worker = threading.Thread(target=draw, args=(3,))
        worker.start()
        assert context.random_started.wait(5)
        torch.chestnut.set_rng_state(restored_state)
        worker.join()
        assert not worker.is_alive()
        assert errors == []
        assert struct.unpack("=QQ", bytes(torch.chestnut.get_rng_state().tolist())) == (5150, 7)

        context.random_delay = 0.0
        torch.rand(1, device="chestnut")
        assert context.random_calls[-1][3] == AmdRandomSpec(5150, 7)
        assert struct.unpack("=QQ", bytes(torch.chestnut.get_rng_state().tolist())) == (5150, 8)
        faulthandler.cancel_dump_traceback_later()
        """
    )


def test_multithreaded_generator_seed_and_state_no_gil_deadlock() -> None:
    _run_in_subprocess(
        """
        import faulthandler

        faulthandler.dump_traceback_later(20, exit=True)
        shared = torch.Generator(device="chestnut").manual_seed(2026)
        valid_state = shared.get_state()
        barrier = threading.Barrier(4)
        errors: list[BaseException] = []

        def worker(worker_id: int) -> None:
            try:
                barrier.wait(5)
                for step in range(150):
                    seed_val = worker_id * 1000 + step
                    shared.manual_seed(seed_val)
                    snap = shared.get_state()
                    shared.set_offset(step)
                    _ = shared.get_offset()
                    _ = shared.initial_seed()
                    shared.set_state(snap if step % 2 == 0 else valid_state)
                    _ = shared.clone_state()
                    torch.chestnut.manual_seed_all(seed_val)
                    mod_snap = torch.chestnut.get_rng_state()
                    torch.chestnut.set_rng_state(mod_snap)
                    if step % 10 == 0:
                        _ = shared.seed()
                        torch.rand(4, device="chestnut", generator=shared)
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=worker, args=(idx,)) for idx in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []
        shared.manual_seed(77)
        assert struct.unpack("=QQ", bytes(shared.get_state().tolist())) == (77, 0)
        faulthandler.cancel_dump_traceback_later()
        """
    )
