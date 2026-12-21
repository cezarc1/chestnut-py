import faulthandler
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import chestnut_runtime.memory_context as memory_context_module
from chestnut_pci.usb_session import _open_byte_view
from chestnut_runtime import (
    AmdDiscovery,
    AmdElementwiseOperation,
    MemoryContext,
    PciBarInfo,
    Vmid0State,
)

if TYPE_CHECKING:
    from collections.abc import Generator

    from chestnut_pci.usb_session import ReadableBuffer, WritableBuffer
    from chestnut_runtime.amd_persistent_vector import AmdPersistentVectorController

_ROOT = 0x1000
_VRAM_SIZE = 128 << 20
_DWORD_SIZE = 4
_THREAD_COUNT = 8
_ITERATIONS_PER_THREAD = 6
_ACCESS_SLEEP_SECONDS = 0.001
_WATCHDOG_SECONDS = 15
_SUBPROCESS_TIMEOUT_SECONDS = 25


class _AccessGuard:
    def __init__(self) -> None:
        self.enabled = False
        self.overlap_count = 0
        self._mutex = threading.Lock()
        self._busy = False

    @contextmanager
    def access(self, operation: str) -> "Generator[None]":
        if not self.enabled:
            yield
            return
        with self._mutex:
            if self._busy:
                self.overlap_count += 1
                msg = f"re-entrant fake device access during {operation}"
                raise AssertionError(msg)
            self._busy = True
        try:
            time.sleep(_ACCESS_SLEEP_SECONDS)
            yield
        finally:
            with self._mutex:
                self._busy = False


class _GuardedSession:
    def __init__(self, guard: _AccessGuard) -> None:
        self._guard = guard
        self._values: dict[int, int] = {}
        self.closed = False

    def pcie_mem_read(self, address: int, size: int) -> bytes:
        assert address % 4 == 0
        assert size % 4 == 0
        with self._guard.access("session read"):
            return b"".join(
                self._values.get(offset, 0).to_bytes(4, "little")
                for offset in range(address, address + size, 4)
            )

    def pcie_mem_read_into(self, address: int, buffer: "WritableBuffer") -> int:
        with _open_byte_view(buffer, writable=True) as view:
            payload = self.pcie_mem_read(address, len(view))
            view[:] = payload
            return len(payload)

    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        with _open_byte_view(data, writable=False) as view:
            raw = bytes(view)
        assert address % 4 == 0
        assert len(raw) % 4 == 0
        with self._guard.access("session write"):
            for offset in range(0, len(raw), 4):
                self._values[address + offset] = int.from_bytes(raw[offset : offset + 4], "little")

    def pci_config_read(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        size: int = 4,
    ) -> int:
        del bus, device, function, offset, size
        raise AssertionError

    def pci_config_write(  # noqa: PLR0913, PLR0917
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        value: int,
        size: int = 4,
    ) -> None:
        del bus, device, function, offset, value, size
        raise AssertionError

    def verify_link(self) -> None:
        raise AssertionError

    def close(self) -> None:
        with self._guard.access("session close"):
            self.closed = True


class _GuardedController:
    def __init__(self, guard: _AccessGuard) -> None:
        self._guard = guard

    def execute_elementwise(self) -> None:
        with self._guard.access("dispatch"):
            pass

    def mark_mappings_changed(self) -> None:
        with self._guard.access("mark"):
            pass

    def synchronize(self, *, timeout: float) -> None:
        assert timeout > 0
        with self._guard.access("synchronize"):
            pass

    def query(self) -> bool:
        with self._guard.access("query"):
            return True

    def record_event(self) -> int:
        with self._guard.access("record event"):
            return 0

    def _validate_event_token(self, token: int) -> None:
        if token != 0:
            msg = f"unexpected fake event token {token!r}"
            raise ValueError(msg)

    def event_query(self, token: int) -> bool:
        self._validate_event_token(token)
        with self._guard.access("event query"):
            return True

    def event_wait(self, token: int, *, timeout: float) -> None:
        self._validate_event_token(token)
        assert timeout > 0
        with self._guard.access("event wait"):
            pass

    def close(self, *, timeout: float) -> None:
        assert timeout > 0
        with self._guard.access("controller close"):
            pass


def _discovery() -> AmdDiscovery:
    return AmdDiscovery(
        vram_size=_VRAM_SIZE,
        discovery_offset=_VRAM_SIZE - (64 << 10),
        version=4,
        base64=True,
        instances=(),
        arch="gfx1200",
    )


def _state() -> Vmid0State:
    return Vmid0State(
        mm_start_pfn=0,
        mm_end_pfn=0,
        mm_base=_ROOT | 1,
        mm_cntl=0,
        gc_start_pfn=0,
        gc_end_pfn=0,
        gc_base=_ROOT | 1,
        gc_cntl=0,
    )


class _StressState:
    def __init__(self, context: MemoryContext, shared_va: int) -> None:
        self.context = context
        self.shared_va = shared_va
        self.start = threading.Barrier(_THREAD_COUNT)
        self.errors: list[str] = []
        self.errors_lock = threading.Lock()


def _run_worker(state: _StressState, worker_id: int) -> None:
    context = state.context
    shared_va = state.shared_va
    try:
        state.start.wait(timeout=5)
        for iteration in range(_ITERATIONS_PER_THREAD):
            match (worker_id + iteration) % _ITERATIONS_PER_THREAD:
                case 0:
                    context.run_amd_elementwise(
                        AmdElementwiseOperation.RELU,
                        shared_va,
                        None,
                        shared_va,
                        _DWORD_SIZE,
                    )
                case 1:
                    assert len(context.read_va(shared_va, _DWORD_SIZE)) == _DWORD_SIZE
                case 2:
                    context.write_va(shared_va, worker_id.to_bytes(_DWORD_SIZE, "little"))
                case 3:
                    payload = b"nested-public-call"
                    temporary_va = context.allocate(len(payload))
                    context.write_va(temporary_va, payload)
                    assert context.read_va(temporary_va, len(payload)) == payload
                    context.free(temporary_va)
                case 4:
                    token = context.record_event()
                    assert context.event_query(token)
                    context.event_wait(token)
                case 5:
                    assert context.query()
                    context.synchronize()
            time.sleep(0.0002)
    except BaseException as error:  # noqa: BLE001 - retain every worker failure
        with state.errors_lock:
            state.errors.append(f"worker {worker_id}: {type(error).__name__}: {error}")


def _exercise_concurrent_context() -> None:
    guard = _AccessGuard()
    session = _GuardedSession(guard)
    controller = _GuardedController(guard)
    bars = (PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),)

    def fake_dispatch(*_args: object, **kwargs: object) -> None:
        assert kwargs["persistent_controller"] is controller
        controller.execute_elementwise()

    with (
        patch.object(memory_context_module, "read_vmid0_state", return_value=_state()),
        patch.object(memory_context_module, "flush_mm_tlb", return_value=None),
        patch.object(memory_context_module, "run_amd_elementwise", fake_dispatch),
    ):
        context = MemoryContext(session, _discovery(), bars=bars, timeout=0.25)
        context._persistent_vector = cast("AmdPersistentVectorController", controller)
        state = _StressState(context, context.allocate(64))
        guard.enabled = True
        threads = [
            threading.Thread(
                target=_run_worker,
                args=(state, worker_id),
                name=f"context-worker-{worker_id}",
            )
            for worker_id in range(_THREAD_COUNT)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        guard.enabled = False

        alive = [thread.name for thread in threads if thread.is_alive()]
        if alive:
            msg = f"concurrency scenario deadlocked or stalled: {alive}"
            raise AssertionError(msg)
        if state.errors:
            msg = f"concurrent context operations failed: {state.errors}"
            raise AssertionError(msg)
        assert guard.overlap_count == 0
        context.free(state.shared_va)
        context.close()
        assert session.closed


def test_memory_context_serializes_mixed_public_operations() -> None:
    completed = subprocess.run(  # noqa: S603 - fixed interpreter and local test script
        [sys.executable, str(Path(__file__).resolve())],
        capture_output=True,
        text=True,
        timeout=_SUBPROCESS_TIMEOUT_SECONDS,
        check=False,
    )
    assert completed.returncode == 0, (
        f"concurrency child exited {completed.returncode}\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )


if __name__ == "__main__":
    faulthandler.dump_traceback_later(_WATCHDOG_SECONDS, exit=True)
    try:
        _exercise_concurrent_context()
    finally:
        faulthandler.cancel_dump_traceback_later()
