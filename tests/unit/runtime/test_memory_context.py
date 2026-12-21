import gc
import json
import mmap
import os
import pathlib
import select
import signal
import struct
import threading
import time
import warnings
import weakref
from dataclasses import replace
from typing import TYPE_CHECKING, cast
from weakref import WeakSet

import numpy as np
import pytest
from typing_extensions import override

import chestnut_runtime
import chestnut_runtime.amd_smu as amd_smu_module
import chestnut_runtime.memory_context as memory_context_module
from chestnut_pci.usb import UsbDeviceInfo, UsbLinkSpeed
from chestnut_pci.usb_session import (
    ASM24_SRAM_DMA_BASE,
    ASM24_SRAM_SIZE,
    Asm24BulkDma,
    Asm24D2hChunk,
    Asm24H2dChunk,
    PcieLinkError,
)
from chestnut_runtime import (
    AMD_QUEUE_VIRTUAL_ADDRESS,
    AMD_SDMA_MIN_TRANSFER_BYTES,
    AMD_SDMA_RING_SIZE,
    AMD_SDMA_VIRTUAL_ADDRESS,
    GC_HW_ID,
    NBIF_HW_ID,
    SDMA0_HW_ID,
    AllocationNotFoundError,
    AmdCustomLaunchSpec,
    AmdDiscovery,
    AmdGfxHealth,
    AmdKernelImage,
    AmdSdmaController,
    AmdSdmaTimeoutError,
    AmdStateSnapshot,
    CompileError,
    IpInstance,
    IpVersion,
    MemoryAccessBoundsError,
    MemoryContext,
    MemoryContextClosedError,
    MemoryContextFlushError,
    MemoryContextForkedError,
    MemoryContextLiveAllocationsError,
    MemoryContextPoisonedError,
    PciBarInfo,
    Vmid0State,
    VmLevel,
    page_index,
)
from chestnut_runtime.amd_compiler import KernelCodeProperties
from chestnut_runtime.amd_custom import AMD_CUSTOM_MAX_IMAGE_BYTES
from chestnut_runtime.amd_generic import AmdGenericOperation, AmdGenericSpec
from chestnut_runtime.amd_page_tables import PAGE_TABLE_SIZE
from chestnut_runtime.amd_persistent_vector import AMD_PERSISTENT_VECTOR_RING_SIZE
from chestnut_runtime.amd_queue import AmdQueueTimeoutError
from chestnut_runtime.amd_vector import AmdElementwiseDType
from chestnut_runtime.memory import OutOfMemoryError
from chestnut_runtime.memory_context import (
    StreamCaptureError,
    StreamGraphIndexError,
    StreamTimeoutError,
    StreamVerifyError,
)
from chestnut_runtime.stream_graph import StreamGraph, StreamGraphState
from chestnut_runtime.stream_options import DEFAULT_STREAM_OPTIONS, StreamOptions
from chestnut_runtime.stream_stats import SyncReason
from chestnut_runtime.stream_trace import LaunchRecord, StreamFaultSnapshot
from tests.fakes.memory_context import FakeMemoryContext

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path

    from chestnut_pci.usb_session import PciTransport, ReadableBuffer, WritableBuffer
    from chestnut_runtime.amd_gemv import AmdGemvSpec
    from chestnut_runtime.amd_matmul import AmdWmmaMatmulSpec
    from chestnut_runtime.amd_rows_matmul import AmdRowsMatmulSpec


from tests.unit.pci.fabric_sim import (
    AER_CAP,
    AMD_BRIDGES,
    AMD_ENDPOINT,
    PCIE_CAP,
    amd_five_hop_fabric,
    put,
)
from tests.unit.runtime import StubPciTransport

_ROOT = 0x1000
_VRAM_SIZE = 128 << 20
_LARGE_PAGE_SIZE = 1 << 21
_PHYSICAL_ADDRESS_MASK = 0x0000FFFFFFFFF000
_FRAGMENT_MASK = 0x1F << 7


class _SparseBarSession(StubPciTransport):
    def __init__(self) -> None:
        self.values: dict[int, int] = {}
        self.closed = False

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        assert address % 4 == 0
        assert size % 4 == 0
        return b"".join(
            self.values.get(offset, 0).to_bytes(4, "little")
            for offset in range(address, address + size, 4)
        )

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        raw = self._to_bytes(data)
        assert address % 4 == 0
        assert len(raw) % 4 == 0
        for offset in range(0, len(raw), 4):
            self.values[address + offset] = int.from_bytes(raw[offset : offset + 4], "little")

    @override
    def close(self) -> None:
        self.closed = True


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


def _context(
    monkeypatch: pytest.MonkeyPatch,
    session: _SparseBarSession,
    flushes: list[str],
    *,
    fail_flush: bool = False,
) -> MemoryContext:
    def fake_read_state(*_args: object, **_kwargs: object) -> Vmid0State:
        return _state()

    def fake_flush(*_args: object, **_kwargs: object) -> None:
        flushes.append("mm")
        if fail_flush:
            msg = "injected MM flush failure"
            raise RuntimeError(msg)

    monkeypatch.setattr(memory_context_module, "read_vmid0_state", fake_read_state)
    monkeypatch.setattr(memory_context_module, "flush_mm_tlb", fake_flush)
    bars = (PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),)
    return MemoryContext(session, _discovery(), bars=bars)


def _read_entry(session: _SparseBarSession, table: int, index: int) -> int:
    return int.from_bytes(session.pcie_mem_read(table + index * 8, 8), "little")


def _leaf(session: _SparseBarSession, virtual_address: int, target: VmLevel) -> int:
    table = _ROOT
    levels = (VmLevel.ROOT, VmLevel.PDB1, VmLevel.PDB0, VmLevel.PTB)
    for level in levels:
        value = _read_entry(session, table, page_index(virtual_address, level))
        if level is target:
            return value
        assert value & 1
        table = value & _PHYSICAL_ADDRESS_MASK
    msg = f"Did not reach {target!r}"
    raise AssertionError(msg)


def test_small_allocation_read_write_free_and_successful_va_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    flushes: list[str] = []
    context = _context(monkeypatch, session, flushes)
    payload = bytes(index % 251 for index in range(5000))

    va = context.allocate(len(payload))

    assert va % PAGE_TABLE_SIZE == 0
    small_leaf = _leaf(session, va, VmLevel.PTB)
    second_leaf = _leaf(session, va + PAGE_TABLE_SIZE, VmLevel.PTB)
    assert small_leaf & _FRAGMENT_MASK == 0
    assert second_leaf & _FRAGMENT_MASK == 0
    assert small_leaf & _PHYSICAL_ADDRESS_MASK != second_leaf & _PHYSICAL_ADDRESS_MASK
    assert context.read_va(va, 0) == b""
    context.write_va(va, payload)
    assert context.read_va(va, len(payload)) == payload
    context.write_va(va, b"")
    mapped_flushes = list(flushes)
    context.free(va)

    assert _leaf(session, va, VmLevel.PTB) == small_leaf
    assert flushes == mapped_flushes
    with pytest.raises(AllocationNotFoundError):
        context.read_va(va, 1)
    context.empty_cache()
    assert _read_entry(session, _ROOT, page_index(va, VmLevel.ROOT)) == 0
    assert flushes == [*mapped_flushes, "mm"]
    reused_va = context.allocate(PAGE_TABLE_SIZE)
    assert reused_va == va
    context.free(reused_va)
    context.close()
    assert session.closed


def test_freed_allocation_is_reused_by_same_mapped_size_without_remapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    flushes: list[str] = []
    context = _context(monkeypatch, session, flushes)
    va = context.allocate(PAGE_TABLE_SIZE + 1)
    leaf = _leaf(session, va, VmLevel.PTB)
    context.free(va)
    mapped_flushes = list(flushes)

    reused = context.allocate(2 * PAGE_TABLE_SIZE)
    assert reused == va
    assert _leaf(session, va, VmLevel.PTB) == leaf
    assert flushes == mapped_flushes
    with pytest.raises(MemoryAccessBoundsError):
        context.read_va(reused, 2 * PAGE_TABLE_SIZE + 1)
    fresh = context.allocate(PAGE_TABLE_SIZE)
    assert fresh != va
    context.free(reused)
    context.free(fresh)
    context.close()
    assert _read_entry(session, _ROOT, page_index(va, VmLevel.ROOT)) == 0
    assert session.closed


def test_out_of_memory_releases_cache_and_retries_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    va = context.allocate(PAGE_TABLE_SIZE)
    context.free(va)
    real_alloc = context._physical_allocator.alloc
    calls: list[int] = []

    def alloc_after_release(size: int, *, align: int) -> int:
        # Page-table pages come from the same allocator; count only the data requests.
        if size == 3 * PAGE_TABLE_SIZE:
            calls.append(size)
            if len(calls) == 1:
                raise OutOfMemoryError(size, align)
        return real_alloc(size, align=align)

    monkeypatch.setattr(context._physical_allocator, "alloc", alloc_after_release)
    larger = context.allocate(3 * PAGE_TABLE_SIZE)

    assert calls == [3 * PAGE_TABLE_SIZE, 3 * PAGE_TABLE_SIZE]
    assert context._cached == {}
    context.free(larger)
    context.empty_cache()

    def exhausted(size: int, *, align: int) -> int:
        raise OutOfMemoryError(size, align)

    monkeypatch.setattr(context._physical_allocator, "alloc", exhausted)
    with pytest.raises(OutOfMemoryError):
        context.allocate(PAGE_TABLE_SIZE)
    context.close()


def test_large_allocation_uses_aligned_fragment9_pdb0_leaves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    requested_size = _LARGE_PAGE_SIZE + 1

    va = context.allocate(requested_size)

    assert va % _LARGE_PAGE_SIZE == 0
    for offset in (0, _LARGE_PAGE_SIZE):
        leaf = _leaf(session, va + offset, VmLevel.PDB0)
        assert leaf & _FRAGMENT_MASK == 9 << 7
        assert (leaf & _PHYSICAL_ADDRESS_MASK) % _LARGE_PAGE_SIZE == 0
    context.write_va(va, b"large-page-payload")
    assert context.read_va(va, len(b"large-page-payload")) == b"large-page-payload"
    context.free(va)
    context.close()


def test_transfer_bounds_and_invalid_arguments_are_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    requested_size = 3

    with pytest.raises(ValueError, match="positive"):
        context.allocate(0)
    with pytest.raises(ValueError, match="nonnegative"):
        context.allocate(-1)
    with pytest.raises(TypeError, match="integer"):
        context.allocate(nbytes=True)

    va = context.allocate(requested_size)
    with pytest.raises(MemoryAccessBoundsError) as bounds:
        context.read_va(va, 4)
    assert bounds.value.allocation_size == requested_size
    with pytest.raises(MemoryAccessBoundsError):
        context.write_va(va, b"four")
    with pytest.raises(AllocationNotFoundError):
        context.free(va + PAGE_TABLE_SIZE)
    context.free(va)
    context.close()


def test_close_rejects_live_allocations_then_is_idempotent_after_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    flushes: list[str] = []
    context = _context(monkeypatch, session, flushes)
    va = context.allocate(PAGE_TABLE_SIZE)

    with pytest.raises(MemoryContextLiveAllocationsError) as close_error:
        context.close()
    assert close_error.value.allocation_count == 1
    assert not session.closed

    context.free(va)
    context.close()
    context.close()

    assert session.closed
    assert flushes == ["mm"]
    with pytest.raises(MemoryContextClosedError):
        context.allocate(1)
    with pytest.raises(MemoryContextClosedError):
        context.free(va)
    with pytest.raises(MemoryContextClosedError):
        context.write_va(va, b"x")
    with pytest.raises(MemoryContextClosedError):
        context.read_va(va, 1)


def test_flush_failure_quarantines_all_resources_without_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    flushes: list[str] = []
    context = _context(monkeypatch, session, flushes, fail_flush=True)
    va = context.allocate(PAGE_TABLE_SIZE)
    context.free(va)

    with pytest.raises(MemoryContextFlushError) as flush_error:
        context.empty_cache()

    assert isinstance(flush_error.value.__cause__, RuntimeError)
    with pytest.raises(MemoryContextPoisonedError):
        context.allocate(PAGE_TABLE_SIZE)
    with pytest.raises(MemoryContextPoisonedError):
        context.free(va)
    with pytest.raises(MemoryContextPoisonedError):
        context.write_va(va, b"x")
    with pytest.raises(MemoryContextPoisonedError):
        context.read_va(va, 1)
    context.close()
    context.close()
    assert flushes == ["mm"]
    assert session.closed


def test_poisoned_close_abandons_session_without_unsafe_unmap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [], fail_flush=True)
    va = context.allocate(PAGE_TABLE_SIZE)
    context.free(va)

    with pytest.raises(MemoryContextFlushError):
        context.empty_cache()
    context.close()

    assert session.closed
    context.close()
    with pytest.raises(MemoryContextClosedError):
        context.free(va)


def test_interior_allocation_access_preserves_offsets_and_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    va = context.allocate(12)
    context.write_va(va, bytes(range(12)))

    context.write_va(va + 3, b"\xff")

    assert context.read_va(va + 2, 3) == b"\x02\xff\x04"
    with pytest.raises(MemoryAccessBoundsError) as bounds:
        context.read_va(va + 11, 2)
    assert bounds.value.allocation_size == 1
    with pytest.raises(AllocationNotFoundError):
        context.read_va(va + 12, 1)
    context.free(va)
    context.close()


def test_dispatch_failure_passes_owned_resources_and_poisons_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    va = context.allocate(16)
    observed: dict[str, object] = {}

    def fail_dispatch(*_args: object, **kwargs: object) -> None:
        observed.update(kwargs)
        msg = "injected deactivation failure"
        raise RuntimeError(msg)

    monkeypatch.setattr(context, "_vector_controller", lambda: None)
    monkeypatch.setattr(memory_context_module, "run_amd_elementwise", fail_dispatch)
    with pytest.raises(RuntimeError, match="deactivation"):
        context.run_amd_elementwise(
            memory_context_module.AmdElementwiseOperation.RELU,
            va + 4,
            None,
            va + 4,
            3,
        )

    assert observed["allocator"] is context._physical_allocator
    assert observed["carve_out"] is context._carve_out
    with pytest.raises(MemoryContextPoisonedError):
        context.allocate(4)
    with pytest.raises(MemoryContextPoisonedError):
        context.run_amd_elementwise(
            memory_context_module.AmdElementwiseOperation.RELU,
            va,
            None,
            va,
            1,
        )
    context.close()
    assert session.closed


@pytest.mark.parametrize(
    "error",
    [
        CompileError("kernel compilation", detail="injected compiler failure"),
        ValueError("injected argument validation failure"),
    ],
    ids=["compiler", "argument"],
)
def test_argument_and_compilation_failures_leave_context_usable(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    va = context.allocate(16)

    def fail_before_execution(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(context, "_vector_controller", lambda: None)
    monkeypatch.setattr(memory_context_module, "run_amd_elementwise", fail_before_execution)
    with pytest.raises(type(error), match="injected"):
        context.run_amd_elementwise(
            memory_context_module.AmdElementwiseOperation.RELU,
            va,
            None,
            va,
            4,
        )

    context.write_va(va, b"live")
    assert context.read_va(va, 4) == b"live"
    context.free(va)
    context.close()
    assert session.closed


def test_random_dispatch_validates_output_and_preserves_generator_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    va = context.allocate(4 * 65)
    spec = memory_context_module.AmdRandomSpec(seed=42, offset=9)
    observed: dict[str, object] = {}

    def record_dispatch(*args: object, **kwargs: object) -> None:
        observed["args"] = args
        observed.update(kwargs)

    monkeypatch.setattr(context, "_vector_controller", lambda: None)
    monkeypatch.setattr(memory_context_module, "run_amd_elementwise", record_dispatch)
    context.run_amd_random(
        memory_context_module.AmdElementwiseOperation.RANDOM_UNIFORM, va, 65, spec
    )

    assert observed["args"] == (
        context._session,
        context._discovery,
        memory_context_module.AmdElementwiseOperation.RANDOM_UNIFORM,
        va,
        None,
        va,
        65,
    )
    assert observed["allocator"] is context._physical_allocator
    assert observed["carve_out"] is context._carve_out
    assert observed["random_spec"] == spec
    with pytest.raises(ValueError, match="does not support"):
        context.run_amd_random(memory_context_module.AmdElementwiseOperation.ADD, va, 65, spec)
    with pytest.raises(TypeError, match="AmdRandomSpec"):
        context.run_amd_random(
            memory_context_module.AmdElementwiseOperation.RANDOM_UNIFORM,
            va,
            65,
            cast("memory_context_module.AmdRandomSpec", cast("object", (42, 9))),
        )
    with pytest.raises(MemoryAccessBoundsError):
        context.run_amd_random(
            memory_context_module.AmdElementwiseOperation.RANDOM_UNIFORM, va, 66, spec
        )
    context.free(va)
    context.close()


def test_random_dispatch_failure_poisons_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    va = context.allocate(4)
    spec = memory_context_module.AmdRandomSpec(seed=42, offset=0)

    def fail_dispatch(*_args: object, **_kwargs: object) -> None:
        msg = "injected random dispatch failure"
        raise RuntimeError(msg)

    monkeypatch.setattr(context, "_vector_controller", lambda: None)
    monkeypatch.setattr(memory_context_module, "run_amd_elementwise", fail_dispatch)
    with pytest.raises(RuntimeError, match="random dispatch failure"):
        context.run_amd_random(
            memory_context_module.AmdElementwiseOperation.RANDOM_NORMAL, va, 1, spec
        )
    with pytest.raises(MemoryContextPoisonedError):
        context.run_amd_random(
            memory_context_module.AmdElementwiseOperation.RANDOM_NORMAL, va, 1, spec
        )
    context.close()


@pytest.mark.parametrize("fail_queue_close", [False, True], ids=["clean", "close-error"])
def test_close_stops_queue_before_usb_and_preserves_close_errors(
    monkeypatch: pytest.MonkeyPatch, *, fail_queue_close: bool
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    events: list[str] = []

    class _FakeQueue:
        def close(self, *, timeout: float) -> None:
            assert timeout == context._timeout
            events.append("queue")
            if fail_queue_close:
                msg = "injected queue close failure"
                raise RuntimeError(msg)

    session_close = session.close

    def close_session() -> None:
        events.append("session")
        session_close()

    context._persistent_vector = cast(
        "memory_context_module.AmdPersistentVectorController", _FakeQueue()
    )
    monkeypatch.setattr(session, "close", close_session)
    if fail_queue_close:
        with pytest.raises(memory_context_module.MemoryContextCloseError) as close_error:
            context.close()
        assert len(close_error.value.errors) == 1
    else:
        context.close()
    context.close()

    assert events == ["queue", "session"]
    assert session.closed


def test_atexit_releases_live_allocations_before_closing_queue_and_usb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    events: list[str] = []

    class _FakeQueue:
        def mark_mappings_changed(self) -> None:
            events.append("mark")

        def synchronize(self, *, timeout: float) -> None:
            assert timeout == context._timeout
            events.append("sync")

        def close(self, *, timeout: float) -> None:
            assert timeout == context._timeout
            events.append("queue")

    context._persistent_vector = cast(
        "memory_context_module.AmdPersistentVectorController", _FakeQueue()
    )
    va = context.allocate(4)
    context.allocate(_LARGE_PAGE_SIZE)
    events.clear()
    monkeypatch.setattr(memory_context_module, "_live_contexts", WeakSet([context]))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        memory_context_module._close_live_contexts()

    assert context._closed
    assert session.closed
    assert events[-1] == "queue"
    assert "sync" in events
    root_index = page_index(va, VmLevel.ROOT)
    assert _read_entry(session, _ROOT, root_index) == 0


def test_atexit_closes_poisoned_context_without_unmapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    va = context.allocate(4)
    context._poisoned = True
    monkeypatch.setattr(memory_context_module, "_live_contexts", WeakSet([context]))
    root_index = page_index(va, VmLevel.ROOT)
    root_entry = _read_entry(session, _ROOT, root_index)

    memory_context_module._close_live_contexts()

    assert context._closed
    assert session.closed
    assert _read_entry(session, _ROOT, root_index) == root_entry != 0


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_forked_child_never_closes_or_uses_parent_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    monkeypatch.setattr(memory_context_module, "_live_contexts", WeakSet([context]))
    read_fd, write_fd = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # fork with threads (xdist)
        pid = os.fork()
    if pid == 0:  # pragma: no cover - runs in the child
        os.close(read_fd)
        report: list[str] = []
        try:
            context.allocate(4)
        except MemoryContextForkedError as error:
            report.append(type(error).__name__)
        try:
            context.close()
        except MemoryContextForkedError as error:
            report.append(type(error).__name__)
        memory_context_module._close_live_contexts()
        report.append(f"session_closed={session.closed}")
        os.write(write_fd, ",".join(report).encode())
        os._exit(0)
    os.close(write_fd)
    with os.fdopen(read_fd, "rb") as reader:
        child_report = reader.read().decode()
    os.waitpid(pid, 0)

    assert child_report == (
        "MemoryContextForkedError,MemoryContextForkedError,session_closed=False"
    )
    assert not context._closed
    context.close()
    assert session.closed


def test_value_error_after_device_side_effects_poisons_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    va = context.allocate(16)

    class _QuarantiningQueue:
        quarantined = False

        def synchronize(self, *, timeout: float) -> None:
            pass

        def close(self, *, timeout: float) -> None:
            pass

    queue = _QuarantiningQueue()

    def fail_after_submit(*_args: object, **_kwargs: object) -> None:
        queue.quarantined = True
        msg = "injected post-submission value failure"
        raise ValueError(msg)

    context._persistent_vector = cast("memory_context_module.AmdPersistentVectorController", queue)
    monkeypatch.setattr(context, "_vector_controller", lambda: queue)
    monkeypatch.setattr(memory_context_module, "run_amd_elementwise", fail_after_submit)
    with pytest.raises(ValueError, match="post-submission"):
        context.run_amd_elementwise(
            memory_context_module.AmdElementwiseOperation.RELU, va, None, va, 4
        )
    with pytest.raises(MemoryContextPoisonedError):
        context.allocate(4)
    context.close()


def test_sync_reasons_are_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHESTNUT_STREAM_ASYNC_SUBMIT", "0")
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    va = context.allocate(PAGE_TABLE_SIZE)
    context.reset_stream_counters()

    context.read_va(va, 4)
    context.write_va(va, bytes(4))
    context.synchronize()
    context.free(va)
    context.empty_cache()

    counters = context.stream_counters()
    assert counters.sync_waits == {
        SyncReason.HOST_READ: 1,
        SyncReason.HOST_WRITE: 1,
        SyncReason.EXPLICIT: 1,
        SyncReason.FREE: 1,
        SyncReason.MAPPING_CHANGE: 1,
    }
    assert all(seconds >= 0 for seconds in counters.sync_seconds.values())
    context.close()


def test_alloc_cache_hit_and_miss_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    va = context.allocate(PAGE_TABLE_SIZE)
    context.free(va)
    reused = context.allocate(PAGE_TABLE_SIZE)
    other = context.allocate(PAGE_TABLE_SIZE)

    counters = context.stream_counters()
    assert (counters.alloc_cache_misses, counters.alloc_cache_hits) == (2, 1)
    assert counters.usb_writes > 0
    context.free(reused)
    context.free(other)
    context.close()


def test_context_takes_effective_stream_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHESTNUT_STREAM_BATCH_DISPATCHES", "8")
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    assert context.stream_options == replace(DEFAULT_STREAM_OPTIONS, batch_dispatches=8)
    context.close()

    explicit = StreamOptions(async_submit=True, synchronous=True)
    bars = (PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),)
    context = MemoryContext(_SparseBarSession(), _discovery(), bars=bars, stream_options=explicit)
    assert context.stream_options == explicit.effective()
    context.close()


class _MappingRecorder:
    def __init__(self) -> None:
        self.marks = 0

    def mark_mappings_changed(self) -> None:
        self.marks += 1

    def synchronize(self, *, timeout: float) -> None:
        del timeout

    def close(self, *, timeout: float) -> None:
        del timeout


def test_mapping_changes_mark_the_queue_for_one_tlb_flush(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    recorder = _MappingRecorder()
    context._persistent_vector = cast(
        "memory_context_module.AmdPersistentVectorController", recorder
    )

    va = context.allocate(PAGE_TABLE_SIZE)
    assert recorder.marks == 1
    context.free(va)
    va = context.allocate(PAGE_TABLE_SIZE)
    assert recorder.marks == 1
    context.free(va)
    context.empty_cache()
    assert recorder.marks == 2
    context.close()


def _async_free_context(monkeypatch: pytest.MonkeyPatch) -> MemoryContext:
    monkeypatch.setenv("CHESTNUT_STREAM_ASYNC_FREE", "1")
    return _context(monkeypatch, _SparseBarSession(), [])


def test_async_free_and_allocate_do_not_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    context = _async_free_context(monkeypatch)
    assert context.stream_options.async_free
    va = context.allocate(PAGE_TABLE_SIZE)
    context.free(va)
    reused = context.allocate(PAGE_TABLE_SIZE)
    fresh = context.allocate(2 * PAGE_TABLE_SIZE)
    context.free(reused)
    context.free(fresh)

    waits = context.stream_counters().sync_waits
    assert SyncReason.FREE not in waits
    assert SyncReason.ALLOCATE not in waits
    context.close()


def test_write_va_into_reused_buffer_waits_for_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    context = _async_free_context(monkeypatch)
    va = context.allocate(PAGE_TABLE_SIZE)
    context.free(va)
    reused = context.allocate(PAGE_TABLE_SIZE)
    context.reset_stream_counters()
    context.write_va(reused, bytes(4))
    assert context.stream_counters().sync_waits == {SyncReason.HOST_WRITE: 1}
    context.free(reused)
    context.close()


def test_gc_free_during_a_sync_is_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    context = _async_free_context(monkeypatch)
    va = context.allocate(PAGE_TABLE_SIZE)
    freed: list[int] = []

    class _GcDuringSync(_MappingRecorder):
        @override
        def synchronize(self, *, timeout: float) -> None:
            del timeout
            if not freed:
                freed.append(va)
                context.free(va)

    context._persistent_vector = cast(
        "memory_context_module.AmdPersistentVectorController", _GcDuringSync()
    )
    context.synchronize()
    assert freed == [va]
    assert context.allocate(PAGE_TABLE_SIZE) == va
    context._persistent_vector = None
    context.free(va)
    context.close()


def test_close_with_cached_buffers_waits_then_unmaps_then_closes_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHESTNUT_STREAM_ASYNC_FREE", "1")
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    events: list[str] = []

    class _OrderRecorder(_MappingRecorder):
        @override
        def synchronize(self, *, timeout: float) -> None:
            del timeout
            events.append("sync")

        @override
        def mark_mappings_changed(self) -> None:
            events.append("unmap")

        @override
        def close(self, *, timeout: float) -> None:
            del timeout
            events.append("queue")

    va = context.allocate(PAGE_TABLE_SIZE)
    context._persistent_vector = cast(
        "memory_context_module.AmdPersistentVectorController", _OrderRecorder()
    )
    context.free(va)
    context.close()

    assert events == ["sync", "unmap", "queue"]
    assert session.closed


def test_timeout_report_names_pending_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    context = _context(monkeypatch, _SparseBarSession(), [])
    pending = LaunchRecord(6, "aten.mul.Tensor", "MUL", (4,), 1, 0)

    class _StuckQueue(_MappingRecorder):
        @override
        def synchronize(self, *, timeout: float) -> None:
            del timeout
            msg = "PM4 dispatch completion not observed"
            raise AmdQueueTimeoutError(msg)

        def fault_snapshot(self) -> StreamFaultSnapshot:
            return StreamFaultSnapshot(5, pending, 100, 140)

    class _State:
        cp_status = 0x80000000
        gc_protection_fault_status = 0x10

    monkeypatch.setattr(memory_context_module, "read_amd_state", lambda *_a, **_k: _State())
    context._persistent_vector = cast(
        "memory_context_module.AmdPersistentVectorController", _StuckQueue()
    )

    with pytest.raises(StreamTimeoutError) as raised:
        context.synchronize()

    report = raised.value.report
    assert report.snapshot.pending_launch == pending
    assert report.snapshot.last_completed_value == 5
    assert (report.cp_status, report.gc_fault_status) == (0x80000000, 0x10)
    assert "aten.mul.Tensor" in str(raised.value)
    with pytest.raises(MemoryContextPoisonedError):
        context.allocate(PAGE_TABLE_SIZE)
    context.close()


class _GenericStub(_MappingRecorder):
    def __init__(self, context: MemoryContext, session: _SparseBarSession) -> None:
        super().__init__()
        self.context = context
        self.session = session
        self.calls = 0
        self.stale_call = 0
        self.specs: list[AmdGenericSpec] = []

    def execute_generic(self, kernel: object, spec: AmdGenericSpec, **_kwargs: object) -> None:
        del kernel
        self.calls += 1
        self.specs.append(spec)
        allocation, offset = self.context._access(spec.output.va, 4)
        value = 7 if self.calls == self.stale_call else 9
        self.session.pcie_mem_write(
            allocation.physical_address + offset, value.to_bytes(4, "little") * 4
        )


def _verify_context(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MemoryContext, _GenericStub]:
    monkeypatch.setenv("CHESTNUT_STREAM_VERIFY", "1")
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    monkeypatch.setattr(memory_context_module, "generic_kernel", lambda _signature: object())
    stub = _GenericStub(context, session)
    context._persistent_vector = cast("memory_context_module.AmdPersistentVectorController", stub)
    return context, stub


def test_verify_mode_detects_injected_stale_output(monkeypatch: pytest.MonkeyPatch) -> None:
    context, stub = _verify_context(monkeypatch)
    source, output = context.allocate(16), context.allocate(16)
    fp32 = AmdElementwiseDType.FP32
    stub.stale_call = 2  # the stream run; the snapshot copy and the re-run are correct
    with pytest.raises(StreamVerifyError, match="ADD") as raised:
        context.run_amd_generic(
            AmdGenericOperation.ADD, (4,), (output, fp32, (1,)), ((source, fp32, (1,)), None)
        )
    assert raised.value.first_mismatch_index == 0
    copy, run, rerun = stub.specs
    assert copy.operation is AmdGenericOperation.COPY  # in-stream snapshot of the output
    # A BOOL byte copy would normalize bytes to 0/1; the snapshot keeps the output dtype.
    assert copy.output.dtype is fp32
    assert copy.sizes == (4,)
    assert (run.output.va, rerun.output.va) == (output, copy.output.va)
    assert context.stream_counters().sync_waits.get(SyncReason.HOST_READ, 0) == 2
    context._persistent_vector = None
    for va in (source, output):
        context.free(va)
    context.close()


def test_verify_skips_aliasing_dispatch_and_counts_it(monkeypatch: pytest.MonkeyPatch) -> None:
    context, stub = _verify_context(monkeypatch)
    buffer = context.allocate(16)
    fp32 = AmdElementwiseDType.FP32
    context.run_amd_generic(
        AmdGenericOperation.ADD, (4,), (buffer, fp32, (1,)), ((buffer, fp32, (1,)), None)
    )
    assert stub.calls == 1
    counters = context.stream_counters()
    assert (counters.verify_skipped, counters.verify_checked) == (1, 0)
    context._persistent_vector = None
    context.free(buffer)
    context.close()


class _WmmaStub(_GenericStub):
    def __init__(self, context: MemoryContext, session: _SparseBarSession) -> None:
        super().__init__(context, session)
        self.wmma_specs: list[AmdWmmaMatmulSpec] = []

    def execute_wmma_matmul(
        self, kernel: object, spec: "AmdWmmaMatmulSpec", **_kwargs: object
    ) -> None:
        del kernel
        self.calls += 1
        self.wmma_specs.append(spec)
        allocation, offset = self.context._access(spec.c.va, 4)
        value = 7 if self.calls == self.stale_call else 9
        # The generic stub's snapshot "copy" also writes this pattern over all 16 bytes.
        self.session.pcie_mem_write(
            allocation.physical_address + offset, value.to_bytes(4, "little") * 4
        )


def _wmma_context(
    monkeypatch: pytest.MonkeyPatch, *, verify: bool
) -> tuple[MemoryContext, _WmmaStub]:
    if verify:
        monkeypatch.setenv("CHESTNUT_STREAM_VERIFY", "1")
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    monkeypatch.setattr(memory_context_module, "generic_kernel", lambda _signature: object())
    monkeypatch.setattr(memory_context_module, "wmma_matmul_kernel", lambda *_a, **_k: object())
    stub = _WmmaStub(context, session)
    context._persistent_vector = cast("memory_context_module.AmdPersistentVectorController", stub)
    return context, stub


def _matmul(context: MemoryContext, a: int, b: int, c: int, m: int = 2) -> None:
    context.run_amd_wmma_matmul(
        AmdElementwiseDType.BF16, (1, m, 4, 4), (a, (0, 4, 1)), (b, (0, 4, 1)), (c, (4 * m, 4, 1))
    )


def test_wmma_matmul_checks_every_span_before_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    context, stub = _wmma_context(monkeypatch, verify=False)
    a, b, c = context.allocate(16), context.allocate(32), context.allocate(16)
    with pytest.raises(MemoryAccessBoundsError):
        _matmul(context, a, b, c, m=4)  # a is 2x4 BF16 = 16 bytes; m=4 reads 32
    assert stub.calls == 0
    _matmul(context, a, b, c)
    (spec,) = stub.wmma_specs
    assert (spec.batch, spec.m, spec.n, spec.k) == (1, 2, 4, 4)
    assert (spec.a.va, spec.b.va, spec.c.va) == (a, b, c)
    context._persistent_vector = None
    _finish(context, a, b, c)


def test_wmma_verify_mode_reruns_into_a_snapshot_and_flags_stale_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, stub = _wmma_context(monkeypatch, verify=True)
    a, b, c = context.allocate(16), context.allocate(32), context.allocate(16)
    _matmul(context, a, b, c)
    (copy,) = stub.specs
    run, rerun = stub.wmma_specs
    assert copy.operation is AmdGenericOperation.COPY
    assert copy.output.dtype is AmdElementwiseDType.BF16
    assert (run.c.va, rerun.c.va) == (c, copy.output.va)
    assert replace(rerun, c=run.c) == run
    assert context.stream_counters().verify_checked == 1

    stub.stale_call = stub.calls + 2  # the stream run of the next matmul writes stale bytes
    with pytest.raises(StreamVerifyError, match="WMMA_MATMUL") as raised:
        _matmul(context, a, b, c)
    assert raised.value.first_mismatch_index == 0
    context._persistent_vector = None
    _finish(context, a, b, c)


class _GemvStub(_GenericStub):
    def __init__(self, context: MemoryContext, session: _SparseBarSession) -> None:
        super().__init__(context, session)
        self.gemv_specs: list[AmdGemvSpec] = []

    def execute_gemv(self, kernel: object, spec: "AmdGemvSpec", **_kwargs: object) -> None:
        del kernel
        self.calls += 1
        self.gemv_specs.append(spec)
        allocation, offset = self.context._access(spec.y_va, 4)
        value = 7 if self.calls == self.stale_call else 9
        # The generic stub's snapshot "copy" also writes this pattern over all 16 bytes.
        self.session.pcie_mem_write(
            allocation.physical_address + offset, value.to_bytes(4, "little") * 4
        )


def _gemv_context(
    monkeypatch: pytest.MonkeyPatch, *, verify: bool
) -> tuple[MemoryContext, _GemvStub]:
    if verify:
        monkeypatch.setenv("CHESTNUT_STREAM_VERIFY", "1")
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    monkeypatch.setattr(memory_context_module, "generic_kernel", lambda _signature: object())
    monkeypatch.setattr(memory_context_module, "gemv_kernel", lambda *_a, **_k: object())
    stub = _GemvStub(context, session)
    context._persistent_vector = cast("memory_context_module.AmdPersistentVectorController", stub)
    return context, stub


def test_gemv_checks_every_span_before_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    context, stub = _gemv_context(monkeypatch, verify=False)
    w, x, y = context.allocate(64), context.allocate(16), context.allocate(16)
    with pytest.raises(MemoryAccessBoundsError):
        context.run_amd_gemv(AmdElementwiseDType.BF16, (8, 8), w, x, y)  # w holds 4 rows
    with pytest.raises(MemoryAccessBoundsError):
        context.run_amd_gemv(AmdElementwiseDType.BF16, (4, 16), w, x, y)  # x holds 8 values
    assert stub.calls == 0
    context.run_amd_gemv(AmdElementwiseDType.BF16, (4, 8), w, x, y)
    (spec,) = stub.gemv_specs
    assert (spec.n, spec.k, spec.w_va, spec.x_va, spec.y_va) == (4, 8, w, x, y)
    context._persistent_vector = None
    _finish(context, w, x, y)


def test_gemv_verify_mode_reruns_into_a_snapshot_and_flags_stale_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, stub = _gemv_context(monkeypatch, verify=True)
    w, x, y = context.allocate(64), context.allocate(16), context.allocate(16)
    context.run_amd_gemv(
        AmdElementwiseDType.BF16, (4, 8), w, x, y, out_dtype=AmdElementwiseDType.FP32
    )
    (copy,) = stub.specs
    run, rerun = stub.gemv_specs
    assert copy.operation is AmdGenericOperation.COPY
    assert copy.output.dtype is AmdElementwiseDType.FP32
    assert (run.y_va, rerun.y_va) == (y, copy.output.va)
    assert replace(rerun, y_va=run.y_va) == run
    assert context.stream_counters().verify_checked == 1

    stub.stale_call = stub.calls + 2  # the stream run of the next product writes stale bytes
    with pytest.raises(StreamVerifyError, match="GEMV") as raised:
        context.run_amd_gemv(AmdElementwiseDType.BF16, (4, 8), w, x, y)
    assert raised.value.first_mismatch_index == 0
    context._persistent_vector = None
    _finish(context, w, x, y)


class _RowsMatmulStub(_GenericStub):
    def __init__(self, context: MemoryContext, session: _SparseBarSession) -> None:
        super().__init__(context, session)
        self.rows_specs: list[AmdRowsMatmulSpec] = []

    def execute_rows_matmul(
        self, kernel: object, spec: "AmdRowsMatmulSpec", **_kwargs: object
    ) -> None:
        del kernel
        self.calls += 1
        self.rows_specs.append(spec)
        allocation, offset = self.context._access(spec.y_va, 4)
        value = 7 if self.calls == self.stale_call else 9
        # The generic stub's snapshot "copy" also writes this pattern over all 16 bytes.
        self.session.pcie_mem_write(
            allocation.physical_address + offset, value.to_bytes(4, "little") * 4
        )


def _rows_matmul_context(
    monkeypatch: pytest.MonkeyPatch, *, verify: bool
) -> tuple[MemoryContext, _RowsMatmulStub]:
    if verify:
        monkeypatch.setenv("CHESTNUT_STREAM_VERIFY", "1")
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    monkeypatch.setattr(memory_context_module, "generic_kernel", lambda _signature: object())
    monkeypatch.setattr(memory_context_module, "rows_matmul_kernel", lambda *_a, **_k: object())
    stub = _RowsMatmulStub(context, session)
    context._persistent_vector = cast("memory_context_module.AmdPersistentVectorController", stub)
    return context, stub


def test_rows_matmul_checks_every_span_before_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    context, stub = _rows_matmul_context(monkeypatch, verify=False)
    x, w, y = context.allocate(32), context.allocate(64), context.allocate(16)
    bf16 = AmdElementwiseDType.BF16
    with pytest.raises(MemoryAccessBoundsError):
        context.run_amd_rows_matmul(bf16, (4, 2, 8), x, w, y)  # x holds 2 rows
    with pytest.raises(MemoryAccessBoundsError):
        context.run_amd_rows_matmul(bf16, (2, 8, 4), x, w, y)  # w holds 8 rows, y 4 rows of 2
    with pytest.raises(MemoryAccessBoundsError):
        context.run_amd_rows_matmul(bf16, (2, 5, 8), x, w, y)  # w holds 4 rows
    assert stub.calls == 0
    context.run_amd_rows_matmul(bf16, (2, 4, 8), x, w, y)
    (spec,) = stub.rows_specs
    assert (spec.m, spec.n, spec.k, spec.x_va, spec.w_va, spec.y_va) == (2, 4, 8, x, w, y)
    context._persistent_vector = None
    _finish(context, x, w, y)


def test_rows_matmul_verify_mode_reruns_into_a_snapshot_and_flags_stale_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, stub = _rows_matmul_context(monkeypatch, verify=True)
    x, w, y = context.allocate(32), context.allocate(64), context.allocate(32)
    bf16 = AmdElementwiseDType.BF16
    context.run_amd_rows_matmul(bf16, (2, 4, 8), x, w, y, out_dtype=AmdElementwiseDType.FP32)
    (copy,) = stub.specs
    run, rerun = stub.rows_specs
    assert copy.operation is AmdGenericOperation.COPY
    assert copy.output.dtype is AmdElementwiseDType.FP32
    assert (run.y_va, rerun.y_va) == (y, copy.output.va)
    assert replace(rerun, y_va=run.y_va) == run
    assert context.stream_counters().verify_checked == 1

    stub.stale_call = stub.calls + 2  # the stream run of the next product writes stale bytes
    with pytest.raises(StreamVerifyError, match="ROWS_MATMUL") as raised:
        context.run_amd_rows_matmul(bf16, (2, 4, 8), x, w, y)
    assert raised.value.first_mismatch_index == 0
    context._persistent_vector = None
    _finish(context, x, w, y)


def test_free_during_empty_cache_keeps_the_new_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    context = _async_free_context(monkeypatch)
    first, second = context.allocate(PAGE_TABLE_SIZE), context.allocate(PAGE_TABLE_SIZE)
    context.free(first)
    manager = context._manager
    original = manager.unmap_many

    def unmap_then_gc_free(addresses: "Iterable[int]") -> object:
        result = original(addresses)
        context.free(second)
        return result

    monkeypatch.setattr(manager, "unmap_many", unmap_then_gc_free)
    context.empty_cache()
    monkeypatch.setattr(manager, "unmap_many", original)

    cached = context._cached
    assert [a.virtual_address for bucket in cached.values() for a in bucket] == [second]
    context.empty_cache()
    assert context._cached == {}
    context.close()


class _GraphRecorder(_GenericStub):
    def __init__(self, context: MemoryContext, session: _SparseBarSession) -> None:
        super().__init__(context, session)
        self.capture: StreamGraph | None = None
        self.replays: list[StreamGraph] = []
        self.aborted: list[StreamGraph] = []
        self.token = 0
        self.completed = 0
        self.syncs = 0
        self.before_upload: Callable[[], None] | None = None

    def begin_capture(self, graph: StreamGraph) -> None:
        self.capture = graph

    def abort_capture(self, graph: StreamGraph) -> None:
        if self.capture is graph:
            self.capture = None
        self.aborted.append(graph)

    def end_capture(self, graph: StreamGraph, allocate: "Callable[[int], tuple[int, int]]") -> None:
        self.capture = None
        self.syncs_at_upload = self.syncs
        if self.before_upload is not None:
            self.before_upload()
        for _ in range(3):
            allocate(PAGE_TABLE_SIZE)
        graph.command_words = (0,)

    def replay(self, graph: StreamGraph) -> None:
        self.replays.append(graph)
        self.token += 1

    def query(self) -> bool:
        return True

    def record_event(self) -> int:
        return self.token

    def completed_value(self) -> int:
        return self.completed

    def event_wait(self, token: int, *, timeout: float) -> None:
        del timeout
        self.completed = max(self.completed, token)

    def _validate_event_token(self, token: int) -> None:
        del token

    @override
    def synchronize(self, *, timeout: float) -> None:
        del timeout
        self.syncs += 1
        self.completed = self.token


def _graph_context(
    monkeypatch: pytest.MonkeyPatch, **options: object
) -> tuple[MemoryContext, _GraphRecorder]:
    session = _SparseBarSession()
    monkeypatch.setattr(memory_context_module, "read_vmid0_state", lambda *_a, **_k: _state())
    monkeypatch.setattr(memory_context_module, "flush_mm_tlb", lambda *_a, **_k: None)
    monkeypatch.setattr(memory_context_module, "generic_kernel", lambda _signature: object())
    bars = (PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),)
    stream_options = replace(DEFAULT_STREAM_OPTIONS, **options)
    context = MemoryContext(session, _discovery(), bars=bars, stream_options=stream_options)
    recorder = _GraphRecorder(context, session)
    context._persistent_vector = cast(
        "memory_context_module.AmdPersistentVectorController", recorder
    )
    return context, recorder


def _add(context: MemoryContext, output: int, source: int) -> None:
    fp32 = AmdElementwiseDType.FP32
    context.run_amd_generic(
        AmdGenericOperation.ADD, (4,), (output, fp32, (1,)), ((source, fp32, (1,)), None)
    )


def _finish(context: MemoryContext, *vas: int) -> None:
    for va in vas:
        context.free(va)
    context.close()


@pytest.mark.parametrize(
    "call",
    [
        "synchronize",
        "read",
        "write",
        "query",
        "record_event",
        "event_wait",
        "empty_cache",
        "random",
        "read_telemetry",
        "clear_aer_errors",
    ],
)
def test_capture_refuses_calls_it_cannot_replay(monkeypatch: pytest.MonkeyPatch, call: str) -> None:
    context, _recorder = _graph_context(monkeypatch)
    buffer = context.allocate(16)
    graph = context.graph_capture_begin()
    assert context.is_capturing()
    actions = {
        "synchronize": context.synchronize,
        "read": lambda: context.read_va(buffer, 4),
        "write": lambda: context.write_va(buffer, bytes(4)),
        "query": context.query,
        "record_event": context.record_event,
        "event_wait": lambda: context.event_wait(0),
        "empty_cache": context.empty_cache,
        "read_telemetry": context.read_telemetry,
        "clear_aer_errors": context.clear_aer_errors,
        "random": lambda: context.run_amd_random(
            memory_context_module.AmdElementwiseOperation.RANDOM_UNIFORM,
            buffer,
            4,
            memory_context_module.AmdRandomSpec(1, 0),
        ),
    }
    with pytest.raises(StreamCaptureError, match="while capturing"):
        actions[call]()
    assert graph.state is StreamGraphState.INVALID
    with pytest.raises(StreamCaptureError, match="invalidated"):
        context.graph_capture_end(graph)
    assert not context.is_capturing()
    second = context.graph_capture_begin()
    context.graph_capture_end(second)
    assert second.state is StreamGraphState.READY
    context.graph_reset(second)
    _finish(context, buffer)


def test_frees_during_capture_are_held_by_the_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    context, _recorder = _graph_context(monkeypatch)
    before = context.allocate(PAGE_TABLE_SIZE)
    graph = context.graph_capture_begin()
    during = context.allocate(PAGE_TABLE_SIZE)
    context.free(during)
    context.free(before)
    context.graph_capture_end(graph)
    fresh = context.allocate(PAGE_TABLE_SIZE)
    assert fresh not in {before, during}
    context.graph_reset(graph)
    # Reset returns the held blocks, and the graph's own buffers, to the reuse cache.
    reused = [context.allocate(PAGE_TABLE_SIZE) for _ in range(5)]
    assert {before, during} <= set(reused)
    _finish(context, fresh, *reused)


def test_allocations_during_capture_reuse_the_graphs_own_frees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, _recorder = _graph_context(monkeypatch)
    graph = context.graph_capture_begin()
    first = context.allocate(PAGE_TABLE_SIZE)
    context.free(first)
    second = context.allocate(PAGE_TABLE_SIZE)
    assert second == first
    context.graph_capture_end(graph)
    context.graph_reset(graph)
    _finish(context, second)


def test_referenced_allocation_freed_after_capture_stays_reserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, _recorder = _graph_context(monkeypatch)
    source, output = context.allocate(16), context.allocate(16)
    graph = context.graph_capture_begin()
    _add(context, output, source)
    context.graph_capture_end(graph)
    assert {source, output} <= graph.referenced
    context.free(source)
    replacement = context.allocate(16)
    assert replacement != source
    context.graph_reset(graph)
    _finish(context, output, replacement)


def test_replay_reaches_the_controller_and_reset_or_close_blocks_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, recorder = _graph_context(monkeypatch)
    graph = context.graph_capture_begin()
    context.graph_capture_end(graph)
    context.graph_replay(graph)
    assert recorder.replays == [graph]
    context.graph_reset(graph)
    with pytest.raises(StreamCaptureError, match="reset"):
        context.graph_replay(graph)
    kept = context.graph_capture_begin()
    context.graph_capture_end(kept)
    context.close()  # releases the graph's own allocations, so no live-allocation error
    assert kept.state is StreamGraphState.RESET


def test_shared_pools_nested_capture_and_verify_mode_are_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, _recorder = _graph_context(monkeypatch)
    with pytest.raises(NotImplementedError, match="shared graph pools"):
        context.graph_capture_begin(5, 0)
    graph = context.graph_capture_begin()
    with pytest.raises(StreamCaptureError, match="already"):
        context.graph_capture_begin()
    context.graph_capture_end(graph)
    context.graph_reset(graph)
    context.close()
    verify, _ = _graph_context(monkeypatch, verify=True)
    with pytest.raises(StreamCaptureError, match="verify"):
        verify.graph_capture_begin()
    verify.close()


def test_error_word_raises_index_error_at_the_next_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    context, recorder = _graph_context(monkeypatch)
    graph = context.graph_capture_begin()
    word = context.allocate(8)
    owner = object()
    context.set_capture_error_word(word, owner)
    context.graph_capture_end(graph)
    assert graph.error_word_owner is owner
    context.graph_replay(graph)
    context.synchronize()
    allocation, offset = context._access(word, 8)
    recorder.session.pcie_mem_write(allocation.physical_address + offset, (1).to_bytes(8, "little"))
    context.graph_replay(graph)
    with pytest.raises(IndexError, match="out of range"):
        context.synchronize()
    assert isinstance(StreamGraphIndexError("x"), IndexError)
    context.graph_reset(graph)
    _finish(context, word)


def test_debug_dump_describes_the_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: "Path"
) -> None:
    context, _recorder = _graph_context(monkeypatch)
    source, output = context.allocate(16), context.allocate(16)
    graph = context.graph_capture_begin()
    _add(context, output, source)
    context.graph_capture_end(graph)
    path = tmp_path / "graph.json"
    with pytest.raises(StreamCaptureError, match="debug mode"):
        context.graph_debug_dump(graph, str(path))
    context.graph_enable_debug_mode(graph)
    context.graph_debug_dump(graph, str(path))
    report = json.loads(path.read_text())
    assert report["graph_id"] == graph.graph_id
    assert report["referenced_allocations"] == 2
    assert set(report) >= {"launches", "image_bytes", "kernarg_bytes", "command_bytes", "held"}
    context.graph_reset(graph)
    _finish(context, source, output)


def test_capture_never_reuses_memory_another_graph_addresses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, _recorder = _graph_context(monkeypatch)
    source, output = context.allocate(16), context.allocate(16)
    first = context.graph_capture_begin()
    _add(context, output, source)
    context.graph_capture_end(first)
    second = context.graph_capture_begin()
    context.free(source)
    replacement = context.allocate(16)
    assert replacement != source
    context.graph_capture_end(second)
    for graph in (first, second):
        context.graph_reset(graph)
    _finish(context, output, replacement)


def test_reset_of_one_graph_keeps_blocks_another_graph_addresses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, _recorder = _graph_context(monkeypatch)
    shared, output = context.allocate(16), context.allocate(16)
    graphs = []
    for _ in range(2):
        graph = context.graph_capture_begin()
        _add(context, output, shared)
        context.graph_capture_end(graph)
        graphs.append(graph)
    context.free(shared)
    held = context._graph_held
    first = next(
        graph for graph in graphs if any(b.virtual_address == shared for b in held.get(graph, ()))
    )
    context.graph_reset(first)
    probe = context.allocate(16)
    assert probe != shared, "a block the other graph addresses was reused"
    context.free(probe)
    for graph in graphs:
        context.graph_reset(graph)
    reused = {context.allocate(16) for _ in range(6)}
    assert shared in reused
    _finish(context, output, *reused)


def test_free_while_a_capture_is_finishing_stays_with_the_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, recorder = _graph_context(monkeypatch)
    graph = context.graph_capture_begin()
    intermediate = context.allocate(PAGE_TABLE_SIZE)
    recorder.before_upload = lambda: context.free(intermediate)
    context.graph_capture_end(graph)
    assert intermediate not in graph.owned
    context.graph_reset(graph)
    context.close()


def test_graph_upload_waits_for_queued_work(monkeypatch: pytest.MonkeyPatch) -> None:
    context, recorder = _graph_context(monkeypatch)
    graph = context.graph_capture_begin()
    context.graph_capture_end(graph)
    assert recorder.syncs_at_upload >= 1
    context.graph_reset(graph)
    context.close()


def test_event_wait_checks_only_replays_that_finished(monkeypatch: pytest.MonkeyPatch) -> None:
    context, recorder = _graph_context(monkeypatch)
    graph = context.graph_capture_begin()
    word = context.allocate(8)
    context.set_capture_error_word(word, object())
    context.graph_capture_end(graph)
    token = context.record_event()
    context.graph_replay(graph)
    allocation, offset = context._access(word, 8)
    recorder.session.pcie_mem_write(allocation.physical_address + offset, (1).to_bytes(8, "little"))
    context.event_wait(token)  # the replay has not finished; its word is not yet final
    with pytest.raises(IndexError, match="out of range"):
        context.synchronize()
    context.graph_reset(graph)
    _finish(context, word)


def test_every_graph_error_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    context, recorder = _graph_context(monkeypatch)
    words, graphs = [], []
    for _ in range(2):
        graph = context.graph_capture_begin()
        word = context.allocate(8)
        context.set_capture_error_word(word, object())
        context.graph_capture_end(graph)
        words.append(word)
        graphs.append(graph)
    for graph, word in zip(graphs, words, strict=True):
        context.graph_replay(graph)
        allocation, offset = context._access(word, 8)
        recorder.session.pcie_mem_write(
            allocation.physical_address + offset, (1).to_bytes(8, "little")
        )
    with pytest.raises(IndexError) as raised:
        context.synchronize()
    assert all(
        f"graph {graph.graph_id}" in str(raised.value) or str(graph.graph_id) in str(raised.value)
        for graph in graphs
    )
    for graph in graphs:
        context.graph_reset(graph)
    _finish(context, *words)


def test_out_of_memory_while_finishing_a_capture_keeps_the_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, _recorder = _graph_context(monkeypatch)
    graph = context.graph_capture_begin()

    def exhausted(*_args: object, **_kwargs: object) -> int:
        raise OutOfMemoryError(PAGE_TABLE_SIZE, PAGE_TABLE_SIZE)

    with monkeypatch.context() as patch:
        patch.setattr(context, "_map_new", exhausted)
        with pytest.raises(OutOfMemoryError):
            context.graph_capture_end(graph)
    buffer = context.allocate(16)
    _finish(context, buffer)


_BAR5_BASE = 0x1_0000_0000
_BAR5_SIZE = 0x400_0000
_OPEN_GC_BASE0 = 0x0003_0000
_OPEN_GC_BASE1 = 0x0004_0000
_OPEN_MMHUB_BASE0 = 0x0005_0000
_OPEN_MP0_BASE0 = 0x0006_0000
_MP1_BASE1 = 0x0007_0000
_OPEN_SCRATCH_REG5_ADDR = _BAR5_BASE + (_OPEN_GC_BASE1 + 8261) * 4
_OPEN_SCRATCH_REG6_ADDR = _BAR5_BASE + (_OPEN_GC_BASE1 + 8262) * 4
_OPEN_SCRATCH_REG7_ADDR = _BAR5_BASE + (_OPEN_GC_BASE1 + 8263) * 4
_AM_BOOT_VERSION = 0xA000_000D


class _FakeOpenEndpoint:
    """What ``MemoryContext.open`` keeps from an enumerated endpoint: BARs, path, link health."""

    def __init__(
        self,
        bars: tuple[PciBarInfo, ...],
        *,
        link_health: object | None = None,
        link_error: Exception | None = None,
        slot_link_health: object | None = None,
    ) -> None:
        from chestnut_pci.pci import PciBdf  # noqa: PLC0415

        self.bars = bars
        self.bridge_bdfs = (PciBdf(0, 0, 0), PciBdf(1, 0, 0), PciBdf(2, 0, 0), PciBdf(3, 0, 0))
        self.bdf = PciBdf(4, 0, 0)
        self._link_health = link_health
        self._link_error = link_error
        self._slot_link_health = slot_link_health

    def read_link_health(self) -> object:
        if self._link_error is not None:
            raise self._link_error
        return self._link_health

    def read_slot_link_health(self) -> object:
        return self._slot_link_health


def _fake_open_usb_device() -> UsbDeviceInfo:
    return UsbDeviceInfo(0xADD1, 0x0001, 1, 2, "Chestnut Fake", serial_number="fake0001")


def _open_discovery() -> AmdDiscovery:
    from chestnut_runtime import MMHUB_HW_ID, MP0_HW_ID, MP1_HW_ID  # noqa: PLC0415

    mp_version = IpVersion(14, 0, 2)
    return replace(
        _discovery(),
        instances=(
            IpInstance(0, GC_HW_ID, 0, IpVersion(12, 0, 0), (_OPEN_GC_BASE0, _OPEN_GC_BASE1)),
            IpInstance(0, MMHUB_HW_ID, 0, IpVersion(4, 1, 0), (_OPEN_MMHUB_BASE0,)),
            IpInstance(0, MP0_HW_ID, 0, mp_version, (_OPEN_MP0_BASE0,)),
            IpInstance(0, MP1_HW_ID, 0, mp_version, (0x1_0000, _MP1_BASE1)),
        ),
    )


def _open_with_fakes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
    session: _SparseBarSession,
    pins: list[str],
    *,
    high_performance: bool = True,
) -> MemoryContext:
    from chestnut_runtime.amd_smu import AmdSmuClock, AmdSmuClockFrequency  # noqa: PLC0415

    monkeypatch.setenv("CHESTNUT_LOCK_DIR", str(tmp_path / "locks"))
    bars = (
        PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),
    )
    session.values.setdefault(_OPEN_SCRATCH_REG7_ADDR, _AM_BOOT_VERSION)
    endpoint = _FakeOpenEndpoint(bars)

    def fake_pin(*_args: object, **_kwargs: object) -> tuple[AmdSmuClockFrequency, ...]:
        pins.append("pin")
        return (AmdSmuClockFrequency(AmdSmuClock.GFXCLK, 3500),)

    def fake_restore(*_args: object, **_kwargs: object) -> None:
        pins.append("restore")

    monkeypatch.setattr(
        memory_context_module, "discover_usb_devices", lambda: (_fake_open_usb_device(),)
    )
    monkeypatch.setattr(memory_context_module, "open_usb_session", lambda _device: session)
    monkeypatch.setattr(memory_context_module, "open_pci_endpoint", lambda _session, **_k: endpoint)
    monkeypatch.setattr(memory_context_module, "discover_amd", lambda *_a, **_k: _open_discovery())
    monkeypatch.setattr(memory_context_module, "read_vmid0_state", lambda *_a, **_k: _state())
    monkeypatch.setattr(memory_context_module, "flush_mm_tlb", lambda *_a, **_k: None)
    monkeypatch.setattr(memory_context_module, "set_amd_high_performance", fake_pin)
    monkeypatch.setattr(memory_context_module, "restore_amd_default_clocks", fake_restore)
    return MemoryContext.open(high_performance=high_performance)


def test_open_pins_clocks_once_by_default_and_records_them(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    pins: list[str] = []
    context = _open_with_fakes(monkeypatch, tmp_path, _SparseBarSession(), pins)
    assert pins == ["pin"]
    assert [(f.clock.value, f.megahertz) for f in context.clock_frequencies] == [("gfxclk", 3500)]
    context.close()
    assert pins == ["pin", "restore"]


def test_open_without_high_performance_does_not_call_the_smu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    pins: list[str] = []
    context = _open_with_fakes(
        monkeypatch, tmp_path, _SparseBarSession(), pins, high_performance=False
    )
    assert pins == []
    assert context.clock_frequencies == ()
    context.close()
    assert pins == []


def test_open_raises_smu_error_and_closes_the_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    from chestnut_runtime import LockState, inspect_device_lock  # noqa: PLC0415
    from chestnut_runtime.amd_smu import AmdSmuError  # noqa: PLC0415

    session = _SparseBarSession()
    _open_with_fakes(monkeypatch, tmp_path, session, [], high_performance=False).close()
    assert inspect_device_lock(_fake_open_usb_device()).state is LockState.FREE
    session.closed = False

    def failing_pin(*_args: object, **_kwargs: object) -> None:
        msg = "injected SMU failure"
        raise AmdSmuError(msg)

    monkeypatch.setattr(memory_context_module, "set_amd_high_performance", failing_pin)
    with pytest.raises(AmdSmuError, match="injected SMU failure"):
        MemoryContext.open()
    assert session.closed
    assert inspect_device_lock(_fake_open_usb_device()).state is LockState.DIRTY


_SMU_MESSAGE = _BAR5_BASE + (_MP1_BASE1 + 130) * 4
_SMU_PARAMETER = _BAR5_BASE + (_MP1_BASE1 + 146) * 4
_SMU_RESPONSE = _BAR5_BASE + (_MP1_BASE1 + 154) * 4
_SMU_GET_DPM_FREQUENCY = 0x1F
_SMU_SOFT_MIN = 0x19
_SMU_SOFT_MAX = 0x1A
_SMU_CLOCK_IDS = (2, 3, 1, 0)  # UCLK, FCLK, SOCCLK, GFXCLK, in the order the SMU module uses


def _smu_dpm_levels(clock_id: int) -> tuple[int, int]:
    return (100 + clock_id, 3000 + clock_id)


class _SmuMailboxSession(_SparseBarSession):
    def __init__(self, *, fail: tuple[int, int] | None = None) -> None:
        super().__init__()
        self.messages: list[tuple[int, int]] = []
        self.fail = fail

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        raw = self._to_bytes(data)
        super().pcie_mem_write(address, raw)
        if address != _SMU_MESSAGE:
            return
        message = int.from_bytes(raw, "little")
        parameter = self.values.get(_SMU_PARAMETER, 0)
        self.messages.append((message, parameter))
        if (message, parameter) == self.fail:
            msg = f"injected transfer failure on SMU message 0x{message:02X}"
            raise OSError(msg)
        if message == _SMU_GET_DPM_FREQUENCY:
            levels = _smu_dpm_levels(parameter >> 16)
            index = parameter & 0xFFFF
            self.values[_SMU_PARAMETER] = len(levels) if index == 0xFF else levels[index]
        self.values[_SMU_RESPONSE] = 1


def _smu_discovery() -> AmdDiscovery:
    return _open_discovery()


def _open_with_smu_mailbox(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
    session: _SmuMailboxSession,
    *,
    high_performance: bool = True,
) -> MemoryContext:

    monkeypatch.setenv("CHESTNUT_LOCK_DIR", str(tmp_path / "locks"))
    bars = (
        PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),
    )
    session.values.setdefault(_OPEN_SCRATCH_REG7_ADDR, _AM_BOOT_VERSION)
    endpoint = _FakeOpenEndpoint(bars)
    monkeypatch.setattr(
        memory_context_module, "discover_usb_devices", lambda: (_fake_open_usb_device(),)
    )
    monkeypatch.setattr(memory_context_module, "open_usb_session", lambda _device: session)
    monkeypatch.setattr(memory_context_module, "open_pci_endpoint", lambda _session, **_k: endpoint)
    monkeypatch.setattr(memory_context_module, "discover_amd", lambda *_a, **_k: _smu_discovery())
    monkeypatch.setattr(memory_context_module, "read_vmid0_state", lambda *_a, **_k: _state())
    monkeypatch.setattr(memory_context_module, "flush_mm_tlb", lambda *_a, **_k: None)
    return MemoryContext.open(high_performance=high_performance)


def _smu_pin_messages() -> list[tuple[int, int]]:
    messages = []
    for clock_id in _SMU_CLOCK_IDS:
        highest = (clock_id << 16) | _smu_dpm_levels(clock_id)[-1]
        messages.extend(
            (
                (_SMU_GET_DPM_FREQUENCY, (clock_id << 16) | 0xFF),
                (_SMU_GET_DPM_FREQUENCY, (clock_id << 16) | 1),
                (_SMU_SOFT_MIN, highest),
                (_SMU_SOFT_MAX, highest),
            )
        )
    return messages


def _smu_restore_messages() -> list[tuple[int, int]]:
    messages = []
    for clock_id in _SMU_CLOCK_IDS:
        messages.extend(
            ((_SMU_SOFT_MIN, clock_id << 16), (_SMU_SOFT_MAX, (clock_id << 16) | 0xFFFF))
        )
    return messages


def test_close_restores_the_clocks_that_open_pinned(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    session = _SmuMailboxSession()
    context = _open_with_smu_mailbox(monkeypatch, tmp_path, session)
    assert session.messages == _smu_pin_messages()
    assert [f.megahertz for f in context.clock_frequencies] == [3002, 3003, 3001, 3000]
    context.close()
    assert session.messages == _smu_pin_messages() + _smu_restore_messages()
    assert session.closed
    context.close()
    assert session.messages == _smu_pin_messages() + _smu_restore_messages()


def test_context_manager_exit_on_an_exception_restores_the_clocks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    session = _SmuMailboxSession()

    def fail_inside_with() -> None:
        with _open_with_smu_mailbox(monkeypatch, tmp_path, session):
            msg = "user code"
            raise ValueError(msg)

    with pytest.raises(ValueError, match="user code"):
        fail_inside_with()
    assert session.messages[-len(_smu_restore_messages()) :] == _smu_restore_messages()
    assert session.closed


def test_failed_pin_restores_the_clocks_and_raises_the_pin_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    from chestnut_runtime import LockState, inspect_device_lock  # noqa: PLC0415

    fclk_max = (3 << 16) | _smu_dpm_levels(3)[-1]
    session = _SmuMailboxSession(fail=(_SMU_SOFT_MAX, fclk_max))
    with pytest.raises(OSError, match="SMU message 0x1A"):
        _open_with_smu_mailbox(monkeypatch, tmp_path, session)
    failed_at = session.messages.index((_SMU_SOFT_MAX, fclk_max))
    assert session.messages[: failed_at + 1] == _smu_pin_messages()[: failed_at + 1]
    assert session.messages[failed_at + 1 :] == _smu_restore_messages()
    assert session.closed
    assert inspect_device_lock(_fake_open_usb_device()).state is LockState.DIRTY


def test_open_without_high_performance_sends_no_smu_message(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    session = _SmuMailboxSession()
    context = _open_with_smu_mailbox(monkeypatch, tmp_path, session, high_performance=False)
    context.close()
    assert session.messages == []
    assert session.closed


def test_restore_failure_on_close_is_reported_after_closing_the_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    from chestnut_runtime import MemoryContextCloseError  # noqa: PLC0415
    from chestnut_runtime.amd_smu import AmdSmuError  # noqa: PLC0415

    session = _SmuMailboxSession(fail=(_SMU_SOFT_MIN, 3 << 16))
    context = _open_with_smu_mailbox(monkeypatch, tmp_path, session)
    with pytest.raises(MemoryContextCloseError) as raised:
        context.close()
    assert any(isinstance(error, AmdSmuError) for error in raised.value.errors)
    assert session.messages[len(_smu_pin_messages()) :] == _smu_restore_messages()
    assert session.closed
    context.close()


def _assert_blocks_on_context_lock(
    context: MemoryContext,
    call: "Callable[[], object]",
) -> None:
    lock_held = threading.Event()
    release_lock = threading.Event()
    worker_started = threading.Event()
    worker_done = threading.Event()
    errors: list[BaseException] = []

    def hold() -> None:
        with context._lock:
            lock_held.set()
            release_lock.wait(timeout=5.0)

    def invoke() -> None:
        worker_started.set()
        try:
            call()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            worker_done.set()

    holder = threading.Thread(target=hold)
    worker = threading.Thread(target=invoke)
    holder.start()
    assert lock_held.wait(timeout=5.0)
    worker.start()
    assert worker_started.wait(timeout=5.0)
    assert not worker_done.wait(timeout=0.02)
    release_lock.set()
    holder.join(timeout=5.0)
    worker.join(timeout=5.0)
    assert worker_done.is_set()
    assert errors == []


def test_synchronized_counters_trace_and_capture_state_methods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    flushes: list[str] = []
    context = _context(monkeypatch, session, flushes)

    graph = StreamGraph(1)
    context._capture = graph
    owner = object()

    def refuse_expecting_capture_error() -> None:
        with pytest.raises(StreamCaptureError, match="host_branch"):
            context.refuse_in_capture("host_branch")
        graph.state = StreamGraphState.CAPTURING

    calls: tuple[Callable[[], object], ...] = (
        context.stream_counters,
        context.reset_stream_counters,
        context.stream_trace,
        context.is_capturing,
        context.capture_error_word,
        lambda: context.set_capture_error_word(0x7000_0000_1000, owner),
        lambda: context.graph_enable_debug_mode(graph),
        refuse_expecting_capture_error,
    )
    for call in calls:
        _assert_blocks_on_context_lock(context, call)
    assert context.capture_error_word() is owner
    assert graph.debug is True
    context._capture = None
    context.close()


def test_concurrent_stream_counters_and_transfers_do_not_race(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    flushes: list[str] = []
    context = _context(monkeypatch, session, flushes)
    va = context.allocate(16)
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    def transfer_worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(150):
                context.write_va(va, b"\x01\x02\x03\x04")
                context.read_va(va, 4)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def counter_worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(150):
                _ = context.stream_counters()
                context.reset_stream_counters()
                _ = context.stream_trace()
                _ = context.is_capturing()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=transfer_worker),
        threading.Thread(target=transfer_worker),
        threading.Thread(target=counter_worker),
        threading.Thread(target=counter_worker),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
    assert errors == []

    context.free(va)
    context.close()


def test_write_va_and_read_va_into_buffer_matrix_and_mmap_exception_safety(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    va = context.allocate(128)

    src_2d = np.arange(12, dtype=np.float32).reshape(3, 4)
    context.write_va(va + 1, cast("ReadableBuffer", src_2d))
    dst_2d = np.zeros((3, 4), dtype=np.float32)
    assert context.read_va_into(va + 1, cast("WritableBuffer", dst_2d)) == src_2d.nbytes
    assert np.array_equal(dst_2d, src_2d)

    empty_2d = np.zeros((0, 4), dtype=np.float32)
    context.write_va(va, cast("ReadableBuffer", empty_2d))
    assert context.read_va_into(va, cast("WritableBuffer", empty_2d)) == 0
    assert context.read_va_into(va + 128, bytearray()) == 0

    ba_src = bytearray(range(19))
    context.write_va(va + 3, memoryview(ba_src)[2:15])
    ba_dst = bytearray(20)
    assert context.read_va_into(va + 3, memoryview(ba_dst)[4:17]) == 13
    assert bytes(ba_dst[4:17]) == bytes(ba_src[2:15])

    mmap_file = tmp_path / "payload.bin"
    mmap_bytes = bytes((idx * 37 + 11) % 256 for idx in range(96))
    mmap_file.write_bytes(mmap_bytes)
    with mmap_file.open("rb") as ro_handle:
        ro_mm = mmap.mmap(ro_handle.fileno(), 0, access=mmap.ACCESS_READ)
        context.write_va(va + 2, memoryview(ro_mm)[5:40])
        assert context.read_va(va + 2, 35) == mmap_bytes[5:40]

        small_va = context.allocate(16)
        with pytest.raises(MemoryAccessBoundsError):
            context.write_va(small_va, cast("ReadableBuffer", cast("object", ro_mm)))
        ro_mm.close()
        context.free(small_va)

    rw_file = tmp_path / "out.bin"
    rw_file.write_bytes(b"\x00" * 96)
    with rw_file.open("r+b") as rw_handle:
        rw_mm = mmap.mmap(rw_handle.fileno(), 0, access=mmap.ACCESS_WRITE)
        assert context.read_va_into(va + 2, memoryview(rw_mm)[10:45]) == 35
        assert bytes(rw_mm[10:45]) == mmap_bytes[5:40]

        small_va = context.allocate(16)
        with pytest.raises(MemoryAccessBoundsError):
            context.read_va_into(small_va, cast("WritableBuffer", cast("object", rw_mm)))
        rw_mm.close()
        context.free(small_va)

    context.free(va)
    context.close()


def test_write_va_and_read_va_into_reject_invalid_buffers_before_sync(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    context, _recorder = _graph_context(monkeypatch)
    va = context.allocate(64)
    fortran_2d = np.asfortranarray(np.arange(12, dtype=np.float32).reshape(3, 4))
    strided_mv = memoryview(bytearray(16))[::2]
    obj_arr = np.array([object(), object()], dtype=object)

    mmap_path = tmp_path / "ro.bin"
    mmap_path.write_bytes(b"readonly-mmap-bytes")
    with (
        mmap_path.open("rb") as ro_handle,
        mmap.mmap(ro_handle.fileno(), 0, access=mmap.ACCESS_READ) as ro_mm,
    ):
        graph = context.graph_capture_begin()
        context.reset_stream_counters()

        for bad_write in (123, "text", strided_mv, fortran_2d, obj_arr):
            with pytest.raises(TypeError):
                context.write_va(va, cast("ReadableBuffer", bad_write))

        for bad_read in (
            b"abcd",
            b"",
            memoryview(b"abcd"),
            memoryview(b""),
            ro_mm,
            strided_mv,
            fortran_2d,
            obj_arr,
            123,
        ):
            with pytest.raises(TypeError):
                context.read_va_into(va, cast("WritableBuffer", bad_read))

        assert context.stream_counters().sync_waits == {}
        assert graph.state is StreamGraphState.CAPTURING

        with pytest.raises(StreamCaptureError, match="while capturing"):
            context.read_va_into(va, bytearray(4))
        assert graph.state is StreamGraphState.INVALID
        with pytest.raises(StreamCaptureError, match="invalidated"):
            context.graph_capture_end(graph)

    context.free(va)
    context.close()


def test_read_va_into_enforces_lifecycle_and_bounds_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [], fail_flush=True)
    va = context.allocate(8)
    context.write_va(va, b"abcdefgh")

    with pytest.raises(MemoryAccessBoundsError):
        context.read_va_into(va + 5, bytearray(4))
    with pytest.raises(AllocationNotFoundError):
        context.read_va_into(va + PAGE_TABLE_SIZE, bytearray(4))

    with monkeypatch.context() as patch:
        patch.setattr(context, "_owner_pid", -1)
        with pytest.raises(MemoryContextForkedError):
            context.read_va_into(va, bytearray(4))

    extra = context.allocate(PAGE_TABLE_SIZE)
    context.free(extra)
    with pytest.raises(MemoryContextFlushError):
        context.empty_cache()
    with pytest.raises(MemoryContextPoisonedError):
        context.read_va_into(va, bytearray(4))

    context.close()
    with pytest.raises(MemoryContextClosedError):
        context.read_va_into(va, bytearray(4))


def test_write_va_unaligned_surgical_rmw_reads_only_head_and_tail_dwords(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    alloc_bytes = 16_384
    va = context.allocate(alloc_bytes)
    context.write_va(va, b"\xaa" * alloc_bytes)
    context.reset_stream_counters()

    payload = bytes((idx * 13 + 7) % 256 for idx in range(8_194))
    context.write_va(va + 1, payload)

    counters = context.stream_counters()
    assert counters.usb_reads == 2
    assert counters.usb_bytes_read == 8
    assert counters.usb_writes == 3
    assert counters.usb_bytes_written == 8_196
    assert counters.sync_waits == {SyncReason.HOST_WRITE: 1}

    readback = bytearray(alloc_bytes)
    assert context.read_va_into(va, readback) == alloc_bytes
    assert readback[0] == 0xAA
    assert bytes(readback[1 : 1 + len(payload)]) == payload
    assert bytes(readback[1 + len(payload) :]) == b"\xaa" * (alloc_bytes - 1 - len(payload))

    context.free(va)
    context.close()


_CUSTOM_BAR0_BASE = 0x1_0000_0000
_CUSTOM_BAR2_BASE = 0x2_0000_0000
_CUSTOM_BAR5_BASE = 0x3_0000_0000
_CUSTOM_GC_BASE0 = 0x0003_0000
_CUSTOM_GC_BASE1 = 0x0004_0000
_CUSTOM_NBIF_BASE2 = 0x0008_0000
_CUSTOM_HDP_TARGET = 0x0009_0000
_CUSTOM_ACTIVE_OFFSET = 0x1FAB
_CUSTOM_DEQUEUE_OFFSET = 0x1FC1
_CUSTOM_HDP_REMAP_OFFSET = 301
_CUSTOM_DOORBELL_OFFSET = 24
_CUSTOM_LEAF_BIT = 1 << 63
_CUSTOM_PACKET3_IB = 0x3F
_CUSTOM_RING_DWORDS = AMD_PERSISTENT_VECTOR_RING_SIZE // 4
_CUSTOM_COMPLETION_VA = (
    AMD_QUEUE_VIRTUAL_ADDRESS + AMD_PERSISTENT_VECTOR_RING_SIZE + 2 * PAGE_TABLE_SIZE
)


class _CompletingQueueBarSession(StubPciTransport):
    def __init__(self) -> None:
        self.words: dict[int, int] = {}
        self.doorbell_wptrs: list[int] = []
        self.closed = False
        self.active_address = _CUSTOM_BAR5_BASE + (_CUSTOM_GC_BASE0 + _CUSTOM_ACTIVE_OFFSET) * 4
        self.dequeue_address = _CUSTOM_BAR5_BASE + (_CUSTOM_GC_BASE0 + _CUSTOM_DEQUEUE_OFFSET) * 4
        self.doorbell_address = _CUSTOM_BAR2_BASE + _CUSTOM_DOORBELL_OFFSET
        hdp_remap = _CUSTOM_BAR5_BASE + (_CUSTOM_NBIF_BASE2 + _CUSTOM_HDP_REMAP_OFFSET) * 4
        self.words[hdp_remap] = _CUSTOM_HDP_TARGET

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        assert address % 4 == 0
        assert size % 4 == 0
        return b"".join(
            self.words.get(offset, 0).to_bytes(4, "little")
            for offset in range(address, address + size, 4)
        )

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        raw = self._to_bytes(data)
        assert address % 4 == 0
        assert len(raw) % 4 == 0
        for offset in range(0, len(raw), 4):
            self.words[address + offset] = int.from_bytes(raw[offset : offset + 4], "little")
        if address == self.doorbell_address:
            wptr = int.from_bytes(raw, "little")
            self.doorbell_wptrs.append(wptr)
            self._complete(wptr)
        elif address == self.dequeue_address:
            self.words[self.active_address] = 0

    @override
    def close(self) -> None:
        self.closed = True

    def _translate_va(self, virtual_address: int) -> int:
        table = _ROOT
        for level in (VmLevel.ROOT, VmLevel.PDB1, VmLevel.PDB0, VmLevel.PTB):
            raw = self.pcie_mem_read(
                _CUSTOM_BAR0_BASE + table + page_index(virtual_address, level) * 8, 8
            )
            entry = int.from_bytes(raw, "little")
            assert entry & 1
            phys = entry & _PHYSICAL_ADDRESS_MASK
            if level is VmLevel.PTB or (entry & _CUSTOM_LEAF_BIT):
                mask = _LARGE_PAGE_SIZE - 1 if level is VmLevel.PDB0 else PAGE_TABLE_SIZE - 1
                return phys + (virtual_address & mask)
            table = phys
        msg = f"untranslated VA 0x{virtual_address:X}"
        raise AssertionError(msg)

    def _ring_dword(self, dword_index: int) -> int:
        phys = self._translate_va(
            AMD_QUEUE_VIRTUAL_ADDRESS + (dword_index % _CUSTOM_RING_DWORDS) * 4
        )
        return self.words.get(_CUSTOM_BAR0_BASE + phys, 0)

    def _complete(self, wptr: int) -> None:
        header = self._ring_dword(wptr - 4)
        if ((header >> 8) & 0xFF) == _CUSTOM_PACKET3_IB:
            ib_va = self._ring_dword(wptr - 3) | (self._ring_dword(wptr - 2) << 32)
            ib_dwords = self._ring_dword(wptr - 1) & 0xFFFFF
            comp_va = ib_va + (ib_dwords - 3) * 4
            val = self.words.get(_CUSTOM_BAR0_BASE + self._translate_va(comp_va), 0)
        else:
            val = self._ring_dword(wptr - 3)
        self.words[_CUSTOM_BAR0_BASE + self._translate_va(_CUSTOM_COMPLETION_VA)] = val


def _custom_device_context(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MemoryContext, _CompletingQueueBarSession]:
    session = _CompletingQueueBarSession()
    discovery = replace(
        _discovery(),
        instances=(
            IpInstance(0, GC_HW_ID, 0, IpVersion(12, 0, 0), (_CUSTOM_GC_BASE0, _CUSTOM_GC_BASE1)),
            IpInstance(0, NBIF_HW_ID, 0, IpVersion(6, 3, 1), (0, 0, _CUSTOM_NBIF_BASE2)),
        ),
    )
    amd_state = AmdStateSnapshot(0, 0, 0xA000000D, 0, 0, 0, 0, 0, 0, 0, 1)
    gfx_health = AmdGfxHealth(0, 1 << 31, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    monkeypatch.setattr(memory_context_module, "read_vmid0_state", lambda *_a, **_k: _state())
    monkeypatch.setattr(memory_context_module, "flush_mm_tlb", lambda *_a, **_k: None)
    monkeypatch.setattr(memory_context_module, "read_amd_state", lambda *_a, **_k: amd_state)
    monkeypatch.setattr(memory_context_module, "read_amd_gfx", lambda *_a, **_k: gfx_health)
    monkeypatch.setattr(memory_context_module, "init_gc_hub", lambda *_a, **_k: None)
    monkeypatch.setattr(memory_context_module, "flush_gc_tlb", lambda *_a, **_k: None)
    monkeypatch.setattr(memory_context_module, "read_mc_base", lambda *_a, **_k: 0)
    bars = (
        PciBarInfo(0, _CUSTOM_BAR0_BASE, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(2, _CUSTOM_BAR2_BASE, PAGE_TABLE_SIZE, prefetch=False, is_64bit=False),
        PciBarInfo(5, _CUSTOM_BAR5_BASE, 64 << 20, prefetch=False, is_64bit=False),
    )
    context = MemoryContext(session, discovery, bars=bars, stream_options=DEFAULT_STREAM_OPTIONS)
    return context, session


def _custom_kernel(image_bytes: int = 512, kernarg_bytes: int = 24) -> AmdKernelImage:
    pattern = (b"\x01\x02\x03\x04" * ((image_bytes + 3) // 4))[:image_bytes]
    return AmdKernelImage(
        image=pattern,
        descriptor_offset=0x40,
        entry_point=0x100,
        rsrc1=0x00110022,
        rsrc2=0x00000084,
        rsrc3=0x00550066,
        wave32=True,
        private_segment_size=0,
        group_segment_size=0,
        kernarg_segment_size=kernarg_bytes,
        enable_dispatch_ptr=0,
        enable_private_segment_sgpr=0,
        kernel_code_properties=(
            KernelCodeProperties.ENABLE_WAVEFRONT_SIZE32
            | KernelCodeProperties.ENABLE_SGPR_KERNARG_SEGMENT_PTR
        ),
    )


def test_run_amd_custom_kernel_200kib_megakernel_rejected_eagerly_and_captured_in_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, _session = _custom_device_context(monkeypatch)
    buf_va = context.allocate(1024)
    megakernel = _custom_kernel(image_bytes=200 * 1024, kernarg_bytes=16)
    assert len(megakernel.image) > AMD_CUSTOM_MAX_IMAGE_BYTES
    spec = AmdCustomLaunchSpec(
        kernel=megakernel,
        kernargs=struct.pack("<QQ", buf_va, 256),
        global_threads=256,
        local_threads=256,
        read_spans=((buf_va, 1024),),
        write_spans=((buf_va, 1024),),
        kernel_name="megakernel_200kib",
        sizes=(256,),
    )

    with pytest.raises(ValueError, match=str(AMD_CUSTOM_MAX_IMAGE_BYTES)):
        context.run_amd_custom_kernel(spec)

    graph = context.graph_capture_begin()
    context.run_amd_custom_kernel(spec)
    context.graph_capture_end(graph)
    assert graph.state is StreamGraphState.READY
    assert graph.image_bytes >= 200 * 1024
    context.graph_replay(graph)
    context.synchronize()
    assert context.stream_counters().graph_replays == 1

    context.graph_reset(graph)
    context.free(buf_va)
    context.close()

    fake = FakeMemoryContext()
    fake_va = fake.allocate(1024)
    fake_spec = replace(
        spec,
        kernargs=struct.pack("<QQ", fake_va, 256),
        read_spans=((fake_va, 1024),),
        write_spans=((fake_va, 1024),),
    )
    with pytest.raises(ValueError, match=str(AMD_CUSTOM_MAX_IMAGE_BYTES)):
        fake.run_amd_custom_kernel(fake_spec)
    monkeypatch.setattr(fake, "is_capturing", lambda: True)
    fake.run_amd_custom_kernel(fake_spec)
    assert fake.captured_custom_launches == [fake_spec]


def _capture_two_launch_graph(
    context: MemoryContext,
    buf_va: int,
) -> tuple[StreamGraph, bytes, bytes]:
    kernel0 = _custom_kernel(image_bytes=512, kernarg_bytes=16)
    kernel1 = _custom_kernel(image_bytes=512, kernarg_bytes=24)
    init_args0 = struct.pack("<QQ", buf_va, 0x1111_2222_3333_4444)
    init_args1 = struct.pack("<QQII", buf_va, buf_va + 512, 10, 20)

    graph = context.graph_capture_begin()
    context.run_amd_custom_kernel(
        AmdCustomLaunchSpec(
            kernel=kernel0,
            kernargs=init_args0,
            global_threads=64,
            local_threads=64,
            read_spans=((buf_va, 512),),
            write_spans=((buf_va, 512),),
            kernel_name="step0",
        )
    )
    context.run_amd_custom_kernel(
        AmdCustomLaunchSpec(
            kernel=kernel1,
            kernargs=init_args1,
            global_threads=64,
            local_threads=64,
            read_spans=((buf_va, 512),),
            write_spans=((buf_va + 512, 512),),
            kernel_name="step1",
        )
    )
    context.graph_capture_end(graph)
    return graph, init_args0, init_args1


def test_graph_update_kernargs_drains_stream_and_patches_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, session = _custom_device_context(monkeypatch)
    buf_va = context.allocate(1024)
    graph, init_args0, init_args1 = _capture_two_launch_graph(context, buf_va)
    assert len(graph.kernarg_offsets) == 2

    controller = context._persistent_vector
    assert controller is not None
    real_sync = controller.synchronize
    events: list[str] = []

    def spy_sync(*, timeout: float) -> None:
        slot1_before = context._bar_memory.read(
            session._translate_va(graph.kernarg_virtual + graph.kernarg_offsets[1]),
            24,
        )
        assert slot1_before == init_args1
        events.append("controller_sync")
        real_sync(timeout=timeout)

    monkeypatch.setattr(controller, "synchronize", spy_sync)
    context.graph_replay(graph)
    context.reset_stream_counters()

    patched_step = bytearray(struct.pack("<I", 99))
    context.graph_update_kernargs(graph, 1, patched_step, offset=16)
    monkeypatch.setattr(controller, "synchronize", real_sync)
    assert events == ["controller_sync"]
    assert context.stream_counters().sync_waits == {SyncReason.HOST_WRITE: 1}

    assert context.read_va(graph.kernarg_virtual + graph.kernarg_offsets[0], 16) == init_args0
    expected_args1 = init_args1[:16] + struct.pack("<I", 99) + init_args1[20:]
    assert context.read_va(graph.kernarg_virtual + graph.kernarg_offsets[1], 24) == expected_args1

    context.graph_update_kernargs(graph, 0, memoryview(b"\x7f"), offset=9)
    context.graph_update_kernargs(graph, 0, b"", offset=16)
    assert (
        context.read_va(graph.kernarg_virtual + graph.kernarg_offsets[0], 16)
        == init_args0[:9] + b"\x7f" + init_args0[10:]
    )

    context.graph_reset(graph)
    context.free(buf_va)
    context.close()


def test_graph_update_kernargs_validates_bounds_types_and_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, _session = _custom_device_context(monkeypatch)
    buf_va = context.allocate(1024)
    graph, _init_args0, _init_args1 = _capture_two_launch_graph(context, buf_va)
    context.reset_stream_counters()

    for bad_call in (
        lambda: context.graph_update_kernargs(cast("StreamGraph", object()), 0, b"\x00" * 4),
        lambda: context.graph_update_kernargs(graph, True, b"\x00" * 4),
        lambda: context.graph_update_kernargs(graph, 0, b"\x00" * 4, offset=True),
        lambda: context.graph_update_kernargs(
            graph, 0, cast("ReadableBuffer", memoryview(bytearray(8))[::2])
        ),
    ):
        with pytest.raises(TypeError):
            bad_call()

    for bad_idx in (-1, 2):
        with pytest.raises(IndexError):
            context.graph_update_kernargs(graph, bad_idx, b"\x00" * 4)

    for bad_offset, bad_payload in ((-1, b"\x00" * 4), (13, b"\x00" * 4), (17, b"")):
        with pytest.raises(ValueError, match=r"(offset|exceeds)"):
            context.graph_update_kernargs(graph, 0, bad_payload, offset=bad_offset)

    foreign_graph = StreamGraph(999, state=StreamGraphState.READY)
    with pytest.raises(StreamCaptureError):
        context.graph_update_kernargs(foreign_graph, 0, b"\x00" * 4)
    assert context.stream_counters().sync_waits == {}

    active_capture = context.graph_capture_begin()
    with pytest.raises(StreamCaptureError):
        context.graph_update_kernargs(active_capture, 0, b"\x00" * 4)
    assert active_capture.state is StreamGraphState.CAPTURING
    with pytest.raises(StreamCaptureError, match="while capturing"):
        context.graph_update_kernargs(graph, 0, b"\x00" * 4)
    assert active_capture.state is StreamGraphState.INVALID
    with pytest.raises(StreamCaptureError, match="invalidated"):
        context.graph_capture_end(active_capture)

    with monkeypatch.context() as patch:
        patch.setattr(context, "_owner_pid", -1)
        with pytest.raises(MemoryContextForkedError):
            context.graph_update_kernargs(graph, 0, b"\x00" * 4)

    with monkeypatch.context() as patch:
        patch.setattr(context, "_poisoned", True)
        with pytest.raises(MemoryContextPoisonedError):
            context.graph_update_kernargs(graph, 0, b"\x00" * 4)

    context.graph_reset(graph)
    with pytest.raises(StreamCaptureError):
        context.graph_update_kernargs(graph, 0, b"\x00" * 4)

    context.free(buf_va)
    context.close()
    with pytest.raises(MemoryContextClosedError):
        context.graph_update_kernargs(graph, 0, b"\x00" * 4)


class _Asm24BarSession(_SparseBarSession):
    def __init__(self, *, bar5_base: int = _CUSTOM_BAR5_BASE) -> None:
        super().__init__()
        self._bar5_base = bar5_base
        self.sram = bytearray(ASM24_SRAM_SIZE)
        self.xdata = bytearray(0x10000)
        # Seed NBIF HDP remap register so real AmdSdmaController._reg_io.flush_hdp() succeeds.
        self.values[bar5_base + (_CUSTOM_NBIF_BASE2 + 301) * 4] = 0x3EC4

    @property
    @override
    def sram_dma_base(self) -> int:
        return ASM24_SRAM_DMA_BASE

    @property
    @override
    def sram_size(self) -> int:
        return ASM24_SRAM_SIZE

    @override
    def sram_write(self, data: "ReadableBuffer", *, slot_start: int = 0) -> None:
        raw = self._to_bytes(data)
        off = slot_start * 0x4000
        self.sram[off : off + len(raw)] = raw

    @override
    def sram_read(self, size: int, *, slot_start: int = 0) -> bytes:
        off = slot_start * 0x4000
        return bytes(self.sram[off : off + size])

    def xdata_read(self, address: int, size: int) -> bytes:
        return bytes(self.xdata[address : address + size])

    def xdata_write(self, address: int, data: "ReadableBuffer") -> None:
        raw = self._to_bytes(data)
        self.xdata[address : address + len(raw)] = raw

    def pcie_poke_u32(self, address: int, value: int) -> None:
        self.pcie_mem_write(address, struct.pack("<I", value))

    def sram_stream_write(
        self,
        data: "ReadableBuffer",
        chunks: "Sequence[Asm24H2dChunk]",
        *,
        on_armed: "Callable[[], None]",
        timeout_ms: int = 10000,
    ) -> None:
        del data, chunks, timeout_ms
        on_armed()

    def sram_stream_read_into(
        self,
        buffer: "WritableBuffer",
        chunks: "Sequence[Asm24D2hChunk]",
        *,
        on_armed: "Callable[[], None]",
        release_chunk: "Callable[[int], None]",
        timeout_ms: int = 30000,
    ) -> int:
        del chunks, release_chunk, timeout_ms
        on_armed()
        with memory_context_module._open_byte_view(buffer, writable=True) as view:
            return view.nbytes

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        if self._bar5_base <= address < self._bar5_base + (64 << 20):
            assert size == 4
            return self.values.get(address, 0).to_bytes(4, "little")
        return super().pcie_mem_read(address, size)

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        raw = self._to_bytes(data)
        if _CUSTOM_BAR2_BASE <= address < _CUSTOM_BAR2_BASE + PAGE_TABLE_SIZE:
            return
        if self._bar5_base <= address < self._bar5_base + (64 << 20):
            assert len(raw) == 4
            self.values[address] = int.from_bytes(raw, "little")
            return
        super().pcie_mem_write(address, raw)


class _RecordingSdmaStub:
    def __init__(self, context: MemoryContext) -> None:
        self._context = context
        self.started = False
        self.quarantined = False
        self.closed = False
        self.fail_close: Exception | None = None
        self.fail_copy: Exception | None = None
        self.h2d_calls: list[tuple[int, int, float, bool]] = []
        self.d2h_calls: list[tuple[int, int, float, bool]] = []
        self.hdp_flushes = 0

    def ensure_started(self) -> None:
        if not self.started:
            self.started = True
            self._context._flush_mm_for_sdma()

    def copy_h2d(
        self,
        dst_va: int,
        data: "ReadableBuffer",
        *,
        timeout: float = 10.0,
        flush_bar_writes: bool = False,
    ) -> None:
        self.ensure_started()
        if self.fail_copy is not None:
            self.quarantined = True
            raise self.fail_copy
        raw = bytes(memoryview(data).cast("B"))
        self.h2d_calls.append((dst_va, len(raw), timeout, flush_bar_writes))
        alloc, off = self._context._access(dst_va, len(raw))
        self._context._bar_memory.write(alloc.physical_address + off, raw)

    def copy_d2h_into(
        self,
        src_va: int,
        buffer: "WritableBuffer",
        *,
        timeout: float = 30.0,
        flush_bar_writes: bool = True,
    ) -> int:
        self.ensure_started()
        if self.fail_copy is not None:
            self.quarantined = True
            raise self.fail_copy
        with memory_context_module._open_byte_view(buffer, writable=True) as view:
            nbytes = view.nbytes
            self.d2h_calls.append((src_va, nbytes, timeout, flush_bar_writes))
            alloc, off = self._context._access(src_va, nbytes)
            return self._context._bar_memory.read_into(alloc.physical_address + off, view)

    def flush_hdp(self) -> None:
        self.hdp_flushes += 1

    def close(self) -> None:
        self.closed = True
        if self.fail_close is not None:
            raise self.fail_close


def test_batched_map_pages_allocation_cuts_page_table_usb_round_trips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])

    c0 = context.stream_counters()
    va_small = context.allocate(PAGE_TABLE_SIZE)
    c1 = context.stream_counters()
    assert c1.usb_reads - c0.usb_reads == 1
    assert c1.usb_writes - c0.usb_writes == 7
    assert c1.usb_bytes_written - c0.usb_bytes_written == 12_320

    va_large = context.allocate((1 << 20) + PAGE_TABLE_SIZE)
    c2 = context.stream_counters()
    assert c2.usb_reads - c1.usb_reads == 0
    assert c2.usb_writes - c1.usb_writes == 1
    assert c2.usb_bytes_written - c1.usb_bytes_written == 257 * 8

    # Crossing the 512-entry PTB boundary allocates one new PTB (zero + link) + two leaf runs.
    va_cross = context.allocate((1 << 20) + PAGE_TABLE_SIZE)
    c3 = context.stream_counters()
    assert c3.usb_reads - c2.usb_reads == 0
    assert c3.usb_writes - c2.usb_writes == 4

    context.free(va_cross)
    context.free(va_large)
    context.free(va_small)
    c4 = context.stream_counters()
    context.empty_cache()
    c5 = context.stream_counters()
    assert c5.usb_reads - c4.usb_reads == 0

    # Quarantined manager rollback poisons MemoryContext without returning VA/PA to allocators.
    va_before = len(context._virtual_allocator.blocks)
    pa_before = len(context._physical_allocator.blocks)

    def quarantined_map_pages(*_args: object, **_kwargs: object) -> tuple[object, ...]:
        context._manager._quarantined = True
        msg = "simulated page-table rollback write error"
        raise RuntimeError(msg)

    monkeypatch.setattr(context._manager, "map_pages", quarantined_map_pages)
    with pytest.raises(RuntimeError, match="rollback write error"):
        context.allocate(PAGE_TABLE_SIZE)
    assert context._poisoned
    assert len(context._virtual_allocator.blocks) >= va_before
    assert len(context._physical_allocator.blocks) >= pa_before
    context.close()


def _sdma_test_context(
    monkeypatch: pytest.MonkeyPatch,
    *,
    session: _SparseBarSession | None = None,
    mm_flushes: list[bool] | None = None,
    options: StreamOptions | None = None,
) -> tuple[MemoryContext, _SparseBarSession, AmdDiscovery, tuple[PciBarInfo, ...]]:
    active_session = _Asm24BarSession() if session is None else session
    amd_state = AmdStateSnapshot(0, 0, 0xA000000D, 0, 0, 0, 0, 0, 0, 0, 1)
    gfx_health = AmdGfxHealth(0, 1 << 31, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    discovery = replace(
        _discovery(),
        instances=(
            IpInstance(0, GC_HW_ID, 0, IpVersion(12, 0, 0), (_CUSTOM_GC_BASE0, _CUSTOM_GC_BASE1)),
            IpInstance(0, NBIF_HW_ID, 0, IpVersion(6, 3, 1), (0, 16, _CUSTOM_NBIF_BASE2)),
            IpInstance(0, SDMA0_HW_ID, 0, IpVersion(7, 0, 0), (0x4980, 0x61800)),
        ),
    )

    def record_mm_flush(*_args: object, **kwargs: object) -> None:
        if mm_flushes is not None:
            mm_flushes.append(bool(kwargs.get("require_idle", True)))

    monkeypatch.setattr(memory_context_module, "read_vmid0_state", lambda *_a, **_k: _state())
    monkeypatch.setattr(memory_context_module, "flush_mm_tlb", record_mm_flush)
    monkeypatch.setattr(memory_context_module, "read_amd_state", lambda *_a, **_k: amd_state)
    monkeypatch.setattr(memory_context_module, "read_amd_gfx", lambda *_a, **_k: gfx_health)
    monkeypatch.setattr(memory_context_module, "init_gc_hub", lambda *_a, **_k: None)
    monkeypatch.setattr(memory_context_module, "flush_gc_tlb", lambda *_a, **_k: None)
    monkeypatch.setattr(memory_context_module, "read_mc_base", lambda *_a, **_k: 0)

    bars = (
        PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(2, _CUSTOM_BAR2_BASE, PAGE_TABLE_SIZE, prefetch=False, is_64bit=False),
        PciBarInfo(5, _CUSTOM_BAR5_BASE, 64 << 20, prefetch=False, is_64bit=False),
    )
    active_options = (
        replace(
            DEFAULT_STREAM_OPTIONS,
            sdma_transfers=True,
            in_stream_visibility=False,
            host_flush_requires_idle=False,
        )
        if options is None
        else options
    )
    context = MemoryContext(
        active_session,
        discovery,
        bars=bars,
        timeout=0.5,
        stream_options=active_options,
    )
    return context, active_session, discovery, bars


def test_sdma_threshold_routing_and_mm_tlb_flushes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mm_flushes: list[bool] = []
    context, session, discovery, bars = _sdma_test_context(monkeypatch, mm_flushes=mm_flushes)
    assert isinstance(session, Asm24BulkDma)
    sdma = _RecordingSdmaStub(context)
    context._sdma = cast("AmdSdmaController", sdma)

    va1 = context.allocate(32768)
    small_payload = bytes((i * 7) & 0xFF for i in range(AMD_SDMA_MIN_TRANSFER_BYTES - 1))
    context.write_va(va1, small_payload)
    assert sdma.h2d_calls == []
    assert context.read_va(va1, len(small_payload)) == small_payload
    assert sdma.d2h_calls == []
    assert mm_flushes == []

    exact_16k = bytes((i * 13 + 3) & 0xFF for i in range(AMD_SDMA_MIN_TRANSFER_BYTES))
    context.write_va(va1, exact_16k)
    assert sdma.h2d_calls == [(va1, AMD_SDMA_MIN_TRANSFER_BYTES, 10.0, True)]
    assert mm_flushes == [False]
    assert context.stream_counters().tlb_flushes == 1

    context.write_va(va1 + 1024, exact_16k)
    assert sdma.h2d_calls[-1] == (va1 + 1024, AMD_SDMA_MIN_TRANSFER_BYTES, 10.0, False)
    assert len(mm_flushes) == 1

    va2 = context.allocate(AMD_SDMA_MIN_TRANSFER_BYTES)
    context.write_va(va2, exact_16k)
    assert mm_flushes == [False, False]
    assert context.stream_counters().tlb_flushes == 2

    pio_ctx = MemoryContext(
        _SparseBarSession(),
        discovery,
        bars=bars,
        stream_options=replace(DEFAULT_STREAM_OPTIONS, sdma_transfers=True),
    )
    pio_va = pio_ctx.allocate(AMD_SDMA_MIN_TRANSFER_BYTES)
    pio_ctx.write_va(pio_va, exact_16k)
    assert pio_ctx._sdma is None
    assert pio_ctx.read_va(pio_va, AMD_SDMA_MIN_TRANSFER_BYTES) == exact_16k
    pio_ctx.free(pio_va)
    pio_ctx.close()

    context.free(va2)
    context.free(va1)
    context.close()
    assert sdma.closed


def test_sdma_4way_coherency_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    context, _session, _discovery, _bars = _sdma_test_context(monkeypatch)
    sdma = _RecordingSdmaStub(context)
    context._sdma = cast("AmdSdmaController", sdma)

    va = context.allocate(32768)
    exact_16k = bytes((i * 13 + 3) & 0xFF for i in range(AMD_SDMA_MIN_TRANSFER_BYTES))
    context.write_va(va, exact_16k)

    # Lazy _vector_controller() created AFTER SDMA H2D inherits _sdma_gl2_dirty.
    controller = context._vector_controller()
    assert controller._sdma_gl2_dirty is True
    controller._sdma_gl2_dirty = False
    context.write_va(va, exact_16k)
    assert controller._sdma_gl2_dirty is True

    # Aligned < 16 KiB BAR0 write does not flush HDP prematurely; subsequent BAR0 read does.
    context.write_va(va, b"\xde\xad\xbe\xef")
    assert sdma.hdp_flushes == 0
    assert context.read_va(va, 8) == b"\xde\xad\xbe\xef" + exact_16k[4:8]
    assert sdma.hdp_flushes == 1
    tiny_into = bytearray(4)
    assert context.read_va_into(va, tiny_into) == 4
    assert bytes(tiny_into) == b"\xde\xad\xbe\xef"
    assert sdma.hdp_flushes == 1

    # Unaligned < 16 KiB BAR0 RMW write after SDMA H2D flushes HDP before head/tail RMW.
    context.write_va(va, exact_16k)
    context.write_va(va + 1, b"\xaa\xbb\xcc")
    assert sdma.hdp_flushes == 2
    assert context._bar_write_dirty is True

    # >= 16 KiB D2H read_va and read_va_into pass flush_bar_writes=True once, then False.
    read_back = context.read_va(va, AMD_SDMA_MIN_TRANSFER_BYTES)
    assert read_back == exact_16k[:1] + b"\xaa\xbb\xcc" + exact_16k[4:]
    assert sdma.d2h_calls == [(va, AMD_SDMA_MIN_TRANSFER_BYTES, 30.0, True)]

    out_buf = bytearray(AMD_SDMA_MIN_TRANSFER_BYTES)
    assert context.read_va_into(va, out_buf) == AMD_SDMA_MIN_TRANSFER_BYTES
    assert bytes(out_buf) == read_back
    assert sdma.d2h_calls[-1] == (va, AMD_SDMA_MIN_TRANSFER_BYTES, 30.0, False)

    context._persistent_vector = None
    context.free(va)
    context.close()


def test_sdma_lifecycle_teardown_and_oom_cache_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options = replace(DEFAULT_STREAM_OPTIONS, sdma_transfers=True)
    mm_flushes: list[bool] = []
    context, session, _discovery, _bars = _sdma_test_context(
        monkeypatch,
        mm_flushes=mm_flushes,
        options=options,
    )
    gc_flushes: list[bool] = []
    init_gc_calls = 0

    def count_init_gc(*_args: object, **_kwargs: object) -> None:
        nonlocal init_gc_calls
        init_gc_calls += 1

    def record_gc_flush(*_args: object, **kwargs: object) -> None:
        gc_flushes.append(bool(kwargs.get("require_idle", True)))

    monkeypatch.setattr(memory_context_module, "init_gc_hub", count_init_gc)
    monkeypatch.setattr(memory_context_module, "flush_gc_tlb", record_gc_flush)

    cached_va = context.allocate(AMD_SDMA_RING_SIZE)
    context.free(cached_va)
    live_va = context.allocate(AMD_SDMA_MIN_TRANSFER_BYTES)

    # First SDMA ring alloc raises OOM so _prepare_sdma_transfer() empties cache and retries.
    real_alloc = context._physical_allocator.alloc
    ring_attempts = 0

    def oom_once_on_ring(size: int, *, align: int = PAGE_TABLE_SIZE) -> int:
        nonlocal ring_attempts
        if size == AMD_SDMA_RING_SIZE:
            ring_attempts += 1
            if ring_attempts == 1:
                raise OutOfMemoryError(size, align)
        return real_alloc(size, align=align)

    monkeypatch.setattr(context._physical_allocator, "alloc", oom_once_on_ring)
    sdma = context._prepare_sdma_transfer()
    monkeypatch.setattr(context._physical_allocator, "alloc", real_alloc)

    assert ring_attempts == 2
    assert context._cached == {}
    assert sdma.started
    assert init_gc_calls == 1
    _ = context._vector_controller()
    assert init_gc_calls == 1
    context._persistent_vector = None
    assert len(gc_flushes) >= 1
    sdma_root_idx = page_index(AMD_SDMA_VIRTUAL_ADDRESS, VmLevel.ROOT)
    user_root_idx = page_index(live_va, VmLevel.ROOT)
    assert sdma_root_idx == 163
    assert _read_entry(session, _ROOT, sdma_root_idx) != 0

    context.free(live_va)
    context.empty_cache()
    assert _read_entry(session, _ROOT, user_root_idx) == 0
    assert _read_entry(session, _ROOT, sdma_root_idx) != 0

    context.close()
    assert _read_entry(session, _ROOT, sdma_root_idx) == 0
    assert session.closed


def test_sdma_close_and_transfer_error_quarantine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options = replace(DEFAULT_STREAM_OPTIONS, sdma_transfers=True)
    context2, session2, discovery, bars = _sdma_test_context(monkeypatch, options=options)
    stub2 = _RecordingSdmaStub(context2)
    stub2.fail_close = RuntimeError("injected sdma close error")
    context2._sdma = cast("AmdSdmaController", stub2)
    with pytest.raises(memory_context_module.MemoryContextCloseError):
        context2.close()
    assert session2.closed

    session3 = _Asm24BarSession()
    context3 = MemoryContext(session3, discovery, bars=bars, stream_options=options)
    stub3 = _RecordingSdmaStub(context3)
    stub3.fail_copy = AmdSdmaTimeoutError("injected sdma timeout")
    context3._sdma = cast("AmdSdmaController", stub3)
    va3 = context3.allocate(AMD_SDMA_MIN_TRANSFER_BYTES)
    with pytest.raises(AmdSdmaTimeoutError, match="injected sdma timeout"):
        context3.write_va(va3, b"x" * AMD_SDMA_MIN_TRANSFER_BYTES)
    with pytest.raises(MemoryContextPoisonedError):
        context3.read_va(va3, 4)
    context3.close()
    assert not stub3.closed
    assert session3.closed

    # Compute queue close failure poisons context and skips SDMA soft-reset/unmap teardown.
    class _FailingQueue:
        quarantined = False

        def close(self, *, timeout: float) -> None:
            del timeout
            self.quarantined = True
            msg = "injected hung compute queue teardown timeout"
            raise RuntimeError(msg)

    session4 = _Asm24BarSession()
    context4 = MemoryContext(session4, discovery, bars=bars, stream_options=options)
    stub4 = _RecordingSdmaStub(context4)
    context4._sdma = cast("AmdSdmaController", stub4)
    context4._persistent_vector = cast(
        "memory_context_module.AmdPersistentVectorController",
        _FailingQueue(),
    )
    with pytest.raises(memory_context_module.MemoryContextCloseError):
        context4.close()
    assert context4._poisoned
    assert not stub4.closed
    assert session4.closed


def test_direct_memory_context_with_bars_is_lock_bar5_and_pci_config_free(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    lock_dir = tmp_path / "unused_locks"
    monkeypatch.setenv("CHESTNUT_LOCK_DIR", str(lock_dir))
    session = _SparseBarSession()
    context = _context(monkeypatch, session, [])
    assert context.recovered_on_open is False
    assert context.pci_link_health is None
    assert context.pci_endpoint_link_health is None
    assert context._device_lock is None
    assert context._saved_scratch_reg5 is None

    va = context.allocate(64)
    context.write_va(va, b"direct-bar0-only")
    assert context.read_va(va, 16) == b"direct-bar0-only"
    context.free(va)
    context.close()

    assert not lock_dir.exists()
    assert all(addr < _VRAM_SIZE for addr in session.values)


def test_open_acquires_lock_reads_link_health_stamps_scratch5_and_restores_on_close(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    from chestnut_pci.pci import PciCapabilityError, PciLinkHealth  # noqa: PLC0415
    from chestnut_runtime import (  # noqa: PLC0415
        CHESTNUT_SCRATCH5_MAGIC,
        DeviceBusyError,
        LockState,
        inspect_device_lock,
    )

    lock_dir = tmp_path / "locks"
    device = _fake_open_usb_device()
    bars = (
        PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),
    )
    session = _SparseBarSession()
    session.values[_OPEN_SCRATCH_REG7_ADDR] = _AM_BOOT_VERSION
    session.values[_OPEN_SCRATCH_REG5_ADDR] = 0x0340_0000
    events: list[str] = []
    expected_link = PciLinkHealth(current_speed=4, max_speed=4, current_width=4, max_width=4)
    expected_slot_link = PciLinkHealth(current_speed=3, max_speed=3, current_width=2, max_width=4)

    def fake_open_usb(_dev: object) -> _SparseBarSession:
        status_during_open = inspect_device_lock(device, lock_dir=lock_dir)
        assert status_during_open.state is LockState.IN_USE
        events.append("open_usb_session")
        return session

    orig_close = session.close

    def spy_close() -> None:
        assert session.values[_OPEN_SCRATCH_REG5_ADDR] == 0x0340_0000
        events.append("session.close")
        orig_close()

    monkeypatch.setattr(session, "close", spy_close)
    monkeypatch.setattr(memory_context_module, "open_usb_session", fake_open_usb)
    monkeypatch.setattr(
        memory_context_module,
        "open_pci_endpoint",
        lambda _s, **_k: _FakeOpenEndpoint(
            bars,
            link_health=expected_link,
            slot_link_health=expected_slot_link,
        ),
    )
    monkeypatch.setattr(memory_context_module, "discover_amd", lambda *_a, **_k: _open_discovery())
    monkeypatch.setattr(memory_context_module, "read_vmid0_state", lambda *_a, **_k: _state())
    monkeypatch.setattr(memory_context_module, "flush_mm_tlb", lambda *_a, **_k: None)

    ctx = MemoryContext.open(device, high_performance=False, lock_dir=lock_dir)
    assert events == ["open_usb_session"]
    assert ctx.pci_link_health == expected_slot_link
    assert ctx.pci_endpoint_link_health == expected_link
    assert ctx.recovered_on_open is False
    assert session.values[_OPEN_SCRATCH_REG5_ADDR] == CHESTNUT_SCRATCH5_MAGIC

    active_status = inspect_device_lock(device, lock_dir=lock_dir)
    assert active_status.state is LockState.IN_USE
    assert active_status.owner is not None
    assert active_status.owner.saved_scratch_reg5 == 0x0340_0000

    with pytest.raises(DeviceBusyError):
        MemoryContext.open(device, high_performance=False, lock_dir=lock_dir)
    assert events == ["open_usb_session"]

    ctx.close()
    assert events == ["open_usb_session", "session.close"]
    assert session.values[_OPEN_SCRATCH_REG5_ADDR] == 0x0340_0000
    assert inspect_device_lock(device, lock_dir=lock_dir).state is LockState.FREE

    session2 = _SparseBarSession()
    session2.values[_OPEN_SCRATCH_REG7_ADDR] = _AM_BOOT_VERSION
    monkeypatch.setattr(memory_context_module, "open_usb_session", lambda _dev: session2)
    monkeypatch.setattr(
        memory_context_module,
        "open_pci_endpoint",
        lambda _s, **_k: _FakeOpenEndpoint(bars, link_error=PciCapabilityError("no PCIe cap")),
    )
    with MemoryContext.open(device, high_performance=False, lock_dir=lock_dir) as ctx_no_cap:
        assert ctx_no_cap.pci_link_health is None
        assert ctx_no_cap.pci_endpoint_link_health is None


def test_open_failure_rollback_preserves_or_marks_lock_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    from chestnut_runtime import DeviceLock, LockState, inspect_device_lock  # noqa: PLC0415

    lock_dir = tmp_path / "locks"
    device = _fake_open_usb_device()

    def fail_usb_open(_dev: object) -> _SparseBarSession:
        msg = "usb open failed before hardware touch"
        raise OSError(msg)

    monkeypatch.setattr(memory_context_module, "open_usb_session", fail_usb_open)
    with pytest.raises(OSError, match="usb open failed"):
        MemoryContext.open(device, high_performance=False, lock_dir=lock_dir)
    assert inspect_device_lock(device, lock_dir=lock_dir).state is LockState.FREE

    prior = DeviceLock.acquire(device, lock_dir=lock_dir)
    prior.update_saved_scratch_reg5(0x1122_3344)
    prior.release(clean=False)

    with pytest.raises(OSError, match="usb open failed"):
        MemoryContext.open(device, high_performance=False, lock_dir=lock_dir)
    dirty_status = inspect_device_lock(device, lock_dir=lock_dir)
    assert dirty_status.state is LockState.DIRTY
    assert dirty_status.owner is not None
    assert dirty_status.owner.saved_scratch_reg5 == 0x1122_3344

    clean_reset = DeviceLock.acquire(device, lock_dir=lock_dir)
    clean_reset.release(clean=True)

    session = _SparseBarSession()
    monkeypatch.setattr(memory_context_module, "open_usb_session", lambda _dev: session)

    def fail_endpoint(_s: object, **_k: object) -> _FakeOpenEndpoint:
        msg = "pci bridge walk failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(memory_context_module, "open_pci_endpoint", fail_endpoint)
    with pytest.raises(RuntimeError, match="pci bridge walk failed"):
        MemoryContext.open(device, high_performance=False, lock_dir=lock_dir)
    assert session.closed is True
    # Walking the bridges programs only PCI configuration space, which every open programs
    # afresh, so its failure is no crash for the next open to recover from.
    assert inspect_device_lock(device, lock_dir=lock_dir).state is LockState.FREE


def test_open_with_no_card_in_the_slot_leaves_the_lock_as_it_found_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    from chestnut_runtime import DeviceLock, LockState, inspect_device_lock  # noqa: PLC0415
    from chestnut_runtime.amd_discovery import AmdDiscoveryError  # noqa: PLC0415

    lock_dir = tmp_path / "locks"
    device = _fake_open_usb_device()
    bars = (
        PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),
    )
    session = _SparseBarSession()
    monkeypatch.setattr(memory_context_module, "open_usb_session", lambda _dev: session)

    def link_down(_session: object, **_k: object) -> _FakeOpenEndpoint:
        raise PcieLinkError(0x00)

    monkeypatch.setattr(memory_context_module, "open_pci_endpoint", link_down)
    with pytest.raises(PcieLinkError, match=r"LTSSM=0x00"):
        MemoryContext.open(device, high_performance=False, lock_dir=lock_dir)
    assert session.closed is True
    assert inspect_device_lock(device, lock_dir=lock_dir).state is LockState.FREE

    # Discovery only reads the card, so a card that cannot be identified is no crash either.
    def unreadable(*_args: object, **_kwargs: object) -> object:
        msg = "AMD RCC_CONFIG_MEMSIZE returned invalid value 0xFFFFFFFF"
        raise AmdDiscoveryError(msg)

    monkeypatch.setattr(
        memory_context_module, "open_pci_endpoint", lambda _s, **_k: _FakeOpenEndpoint(bars)
    )
    monkeypatch.setattr(memory_context_module, "discover_amd", unreadable)
    with pytest.raises(AmdDiscoveryError):
        MemoryContext.open(device, high_performance=False, lock_dir=lock_dir)
    assert inspect_device_lock(device, lock_dir=lock_dir).state is LockState.FREE

    # A crash recorded earlier is still owed its recovery, with the value it saved.
    prior = DeviceLock.acquire(device, lock_dir=lock_dir)
    prior.update_saved_scratch_reg5(0x1122_3344)
    prior.release(clean=False)
    monkeypatch.setattr(memory_context_module, "open_pci_endpoint", link_down)
    with pytest.raises(PcieLinkError):
        MemoryContext.open(device, high_performance=False, lock_dir=lock_dir)
    still_dirty = inspect_device_lock(device, lock_dir=lock_dir)
    assert still_dirty.state is LockState.DIRTY
    assert still_dirty.owner is not None
    assert still_dirty.owner.saved_scratch_reg5 == 0x1122_3344


def test_open_that_fails_once_the_gpu_may_have_changed_marks_the_lock_dirty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    from chestnut_runtime import (  # noqa: PLC0415
        CHESTNUT_SCRATCH5_MAGIC,
        DeviceRecoveryError,
        LockState,
        inspect_device_lock,
    )

    lock_dir = tmp_path / "locks"
    device = _fake_open_usb_device()
    bars = (
        PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),
    )
    session = _SparseBarSession()
    session.values[_OPEN_SCRATCH_REG7_ADDR] = _AM_BOOT_VERSION
    session.values[_OPEN_SCRATCH_REG5_ADDR] = CHESTNUT_SCRATCH5_MAGIC
    monkeypatch.setattr(memory_context_module, "open_usb_session", lambda _dev: session)
    monkeypatch.setattr(
        memory_context_module, "open_pci_endpoint", lambda _s, **_k: _FakeOpenEndpoint(bars)
    )
    monkeypatch.setattr(memory_context_module, "discover_amd", lambda *_a, **_k: _open_discovery())
    monkeypatch.setattr(memory_context_module, "read_vmid0_state", lambda *_a, **_k: _state())

    def recovery_fails(*_args: object, **_kwargs: object) -> object:
        msg = "HQD did not deactivate"
        raise DeviceRecoveryError(msg)

    monkeypatch.setattr(memory_context_module, "recover_amd_device", recovery_fails)
    with pytest.raises(DeviceRecoveryError):
        MemoryContext.open(device, high_performance=False, lock_dir=lock_dir)
    assert session.closed is True
    assert inspect_device_lock(device, lock_dir=lock_dir).state is LockState.DIRTY


@pytest.mark.parametrize(
    "trigger",
    ["dirty_lock", "am_dirty", "scratch5_magic", "owned_root_nonzero"],
)
def test_open_auto_recovery_triggers_and_auto_recover_false_rejection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
    trigger: str,
) -> None:
    from chestnut_runtime import (  # noqa: PLC0415
        CHESTNUT_SCRATCH5_MAGIC,
        BootState,
        DeviceLock,
        LockState,
        MemoryContextError,
        RecoveryAction,
        RecoveryReport,
        inspect_device_lock,
    )

    lock_dir = tmp_path / f"locks_{trigger}"
    device = _fake_open_usb_device()
    bars = (
        PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),
    )

    def _seed_dirty_session() -> _SparseBarSession:
        sess = _SparseBarSession()
        sess.values[_OPEN_SCRATCH_REG7_ADDR] = _AM_BOOT_VERSION
        if trigger == "dirty_lock":
            prior = DeviceLock.acquire(device, lock_dir=lock_dir)
            prior.update_saved_scratch_reg5(0x00AA_BBCC)
            prior.release(clean=False)
        elif trigger == "am_dirty":
            sess.values[_OPEN_SCRATCH_REG6_ADDR] = 1
        elif trigger == "scratch5_magic":
            sess.values[_OPEN_SCRATCH_REG5_ADDR] = CHESTNUT_SCRATCH5_MAGIC
        elif trigger == "owned_root_nonzero":
            sess.values[_ROOT + 162 * 8] = 0x1001
        return sess

    monkeypatch.setattr(
        memory_context_module,
        "open_pci_endpoint",
        lambda _s, **_k: _FakeOpenEndpoint(bars),
    )
    monkeypatch.setattr(memory_context_module, "discover_amd", lambda *_a, **_k: _open_discovery())
    monkeypatch.setattr(memory_context_module, "read_vmid0_state", lambda *_a, **_k: _state())
    monkeypatch.setattr(memory_context_module, "flush_mm_tlb", lambda *_a, **_k: None)

    sess_reject = _seed_dirty_session()
    monkeypatch.setattr(memory_context_module, "open_usb_session", lambda _dev: sess_reject)
    with pytest.raises(
        MemoryContextError,
        match=r"recover_device\(\).*chestnut-doctor --recover",
    ):
        MemoryContext.open(
            device,
            high_performance=False,
            auto_recover=False,
            lock_dir=lock_dir,
        )
    assert sess_reject.closed is True
    assert inspect_device_lock(device, lock_dir=lock_dir).state is LockState.DIRTY

    reset = DeviceLock.acquire(device, lock_dir=lock_dir)
    reset.release(clean=True)

    sess_recover = _seed_dirty_session()
    monkeypatch.setattr(memory_context_module, "open_usb_session", lambda _dev: sess_recover)
    recovery_calls: list[tuple[float, int]] = []

    def fake_recover_amd(
        _session: object,
        _discovery: object,
        *,
        bars: object = None,
        timeout: float = 10.0,
        saved_scratch_reg5: int = 0,
    ) -> RecoveryReport:
        del bars
        recovery_calls.append((timeout, saved_scratch_reg5))
        sess_recover.values[_OPEN_SCRATCH_REG6_ADDR] = 0
        sess_recover.values[_ROOT + 162 * 8] = 0
        if sess_recover.values.get(_OPEN_SCRATCH_REG5_ADDR) == CHESTNUT_SCRATCH5_MAGIC:
            sess_recover.values[_OPEN_SCRATCH_REG5_ADDR] = saved_scratch_reg5
        return RecoveryReport(
            recovered=True,
            boot_state_before=BootState.AM_DIRTY,
            boot_state_after=BootState.AM_PARTIAL_BOOT_CANDIDATE,
            actions=(RecoveryAction.FLUSHED_TLBS,),
            cleared_root_indices=(),
            saved_scratch_reg5=saved_scratch_reg5,
        )

    monkeypatch.setattr(memory_context_module, "recover_amd_device", fake_recover_amd)
    expected_saved = 0x00AA_BBCC if trigger == "dirty_lock" else 0
    ctx = MemoryContext.open(
        device,
        timeout=1.5,
        high_performance=False,
        auto_recover=True,
        lock_dir=lock_dir,
    )
    assert recovery_calls == [(10.0, expected_saved)]
    assert ctx.recovered_on_open is True
    assert sess_recover.values[_OPEN_SCRATCH_REG5_ADDR] == CHESTNUT_SCRATCH5_MAGIC
    ctx.close()
    assert inspect_device_lock(device, lock_dir=lock_dir).state is LockState.FREE


def test_open_cold_boot_unknown_state_skips_recovery_and_cold_boots_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    from chestnut_runtime.amd_tlb import AmdTlbStateError  # noqa: PLC0415

    lock_dir = tmp_path / "locks_cold"
    device = _fake_open_usb_device()
    bars = (
        PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),
    )
    session = _SparseBarSession()
    cold_booted = False

    def fake_cold_boot(*_a: object, **_k: object) -> None:
        nonlocal cold_booted
        cold_booted = True
        session.values[_OPEN_SCRATCH_REG7_ADDR] = _AM_BOOT_VERSION

    def fake_vmid0(*_a: object, **_k: object) -> Vmid0State:
        if not cold_booted:
            msg = "VMID0 unconfigured before cold boot"
            raise AmdTlbStateError(msg)
        return _state()

    monkeypatch.setattr(memory_context_module, "open_usb_session", lambda _dev: session)
    monkeypatch.setattr(
        memory_context_module, "open_pci_endpoint", lambda _s, **_k: _FakeOpenEndpoint(bars)
    )
    monkeypatch.setattr(memory_context_module, "discover_amd", lambda *_a, **_k: _open_discovery())
    monkeypatch.setattr(memory_context_module, "cold_boot_amd", fake_cold_boot)
    monkeypatch.setattr(memory_context_module, "read_vmid0_state", fake_vmid0)
    monkeypatch.setattr(memory_context_module, "flush_mm_tlb", lambda *_a, **_k: None)

    with MemoryContext.open(device, high_performance=False, lock_dir=lock_dir) as ctx:
        assert cold_booted is True
        assert ctx.recovered_on_open is False


def test_close_poisoned_and_disconnect_during_scratch5_restore(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    from chestnut_pci.errors import DeviceDisconnectedError  # noqa: PLC0415
    from chestnut_runtime import (  # noqa: PLC0415
        CHESTNUT_SCRATCH5_MAGIC,
        DeviceLock,
        LockState,
        MemoryContextCloseError,
        inspect_device_lock,
    )

    lock_dir = tmp_path / "locks_poison"
    device = _fake_open_usb_device()
    bars = (
        PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),
    )
    monkeypatch.setattr(
        memory_context_module, "open_pci_endpoint", lambda _s, **_k: _FakeOpenEndpoint(bars)
    )
    monkeypatch.setattr(memory_context_module, "discover_amd", lambda *_a, **_k: _open_discovery())
    monkeypatch.setattr(memory_context_module, "read_vmid0_state", lambda *_a, **_k: _state())
    monkeypatch.setattr(memory_context_module, "flush_mm_tlb", lambda *_a, **_k: None)

    session_poisoned = _SparseBarSession()
    session_poisoned.values[_OPEN_SCRATCH_REG7_ADDR] = _AM_BOOT_VERSION
    session_poisoned.values[_OPEN_SCRATCH_REG5_ADDR] = 0x0340_0000
    monkeypatch.setattr(memory_context_module, "open_usb_session", lambda _dev: session_poisoned)

    ctx_poisoned = MemoryContext.open(device, high_performance=False, lock_dir=lock_dir)
    ctx_poisoned._poisoned = True
    ctx_poisoned.close()
    assert session_poisoned.values[_OPEN_SCRATCH_REG5_ADDR] == CHESTNUT_SCRATCH5_MAGIC
    status_poisoned = inspect_device_lock(device, lock_dir=lock_dir)
    assert status_poisoned.state is LockState.DIRTY
    assert status_poisoned.owner is not None
    assert status_poisoned.owner.saved_scratch_reg5 == 0x0340_0000

    reset = DeviceLock.acquire(device, lock_dir=lock_dir)
    reset.release(clean=True)

    class _DisconnectOnRestoreSession(_SparseBarSession):
        fail_scratch5_write = False

        @override
        def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
            if self.fail_scratch5_write and address == _OPEN_SCRATCH_REG5_ADDR:
                operation = "pcie_mem_write"
                raise DeviceDisconnectedError(operation, -4)
            super().pcie_mem_write(address, data)

    session_disc = _DisconnectOnRestoreSession()
    session_disc.values[_OPEN_SCRATCH_REG7_ADDR] = _AM_BOOT_VERSION
    session_disc.values[_OPEN_SCRATCH_REG5_ADDR] = 0x0777_0000
    monkeypatch.setattr(memory_context_module, "open_usb_session", lambda _dev: session_disc)

    ctx_disc = MemoryContext.open(device, high_performance=False, lock_dir=lock_dir)
    session_disc.fail_scratch5_write = True
    with pytest.raises(MemoryContextCloseError) as close_exc:
        ctx_disc.close()
    assert any(isinstance(err, DeviceDisconnectedError) for err in close_exc.value.errors)
    assert ctx_disc._poisoned is True
    assert session_disc.closed is True
    status_disc = inspect_device_lock(device, lock_dir=lock_dir)
    assert status_disc.state is LockState.DIRTY
    assert status_disc.owner is not None
    assert status_disc.owner.saved_scratch_reg5 == 0x0777_0000


def test_close_empty_cache_failure_closes_session_and_marks_lock_dirty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    from chestnut_runtime import (  # noqa: PLC0415
        CHESTNUT_SCRATCH5_MAGIC,
        LockState,
        MemoryContextCloseError,
        inspect_device_lock,
    )

    lock_dir = tmp_path / "locks_cache_fail"
    device = _fake_open_usb_device()
    bars = (
        PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),
    )
    session_cache_fail = _SparseBarSession()
    session_cache_fail.values[_OPEN_SCRATCH_REG7_ADDR] = _AM_BOOT_VERSION
    session_cache_fail.values[_OPEN_SCRATCH_REG5_ADDR] = 0x0555_0000
    monkeypatch.setattr(memory_context_module, "open_usb_session", lambda _dev: session_cache_fail)
    monkeypatch.setattr(
        memory_context_module, "open_pci_endpoint", lambda _s, **_k: _FakeOpenEndpoint(bars)
    )
    monkeypatch.setattr(memory_context_module, "discover_amd", lambda *_a, **_k: _open_discovery())
    monkeypatch.setattr(memory_context_module, "read_vmid0_state", lambda *_a, **_k: _state())
    monkeypatch.setattr(memory_context_module, "flush_mm_tlb", lambda *_a, **_k: None)

    ctx_cache_fail = MemoryContext.open(device, high_performance=False, lock_dir=lock_dir)
    cached_va = ctx_cache_fail.allocate(PAGE_TABLE_SIZE)
    ctx_cache_fail.free(cached_va)
    assert not ctx_cache_fail._allocations
    assert not ctx_cache_fail._poisoned

    def fail_tlb_flush_on_close(*_a: object, **_k: object) -> None:
        msg = "MM TLB flush timed out while unmapping cached pages"
        raise RuntimeError(msg)

    monkeypatch.setattr(memory_context_module, "flush_mm_tlb", fail_tlb_flush_on_close)
    with pytest.raises(MemoryContextCloseError) as cache_close_exc:
        ctx_cache_fail.close()
    assert any(isinstance(err, MemoryContextFlushError) for err in cache_close_exc.value.errors)
    assert ctx_cache_fail._poisoned is True
    assert ctx_cache_fail._closed is True
    assert session_cache_fail.closed is True
    assert session_cache_fail.values[_OPEN_SCRATCH_REG5_ADDR] == CHESTNUT_SCRATCH5_MAGIC
    status_cache_fail = inspect_device_lock(device, lock_dir=lock_dir)
    assert status_cache_fail.state is LockState.DIRTY
    assert status_cache_fail.owner is not None
    assert status_cache_fail.owner.saved_scratch_reg5 == 0x0555_0000


_SMU_GET_DRIVER_IF_VERSION = 0x03
_SMU_SET_DRAM_HIGH = 0x0E
_SMU_SET_DRAM_LOW = 0x0F
_SMU_TRANSFER_TABLE = 0x12
_SMU_METRICS_TABLE_ID = 5
_SMU_BOOT_PAGE = 0x2_4000
_SMU_VERIFIED_INTERFACE = 0x33
_TELEMETRY_MC_BASE = 0x80_0000_0000
_TELEMETRY_POINTER_MESSAGES = (_SMU_SET_DRAM_HIGH, _SMU_SET_DRAM_LOW, _SMU_TRANSFER_TABLE)
_BAD_TLP = 1 << 6


def _smu_fixture(name: str) -> bytes:
    golden = pathlib.Path(__file__).parent / "golden" / f"smu_metrics_if33_{name}.hex"
    return bytes.fromhex(golden.read_text(encoding="ascii"))


class _TelemetrySession(_SmuMailboxSession):
    """A dock and a card that answer config-space, bridge-register and SMU metrics reads.

    It carries the whole ASM2464PD bulk surface so the context's counting wrapper keeps the
    bridge-register path, exactly as it does for the real adapter.
    """

    def __init__(
        self,
        *,
        table: bytes | None = None,
        interface_version: int = _SMU_VERIFIED_INTERFACE,
        silent_messages: frozenset[int] = frozenset(),
    ) -> None:
        super().__init__()
        self.fabric = amd_five_hop_fabric()
        self.table = _smu_fixture("idle") if table is None else table
        self.interface_version = interface_version
        self.silent_messages = silent_messages
        self.table_pointer = _TELEMETRY_MC_BASE + _SMU_BOOT_PAGE
        self._pointer_high = 0
        self.sram = bytearray(ASM24_SRAM_SIZE)

    @property
    @override
    def sram_dma_base(self) -> int:
        return ASM24_SRAM_DMA_BASE

    @property
    @override
    def sram_size(self) -> int:
        return ASM24_SRAM_SIZE

    @override
    def sram_write(self, data: "ReadableBuffer", *, slot_start: int = 0) -> None:
        raw = self._to_bytes(data)
        offset = slot_start * 0x4000
        self.sram[offset : offset + len(raw)] = raw

    @override
    def sram_read(self, size: int, *, slot_start: int = 0) -> bytes:
        offset = slot_start * 0x4000
        return bytes(self.sram[offset : offset + size])

    def xdata_read(self, address: int, size: int) -> bytes:
        return self.fabric.xdata_read(address, size)

    def xdata_write(self, address: int, data: "ReadableBuffer") -> None:
        msg = f"telemetry must not write bridge register 0x{address:04X} ({data!r})"
        raise AssertionError(msg)

    def pcie_poke_u32(self, address: int, value: int) -> None:
        self.pcie_mem_write(address, struct.pack("<I", value))

    def sram_stream_write(
        self,
        data: "ReadableBuffer",
        chunks: "Sequence[Asm24H2dChunk]",
        *,
        on_armed: "Callable[[], None]",
        timeout_ms: int = 10000,
    ) -> None:
        del data, chunks, timeout_ms
        on_armed()

    def sram_stream_read_into(
        self,
        buffer: "WritableBuffer",
        chunks: "Sequence[Asm24D2hChunk]",
        *,
        on_armed: "Callable[[], None]",
        release_chunk: "Callable[[int], None]",
        timeout_ms: int = 30000,
    ) -> int:
        del chunks, release_chunk, timeout_ms
        on_armed()
        with memory_context_module._open_byte_view(buffer, writable=True) as view:
            return view.nbytes

    @override
    def pci_config_read(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        size: int = 4,
    ) -> int:
        return self.fabric.pci_config_read(bus, device, function, offset, size)

    @override
    def pci_config_write(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        value: int,
        size: int = 4,
    ) -> None:
        self.fabric.pci_config_write(bus, device, function, offset, value, size)

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        raw = self._to_bytes(data)
        if address != _SMU_MESSAGE:
            super().pcie_mem_write(address, raw)
            return
        message = int.from_bytes(raw, "little")
        if message in self.silent_messages:
            # A hung SMU takes the message and never raises its response register.
            self.messages.append((message, self.values.get(_SMU_PARAMETER, 0)))
            return
        super().pcie_mem_write(address, raw)
        _message, parameter = self.messages[-1]
        if message == _SMU_GET_DRIVER_IF_VERSION:
            self.values[_SMU_PARAMETER] = self.interface_version
        elif message == _SMU_SET_DRAM_HIGH:
            self._pointer_high = parameter
        elif message == _SMU_SET_DRAM_LOW:
            self.table_pointer = (self._pointer_high << 32) | parameter
        elif message == _SMU_TRANSFER_TABLE:
            assert parameter == _SMU_METRICS_TABLE_ID
            page = self.table_pointer - _TELEMETRY_MC_BASE
            for offset in range(0, len(self.table), 4):
                self.values[page + offset] = int.from_bytes(
                    self.table[offset : offset + 4], "little"
                )

    def telemetry_messages(self) -> list[tuple[int, int]]:
        return [
            (message, parameter)
            for message, parameter in self.messages
            if message in {_SMU_GET_DRIVER_IF_VERSION, *_TELEMETRY_POINTER_MESSAGES}
        ]


def _telemetry_bars() -> tuple[PciBarInfo, ...]:
    return (
        PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),
    )


def _telemetry_usb_device() -> UsbDeviceInfo:
    return UsbDeviceInfo(
        0x3801,
        0x0001,
        1,
        2,
        "custom 8516b768-CLEAN",
        serial_number="fake0001",
        usb_speed=UsbLinkSpeed.SUPER_PLUS_10G_20G,
    )


def _patch_telemetry_boot(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory_context_module, "discover_amd", lambda *_a, **_k: _open_discovery())
    monkeypatch.setattr(memory_context_module, "read_vmid0_state", lambda *_a, **_k: _state())
    monkeypatch.setattr(memory_context_module, "flush_mm_tlb", lambda *_a, **_k: None)
    monkeypatch.setattr(memory_context_module, "read_mc_base", lambda *_a, **_k: _TELEMETRY_MC_BASE)
    monkeypatch.setattr(amd_smu_module, "read_mc_base", lambda *_a, **_k: _TELEMETRY_MC_BASE)


def _open_for_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
    session: _TelemetrySession,
    *,
    timeout: float = 1.0,
) -> MemoryContext:
    from chestnut_pci.pci import PciEndpoint  # noqa: PLC0415
    from chestnut_pci.usb_session import PciIdentity  # noqa: PLC0415

    monkeypatch.setenv("CHESTNUT_LOCK_DIR", str(tmp_path / "locks"))
    session.values.setdefault(_OPEN_SCRATCH_REG7_ADDR, _AM_BOOT_VERSION)

    def open_endpoint(opened: "PciTransport", **_k: object) -> PciEndpoint:
        return PciEndpoint(
            session=opened,
            bdf=AMD_ENDPOINT,
            identity=PciIdentity(vendor_id=0x1002, device_id=0x7590, class_code=0x030000),
            bars=_telemetry_bars(),
            bridge_bdfs=AMD_BRIDGES,
        )

    monkeypatch.setattr(memory_context_module, "open_usb_session", lambda _device: session)
    monkeypatch.setattr(memory_context_module, "open_pci_endpoint", open_endpoint)
    _patch_telemetry_boot(monkeypatch)
    return MemoryContext.open(_telemetry_usb_device(), high_performance=False, timeout=timeout)


def _table_pages(session: _TelemetrySession) -> list[int]:
    """Physical pages the SMU was pointed at, in order, from the low/high pointer messages."""
    pages: list[int] = []
    high = 0
    for message, parameter in session.messages:
        if message == _SMU_SET_DRAM_HIGH:
            high = parameter
        elif message == _SMU_SET_DRAM_LOW:
            pages.append(((high << 32) | parameter) - _TELEMETRY_MC_BASE)
    return pages


def test_open_reads_the_slot_link_and_the_endpoint_link_without_writing_config_space(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    from chestnut_pci.pci import PciLinkHealth  # noqa: PLC0415

    session = _TelemetrySession()

    with _open_for_telemetry(monkeypatch, tmp_path, session) as context:
        # The dock wire is Gen3 x2 of x4; the card's on-die link is a full Gen5 x16.
        assert context.pci_link_health == PciLinkHealth(3, 3, 2, 4)
        assert context.pci_endpoint_link_health == PciLinkHealth(5, 5, 16, 16)
        assert session.fabric.writes == []
        # Open must stay cheap: no SMU traffic and no walk of the whole path.
        assert session.telemetry_messages() == []
        assert 4 not in {bus for bus, offset, _size in session.fabric.reads if offset >= 0x100}


def test_read_telemetry_reports_the_dock_the_gpu_and_vram_bookkeeping(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    from chestnut_pci.telemetry import SlotState  # noqa: PLC0415
    from chestnut_runtime.amd_smu import decode_amd_smu_metrics  # noqa: PLC0415
    from chestnut_runtime.gpu_telemetry import (  # noqa: PLC0415
        DeviceTelemetry,
        amd_smu_to_gpu_telemetry,
        assess_telemetry,
    )

    session = _TelemetrySession(table=_smu_fixture("load"))
    expected_gpu = amd_smu_to_gpu_telemetry(
        decode_amd_smu_metrics(
            _smu_fixture("load"),
            driver_interface_version=_SMU_VERIFIED_INTERFACE,
        )
    )

    with _open_for_telemetry(monkeypatch, tmp_path, session) as context:
        live = context.allocate(3 * PAGE_TABLE_SIZE)
        cached = context.allocate(PAGE_TABLE_SIZE)
        context.free(cached)

        telemetry = context.read_telemetry()

        assert isinstance(telemetry, DeviceTelemetry)
        assert telemetry.dock.usb == _telemetry_usb_device()
        assert telemetry.dock.bridge is not None
        assert telemetry.dock.bridge.link_up is True
        assert telemetry.dock.fabric.slot_state is SlotState.ENDPOINT_PRESENT
        assert telemetry.dock.fabric.slot_link == context.pci_link_health
        assert telemetry.dock.fabric.endpoint_link == context.pci_endpoint_link_health
        assert telemetry.gpu == expected_gpu
        assert telemetry.gpu_unavailable_reason is None
        assert telemetry.vram_total_bytes == _VRAM_SIZE
        assert telemetry.vram_allocated_bytes == context._allocations[live].mapped_size
        assert telemetry.vram_cached_bytes == sum(
            allocation.mapped_size for bucket in context._cached.values() for allocation in bucket
        )
        assert telemetry.vram_cached_bytes > 0
        assert [finding.code.value for finding in assess_telemetry(telemetry)] == [
            "slot_link_downgraded",
            "power_limited",
        ]
        context.free(live)


def test_read_telemetry_reads_the_table_from_the_boot_page_and_takes_no_vram(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    session = _TelemetrySession()

    with _open_for_telemetry(monkeypatch, tmp_path, session) as context:
        taken: list[int] = []
        real_alloc = context._physical_allocator.alloc

        def recording_alloc(size: int, align: int = 1) -> int:
            taken.append(size)
            return real_alloc(size, align)

        monkeypatch.setattr(context._physical_allocator, "alloc", recording_alloc)

        context.read_telemetry()

        # The boot page is reserved below the allocator's pool, so a read needs no memory
        # of its own and the SMU's pointer never leaves the page a cold boot gave it.
        assert taken == []
        assert _table_pages(session) == [_SMU_BOOT_PAGE]
        assert session.table_pointer == _TELEMETRY_MC_BASE + _SMU_BOOT_PAGE
        assert session.telemetry_messages() == [
            (_SMU_GET_DRIVER_IF_VERSION, 0),
            (_SMU_SET_DRAM_HIGH, (_TELEMETRY_MC_BASE + _SMU_BOOT_PAGE) >> 32),
            (_SMU_SET_DRAM_LOW, (_TELEMETRY_MC_BASE + _SMU_BOOT_PAGE) & 0xFFFF_FFFF),
            (_SMU_TRANSFER_TABLE, _SMU_METRICS_TABLE_ID),
        ]


def test_repeat_read_telemetry_costs_one_smu_message_and_skips_the_capability_walk(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    session = _TelemetrySession()

    with _open_for_telemetry(monkeypatch, tmp_path, session) as context:
        context.read_telemetry()
        config_reads_before = len(session.fabric.reads)
        messages_before = len(session.telemetry_messages())
        session.table = _smu_fixture("load")

        second = context.read_telemetry()

        hop_count = 5
        assert len(session.fabric.reads) - config_reads_before == 4 * hop_count + 1
        assert session.telemetry_messages()[messages_before:] == [
            (_SMU_TRANSFER_TABLE, _SMU_METRICS_TABLE_ID)
        ]
        # Static facts are cached; the readings themselves are always fresh.
        assert second.gpu is not None
        assert second.gpu.power_w is not None
        assert second.gpu.power_w > 100


def test_read_telemetry_declines_gpu_metrics_for_an_unverified_smu_interface(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    from chestnut_pci.telemetry import SlotState  # noqa: PLC0415
    from chestnut_runtime.gpu_telemetry import assess_telemetry  # noqa: PLC0415

    session = _TelemetrySession(interface_version=0x34)

    with _open_for_telemetry(monkeypatch, tmp_path, session) as context:
        telemetry = context.read_telemetry()
        context.read_telemetry()

        assert telemetry.gpu is None
        assert telemetry.gpu_unavailable_reason is not None
        assert "0x34" in telemetry.gpu_unavailable_reason
        assert telemetry.dock.fabric.slot_state is SlotState.ENDPOINT_PRESENT
        # Nothing is pointed anywhere and no table is requested for a layout we cannot decode,
        # and the version is asked for once however many times telemetry is read.
        assert session.telemetry_messages() == [(_SMU_GET_DRIVER_IF_VERSION, 0)]
        assert "gpu_metrics_unavailable" in {f.code.value for f in assess_telemetry(telemetry)}
        # An unverified layout is declined, which is not the same as a read that failed.
        assert telemetry.gpu_read_failed is False


def test_read_telemetry_reports_an_smu_that_stops_answering_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    session = _TelemetrySession(silent_messages=frozenset({_SMU_TRANSFER_TABLE}))

    with _open_for_telemetry(monkeypatch, tmp_path, session, timeout=0.01) as context:
        telemetry = context.read_telemetry()

        assert telemetry.gpu is None
        assert telemetry.gpu_unavailable_reason is not None
        assert "0x12" in telemetry.gpu_unavailable_reason
        assert telemetry.gpu_read_failed is True
        # The dock half of the report still stands, and the SMU is pointed back at its page.
        assert telemetry.dock.fabric.hops
        assert session.table_pointer == _TELEMETRY_MC_BASE + _SMU_BOOT_PAGE
        assert not context._poisoned


def test_a_hung_smu_costs_telemetry_its_own_short_timeout_not_the_contexts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    session = _TelemetrySession(silent_messages=frozenset({_SMU_GET_DRIVER_IF_VERSION}))
    monkeypatch.setattr(memory_context_module, "_TELEMETRY_SMU_TIMEOUT_SECONDS", 0.01)

    # The context waits half a minute for GPU work. A sensor read must not hold the
    # context lock for that long because the SMU went quiet.
    with _open_for_telemetry(monkeypatch, tmp_path, session, timeout=30.0) as context:
        started = time.perf_counter()
        telemetry = context.read_telemetry()
        elapsed = time.perf_counter() - started

    assert telemetry.gpu is None
    assert telemetry.gpu_read_failed is True
    assert elapsed < 5.0


def test_read_telemetry_does_not_wait_on_or_flush_the_stream(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    session = _TelemetrySession()

    with _open_for_telemetry(monkeypatch, tmp_path, session) as context:
        buffer = context.allocate(PAGE_TABLE_SIZE)
        before = context.stream_counters()

        context.read_telemetry()

        spent = context.stream_counters().diff(before)
        assert spent.sync_waits == {}
        assert (spent.host_flushes, spent.tlb_flushes, spent.launches, spent.batches) == (
            0,
            0,
            0,
            0,
        )
        # Its own register traffic is counted like any other, so its cost is measurable.
        assert spent.usb_writes > 0
        assert spent.usb_reads > 0
        context.free(buffer)


def test_clear_aer_errors_acknowledges_logged_flags_on_every_hop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    session = _TelemetrySession()
    put(session.fabric.functions[2], AER_CAP + 0x10, _BAD_TLP, 4)

    with _open_for_telemetry(monkeypatch, tmp_path, session) as context:
        assert context.read_telemetry().dock.fabric.has_aer_errors is True

        cleared = context.clear_aer_errors()

        # What was erased is handed back, and it is the one write that was needed.
        assert cleared.fabric.has_aer_errors is True
        assert session.fabric.writes == [(2, AER_CAP + 0x10, _BAD_TLP, 4)]
        assert context.read_telemetry().dock.fabric.has_aer_errors is False

        # On a path with nothing logged, clearing writes nothing at all.
        assert context.clear_aer_errors().fabric.has_aer_errors is False
        assert session.fabric.writes == [(2, AER_CAP + 0x10, _BAD_TLP, 4)]


def test_read_telemetry_rescans_when_the_card_drops_off_the_bus(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    from chestnut_pci.telemetry import SlotState  # noqa: PLC0415

    session = _TelemetrySession()

    with _open_for_telemetry(monkeypatch, tmp_path, session) as context:
        assert context.read_telemetry().gpu is not None
        messages_before = len(session.messages)
        # The link trains down: everything behind the dock's slot port stops answering.
        for bus in (2, 3, 4):
            del session.fabric.functions[bus]
        slot_port = session.fabric.functions[1]
        status = int.from_bytes(slot_port[PCIE_CAP + 0x12 : PCIE_CAP + 0x14], "little")
        put(slot_port, PCIE_CAP + 0x12, status & ~(1 << 13), 2)

        telemetry = context.read_telemetry()

        assert telemetry.dock.fabric.slot_state is SlotState.LINK_DOWN
        assert [str(hop.bdf) for hop in telemetry.dock.fabric.hops] == [
            "0000:00:00.0",
            "0000:01:00.0",
        ]
        assert telemetry.gpu is None
        assert telemetry.gpu_unavailable_reason is not None
        assert "link_down" in telemetry.gpu_unavailable_reason
        # A card that is not there is not sent mailbox messages.
        assert len(session.messages) == messages_before
        context._poisoned = True


def test_read_telemetry_works_on_a_poisoned_context_and_refuses_a_closed_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    session = _TelemetrySession()
    context = _open_for_telemetry(monkeypatch, tmp_path, session)
    context._poisoned = True

    # A quarantined context is exactly when its readings are wanted.
    assert context.read_telemetry().gpu is not None
    context.clear_aer_errors()

    context._poisoned = False
    context.close()
    with pytest.raises(MemoryContextClosedError):
        context.read_telemetry()
    with pytest.raises(MemoryContextClosedError):
        context.clear_aer_errors()


def test_direct_context_reads_telemetry_by_following_programmed_buses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chestnut_pci.telemetry import SlotState  # noqa: PLC0415

    session = _TelemetrySession()
    _patch_telemetry_boot(monkeypatch)
    context = MemoryContext(session, _open_discovery(), bars=_telemetry_bars())

    telemetry = context.read_telemetry()
    context.clear_aer_errors()

    assert context.pci_link_health is None
    assert context.pci_endpoint_link_health is None
    assert telemetry.dock.usb is None
    assert telemetry.dock.bridge is None
    assert telemetry.dock.bridge_unavailable_reason is not None
    assert telemetry.dock.fabric.slot_state is SlotState.ENDPOINT_PRESENT
    assert len(telemetry.dock.fabric.hops) == 5
    assert telemetry.gpu is not None
    context.close()


def test_close_has_nothing_to_undo_after_telemetry_reads_even_failed_ones(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    session = _TelemetrySession()
    context = _open_for_telemetry(monkeypatch, tmp_path, session, timeout=0.01)
    assert context.read_telemetry().gpu is not None
    session.silent_messages = frozenset({_SMU_TRANSFER_TABLE})
    assert context.read_telemetry().gpu_read_failed is True
    freed: list[int] = []
    monkeypatch.setattr(context._physical_allocator, "free", freed.append)
    messages_before_close = len(session.telemetry_messages())

    # The SMU is still not answering. Closing does not need it to.
    context.close()

    assert len(session.telemetry_messages()) == messages_before_close
    assert freed == []
    assert session.table_pointer == _TELEMETRY_MC_BASE + _SMU_BOOT_PAGE
    assert session.closed


def test_a_context_that_never_reads_telemetry_sends_the_smu_nothing_for_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    session = _TelemetrySession()
    context = _open_for_telemetry(monkeypatch, tmp_path, session)

    context.close()

    # No version query, no table transfer, no pointer move or restore, and no write to
    # configuration space: telemetry costs nothing beyond the link read at open.
    assert session.telemetry_messages() == []
    assert session.fabric.writes == []


def _publisher_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "chestnut-telemetry-publisher"]


def _wait_for_no_publisher_threads() -> bool:
    deadline = time.monotonic() + 5.0
    while _publisher_threads() and time.monotonic() < deadline:
        time.sleep(0.01)
    return not _publisher_threads()


def test_an_open_context_answers_a_viewer_in_another_process_until_it_closes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    from chestnut_runtime.smi_snapshot import ask_owner, telemetry_answer_path  # noqa: PLC0415
    from tests.unit.runtime.telemetry_samples import sample_device  # noqa: PLC0415

    reading = sample_device()
    monkeypatch.setattr(MemoryContext, "read_telemetry", lambda _self: reading)
    context = _open_with_fakes(
        monkeypatch, tmp_path, _SparseBarSession(), [], high_performance=False
    )
    lock_path = chestnut_runtime.inspect_device_lock(_fake_open_usb_device()).lock_path
    assert lock_path.parent == tmp_path / "locks"
    try:
        answer = ask_owner(lock_path, timeout=5.0)

        assert answer is not None
        assert not answer.unanswered
        assert answer.source.pid == os.getpid()
        assert answer.summary == reading.summary()
        assert len(_publisher_threads()) == 1
    finally:
        context.close()

    assert _wait_for_no_publisher_threads()
    assert not telemetry_answer_path(lock_path).exists()
    assert ask_owner(lock_path, timeout=5.0) is None


def test_a_close_that_is_refused_leaves_the_context_answering(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    context = _open_with_fakes(
        monkeypatch, tmp_path, _SparseBarSession(), [], high_performance=False
    )
    va = context.allocate(16)
    with pytest.raises(MemoryContextLiveAllocationsError):
        context.close()
    time.sleep(0.3)

    assert len(_publisher_threads()) == 1

    context.free(va)
    context.close()
    assert _wait_for_no_publisher_threads()


def test_a_context_opened_for_one_reading_starts_no_thread_and_says_so_in_its_lock(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    monkeypatch.setenv("CHESTNUT_LOCK_DIR", str(tmp_path / "locks"))
    real_open = MemoryContext.open.__func__  # type: ignore[attr-defined]

    def open_for_one_reading(cls: type[MemoryContext], *, high_performance: bool) -> MemoryContext:
        return real_open(cls, high_performance=high_performance, transient=True)

    monkeypatch.setattr(MemoryContext, "open", classmethod(open_for_one_reading))
    context = _open_with_fakes(
        monkeypatch, tmp_path, _SparseBarSession(), [], high_performance=False
    )
    try:
        owner = chestnut_runtime.inspect_device_lock(_fake_open_usb_device()).owner
        assert owner is not None
        assert owner.transient
        assert _publisher_threads() == []
    finally:
        context.close()


def test_a_viewer_never_spoils_a_graph_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    context, _recorder = _graph_context(monkeypatch)
    buffer = context.allocate(16)
    graph = context.graph_capture_begin()

    with pytest.raises(StreamCaptureError, match="capturing a graph"):
        context._read_telemetry_for_viewer()

    assert graph.state is StreamGraphState.CAPTURING
    context.graph_capture_end(graph)
    assert graph.state is StreamGraphState.READY
    context.graph_reset(graph)
    _finish(context, buffer)


def test_a_context_dropped_without_close_is_not_kept_alive_by_its_thread(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    context = _open_with_fakes(
        monkeypatch, tmp_path, _SparseBarSession(), [], high_performance=False
    )
    dropped = weakref.ref(context)

    del context
    gc.collect()

    assert dropped() is None
    assert _wait_for_no_publisher_threads()


def test_a_job_still_opens_when_its_telemetry_thread_cannot_start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    from chestnut_runtime.telemetry_publisher import TelemetryPublisher  # noqa: PLC0415

    def no_threads_left(_self: TelemetryPublisher) -> None:
        msg = "can't start new thread"
        raise RuntimeError(msg)

    monkeypatch.setattr(TelemetryPublisher, "start", no_threads_left)

    context = _open_with_fakes(
        monkeypatch, tmp_path, _SparseBarSession(), [], high_performance=False
    )

    try:
        assert context._publisher is None
        assert _publisher_threads() == []
    finally:
        context.close()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_a_forked_child_is_refused_even_if_a_thread_held_the_context_at_the_fork(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The telemetry thread holds the context's lock while it reads for a viewer. A child
    # forked at that moment inherits a lock nobody will ever release.
    context = _context(monkeypatch, _SparseBarSession(), [])
    monkeypatch.setattr(memory_context_module, "_live_contexts", WeakSet([context]))
    held = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with context._lock:
            held.set()
            release.wait(60.0)

    holder = threading.Thread(target=hold)
    holder.start()
    assert held.wait(5.0)
    read_fd, write_fd = os.pipe()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # fork with threads
            pid = os.fork()
        if pid == 0:  # pragma: no cover - runs in the child
            os.close(read_fd)
            try:
                context.allocate(4)
            except MemoryContextForkedError:
                os.write(write_fd, b"refused")
            os._exit(0)
        os.close(write_fd)
        answered, _, _ = select.select([read_fd], [], [], 10.0)
        report = os.read(read_fd, 64) if answered else b"the child hung"
        if not answered:
            os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        os.close(read_fd)
    finally:
        release.set()
        holder.join()

    assert report == b"refused"
