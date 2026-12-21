from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

import chestnut_runtime.memory_context as memory_context_module
from chestnut_runtime.amd_page_tables import PAGE_TABLE_ENTRIES, MappingRecord, leaf_size
from chestnut_runtime.amd_vm import AddressSpace
from chestnut_runtime.memory_context import (
    MemoryContext,
    MemoryContextCleanupError,
    MemoryContextClosedError,
    MemoryContextLiveAllocationsError,
    _close_live_contexts,
)
from chestnut_runtime.stream_options import StreamOptions
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from chestnut_runtime.amd_vm import VmLevel


@dataclass(slots=True)
class _FakeBar:
    size: int = 1 << 28


@dataclass(slots=True)
class _FakeRegion:
    bar: _FakeBar = field(default_factory=_FakeBar)


@dataclass(slots=True)
class _FakePageTableMemory:
    region: _FakeRegion = field(default_factory=_FakeRegion)

    def read_entry(self, table_physical_address: int, index: int) -> int:
        del table_physical_address, index
        return 0

    def write_entry(self, table_physical_address: int, index: int, value: int) -> None:
        del table_physical_address, index, value

    def write_entries(
        self,
        table_physical_address: int,
        start_index: int,
        values: "Sequence[int]",
    ) -> None:
        del table_physical_address, start_index, values

    def zero_table(self, table_physical_address: int) -> None:
        del table_physical_address

    def read_table(self, table_physical_address: int) -> tuple[int, ...]:
        del table_physical_address
        return (0,) * PAGE_TABLE_ENTRIES


@dataclass(frozen=True, slots=True)
class _FakeFreeRange:
    physical_address: int = 0x0010_0000
    size: int = 1 << 24


@dataclass(frozen=True, slots=True)
class _FakeCarveOut:
    selected_free_range: _FakeFreeRange = field(default_factory=_FakeFreeRange)


@dataclass(frozen=True, slots=True)
class _FakeVmid0State:
    mm_base: int = 0x1000


@dataclass(frozen=True, slots=True)
class _FakeDiscovery:
    vram_size: int = 1 << 30


@dataclass(slots=True)
class _FakeUsbSession(StubPciTransport):
    closed: bool = False

    @override
    def close(self) -> None:
        self.closed = True


class _FakePageTableManager:
    def __init__(
        self,
        memory: object,
        allocator: object,
        *,
        flush: "Callable[[], None]",
        root_physical_address: int,
    ) -> None:
        del memory, allocator, root_physical_address
        self._flush = flush
        self.mapped_leaves: set[int] = set()

    def map_page(
        self,
        virtual_address: int,
        physical_address: int,
        level: "VmLevel",
        *,
        fragment: int = 0,
    ) -> None:
        del physical_address, level, fragment
        self.mapped_leaves.add(virtual_address)
        self._flush()

    def map_pages(  # noqa: PLR0913
        self,
        virtual_address: int,
        physical_address: int,
        page_count: int,
        level: "VmLevel",
        *,
        address_space: AddressSpace = AddressSpace.PHYS,
        uncached: bool = False,
        snooped: bool = False,
        fragment: int = 0,
    ) -> tuple[MappingRecord, ...]:
        del physical_address, address_space, uncached, snooped, fragment
        step = leaf_size(level)
        for index in range(page_count):
            self.mapped_leaves.add(virtual_address + index * step)
        if page_count:
            self._flush()
        return ()

    def unmap(self, virtual_address: int) -> None:
        self.mapped_leaves.discard(virtual_address)
        self._flush()

    def unmap_many(self, virtual_addresses: "Iterable[int]") -> None:
        for va in virtual_addresses:
            self.mapped_leaves.discard(va)
        self._flush()


def _make_cpu_memory_context(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MemoryContext, _FakeUsbSession, list[_FakePageTableManager]]:
    managers: list[_FakePageTableManager] = []

    def make_manager(
        memory: object,
        allocator: object,
        *,
        flush: "Callable[[], None]",
        root_physical_address: int,
    ) -> _FakePageTableManager:
        manager = _FakePageTableManager(
            memory,
            allocator,
            flush=flush,
            root_physical_address=root_physical_address,
        )
        managers.append(manager)
        return manager

    monkeypatch.setattr(
        memory_context_module,
        "discover_amd",
        lambda *_args, **_kwargs: _FakeDiscovery(),
    )
    monkeypatch.setattr(
        memory_context_module,
        "read_vmid0_state",
        lambda *_args, **_kwargs: _FakeVmid0State(),
    )
    monkeypatch.setattr(
        memory_context_module,
        "get_bar0_page_table_memory",
        lambda *_args, **_kwargs: _FakePageTableMemory(),
    )
    monkeypatch.setattr(
        memory_context_module,
        "plan_amd_scratch_carve_out",
        lambda *_args, **_kwargs: _FakeCarveOut(),
    )
    monkeypatch.setattr(memory_context_module, "PageTableManager", make_manager)
    monkeypatch.setattr(memory_context_module, "flush_mm_tlb", lambda *_args, **_kwargs: None)

    session = _FakeUsbSession()
    context = MemoryContext(
        session,
        bars=(),
        stream_options=StreamOptions(async_submit=True, async_free=True),
    )
    return context, session, managers


def test_close_at_exit_reclaims_live_allocations_and_silences_late_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, session, managers = _make_cpu_memory_context(monkeypatch)
    va_first = context.allocate(4096)
    va_second = context.allocate(8192)
    assert managers[0].mapped_leaves

    _close_live_contexts()

    assert session.closed
    assert not managers[0].mapped_leaves

    # Late tensor finalizers firing in earlier-registered atexit handlers become silent no-ops.
    context.free(va_first)
    context.free(va_second)

    # A duplicate free or unknown VA after reclamation still raises MemoryContextClosedError.
    with pytest.raises(MemoryContextClosedError):
        context.free(va_first)
    with pytest.raises(MemoryContextClosedError):
        context.free(0xDEAD_0000)


def test_normal_close_remains_strict_for_live_allocations_and_post_close_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, session, _managers = _make_cpu_memory_context(monkeypatch)
    va = context.allocate(4096)

    with pytest.raises(MemoryContextLiveAllocationsError) as exc_info:
        context.close()
    assert exc_info.value.allocation_count == 1
    assert not session.closed

    context.free(va)
    context.close()
    assert session.closed

    with pytest.raises(MemoryContextClosedError):
        context.free(va)


def test_close_at_exit_on_poisoned_context_suppresses_late_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, session, _managers = _make_cpu_memory_context(monkeypatch)
    va = context.allocate(4096)
    context._poisoned = True

    context._close_at_exit()
    assert session.closed

    context.free(va)
    with pytest.raises(MemoryContextClosedError):
        context.free(va)


def test_close_at_exit_handles_mid_teardown_gc_and_flush_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, session, managers = _make_cpu_memory_context(monkeypatch)
    va_first = context.allocate(4096)
    va_second = context.allocate(8192)

    original_unmap_many = managers[0].unmap_many

    def gc_during_unmap(virtual_addresses: "Iterable[int]") -> None:
        # Simulate cyclic GC running mid-_close_at_exit while self._closed is still False.
        context.free(va_first)
        original_unmap_many(virtual_addresses)

    managers[0].unmap_many = gc_during_unmap
    context._close_at_exit()
    assert session.closed
    context.free(va_second)

    # Even if empty_cache raises a flush failure during _close_at_exit, session.close() runs.
    context2, session2, managers2 = _make_cpu_memory_context(monkeypatch)
    va2 = context2.allocate(4096)

    def failing_unmap_many(_virtual_addresses: "Iterable[int]") -> None:
        msg = "simulated unmap failure"
        raise RuntimeError(msg)

    managers2[0].unmap_many = failing_unmap_many  # ty: ignore[invalid-assignment]
    with pytest.raises(MemoryContextCleanupError, match="GPU allocation cleanup failed"):
        context2._close_at_exit()
    assert session2.closed
    context2.free(va2)
