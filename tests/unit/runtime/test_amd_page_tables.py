from dataclasses import FrozenInstanceError
from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

from chestnut_pci.mmio import MmioRegion
from chestnut_pci.pci import PciBarInfo
from chestnut_runtime.amd_bar_memory import BarPageTableMemory
from chestnut_runtime.amd_page_tables import (
    PAGE_TABLE_ENTRIES,
    PAGE_TABLE_SIZE,
    FakePageTableMemory,
    MappingExistsError,
    MappingNotFoundError,
    MappingRecord,
    PageTableAlignmentError,
    PageTableEntry,
    PageTableError,
    PageTableManager,
    leaf_size,
)
from chestnut_runtime.amd_vm import (
    AddressSpace,
    VmLevel,
    encode_leaf_entry,
    encode_table_entry,
    page_index,
)
from chestnut_runtime.memory import BlockState, OutOfMemoryError, TLSFAllocator
from chestnut_runtime.stream_stats import CountingSession, StreamCounters
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from chestnut_pci.usb_session import ReadableBuffer

_PHYSICAL_BASE = 0x40_0000_0000
_TABLE_BASE = 0x1000_0000
_VIRTUAL_BASE = 0x2000_0000_0000


def _no_flush() -> None:
    return


def _manager(
    *, pages: int = 16, flush: "Callable[[], None]" = _no_flush
) -> tuple[PageTableManager, FakePageTableMemory, TLSFAllocator]:
    memory = FakePageTableMemory()
    allocator = TLSFAllocator(
        pages * PAGE_TABLE_SIZE,
        base=_TABLE_BASE,
        block_size=PAGE_TABLE_SIZE,
    )
    return PageTableManager(memory, allocator, flush=flush), memory, allocator


class _RecordingMemory(FakePageTableMemory):
    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self._events = events

    @override
    def write_entry(self, table_physical_address: int, index: int, value: int) -> None:
        previous = self.read_entry(table_physical_address, index)
        if previous and value == 0:
            self._events.append(f"clear:{table_physical_address:#x}:{index}")
        super().write_entry(table_physical_address, index, value)

    @override
    def write_entries(
        self,
        table_physical_address: int,
        start_index: int,
        values: "Sequence[int]",
    ) -> None:
        entries = tuple(values)
        previous = [
            self.read_entry(table_physical_address, start_index + offset)
            for offset in range(len(entries))
        ]
        super().write_entries(table_physical_address, start_index, entries)
        for offset, (old, new) in enumerate(zip(previous, entries, strict=True)):
            if old and new == 0:
                self._events.append(f"clear:{table_physical_address:#x}:{start_index + offset}")


class _RecordingAllocator(TLSFAllocator):
    def __init__(self, pages: int, events: list[str]) -> None:
        super().__init__(
            pages * PAGE_TABLE_SIZE,
            base=_TABLE_BASE,
            block_size=PAGE_TABLE_SIZE,
        )
        self._events = events
        self.allocations: list[int] = []

    @override
    def alloc(self, req_size: int, align: int = 1) -> int:
        address = super().alloc(req_size, align)
        self.allocations.append(address)
        return address

    @override
    def free(self, start: int) -> None:
        self._events.append(f"free:{start:#x}")
        super().free(start)


def _recording_manager(
    *, pages: int = 16, fail_flush: bool = False
) -> tuple[PageTableManager, _RecordingAllocator, list[str]]:
    events: list[str] = []
    memory = _RecordingMemory(events)
    allocator = _RecordingAllocator(pages, events)

    def flush() -> None:
        events.append("flush")
        if fail_flush:
            msg = "injected flush failure"
            raise RuntimeError(msg)

    return PageTableManager(memory, allocator, flush=flush), allocator, events


@pytest.mark.parametrize(
    ("level", "virtual_address", "size"),
    [
        (VmLevel.PTB, _VIRTUAL_BASE + 0x1234_5000, 1 << 12),
        (VmLevel.PDB0, _VIRTUAL_BASE + 0x40_0000, 1 << 21),
        (VmLevel.PDB1, _VIRTUAL_BASE + 0x8_0000_0000, 1 << 30),
    ],
)
def test_map_and_independently_walk_every_leaf_size(
    level: VmLevel, virtual_address: int, size: int
) -> None:
    manager, _, _ = _manager()

    record = manager.map_page(virtual_address, _PHYSICAL_BASE, level)
    walked = manager.walk(virtual_address + size - 1)

    assert record.size == size
    assert leaf_size(level) == size
    assert walked.mapping == record
    assert walked.virtual_address == virtual_address + size - 1
    assert walked.physical_address == _PHYSICAL_BASE + size - 1
    assert tuple(entry.level for entry in walked.entries) == (
        VmLevel.ROOT,
        *tuple(_ for _ in (VmLevel.PDB1, VmLevel.PDB0, VmLevel.PTB) if _.value <= level.value),
    )
    assert len(walked.entries) == level.value + 1
    assert len(manager.table_physical_addresses) == len(walked.entries)
    for parent, child in zip(walked.entries, walked.entries[1:], strict=False):
        assert parent.value == encode_table_entry(child.table_physical_address)
    assert walked.entries[-1].value == encode_leaf_entry(_PHYSICAL_BASE, level)
    for entry in walked.entries:
        assert entry.index == page_index(walked.virtual_address, entry.level)


@pytest.mark.parametrize("level", [VmLevel.PTB, VmLevel.PDB0, VmLevel.PDB1])
def test_adjacent_leaves_cross_the_root_index_boundary(level: VmLevel) -> None:
    manager, _, _ = _manager()
    boundary = _VIRTUAL_BASE + (1 << 39)
    size = leaf_size(level)
    low = manager.map_page(boundary - size, _PHYSICAL_BASE, level)
    high = manager.map_page(boundary, _PHYSICAL_BASE + (1 << 30), level)

    low_walk = manager.walk(boundary - 1)
    high_walk = manager.walk(boundary)

    assert low_walk.mapping == low
    assert low_walk.physical_address == _PHYSICAL_BASE + size - 1
    assert high_walk.mapping == high
    assert high_walk.physical_address == _PHYSICAL_BASE + (1 << 30)
    assert page_index(boundary - 1, VmLevel.ROOT) == 0
    assert page_index(boundary, VmLevel.ROOT) == 1
    assert low_walk.entries[0].index != high_walk.entries[0].index


@pytest.mark.parametrize(
    ("address_space", "uncached", "snooped", "fragment"),
    [
        (AddressSpace.PHYS, False, False, 0),
        (AddressSpace.SYS, True, True, 7),
        (AddressSpace.PHYS, True, False, 31),
    ],
)
def test_encoding_options_reach_the_leaf_unchanged(
    *, address_space: AddressSpace, uncached: bool, snooped: bool, fragment: int
) -> None:
    manager, _, _ = _manager()
    record = manager.map_page(
        _VIRTUAL_BASE + 0x6000,
        _PHYSICAL_BASE,
        VmLevel.PTB,
        address_space=address_space,
        uncached=uncached,
        snooped=snooped,
        fragment=fragment,
    )

    walked = manager.walk(_VIRTUAL_BASE + 0x6ABC)

    assert walked.mapping == record
    assert walked.entries[-1].value == encode_leaf_entry(
        _PHYSICAL_BASE,
        VmLevel.PTB,
        address_space=address_space,
        uncached=uncached,
        snooped=snooped,
        fragment=fragment,
    )


def test_double_map_and_larger_overlapping_leaf_are_rejected() -> None:
    manager, _, _ = _manager()
    existing = manager.map_page(
        _VIRTUAL_BASE + (1 << 21) + PAGE_TABLE_SIZE,
        _PHYSICAL_BASE,
        VmLevel.PTB,
    )
    before = manager.table_physical_addresses

    with pytest.raises(MappingExistsError) as exact:
        manager.map_page(existing.virtual_address, _PHYSICAL_BASE, VmLevel.PTB)
    with pytest.raises(MappingExistsError) as overlapping:
        manager.map_page(_VIRTUAL_BASE + (1 << 21), _PHYSICAL_BASE, VmLevel.PDB0)

    assert exact.value.existing == existing
    assert overlapping.value.existing == existing
    assert manager.mappings == (existing,)
    assert manager.table_physical_addresses == before


@pytest.mark.parametrize("level", [VmLevel.PTB, VmLevel.PDB0, VmLevel.PDB1])
def test_virtual_and_physical_misalignment_are_rejected(level: VmLevel) -> None:
    manager, _, _ = _manager()
    size = leaf_size(level)

    with pytest.raises(PageTableAlignmentError, match="Virtual address"):
        manager.map_page(_VIRTUAL_BASE + size + 1, _PHYSICAL_BASE, level)
    with pytest.raises(PageTableAlignmentError, match="Physical address"):
        manager.map_page(_VIRTUAL_BASE + size, _PHYSICAL_BASE + 1, level)

    assert manager.mappings == ()
    assert manager.table_physical_addresses == (manager.root_physical_address,)


def test_virtual_addresses_below_aperture_base_are_rejected() -> None:
    manager, _, _ = _manager()
    below_base = _VIRTUAL_BASE - PAGE_TABLE_SIZE

    with pytest.raises(PageTableError, match="below VM aperture base"):
        manager.map_page(below_base, _PHYSICAL_BASE, VmLevel.PTB)
    with pytest.raises(PageTableError, match="outside VM aperture"):
        manager.walk(below_base)

    assert manager.mappings == ()
    assert manager.table_physical_addresses == (manager.root_physical_address,)


def test_manager_walk_uses_exact_aperture_relative_indexes() -> None:
    manager, _, _ = _manager()
    virtual_address = 0x7100_0000_0000
    manager.map_page(virtual_address, _PHYSICAL_BASE, VmLevel.PTB)

    walked = manager.walk(virtual_address)

    assert tuple(entry.index for entry in walked.entries) == (162, 0, 0, 0)


def test_root_leaf_and_invalid_fragment_are_explicit_errors() -> None:
    manager, _, _ = _manager()

    with pytest.raises(PageTableError, match="cannot contain"):
        manager.map_page(_VIRTUAL_BASE, _PHYSICAL_BASE, VmLevel.ROOT)
    with pytest.raises(PageTableError, match="fragment"):
        manager.map_page(_VIRTUAL_BASE, _PHYSICAL_BASE, VmLevel.PTB, fragment=32)


def test_unmap_reclaims_only_empty_tables() -> None:
    manager, _, _ = _manager()
    first = manager.map_page(_VIRTUAL_BASE + 0x4000, _PHYSICAL_BASE, VmLevel.PTB)
    second = manager.map_page(
        _VIRTUAL_BASE + 0x8000,
        _PHYSICAL_BASE + PAGE_TABLE_SIZE,
        VmLevel.PTB,
    )
    all_tables = manager.table_physical_addresses
    assert len(all_tables) == 4

    assert manager.unmap(first.virtual_address + 1) == first
    assert manager.table_physical_addresses == all_tables
    assert manager.walk(second.virtual_address).mapping == second
    with pytest.raises(MappingNotFoundError):
        manager.walk(first.virtual_address)

    assert manager.unmap(second.virtual_address) == second
    assert manager.table_physical_addresses == (manager.root_physical_address,)
    assert manager.mappings == ()


def test_unmap_detaches_nested_tables_flushes_then_frees() -> None:
    manager, _, events = _recording_manager()
    virtual_address = _VIRTUAL_BASE + 0x3000
    manager.map_page(virtual_address, _PHYSICAL_BASE, VmLevel.PTB)
    walked = manager.walk(virtual_address)
    assert len(walked.entries) == 4
    events.clear()

    manager.unmap(virtual_address)

    leaf = walked.entries[-1]
    clears = [f"clear:{leaf.table_physical_address:#x}:{leaf.index}"]
    clears += [
        f"clear:{entry.table_physical_address:#x}:{entry.index}"
        for entry in reversed(walked.entries[:-1])
    ]
    frees = [f"free:{entry.table_physical_address:#x}" for entry in reversed(walked.entries[1:])]
    assert events == [*clears, "flush", *frees]
    assert manager.table_physical_addresses == (manager.root_physical_address,)


def test_unmap_many_reclaims_empty_tables_keeps_shared_ones_and_flushes_once() -> None:
    manager, _, events = _recording_manager()
    first = _VIRTUAL_BASE + 0x4000
    second = _VIRTUAL_BASE + 0x8000  # Shares first's PTB table.
    survivor = _VIRTUAL_BASE + (1 << 21)  # Separate PTB under the same PDB0 table.
    distant = _VIRTUAL_BASE + (1 << 30)  # Separate PDB0 and PTB under the same PDB1 table.
    for index, virtual_address in enumerate((first, second, survivor, distant)):
        manager.map_page(virtual_address, _PHYSICAL_BASE + index * PAGE_TABLE_SIZE, VmLevel.PTB)
    root_entry, pdb1_entry, near_pdb0_entry, first_leaf = manager.walk(first).entries
    second_leaf = manager.walk(second).entries[-1]
    survivor_walk = manager.walk(survivor)
    _, distant_pdb1_entry, distant_pdb0_entry, distant_leaf = manager.walk(distant).entries
    assert second_leaf.table_physical_address == first_leaf.table_physical_address
    assert survivor_walk.entries[2].table_physical_address == near_pdb0_entry.table_physical_address
    assert distant_pdb1_entry.table_physical_address == pdb1_entry.table_physical_address
    assert distant_pdb0_entry.table_physical_address != near_pdb0_entry.table_physical_address
    near_ptb = first_leaf.table_physical_address
    distant_ptb = distant_leaf.table_physical_address
    distant_pdb0 = distant_pdb0_entry.table_physical_address
    events.clear()

    removed = manager.unmap_many([first, second, distant])

    assert [record.virtual_address for record in removed] == [first, second, distant]

    def clear(entry: PageTableEntry) -> str:
        return f"clear:{entry.table_physical_address:#x}:{entry.index}"

    assert events == [
        clear(first_leaf),
        clear(second_leaf),
        clear(distant_leaf),
        clear(near_pdb0_entry),  # The near PTB emptied; its PDB0 parent keeps the survivor.
        clear(distant_pdb0_entry),  # The distant PTB emptied.
        clear(distant_pdb1_entry),  # The distant PDB0 emptied; the shared PDB1 stays.
        "flush",
        f"free:{near_ptb:#x}",
        f"free:{distant_ptb:#x}",
        f"free:{distant_pdb0:#x}",
    ]
    assert manager.mappings == (survivor_walk.mapping,)
    assert manager.walk(survivor) == survivor_walk
    assert manager.table_physical_addresses == tuple(
        sorted(entry.table_physical_address for entry in survivor_walk.entries)
    )
    assert root_entry.table_physical_address == manager.root_physical_address
    for virtual_address in (first, second, distant):
        with pytest.raises(MappingNotFoundError):
            manager.walk(virtual_address)


def test_unmap_many_rejects_unknown_address_before_any_write() -> None:
    manager, _, events = _recording_manager()
    mapped = manager.map_page(_VIRTUAL_BASE + 0x4000, _PHYSICAL_BASE, VmLevel.PTB)
    tables_before = manager.table_physical_addresses
    events.clear()

    with pytest.raises(MappingNotFoundError):
        manager.unmap_many([mapped.virtual_address, _VIRTUAL_BASE + 0x8000])

    assert events == []
    assert manager.mappings == (mapped,)
    assert manager.table_physical_addresses == tables_before
    assert manager.unmap_many([]) == ()
    assert events == []


def test_unmap_many_rejects_duplicate_address_before_any_write() -> None:
    manager, _, events = _recording_manager()
    mapped = manager.map_page(_VIRTUAL_BASE + 0x4000, _PHYSICAL_BASE, VmLevel.PTB)
    tables_before = manager.table_physical_addresses
    events.clear()

    with pytest.raises(PageTableError, match="appears twice"):
        manager.unmap_many([mapped.virtual_address, mapped.virtual_address])

    assert events == []
    assert manager.mappings == (mapped,)
    assert manager.table_physical_addresses == tables_before


def test_rollback_detaches_linked_tables_flushes_then_frees() -> None:
    manager, allocator, events = _recording_manager(pages=3)
    virtual_address = _VIRTUAL_BASE + 0x3000
    events.clear()

    with pytest.raises(OutOfMemoryError):
        manager.map_page(virtual_address, _PHYSICAL_BASE, VmLevel.PTB)

    root, pdb1, pdb0 = allocator.allocations
    assert events == [
        f"clear:{pdb1:#x}:{page_index(virtual_address, VmLevel.PDB1)}",
        f"clear:{root:#x}:{page_index(virtual_address, VmLevel.ROOT)}",
        "flush",
        f"free:{pdb0:#x}",
        f"free:{pdb1:#x}",
    ]
    assert manager.table_physical_addresses == (root,)
    assert manager.mappings == ()


def test_unmap_flush_failure_frees_no_table_pages() -> None:
    manager, _, events = _recording_manager(fail_flush=True)
    virtual_address = _VIRTUAL_BASE + 0x3000
    record = manager.map_page(virtual_address, _PHYSICAL_BASE, VmLevel.PTB)
    walked = manager.walk(virtual_address)
    tables_before = manager.table_physical_addresses
    events.clear()

    with pytest.raises(RuntimeError, match="injected flush failure"):
        manager.unmap(virtual_address)

    leaf = walked.entries[-1]
    clears = [f"clear:{leaf.table_physical_address:#x}:{leaf.index}"]
    clears += [
        f"clear:{entry.table_physical_address:#x}:{entry.index}"
        for entry in reversed(walked.entries[:-1])
    ]
    assert events == [*clears, "flush"]
    assert not any(event.startswith("free:") for event in events)
    assert manager.table_physical_addresses == tables_before
    assert manager.mappings == (record,)


def test_rollback_flush_failure_frees_no_table_pages() -> None:
    manager, allocator, events = _recording_manager(pages=3, fail_flush=True)
    virtual_address = _VIRTUAL_BASE + 0x3000
    events.clear()

    with pytest.raises(RuntimeError, match="injected flush failure") as flush_error:
        manager.map_page(virtual_address, _PHYSICAL_BASE, VmLevel.PTB)

    root, pdb1, _ = allocator.allocations
    assert isinstance(flush_error.value.__context__, OutOfMemoryError)
    assert events == [
        f"clear:{pdb1:#x}:{page_index(virtual_address, VmLevel.PDB1)}",
        f"clear:{root:#x}:{page_index(virtual_address, VmLevel.ROOT)}",
        "flush",
    ]
    assert not any(event.startswith("free:") for event in events)
    assert manager.table_physical_addresses == tuple(sorted(allocator.allocations))
    assert manager.mappings == ()


def test_flush_runs_after_detaching_and_before_reclamation() -> None:
    managers: list[PageTableManager] = []
    flushes: list[bool] = []

    def flush() -> None:
        manager = managers[0]
        with pytest.raises(MappingNotFoundError):
            manager.walk(_VIRTUAL_BASE + 0x9000)
        assert manager.table_physical_addresses == all_tables
        flushes.append(True)

    manager, _, _ = _manager(flush=flush)
    managers.append(manager)
    manager.map_page(_VIRTUAL_BASE + 0x9000, _PHYSICAL_BASE, VmLevel.PTB)
    all_tables = manager.table_physical_addresses

    manager.unmap(_VIRTUAL_BASE + 0x9000)
    assert flushes == [True]
    assert manager.table_physical_addresses == (manager.root_physical_address,)
    replacement = manager.map_page(
        _VIRTUAL_BASE + 0x9000,
        _PHYSICAL_BASE + PAGE_TABLE_SIZE,
        VmLevel.PTB,
    )

    assert manager.walk(_VIRTUAL_BASE + 0x9000).mapping == replacement
    assert flushes == [True]


def test_remap_replaces_the_leaf_and_preserves_encoding_options() -> None:
    flushes: list[bool] = []
    manager, _, _ = _manager(flush=lambda: flushes.append(True))
    original = manager.map_page(
        _VIRTUAL_BASE + 0xA000,
        _PHYSICAL_BASE,
        VmLevel.PTB,
        address_space=AddressSpace.SYS,
        uncached=True,
        snooped=True,
        fragment=5,
    )
    new_physical = _PHYSICAL_BASE + (1 << 30)

    replacement = manager.remap(_VIRTUAL_BASE + 0xA123, new_physical)

    assert original.physical_address == _PHYSICAL_BASE
    assert replacement.physical_address == new_physical
    assert replacement.virtual_address == original.virtual_address
    assert replacement.level == original.level
    assert replacement.address_space is AddressSpace.SYS
    assert replacement.uncached is True
    assert replacement.snooped is True
    assert replacement.fragment == 5
    assert manager.walk(_VIRTUAL_BASE + 0xA123).physical_address == new_physical + 0x123
    assert manager.walk(_VIRTUAL_BASE + 0xA000).entries[-1].value == encode_leaf_entry(
        new_physical,
        VmLevel.PTB,
        address_space=AddressSpace.SYS,
        uncached=True,
        snooped=True,
        fragment=5,
    )
    assert flushes == [True]


def test_allocator_exhaustion_rolls_back_partial_table_paths() -> None:
    manager, memory, allocator = _manager(pages=2)

    with pytest.raises(OutOfMemoryError):
        manager.map_page(_VIRTUAL_BASE + 0x3000, _PHYSICAL_BASE, VmLevel.PTB)

    assert manager.mappings == ()
    assert manager.table_physical_addresses == (manager.root_physical_address,)
    assert all(
        memory.read_entry(manager.root_physical_address, index) == 0
        for index in range(PAGE_TABLE_ENTRIES)
    )
    allocated = [block for block in allocator.blocks if block.state is BlockState.ALLOCATED]
    assert [(block.address, block.size) for block in allocated] == [
        (manager.root_physical_address, PAGE_TABLE_SIZE)
    ]

    record = manager.map_page(_VIRTUAL_BASE, _PHYSICAL_BASE, VmLevel.PDB1)
    assert manager.walk(_VIRTUAL_BASE).mapping == record


def test_mapping_records_and_walks_are_immutable_snapshots() -> None:
    manager, _, _ = _manager()
    record = manager.map_page(_VIRTUAL_BASE + 0xB000, _PHYSICAL_BASE, VmLevel.PTB)
    walked = manager.walk(_VIRTUAL_BASE + 0xB000)

    values = (record, walked, walked.entries[0])
    assert isinstance(record, MappingRecord)
    assert isinstance(manager.mappings, tuple)
    assert isinstance(walked.entries, tuple)
    assert all(not hasattr(value, "__dict__") for value in values)
    for value, field in zip(values, ("physical_address", "physical_address", "value"), strict=True):
        with pytest.raises(FrozenInstanceError):
            setattr(value, field, 0)


def test_fake_page_table_memory_zero_table_and_read_table() -> None:
    events: list[str] = []
    memory = _RecordingMemory(events)
    memory.write_entry(0x1000, 0, 0xAAAA)
    memory.write_entry(0x2000, 1, 0xBBBB)
    memory.write_entry(0x2000, 511, 0xCCCC)
    memory.write_entry(0x3000, 7, 0xDDDD)

    before = memory.read_table(0x2000)
    assert len(before) == PAGE_TABLE_ENTRIES
    assert before[1] == 0xBBBB
    assert before[511] == 0xCCCC

    memory.zero_table(0x2000)

    assert events == []
    assert memory.read_table(0x2000) == (0,) * PAGE_TABLE_ENTRIES
    assert memory.read_entry(0x1000, 0) == 0xAAAA
    assert memory.read_entry(0x3000, 7) == 0xDDDD
    assert len(memory._entries) == 2

    for invalid_address in (-0x1000, 1, 0x2008):
        with pytest.raises(PageTableAlignmentError):
            memory.zero_table(invalid_address)
        with pytest.raises(PageTableAlignmentError):
            memory.read_table(invalid_address)


class _ByteArrayBarSession(StubPciTransport):
    def __init__(self, bar_base: int, size: int) -> None:
        self._bar_base = bar_base
        self.memory = bytearray(size)
        self.read_sizes: list[int] = []
        self.write_sizes: list[int] = []

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        self.read_sizes.append(size)
        offset = address - self._bar_base
        return bytes(self.memory[offset : offset + size])

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        raw = self._to_bytes(data)
        self.write_sizes.append(len(raw))
        offset = address - self._bar_base
        self.memory[offset : offset + len(raw)] = raw


def test_bar_transport_counts_for_first_4k_map_and_three_table_reclaim() -> None:
    bar_base = 0x1_0000_0000
    bar_size = 32 * PAGE_TABLE_SIZE
    raw_session = _ByteArrayBarSession(bar_base, bar_size)
    counters = StreamCounters()
    counted_session = CountingSession(raw_session, counters)
    bar0 = PciBarInfo(index=0, base=bar_base, size=bar_size, prefetch=True, is_64bit=True)
    bar_memory = BarPageTableMemory(MmioRegion(bar=bar0, session=counted_session))
    allocator = TLSFAllocator(
        16 * PAGE_TABLE_SIZE,
        base=PAGE_TABLE_SIZE,
        block_size=PAGE_TABLE_SIZE,
    )
    manager = PageTableManager(
        bar_memory,
        allocator,
        flush=_no_flush,
        root_physical_address=0,
    )
    assert counters.usb_reads == 0
    assert counters.usb_writes == 0

    virtual_address = _VIRTUAL_BASE + 0x3000
    manager.map_page(virtual_address, _PHYSICAL_BASE, VmLevel.PTB)

    assert counters.usb_reads == 1
    assert counters.usb_bytes_read == 8
    assert counters.usb_writes == 7
    assert counters.usb_bytes_written == 3 * PAGE_TABLE_SIZE + 4 * 8
    assert raw_session.read_sizes == [8]
    assert raw_session.write_sizes == [
        PAGE_TABLE_SIZE,
        8,
        PAGE_TABLE_SIZE,
        8,
        PAGE_TABLE_SIZE,
        8,
        8,
    ]

    counters.reset()
    raw_session.read_sizes.clear()
    walked = manager.walk(virtual_address)
    assert walked.physical_address == _PHYSICAL_BASE
    assert counters.usb_reads == 4
    assert raw_session.read_sizes == [8, 8, 8, 8]

    counters.reset()
    raw_session.read_sizes.clear()
    raw_session.write_sizes.clear()
    manager.unmap(virtual_address)

    assert counters.usb_reads == 0
    assert counters.usb_bytes_read == 0
    assert counters.usb_writes == 4
    assert counters.usb_bytes_written == 4 * 8
    assert raw_session.read_sizes == []
    assert raw_session.write_sizes == [8, 8, 8, 8]
    assert manager.table_physical_addresses == (0,)

    counters.reset()
    manager.map_page(virtual_address, _PHYSICAL_BASE, VmLevel.PTB)
    assert counters.usb_reads == 1
    counters.reset()
    manager.map_page(
        virtual_address + PAGE_TABLE_SIZE, _PHYSICAL_BASE + PAGE_TABLE_SIZE, VmLevel.PTB
    )
    assert (counters.usb_reads, counters.usb_writes) == (0, 1)

    counters.reset()
    manager.unmap_many([virtual_address, virtual_address + PAGE_TABLE_SIZE])

    assert (counters.usb_reads, counters.usb_bytes_read) == (0, 0)
    assert (counters.usb_writes, counters.usb_bytes_written) == (4, 5 * 8)
    assert manager.table_physical_addresses == (0,)


def test_fake_page_table_memory_write_entries_and_validation() -> None:
    memory = FakePageTableMemory()
    memory.write_entries(0x2000, 10, (0x1111, 0x2222, 0x3333))
    assert [memory.read_entry(0x2000, index) for index in range(9, 14)] == [
        0,
        0x1111,
        0x2222,
        0x3333,
        0,
    ]
    memory.write_entries(0x2000, 11, (0, 0))
    assert len(memory._entries) == 1
    assert memory.read_entry(0x2000, 10) == 0x1111
    memory.write_entries(0x2000, PAGE_TABLE_ENTRIES, ())
    assert len(memory._entries) == 1

    with pytest.raises(PageTableError):
        memory.write_entries(0x2000, 0, (0xAAAA, -1))
    assert memory.read_entry(0x2000, 0) == 0
    assert memory.read_entry(0x2000, 10) == 0x1111


def test_map_pages_crosses_ptb_pdb0_pdb1_and_root_boundaries_verified_via_live_walk() -> None:
    manager, _, _ = _manager(pages=32)
    assert manager.map_pages(_VIRTUAL_BASE, _PHYSICAL_BASE, 0, VmLevel.PTB) == ()
    assert manager.mappings == ()

    pdb1_boundary = _VIRTUAL_BASE + (1 << 30)
    page_count = 1030
    start_va = pdb1_boundary - 515 * PAGE_TABLE_SIZE
    records = manager.map_pages(
        start_va,
        _PHYSICAL_BASE,
        page_count,
        VmLevel.PTB,
        address_space=AddressSpace.SYS,
        uncached=True,
        snooped=True,
        fragment=9,
    )

    assert len(records) == page_count
    assert manager.mappings == records
    for probe in (0, 2, 3, 514, 515, 1026, 1027, page_count - 1):
        va = start_va + probe * PAGE_TABLE_SIZE + 0x123
        expected_pa = _PHYSICAL_BASE + probe * PAGE_TABLE_SIZE
        walked = manager.walk(va)
        assert walked.mapping == records[probe]
        assert walked.physical_address == expected_pa + 0x123
        assert walked.entries[-1].value == encode_leaf_entry(
            expected_pa,
            VmLevel.PTB,
            address_space=AddressSpace.SYS,
            uncached=True,
            snooped=True,
            fragment=9,
        )
    assert manager.walk(pdb1_boundary - 1).entries[1].index == 0
    assert manager.walk(pdb1_boundary).entries[1].index == 1
    assert manager.walk(start_va + 2 * PAGE_TABLE_SIZE).entries[2].index == 510
    assert manager.walk(start_va + 3 * PAGE_TABLE_SIZE).entries[2].index == 511

    root_boundary = _VIRTUAL_BASE + (1 << 39)
    pdb0_size = leaf_size(VmLevel.PDB0)
    pdb0_records = manager.map_pages(
        root_boundary - 2 * pdb0_size,
        _PHYSICAL_BASE + (1 << 31),
        4,
        VmLevel.PDB0,
        fragment=9,
    )
    assert len(pdb0_records) == 4
    assert manager.walk(root_boundary - 1).entries[0].index == 0
    assert manager.walk(root_boundary).entries[0].index == 1


def test_map_pages_validation_and_bisect_overlap_rejection() -> None:
    manager, _, _ = _manager(pages=16)
    existing = manager.map_page(_VIRTUAL_BASE + 10 * PAGE_TABLE_SIZE, _PHYSICAL_BASE, VmLevel.PTB)
    tables_before = manager.table_physical_addresses

    for bad_count in (-1, True, False):
        with pytest.raises(PageTableError):
            manager.map_pages(_VIRTUAL_BASE, _PHYSICAL_BASE, bad_count, VmLevel.PTB)
    with pytest.raises(PageTableError, match="cannot contain"):
        manager.map_pages(_VIRTUAL_BASE, _PHYSICAL_BASE, 0, VmLevel.ROOT)
    with pytest.raises(PageTableError, match="fragment"):
        manager.map_pages(_VIRTUAL_BASE, _PHYSICAL_BASE, 0, VmLevel.PTB, fragment=32)
    with pytest.raises(PageTableAlignmentError, match="Virtual address"):
        manager.map_pages(_VIRTUAL_BASE + 1, _PHYSICAL_BASE, 2, VmLevel.PTB)
    with pytest.raises(PageTableAlignmentError, match="Physical address"):
        manager.map_pages(_VIRTUAL_BASE, _PHYSICAL_BASE + 1, 2, VmLevel.PTB)
    with pytest.raises(PageTableError, match="exceeds 48 bits"):
        manager.map_pages((1 << 48) - PAGE_TABLE_SIZE, _PHYSICAL_BASE, 2, VmLevel.PTB)
    with pytest.raises(PageTableError, match="address mask"):
        manager.map_pages(_VIRTUAL_BASE, 0x0000_FFFF_FFFF_F000, 2, VmLevel.PTB)

    for overlap_start in (
        existing.virtual_address,
        existing.virtual_address - 5 * PAGE_TABLE_SIZE,
    ):
        with pytest.raises(MappingExistsError) as caught:
            manager.map_pages(overlap_start, _PHYSICAL_BASE, 8, VmLevel.PTB)
        assert caught.value.existing == existing

    assert manager.mappings == (existing,)
    assert manager.table_physical_addresses == tables_before


def test_queue_shaped_2819_pages_bar0_transport_counts_for_map_pages_and_unmap_many() -> None:
    bar_base = 0x1_0000_0000
    bar_size = 64 * PAGE_TABLE_SIZE
    raw_session = _ByteArrayBarSession(bar_base, bar_size)
    counters = StreamCounters()
    counted_session = CountingSession(raw_session, counters)
    bar0 = PciBarInfo(index=0, base=bar_base, size=bar_size, prefetch=True, is_64bit=True)
    bar_memory = BarPageTableMemory(MmioRegion(bar=bar0, session=counted_session))
    allocator = TLSFAllocator(
        32 * PAGE_TABLE_SIZE,
        base=PAGE_TABLE_SIZE,
        block_size=PAGE_TABLE_SIZE,
    )
    manager = PageTableManager(
        bar_memory,
        allocator,
        flush=_no_flush,
        root_physical_address=0,
    )

    queue_va = 0x7100_0000_0000
    page_count = 2819
    records = manager.map_pages(
        queue_va,
        _PHYSICAL_BASE,
        page_count,
        VmLevel.PTB,
        uncached=True,
    )

    assert len(records) == page_count
    assert counters.usb_reads == 1
    assert counters.usb_reads <= 2
    assert counters.usb_writes == 22
    assert counters.usb_writes <= 25
    assert raw_session.read_sizes == [8]

    for sample in (0, 511, 512, 2048, page_count - 1):
        walked = manager.walk(queue_va + sample * PAGE_TABLE_SIZE)
        assert walked.physical_address == _PHYSICAL_BASE + sample * PAGE_TABLE_SIZE

    counters.reset()
    raw_session.read_sizes.clear()
    raw_session.write_sizes.clear()
    removed = manager.unmap_many(reversed([record.virtual_address for record in records]))

    assert len(removed) == page_count
    assert counters.usb_reads == 0
    assert raw_session.read_sizes == []
    assert counters.usb_writes == 9
    assert counters.usb_writes <= 25
    assert bar_memory.read_entry(0, page_index(queue_va, VmLevel.ROOT)) == 0
    assert manager.table_physical_addresses == (0,)
    assert all(block.state is BlockState.FREE for block in allocator.blocks)

    owned_manager = PageTableManager(bar_memory, allocator, flush=_no_flush)
    owned_records = owned_manager.map_pages(
        queue_va,
        _PHYSICAL_BASE,
        page_count,
        VmLevel.PTB,
        uncached=True,
    )
    counters.reset()
    raw_session.read_sizes.clear()
    owned_manager.unmap_many(record.virtual_address for record in owned_records)
    assert counters.usb_reads == 0
    assert raw_session.read_sizes == []


def test_map_pages_mid_batch_oom_and_flush_failure_rollback() -> None:
    flushes: list[str] = []
    manager, memory, allocator = _manager(pages=5, flush=lambda: flushes.append("flush"))
    sibling = manager.map_page(_VIRTUAL_BASE, _PHYSICAL_BASE, VmLevel.PTB)
    sibling_ptb = manager.walk(sibling.virtual_address).entries[-1].table_physical_address
    tables_after_sibling = manager.table_physical_addresses
    assert len(tables_after_sibling) == 4

    with pytest.raises(OutOfMemoryError):
        manager.map_pages(
            _VIRTUAL_BASE + PAGE_TABLE_SIZE,
            _PHYSICAL_BASE + PAGE_TABLE_SIZE,
            1024,
            VmLevel.PTB,
        )

    assert flushes == ["flush"]
    assert manager.mappings == (sibling,)
    assert manager.table_physical_addresses == tables_after_sibling
    assert memory.read_table(sibling_ptb)[1:] == (0,) * (PAGE_TABLE_ENTRIES - 1)
    assert manager.walk(sibling.virtual_address).mapping == sibling
    with pytest.raises(MappingNotFoundError):
        manager.walk(_VIRTUAL_BASE + PAGE_TABLE_SIZE)
    allocated_blocks = [b for b in allocator.blocks if b.state is BlockState.ALLOCATED]
    assert len(allocated_blocks) == 4
    manager.unmap(sibling.virtual_address)
    assert manager.table_physical_addresses == (manager.root_physical_address,)

    quarantine_manager, quarantine_allocator, quarantine_events = _recording_manager(
        pages=4,
        fail_flush=True,
    )
    quarantine_events.clear()
    with pytest.raises(RuntimeError, match="injected flush failure") as flush_error:
        quarantine_manager.map_pages(_VIRTUAL_BASE, _PHYSICAL_BASE, 600, VmLevel.PTB)
    assert isinstance(flush_error.value.__context__, OutOfMemoryError)
    assert not any(event.startswith("free:") for event in quarantine_events)
    assert quarantine_manager.table_physical_addresses == tuple(
        sorted(quarantine_allocator.allocations)
    )
    assert quarantine_manager.mappings == ()


def test_map_pages_mid_batch_occupied_unowned_leaf_rollback() -> None:
    ext_memory = FakePageTableMemory()
    ext_root = 0x1000
    ext_pdb1 = 0x2000
    ext_pdb0 = 0x3000
    ext_ptb_second = 0x4000
    ext_memory.write_entry(
        ext_root,
        page_index(_VIRTUAL_BASE, VmLevel.ROOT),
        encode_table_entry(ext_pdb1),
    )
    ext_memory.write_entry(ext_pdb1, 0, encode_table_entry(ext_pdb0))
    ext_memory.write_entry(ext_pdb0, 1, encode_table_entry(ext_ptb_second))
    occupied_leaf = encode_leaf_entry(_PHYSICAL_BASE + 0x9000_0000, VmLevel.PTB)
    ext_memory.write_entry(ext_ptb_second, 7, occupied_leaf)

    ext_allocator = TLSFAllocator(
        16 * PAGE_TABLE_SIZE,
        base=_TABLE_BASE,
        block_size=PAGE_TABLE_SIZE,
    )
    ext_flushes: list[str] = []
    ext_manager = PageTableManager(
        ext_memory,
        ext_allocator,
        flush=lambda: ext_flushes.append("flush"),
        root_physical_address=ext_root,
    )
    ext_sibling = ext_manager.map_page(
        _VIRTUAL_BASE + 2 * (1 << 21),
        _PHYSICAL_BASE + 0x8000_0000,
        VmLevel.PTB,
    )

    with pytest.raises(PageTableError, match="already occupied"):
        ext_manager.map_pages(_VIRTUAL_BASE, _PHYSICAL_BASE, 528, VmLevel.PTB)

    assert ext_flushes == ["flush"]
    assert ext_manager.mappings == (ext_sibling,)
    assert ext_manager.walk(ext_sibling.virtual_address).mapping == ext_sibling
    assert ext_memory.read_entry(ext_pdb0, 0) == 0
    assert ext_memory.read_entry(ext_ptb_second, 7) == occupied_leaf
    assert all(ext_memory.read_entry(ext_ptb_second, idx) == 0 for idx in range(7))
    ext_manager.unmap(ext_sibling.virtual_address)
    assert ext_manager.table_physical_addresses == (ext_root,)
    assert all(block.state is BlockState.FREE for block in ext_allocator.blocks)


def test_borrowed_root_reads_external_entries_live_without_shadowing() -> None:
    memory = FakePageTableMemory()
    borrowed_root = 0x1000
    allocator_a = TLSFAllocator(
        16 * PAGE_TABLE_SIZE,
        base=_TABLE_BASE,
        block_size=PAGE_TABLE_SIZE,
    )
    allocator_b = TLSFAllocator(
        16 * PAGE_TABLE_SIZE,
        base=_TABLE_BASE + 32 * PAGE_TABLE_SIZE,
        block_size=PAGE_TABLE_SIZE,
    )
    manager_a = PageTableManager(
        memory,
        allocator_a,
        flush=_no_flush,
        root_physical_address=borrowed_root,
    )
    manager_b = PageTableManager(
        memory,
        allocator_b,
        flush=_no_flush,
        root_physical_address=borrowed_root,
    )

    va_b = 0x7100_0000_0000
    records_b = manager_b.map_pages(va_b, _PHYSICAL_BASE, 4, VmLevel.PTB)
    root_idx_b = page_index(va_b, VmLevel.ROOT)
    assert memory.read_entry(borrowed_root, root_idx_b) != 0

    corrupt_va = 0x7180_0000_0000
    corrupt_idx = page_index(corrupt_va, VmLevel.ROOT)
    memory.write_entry(borrowed_root, corrupt_idx, 1 << 63)
    with pytest.raises(PageTableError, match="Unexpected leaf"):
        manager_a.map_pages(corrupt_va, _PHYSICAL_BASE + 0x10_0000, 2, VmLevel.PTB)
    memory.write_entry(borrowed_root, corrupt_idx, 0)

    va_a = 0x7000_0000_0000
    records_a = manager_a.map_pages(va_a, _PHYSICAL_BASE + 0x20_0000, 4, VmLevel.PTB)
    assert manager_a.walk(va_a + 3 * PAGE_TABLE_SIZE).mapping == records_a[3]
    assert manager_b.walk(va_b + 3 * PAGE_TABLE_SIZE).mapping == records_b[3]

    manager_a.unmap_many(record.virtual_address for record in records_a)
    assert memory.read_entry(borrowed_root, page_index(va_a, VmLevel.ROOT)) == 0
    assert memory.read_entry(borrowed_root, root_idx_b) != 0
    assert manager_b.walk(va_b).mapping == records_b[0]

    manager_b.unmap_many(record.virtual_address for record in records_b)
    assert memory.read_table(borrowed_root) == (0,) * PAGE_TABLE_ENTRIES


def test_unmap_many_flush_failure_quarantines_tables_and_virtual_addresses() -> None:
    memory = FakePageTableMemory()
    allocator = TLSFAllocator(
        16 * PAGE_TABLE_SIZE,
        base=_TABLE_BASE,
        block_size=PAGE_TABLE_SIZE,
    )
    fail_flush = False

    def _flush() -> None:
        if fail_flush:
            msg = "injected unmap_many flush failure"
            raise RuntimeError(msg)

    manager = PageTableManager(memory, allocator, flush=_flush)
    records = manager.map_pages(_VIRTUAL_BASE, _PHYSICAL_BASE, 4, VmLevel.PTB)
    tables_before = manager.table_physical_addresses
    fail_flush = True

    with pytest.raises(RuntimeError, match="injected unmap_many flush failure"):
        manager.unmap_many(record.virtual_address for record in records)

    assert manager.table_physical_addresses == tables_before
    assert manager.mappings == records
    with pytest.raises(MappingExistsError):
        manager.map_page(_VIRTUAL_BASE, _PHYSICAL_BASE + 0x10_0000, VmLevel.PTB)
