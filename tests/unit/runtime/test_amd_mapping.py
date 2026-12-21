from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

import chestnut_runtime.amd_mapping as amd_mapping_module
from chestnut_runtime import (
    SCRATCH_MINIMUM_FREE_RANGE_SIZE,
    SCRATCH_PHYSICAL_BASE,
    SCRATCH_TOP_RESERVED_SIZE,
    SCRATCH_VIRTUAL_ADDRESS,
    AddressSpace,
    AmdDiscovery,
    AmdPhysicalRange,
    AmdScratchMappingController,
    AmdScratchMappingError,
    BlockState,
    FakePageTableMemory,
    PageTableManager,
    PageTableMemory,
    PciBarInfo,
    ScratchCarveOut,
    ScratchFreeRange,
    TLSFAllocator,
    Vmid0State,
    VmLevel,
    encode_leaf_entry,
    encode_table_entry,
    get_bar0_page_table_memory,
    page_index,
    plan_amd_scratch_carve_out,
    run_amd_scratch_mapping,
)
from chestnut_runtime.amd_page_tables import PAGE_TABLE_ENTRIES, PAGE_TABLE_SIZE
from chestnut_runtime.stream_stats import CountingSession, StreamCounters
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from collections.abc import Sequence

    from chestnut_pci.usb_session import ReadableBuffer

_ROOT = 0x1000
_EXTERNAL_PDB1 = 0x2000
_EXTERNAL_PDB0 = 0x3000
_EXTERNAL_PTB = 0x4000
_UNRELATED_PHYSICAL = 0x40_0000_0000
_VRAM_SIZE = 128 << 20
_CANDIDATE_END = _VRAM_SIZE - SCRATCH_TOP_RESERVED_SIZE


def _snapshot(memory: PageTableMemory, table_address: int) -> tuple[int, ...]:
    return tuple(memory.read_entry(table_address, index) for index in range(PAGE_TABLE_ENTRIES))


def _plan(memory: PageTableMemory, root: int = _ROOT) -> ScratchCarveOut:
    return plan_amd_scratch_carve_out(
        memory,
        root,
        vram_size=_VRAM_SIZE,
        bar0_size=_VRAM_SIZE,
    )


def _controller(
    memory: PageTableMemory,
    carve_out: ScratchCarveOut,
    events: list[str],
    *,
    root: int = _ROOT,
) -> AmdScratchMappingController:
    return AmdScratchMappingController(
        memory,
        carve_out,
        root_physical_address=root,
        gc_flush=lambda: events.append("gc"),
        mm_flush=lambda: events.append("mm"),
    )


def _overlaps(first: AmdPhysicalRange | ScratchFreeRange, second: AmdPhysicalRange) -> bool:
    return first.physical_address < second.end and second.physical_address < first.end


def _assert_free_ranges_avoid_occupied(carve_out: ScratchCarveOut) -> None:
    occupied = (*carve_out.table_physical_ranges, *carve_out.mapped_physical_ranges)
    assert all(isinstance(free, ScratchFreeRange) for free in carve_out.free_ranges)
    assert all(free.size >= SCRATCH_MINIMUM_FREE_RANGE_SIZE for free in carve_out.free_ranges)
    assert all(
        not _overlaps(free, existing) for free in carve_out.free_ranges for existing in occupied
    )


def test_existing_root_and_external_parent_tables_are_never_zeroed_or_freed() -> None:
    memory = FakePageTableMemory()
    tables = (_ROOT, _EXTERNAL_PDB1, _EXTERNAL_PDB0, _EXTERNAL_PTB)
    for parent, child, level in zip(
        tables[:-1],
        tables[1:],
        (VmLevel.ROOT, VmLevel.PDB1, VmLevel.PDB0),
        strict=True,
    ):
        memory.write_entry(
            parent,
            page_index(SCRATCH_VIRTUAL_ADDRESS, level),
            encode_table_entry(child),
        )
    for table, level in zip(
        tables, (VmLevel.ROOT, VmLevel.PDB1, VmLevel.PDB0, VmLevel.PTB), strict=True
    ):
        unrelated_index = (page_index(SCRATCH_VIRTUAL_ADDRESS, level) + 1) % PAGE_TABLE_ENTRIES
        value = (
            encode_table_entry(0x5000)
            if level is VmLevel.ROOT
            else encode_leaf_entry(_UNRELATED_PHYSICAL, level)
        )
        memory.write_entry(table, unrelated_index, value)
    before = {table: _snapshot(memory, table) for table in tables}
    allocator = TLSFAllocator(
        16 * PAGE_TABLE_SIZE,
        base=SCRATCH_PHYSICAL_BASE,
        block_size=PAGE_TABLE_SIZE,
    )
    events: list[str] = []

    manager = PageTableManager(
        memory,
        allocator,
        flush=lambda: events.append("flush"),
        root_physical_address=_ROOT,
    )

    assert {table: _snapshot(memory, table) for table in tables} == before
    manager.map_page(SCRATCH_VIRTUAL_ADDRESS, SCRATCH_PHYSICAL_BASE, VmLevel.PTB)
    assert manager.table_physical_addresses == (_ROOT,)
    manager.unmap(SCRATCH_VIRTUAL_ADDRESS)

    assert {table: _snapshot(memory, table) for table in tables} == before
    assert manager.table_physical_addresses == (_ROOT,)
    assert all(block.state is BlockState.FREE for block in allocator.blocks)
    assert events == ["flush"]


def test_live_tree_carve_out_excludes_ownership_and_allocation_stays_in_gap() -> None:
    memory = FakePageTableMemory()
    candidate_table = SCRATCH_PHYSICAL_BASE + PAGE_TABLE_SIZE
    tables = (_ROOT, _EXTERNAL_PDB1, _EXTERNAL_PDB0, _EXTERNAL_PTB, candidate_table)
    for parent, child in zip(
        (_ROOT, _EXTERNAL_PDB1, _EXTERNAL_PDB0),
        (_EXTERNAL_PDB1, _EXTERNAL_PDB0, _EXTERNAL_PTB),
        strict=True,
    ):
        memory.write_entry(parent, 0, encode_table_entry(child))
    memory.write_entry(_ROOT, 1, encode_table_entry(candidate_table))
    memory.write_entry(
        _EXTERNAL_PTB,
        1,
        encode_leaf_entry(0x60_0000, VmLevel.PTB),
    )
    memory.write_entry(
        _EXTERNAL_PTB,
        2,
        encode_leaf_entry(0x40_0000, VmLevel.PTB, address_space=AddressSpace.SYS),
    )
    memory.write_entry(
        _EXTERNAL_PTB,
        3,
        encode_leaf_entry(
            _UNRELATED_PHYSICAL,
            VmLevel.PTB,
            address_space=AddressSpace.SYS,
        ),
    )
    memory.write_entry(
        _EXTERNAL_PDB0,
        1,
        encode_leaf_entry(0x80_0000, VmLevel.PDB0),
    )
    before = {table: _snapshot(memory, table) for table in tables}

    carve_out = _plan(memory)

    assert carve_out.table_physical_ranges == tuple(
        AmdPhysicalRange(table, PAGE_TABLE_SIZE) for table in sorted(tables)
    )
    assert carve_out.mapped_physical_ranges == (
        AmdPhysicalRange(0x60_0000, PAGE_TABLE_SIZE),
        AmdPhysicalRange(0x80_0000, 1 << 21),
    )
    selected = carve_out.selected_free_range
    assert selected == ScratchFreeRange(SCRATCH_PHYSICAL_BASE + 2 * PAGE_TABLE_SIZE, 0x2F_E000)
    assert selected.physical_address < 0x40_0000 < selected.end
    assert carve_out.free_ranges[-1].end == _CANDIDATE_END
    _assert_free_ranges_avoid_occupied(carve_out)

    events: list[str] = []
    result = _controller(memory, carve_out, events).run()

    assert result.carve_out == carve_out
    assert result.mapping.physical_address == selected.physical_address
    assert result.walk.physical_address == selected.physical_address
    allocated = [result.mapping.physical_address]
    allocated.extend(entry.table_physical_address for entry in result.walk.entries[1:])
    assert all(selected.physical_address <= address < selected.end for address in allocated)
    assert all(
        not _overlaps(AmdPhysicalRange(address, PAGE_TABLE_SIZE), existing)
        for address in allocated
        for existing in (*carve_out.table_physical_ranges, *carve_out.mapped_physical_ranges)
    )
    assert result.remaining_table_physical_addresses == (_ROOT,)
    assert {table: _snapshot(memory, table) for table in tables} == before
    assert events == ["gc", "mm"]


def test_controller_defaults_to_mm_only_and_reclaims_owned_storage() -> None:
    memory = FakePageTableMemory()
    carve_out = _plan(memory)
    before = _snapshot(memory, _ROOT)
    events: list[str] = []
    controller = AmdScratchMappingController(
        memory,
        carve_out,
        root_physical_address=_ROOT,
        mm_flush=lambda: events.append("mm"),
    )

    result = controller.run()

    assert result.carve_out == carve_out
    assert result.remaining_table_physical_addresses == (_ROOT,)
    assert _snapshot(memory, _ROOT) == before
    assert events == ["mm"]


class _SparseBarSession(StubPciTransport):
    def __init__(self) -> None:
        self.values: dict[int, int] = {}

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
            dword = int.from_bytes(raw[offset : offset + 4], "little")
            if dword == 0:
                self.values.pop(address + offset, None)
            else:
                self.values[address + offset] = dword


def test_high_level_pre_gfx_path_never_calls_gc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SparseBarSession()
    discovery = AmdDiscovery(
        vram_size=_VRAM_SIZE,
        discovery_offset=0,
        version=4,
        base64=True,
        instances=(),
        arch="gfx1200",
    )
    state = Vmid0State(
        mm_start_pfn=0,
        mm_end_pfn=0,
        mm_base=_ROOT | 1,
        mm_cntl=0,
        gc_start_pfn=0,
        gc_end_pfn=0,
        gc_base=_ROOT | 1,
        gc_cntl=0,
    )
    bars = (PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),)
    events: list[str] = []

    def fake_read_state(*_args: object, **_kwargs: object) -> Vmid0State:
        return state

    def fake_mm_flush(*_args: object, **_kwargs: object) -> None:
        events.append("mm")

    def unexpected_gc_flush(*_args: object, **_kwargs: object) -> None:
        msg = "pre-GFX path attempted GC invalidation"
        raise AssertionError(msg)

    monkeypatch.setattr(amd_mapping_module, "read_vmid0_state", fake_read_state)
    monkeypatch.setattr(amd_mapping_module, "flush_mm_tlb", fake_mm_flush)
    monkeypatch.setattr(
        amd_mapping_module,
        "flush_gc_tlb",
        unexpected_gc_flush,
        raising=False,
    )

    result = run_amd_scratch_mapping(session, discovery, bars=bars)

    selected = result.carve_out.selected_free_range
    assert result.mapping.physical_address == selected.physical_address
    assert result.walk.physical_address == selected.physical_address
    assert result.remaining_table_physical_addresses == (_ROOT,)
    assert all(
        session.values.get(_ROOT + offset, 0) == 0 for offset in range(0, PAGE_TABLE_SIZE, 4)
    )
    assert events == ["mm"]


def test_preflight_excludes_first_and_top_regions_and_root_page() -> None:
    memory = FakePageTableMemory()
    root = SCRATCH_PHYSICAL_BASE

    carve_out = _plan(memory, root)

    assert carve_out.table_physical_ranges == (AmdPhysicalRange(root, PAGE_TABLE_SIZE),)
    assert carve_out.selected_free_range.physical_address == root + PAGE_TABLE_SIZE
    assert carve_out.free_ranges[-1].end == _CANDIDATE_END
    _assert_free_ranges_avoid_occupied(carve_out)


def test_minimum_size_skips_a_smaller_early_gap() -> None:
    memory = FakePageTableMemory()
    memory.write_entry(_ROOT, 0, encode_table_entry(_EXTERNAL_PDB1))
    memory.write_entry(_EXTERNAL_PDB1, 0, encode_table_entry(_EXTERNAL_PDB0))
    memory.write_entry(_EXTERNAL_PDB0, 0, encode_leaf_entry(0x60_0000, VmLevel.PDB0))

    carve_out = plan_amd_scratch_carve_out(
        memory,
        _ROOT,
        vram_size=_VRAM_SIZE,
        bar0_size=_VRAM_SIZE,
        minimum_size_bytes=4 << 20,
    )

    assert carve_out.free_ranges == (ScratchFreeRange(0x80_0000, _CANDIDATE_END - 0x80_0000),)
    assert carve_out.selected_free_range == carve_out.free_ranges[0]
    _assert_free_ranges_avoid_occupied(carve_out)


def test_no_gap_rejection_is_read_only() -> None:
    memory = FakePageTableMemory()
    memory.write_entry(_ROOT, 0, encode_table_entry(_EXTERNAL_PDB1))
    memory.write_entry(_EXTERNAL_PDB1, 0, encode_table_entry(_EXTERNAL_PDB0))
    for index in range(_VRAM_SIZE // (1 << 21)):
        memory.write_entry(
            _EXTERNAL_PDB0,
            index,
            encode_leaf_entry(index * (1 << 21), VmLevel.PDB0),
        )
    tables = (_ROOT, _EXTERNAL_PDB1, _EXTERNAL_PDB0)
    before = {table: _snapshot(memory, table) for table in tables}

    with pytest.raises(AmdScratchMappingError, match="No contiguous scratch gap"):
        _plan(memory)

    assert {table: _snapshot(memory, table) for table in tables} == before


def test_cycle_is_rejected_without_modifying_borrowed_tables() -> None:
    memory = FakePageTableMemory()
    memory.write_entry(_ROOT, 0, encode_table_entry(_EXTERNAL_PDB1))
    memory.write_entry(_EXTERNAL_PDB1, 0, encode_table_entry(_ROOT))
    before = {table: _snapshot(memory, table) for table in (_ROOT, _EXTERNAL_PDB1)}

    with pytest.raises(AmdScratchMappingError, match="Cycle"):
        _plan(memory)

    assert {table: _snapshot(memory, table) for table in before} == before


def test_borrowed_table_outside_accessible_vram_is_rejected() -> None:
    memory = FakePageTableMemory()
    memory.write_entry(_ROOT, 0, encode_table_entry(_VRAM_SIZE))

    with pytest.raises(AmdScratchMappingError, match="outside aligned accessible VRAM"):
        _plan(memory)


def test_unaligned_borrowed_root_is_rejected() -> None:
    memory = FakePageTableMemory()

    with pytest.raises(AmdScratchMappingError, match="outside aligned accessible VRAM"):
        _plan(memory, root=1)


def test_root_leaf_depth_violation_is_rejected() -> None:
    memory = FakePageTableMemory()
    memory.write_entry(_ROOT, 0, encode_leaf_entry(0, VmLevel.PDB1))

    with pytest.raises(AmdScratchMappingError, match="root entry cannot be a leaf"):
        _plan(memory)


def test_phys_leaf_outside_vram_is_rejected() -> None:
    memory = FakePageTableMemory()
    memory.write_entry(_ROOT, 0, encode_table_entry(_EXTERNAL_PDB1))
    memory.write_entry(_EXTERNAL_PDB1, 0, encode_leaf_entry(1 << 30, VmLevel.PDB1))

    with pytest.raises(AmdScratchMappingError, match="outside aligned VRAM"):
        _plan(memory)


def test_nonfresh_root_entry_fails_before_allocation_or_flushes() -> None:
    memory = FakePageTableMemory()
    root_index = page_index(SCRATCH_VIRTUAL_ADDRESS, VmLevel.ROOT)
    memory.write_entry(_ROOT, root_index, encode_table_entry(_EXTERNAL_PDB1))
    carve_out = _plan(memory)
    before = _snapshot(memory, _ROOT)
    events: list[str] = []

    with pytest.raises(AmdScratchMappingError, match="fresh root entry"):
        _controller(memory, carve_out, events).run()

    assert _snapshot(memory, _ROOT) == before
    assert events == []


@pytest.mark.parametrize(
    ("failed_flush", "expected_events"),
    [("gc", ["gc"]), ("mm", ["gc", "mm"])],
)
def test_flush_failure_preserves_root_and_orders_cleanup(
    failed_flush: str,
    expected_events: list[str],
) -> None:
    memory = FakePageTableMemory()
    carve_out = _plan(memory)
    before = _snapshot(memory, _ROOT)
    events: list[str] = []

    def gc_flush() -> None:
        events.append("gc")
        if failed_flush == "gc":
            msg = "GC flush failed"
            raise RuntimeError(msg)

    def mm_flush() -> None:
        events.append("mm")
        if failed_flush == "mm":
            msg = "MM flush failed"
            raise RuntimeError(msg)

    controller = AmdScratchMappingController(
        memory,
        carve_out,
        root_physical_address=_ROOT,
        gc_flush=gc_flush,
        mm_flush=mm_flush,
    )
    with pytest.raises(RuntimeError, match="flush failed"):
        controller.run()

    assert _snapshot(memory, _ROOT) == before
    assert events == expected_events


class _FailOnceReadMemory:
    def __init__(self, memory: PageTableMemory, fail_on_read: int) -> None:
        self._memory = memory
        self._fail_on_read = fail_on_read
        self._reads = 0

    def read_entry(self, table_physical_address: int, index: int) -> int:
        self._reads += 1
        if self._reads == self._fail_on_read:
            msg = "injected walk failure"
            raise RuntimeError(msg)
        return self._memory.read_entry(table_physical_address, index)

    def write_entry(self, table_physical_address: int, index: int, value: int) -> None:
        self._memory.write_entry(table_physical_address, index, value)

    def write_entries(
        self,
        table_physical_address: int,
        start_index: int,
        values: "Sequence[int]",
    ) -> None:
        self._memory.write_entries(table_physical_address, start_index, values)

    def zero_table(self, table_physical_address: int) -> None:
        self._memory.zero_table(table_physical_address)

    def read_table(self, table_physical_address: int) -> tuple[int, ...]:
        self._reads += 1
        if self._reads == self._fail_on_read:
            msg = "injected walk failure"
            raise RuntimeError(msg)
        return self._memory.read_table(table_physical_address)


def test_walk_failure_still_unmaps_flushes_and_restores_root() -> None:
    backing = FakePageTableMemory()
    carve_out = _plan(backing)
    before = _snapshot(backing, _ROOT)
    memory = _FailOnceReadMemory(backing, fail_on_read=6)
    events: list[str] = []

    with pytest.raises(RuntimeError, match="injected walk failure"):
        _controller(memory, carve_out, events).run()

    assert _snapshot(backing, _ROOT) == before
    assert events == ["gc", "mm"]

    backing.write_entry(_ROOT, 0, encode_table_entry(_EXTERNAL_PDB1))
    with pytest.raises(RuntimeError, match="injected walk failure"):
        _plan(_FailOnceReadMemory(backing, fail_on_read=2))


def test_carve_out_over_five_table_borrowed_tree_issues_exact_five_reads() -> None:
    raw_session = _SparseBarSession()
    bars = (PciBarInfo(0, 0, _VRAM_SIZE, prefetch=True, is_64bit=True),)
    setup_memory = get_bar0_page_table_memory(raw_session, bars)
    candidate_table = SCRATCH_PHYSICAL_BASE + PAGE_TABLE_SIZE
    tables = (_ROOT, _EXTERNAL_PDB1, _EXTERNAL_PDB0, _EXTERNAL_PTB, candidate_table)
    for parent, child in zip(
        (_ROOT, _EXTERNAL_PDB1, _EXTERNAL_PDB0),
        (_EXTERNAL_PDB1, _EXTERNAL_PDB0, _EXTERNAL_PTB),
        strict=True,
    ):
        setup_memory.write_entry(parent, 0, encode_table_entry(child))
    setup_memory.write_entry(_ROOT, 1, encode_table_entry(candidate_table))
    setup_memory.write_entry(_EXTERNAL_PTB, 1, encode_leaf_entry(0x60_0000, VmLevel.PTB))
    setup_memory.write_entry(
        _EXTERNAL_PTB,
        2,
        encode_leaf_entry(0x40_0000, VmLevel.PTB, address_space=AddressSpace.SYS),
    )
    setup_memory.write_entry(_EXTERNAL_PDB0, 1, encode_leaf_entry(0x80_0000, VmLevel.PDB0))

    counters = StreamCounters()
    counted_session = CountingSession(raw_session, counters)
    counted_memory = get_bar0_page_table_memory(counted_session, bars)

    carve_out = _plan(counted_memory)

    assert counters.usb_reads == 5
    assert counters.usb_bytes_read == 5 * PAGE_TABLE_SIZE
    assert counters.usb_writes == 0
    assert counters.usb_bytes_written == 0
    assert carve_out.table_physical_ranges == tuple(
        AmdPhysicalRange(table, PAGE_TABLE_SIZE) for table in sorted(tables)
    )
    assert carve_out.mapped_physical_ranges == (
        AmdPhysicalRange(0x60_0000, PAGE_TABLE_SIZE),
        AmdPhysicalRange(0x80_0000, 1 << 21),
    )
