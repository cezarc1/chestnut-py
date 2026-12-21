from dataclasses import dataclass
from typing import TYPE_CHECKING

from chestnut_pci.errors import ChestnutError
from chestnut_pci.pci import setup_pci_bars
from chestnut_runtime.amd_bar_memory import get_bar0_page_table_memory
from chestnut_runtime.amd_page_tables import (
    PAGE_TABLE_SIZE,
    MappingRecord,
    PageTableManager,
    PageTableMemory,
    PageWalk,
    leaf_size,
)
from chestnut_runtime.amd_tlb import flush_mm_tlb, read_vmid0_state
from chestnut_runtime.amd_vm import VmLevel, page_index
from chestnut_runtime.memory import TLSFAllocator

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from chestnut_pci.pci import PciBarInfo
    from chestnut_pci.usb_session import PciTransport
    from chestnut_runtime.amd_discovery import AmdDiscovery

SCRATCH_PHYSICAL_BASE = 3 << 20
SCRATCH_TOP_RESERVED_SIZE = 64 << 20
SCRATCH_MINIMUM_FREE_RANGE_SIZE = 1 << 20
SCRATCH_VIRTUAL_ADDRESS = 0x0000_7000_0000_0000

_PHYSICAL_ADDRESS_MASK = 0x0000FFFFFFFFF000
_ENTRY_VALID = 1 << 0
_ENTRY_SYSTEM = 1 << 1
_ENTRY_LEAF = 1 << 63
_LEVELS = (VmLevel.ROOT, VmLevel.PDB1, VmLevel.PDB0, VmLevel.PTB)


class AmdScratchMappingError(ChestnutError):
    pass


@dataclass(frozen=True, slots=True)
class AmdPhysicalRange:
    physical_address: int
    size: int

    @property
    def end(self) -> int:
        return self.physical_address + self.size


@dataclass(frozen=True, slots=True)
class ScratchFreeRange:
    physical_address: int
    size: int

    @property
    def end(self) -> int:
        return self.physical_address + self.size


@dataclass(frozen=True, slots=True)
class ScratchCarveOut:
    table_physical_ranges: tuple[AmdPhysicalRange, ...]
    mapped_physical_ranges: tuple[AmdPhysicalRange, ...]
    free_ranges: tuple[ScratchFreeRange, ...]
    selected_free_range: ScratchFreeRange


class _OwnershipScanner:
    def __init__(self, memory: PageTableMemory, vram_size: int, accessible_size: int) -> None:
        self._memory = memory
        self._vram_size = vram_size
        self._accessible_size = accessible_size
        self._table_ranges: list[AmdPhysicalRange] = []
        self._mapped_ranges: list[AmdPhysicalRange] = []
        self._visited: dict[int, VmLevel] = {}
        self._active: set[int] = set()

    def scan(
        self, root_physical_address: int
    ) -> tuple[list[AmdPhysicalRange], list[AmdPhysicalRange]]:
        self._scan_table(root_physical_address, VmLevel.ROOT)
        tables = sorted(
            self._table_ranges,
            key=lambda occupied: occupied.physical_address,
        )
        mappings = sorted(
            self._mapped_ranges,
            key=lambda occupied: (occupied.physical_address, occupied.size),
        )
        return tables, mappings

    def _check_table(self, table_physical_address: int, level: VmLevel) -> bool:
        if level not in _LEVELS:
            msg = f"Borrowed page table exceeds the four-level depth at {level!r}"
            raise AmdScratchMappingError(msg)
        if table_physical_address in self._active:
            msg = f"Cycle in borrowed page tables at 0x{table_physical_address:X}"
            raise AmdScratchMappingError(msg)
        previous_level = self._visited.get(table_physical_address)
        if previous_level is not None and previous_level is not level:
            msg = (
                f"Borrowed table 0x{table_physical_address:X} appears at both "
                f"{previous_level!r} and {level!r}"
            )
            raise AmdScratchMappingError(msg)
        if (
            table_physical_address < 0
            or table_physical_address % PAGE_TABLE_SIZE
            or table_physical_address + PAGE_TABLE_SIZE > self._accessible_size
        ):
            msg = (
                f"Borrowed {level!r} table at 0x{table_physical_address:X} is outside "
                f"aligned accessible VRAM size 0x{self._accessible_size:X}"
            )
            raise AmdScratchMappingError(msg)
        return previous_level is not None

    def _record_leaf(self, value: int, physical_address: int, level: VmLevel) -> None:
        if level is VmLevel.ROOT:
            msg = "A borrowed PDB2 root entry cannot be a leaf"
            raise AmdScratchMappingError(msg)
        if value & _ENTRY_SYSTEM:
            return
        size = leaf_size(level)
        if physical_address % PAGE_TABLE_SIZE or physical_address + size > self._vram_size:
            msg = (
                f"PHYS leaf at 0x{physical_address:X} with size 0x{size:X} "
                f"is outside aligned VRAM size 0x{self._vram_size:X}"
            )
            raise AmdScratchMappingError(msg)
        self._mapped_ranges.append(AmdPhysicalRange(physical_address, size))

    def _scan_table(self, table_physical_address: int, level: VmLevel) -> None:
        if self._check_table(table_physical_address, level):
            return
        self._visited[table_physical_address] = level
        self._active.add(table_physical_address)
        self._table_ranges.append(AmdPhysicalRange(table_physical_address, PAGE_TABLE_SIZE))
        try:
            for value in self._memory.read_table(table_physical_address):
                if not value & _ENTRY_VALID:
                    continue
                physical_address = value & _PHYSICAL_ADDRESS_MASK
                is_leaf = level is VmLevel.PTB or bool(value & _ENTRY_LEAF)
                if not is_leaf:
                    self._scan_table(physical_address, _LEVELS[level.value + 1])
                else:
                    self._record_leaf(value, physical_address, level)
        finally:
            self._active.remove(table_physical_address)


def _merged_exclusions(
    occupied_ranges: tuple[AmdPhysicalRange, ...],
    candidate_start: int,
    candidate_end: int,
) -> list[AmdPhysicalRange]:
    clipped = []
    for occupied in occupied_ranges:
        start = max(candidate_start, occupied.physical_address)
        end = min(candidate_end, occupied.end)
        if start < end:
            clipped.append(AmdPhysicalRange(start, end - start))
    clipped.sort(key=lambda occupied: occupied.physical_address)

    merged: list[AmdPhysicalRange] = []
    for occupied in clipped:
        if merged and occupied.physical_address <= merged[-1].end:
            previous = merged[-1]
            end = max(previous.end, occupied.end)
            merged[-1] = AmdPhysicalRange(
                previous.physical_address, end - previous.physical_address
            )
        else:
            merged.append(occupied)
    return merged


def plan_amd_scratch_carve_out(
    memory: PageTableMemory,
    root_physical_address: int,
    *,
    vram_size: int,
    bar0_size: int,
    minimum_size_bytes: int = SCRATCH_MINIMUM_FREE_RANGE_SIZE,
) -> ScratchCarveOut:
    if vram_size <= 0 or bar0_size <= 0:
        msg = f"VRAM and BAR0 sizes must be positive, got 0x{vram_size:X} and 0x{bar0_size:X}"
        raise AmdScratchMappingError(msg)
    if minimum_size_bytes <= 0:
        msg = f"minimum_size_bytes must be positive, got {minimum_size_bytes}"
        raise AmdScratchMappingError(msg)
    accessible_size = min(vram_size, bar0_size)
    tables, mappings = _OwnershipScanner(memory, vram_size, accessible_size).scan(
        root_physical_address
    )

    candidate_start = SCRATCH_PHYSICAL_BASE
    candidate_end = min(bar0_size, vram_size - SCRATCH_TOP_RESERVED_SIZE)
    exclusions = _merged_exclusions((*tables, *mappings), candidate_start, candidate_end)
    free_ranges: list[ScratchFreeRange] = []
    cursor = candidate_start
    for excluded in exclusions:
        if cursor < excluded.physical_address:
            size = excluded.physical_address - cursor
            if size >= minimum_size_bytes:
                free_ranges.append(ScratchFreeRange(cursor, size))
        cursor = max(cursor, excluded.end)
    if cursor < candidate_end:
        size = candidate_end - cursor
        if size >= minimum_size_bytes:
            free_ranges.append(ScratchFreeRange(cursor, size))
    if not free_ranges:
        msg = (
            "No contiguous scratch gap of at least "
            f"0x{minimum_size_bytes:X} bytes remains after excluding "
            "the first 3 MiB, top 64 MiB, page tables, and PHYS mappings"
        )
        raise AmdScratchMappingError(msg)

    return ScratchCarveOut(
        table_physical_ranges=tuple(tables),
        mapped_physical_ranges=tuple(mappings),
        free_ranges=tuple(free_ranges),
        selected_free_range=free_ranges[0],
    )


@dataclass(frozen=True, slots=True)
class ScratchMappingResult:
    root_physical_address: int
    carve_out: ScratchCarveOut
    mapping: MappingRecord
    walk: PageWalk
    remaining_table_physical_addresses: tuple[int, ...]


class AmdScratchMappingController:
    def __init__(  # noqa: PLR0913
        self,
        memory: PageTableMemory,
        carve_out: ScratchCarveOut,
        *,
        root_physical_address: int,
        gc_flush: "Callable[[], None] | None" = None,
        mm_flush: "Callable[[], None]",
        virtual_address: int = SCRATCH_VIRTUAL_ADDRESS,
    ) -> None:
        self._memory = memory
        self._carve_out = carve_out
        selected = carve_out.selected_free_range
        self._allocator = TLSFAllocator(
            selected.size,
            base=selected.physical_address,
            block_size=PAGE_TABLE_SIZE,
        )
        self._root_physical_address = root_physical_address
        self._gc_flush = gc_flush
        self._mm_flush = mm_flush
        self._virtual_address = virtual_address

    def _flush(self) -> None:
        if self._gc_flush is not None:
            self._gc_flush()
        self._mm_flush()

    def run(self) -> ScratchMappingResult:
        manager = PageTableManager(
            self._memory,
            self._allocator,
            flush=self._flush,
            root_physical_address=self._root_physical_address,
        )
        root_end = self._root_physical_address + PAGE_TABLE_SIZE
        allocator_end = self._allocator.base + self._allocator.size
        if self._root_physical_address < allocator_end and self._allocator.base < root_end:
            msg = "VMID0 root table overlaps the scratch physical allocator"
            raise AmdScratchMappingError(msg)

        root_index = page_index(self._virtual_address, VmLevel.ROOT)
        if self._memory.read_entry(self._root_physical_address, root_index):
            msg = (
                f"Scratch virtual address 0x{self._virtual_address:X} does not have "
                "a fresh root entry"
            )
            raise AmdScratchMappingError(msg)

        payload_address = self._allocator.alloc(PAGE_TABLE_SIZE, align=PAGE_TABLE_SIZE)
        try:
            try:
                mapping = manager.map_page(
                    self._virtual_address,
                    payload_address,
                    VmLevel.PTB,
                )
                walk = manager.walk(self._virtual_address)
            finally:
                if manager.mappings:
                    manager.unmap(self._virtual_address)
        except Exception:
            if not manager.mappings:
                self._allocator.free(payload_address)
            raise
        self._allocator.free(payload_address)
        return ScratchMappingResult(
            root_physical_address=self._root_physical_address,
            carve_out=self._carve_out,
            mapping=mapping,
            walk=walk,
            remaining_table_physical_addresses=manager.table_physical_addresses,
        )


def run_amd_scratch_mapping(
    session: "PciTransport",
    discovery: "AmdDiscovery",
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
    virtual_address: int = SCRATCH_VIRTUAL_ADDRESS,
    timeout: float = 1.0,
) -> ScratchMappingResult:
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    state = read_vmid0_state(session, discovery, bars=prepared_bars)
    memory = get_bar0_page_table_memory(session, prepared_bars)
    root_physical_address = state.mm_base & _PHYSICAL_ADDRESS_MASK
    carve_out = plan_amd_scratch_carve_out(
        memory,
        root_physical_address,
        vram_size=discovery.vram_size,
        bar0_size=memory.region.bar.size,
    )
    controller = AmdScratchMappingController(
        memory,
        carve_out,
        root_physical_address=root_physical_address,
        mm_flush=lambda: flush_mm_tlb(
            session,
            discovery,
            bars=prepared_bars,
            timeout=timeout,
        ),
        virtual_address=virtual_address,
    )
    return controller.run()
