from bisect import bisect_left, bisect_right, insort
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from chestnut_runtime.amd_vm import (
    VIRTUAL_ADDRESS_BASE,
    VIRTUAL_ADDRESS_LIMIT,
    AddressSpace,
    VmLevel,
    encode_leaf_entry,
    encode_table_entry,
    page_index,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from chestnut_runtime.memory import TLSFAllocator

PAGE_TABLE_SIZE = 1 << 12
PAGE_TABLE_ENTRIES = PAGE_TABLE_SIZE // 8

_PHYSICAL_ADDRESS_MASK = 0x0000FFFFFFFFF000
_ENTRY_VALID = 1 << 0
_ENTRY_LEAF = 1 << 63
_ENTRY_VALUE_MAX = (1 << 64) - 1
_MAX_FRAGMENT = 0x1F
_LEVELS = (VmLevel.ROOT, VmLevel.PDB1, VmLevel.PDB0, VmLevel.PTB)


class PageTableError(Exception):
    pass


class PageTableAlignmentError(PageTableError, ValueError):
    pass


class MappingExistsError(PageTableError):
    def __init__(self, virtual_address: int, existing: "MappingRecord") -> None:
        self.virtual_address = virtual_address
        self.existing = existing
        super().__init__(
            f"Virtual address 0x{virtual_address:X} overlaps mapping at "
            f"0x{existing.virtual_address:X} with size 0x{existing.size:X}"
        )


class MappingNotFoundError(PageTableError, LookupError):
    def __init__(self, virtual_address: int) -> None:
        self.virtual_address = virtual_address
        super().__init__(f"Virtual address 0x{virtual_address:X} is not mapped")


class PageTableMemory(Protocol):
    def read_entry(self, table_physical_address: int, index: int) -> int: ...

    def write_entry(self, table_physical_address: int, index: int, value: int) -> None: ...

    def write_entries(
        self,
        table_physical_address: int,
        start_index: int,
        values: "Sequence[int]",
    ) -> None: ...

    def zero_table(self, table_physical_address: int) -> None: ...

    def read_table(self, table_physical_address: int) -> tuple[int, ...]: ...


def _validate_entries_slice(
    table_physical_address: int,
    start_index: int,
    values: "Sequence[int]",
) -> tuple[int, ...]:
    if table_physical_address < 0 or table_physical_address % PAGE_TABLE_SIZE:
        msg = f"Table physical address 0x{table_physical_address:X} is not 4 KiB aligned"
        raise PageTableAlignmentError(msg)
    if (
        isinstance(start_index, bool)
        or not isinstance(start_index, int)
        or not 0 <= start_index <= PAGE_TABLE_ENTRIES
    ):
        msg = f"Page-table start index {start_index!r} is outside 0..{PAGE_TABLE_ENTRIES}"
        raise PageTableError(msg)
    entries = tuple(values)
    if start_index + len(entries) > PAGE_TABLE_ENTRIES:
        msg = (
            f"Page-table entry span {start_index}..{start_index + len(entries)} "
            f"exceeds {PAGE_TABLE_ENTRIES}"
        )
        raise PageTableError(msg)
    for value in entries:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value <= _ENTRY_VALUE_MAX
        ):
            msg = f"Page-table entry value {value!r} does not fit in 64 bits"
            raise PageTableError(msg)
    return entries


class FakePageTableMemory:
    def __init__(self) -> None:
        self._entries: dict[int, int] = {}

    @staticmethod
    def _check_table_address(table_physical_address: int) -> None:
        if table_physical_address < 0 or table_physical_address % PAGE_TABLE_SIZE:
            msg = f"Table physical address 0x{table_physical_address:X} is not 4 KiB aligned"
            raise PageTableAlignmentError(msg)

    @classmethod
    def _offset(cls, table_physical_address: int, index: int) -> int:
        cls._check_table_address(table_physical_address)
        if not 0 <= index < PAGE_TABLE_ENTRIES:
            msg = f"Page-table entry index {index} is outside 0..{PAGE_TABLE_ENTRIES - 1}"
            raise PageTableError(msg)
        return table_physical_address + index * 8

    def read_entry(self, table_physical_address: int, index: int) -> int:
        return self._entries.get(self._offset(table_physical_address, index), 0)

    def write_entry(self, table_physical_address: int, index: int, value: int) -> None:
        if not 0 <= value <= _ENTRY_VALUE_MAX:
            msg = f"Page-table entry value 0x{value:X} does not fit in 64 bits"
            raise PageTableError(msg)
        offset = self._offset(table_physical_address, index)
        if value == 0:
            self._entries.pop(offset, None)
        else:
            self._entries[offset] = value

    def write_entries(
        self,
        table_physical_address: int,
        start_index: int,
        values: "Sequence[int]",
    ) -> None:
        entries = _validate_entries_slice(table_physical_address, start_index, values)
        for index, value in enumerate(entries, start=start_index):
            offset = table_physical_address + index * 8
            if value == 0:
                self._entries.pop(offset, None)
            else:
                self._entries[offset] = value

    def zero_table(self, table_physical_address: int) -> None:
        self._check_table_address(table_physical_address)
        for index in range(PAGE_TABLE_ENTRIES):
            self._entries.pop(table_physical_address + index * 8, None)

    def read_table(self, table_physical_address: int) -> tuple[int, ...]:
        self._check_table_address(table_physical_address)
        return tuple(
            self._entries.get(table_physical_address + index * 8, 0)
            for index in range(PAGE_TABLE_ENTRIES)
        )


def leaf_size(level: VmLevel) -> int:
    if level is VmLevel.PTB:
        return 1 << 12
    if level is VmLevel.PDB0:
        return 1 << 21
    if level is VmLevel.PDB1:
        return 1 << 30
    msg = f"VM level {level!r} cannot contain a gfx1200 leaf mapping"
    raise PageTableError(msg)


@dataclass(frozen=True, slots=True)
class MappingRecord:
    virtual_address: int
    physical_address: int
    level: VmLevel
    address_space: AddressSpace
    uncached: bool = False
    snooped: bool = False
    fragment: int = 0

    @property
    def size(self) -> int:
        return leaf_size(self.level)


@dataclass(frozen=True, slots=True)
class PageTableEntry:
    level: VmLevel
    table_physical_address: int
    index: int
    value: int

    @property
    def physical_address(self) -> int:
        return self.value & _PHYSICAL_ADDRESS_MASK


@dataclass(frozen=True, slots=True)
class PageWalk:
    virtual_address: int
    physical_address: int
    mapping: MappingRecord
    entries: tuple[PageTableEntry, ...]


class PageTableManager:
    def __init__(
        self,
        memory: PageTableMemory,
        allocator: "TLSFAllocator",
        *,
        flush: "Callable[[], None]",
        root_physical_address: int | None = None,
    ) -> None:
        self._memory = memory
        self._allocator = allocator
        self._flush = flush
        self._mappings: dict[int, MappingRecord] = {}
        self._sorted_vas: list[int] = []
        self._table_addresses: set[int] = set()
        # Borrowed root_physical_address stays uncached so shared/firmware root entries read live;
        # _owned_parent_entries caches only directory links pointing to owned child tables.
        self._owned_tables: dict[int, list[int]] = {}
        self._owned_parent_entries: dict[tuple[int, int], int] = {}
        self._quarantined = False
        if root_physical_address is None:
            self._root_physical_address = self._allocate_table()
        else:
            self._check_physical_address(root_physical_address, PAGE_TABLE_SIZE)
            self._root_physical_address = root_physical_address
            self._table_addresses.add(root_physical_address)

    @property
    def root_physical_address(self) -> int:
        return self._root_physical_address

    @property
    def quarantined(self) -> bool:
        return self._quarantined

    @property
    def mappings(self) -> tuple[MappingRecord, ...]:
        return tuple(self._mappings[va] for va in self._sorted_vas)

    @property
    def table_physical_addresses(self) -> tuple[int, ...]:
        return tuple(sorted(self._table_addresses))

    def _allocate_table(self) -> int:
        address = self._allocator.alloc(PAGE_TABLE_SIZE, align=PAGE_TABLE_SIZE)
        if address > _PHYSICAL_ADDRESS_MASK:
            self._allocator.free(address)
            msg = f"Page-table physical address 0x{address:X} exceeds the gfx1200 address mask"
            raise PageTableError(msg)
        self._table_addresses.add(address)
        try:
            self._memory.zero_table(address)
        except Exception:
            self._table_addresses.remove(address)
            self._allocator.free(address)
            raise
        self._owned_tables[address] = [0] * PAGE_TABLE_ENTRIES
        return address

    def _read_cached_entry(
        self,
        table_address: int,
        index: int,
        *,
        unowned_cache: dict[tuple[int, int], int] | None = None,
    ) -> int:
        cached = self._owned_tables.get(table_address)
        if cached is not None:
            return cached[index]
        key = (table_address, index)
        owned_link = self._owned_parent_entries.get(key)
        if owned_link is not None:
            return owned_link
        if unowned_cache is not None:
            prior = unowned_cache.get(key)
            if prior is not None:
                return prior
            value = self._memory.read_entry(table_address, index)
            unowned_cache[key] = value
            return value
        return self._memory.read_entry(table_address, index)

    def _sync_owned_parent_link(self, table_address: int, index: int, value: int) -> None:
        key = (table_address, index)
        is_owned_dir = (
            bool(value & _ENTRY_VALID)
            and not bool(value & _ENTRY_LEAF)
            and (value & _PHYSICAL_ADDRESS_MASK) in self._owned_tables
        )
        if is_owned_dir:
            self._owned_parent_entries[key] = value
        else:
            self._owned_parent_entries.pop(key, None)

    def _write_entry(self, table_address: int, index: int, value: int) -> None:
        self._memory.write_entry(table_address, index, value)
        cached = self._owned_tables.get(table_address)
        if cached is not None:
            cached[index] = value
        else:
            self._sync_owned_parent_link(table_address, index, value)

    def _write_entries(
        self,
        table_address: int,
        start_index: int,
        values: "Sequence[int]",
    ) -> None:
        entries = tuple(values)
        self._memory.write_entries(table_address, start_index, entries)
        cached = self._owned_tables.get(table_address)
        if cached is not None:
            if entries:
                cached[start_index : start_index + len(entries)] = entries
        else:
            for offset, value in enumerate(entries):
                self._sync_owned_parent_link(table_address, start_index + offset, value)

    def _table_has_entries(self, table_address: int) -> bool:
        cached = self._owned_tables.get(table_address)
        if cached is not None:
            return any(cached)
        return any(self._memory.read_table(table_address))

    @staticmethod
    def _check_virtual_range(virtual_address: int, alignment: int, total_bytes: int) -> None:
        if virtual_address < VIRTUAL_ADDRESS_BASE:
            msg = (
                f"Virtual address {virtual_address:#x} is below VM aperture base "
                f"{VIRTUAL_ADDRESS_BASE:#x}"
            )
            raise PageTableError(msg)
        if virtual_address % alignment:
            msg = f"Virtual address 0x{virtual_address:X} is not aligned to 0x{alignment:X}"
            raise PageTableAlignmentError(msg)
        exceeds_limit = virtual_address >= VIRTUAL_ADDRESS_LIMIT
        exceeds_limit |= total_bytes > VIRTUAL_ADDRESS_LIMIT - virtual_address
        if exceeds_limit:
            msg = (
                f"Virtual range at 0x{virtual_address:X} with size 0x{total_bytes:X} "
                "exceeds 48 bits"
            )
            raise PageTableError(msg)

    @classmethod
    def _check_virtual_address(cls, virtual_address: int, size: int) -> None:
        cls._check_virtual_range(virtual_address, size, size)

    @staticmethod
    def _check_physical_range(physical_address: int, size: int, page_count: int) -> None:
        if physical_address < 0 or physical_address % size:
            msg = f"Physical address 0x{physical_address:X} is not aligned to 0x{size:X}"
            raise PageTableAlignmentError(msg)
        last_physical = physical_address + (page_count - 1) * size
        if last_physical > _PHYSICAL_ADDRESS_MASK:
            msg = f"Physical address 0x{last_physical:X} exceeds the gfx1200 address mask"
            raise PageTableError(msg)

    @classmethod
    def _check_physical_address(cls, physical_address: int, size: int) -> None:
        cls._check_physical_range(physical_address, size, 1)

    @staticmethod
    def _check_fragment_and_space(fragment: int, address_space: AddressSpace) -> None:
        if (
            isinstance(fragment, bool)
            or not isinstance(fragment, int)
            or not (0 <= fragment <= _MAX_FRAGMENT)
        ):
            msg = f"TLB fragment {fragment!r} is outside 0..{_MAX_FRAGMENT}"
            raise PageTableError(msg)
        if address_space not in (AddressSpace.PHYS, AddressSpace.SYS):
            msg = f"Unsupported address space: {address_space!r}"
            raise PageTableError(msg)

    def _find_mapping(self, virtual_address: int) -> MappingRecord | None:
        pos = bisect_right(self._sorted_vas, virtual_address) - 1
        if pos < 0:
            return None
        candidate = self._mappings[self._sorted_vas[pos]]
        if virtual_address < candidate.virtual_address + candidate.size:
            return candidate
        return None

    def _check_available(self, virtual_address: int, size: int) -> None:
        end = virtual_address + size
        idx = bisect_right(self._sorted_vas, virtual_address)
        if idx > 0:
            previous = self._mappings[self._sorted_vas[idx - 1]]
            if virtual_address < previous.virtual_address + previous.size:
                raise MappingExistsError(virtual_address, previous)
        if idx < len(self._sorted_vas):
            following = self._mappings[self._sorted_vas[idx]]
            if following.virtual_address < end:
                raise MappingExistsError(virtual_address, following)

    def _rollback_batch(
        self,
        allocated: list[tuple[PageTableEntry, int]],
        written_leaf_runs: list[tuple[int, int, int]],
    ) -> None:
        try:
            for table_address, start_index, run_len in reversed(written_leaf_runs):
                self._write_entries(table_address, start_index, (0,) * run_len)
            for parent, _ in reversed(allocated):
                self._write_entry(parent.table_physical_address, parent.index, 0)
            if written_leaf_runs or allocated:
                self._flush()
        except BaseException:
            self._quarantined = True
            raise
        for _, child_address in reversed(allocated):
            self._table_addresses.remove(child_address)
            self._owned_tables.pop(child_address, None)
            self._allocator.free(child_address)

    def _rollback_tables(self, allocated: list[tuple[PageTableEntry, int]]) -> None:
        self._rollback_batch(allocated, [])

    def _ensure_leaf_table(
        self,
        virtual_address: int,
        target_level: VmLevel,
        allocated: list[tuple[PageTableEntry, int]],
        *,
        newly_allocated_tables: set[int] | None = None,
        unowned_cache: dict[tuple[int, int], int] | None = None,
    ) -> int:
        table_address = self._root_physical_address
        for current_level in _LEVELS[: target_level.value]:
            index = page_index(virtual_address, current_level)
            value = self._read_cached_entry(
                table_address,
                index,
                unowned_cache=unowned_cache,
            )
            entry = PageTableEntry(current_level, table_address, index, value)
            if value & _ENTRY_LEAF:
                msg = f"Unexpected leaf at {current_level!r} while mapping 0x{virtual_address:X}"
                raise PageTableError(msg)
            if not value:
                child_address = self._allocate_table()
                if newly_allocated_tables is not None:
                    newly_allocated_tables.add(child_address)
                allocated.append((entry, child_address))
                value = encode_table_entry(child_address)
                self._write_entry(table_address, index, value)
                if unowned_cache is not None and table_address not in self._owned_tables:
                    unowned_cache[(table_address, index)] = value
            elif not value & _ENTRY_VALID:
                msg = f"Invalid table entry 0x{value:X} at {current_level!r}"
                raise PageTableError(msg)
            table_address = value & _PHYSICAL_ADDRESS_MASK
        return table_address

    def _install_leaf(
        self, record: MappingRecord, allocated: list[tuple[PageTableEntry, int]]
    ) -> None:
        table_address = self._ensure_leaf_table(
            record.virtual_address,
            record.level,
            allocated,
        )
        index = page_index(record.virtual_address, record.level)
        if self._read_cached_entry(table_address, index):
            msg = f"Leaf at 0x{record.virtual_address:X} is already occupied"
            raise PageTableError(msg)
        value = encode_leaf_entry(
            record.physical_address,
            record.level,
            address_space=record.address_space,
            uncached=record.uncached,
            snooped=record.snooped,
            fragment=record.fragment,
        )
        self._write_entry(table_address, index, value)

    def _check_leaf_slots_empty(
        self,
        table_address: int,
        start_index: int,
        run_len: int,
        run_va: int,
        step: int,
    ) -> None:
        cached = self._owned_tables.get(table_address)
        if cached is not None:
            window: Sequence[int] = cached[start_index : start_index + run_len]
        elif run_len == 1:
            window = (self._memory.read_entry(table_address, start_index),)
        else:
            full_table = self._memory.read_table(table_address)
            window = full_table[start_index : start_index + run_len]
        if any(window):
            occupied_offset = next(idx for idx, val in enumerate(window) if val)
            msg = f"Leaf at 0x{run_va + occupied_offset * step:X} is already occupied"
            raise PageTableError(msg)

    def _install_leaf_runs(  # noqa: PLR0913
        self,
        virtual_address: int,
        physical_address: int,
        page_count: int,
        level: VmLevel,
        *,
        size: int,
        address_space: AddressSpace,
        uncached: bool,
        snooped: bool,
        fragment: int,
        allocated: list[tuple[PageTableEntry, int]],
        written_leaf_runs: list[tuple[int, int, int]],
    ) -> None:
        newly_allocated_tables: set[int] = set()
        unowned_cache: dict[tuple[int, int], int] = {}
        offset_pages = 0
        while offset_pages < page_count:
            run_va = virtual_address + offset_pages * size
            run_pa = physical_address + offset_pages * size
            start_index = page_index(run_va, level)
            run_len = min(page_count - offset_pages, PAGE_TABLE_ENTRIES - start_index)
            table_address = self._ensure_leaf_table(
                run_va,
                level,
                allocated,
                newly_allocated_tables=newly_allocated_tables,
                unowned_cache=unowned_cache,
            )
            self._check_leaf_slots_empty(table_address, start_index, run_len, run_va, size)
            leaf_values = tuple(
                encode_leaf_entry(
                    run_pa + page_offset * size,
                    level,
                    address_space=address_space,
                    uncached=uncached,
                    snooped=snooped,
                    fragment=fragment,
                )
                for page_offset in range(run_len)
            )
            if table_address not in newly_allocated_tables:
                written_leaf_runs.append((table_address, start_index, run_len))
            self._write_entries(table_address, start_index, leaf_values)
            offset_pages += run_len

    def map_page(  # noqa: PLR0913
        self,
        virtual_address: int,
        physical_address: int,
        level: VmLevel,
        *,
        address_space: AddressSpace = AddressSpace.PHYS,
        uncached: bool = False,
        snooped: bool = False,
        fragment: int = 0,
    ) -> MappingRecord:
        size = leaf_size(level)
        self._check_virtual_address(virtual_address, size)
        self._check_physical_address(physical_address, size)
        self._check_fragment_and_space(fragment, address_space)
        self._check_available(virtual_address, size)
        record = MappingRecord(
            virtual_address=virtual_address,
            physical_address=physical_address,
            level=level,
            address_space=address_space,
            uncached=uncached,
            snooped=snooped,
            fragment=fragment,
        )

        allocated: list[tuple[PageTableEntry, int]] = []
        try:
            self._install_leaf(record, allocated)
        except Exception:
            self._rollback_tables(allocated)
            raise
        insort(self._sorted_vas, virtual_address)
        self._mappings[virtual_address] = record
        return record

    def map_pages(  # noqa: PLR0913
        self,
        virtual_address: int,
        physical_address: int,
        page_count: int,
        level: VmLevel,
        *,
        address_space: AddressSpace = AddressSpace.PHYS,
        uncached: bool = False,
        snooped: bool = False,
        fragment: int = 0,
    ) -> tuple[MappingRecord, ...]:
        size = leaf_size(level)
        if isinstance(page_count, bool) or not isinstance(page_count, int) or page_count < 0:
            msg = f"page_count must be a non-negative integer, got {page_count!r}"
            raise PageTableError(msg)
        self._check_fragment_and_space(fragment, address_space)
        if page_count == 0:
            return ()

        total_bytes = page_count * size
        self._check_virtual_range(virtual_address, size, total_bytes)
        self._check_physical_range(physical_address, size, page_count)
        self._check_available(virtual_address, total_bytes)

        allocated: list[tuple[PageTableEntry, int]] = []
        written_leaf_runs: list[tuple[int, int, int]] = []
        try:
            self._install_leaf_runs(
                virtual_address,
                physical_address,
                page_count,
                level,
                size=size,
                address_space=address_space,
                uncached=uncached,
                snooped=snooped,
                fragment=fragment,
                allocated=allocated,
                written_leaf_runs=written_leaf_runs,
            )
        except Exception:
            self._rollback_batch(allocated, written_leaf_runs)
            raise

        records = tuple(
            MappingRecord(
                virtual_address=virtual_address + page_offset * size,
                physical_address=physical_address + page_offset * size,
                level=level,
                address_space=address_space,
                uncached=uncached,
                snooped=snooped,
                fragment=fragment,
            )
            for page_offset in range(page_count)
        )
        insert_at = bisect_left(self._sorted_vas, virtual_address)
        self._sorted_vas[insert_at:insert_at] = [record.virtual_address for record in records]
        for record in records:
            self._mappings[record.virtual_address] = record
        return records

    def _walk(
        self,
        virtual_address: int,
        *,
        use_cache: bool,
        unowned_cache: dict[tuple[int, int], int] | None = None,
    ) -> PageWalk:
        if not VIRTUAL_ADDRESS_BASE <= virtual_address < VIRTUAL_ADDRESS_LIMIT:
            msg = (
                f"Virtual address {virtual_address:#x} is outside VM aperture "
                f"[{VIRTUAL_ADDRESS_BASE:#x}, {VIRTUAL_ADDRESS_LIMIT:#x})"
            )
            raise PageTableError(msg)

        table_address = self._root_physical_address
        entries: list[PageTableEntry] = []
        for level in _LEVELS:
            index = page_index(virtual_address, level)
            value = (
                self._read_cached_entry(table_address, index, unowned_cache=unowned_cache)
                if use_cache
                else self._memory.read_entry(table_address, index)
            )
            entry = PageTableEntry(level, table_address, index, value)
            entries.append(entry)
            if not value & _ENTRY_VALID:
                raise MappingNotFoundError(virtual_address)
            is_leaf = level is VmLevel.PTB or bool(value & _ENTRY_LEAF)
            if not is_leaf:
                table_address = value & _PHYSICAL_ADDRESS_MASK
                continue
            if level is VmLevel.ROOT:
                msg = "A gfx1200 PDB2 root entry cannot be a leaf"
                raise PageTableError(msg)

            mapping = self._find_mapping(virtual_address)
            if mapping is None or mapping.level is not level:
                msg = (
                    f"Encountered untracked or mismatched leaf while walking 0x{virtual_address:X}"
                )
                raise PageTableError(msg)
            if entry.physical_address != mapping.physical_address:
                msg = (
                    f"Leaf physical address does not match mapping at 0x{mapping.virtual_address:X}"
                )
                raise PageTableError(msg)
            return PageWalk(
                virtual_address=virtual_address,
                physical_address=entry.physical_address + virtual_address % mapping.size,
                mapping=mapping,
                entries=tuple(entries),
            )
        msg = f"Page-table walk for 0x{virtual_address:X} did not reach a leaf"
        raise PageTableError(msg)

    def walk(self, virtual_address: int) -> PageWalk:
        # Public walk() intentionally bypasses _owned_tables to verify live backing memory.
        return self._walk(virtual_address, use_cache=False)

    def _resolve_walk_for_unmap(
        self,
        virtual_address: int,
        *,
        unowned_cache: dict[tuple[int, int], int] | None = None,
    ) -> PageWalk:
        return self._walk(virtual_address, use_cache=True, unowned_cache=unowned_cache)

    def _reclaim_empty_tables(self, entries: tuple[PageTableEntry, ...]) -> None:
        reclaimed: list[int] = []
        for depth in range(len(entries) - 1, 0, -1):
            child_address = entries[depth].table_physical_address
            is_owned_child = child_address in self._table_addresses
            is_owned_child &= child_address != self._root_physical_address
            if not is_owned_child:
                break
            if self._table_has_entries(child_address):
                break
            parent = entries[depth - 1]
            self._write_entry(parent.table_physical_address, parent.index, 0)
            reclaimed.append(child_address)
        self._flush()
        for child_address in reclaimed:
            self._table_addresses.remove(child_address)
            self._owned_tables.pop(child_address, None)
            self._allocator.free(child_address)

    def unmap(self, virtual_address: int) -> MappingRecord:
        mapping = self._find_mapping(virtual_address)
        if mapping is None:
            raise MappingNotFoundError(virtual_address)
        walked = self._resolve_walk_for_unmap(virtual_address)
        leaf = walked.entries[-1]
        self._write_entry(leaf.table_physical_address, leaf.index, 0)
        self._reclaim_empty_tables(walked.entries)
        del self._sorted_vas[bisect_left(self._sorted_vas, mapping.virtual_address)]
        del self._mappings[mapping.virtual_address]
        return mapping

    def _walk_distinct_for_unmap(
        self, virtual_addresses: "Iterable[int]"
    ) -> list[tuple[MappingRecord, PageWalk]]:
        walks: list[tuple[MappingRecord, PageWalk]] = []
        seen: set[int] = set()
        unowned_cache: dict[tuple[int, int], int] = {}
        for virtual_address in virtual_addresses:
            mapping = self._find_mapping(virtual_address)
            if mapping is None:
                raise MappingNotFoundError(virtual_address)
            if mapping.virtual_address in seen:
                msg = f"Mapping at 0x{mapping.virtual_address:X} appears twice in one unmap batch"
                raise PageTableError(msg)
            seen.add(mapping.virtual_address)
            walks.append(
                (
                    mapping,
                    self._resolve_walk_for_unmap(virtual_address, unowned_cache=unowned_cache),
                )
            )
        return walks

    def _clear_index_run(self, table_address: int, start_index: int, count: int) -> None:
        if count == 1:
            self._write_entry(table_address, start_index, 0)
        else:
            self._write_entries(table_address, start_index, (0,) * count)

    def _clear_grouped_indices(self, indices_by_table: dict[int, list[int]]) -> None:
        for table_address, indices in indices_by_table.items():
            indices.sort()
            start = indices[0]
            previous = start
            for index in indices[1:]:
                if index == previous + 1:
                    previous = index
                    continue
                self._clear_index_run(table_address, start, previous - start + 1)
                start = previous = index
            self._clear_index_run(table_address, start, previous - start + 1)

    def unmap_many(self, virtual_addresses: "Iterable[int]") -> tuple[MappingRecord, ...]:
        walks = self._walk_distinct_for_unmap(virtual_addresses)
        if not walks:
            return ()
        leaf_clears: dict[int, list[int]] = {}
        for _, walked in walks:
            leaf = walked.entries[-1]
            leaf_clears.setdefault(leaf.table_physical_address, []).append(leaf.index)
        self._clear_grouped_indices(leaf_clears)

        reclaimed: list[int] = []
        reclaimed_set: set[int] = set()
        for depth in range(max(len(walked.entries) for _, walked in walks) - 1, 0, -1):
            parents = {
                walked.entries[depth].table_physical_address: walked.entries[depth - 1]
                for _, walked in walks
                if depth < len(walked.entries)
            }
            parent_clears: dict[int, list[int]] = {}
            for child_address, parent in parents.items():
                if (
                    child_address not in self._table_addresses
                    or child_address == self._root_physical_address
                    or child_address in reclaimed_set
                    or self._table_has_entries(child_address)
                ):
                    continue
                parent_clears.setdefault(parent.table_physical_address, []).append(parent.index)
                reclaimed.append(child_address)
                reclaimed_set.add(child_address)
            self._clear_grouped_indices(parent_clears)
        self._flush()
        for mapping, _ in walks:
            del self._mappings[mapping.virtual_address]
        if not self._mappings:
            self._sorted_vas.clear()
        elif len(walks) == 1:
            del self._sorted_vas[bisect_left(self._sorted_vas, walks[0][0].virtual_address)]
        else:
            self._sorted_vas = [va for va in self._sorted_vas if va in self._mappings]
        for child_address in reclaimed:
            self._table_addresses.remove(child_address)
            self._owned_tables.pop(child_address, None)
            self._allocator.free(child_address)
        return tuple(mapping for mapping, _ in walks)

    def remap(self, virtual_address: int, physical_address: int) -> MappingRecord:
        mapping = self._find_mapping(virtual_address)
        if mapping is None:
            raise MappingNotFoundError(virtual_address)
        self._check_physical_address(physical_address, mapping.size)
        walked = self.walk(virtual_address)
        leaf = walked.entries[-1]
        value = encode_leaf_entry(
            physical_address,
            mapping.level,
            address_space=mapping.address_space,
            uncached=mapping.uncached,
            snooped=mapping.snooped,
            fragment=mapping.fragment,
        )
        self._write_entry(leaf.table_physical_address, leaf.index, value)
        self._flush()
        replacement = replace(mapping, physical_address=physical_address)
        self._mappings[mapping.virtual_address] = replacement
        return replacement
