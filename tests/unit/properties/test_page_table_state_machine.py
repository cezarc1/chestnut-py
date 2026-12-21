import unittest

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)
from typing_extensions import override

from chestnut_runtime import (
    AddressSpace,
    BlockState,
    FakePageTableMemory,
    MappingRecord,
    PageTableManager,
    TLSFAllocator,
    VmLevel,
)
from chestnut_runtime.amd_page_tables import PAGE_TABLE_SIZE, leaf_size
from chestnut_runtime.amd_vm import VIRTUAL_ADDRESS_BASE

_TABLE_BASE = 0x1000_0000
_PHYSICAL_BASE = 0x40_0000_0000
_TABLE_PAGE_COUNT = 128
_MAX_MAPPINGS = 64
_MAX_BATCH_PAGES = 32
_Event = tuple[str, int]
_Target = tuple[int, VmLevel]
_BatchTarget = tuple[int, VmLevel, int]


class _RecordingAllocator(TLSFAllocator):
    def __init__(self) -> None:
        super().__init__(
            _TABLE_PAGE_COUNT * PAGE_TABLE_SIZE,
            base=_TABLE_BASE,
            block_size=PAGE_TABLE_SIZE,
        )
        self.flush_count = 0
        self.free_calls: list[tuple[int, int]] = []
        self._allocated_at_flush: dict[int, int] = {}

    @override
    def alloc(self, req_size: int, align: int = 1) -> int:
        address = super().alloc(req_size, align)
        assert address not in self._allocated_at_flush
        self._allocated_at_flush[address] = self.flush_count
        return address

    @override
    def free(self, start: int) -> None:
        allocation_flush = self._allocated_at_flush.pop(start, None)
        assert allocation_flush is not None
        self.free_calls.append((start, allocation_flush))
        assert len(self.free_calls) == len(set(self.free_calls))
        assert self.flush_count > allocation_flush
        super().free(start)


class PageTableStateMachine(RuleBasedStateMachine):
    borrowed_root: bool = False

    def __init__(self) -> None:
        super().__init__()
        self.memory = FakePageTableMemory()
        self.allocator = _RecordingAllocator()
        self.events: list[_Event] = []
        self.model: dict[int, MappingRecord] = {}
        self.fail_flush = False
        self.poisoned = False
        self._physical_serial = 0

        def flush() -> None:
            self.events.append(("flush", 0))
            self.allocator.flush_count += 1
            if self.fail_flush:
                msg = "injected state-machine flush failure"
                raise RuntimeError(msg)

        root_addr = 0x1000 if self.borrowed_root else None
        self.manager = PageTableManager(
            self.memory,
            self.allocator,
            flush=flush,
            root_physical_address=root_addr,
        )

    def _next_physical(self, count: int = 1) -> int:
        base = _PHYSICAL_BASE + self._physical_serial * (1 << 30)
        self._physical_serial += count
        return base

    @staticmethod
    def _level_slots() -> tuple[tuple[VmLevel, tuple[int, ...]], ...]:
        pdb1_slots = tuple(VIRTUAL_ADDRESS_BASE + slot * (1 << 30) for slot in range(4))
        pdb0_slots = tuple(
            VIRTUAL_ADDRESS_BASE + (5 << 30) + (slot - 8) * (1 << 21) for slot in range(16)
        )
        ptb_slots = tuple(
            VIRTUAL_ADDRESS_BASE + (6 << 30) + (slot - 32) * PAGE_TABLE_SIZE for slot in range(64)
        )
        return (
            (VmLevel.PDB1, pdb1_slots),
            (VmLevel.PDB0, pdb0_slots),
            (VmLevel.PTB, ptb_slots),
        )

    def _available_targets(self) -> list[_Target]:
        targets: list[_Target] = []
        for level, slots in self._level_slots():
            targets.extend((va, level) for va in slots if va not in self.model)
        return targets

    def _available_batch_targets(self) -> list[_BatchTarget]:
        remaining_budget = _MAX_MAPPINGS - len(self.model)
        if remaining_budget <= 0:
            return []
        batches: list[_BatchTarget] = []
        for level, slots in self._level_slots():
            run_start = 0
            while run_start < len(slots):
                if slots[run_start] in self.model:
                    run_start += 1
                    continue
                run_end = run_start + 1
                while run_end < len(slots) and slots[run_end] not in self.model:
                    run_end += 1
                max_run = min(run_end - run_start, _MAX_BATCH_PAGES, remaining_budget)
                for index in range(run_start, run_end):
                    max_count = min(run_end - index, max_run)
                    if max_count >= 1:
                        batches.append((slots[index], level, max_count))
                run_start = run_end
        return batches

    @precondition(lambda self: not self.poisoned and len(self.model) < _MAX_MAPPINGS)
    @rule(
        data=st.data(),
        address_space=st.sampled_from((AddressSpace.PHYS, AddressSpace.SYS)),
        uncached=st.booleans(),
        snooped=st.booleans(),
        fragment=st.integers(0, 31),
    )
    def map(
        self,
        data: st.DataObject,
        address_space: AddressSpace,
        uncached: bool,
        snooped: bool,
        fragment: int,
    ) -> None:
        targets = self._available_targets()
        if not targets:
            return
        virtual_address, level = data.draw(st.sampled_from(targets))
        record = self.manager.map_page(
            virtual_address,
            self._next_physical(),
            level,
            address_space=address_space,
            uncached=uncached,
            snooped=snooped,
            fragment=fragment,
        )
        self.model[virtual_address] = record

    @precondition(lambda self: not self.poisoned and len(self.model) < _MAX_MAPPINGS)
    @rule(
        data=st.data(),
        address_space=st.sampled_from((AddressSpace.PHYS, AddressSpace.SYS)),
        uncached=st.booleans(),
        snooped=st.booleans(),
        fragment=st.integers(0, 31),
    )
    def map_pages(
        self,
        data: st.DataObject,
        address_space: AddressSpace,
        uncached: bool,
        snooped: bool,
        fragment: int,
    ) -> None:
        batches = self._available_batch_targets()
        if not batches:
            return
        virtual_address, level, max_count = data.draw(st.sampled_from(batches))
        page_count = data.draw(st.integers(1, max_count))
        physical_base = self._next_physical(page_count)
        records = self.manager.map_pages(
            virtual_address,
            physical_base,
            page_count,
            level,
            address_space=address_space,
            uncached=uncached,
            snooped=snooped,
            fragment=fragment,
        )
        assert len(records) == page_count
        size = leaf_size(level)
        for index, record in enumerate(records):
            assert record.virtual_address == virtual_address + index * size
            assert record.physical_address == physical_base + index * size
            self.model[record.virtual_address] = record

    @precondition(lambda self: not self.poisoned and bool(self.model))
    @rule(data=st.data())
    def unmap(self, data: st.DataObject) -> None:
        record = data.draw(st.sampled_from(tuple(self.model.values())))
        offset = data.draw(st.integers(0, record.size - 1))
        assert self.manager.unmap(record.virtual_address + offset) == record
        del self.model[record.virtual_address]

    @precondition(lambda self: not self.poisoned and bool(self.model))
    @rule(data=st.data())
    def unmap_many(self, data: st.DataObject) -> None:
        available = tuple(self.model.values())
        count = data.draw(st.integers(1, min(16, len(available))))
        selected = data.draw(
            st.lists(
                st.sampled_from(available),
                min_size=count,
                max_size=count,
                unique_by=lambda record: record.virtual_address,
            )
        )
        probed_addresses = [
            record.virtual_address + data.draw(st.integers(0, record.size - 1))
            for record in selected
        ]
        removed = self.manager.unmap_many(probed_addresses)
        assert removed == tuple(selected)
        for record in selected:
            del self.model[record.virtual_address]

    @precondition(lambda self: not self.poisoned and bool(self.model))
    @rule(data=st.data())
    def remap(self, data: st.DataObject) -> None:
        record = data.draw(st.sampled_from(tuple(self.model.values())))
        offset = data.draw(st.integers(0, record.size - 1))
        replacement = self.manager.remap(record.virtual_address + offset, self._next_physical())
        assert replacement.virtual_address == record.virtual_address
        assert replacement.level is record.level
        assert replacement.address_space is record.address_space
        assert replacement.uncached == record.uncached
        assert replacement.snooped == record.snooped
        assert replacement.fragment == record.fragment
        self.model[record.virtual_address] = replacement

    @precondition(lambda self: not self.poisoned and bool(self.model))
    @rule(data=st.data())
    def inject_unmap_flush_failure(self, data: st.DataObject) -> None:
        record = data.draw(st.sampled_from(tuple(self.model.values())))
        tables_before = self.manager.table_physical_addresses
        free_count = len(self.allocator.free_calls)
        self.poisoned = True
        self.fail_flush = True

        with pytest.raises(RuntimeError, match="injected state-machine flush failure"):
            self.manager.unmap(record.virtual_address)

        assert self.manager.table_physical_addresses == tables_before
        assert len(self.allocator.free_calls) == free_count
        assert self.events[-1] == ("flush", 0)

    @precondition(lambda self: self.poisoned)
    @rule()
    def verify_quarantine(self) -> None:
        tables = self.manager.table_physical_addresses
        events = list(self.events)
        free_count = len(self.allocator.free_calls)
        expected = tuple(sorted(self.model.values(), key=lambda record: record.virtual_address))
        assert self.manager.mappings == expected
        assert self.manager.table_physical_addresses == tables
        assert self.events == events
        assert len(self.allocator.free_calls) == free_count

    @invariant()
    def mappings_and_walks_match_model(self) -> None:
        if self.poisoned:
            return
        expected = tuple(sorted(self.model.values(), key=lambda record: record.virtual_address))
        assert self.manager.mappings == expected
        for record in expected:
            walked = self.manager.walk(record.virtual_address + record.size - 1)
            assert walked.mapping == record
            assert walked.physical_address == record.physical_address + record.size - 1

    @invariant()
    def table_pages_are_unique_live_and_nonempty(self) -> None:
        tables = self.manager.table_physical_addresses
        allocated = {
            block.address for block in self.allocator.blocks if block.state is BlockState.ALLOCATED
        }
        expected_allocated = (
            set(tables) - {self.manager.root_physical_address}
            if self.borrowed_root
            else set(tables)
        )
        assert allocated == expected_allocated
        assert len(tables) == len(set(tables))
        assert len(self.allocator.free_calls) == len(set(self.allocator.free_calls))
        if not self.poisoned:
            for table in tables:
                if table == self.manager.root_physical_address:
                    continue
                assert any(self.memory.read_entry(table, index) for index in range(512))
        if not self.model and not self.poisoned:
            assert tables == (self.manager.root_physical_address,)
        assert set(self.manager._owned_tables) == expected_allocated
        for table_address, shadow in self.manager._owned_tables.items():
            assert tuple(shadow) == self.memory.read_table(table_address)
        for (parent_addr, idx), val in self.manager._owned_parent_entries.items():
            assert parent_addr not in self.manager._owned_tables
            assert self.memory.read_entry(parent_addr, idx) == val
            assert (val & 0x0000FFFFFFFFF000) in self.manager._owned_tables

    @override
    def teardown(self) -> None:
        if self.poisoned:
            return
        for record in tuple(self.manager.mappings):
            self.manager.unmap(record.virtual_address)
        self.model.clear()
        assert self.manager.table_physical_addresses == (self.manager.root_physical_address,)
        assert not self.manager._owned_parent_entries
        free_size = sum(
            block.size for block in self.allocator.blocks if block.state is BlockState.FREE
        )
        expected_free = (
            self.allocator.size if self.borrowed_root else self.allocator.size - PAGE_TABLE_SIZE
        )
        assert free_size == expected_free


class BorrowedRootPageTableStateMachine(PageTableStateMachine):
    borrowed_root = True


class TestPageTableStateMachine(unittest.TestCase):
    def test_page_table_model(self) -> None:
        run_state_machine_as_test(
            PageTableStateMachine,
            settings=settings(stateful_step_count=12, deadline=None),
        )

    def test_borrowed_root_page_table_model(self) -> None:
        run_state_machine_as_test(
            BorrowedRootPageTableStateMachine,
            settings=settings(stateful_step_count=12, deadline=None),
        )
