import struct
from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

from chestnut_runtime import (
    BarPageTableMemory,
    MmioBoundsError,
    PageTableError,
    PageTableMemory,
    PciBarInfo,
    PciBarNotFoundError,
    PcieCompletionError,
    UsbSessionClosedError,
    get_bar0_page_table_memory,
)
from chestnut_runtime.amd_page_tables import (
    PAGE_TABLE_ENTRIES,
    PAGE_TABLE_SIZE,
    PageTableAlignmentError,
)
from chestnut_runtime.mmio import get_mmio_region
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from collections.abc import Sequence

    from chestnut_runtime.usb_session import PciTransport, ReadableBuffer

_BAR0 = PciBarInfo(
    index=0,
    base=0x1_0000_0000,
    size=0x4000,
    prefetch=True,
    is_64bit=True,
)
_BAR5 = PciBarInfo(
    index=5,
    base=0x8000_0000,
    size=0x1000,
    prefetch=False,
    is_64bit=False,
)
_TABLE_ADDRESS = 0x2000


class _FakeSession(StubPciTransport):
    def __init__(self) -> None:
        self.memory = bytearray(_BAR0.size)
        self.reads: list[tuple[int, int]] = []
        self.writes: list[tuple[int, bytes]] = []
        self.failure: Exception | None = None

    def _check_failure(self) -> None:
        if self.failure is not None:
            raise self.failure

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        self._check_failure()
        self.reads.append((address, size))
        offset = address - _BAR0.base
        return bytes(self.memory[offset : offset + size])

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        self._check_failure()
        raw = self._to_bytes(data)
        self.writes.append((address, raw))
        offset = address - _BAR0.base
        self.memory[offset : offset + len(raw)] = raw


def _session(fake: _FakeSession) -> "PciTransport":
    return fake


def _memory(fake: _FakeSession) -> BarPageTableMemory:
    return BarPageTableMemory(get_mmio_region(_session(fake), (_BAR0,), 0))


def _use_protocol(memory: PageTableMemory, value: int) -> tuple[int, tuple[int, ...]]:
    memory.zero_table(_TABLE_ADDRESS)
    memory.write_entry(_TABLE_ADDRESS, 1, value)
    memory.write_entries(_TABLE_ADDRESS, 2, (value ^ 1, value ^ 2))
    return memory.read_entry(_TABLE_ADDRESS, 1), memory.read_table(_TABLE_ADDRESS)


def _access_entry(memory: PageTableMemory, operation: str) -> None:
    if operation == "read":
        memory.read_entry(_TABLE_ADDRESS, 0)
    elif operation == "write":
        memory.write_entry(_TABLE_ADDRESS, 0, 1)
    elif operation == "write_entries":
        memory.write_entries(_TABLE_ADDRESS, 0, (1, 2))
    elif operation == "zero_table":
        memory.zero_table(_TABLE_ADDRESS)
    else:
        memory.read_table(_TABLE_ADDRESS)


def test_read_entry_uses_exact_address_and_single_64bit_read() -> None:
    fake = _FakeSession()
    entry_offset = _TABLE_ADDRESS + 3 * 8
    fake.memory[entry_offset : entry_offset + 8] = struct.pack("<II", 0x11223344, 0xA1B2C3D4)

    value = _memory(fake).read_entry(_TABLE_ADDRESS, 3)

    assert value == 0xA1B2C3D4_11223344
    assert fake.reads == [(_BAR0.base + entry_offset, 8)]
    assert fake.writes == []


def test_write_entry_uses_exact_address_and_single_atomic_64bit_write() -> None:
    fake = _FakeSession()
    entry_offset = _TABLE_ADDRESS + 3 * 8

    _memory(fake).write_entry(_TABLE_ADDRESS, 3, 0x01234567_89ABCDEF)

    assert fake.reads == []
    assert fake.writes == [
        (_BAR0.base + entry_offset, struct.pack("<Q", 0x01234567_89ABCDEF)),
    ]
    assert fake.memory[entry_offset : entry_offset + 8] == struct.pack("<Q", 0x01234567_89ABCDEF)


def test_zero_table_issues_single_4096_byte_bar0_write() -> None:
    fake = _FakeSession()
    fake.memory[:] = b"\xff" * _BAR0.size

    _memory(fake).zero_table(_TABLE_ADDRESS)

    assert fake.reads == []
    assert fake.writes == [(_BAR0.base + _TABLE_ADDRESS, b"\x00" * PAGE_TABLE_SIZE)]
    assert fake.memory[_TABLE_ADDRESS : _TABLE_ADDRESS + PAGE_TABLE_SIZE] == (
        b"\x00" * PAGE_TABLE_SIZE
    )
    assert fake.memory[:_TABLE_ADDRESS] == b"\xff" * _TABLE_ADDRESS
    assert fake.memory[_TABLE_ADDRESS + PAGE_TABLE_SIZE :] == b"\xff" * (
        _BAR0.size - _TABLE_ADDRESS - PAGE_TABLE_SIZE
    )


def test_read_table_issues_single_4096_byte_bar0_read() -> None:
    fake = _FakeSession()
    expected = [0] * PAGE_TABLE_ENTRIES
    expected[0] = 0x0000_0000_0000_1001
    expected[255] = 0x8000_1234_5678_9001
    expected[511] = 0xFFFF_FFFF_FFFF_FFFF
    fake.memory[_TABLE_ADDRESS : _TABLE_ADDRESS + PAGE_TABLE_SIZE] = struct.pack(
        f"<{PAGE_TABLE_ENTRIES}Q",
        *expected,
    )

    entries = _memory(fake).read_table(_TABLE_ADDRESS)

    assert entries == tuple(expected)
    assert fake.reads == [(_BAR0.base + _TABLE_ADDRESS, PAGE_TABLE_SIZE)]
    assert fake.writes == []


def test_adapter_conforms_to_page_table_memory_protocol() -> None:
    fake = _FakeSession()
    memory: PageTableMemory = _memory(fake)

    entry, table = _use_protocol(memory, 0xFEDCBA98_76543210)

    assert entry == 0xFEDCBA98_76543210
    assert table[1] == 0xFEDCBA98_76543210
    assert table[2:4] == (0xFEDCBA98_76543211, 0xFEDCBA98_76543212)
    assert sum(1 for item in table if item != 0) == 3


@pytest.mark.parametrize(
    ("start_index", "count"),
    [
        (0, 1),
        (7, 17),
        (495, 17),
        (0, PAGE_TABLE_ENTRIES),
    ],
)
def test_write_entries_issues_single_contiguous_bar0_write(
    start_index: int,
    count: int,
) -> None:
    fake = _FakeSession()
    fake.memory[:] = b"\xaa" * _BAR0.size
    values = tuple(0x8000_0000_0000_1001 + index * 0x1000 for index in range(count))
    byte_offset = _TABLE_ADDRESS + start_index * 8
    expected_payload = struct.pack(f"<{count}Q", *values)

    _memory(fake).write_entries(_TABLE_ADDRESS, start_index, values)

    assert fake.reads == []
    assert fake.writes == [(_BAR0.base + byte_offset, expected_payload)]
    assert fake.memory[byte_offset : byte_offset + len(expected_payload)] == expected_payload
    assert fake.memory[:byte_offset] == b"\xaa" * byte_offset
    tail_start = byte_offset + len(expected_payload)
    assert fake.memory[tail_start:] == b"\xaa" * (_BAR0.size - tail_start)


def test_write_entries_empty_sequence_is_noop() -> None:
    fake = _FakeSession()
    memory = _memory(fake)

    memory.write_entries(_TABLE_ADDRESS, 0, ())
    memory.write_entries(_TABLE_ADDRESS, PAGE_TABLE_ENTRIES, [])

    assert fake.reads == []
    assert fake.writes == []


@pytest.mark.parametrize(
    ("table_address", "start_index", "values", "error_type"),
    [
        (-0x1000, 0, (1,), PageTableAlignmentError),
        (1, 0, (), PageTableAlignmentError),
        (0x2008, 0, (1,), PageTableAlignmentError),
        (_TABLE_ADDRESS, -1, (), PageTableError),
        (_TABLE_ADDRESS, 513, (), PageTableError),
        (_TABLE_ADDRESS, True, (1,), PageTableError),
        (_TABLE_ADDRESS, False, (1,), PageTableError),
        (_TABLE_ADDRESS, PAGE_TABLE_ENTRIES, (1,), PageTableError),
        (_TABLE_ADDRESS, 500, (1,) * 13, PageTableError),
        (_TABLE_ADDRESS, 0, (1, 2, -1, 4), PageTableError),
        (_TABLE_ADDRESS, 0, (1, 1 << 64), PageTableError),
        (_TABLE_ADDRESS, 0, (1, True), PageTableError),
        (_TABLE_ADDRESS, 0, (False,), PageTableError),
    ],
)
def test_write_entries_rejects_invalid_inputs_with_zero_partial_writes(
    table_address: int,
    start_index: int,
    values: "Sequence[int]",
    error_type: type[PageTableError],
) -> None:
    fake = _FakeSession()
    snapshot = bytes(fake.memory)

    with pytest.raises(error_type):
        _memory(fake).write_entries(table_address, start_index, values)

    assert fake.reads == []
    assert fake.writes == []
    assert bytes(fake.memory) == snapshot


@pytest.mark.parametrize(
    ("table_address", "index", "error_type"),
    [
        (-0x1000, 0, PageTableAlignmentError),
        (1, 0, PageTableAlignmentError),
        (0, -1, PageTableError),
        (0, 512, PageTableError),
    ],
)
def test_invalid_table_location_is_rejected_before_mmio(
    table_address: int,
    index: int,
    error_type: type[PageTableError],
) -> None:
    fake = _FakeSession()
    memory = _memory(fake)

    with pytest.raises(error_type):
        memory.read_entry(table_address, index)
    with pytest.raises(error_type):
        memory.write_entry(table_address, index, 0)

    assert fake.reads == []
    assert fake.writes == []


@pytest.mark.parametrize("table_address", [-0x1000, 1, 0x2008])
def test_invalid_bulk_table_address_is_rejected_before_mmio(table_address: int) -> None:
    fake = _FakeSession()
    memory = _memory(fake)

    with pytest.raises(PageTableAlignmentError):
        memory.zero_table(table_address)
    with pytest.raises(PageTableAlignmentError):
        memory.read_table(table_address)

    assert fake.reads == []
    assert fake.writes == []


@pytest.mark.parametrize("value", [-1, 1 << 64])
def test_invalid_entry_value_is_rejected_before_mmio(value: int) -> None:
    fake = _FakeSession()

    with pytest.raises(PageTableError, match="64 bits"):
        _memory(fake).write_entry(_TABLE_ADDRESS, 0, value)

    assert fake.reads == []
    assert fake.writes == []


def test_last_entry_is_in_bounds_and_next_table_uses_mmio_bounds_error() -> None:
    fake = _FakeSession()
    memory = _memory(fake)
    last_table = _BAR0.size - 0x1000

    memory.write_entry(last_table, 511, 0x11223344_55667788)
    assert memory.read_entry(last_table, 511) == 0x11223344_55667788
    with pytest.raises(MmioBoundsError) as caught:
        memory.read_entry(_BAR0.size, 0)

    assert caught.value.bar_index == 0
    assert caught.value.offset == _BAR0.size
    assert caught.value.size == 8

    with pytest.raises(MmioBoundsError) as zero_caught:
        memory.zero_table(_BAR0.size)
    assert zero_caught.value.offset == _BAR0.size
    assert zero_caught.value.size == PAGE_TABLE_SIZE

    with pytest.raises(MmioBoundsError) as read_caught:
        memory.read_table(_BAR0.size)
    assert read_caught.value.offset == _BAR0.size
    assert read_caught.value.size == PAGE_TABLE_SIZE


@pytest.mark.parametrize(
    "failure",
    [UsbSessionClosedError(), PcieCompletionError(0b001)],
    ids=["closed", "dead"],
)
@pytest.mark.parametrize(
    "operation", ["read", "write", "write_entries", "zero_table", "read_table"]
)
def test_transport_lifecycle_errors_propagate_unchanged(
    failure: Exception,
    operation: str,
) -> None:
    fake = _FakeSession()
    fake.failure = failure
    memory = _memory(fake)

    with pytest.raises(type(failure)) as caught:
        _access_entry(memory, operation)

    assert caught.value is failure
    assert fake.reads == []
    assert fake.writes == []


def test_helper_binds_bar0_from_setup_results_and_preserves_missing_bar_error() -> None:
    fake = _FakeSession()

    memory = get_bar0_page_table_memory(_session(fake), (_BAR5, _BAR0))

    assert memory.region.bar is _BAR0
    assert memory.region.session is fake
    with pytest.raises(PciBarNotFoundError) as caught:
        get_bar0_page_table_memory(_session(fake), (_BAR5,))
    assert caught.value.bar_index == 0
