import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from chestnut_pci.mmio import get_mmio_region
from chestnut_runtime.amd_page_tables import (
    PAGE_TABLE_ENTRIES,
    PAGE_TABLE_SIZE,
    PageTableAlignmentError,
    PageTableError,
    _validate_entries_slice,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from chestnut_pci.mmio import MmioRegion
    from chestnut_pci.pci import PciBarInfo
    from chestnut_pci.usb_session import PciTransport

_ENTRY_SIZE = 8
_ENTRY_VALUE_MAX = (1 << 64) - 1
_ZERO_TABLE = b"\x00" * PAGE_TABLE_SIZE
_TABLE_STRUCT = struct.Struct(f"<{PAGE_TABLE_ENTRIES}Q")


@dataclass(frozen=True, slots=True)
class BarPageTableMemory:
    region: "MmioRegion"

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
        return table_physical_address + index * _ENTRY_SIZE

    def read_entry(self, table_physical_address: int, index: int) -> int:
        return self.region.read_u64(self._offset(table_physical_address, index))

    def write_entry(self, table_physical_address: int, index: int, value: int) -> None:
        if not 0 <= value <= _ENTRY_VALUE_MAX:
            msg = f"Page-table entry value 0x{value:X} does not fit in 64 bits"
            raise PageTableError(msg)
        self.region.write_u64(self._offset(table_physical_address, index), value)

    def write_entries(
        self,
        table_physical_address: int,
        start_index: int,
        values: "Sequence[int]",
    ) -> None:
        entries = _validate_entries_slice(table_physical_address, start_index, values)
        if not entries:
            return
        payload = struct.pack(f"<{len(entries)}Q", *entries)
        self.region.write(table_physical_address + start_index * _ENTRY_SIZE, payload)

    def zero_table(self, table_physical_address: int) -> None:
        self._check_table_address(table_physical_address)
        self.region.write(table_physical_address, _ZERO_TABLE)

    def read_table(self, table_physical_address: int) -> tuple[int, ...]:
        self._check_table_address(table_physical_address)
        return cast(
            "tuple[int, ...]",
            _TABLE_STRUCT.unpack(self.region.read(table_physical_address, PAGE_TABLE_SIZE)),
        )


def get_bar0_page_table_memory(
    session: "PciTransport",
    bars: "Iterable[PciBarInfo]",
) -> BarPageTableMemory:
    return BarPageTableMemory(get_mmio_region(session, bars, 0))
