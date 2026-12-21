import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

from chestnut_pci.errors import ChestnutError
from chestnut_pci.usb_session import PciTransport, ReadableBuffer, WritableBuffer, _open_byte_view

if TYPE_CHECKING:
    from collections.abc import Iterable

    from chestnut_pci.pci import PciBarInfo

_DWORD_SIZE = 4
_QWORD_SIZE = 8
_U32_MAX = 0xFFFF_FFFF
_U64_MAX = 0xFFFF_FFFF_FFFF_FFFF


class MmioError(ChestnutError):
    pass


class MmioAlignmentError(MmioError):
    pass


class MmioBoundsError(MmioError):
    def __init__(self, bar_index: int, offset: int, size: int, bar_size: int) -> None:
        self.bar_index = bar_index
        self.offset = offset
        self.size = size
        self.bar_size = bar_size
        super().__init__(
            f"MMIO range offset=0x{offset:X}, size={size} is outside "
            f"BAR{bar_index} size=0x{bar_size:X}",
        )


class PciBarNotFoundError(MmioError):
    def __init__(self, bar_index: int) -> None:
        self.bar_index = bar_index
        super().__init__(f"PCI BAR{bar_index} not found in setup_pci_bars results")


@dataclass(frozen=True, slots=True)
class MmioRegion:
    bar: "PciBarInfo"
    session: "PciTransport"
    base_offset: int = 0
    view_size: int | None = None

    def __post_init__(self) -> None:
        raw_view_size = (
            (self.bar.size - self.base_offset) if self.view_size is None else self.view_size
        )
        if (
            self.base_offset < 0
            or raw_view_size < 0
            or self.base_offset > self.bar.size
            or raw_view_size > self.bar.size - self.base_offset
        ):
            raise MmioBoundsError(self.bar.index, self.base_offset, raw_view_size, self.bar.size)
        if self.base_offset & 0x3 or raw_view_size & 0x3:
            msg = (
                "MMIO view offset and size must be 4-byte aligned, "
                f"got 0x{self.base_offset:X}, {raw_view_size}"
            )
            raise MmioAlignmentError(msg)

    @property
    def size(self) -> int:
        return (self.bar.size - self.base_offset) if self.view_size is None else self.view_size

    @property
    def bus_address(self) -> int:
        return self.bar.base + self.base_offset

    def _check_range(self, offset: int, size: int) -> None:
        limit = self.size
        if offset < 0 or size < 0 or offset > limit or size > limit - offset:
            raise MmioBoundsError(self.bar.index, offset, size, limit)
        if offset & 0x3 or size & 0x3:
            msg = f"MMIO offset and size must be 4-byte aligned, got 0x{offset:X}, {size}"
            raise MmioAlignmentError(msg)

    def view(self, offset: int, size: int | None = None) -> "MmioRegion":
        sub_size = (self.size - offset) if size is None else size
        self._check_range(offset, sub_size)
        return MmioRegion(
            bar=self.bar,
            session=self.session,
            base_offset=self.base_offset + offset,
            view_size=sub_size,
        )

    def read(self, offset: int, size: int) -> bytes:
        self._check_range(offset, size)
        return self.session.pcie_mem_read(self.bus_address + offset, size)

    def read_into(self, offset: int, buffer: "WritableBuffer") -> int:
        with _open_byte_view(buffer, writable=True) as view:
            size = len(view)
            self._check_range(offset, size)
            return self.session.pcie_mem_read_into(self.bus_address + offset, view)

    def write(self, offset: int, data: "ReadableBuffer") -> None:
        if isinstance(data, bytes):
            self._check_range(offset, len(data))
            self.session.pcie_mem_write(self.bus_address + offset, data)
            return
        with _open_byte_view(data, writable=False) as view:
            self._check_range(offset, len(view))
            self.session.pcie_mem_write(self.bus_address + offset, view)

    def read_u32(self, offset: int) -> int:
        return int.from_bytes(self.read(offset, _DWORD_SIZE), "little")

    def write_u32(self, offset: int, value: int) -> None:
        if not 0 <= value <= _U32_MAX:
            msg = f"MMIO u32 value must be in 0..0xFFFFFFFF, got 0x{value:X}"
            raise MmioError(msg)
        self.write(offset, value.to_bytes(_DWORD_SIZE, "little"))

    def read_u64(self, offset: int) -> int:
        return int.from_bytes(self.read(offset, _QWORD_SIZE), "little")

    def write_u64(self, offset: int, value: int) -> None:
        if not 0 <= value <= _U64_MAX:
            msg = f"MMIO u64 value must be in 0..0xFFFFFFFFFFFFFFFF, got 0x{value:X}"
            raise MmioError(msg)
        self.write(offset, struct.pack("<Q", value))


@dataclass(frozen=True, slots=True)
class BarMemory:
    region: MmioRegion

    @property
    def size(self) -> int:
        return self.region.size

    def _check_bounds(self, offset: int, size: int) -> None:
        limit = self.region.size
        if offset < 0 or size < 0 or offset > limit or size > limit - offset:
            raise MmioBoundsError(self.region.bar.index, offset, size, limit)

    def _rmw_dword(
        self,
        dword_offset: int,
        lane_start: int,
        lane_end: int,
        source: memoryview,
    ) -> None:
        word = bytearray(self.region.read(dword_offset, _DWORD_SIZE))
        word[lane_start:lane_end] = source
        self.region.write(dword_offset, bytes(word))

    def _write_single_dword(
        self,
        offset: int,
        first_dword: int,
        view: memoryview,
        raw_data: "ReadableBuffer",
    ) -> None:
        length = len(view)
        if (offset & 0x3) == 0 and length == _DWORD_SIZE:
            payload: ReadableBuffer = raw_data if isinstance(raw_data, bytes) else view
            self.region.write(first_dword, payload)
            return
        head_pad = offset - first_dword
        self._rmw_dword(first_dword, head_pad, head_pad + length, view)

    def write(self, offset: int, data: "ReadableBuffer") -> None:
        with _open_byte_view(data, writable=False) as view:
            length = len(view)
            self._check_bounds(offset, length)
            if length == 0:
                return

            end = offset + length
            first_dword = offset & ~0x3
            if first_dword == ((end - 1) & ~0x3):
                self._write_single_dword(offset, first_dword, view, data)
                return

            mid_start = (first_dword + _DWORD_SIZE) if (offset & 0x3) else offset
            head_len = mid_start - offset
            if head_len:
                head_slice = view[:head_len]
                try:
                    self._rmw_dword(first_dword, offset - first_dword, _DWORD_SIZE, head_slice)
                finally:
                    head_slice.release()

            mid_end = end & ~0x3
            mid_len = mid_end - mid_start
            if mid_len > 0:
                if head_len == 0 and mid_end == end and isinstance(data, bytes):
                    self.region.write(mid_start, data)
                else:
                    mid_slice = view[head_len : head_len + mid_len]
                    try:
                        self.region.write(mid_start, mid_slice)
                    finally:
                        mid_slice.release()

            if end & 0x3:
                tail_len = end - mid_end
                tail_slice = view[length - tail_len :]
                try:
                    self._rmw_dword(mid_end, 0, tail_len, tail_slice)
                finally:
                    tail_slice.release()

    def _read_single_dword_into(self, offset: int, first_dword: int, view: memoryview) -> int:
        length = len(view)
        if (offset & 0x3) == 0 and length == _DWORD_SIZE:
            return self.region.read_into(first_dword, view)
        word = self.region.read(first_dword, _DWORD_SIZE)
        head_pad = offset - first_dword
        view[:] = word[head_pad : head_pad + length]
        return length

    def read_into(self, offset: int, buffer: "WritableBuffer") -> int:
        with _open_byte_view(buffer, writable=True) as view:
            length = len(view)
            self._check_bounds(offset, length)
            if length == 0:
                return 0

            end = offset + length
            first_dword = offset & ~0x3
            if first_dword == ((end - 1) & ~0x3):
                return self._read_single_dword_into(offset, first_dword, view)

            mid_start = (first_dword + _DWORD_SIZE) if (offset & 0x3) else offset
            head_len = mid_start - offset
            if head_len:
                head_word = self.region.read(first_dword, _DWORD_SIZE)
                head_slice = view[:head_len]
                try:
                    head_slice[:] = head_word[offset - first_dword : _DWORD_SIZE]
                finally:
                    head_slice.release()

            mid_end = end & ~0x3
            mid_len = mid_end - mid_start
            if mid_len > 0:
                mid_slice = view[head_len : head_len + mid_len]
                try:
                    self.region.read_into(mid_start, mid_slice)
                finally:
                    mid_slice.release()

            if end & 0x3:
                tail_len = end - mid_end
                tail_word = self.region.read(mid_end, _DWORD_SIZE)
                tail_slice = view[length - tail_len :]
                try:
                    tail_slice[:] = tail_word[:tail_len]
                finally:
                    tail_slice.release()

            return length

    def read(self, offset: int, size: int) -> bytes:
        self._check_bounds(offset, size)
        if size == 0:
            return b""
        if (offset & 0x3) == 0 and (size & 0x3) == 0:
            return self.region.read(offset, size)
        out = bytearray(size)
        self.read_into(offset, out)
        return bytes(out)


def get_mmio_region(
    session: "PciTransport",
    bars: "Iterable[PciBarInfo]",
    bar_index: int,
) -> MmioRegion:
    for bar in bars:
        if bar.index == bar_index:
            return MmioRegion(bar=bar, session=session)
    raise PciBarNotFoundError(bar_index)
