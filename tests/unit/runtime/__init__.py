from typing import TYPE_CHECKING

from chestnut_pci.usb_session import (
    ASM24_SRAM_DMA_BASE,
    ASM24_SRAM_SIZE,
    _open_byte_view,
)

if TYPE_CHECKING:
    from chestnut_pci.usb_session import ReadableBuffer, WritableBuffer


class StubPciTransport:
    __slots__ = ()

    @property
    def sram_dma_base(self) -> int:
        return ASM24_SRAM_DMA_BASE

    @property
    def sram_size(self) -> int:
        return ASM24_SRAM_SIZE

    @staticmethod
    def _to_bytes(data: "ReadableBuffer") -> bytes:
        if isinstance(data, bytes):
            return data
        with _open_byte_view(data, writable=False) as view:
            return bytes(view)

    def pcie_mem_read(self, address: int, size: int) -> bytes:
        msg = f"Unexpected pcie_mem_read at 0x{address:X} ({size} bytes)"
        raise AssertionError(msg)

    def pcie_mem_read_into(self, address: int, buffer: "WritableBuffer") -> int:
        with _open_byte_view(buffer, writable=True) as view:
            payload = self.pcie_mem_read(address, len(view))
            view[:] = payload
            return len(payload)

    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        with _open_byte_view(data, writable=False) as view:
            nbytes = len(view)
        msg = f"Unexpected pcie_mem_write at 0x{address:X} ({nbytes} bytes)"
        raise AssertionError(msg)

    def pci_config_read(
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        size: int = 4,
    ) -> int:
        msg = (
            f"Unexpected pci_config_read at {bus:02X}:{device:02X}.{function} "
            f"+0x{offset:X} ({size}B)"
        )
        raise AssertionError(msg)

    def pci_config_write(  # noqa: PLR0913, PLR0917
        self,
        bus: int,
        device: int,
        function: int,
        offset: int,
        value: int,
        size: int = 4,
    ) -> None:
        msg = (
            f"Unexpected pci_config_write at {bus:02X}:{device:02X}.{function} "
            f"+0x{offset:X} = 0x{value:X} ({size}B)"
        )
        raise AssertionError(msg)

    def sram_write(self, data: "ReadableBuffer", *, slot_start: int = 0) -> None:
        with _open_byte_view(data, writable=False) as view:
            nbytes = len(view)
        msg = f"Unexpected sram_write ({nbytes} bytes, slot_start={slot_start})"
        raise AssertionError(msg)

    def sram_read(self, size: int, *, slot_start: int = 0) -> bytes:
        msg = f"Unexpected sram_read ({size} bytes, slot_start={slot_start})"
        raise AssertionError(msg)

    def verify_link(self) -> None:
        msg = "Unexpected verify_link"
        raise AssertionError(msg)

    def close(self) -> None:
        return
