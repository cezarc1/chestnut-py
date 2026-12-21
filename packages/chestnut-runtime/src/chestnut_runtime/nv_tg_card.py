"""The dock session presented as the PCI device TinyGrad's NVIDIA driver expects.

TinyGrad's ``NVDev`` is handed a PCI device: BARs it reads and writes through ``MMIOInterface``
views, configuration space, and host memory. Here every access goes through the dock's USB
session. ``View`` stands in for ``MMIOInterface`` over anything with ``read`` and ``write``:
a BAR of the card (``BarBackend``) or the dock's 512 KB (``nv_dock_layout.NvDockMemory``).

A single register is one dword on the control pipe (``pcie_peek_u32``, ``pcie_poke_u32``):
registers are read and written while dock slots are armed, and then the bulk pipes belong to
those arms (design, "What the card taught us"). Anything larger is streamed on the bulk pipe.

The device has no host memory to give: the dock's memory is laid out by ``nv_tg_boot``, and a
driver that asks for host memory is refused. ``NvTgCard`` is what the boot hands on: the booted
driver and what it runs over. Nothing here imports TinyGrad.
"""

import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from chestnut_runtime.nv_boot_shared import NvCardNeedsResetError
from chestnut_runtime.nv_card import NvBootSession, NvBootStage, NvCardEndpoint
from chestnut_runtime.nv_dock_layout import DockLayoutError

_DWORD = 4


class CardSession(Protocol):
    """The session calls a BAR and configuration space need; ``UsbSession`` has them all."""

    def pcie_peek_u32(self, address: int) -> int: ...

    def pcie_poke_u32(self, address: int, value: int) -> None: ...

    def pcie_mem_read(self, address: int, size: int) -> bytes: ...

    def pcie_mem_write(self, address: int, data: bytes) -> None: ...

    def pci_config_read(
        self, bus: int, device: int, function: int, offset: int, size: int = 4
    ) -> int: ...

    def pci_config_write(  # noqa: PLR0913, PLR0917 - the session's own signature
        self, bus: int, device: int, function: int, offset: int, value: int, size: int = 4
    ) -> None: ...


class Memory(Protocol):
    def read(self, offset: int, size: int) -> bytes: ...

    def write(self, offset: int, data: bytes) -> None: ...


class View:
    """What TinyGrad calls an ``MMIOInterface``: indexable memory with a ``struct`` element format.

    An index reads or writes one element as an unsigned little-endian int; a slice reads bytes
    when the format is ``"B"`` and a list of ints otherwise, and takes bytes, a list or an
    ``array``. Offsets are bytes into ``memory``.
    """

    def __init__(self, memory: Memory, addr: int, nbytes: int, fmt: str = "B") -> None:
        self.memory, self.addr, self.nbytes, self.fmt = memory, addr, nbytes, fmt
        self.el_sz = struct.calcsize(fmt)

    def __len__(self) -> int:
        return self.nbytes // self.el_sz

    def _span(self, key: int | slice) -> tuple[int, int]:
        """Return the byte offset and byte count ``key`` covers, bounds checked."""
        if isinstance(key, slice):
            if key.step not in {None, 1}:
                msg = f"views do not take stepped slices ({key!r})"
                raise IndexError(msg)
            start = 0 if key.start is None else int(key.start)
            stop = len(self) if key.stop is None else int(key.stop)
        else:
            start, stop = key, key + 1
        if not 0 <= start <= stop or stop * self.el_sz > self.nbytes:
            msg = f"{key!r} is outside a view of {len(self)} elements"
            raise IndexError(msg)
        return self.addr + start * self.el_sz, (stop - start) * self.el_sz

    def __getitem__(self, key: int | slice) -> int | bytes | list[int]:
        data = self.memory.read(*self._span(key))
        if not isinstance(key, slice):
            return int.from_bytes(data, "little")
        return (
            data
            if self.fmt == "B"
            else list(struct.unpack(f"<{len(data) // self.el_sz}{self.fmt}", data))
        )

    def __setitem__(self, key: int | slice, value: int | Sequence[int] | bytes) -> None:
        offset, size = self._span(key)
        if isinstance(value, int):
            data = value.to_bytes(self.el_sz, "little")
        elif isinstance(value, list):
            data = struct.pack(f"<{len(value)}{self.fmt}", *value)
        else:
            data = bytes(value)  # bytes, a memoryview or an ``array``, in the machine's order
        if len(data) != size:
            msg = f"{len(data)} bytes given for a slice of length {size} bytes"
            raise ValueError(msg)
        self.memory.write(offset, data)

    def view(self, offset: int = 0, size: int | None = None, fmt: str | None = None) -> "View":
        nbytes = self.nbytes - offset if size is None else size
        if offset < 0 or nbytes < 0 or offset + nbytes > self.nbytes:
            msg = f"a view of 0x{nbytes:X} bytes at 0x{offset:X} is outside its 0x{self.nbytes:X}"
            raise IndexError(msg)
        return View(self.memory, self.addr + offset, nbytes, fmt or self.fmt)


class BarBackend:
    """One BAR of the card. The wire carries whole dwords, so ragged edges are merged."""

    def __init__(self, session: CardSession, base: int, size: int) -> None:
        self.session, self.base, self.size = session, base, size

    def _aligned(self, offset: int, size: int) -> tuple[int, int]:
        if offset < 0 or size < 0 or offset + size > self.size:
            msg = f"0x{size:X} bytes at 0x{offset:X} is outside a 0x{self.size:X}-byte BAR"
            raise IndexError(msg)
        return offset & ~3, -(-(offset + size) // _DWORD) * _DWORD

    def _read(self, start: int, stop: int) -> bytes:
        if stop - start == _DWORD:
            return self.session.pcie_peek_u32(self.base + start).to_bytes(_DWORD, "little")
        return self.session.pcie_mem_read(self.base + start, stop - start)

    def read(self, offset: int, size: int) -> bytes:
        start, stop = self._aligned(offset, size)
        return self._read(start, stop)[offset - start : offset - start + size]

    def write(self, offset: int, data: bytes) -> None:
        start, stop = self._aligned(offset, len(data))
        if (start, stop) != (offset, offset + len(data)):
            merged = bytearray(self._read(start, stop))
            merged[offset - start : offset - start + len(data)] = data
            data = bytes(merged)
        if stop - start == _DWORD:
            self.session.pcie_poke_u32(self.base + start, int.from_bytes(data, "little"))
        else:
            self.session.pcie_mem_write(self.base + start, data)


class NvTgPciDevice:
    """The PCI device object ``NVDev`` asks for, over the dock's session."""

    # TinyGrad special-cases names that start with "usb": no bus number goes to the firmware.
    pcibus = "usb0"

    def __init__(self, session: CardSession, endpoint: NvCardEndpoint) -> None:
        self.session, self.endpoint = session, endpoint

    def bar_info(self, bar_idx: int) -> tuple[int, int]:
        info = self.endpoint.bar(bar_idx)
        return info.base, info.size

    def map_bar(
        self, bar: int, off: int = 0, addr: int = 0, size: int | None = None, fmt: str = "B"
    ) -> View:
        """Return a view of BAR ``bar`` from ``off``; ``addr`` (a host mapping) is unused."""
        del addr
        base, bar_bytes = self.bar_info(bar)
        nbytes = bar_bytes - off if size is None else size
        return View(BarBackend(self.session, base + off, nbytes), 0, nbytes, fmt)

    def read_config(self, offset: int, size: int) -> int:
        bdf = self.endpoint.bdf
        return self.session.pci_config_read(bdf.bus, bdf.device, bdf.function, offset, size)

    def write_config(self, offset: int, value: int, size: int) -> None:
        bdf = self.endpoint.bdf
        self.session.pci_config_write(bdf.bus, bdf.device, bdf.function, offset, value, size)

    def write_config_flush(self, offset: int, value: int, size: int) -> None:
        self.write_config(offset, value, size)
        self.read_config(offset, size)

    def alloc_sysmem(
        self, size: int, vaddr: int = 0, *, contiguous: bool = False
    ) -> tuple[View, list[int]]:
        del vaddr, contiguous
        msg = f"the driver asked for 0x{size:X} bytes of host memory: the dock has none to give"
        raise DockLayoutError(msg)

    def reset(self) -> None:
        """TinyGrad asks for this when a loader has already run: the boot then stops."""
        msg = "a loader has already run on the card (WPR2 is set): reset it, then boot again"
        raise NvCardNeedsResetError(NvBootStage.CARD_SETUP, msg)


@dataclass(frozen=True, slots=True)
class NvTgCard:
    """A card booted to "init done", and what it runs over.

    ``nvdev`` is TinyGrad's ``NVDev``; ``read_dock(n)`` reads the first ``n`` bytes of the dock's
    memory, released by the card's interrupt.
    """

    nvdev: Any  # TinyGrad's NVDev; values read from it are narrowed where they are used
    session: NvBootSession
    endpoint: NvCardEndpoint
    read_dock: Callable[[int], bytes]
