"""The dock's 512 KB as the only memory the card and the host share during an NVIDIA boot.

The card reaches this memory at bus ``0x200000``. The 64 MB firmware image does not fit, so
every page of it is pointed at a small ring of 16 KB slots that the host refills while the
card's loader reads (``chestnut_pci.sram_ring.stream_through_ring``). Everything else the boot
needs from "host memory" is small and sits around the ring:

========================  ==========  =========
region                    offset      bytes
========================  ==========  =========
status queue              0x00000     0x12000   written by the card
boot metadata             0x12000     0x1000
signature                 0x13000     0x1000
bootloader                0x14000     bootloader
page tables               0x1D000     2 + leaves pages
image ring                0x40000     ten slots
queue page table          0x68000     0x1000
command queue             0x69000     0x12000
flush page                0x7C000     0x1000
firmware arguments        0x7D000     0x1000
region list               0x7E000     0x1000
telemetry page            0x7F000     0x1000    written by the card
========================  ==========  =========

``NvDockMemory`` keeps the host's own copy of the 512 KB and sends whole slots, so nothing
depends on what the dock does with the rest of a part-written slot.
"""

import itertools
import struct
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Protocol

from chestnut_pci.errors import ChestnutError
from chestnut_pci.usb_session import (
    ASM24_SRAM_DMA_BASE,
    ASM24_SRAM_SIZE,
    ASM24_SRAM_SLOT_SIZE,
    ReadableBuffer,
)

DOCK_BUS_BASE: Final = ASM24_SRAM_DMA_BASE
DOCK_BYTES: Final = ASM24_SRAM_SIZE
SLOT: Final = ASM24_SRAM_SLOT_SIZE
PAGE: Final = 0x1000
DOCK_WINDOW: Final = 0xF000  # where the dock's processor sees the first 4 KB of its memory
QUEUE_BYTES: Final = 0x12000  # each message queue: one header page and 17 message pages
STATUS_QUEUE: Final = 0x00000
HOST_FLOOR: Final = 0x14000  # first slot boundary above the status queue
QUEUE_TABLE: Final = 0x68000  # the queues' page table; the command queue follows it
COMMAND_QUEUE: Final = QUEUE_TABLE + PAGE
FLUSH_PAGE: Final = 0x7C000
ARGUMENTS_PAGE: Final = 0x7D000
REGION_LIST_PAGE: Final = 0x7E000
TELEMETRY_PAGE: Final = 0x7F000
WRITE_SLOTS: Final = 4  # slots per transfer to the dock
ENTRIES_PER_PAGE: Final = PAGE // 8
_MIN_RING_SLOTS = 2
_TOP_AND_MIDDLE_PAGES = 2


class DockLayoutError(ChestnutError):
    """The boot's data does not fit the dock's memory, or a host access would break the layout."""


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def dock_bus(offset: int) -> int:
    """Return the bus address the card uses for ``offset`` in the dock's memory."""
    return DOCK_BUS_BASE + offset


@dataclass(frozen=True, slots=True)
class DockRegion:
    name: str
    offset: int
    size: int

    @property
    def end(self) -> int:
        return self.offset + self.size


@dataclass(frozen=True, slots=True)
class NvDockLayout:
    metadata: int
    signature: int
    bootloader: int
    bootloader_bytes: int
    tables: int
    table_bytes: int
    ring: int
    ring_bytes: int

    @classmethod
    def for_boot(cls, *, bootloader_bytes: int, image_pages: int) -> "NvDockLayout":
        """Lay the boot out for a bootloader and a firmware image of ``image_pages`` pages."""
        metadata = STATUS_QUEUE + QUEUE_BYTES
        signature = metadata + PAGE
        bootloader = signature + PAGE
        tables = _round_up(bootloader + bootloader_bytes, PAGE)
        leaf_pages = -(-image_pages // ENTRIES_PER_PAGE)
        if leaf_pages > ENTRIES_PER_PAGE:
            msg = f"an image of {image_pages} pages needs more than one middle table page"
            raise DockLayoutError(msg)
        table_bytes = (_TOP_AND_MIDDLE_PAGES + leaf_pages) * PAGE
        ring = _round_up(tables + table_bytes, SLOT)
        if ring + _MIN_RING_SLOTS * SLOT > QUEUE_TABLE:
            msg = f"no room for a ring of two slots: it would start at 0x{ring:X}"
            raise DockLayoutError(msg)
        layout = cls(
            metadata=metadata,
            signature=signature,
            bootloader=bootloader,
            bootloader_bytes=bootloader_bytes,
            tables=tables,
            table_bytes=table_bytes,
            ring=ring,
            ring_bytes=QUEUE_TABLE - ring,
        )
        check_regions(layout.regions())
        return layout

    @property
    def ring_slots(self) -> int:
        return self.ring_bytes // SLOT

    @property
    def ring_first_slot(self) -> int:
        return self.ring // SLOT

    def regions(self) -> tuple[DockRegion, ...]:
        return (
            DockRegion("status queue", STATUS_QUEUE, QUEUE_BYTES),
            DockRegion("boot metadata", self.metadata, PAGE),
            DockRegion("signature", self.signature, PAGE),
            DockRegion("bootloader", self.bootloader, self.bootloader_bytes),
            DockRegion("page tables", self.tables, self.table_bytes),
            DockRegion("image ring", self.ring, self.ring_bytes),
            DockRegion("queue page table", QUEUE_TABLE, PAGE),
            DockRegion("command queue", COMMAND_QUEUE, QUEUE_BYTES),
            DockRegion("flush page", FLUSH_PAGE, PAGE),
            DockRegion("firmware arguments", ARGUMENTS_PAGE, PAGE),
            DockRegion("region list", REGION_LIST_PAGE, PAGE),
            DockRegion("telemetry page", TELEMETRY_PAGE, PAGE),
        )


def check_regions(regions: tuple[DockRegion, ...]) -> None:
    """Refuse regions that overlap, are empty, or leave the dock's memory."""
    ordered = sorted(regions, key=lambda region: region.offset)
    for region in ordered:
        if region.size <= 0 or region.offset < 0 or region.end > DOCK_BYTES:
            msg = f"{region.name} (0x{region.size:X} bytes at 0x{region.offset:X}) does not fit"
            raise DockLayoutError(msg)
    for first, second in itertools.pairwise(ordered):
        if first.end > second.offset:
            msg = (
                f"{first.name} (0x{first.offset:X}..0x{first.end:X}) overlaps "
                f"{second.name} at 0x{second.offset:X}"
            )
            raise DockLayoutError(msg)


def image_slots(image_bytes: int) -> int:
    """How many ring slots the image stream sends."""
    return -(-image_bytes // SLOT)


def radix3_tables(layout: NvDockLayout, image_pages: int) -> bytes:
    """Build the image's three-level page table: top page, middle page, then leaf pages.

    Every leaf entry points into the ring, wrapping, so page ``i`` of the image is read from
    ring offset ``i * 4 KB mod ring size``.
    """
    leaf_pages = layout.table_bytes // PAGE - _TOP_AND_MIDDLE_PAGES
    if -(-image_pages // ENTRIES_PER_PAGE) > leaf_pages:
        msg = f"{image_pages} image pages do not fit {leaf_pages} leaf pages"
        raise DockLayoutError(msg)
    bus = dock_bus(layout.tables)
    ring_bus = dock_bus(layout.ring)
    levels = (
        ([bus + PAGE], 1),
        ([bus + (_TOP_AND_MIDDLE_PAGES + i) * PAGE for i in range(leaf_pages)], 1),
        ([ring_bus + (i * PAGE) % layout.ring_bytes for i in range(image_pages)], leaf_pages),
    )
    out = bytearray()
    for entries, pages in levels:
        out += struct.pack(f"<{len(entries)}Q", *entries).ljust(pages * PAGE, b"\x00")
    return bytes(out)


class DockSlotWriter(Protocol):
    def sram_write(self, data: ReadableBuffer, *, slot_start: int = 0) -> None: ...

    def xdata_read(self, address: int, size: int) -> bytes: ...


class NvDockMemory:
    """The 512 KB with the host's own copy of everything the host wrote.

    Writes send every touched slot whole, at most ``WRITE_SLOTS`` slots a transfer. After
    ``freeze`` the host may no longer write below ``HOST_FLOOR``: the card owns the status
    queue. Reads above the status queue come from the host's copy; the status queue's header
    page through the dock's window; the rest of the status queue from ``pull``, which returns
    the first ``QUEUE_BYTES`` bytes of the dock's memory as the card left them.
    """

    def __init__(self, session: DockSlotWriter, pull: Callable[[int], bytes]) -> None:
        self._session, self._pull = session, pull
        self._copy = bytearray(DOCK_BYTES)
        self._frozen = False
        self.pulls = 0

    def freeze(self) -> None:
        self._frozen = True

    @property
    def frozen(self) -> bool:
        return self._frozen

    def write(self, offset: int, data: bytes) -> None:
        end = offset + len(data)
        if offset < 0 or end > DOCK_BYTES:
            msg = f"0x{len(data):X} bytes at 0x{offset:X} is outside the dock's memory"
            raise DockLayoutError(msg)
        if self._frozen and offset < HOST_FLOOR:
            msg = f"host write at 0x{offset:X} reaches memory the card writes"
            raise DockLayoutError(msg)
        self._copy[offset:end] = data
        stop_all = _round_up(end, SLOT)
        for start in range(offset // SLOT * SLOT, stop_all, WRITE_SLOTS * SLOT):
            stop = min(start + WRITE_SLOTS * SLOT, stop_all)
            self._session.sram_write(bytes(self._copy[start:stop]), slot_start=start // SLOT)

    def host_copy(self) -> bytes:
        return bytes(self._copy)

    def read(self, offset: int, size: int) -> bytes:
        end = offset + size
        if offset < 0 or size < 0 or end > DOCK_BYTES:
            msg = f"0x{size:X} bytes at 0x{offset:X} is outside the dock's memory"
            raise DockLayoutError(msg)
        if offset >= QUEUE_BYTES:
            return bytes(self._copy[offset:end])
        if end > QUEUE_BYTES:
            msg = f"read of 0x{size:X} bytes at 0x{offset:X} straddles card and host memory"
            raise DockLayoutError(msg)
        if end <= PAGE:
            return self._session.xdata_read(DOCK_WINDOW + offset, size)
        self.pulls += 1
        return self._pull(QUEUE_BYTES)[offset:end]
