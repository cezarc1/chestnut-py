import itertools
import struct

import pytest

from chestnut_runtime import nv_dock_layout as dm
from chestnut_runtime.nv_dock_layout import (
    DockLayoutError,
    DockRegion,
    NvDockLayout,
    NvDockMemory,
    check_regions,
    image_slots,
    radix3_tables,
)

IMAGE_PAGES = 15644  # the 570.190 firmware image: 64,077,824 bytes
BOOTLOADER = 0x9000


def layout() -> NvDockLayout:
    return NvDockLayout.for_boot(bootloader_bytes=BOOTLOADER, image_pages=IMAGE_PAGES)


def test_the_layout_is_the_one_verified_on_hardware() -> None:
    regions = {region.name: (region.offset, region.size) for region in layout().regions()}
    assert regions == {
        "status queue": (0x00000, 0x12000),
        "boot metadata": (0x12000, 0x1000),
        "signature": (0x13000, 0x1000),
        "bootloader": (0x14000, 0x9000),
        "page tables": (0x1D000, 33 * 0x1000),
        "image ring": (0x40000, 0x28000),
        "queue page table": (0x68000, 0x1000),
        "command queue": (0x69000, 0x12000),
        "flush page": (0x7C000, 0x1000),
        "firmware arguments": (0x7D000, 0x1000),
        "region list": (0x7E000, 0x1000),
        "telemetry page": (0x7F000, 0x1000),
    }
    assert (layout().ring_first_slot, layout().ring_slots) == (16, 10)
    assert dm.dock_bus(0x68000) == 0x268000


def test_regions_are_ordered_do_not_overlap_and_fit() -> None:
    regions = layout().regions()
    for first, second in itertools.pairwise(regions):
        assert first.end <= second.offset
    assert regions[-1].end == dm.DOCK_BYTES


def test_overlapping_or_outside_regions_are_refused() -> None:
    with pytest.raises(DockLayoutError, match="overlaps"):
        check_regions((DockRegion("a", 0, 0x2000), DockRegion("b", 0x1000, 0x1000)))
    with pytest.raises(DockLayoutError, match="does not fit"):
        check_regions((DockRegion("a", dm.DOCK_BYTES - 0x800, 0x1000),))
    with pytest.raises(DockLayoutError, match="does not fit"):
        check_regions((DockRegion("empty", 0x1000, 0),))


def test_layout_refuses_a_bootloader_that_leaves_no_ring() -> None:
    with pytest.raises(DockLayoutError, match="ring"):
        NvDockLayout.for_boot(bootloader_bytes=0x50000, image_pages=IMAGE_PAGES)


def test_layout_refuses_an_image_too_big_for_one_middle_page() -> None:
    with pytest.raises(DockLayoutError, match="middle table page"):
        NvDockLayout.for_boot(bootloader_bytes=BOOTLOADER, image_pages=512 * 513)


def test_nothing_the_host_writes_after_boot_shares_a_slot_with_the_status_queue() -> None:
    status_slots = {offset // dm.SLOT for offset in range(0, dm.QUEUE_BYTES, dm.PAGE)}
    for start in (dm.QUEUE_TABLE, dm.COMMAND_QUEUE, dm.TELEMETRY_PAGE):
        assert start // dm.SLOT not in status_slots
    assert max(status_slots) < dm.HOST_FLOOR // dm.SLOT


def test_the_real_image_streams_as_3911_slots() -> None:
    assert image_slots(64077824) == 3911
    assert image_slots(dm.SLOT) == 1
    assert image_slots(dm.SLOT + 1) == 2


def test_radix3_tables_point_every_image_page_into_the_ring() -> None:
    tables = radix3_tables(layout(), IMAGE_PAGES)
    assert len(tables) == 33 * dm.PAGE  # one top page, one middle page, 31 leaf pages
    words = struct.unpack(f"<{len(tables) // 8}Q", tables)
    bus = dm.DOCK_BUS_BASE + layout().tables
    assert words[0] == bus + dm.PAGE
    assert not any(words[1:512])
    assert list(words[512 : 512 + 31]) == [bus + (2 + i) * dm.PAGE for i in range(31)]
    assert not any(words[512 + 31 : 1024])
    ring_bus = dm.DOCK_BUS_BASE + layout().ring
    leaves = words[1024:]
    assert leaves[0] == ring_bus
    assert leaves[1] == ring_bus + dm.PAGE
    assert leaves[39] == ring_bus + 39 * dm.PAGE
    assert leaves[40] == ring_bus  # wraps after 160 KB
    assert leaves[IMAGE_PAGES - 1] == ring_bus + ((IMAGE_PAGES - 1) * dm.PAGE) % layout().ring_bytes
    assert not any(leaves[IMAGE_PAGES:])


def test_radix3_tables_refuse_more_pages_than_the_layout_has_leaves_for() -> None:
    with pytest.raises(DockLayoutError, match="leaf pages"):
        radix3_tables(layout(), 32 * 512)


class FakeSession:
    def __init__(self) -> None:
        self.writes: list[tuple[int, bytes]] = []
        self.window_reads: list[tuple[int, int]] = []
        self.window = bytes(range(256)) * 16

    def sram_write(self, data: bytes | bytearray | memoryview, *, slot_start: int = 0) -> None:
        self.writes.append((slot_start, bytes(data)))

    def xdata_read(self, address: int, size: int) -> bytes:
        self.window_reads.append((address, size))
        offset = address - dm.DOCK_WINDOW
        return self.window[offset : offset + size]


def make(pulled: bytes = b"") -> tuple[NvDockMemory, FakeSession, list[int]]:
    session, pulls = FakeSession(), list[int]()

    def pull(size: int) -> bytes:
        pulls.append(size)
        return pulled[:size].ljust(size, b"\x00")

    return NvDockMemory(session, pull), session, pulls


def test_a_write_sends_whole_slots() -> None:
    memory, session, _ = make()
    memory.write(0x68200, b"\xaa" * 0x48)
    slot, data = session.writes[-1]
    assert slot == 0x68000 // dm.SLOT
    assert len(data) == dm.SLOT
    assert data[0x200:0x248] == b"\xaa" * 0x48
    assert not any(data[:0x200])


def test_a_write_keeps_what_sits_later_in_the_same_slot() -> None:
    memory, session, _ = make()
    memory.write(0x13000, b"\x55" * 16)
    memory.write(0x12000, b"\x66" * 16)
    _, data = session.writes[-1]
    assert data[0x2000:0x2010] == b"\x66" * 16
    assert data[0x3000:0x3010] == b"\x55" * 16


def test_a_long_write_goes_out_four_slots_at_a_time() -> None:
    memory, session, _ = make()
    memory.write(0x1D000, b"\x77" * (33 * dm.PAGE))  # the page tables: slots 7 to 15
    sent = session.writes[-3:]
    assert [(slot, len(data)) for slot, data in sent] == [
        (7, 4 * dm.SLOT),
        (11, 4 * dm.SLOT),
        (15, dm.SLOT),
    ]
    assert sent[0][1][0x1000:0x1004] == b"\x77" * 4
    assert not any(sent[0][1][:0x1000])


def test_a_write_that_ends_on_a_slot_boundary_leaves_the_next_slot_alone() -> None:
    memory, session, _ = make()
    memory.write(0x6BFF0, b"\x99" * 16)
    assert [(slot, len(data)) for slot, data in session.writes] == [(0x68000 // dm.SLOT, dm.SLOT)]


def test_after_freezing_the_host_cannot_write_where_the_card_writes() -> None:
    memory, session, _ = make()
    memory.write(0x12000, b"\x01" * 16)
    memory.freeze()
    assert memory.frozen
    with pytest.raises(DockLayoutError, match="card writes"):
        memory.write(0x12000, b"\x02" * 16)
    with pytest.raises(DockLayoutError, match="card writes"):
        memory.write(0x13FFC, b"\x02" * 4)
    memory.write(dm.HOST_FLOOR, b"\x03" * 4)
    assert session.writes[-1][0] == dm.HOST_FLOOR // dm.SLOT


def test_reads_of_host_memory_come_from_the_hosts_copy() -> None:
    memory, session, pulls = make()
    memory.write(0x69000, b"hello world!")
    assert memory.read(0x69000, 12) == b"hello world!"
    assert memory.host_copy()[0x69000:0x6900C] == b"hello world!"
    assert not session.window_reads
    assert not pulls


def test_the_status_queue_header_is_read_through_the_docks_window() -> None:
    memory, session, pulls = make()
    assert memory.read(0x10, 4) == bytes([0x10, 0x11, 0x12, 0x13])
    assert session.window_reads == [(dm.DOCK_WINDOW + 0x10, 4)]
    assert not pulls


def test_status_queue_messages_are_pulled_from_the_dock() -> None:
    body = bytes(i & 0xFF for i in range(dm.QUEUE_BYTES))
    memory, session, pulls = make(body)
    assert memory.read(0x1030, 0x20) == body[0x1030:0x1050]
    assert memory.read(dm.PAGE - 8, 16) == body[dm.PAGE - 8 : dm.PAGE + 8]
    assert pulls == [dm.QUEUE_BYTES, dm.QUEUE_BYTES]
    assert memory.pulls == 2
    assert not session.window_reads


def test_reads_across_card_and_host_memory_or_outside_it_are_refused() -> None:
    memory, _, _ = make()
    with pytest.raises(DockLayoutError, match="straddles"):
        memory.read(dm.QUEUE_BYTES - 4, 8)
    with pytest.raises(DockLayoutError, match="outside"):
        memory.read(dm.DOCK_BYTES - 4, 8)
    with pytest.raises(DockLayoutError, match="outside"):
        memory.write(dm.DOCK_BYTES - 4, bytes(8))
