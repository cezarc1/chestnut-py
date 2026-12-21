"""The pure parts under TinyGrad's NVIDIA boot: views, the BAR path, the dock layout, the stream.

A bug in any of these looks exactly like "the card does not answer", so they are checked here,
with no card and no TinyGrad. The layout, page tables and stream schedule are the existing
``nv_dock_layout``, ``nv_boot_plan`` and ``chestnut_pci.sram_ring`` functions the TinyGrad boot
uses; the values are the ones the spike's own tests asserted.
"""

import array
import itertools
import struct

import pytest

from chestnut_pci.pci import PciBarInfo, PciBdf
from chestnut_pci.sram_ring import stream_through_ring
from chestnut_runtime.nv_boot_plan import ImageStream
from chestnut_runtime.nv_boot_shared import NvCardNeedsResetError
from chestnut_runtime.nv_dock_layout import (
    DOCK_BUS_BASE,
    DOCK_BYTES,
    PAGE,
    SLOT,
    DockLayoutError,
    NvDockLayout,
    image_slots,
    radix3_tables,
)
from chestnut_runtime.nv_tg_card import BarBackend, NvTgPciDevice, View

BAR0 = 0x1000_0000
BOOTLOADER = 0x9000  # the 570.190 bootloader rounds up to 0x9000 bytes


class DictMemory:
    """Byte-addressed memory in a dictionary: unwritten bytes read as zero."""

    def __init__(self) -> None:
        self.bytes: dict[int, int] = {}

    def read(self, offset: int, size: int) -> bytes:
        return bytes(self.bytes.get(offset + i, 0) for i in range(size))

    def write(self, offset: int, data: bytes) -> None:
        self.bytes.update((offset + i, byte) for i, byte in enumerate(data))


class FakeSession:
    """The session calls a BAR makes, recording which pipe each one took."""

    def __init__(self) -> None:
        self.memory = DictMemory()
        self.calls: list[tuple[str, int, int]] = []
        self.config: dict[int, int] = {0: 0x268410DE}

    def pcie_peek_u32(self, address: int) -> int:
        self.calls.append(("peek", address, 4))
        return int.from_bytes(self.memory.read(address, 4), "little")

    def pcie_poke_u32(self, address: int, value: int) -> None:
        self.calls.append(("poke", address, 4))
        self.memory.write(address, value.to_bytes(4, "little"))

    def pcie_mem_read(self, address: int, size: int) -> bytes:
        assert address % 4 == 0, "PCIe memory access is whole dwords"
        assert size % 4 == 0, "PCIe memory access is whole dwords"
        self.calls.append(("bulk read", address, size))
        return self.memory.read(address, size)

    def pcie_mem_write(self, address: int, data: bytes) -> None:
        assert address % 4 == 0, "PCIe memory access is whole dwords"
        assert len(data) % 4 == 0, "PCIe memory access is whole dwords"
        self.calls.append(("bulk write", address, len(data)))
        self.memory.write(address, bytes(data))

    def pci_config_read(
        self, bus: int, device: int, function: int, offset: int, size: int = 4
    ) -> int:
        assert (bus, device, function) == (2, 0, 0)
        return self.config.get(offset, 0) & ((1 << (8 * size)) - 1)

    def pci_config_write(  # noqa: PLR0913, PLR0917 - the session's own signature
        self, bus: int, device: int, function: int, offset: int, value: int, size: int = 4
    ) -> None:
        assert (bus, device, function) == (2, 0, 0)
        self.config[offset] = value & ((1 << (8 * size)) - 1)


class FakeEndpoint:
    bdf = PciBdf(2, 0, 0)
    bridge_bdfs = (PciBdf(0, 0, 0), PciBdf(1, 0, 0))

    def bar(self, bar_index: int) -> PciBarInfo:
        return {
            0: PciBarInfo(0, BAR0, 0x100_0000, prefetch=False, is_64bit=True),
            1: PciBarInfo(1, 0x8_0000_0000, 0x8_0000_0000, prefetch=True, is_64bit=True),
        }[bar_index]


# -- the view TinyGrad reads and writes through ---------------------------------------------


def test_a_dword_view_reads_and_writes_integers_little_endian() -> None:
    memory = DictMemory()
    registers = View(memory, 0x10, 0x20, "I")
    registers[3] = 0xDEADBEEF
    assert registers[3] == 0xDEADBEEF
    assert memory.read(0x1C, 4) == struct.pack("<I", 0xDEADBEEF)
    assert len(registers) == 8


def test_a_slice_of_a_dword_view_is_a_list_and_of_a_byte_view_is_bytes() -> None:
    memory = DictMemory()
    view = View(memory, 0, 0x100)
    view[:8] = struct.pack("<II", 1, 2)
    assert view.view(fmt="I")[0:2] == [1, 2]
    assert view[:8] == struct.pack("<II", 1, 2)


def test_a_qword_slice_takes_a_list_or_an_array() -> None:
    memory = DictMemory()
    view = View(memory, 0, 0x100)
    view.view(16, 16, fmt="Q")[:] = array.array("Q", [5, 6])
    assert view.view(16, 16, fmt="Q")[:] == [5, 6]
    view.view(32, 16, fmt="Q")[:] = [7, 0x1_0000_0002]
    assert view[40:48] == struct.pack("<Q", 0x1_0000_0002)


def test_nested_views_add_their_offsets_and_keep_their_bounds() -> None:
    memory = DictMemory()
    inner = View(memory, 0, 0x1000).view(0x100, 0x40).view(0x10)
    assert len(inner) == 0x30
    inner[:4] = b"\xaa\xbb\xcc\xdd"
    assert memory.read(0x110, 4) == b"\xaa\xbb\xcc\xdd"
    with pytest.raises(IndexError):
        inner[0x2E:0x32] = bytes(4)
    with pytest.raises(IndexError):
        View(memory, 0, 0x100).view(0xF0, 0x20)


def test_stepped_slices_and_wrong_lengths_are_refused() -> None:
    view = View(DictMemory(), 0, 0x100)
    with pytest.raises(IndexError, match="stepped"):
        view[0:8:2]
    with pytest.raises(ValueError, match="length"):
        view[:8] = bytes(6)


# -- a BAR: single registers on the control pipe, everything else streamed --------------------


def test_a_single_register_goes_on_the_control_pipe_and_a_block_on_the_bulk_pipe() -> None:
    session = FakeSession()
    registers = View(BarBackend(session, BAR0, 0x1000), 0, 0x1000, "I")
    registers[0x40] = 7
    assert registers[0x40] == 7
    registers[0:4] = [1, 2, 3, 4]
    assert registers[0:4] == [1, 2, 3, 4]
    assert session.calls == [
        ("poke", BAR0 + 0x100, 4),
        ("peek", BAR0 + 0x100, 4),
        ("bulk write", BAR0, 16),
        ("bulk read", BAR0, 16),
    ]


def test_an_unaligned_bar_write_keeps_the_neighbouring_bytes() -> None:
    view = View(BarBackend(FakeSession(), BAR0, 0x100), 0, 0x100)
    view[:12] = bytes(range(1, 13))
    view[3:10] = b"\xff" * 7
    assert view[:12] == bytes([1, 2, 3]) + b"\xff" * 7 + bytes([11, 12])
    assert view[5:11] == bytes([0xFF] * 5 + [11])


def test_a_bar_access_past_its_end_is_refused() -> None:
    backend = BarBackend(FakeSession(), BAR0, 0x100)
    with pytest.raises(IndexError):
        backend.read(0xFE, 4)
    with pytest.raises(IndexError):
        backend.write(0x100, bytes(4))


# -- the PCI device TinyGrad's NVDev is handed ----------------------------------------------


def test_the_pci_device_maps_bars_and_reaches_configuration_space() -> None:
    session = FakeSession()
    device = NvTgPciDevice(session, FakeEndpoint())
    assert device.pcibus.startswith("usb")  # TinyGrad then reports no bus number to the firmware
    assert device.bar_info(1) == (0x8_0000_0000, 0x8_0000_0000)
    mmio = device.map_bar(0, fmt="I")
    assert len(mmio) == 0x100_0000 // 4
    window = device.map_bar(bar=0, off=0xBB0000, size=0x10000, fmt="I")
    window[1] = 9
    assert session.memory.read(BAR0 + 0xBB0004, 4) == (9).to_bytes(4, "little")
    assert device.read_config(0, 2) == 0x10DE
    device.write_config_flush(4, 0x7, 2)
    assert session.config[4] == 0x7


def test_the_pci_device_has_no_host_memory_and_refuses_to_reset_the_card() -> None:
    device = NvTgPciDevice(FakeSession(), FakeEndpoint())
    with pytest.raises(DockLayoutError, match="host memory"):
        device.alloc_sysmem(0x1000)
    with pytest.raises(NvCardNeedsResetError, match="reset"):
        device.reset()


# -- the dock's layout, the image's page tables, and the stream schedule ---------------------


def test_the_dock_layout_regions_do_not_overlap_and_end_at_the_end_of_the_dock() -> None:
    regions = NvDockLayout.for_boot(bootloader_bytes=BOOTLOADER, image_pages=15644).regions()
    ordered = sorted(regions, key=lambda region: region.offset)
    assert all(a.end <= b.offset for a, b in itertools.pairwise(ordered))
    assert ordered[0].offset == 0
    assert ordered[-1].end == DOCK_BYTES == 0x80000


def _words(tables: bytes) -> tuple[int, ...]:
    return tuple(int(word) for word in struct.unpack(f"<{len(tables) // 8}Q", tables))


def test_the_page_tables_of_a_three_page_image() -> None:
    layout = NvDockLayout.for_boot(bootloader_bytes=BOOTLOADER, image_pages=3)
    words = _words(radix3_tables(layout, 3))
    bus, ring = DOCK_BUS_BASE + layout.tables, DOCK_BUS_BASE + layout.ring
    assert len(words) == 3 * PAGE // 8  # top, middle, one leaf page
    assert words[0] == bus + PAGE
    assert not any(words[1:512])
    assert words[512] == bus + 2 * PAGE
    assert not any(words[513:1024])
    assert words[1024:1027] == (ring, ring + PAGE, ring + 2 * PAGE)
    assert not any(words[1027:])


def test_the_page_tables_of_a_16385_page_image_wrap_around_the_ring() -> None:
    layout = NvDockLayout.for_boot(bootloader_bytes=BOOTLOADER, image_pages=16385)
    assert (layout.ring, layout.ring_slots) == (0x40000, 10)  # 35 table pages end at the ring
    words = _words(radix3_tables(layout, 16385))
    bus, ring = DOCK_BUS_BASE + layout.tables, DOCK_BUS_BASE + layout.ring
    assert len(words) == 35 * PAGE // 8
    assert list(words[512 : 512 + 33]) == [bus + (2 + i) * PAGE for i in range(33)]
    leaves = words[1024:]
    assert leaves[39] == ring + 39 * PAGE
    assert leaves[40] == ring  # wraps after 160 KB
    assert leaves[16384] == ring + (16384 * PAGE) % layout.ring_bytes
    assert not any(leaves[16385:])
    with pytest.raises(DockLayoutError):
        radix3_tables(layout, 33 * 512 + 1)


@pytest.mark.parametrize("ring", [2, 10])
def test_an_image_of_two_and_a_half_slots_streams_as_three_with_the_last_zero_padded(
    ring: int,
) -> None:
    image = bytes((i * 7) & 0xFF for i in range(SLOT * 5 // 2))
    slots = image_slots(len(image))
    stream = ImageStream(image=image, slots=slots, ring_first_slot=16, ring_slots=ring)
    events: list[tuple[str, int]] = []
    sent: list[bytes] = []

    def send(slot: int) -> None:
        events.append(("send", slot))
        sent.append(stream.slot_data(slot))

    stream_through_ring(
        stream.slots,
        stream.ring_slots,
        arm=lambda slot: events.append(("arm", stream.ring_slot(slot))),
        send=send,
        wait_for_gate=lambda slot: events.append(("gate", slot)),
        start=lambda: events.append(("start", -1)),
    )
    assert stream.slots == 3
    assert b"".join(sent) == image + bytes(SLOT // 2)
    assert [e for e in events if e[0] == "arm"] == [("arm", 16 + i % ring) for i in range(3)]
    assert events.index(("start", -1)) == min(3, ring)  # every first-ring arm, then the loader
    assert [e for e in events if e[0] == "gate"] == ([("gate", 1)] if ring == 2 else [])
