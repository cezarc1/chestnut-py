import struct

import pytest

from chestnut_pci.sram_ring import stream_through_ring
from chestnut_runtime import nv_dock_layout as dm
from chestnut_runtime.nv_boot_plan import ImageStream, compose_nv_boot
from chestnut_runtime.nv_firmware import (
    NvFirmwareSet,
    parse_nv_booter_load,
    parse_nv_bootloader,
    parse_nv_gsp_firmware,
)
from chestnut_runtime.nv_gsp_rpc import read_status_queue
from chestnut_runtime.nv_gsp_structs import GspStructError, NvCardFacts
from chestnut_runtime.nv_vbios import prepare_fwsec_frts
from tests.unit.runtime.nv_samples import booter_blob, bootloader_blob, elf_blob, vbios_rom

VRAM = 0x5FF400000
CARD = NvCardFacts(VRAM, 0x10000000, 0x800000000, 0x1000000000, 0x268410DE, 0x51071028, 0xA1)
IMAGE = bytes((i * 13) & 0xFF for i in range(3 * dm.SLOT + 100))


def firmware(signature: bytes = b"\x5c" * 0x40) -> NvFirmwareSet:
    return NvFirmwareSet(
        booter=parse_nv_booter_load(booter_blob()),
        bootloader=parse_nv_bootloader(bootloader_blob()),
        gsp=parse_nv_gsp_firmware(elf_blob({".fwimage": IMAGE, ".fwsignature_ad10x": signature})),
    )


def test_the_dock_image_holds_each_part_where_the_layout_puts_it() -> None:
    plan = compose_nv_boot(firmware(), vbios_rom(), CARD)
    image, layout = plan.dock_image, plan.layout
    assert len(image) == dm.DOCK_BYTES
    assert (layout.metadata, layout.signature, layout.bootloader) == (0x12000, 0x13000, 0x14000)
    assert image[0x13000:0x13040] == b"\x5c" * 0x40
    assert image[0x14000:0x14100] == firmware().bootloader.image
    assert struct.unpack_from("<Q", image, 0x12000 + 16)[0] == dm.dock_bus(layout.tables)
    assert plan.metadata.image_bytes == len(IMAGE)
    assert struct.unpack_from("<Q", image, dm.QUEUE_TABLE)[0] == 0x268000
    entries = struct.unpack_from("<37Q", image, dm.QUEUE_TABLE)
    assert entries[19:] == tuple(0x200000 + i * 0x1000 for i in range(18))
    assert struct.unpack_from("<QI", image, dm.ARGUMENTS_PAGE) == (0x268000, 37)
    first_region = struct.unpack_from("<Q", image, dm.REGION_LIST_PAGE)[0]
    assert first_region == int.from_bytes(b"LOGINIT", "big")
    assert not any(image[: dm.QUEUE_BYTES])  # the card writes the status queue
    assert not any(image[layout.ring : layout.ring + layout.ring_bytes])
    assert not any(image[dm.TELEMETRY_PAGE :])


def test_two_requests_are_queued_before_the_firmware_starts() -> None:
    plan = compose_nv_boot(firmware(), vbios_rom(), CARD)
    queue = plan.dock_image[dm.COMMAND_QUEUE : dm.COMMAND_QUEUE + dm.QUEUE_BYTES]
    read = read_status_queue(queue, 0)  # the command queue has the same shape
    assert [m.name for m in read.messages] == ["GSP_SET_SYSTEM_INFO", "SET_REGISTRY"]
    assert [m.sequence for m in read.messages] == [0, 1]
    assert (plan.command_queue.next_sequence, plan.command_queue.write_ptr) == (2, 2)
    assert plan.command_queue.msg_count == 17
    assert struct.unpack_from("<I", queue, 32)[0] == 0  # nothing of the status queue read yet


def test_card_memory_is_staged_upward_from_two_megabytes() -> None:
    plan = compose_nv_boot(firmware(), vbios_rom(), CARD)
    fwsec = prepare_fwsec_frts(vbios_rom(), vram_bytes=VRAM)
    stages = [(s.name, s.offset, s.reserved, len(s.data)) for s in plan.card_stages]
    assert stages == [
        ("first page", 0, 0x1000, 0),
        ("FWSEC (FRTS)", 0x200000, 0x1000, 0x600),
        ("booter", 0x201000, 0x1000, 0x400),
        ("firmware logs", 0x202000, 0x50000, 0x50000),
    ]
    assert plan.card_writes()[:3] == (
        (0, bytes(0x1000)),
        (0x200000, bytes(0x1000)),
        (0x200000, fwsec.image),
    )
    assert plan.fwsec.image_offset == 0x200000
    assert plan.fwsec.mailbox is None
    assert plan.booter.image_offset == 0x201000
    assert plan.booter.mailbox == 0x212000
    log_pa = struct.unpack_from("<QQ", plan.dock_image, dm.REGION_LIST_PAGE)[1]
    assert log_pa == 0x202000
    assert plan.frts_offset == 0x5FF200000
    assert (plan.region_list_bus, plan.flush_page_bus, plan.telemetry_page_bus) == (
        0x27E000,
        0x27C000,
        0x27F000,
    )


def test_the_stream_plan_names_each_slot_and_its_gate() -> None:
    plan = compose_nv_boot(firmware(), vbios_rom(), CARD)
    stream = plan.stream
    # a small bootloader and image leave a longer ring: it starts after the page tables
    assert (plan.layout.tables, plan.layout.table_bytes) == (0x15000, 3 * dm.PAGE)
    assert (stream.slots, stream.ring_first_slot, stream.ring_slots) == (4, 6, 20)
    assert stream.slot_data(0) == IMAGE[: dm.SLOT]
    assert stream.slot_data(3) == IMAGE[3 * dm.SLOT :].ljust(dm.SLOT, b"\x00")
    assert stream.gate_bus(3) == 0x200000 + 9 * dm.SLOT
    with pytest.raises(IndexError):
        stream.slot_data(4)


def test_the_real_image_streams_through_the_ring_with_one_gate_per_nine_slots() -> None:
    stream = ImageStream(image=b"", slots=3911, ring_first_slot=16, ring_slots=10)
    gates: list[int] = []
    arms: list[int] = []
    stream_through_ring(
        stream.slots,
        stream.ring_slots,
        arm=lambda s: arms.append(stream.ring_slot(s)),
        send=lambda _s: None,
        wait_for_gate=gates.append,
        start=lambda: None,
    )
    assert gates[:3] == [9, 18, 27]
    assert len(gates) == 434
    assert set(arms) == set(range(16, 26))
    assert stream.gate_bus(10) == stream.gate_bus(0) == 0x240000


def test_a_signature_longer_than_its_page_is_refused() -> None:
    with pytest.raises(GspStructError, match="one page"):
        compose_nv_boot(firmware(b"\x01" * 0x1001), vbios_rom(), CARD)
