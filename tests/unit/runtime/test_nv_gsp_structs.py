import struct

import pytest

from chestnut_runtime.nv_gsp_structs import (
    GSP_FW_WPR_META_MAGIC,
    BootMetadata,
    GspStructError,
    LibosRegion,
    NvCardFacts,
    QueueTxHeader,
    WprPlan,
    boot_regions,
    gsp_arguments,
    registry_table,
    system_info,
)

VRAM = 0x5FF400000  # an RTX 4090 as its scratch register reports it


def test_the_protected_region_is_carved_down_from_the_top_of_memory() -> None:
    plan = WprPlan.for_card(vram_bytes=VRAM, bootloader_bytes=0x9000, image_bytes=0x3D1C000)
    assert plan.vga_workspace_offset == 0x5FF300000
    assert plan.wpr_end == 0x5FF300000
    assert plan.frts_offset == 0x5FF200000
    assert plan.boot_bin_offset == 0x5FF1F7000
    assert plan.gsp_fw_offset == 0x5FB4D0000
    assert plan.gsp_heap_offset == 0x5F3300000
    assert plan.wpr_start == 0x5F3200000
    assert plan.non_wpr_heap_offset == 0x5F3100000


def test_a_card_too_small_for_the_firmware_is_refused() -> None:
    with pytest.raises(GspStructError, match="no room"):
        WprPlan.for_card(vram_bytes=0x8000000, bootloader_bytes=0x9000, image_bytes=0x3D1C000)


def test_the_metadata_puts_each_field_where_gspfwwprmeta_has_it() -> None:
    wpr = WprPlan.for_card(vram_bytes=VRAM, bootloader_bytes=0x9000, image_bytes=0x3D1C000)
    meta = BootMetadata(
        radix3_bus=0x21D000,
        image_bytes=0x3D1C000,
        bootloader_bus=0x214000,
        bootloader_bytes=0x9000,
        bootloader_code_offset=0x4800,
        bootloader_data_offset=0x800,
        bootloader_manifest_offset=0,
        signature_bus=0x213000,
        wpr=wpr,
    ).encode()
    assert len(meta) == 256
    words = struct.unpack_from("<27Q", meta)
    assert words[0] == GSP_FW_WPR_META_MAGIC
    assert words[1] == 1
    assert words[2:11] == (
        0x21D000,
        0x3D1C000,
        0x214000,
        0x9000,
        0x4800,
        0x800,
        0,
        0x213000,
        0x1000,
    )
    assert words[11:15] == (0x5F3100000, 0x5F3100000, 0x100000, 0x5F3200000)
    assert words[15:21] == (0x5F3300000, 0x8100000, 0x5FB4D0000, 0x5FF1F7000, 0x5FF200000, 0x100000)
    assert words[21:25] == (0x5FF300000, VRAM, 0x5FF300000, 0x100000)
    assert not any(meta[200:])


def test_the_firmware_arguments_name_the_queues_and_a_dmem_stack() -> None:
    args = gsp_arguments(queue_table_bus=0x268000, entry_count=37, queue_bytes=0x12000)
    assert len(args) == 72
    assert struct.unpack_from("<QI4xQQ", args) == (0x268000, 37, 0x1000, 0x13000)
    assert args[48] == 1
    assert not any(args[32:48])
    assert not any(args[49:])


def test_a_queue_header_round_trips_and_refuses_what_it_does_not_know() -> None:
    header = QueueTxHeader.for_queue(0x12000)
    assert struct.unpack("<8I", header.encode()) == (0, 0x12000, 0x1000, 17, 0, 1, 32, 0x1000)
    assert QueueTxHeader.decode(header.encode()) == header
    with pytest.raises(GspStructError, match="version 7"):
        QueueTxHeader.decode(struct.pack("<8I", 7, 0, 0, 0, 0, 0, 0, 0))
    with pytest.raises(GspStructError, match="32 bytes"):
        QueueTxHeader.decode(b"\x00" * 8)


def test_the_region_list_has_five_logs_in_card_memory_and_the_arguments_in_the_dock() -> None:
    regions = boot_regions(log_address=0x21F000, arguments_bus=0x27D000)
    assert [r.name for r in regions] == [
        "LOGINIT",
        "LOGINTR",
        "LOGRM",
        "LOGMNOC",
        "LOGKRNL",
        "RMARGS",
    ]
    assert [r.address for r in regions[:5]] == [0x21F000 + 0x10000 * i for i in range(5)]
    encoded = LibosRegion("RMARGS", 0x27D000, 0x1000, 1).encode()
    assert len(encoded) == 32
    assert struct.unpack("<QQQBB6x", encoded) == (
        int.from_bytes(b"RMARGS", "big"),
        0x27D000,
        0x1000,
        1,
        1,
    )
    assert struct.unpack_from("<QQQBB", regions[0].encode())[3:] == (1, 2)


def test_system_info_carries_the_bars_ids_and_passthrough() -> None:
    card = NvCardFacts(VRAM, 0x10000000, 0x800000000, 0x1000000000, 0x268410DE, 0x51071028, 0xA1)
    info = system_info(card)
    assert len(info) == 928
    assert struct.unpack_from("<4Q", info) == (0x10000000, 0x800000000, 0x1000000000, 0)
    assert struct.unpack_from("<Q", info, 32)[0] == 0
    assert struct.unpack_from("<Q", info, 72)[0] == 0x7FFFFFFFF000
    assert struct.unpack_from("<5I", info, 80) == (0x88000, 0x1000, 0x268410DE, 0x51071028, 0xA1)
    assert info[840] == 1
    assert sum(1 for b in info[100:] if b) == 1


def test_the_registry_table_puts_names_after_the_entries() -> None:
    table = registry_table((("Ab", 5), ("Cde", 7)))
    assert struct.unpack_from("<II", table) == (8 + 32 + 7, 2)
    assert struct.unpack_from("<IB3xII", table, 8) == (40, 1, 5, 4)
    assert struct.unpack_from("<IB3xII", table, 24) == (43, 1, 7, 4)
    assert table[40:] == b"Ab\x00Cde\x00"
    assert b"RMForcePcieConfigSave\x00RMSecBusResetEnable\x00" in registry_table()
