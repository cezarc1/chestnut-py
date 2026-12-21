import struct

import pytest

from chestnut_runtime.nv_vbios import (
    FRTS_COMMAND,
    VbiosFormatError,
    find_fwsec,
    frts_command,
    frts_offset_for,
    prepare_fwsec_frts,
)
from tests.unit.runtime.nv_samples import FWSEC_IMAGE_FILL, RomLayout, vbios_rom

LAYOUT = RomLayout()
VRAM = 0x5FF400000


def test_frts_sits_two_megabytes_below_the_top() -> None:
    assert frts_offset_for(VRAM) == 0x5FF200000


def test_the_frts_command_is_44_bytes_in_nvidias_layout() -> None:
    command = frts_command(0x5FF200000)
    assert len(command) == 44
    assert struct.unpack("<IIQII", command[:24]) == (1, 24, 0, 0, 2)
    assert struct.unpack("<5I", command[24:]) == (1, 20, 0x5FF200, 0x100, 2)


def test_the_bit_table_leads_to_the_fwsec_descriptor_signatures_and_image() -> None:
    ucode = find_fwsec(vbios_rom())
    desc = ucode.descriptor
    assert (desc.stored_size, desc.pkc_data_offset, desc.interface_offset) == (0x600, 0x200, 0x10)
    assert (desc.imem_phys_base, desc.imem_load_size, desc.imem_virt_base) == (0x10, 0x100, 0x20)
    assert (desc.dmem_phys_base, desc.dmem_load_size) == (0x30, 0x500)
    assert (desc.engine_id_mask, desc.ucode_id, desc.signature_count) == (0x400, 9, 2)
    assert ucode.signatures == LAYOUT.signatures
    assert len(ucode.image) == 0x600


def test_the_patched_image_runs_frts_with_the_last_signature_and_nothing_else_changes() -> None:
    fwsec = prepare_fwsec_frts(vbios_rom(), vram_bytes=VRAM)
    image, original = fwsec.image, find_fwsec(vbios_rom()).image
    mapper = LAYOUT.imem + LAYOUT.mapper
    command_at = LAYOUT.imem + LAYOUT.command_in
    signature_at = LAYOUT.imem + LAYOUT.pkc
    assert struct.unpack_from("<I", image, mapper + 44)[0] == FRTS_COMMAND
    assert image[command_at : command_at + 44] == frts_command(0x5FF200000)
    assert image[signature_at : signature_at + 0x180] == b"\x22" * 0x180
    changed = {i for i in range(len(image)) if image[i] != original[i]}
    allowed = (
        set(range(mapper + 44, mapper + 48))
        | set(range(command_at, command_at + 44))
        | set(range(signature_at, signature_at + 0x180))
    )
    assert changed <= allowed
    assert fwsec.frts_offset == 0x5FF200000
    load = fwsec.load
    assert (load.code_offset, load.data_offset, load.imem_size, load.dmem_size) == (
        0,
        0x100,
        0x100,
        0x500,
    )
    assert (load.imem_phys, load.imem_virt, load.dmem_phys, load.dmem_virt) == (0x10, 0x20, 0x30, 0)
    assert (load.pkc_offset, load.engine_mask, load.ucode_id) == (0x200, 0x400, 9)
    assert image[0] == FWSEC_IMAGE_FILL


def test_a_rom_without_a_bit_header_is_refused() -> None:
    rom = bytearray(vbios_rom())
    rom[0x1B2] = 0
    with pytest.raises(VbiosFormatError, match="no BIT header"):
        find_fwsec(bytes(rom))


def test_a_rom_without_an_fwsec_entry_is_refused() -> None:
    with pytest.raises(VbiosFormatError, match="no FWSEC-production entry"):
        find_fwsec(vbios_rom(fwsec_app=0x86))


def test_a_truncated_rom_is_refused() -> None:
    with pytest.raises(VbiosFormatError, match="runs past the ROM"):
        find_fwsec(vbios_rom()[:0x1000])
    with pytest.raises(VbiosFormatError, match="outside"):
        find_fwsec(vbios_rom()[:0x100])


def test_a_rom_whose_images_never_reach_an_extended_one_is_refused() -> None:
    rom = bytearray(vbios_rom())
    rom[0x400 + 0x40 + 0x10 : 0x400 + 0x40 + 0x12] = b"\x00\x00"  # second image: length 0
    with pytest.raises(VbiosFormatError, match="length 0"):
        find_fwsec(bytes(rom))


def test_a_descriptor_too_short_for_v3_is_refused() -> None:
    rom = bytearray(vbios_rom())
    struct.pack_into("<I", rom, LAYOUT.descriptor, (40 << 16) | 3)
    with pytest.raises(VbiosFormatError, match="v3 descriptor"):
        find_fwsec(bytes(rom))


def test_an_image_without_a_dmem_mapper_is_refused() -> None:
    rom = bytearray(vbios_rom())
    entry = LAYOUT.image_at + LAYOUT.imem + LAYOUT.interface + 4 + 8
    struct.pack_into("<I", rom, entry, 5)
    with pytest.raises(VbiosFormatError, match="no DMEM mapper"):
        prepare_fwsec_frts(bytes(rom), vram_bytes=VRAM)
