"""Small synthetic NVIDIA firmware files and a ROM, laid out the way the real ones are."""

import struct
from dataclasses import dataclass

BOOTER_PATCH_LOC = 0x10
BOOTER_SIGNATURES = (b"\xa0" * 0x20, b"\xb1" * 0x20)
BOOTER_IMAGE = bytes(i & 0xFF for i in range(0x400))
BOOTLOADER_IMAGE = bytes((i * 7) & 0xFF for i in range(0x100))


def bin_header(*, header_offset: int, data_offset: int, data_size: int, total: int) -> bytes:
    return struct.pack("<6I", 0x10DE, 1, total, header_offset, data_offset, data_size)


def booter_blob(*, selected: int = 1, num_sig: int = 2) -> bytes:
    blob = bytearray(0x600)
    blob[0:24] = bin_header(header_offset=0x18, data_offset=0x200, data_size=0x400, total=0x600)
    blob[0x18 : 0x18 + 36] = struct.pack(
        "<9I", 0x100, 0x20 * num_sig, 0x40, 0x44, 0, 0, 0x48, 0x60, 0x24
    )
    struct.pack_into("<III", blob, 0x40, BOOTER_PATCH_LOC, 0x20 * selected, num_sig)
    struct.pack_into("<5I", blob, 0x60, 0, 0x100, 0x300, 0x100, 1)
    struct.pack_into("<4I", blob, 0x74, 0x100, 0x200, 0, 0)
    blob[0x100:0x140] = b"".join(BOOTER_SIGNATURES)
    blob[0x200:0x600] = BOOTER_IMAGE
    return bytes(blob)


def bootloader_blob(*, code: int = 0x40, data: int = 0x20, manifest: int = 0x10) -> bytes:
    blob = bytearray(0x180)
    blob[0:24] = bin_header(header_offset=0x18, data_offset=0x80, data_size=0x100, total=0x180)
    desc = [0] * 21
    desc[8], desc[10], desc[12] = manifest, data, code
    blob[0x18 : 0x18 + 84] = struct.pack("<21I", *desc)
    blob[0x80:0x180] = BOOTLOADER_IMAGE
    return bytes(blob)


def elf_blob(sections: dict[str, bytes]) -> bytes:
    """Build a little-endian 64-bit ELF with the given sections, a null section and a name table."""
    names = b"\x00"
    name_at = {}
    for name in [*sections, ".shstrtab"]:
        name_at[name] = len(names)
        names += name.encode() + b"\x00"
    body = bytearray(64)
    placed = []
    for name, data in [*sections.items(), (".shstrtab", names)]:
        placed.append((name, len(body), len(data)))
        body += data
    section_offset = len(body)
    count = len(placed) + 1
    headers = bytearray(64)  # the null section
    for name, offset, size in placed:
        headers += struct.pack("<IIQQQQIIQQ", name_at[name], 1, 0, 0, offset, size, 0, 0, 1, 0)
    ident = b"\x7fELF\x02\x01\x01" + bytes(9)
    body[0:64] = struct.pack(
        "<16sHHIQQQIHHHHHH",
        ident,
        1,
        243,
        1,
        0,
        0,
        section_offset,
        0,
        64,
        0,
        0,
        64,
        count,
        count - 1,
    )
    return bytes(body + headers)


@dataclass(frozen=True, slots=True)
class RomLayout:
    expansion: int = 0x400
    descriptor: int = 0xA00
    imem: int = 0x100
    stored: int = 0x600
    pkc: int = 0x200
    interface: int = 0x10
    mapper: int = 0x30  # DMEM offset of the mapper
    command_in: int = 0x70  # DMEM offset of the mapper's input buffer
    signatures: bytes = b"\x11" * 0x180 + b"\x22" * 0x180

    @property
    def desc_size(self) -> int:
        return 44 + len(self.signatures)

    @property
    def image_at(self) -> int:
        return self.descriptor + self.desc_size


FWSEC_IMAGE_FILL = 0x5A


def vbios_rom(layout: RomLayout = RomLayout(), *, fwsec_app: int = 0x85) -> bytes:
    """Three ROM images (base, EFI, extended) with a BIT table that leads to an FWSEC ucode."""
    rom = bytearray(0x2000)

    def pci_image(at: int, pointer: int, blocks: int, code_type: int) -> None:
        struct.pack_into("<H", rom, at + 0x18, pointer)
        struct.pack_into("<H", rom, at + pointer + 0x10, blocks)
        rom[at + pointer + 0x14] = code_type

    pci_image(0x000, 0x40, 2, 0x00)
    pci_image(0x400, 0x40, 2, 0x03)
    pci_image(0x800, 0x20, 8, 0xE0)
    rom[0x1B0:0x1BC] = struct.pack("<HIHBBBB", 0xB8FF, 0x00544942, 0x100, 12, 6, 2, 0)
    rom[0x1BC:0x1C8] = struct.pack("<BBHH", 0x32, 1, 8, 0x380) + struct.pack(
        "<BBHH", 0x70, 2, 4, 0x300
    )
    table = 0x900
    struct.pack_into("<I", rom, 0x300, table - layout.expansion)
    rom[table : table + 6] = bytes([1, 6, 6, 2, 3, 44])
    struct.pack_into("<BBI", rom, table + 6, 0x01, 0, 0)
    struct.pack_into("<BBI", rom, table + 12, fwsec_app, 0, layout.descriptor - layout.expansion)
    struct.pack_into(
        "<IIIIIIIIIHBBHH",
        rom,
        layout.descriptor,
        (layout.desc_size << 16) | 3,
        layout.stored,
        layout.pkc,
        layout.interface,
        0x10,  # IMEM physical base
        layout.imem,
        0x20,  # IMEM virtual base
        0x30,  # DMEM physical base
        layout.stored - layout.imem,
        0x400,
        9,
        2,
        0,
        0,
    )
    rom[layout.descriptor + 44 : layout.image_at] = layout.signatures
    image = bytearray([FWSEC_IMAGE_FILL]) * layout.stored
    header = layout.imem + layout.interface
    image[header : header + 4] = bytes([1, 4, 8, 2])
    struct.pack_into("<IIII", image, header + 4, 1, 0x50, 4, layout.mapper)
    struct.pack_into("<I", image, layout.imem + layout.mapper + 8, layout.command_in)
    rom[layout.image_at : layout.image_at + layout.stored] = image
    return bytes(rom)
