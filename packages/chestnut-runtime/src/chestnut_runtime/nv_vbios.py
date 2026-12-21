"""From the card's ROM to the FWSEC ucode that carves out the FRTS region, ready to stage.

The ROM (read through BAR0 at ``0x300000``) is a chain of PCI expansion-ROM images. The BIT
table in the first image points, through its Falcon-data token, at the ucode table in the
extended image; its FWSEC-production entry names a descriptor, the signatures after it, and
the ucode image after those. The image is then patched the way the driver does before running
it: the DMEM mapper's ``init_cmd`` set to the FRTS command, the command's arguments written to
the mapper's input buffer, and the last signature written over the image's signature slot.
"""

import struct
from dataclasses import dataclass
from typing import Final

from chestnut_runtime.nv_firmware import HsLoadParameters, NvFirmwareFormatError

VBIOS_BAR0_OFFSET: Final = 0x300000
VBIOS_BYTES: Final = 0x100000
FRTS_COMMAND: Final = 0x15
FRTS_REGION_SIZE_4K: Final = 0x100
FRTS_RESERVED_BELOW_TOP: Final = 0x200000  # FRTS ends 1 MB below the top; it is 1 MB long

_PCI_DATA_POINTER = 0x18
_PCI_DATA_IMAGE_LENGTH = 0x10
_PCI_DATA_CODE_TYPE = 0x14
_ROM_BLOCK = 512
_CODE_TYPE_BASE = 0x00
_CODE_TYPE_EXTENDED = 0xE0
_BIT_ADDRESS = 0x1B0
_BIT_SIGNATURE = 0x00544942  # "BIT\0"
_BIT_HEADER = struct.Struct("<HIHBBBB")
_BIT_TOKEN = struct.Struct("<BBHH")
_BIT_TOKEN_FALCON_DATA = 0x70
_FALCON_DATA_VERSION = 2
_FALCON_DATA_MIN_SIZE = 4
_UCODE_TABLE_HEADER = struct.Struct("<BBBBBB")
_UCODE_TABLE_ENTRY = struct.Struct("<BBI")
_APP_FWSEC_PROD = 0x85
_DESC_V3 = struct.Struct("<IIIIIIIIIHBBHH")
_DESC_V3_SIZE = 44
_APP_INTERFACE_HEADER = struct.Struct("<BBBB")
_APP_INTERFACE_ENTRY = struct.Struct("<II")
_APP_INTERFACE_DMEM_MAPPER = 4
_DMEM_MAPPER_CMD_IN_OFFSET = 8
_DMEM_MAPPER_INIT_CMD = 44
_DMEM_MAPPER_SIZE = 64
_SIGNATURE_SLOT = 0x180
_IMAGE_ALIGN = 256
_FRTS_CMD = struct.Struct("<IIQII" + "IIIII")
_READ_VBIOS_DESC_SIZE = 24
_FRTS_REGION_DESC_SIZE = 20
_DESC_VERSION = 1
_READ_VBIOS_FLAGS = 2
_FRTS_MEDIA_FB = 2
_SHIFT_4K = 12


class VbiosFormatError(NvFirmwareFormatError):
    """The ROM does not hold an FWSEC ucode laid out the way this boot reads it."""


@dataclass(frozen=True, slots=True)
class FwsecDescriptor:
    """``FALCON_UCODE_DESC_V3``: the FWSEC ucode's size, load layout and signature slot."""

    stored_size: int
    pkc_data_offset: int
    interface_offset: int
    imem_phys_base: int
    imem_load_size: int
    imem_virt_base: int
    dmem_phys_base: int
    dmem_load_size: int
    engine_id_mask: int
    ucode_id: int
    signature_count: int


@dataclass(frozen=True, slots=True)
class FwsecUcode:
    """The FWSEC ucode as the ROM holds it."""

    descriptor: FwsecDescriptor
    signatures: bytes
    image: bytes


@dataclass(frozen=True, slots=True)
class FwsecFrts:
    """The FWSEC image patched to run the FRTS command, and how to start it on the GSP falcon."""

    image: bytes
    load: HsLoadParameters
    frts_offset: int


def _read(layout: struct.Struct, rom: bytes, offset: int, what: str) -> tuple[int, ...]:
    if offset < 0 or offset + layout.size > len(rom):
        msg = f"{what} at 0x{offset:X} is outside the {len(rom)}-byte ROM"
        raise VbiosFormatError(msg)
    return tuple(int(value) for value in layout.unpack_from(rom, offset))


def _u16(rom: bytes, offset: int, what: str) -> int:
    return _read(struct.Struct("<H"), rom, offset, what)[0]


def _expansion_rom_offset(rom: bytes) -> int:
    """Where the extended image's offsets count from: the start of the last base image."""
    offset, base_size = 0, None
    while True:
        pci_data = offset + _u16(rom, offset + _PCI_DATA_POINTER, "a PCI data pointer")
        length = _u16(rom, pci_data + _PCI_DATA_IMAGE_LENGTH, "an image length") * _ROM_BLOCK
        (code_type,) = _read(struct.Struct("<B"), rom, pci_data + _PCI_DATA_CODE_TYPE, "a type")
        if code_type == _CODE_TYPE_EXTENDED:
            if base_size is None:
                msg = "the ROM's extended image comes before any base image"
                raise VbiosFormatError(msg)
            return offset - base_size
        if code_type == _CODE_TYPE_BASE:
            base_size = length
        if length == 0:
            msg = f"the ROM image at 0x{offset:X} has length 0 and no extended image follows"
            raise VbiosFormatError(msg)
        offset += length


def find_fwsec(rom: bytes) -> FwsecUcode:
    """Find the FWSEC-production ucode through the BIT table's Falcon-data token."""
    expansion = _expansion_rom_offset(rom)
    _id, signature, _bcd, header_size, token_size, token_count, _sum = _read(
        _BIT_HEADER, rom, _BIT_ADDRESS, "the BIT header"
    )
    if signature != _BIT_SIGNATURE:
        msg = f"no BIT header at 0x{_BIT_ADDRESS:X} (signature 0x{signature:08X})"
        raise VbiosFormatError(msg)
    found: tuple[int, int] | None = None
    for index in range(token_count):
        token_id, version, size, pointer = _read(
            _BIT_TOKEN, rom, _BIT_ADDRESS + header_size + index * token_size, "a BIT token"
        )
        if (
            token_id != _BIT_TOKEN_FALCON_DATA
            or version != _FALCON_DATA_VERSION
            or size < _FALCON_DATA_MIN_SIZE
        ):
            continue
        (table_pointer,) = _read(struct.Struct("<I"), rom, pointer, "the Falcon data")
        table = expansion + table_pointer
        _ver, entries_at, entry_size, entry_count, _dv, _ds = _read(
            _UCODE_TABLE_HEADER, rom, table, "the ucode table"
        )
        for entry in range(entry_count):
            app_id, _target, desc_pointer = _read(
                _UCODE_TABLE_ENTRY, rom, table + entries_at + entry * entry_size, "a ucode entry"
            )
            if app_id == _APP_FWSEC_PROD:
                desc_offset = expansion + desc_pointer
                (version_word,) = _read(struct.Struct("<I"), rom, desc_offset, "a descriptor")
                found = (desc_offset, version_word >> 16)
    if found is None:
        msg = "the ROM's ucode table has no FWSEC-production entry"
        raise VbiosFormatError(msg)
    desc_offset, desc_size = found
    if desc_size < _DESC_V3_SIZE:
        msg = f"the FWSEC descriptor is {desc_size} bytes; a v3 descriptor is {_DESC_V3_SIZE}"
        raise VbiosFormatError(msg)
    fields = _read(_DESC_V3, rom, desc_offset, "the FWSEC descriptor")
    descriptor = FwsecDescriptor(*fields[1:12])
    image_at = desc_offset + desc_size
    image_size = -(-descriptor.stored_size // _IMAGE_ALIGN) * _IMAGE_ALIGN
    if image_at + image_size > len(rom):
        msg = f"the FWSEC image (0x{image_size:X} bytes at 0x{image_at:X}) runs past the ROM"
        raise VbiosFormatError(msg)
    return FwsecUcode(
        descriptor=descriptor,
        signatures=rom[desc_offset + _DESC_V3_SIZE : image_at],
        image=rom[image_at : image_at + image_size],
    )


def frts_command(frts_offset: int) -> bytes:
    """``FWSECLIC_FRTS_CMD``: read the VBIOS from the ROM, then set up FRTS at ``frts_offset``."""
    return _FRTS_CMD.pack(
        _DESC_VERSION,
        _READ_VBIOS_DESC_SIZE,
        0,
        0,
        _READ_VBIOS_FLAGS,
        _DESC_VERSION,
        _FRTS_REGION_DESC_SIZE,
        frts_offset >> _SHIFT_4K,
        FRTS_REGION_SIZE_4K,
        _FRTS_MEDIA_FB,
    )


def _within(image: bytes | bytearray, offset: int, size: int, what: str) -> None:
    if offset < 0 or offset + size > len(image):
        msg = f"{what} (0x{size:X} bytes at 0x{offset:X}) is outside the 0x{len(image):X} image"
        raise VbiosFormatError(msg)


def patch_fwsec(ucode: FwsecUcode, command_id: int, command: bytes) -> bytes:
    """Patch the FWSEC image to run ``command_id`` with ``command`` as its input."""
    desc, image = ucode.descriptor, bytearray(ucode.image)
    header_at = desc.imem_load_size + desc.interface_offset
    _within(image, header_at, _APP_INTERFACE_HEADER.size, "the application interface header")
    _version, _size, _entry_size, count = _APP_INTERFACE_HEADER.unpack_from(image, header_at)
    dmem_offset: int | None = None
    for index in range(count):
        at = header_at + _APP_INTERFACE_HEADER.size + index * _APP_INTERFACE_ENTRY.size
        _within(image, at, _APP_INTERFACE_ENTRY.size, "an application interface entry")
        entry_id, offset = _APP_INTERFACE_ENTRY.unpack_from(image, at)
        if entry_id == _APP_INTERFACE_DMEM_MAPPER:
            dmem_offset = int(offset)
    if dmem_offset is None:
        msg = "the FWSEC image has no DMEM mapper"
        raise VbiosFormatError(msg)
    mapper = desc.imem_load_size + dmem_offset
    _within(image, mapper, _DMEM_MAPPER_SIZE, "the DMEM mapper")
    struct.pack_into("<I", image, mapper + _DMEM_MAPPER_INIT_CMD, command_id)
    (command_at,) = struct.unpack_from("<I", image, mapper + _DMEM_MAPPER_CMD_IN_OFFSET)
    command_at += desc.imem_load_size
    _within(image, command_at, len(command), "the command input buffer")
    image[command_at : command_at + len(command)] = command
    signature_at = desc.imem_load_size + desc.pkc_data_offset
    _within(image, signature_at, _SIGNATURE_SLOT, "the signature slot")
    if len(ucode.signatures) < _SIGNATURE_SLOT:
        msg = f"the ROM holds {len(ucode.signatures)} signature bytes; the slot takes 0x180"
        raise VbiosFormatError(msg)
    image[signature_at : signature_at + _SIGNATURE_SLOT] = ucode.signatures[-_SIGNATURE_SLOT:]
    return bytes(image)


def frts_offset_for(vram_bytes: int) -> int:
    return vram_bytes - FRTS_RESERVED_BELOW_TOP


def prepare_fwsec_frts(rom: bytes, *, vram_bytes: int) -> FwsecFrts:
    """Patch the FWSEC image for FRTS, for a card with ``vram_bytes`` of memory."""
    ucode = find_fwsec(rom)
    desc, offset = ucode.descriptor, frts_offset_for(vram_bytes)
    load = HsLoadParameters(
        code_offset=0,
        data_offset=desc.imem_load_size,
        imem_phys=desc.imem_phys_base,
        imem_virt=desc.imem_virt_base,
        imem_size=desc.imem_load_size,
        dmem_phys=desc.dmem_phys_base,
        dmem_virt=0,
        dmem_size=desc.dmem_load_size,
        pkc_offset=desc.pkc_data_offset,
        engine_mask=desc.engine_id_mask,
        ucode_id=desc.ucode_id,
    )
    image = patch_fwsec(ucode, FRTS_COMMAND, frts_command(offset))
    return FwsecFrts(image=image, load=load, frts_offset=offset)
