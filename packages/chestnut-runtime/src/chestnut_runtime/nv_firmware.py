"""The three NVIDIA 570.190 firmware files an AD102 boot needs, and what is inside each.

* ``booter_load``: the second loader, run by the SEC2 engine. Its image carries a hole that is
  patched with one of the production signatures the file holds.
* ``bootloader``: the RISC-V bootloader the GSP core starts from, with its descriptor.
* ``gsp``: an ELF whose ``.fwimage`` section is the 64 MB firmware image and whose
  ``.fwsignature_ad10x`` section is the signature for this chip family.

Files are loaded through the project's verified cache (``load_cached_firmware_bytes``): a file
whose SHA-256 differs from the catalog is never used.
"""

import hashlib
import re
import struct
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

from chestnut_runtime.amd_firmware import (
    FirmwareFormatError,
    default_firmware_cache_dir,
    load_cached_firmware_bytes,
)

NV_FIRMWARE_RELEASE: Final = "570.190"
NV_FIRMWARE_BASE_URL: Final = (
    "https://github.com/tinygrad/open-gpu-kernel-modules/releases/download/firmware-570.190"
)
NV_BIN_MAGIC: Final = 0x10DE
GSP_SIGNATURE_SECTION_AD10X: Final = ".fwsignature_ad10x"
GSP_IMAGE_SECTION: Final = ".fwimage"

_BIN_HEADER = struct.Struct("<6I")
_HS_HEADER_V2 = struct.Struct("<9I")
_HS_LOAD_HEADER_V2 = struct.Struct("<5I")
_HS_LOAD_APP = struct.Struct("<4I")
_U32 = struct.Struct("<I")
_RISCV_UCODE_DESC = struct.Struct("<21I")
_RISCV_DESC_MANIFEST = 8
_RISCV_DESC_MONITOR_DATA = 10
_RISCV_DESC_MONITOR_CODE = 12
_ELF_IDENT = b"\x7fELF"
_ELF_CLASS_64 = 2
_ELF_LITTLE_ENDIAN = 1
_ELF_HEADER = struct.Struct("<16sHHIQQQIHHHHHH")
_ELF_SECTION = struct.Struct("<IIQQQQIIQQ")
_ELF_NOBITS = 8
# The booter is started by SEC2's boot ROM with these: its signature parameters sit 0x10 bytes
# into DMEM, it is the SEC2 engine (mask 1), and it is ucode 3.
BOOTER_PKC_OFFSET: Final = 0x10
BOOTER_ENGINE_MASK: Final = 1
BOOTER_UCODE_ID: Final = 3


class NvFirmwareKind(StrEnum):
    BOOTER_LOAD = "booter_load"
    BOOTLOADER = "bootloader"
    GSP = "gsp"


class NvFirmwareFormatError(FirmwareFormatError):
    """A firmware file does not have the layout this boot reads."""


@dataclass(frozen=True, slots=True)
class NvFirmwareEntry:
    kind: NvFirmwareKind
    filename: str
    source_url: str
    expected_sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        if not self.source_url.startswith("https://"):
            msg = f"Firmware source must use HTTPS: {self.source_url}"
            raise ValueError(msg)
        if re.fullmatch(r"[0-9a-f]{64}", self.expected_sha256) is None:
            msg = f"Invalid SHA-256 digest for {self.filename}"
            raise ValueError(msg)
        if self.size_bytes <= 0:
            msg = f"Invalid size for {self.filename}: {self.size_bytes}"
            raise ValueError(msg)


def _entry(
    kind: NvFirmwareKind, chip: str, url_name: str, sha256: str, size: int
) -> NvFirmwareEntry:
    return NvFirmwareEntry(
        kind=kind,
        filename=f"nv_{NV_FIRMWARE_RELEASE}_{chip}_{kind.value}.bin",
        source_url=f"{NV_FIRMWARE_BASE_URL}/{chip}-{url_name}-{NV_FIRMWARE_RELEASE}.bin",
        expected_sha256=sha256,
        size_bytes=size,
    )


NV_AD102_FIRMWARE: Final = (
    _entry(
        NvFirmwareKind.BOOTER_LOAD,
        "ad102",
        "booter_load",
        "8b293e19b637c5e22c87a2428d1c71bb13e0904e8a88ac6b3c6c1f2679c6e37a",
        57720,
    ),
    _entry(
        NvFirmwareKind.BOOTLOADER,
        "ad102",
        "bootloader",
        "65ab2e6b6e0fca95365c4deac79a34582abcfeb15b6ae234138f22e7183118a8",
        36972,
    ),
    _entry(
        NvFirmwareKind.GSP,
        "ga102",
        "gsp",
        "eb92d12eef04eafac12e31f50ebef097aa236cb389ac651496f8f12e38d1aadd",
        64108272,
    ),
)


def nv_firmware_entry(kind: NvFirmwareKind) -> NvFirmwareEntry:
    for entry in NV_AD102_FIRMWARE:
        if entry.kind is kind:
            return entry
    msg = f"No NVIDIA {kind.value} firmware catalog entry"
    raise KeyError(msg)


def load_nv_firmware_bytes(
    kind: NvFirmwareKind,
    *,
    cache_dir: str | Path | None = None,
    timeout: float = 60.0,
) -> bytes:
    """Return one file's bytes from the verified cache, downloading it only if it is missing."""
    entry = nv_firmware_entry(kind)
    blob = load_cached_firmware_bytes(entry, cache_dir=cache_dir, timeout=timeout)
    if len(blob) != entry.size_bytes:
        msg = f"{entry.filename} is {len(blob)} bytes; the catalog says {entry.size_bytes}"
        raise NvFirmwareFormatError(msg)
    return blob


def nv_firmware_cached(*, cache_dir: str | Path | None = None) -> bool:
    """Whether every file is in the cache with the right hash. Never downloads anything."""
    directory = default_firmware_cache_dir() if cache_dir is None else Path(cache_dir)
    for entry in NV_AD102_FIRMWARE:
        path = directory / entry.filename
        if not path.is_file():
            return False
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry.expected_sha256:
            return False
    return True


@dataclass(frozen=True, slots=True)
class NvBinHeader:
    """``nvfw_bin_hdr``: where a file's descriptor and its payload are."""

    version: int
    size: int
    header_offset: int
    data_offset: int
    data_size: int


@dataclass(frozen=True, slots=True)
class HsLoadParameters:
    """How a heavy-secure ucode is copied into a falcon and started by its boot ROM.

    The code part is ``imem_size`` bytes from ``code_offset`` of the image, copied to IMEM at
    ``imem_phys`` with virtual tag ``imem_virt``; the data part is ``dmem_size`` bytes from
    ``data_offset``, copied to DMEM at ``dmem_phys``.
    """

    code_offset: int
    data_offset: int
    imem_phys: int
    imem_virt: int
    imem_size: int
    dmem_phys: int
    dmem_virt: int
    dmem_size: int
    pkc_offset: int
    engine_mask: int
    ucode_id: int


@dataclass(frozen=True, slots=True)
class NvBooterLoad:
    """The SEC2 booter: its image with the chosen signature patched in, and how to start it."""

    image: bytes
    load: HsLoadParameters
    signature_offset: int
    signature_size: int


@dataclass(frozen=True, slots=True)
class NvRiscvBootloader:
    """The GSP's RISC-V bootloader and the offsets the boot metadata names inside it."""

    image: bytes
    code_offset: int
    data_offset: int
    manifest_offset: int


@dataclass(frozen=True, slots=True)
class NvGspFirmware:
    """The 64 MB firmware image and this chip family's signature for it."""

    image: bytes
    signature: bytes


@dataclass(frozen=True, slots=True)
class NvFirmwareSet:
    booter: NvBooterLoad
    bootloader: NvRiscvBootloader
    gsp: NvGspFirmware


def _u32(blob: bytes, offset: int, what: str) -> int:
    if offset < 0 or offset + _U32.size > len(blob):
        msg = f"{what} at 0x{offset:X} is outside a {len(blob)}-byte file"
        raise NvFirmwareFormatError(msg)
    return int(_U32.unpack_from(blob, offset)[0])


def _unpack(layout: struct.Struct, blob: bytes, offset: int, what: str) -> tuple[int, ...]:
    if offset < 0 or offset + layout.size > len(blob):
        msg = f"{what} at 0x{offset:X} is outside a {len(blob)}-byte file"
        raise NvFirmwareFormatError(msg)
    return tuple(int(value) for value in layout.unpack_from(blob, offset))


def _span(blob: bytes, offset: int, size: int, what: str) -> bytes:
    if offset < 0 or size < 0 or offset + size > len(blob):
        msg = f"{what} (0x{size:X} bytes at 0x{offset:X}) is outside a {len(blob)}-byte file"
        raise NvFirmwareFormatError(msg)
    return blob[offset : offset + size]


def parse_nv_bin_header(blob: bytes) -> NvBinHeader:
    magic, version, size, header_offset, data_offset, data_size = _unpack(
        _BIN_HEADER, blob, 0, "the binary header"
    )
    if magic != NV_BIN_MAGIC:
        msg = f"not an NVIDIA firmware binary: magic 0x{magic:X}, expected 0x{NV_BIN_MAGIC:X}"
        raise NvFirmwareFormatError(msg)
    _span(blob, data_offset, data_size, "the payload")
    return NvBinHeader(
        version=version,
        size=size,
        header_offset=header_offset,
        data_offset=data_offset,
        data_size=data_size,
    )


def parse_nv_booter_load(blob: bytes) -> NvBooterLoad:
    """Read the booter: HS header v2, its load header, and the production signature it selects."""
    header = parse_nv_bin_header(blob)
    (
        sig_prod_offset,
        sig_prod_size,
        patch_loc_at,
        patch_sig_at,
        _meta_offset,
        _meta_size,
        num_sig_at,
        load_header_offset,
        _load_header_size,
    ) = _unpack(_HS_HEADER_V2, blob, header.header_offset, "the HS header")
    _code_offset, _code_size, os_data_offset, os_data_size, num_apps = _unpack(
        _HS_LOAD_HEADER_V2, blob, load_header_offset, "the HS load header"
    )
    if num_apps < 1:
        msg = "the booter's load header lists no application"
        raise NvFirmwareFormatError(msg)
    app_offset, app_size, _app_data_offset, _app_data_size = _unpack(
        _HS_LOAD_APP, blob, load_header_offset + _HS_LOAD_HEADER_V2.size, "the first application"
    )
    patch_loc = _u32(blob, patch_loc_at, "the signature location")
    patch_sig = _u32(blob, patch_sig_at, "the signature selection")
    num_sig = _u32(blob, num_sig_at, "the signature count")
    if num_sig < 1 or sig_prod_size % num_sig:
        msg = f"{sig_prod_size} bytes of signatures do not split into {num_sig}"
        raise NvFirmwareFormatError(msg)
    signature_size = sig_prod_size // num_sig
    signature = _span(blob, sig_prod_offset + patch_sig, signature_size, "the chosen signature")
    image = bytearray(_span(blob, header.data_offset, header.data_size, "the booter image"))
    if patch_loc + signature_size > len(image):
        msg = f"the signature hole at 0x{patch_loc:X} runs past the 0x{len(image):X}-byte image"
        raise NvFirmwareFormatError(msg)
    image[patch_loc : patch_loc + signature_size] = signature
    load = HsLoadParameters(
        code_offset=app_offset,
        data_offset=os_data_offset,
        imem_phys=0,
        imem_virt=app_offset,
        imem_size=app_size,
        dmem_phys=0,
        dmem_virt=0,
        dmem_size=os_data_size,
        pkc_offset=BOOTER_PKC_OFFSET,
        engine_mask=BOOTER_ENGINE_MASK,
        ucode_id=BOOTER_UCODE_ID,
    )
    return NvBooterLoad(
        image=bytes(image), load=load, signature_offset=patch_loc, signature_size=signature_size
    )


def parse_nv_bootloader(blob: bytes) -> NvRiscvBootloader:
    """Read the RISC-V bootloader and its ``RM_RISCV_UCODE_DESC``."""
    header = parse_nv_bin_header(blob)
    desc = _unpack(_RISCV_UCODE_DESC, blob, header.header_offset, "the RISC-V descriptor")
    image = _span(blob, header.data_offset, header.data_size, "the bootloader image")
    offsets = {
        "code": desc[_RISCV_DESC_MONITOR_CODE],
        "data": desc[_RISCV_DESC_MONITOR_DATA],
        "manifest": desc[_RISCV_DESC_MANIFEST],
    }
    for name, offset in offsets.items():
        if offset >= len(image):
            msg = f"the bootloader's {name} offset 0x{offset:X} is past its 0x{len(image):X} bytes"
            raise NvFirmwareFormatError(msg)
    return NvRiscvBootloader(
        image=image,
        code_offset=offsets["code"],
        data_offset=offsets["data"],
        manifest_offset=offsets["manifest"],
    )


def elf_sections(blob: bytes) -> dict[str, bytes]:
    """Return the sections of a little-endian 64-bit ELF file, by name."""
    if len(blob) < _ELF_HEADER.size or blob[:4] != _ELF_IDENT:
        msg = "not an ELF file"
        raise NvFirmwareFormatError(msg)
    ident, *fields = _ELF_HEADER.unpack_from(blob, 0)
    if ident[4] != _ELF_CLASS_64 or ident[5] != _ELF_LITTLE_ENDIAN:
        msg = "the firmware ELF is not little-endian 64-bit"
        raise NvFirmwareFormatError(msg)
    section_offset, entry_size, count, names_index = fields[5], fields[10], fields[11], fields[12]
    if entry_size != _ELF_SECTION.size or names_index >= count:
        msg = f"the ELF's section table is malformed (entry {entry_size} bytes, {count} entries)"
        raise NvFirmwareFormatError(msg)
    headers = [
        _unpack(_ELF_SECTION, blob, section_offset + index * entry_size, f"section header {index}")
        for index in range(count)
    ]
    names = _span(blob, headers[names_index][4], headers[names_index][5], "the section names")
    sections: dict[str, bytes] = {}
    for name_offset, kind, _flags, _addr, offset, size, *_ in headers:
        end = names.find(b"\x00", name_offset)
        if end < 0:
            msg = f"a section name at 0x{name_offset:X} is not terminated"
            raise NvFirmwareFormatError(msg)
        name = names[name_offset:end].decode("ascii", errors="replace")
        data = b"" if kind == _ELF_NOBITS else _span(blob, offset, size, f"section {name!r}")
        sections[name] = data
    return sections


def parse_nv_gsp_firmware(
    blob: bytes, *, signature_section: str = GSP_SIGNATURE_SECTION_AD10X
) -> NvGspFirmware:
    sections = elf_sections(blob)
    for name in (GSP_IMAGE_SECTION, signature_section):
        if not sections.get(name, b""):
            msg = f"the GSP firmware has no {name} section"
            raise NvFirmwareFormatError(msg)
    return NvGspFirmware(image=sections[GSP_IMAGE_SECTION], signature=sections[signature_section])


def load_nv_firmware(*, cache_dir: str | Path | None = None) -> NvFirmwareSet:
    """Load and parse all three files from the verified cache."""
    return NvFirmwareSet(
        booter=parse_nv_booter_load(
            load_nv_firmware_bytes(NvFirmwareKind.BOOTER_LOAD, cache_dir=cache_dir)
        ),
        bootloader=parse_nv_bootloader(
            load_nv_firmware_bytes(NvFirmwareKind.BOOTLOADER, cache_dir=cache_dir)
        ),
        gsp=parse_nv_gsp_firmware(load_nv_firmware_bytes(NvFirmwareKind.GSP, cache_dir=cache_dir)),
    )
