"""The structures the GSP firmware reads at boot, encoded by hand from NVIDIA's 570.190 headers.

Only the fields this boot sets are named; every other byte is zero.
"""

import struct
from dataclasses import dataclass
from typing import Final

from chestnut_pci.errors import ChestnutError

GSP_FW_WPR_META_MAGIC: Final = 0xDC3AAE21371A60B3
GSP_FW_WPR_META_REVISION: Final = 1
WPR_META_BYTES: Final = 256
GSP_SIGNATURE_BYTES: Final = 0x1000  # what the metadata says, whatever the section's length
VGA_WORKSPACE_BYTES: Final = 0x100000
FRTS_BYTES: Final = 0x100000
GSP_HEAP_BYTES: Final = 0x8100000
NON_WPR_HEAP_BYTES: Final = 0x100000
_ALIGN_64K = 0x10000
_ALIGN_1M = 0x100000
_PAGE = 0x1000

GSP_ARGUMENTS_BYTES: Final = 72
_ARGUMENTS_DMEM_STACK = 48
QUEUE_HEADER_BYTES: Final = 32
QUEUE_MESSAGE_BYTES: Final = 0x1000
LIBOS_REGION_BYTES: Final = 32
LIBOS_REGION_CONTIGUOUS: Final = 1
LIBOS_LOC_SYSMEM: Final = 1
LIBOS_LOC_FB: Final = 2
LOG_REGION_BYTES: Final = 0x10000
LOG_REGION_NAMES: Final = ("INIT", "INTR", "RM", "MNOC", "KRNL")

SYSTEM_INFO_BYTES: Final = 928
PCI_CONFIG_MIRROR_BASE: Final = 0x88000
PCI_CONFIG_MIRROR_BYTES: Final = 0x1000
MAX_USER_VA: Final = 0x7FFFFFFFF000
_SYSTEM_INFO_IS_PASSTHRU = 840
REGISTRY_ENTRY_DWORD: Final = 1
DEFAULT_REGISTRY: Final = (("RMForcePcieConfigSave", 1), ("RMSecBusResetEnable", 1))

_WPR_META = struct.Struct("<27Q")
_QUEUE_INIT_ARGUMENTS = struct.Struct("<QI4xQQ")
_TX_HEADER = struct.Struct("<8I")
_LIBOS_REGION = struct.Struct("<QQQBB6x")
_SYSTEM_INFO_HEAD = struct.Struct("<10QIIIII")
_REGISTRY_HEADER = struct.Struct("<II")
_REGISTRY_ENTRY = struct.Struct("<IB3xII")


class GspStructError(ChestnutError):
    """A boot structure cannot be built from the values given."""


def _round_down(value: int, multiple: int) -> int:
    return value // multiple * multiple


@dataclass(frozen=True, slots=True)
class WprPlan:
    """Where the firmware's protected region and its neighbours go in card memory.

    Everything is carved downward from the top of memory, as the driver does without an FMC.
    """

    fb_bytes: int
    vga_workspace_offset: int
    frts_offset: int
    boot_bin_offset: int
    gsp_fw_offset: int
    gsp_heap_offset: int
    wpr_start: int
    wpr_end: int
    non_wpr_heap_offset: int

    @classmethod
    def for_card(cls, *, vram_bytes: int, bootloader_bytes: int, image_bytes: int) -> "WprPlan":
        vga = vram_bytes - VGA_WORKSPACE_BYTES
        frts = vga - FRTS_BYTES
        boot_bin = frts - bootloader_bytes
        gsp_fw = _round_down(boot_bin - image_bytes, _ALIGN_64K)
        heap = _round_down(gsp_fw - GSP_HEAP_BYTES, _ALIGN_1M)
        wpr_start = _round_down(heap - _PAGE, _ALIGN_1M)
        non_wpr = _round_down(wpr_start - NON_WPR_HEAP_BYTES, _ALIGN_1M)
        if non_wpr <= 0:
            msg = f"0x{vram_bytes:X} bytes of card memory leave no room for the firmware"
            raise GspStructError(msg)
        return cls(
            fb_bytes=vram_bytes,
            vga_workspace_offset=vga,
            frts_offset=frts,
            boot_bin_offset=boot_bin,
            gsp_fw_offset=gsp_fw,
            gsp_heap_offset=heap,
            wpr_start=wpr_start,
            wpr_end=vga,
            non_wpr_heap_offset=non_wpr,
        )


@dataclass(frozen=True, slots=True)
class BootMetadata:
    """``GspFwWprMeta``: what the booter reads to load and verify the firmware."""

    radix3_bus: int
    image_bytes: int
    bootloader_bus: int
    bootloader_bytes: int
    bootloader_code_offset: int
    bootloader_data_offset: int
    bootloader_manifest_offset: int
    signature_bus: int
    wpr: WprPlan

    def encode(self) -> bytes:
        wpr = self.wpr
        return _WPR_META.pack(
            GSP_FW_WPR_META_MAGIC,
            GSP_FW_WPR_META_REVISION,
            self.radix3_bus,
            self.image_bytes,
            self.bootloader_bus,
            self.bootloader_bytes,
            self.bootloader_code_offset,
            self.bootloader_data_offset,
            self.bootloader_manifest_offset,
            self.signature_bus,
            GSP_SIGNATURE_BYTES,
            wpr.non_wpr_heap_offset,  # gspFwRsvdStart
            wpr.non_wpr_heap_offset,
            NON_WPR_HEAP_BYTES,
            wpr.wpr_start,
            wpr.gsp_heap_offset,
            GSP_HEAP_BYTES,
            wpr.gsp_fw_offset,
            wpr.boot_bin_offset,
            wpr.frts_offset,
            FRTS_BYTES,
            wpr.wpr_end,
            wpr.fb_bytes,
            wpr.vga_workspace_offset,
            VGA_WORKSPACE_BYTES,
            0,  # bootCount
            0,  # partitionRpcAddr
        ).ljust(WPR_META_BYTES, b"\x00")


def gsp_arguments(*, queue_table_bus: int, entry_count: int, queue_bytes: int) -> bytes:
    """``GSP_ARGUMENTS_CACHED``: where the queues are, with the stack in DMEM."""
    queues = _QUEUE_INIT_ARGUMENTS.pack(queue_table_bus, entry_count, _PAGE, _PAGE + queue_bytes)
    out = bytearray(GSP_ARGUMENTS_BYTES)
    out[: len(queues)] = queues
    out[_ARGUMENTS_DMEM_STACK] = 1
    return bytes(out)


@dataclass(frozen=True, slots=True)
class QueueTxHeader:
    """``msgqTxHeader``: a queue's size, message slots and write pointer."""

    size: int
    msg_size: int
    msg_count: int
    write_ptr: int
    flags: int
    rx_header_offset: int
    entry_offset: int

    @classmethod
    def for_queue(cls, queue_bytes: int) -> "QueueTxHeader":
        return cls(
            size=queue_bytes,
            msg_size=QUEUE_MESSAGE_BYTES,
            msg_count=(queue_bytes - QUEUE_MESSAGE_BYTES) // QUEUE_MESSAGE_BYTES,
            write_ptr=0,
            flags=1,
            rx_header_offset=QUEUE_HEADER_BYTES,
            entry_offset=QUEUE_MESSAGE_BYTES,
        )

    @classmethod
    def decode(cls, data: bytes) -> "QueueTxHeader":
        if len(data) < QUEUE_HEADER_BYTES:
            msg = f"a queue header is {QUEUE_HEADER_BYTES} bytes, got {len(data)}"
            raise GspStructError(msg)
        version, size, msg_size, count, write_ptr, flags, rx_off, entry_off = (
            _TX_HEADER.unpack_from(data)
        )
        if version != 0:
            msg = f"unknown queue header version {version}"
            raise GspStructError(msg)
        return cls(size, msg_size, count, write_ptr, flags, rx_off, entry_off)

    def encode(self) -> bytes:
        return _TX_HEADER.pack(
            0,
            self.size,
            self.msg_size,
            self.msg_count,
            self.write_ptr,
            self.flags,
            self.rx_header_offset,
            self.entry_offset,
        )


def _region_id(name: str) -> int:
    return int.from_bytes(name.encode("ascii"), "big")


@dataclass(frozen=True, slots=True)
class LibosRegion:
    """``LibosMemoryRegionInitArgument``: one named memory region handed to the firmware."""

    name: str
    address: int
    size: int
    location: int

    def encode(self) -> bytes:
        return _LIBOS_REGION.pack(
            _region_id(self.name), self.address, self.size, LIBOS_REGION_CONTIGUOUS, self.location
        )


def boot_regions(*, log_address: int, arguments_bus: int) -> tuple[LibosRegion, ...]:
    """List the five log buffers (in card memory) and the arguments page (in the dock)."""
    logs = tuple(
        LibosRegion(
            f"LOG{name}", log_address + LOG_REGION_BYTES * index, LOG_REGION_BYTES, LIBOS_LOC_FB
        )
        for index, name in enumerate(LOG_REGION_NAMES)
    )
    return (*logs, LibosRegion("RMARGS", arguments_bus, _PAGE, LIBOS_LOC_SYSMEM))


@dataclass(frozen=True, slots=True)
class NvCardFacts:
    """What the boot needs to know about the card, read from it before anything is written.

    ``pci_ids`` is configuration dword 0 (device and vendor), ``pci_subsystem_ids`` dword
    ``0x2C`` and ``pci_revision`` byte 8. The BAR addresses are the ones the bridges routed.
    """

    vram_bytes: int
    bar0_address: int
    bar1_address: int
    bar3_address: int
    pci_ids: int
    pci_subsystem_ids: int
    pci_revision: int


def system_info(card: NvCardFacts) -> bytes:
    """``GspSystemInfo`` as the driver sends it for a card behind a USB dock (no bus number)."""
    head = _SYSTEM_INFO_HEAD.pack(
        card.bar0_address,
        card.bar1_address,
        card.bar3_address,
        0,  # gpuPhysIoAddr
        0,  # nvDomainBusDeviceFunc: none for a card behind the dock
        0,
        0,
        0,
        0,
        MAX_USER_VA,
        PCI_CONFIG_MIRROR_BASE,
        PCI_CONFIG_MIRROR_BYTES,
        card.pci_ids,
        card.pci_subsystem_ids,
        card.pci_revision,
    )
    out = bytearray(SYSTEM_INFO_BYTES)
    out[: len(head)] = head
    out[_SYSTEM_INFO_IS_PASSTHRU] = 1
    return bytes(out)


def registry_table(entries: tuple[tuple[str, int], ...] = DEFAULT_REGISTRY) -> bytes:
    """``PACKED_REGISTRY_TABLE``: dword-valued registry keys, names after the entries."""
    names = bytearray()
    packed = bytearray()
    names_at = _REGISTRY_HEADER.size + _REGISTRY_ENTRY.size * len(entries)
    for name, value in entries:
        packed += _REGISTRY_ENTRY.pack(names_at + len(names), REGISTRY_ENTRY_DWORD, value, 4)
        names += name.encode("ascii") + b"\x00"
    header = _REGISTRY_HEADER.pack(names_at + len(names), len(entries))
    return header + bytes(packed) + bytes(names)
