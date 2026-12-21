import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

from chestnut_pci.errors import ChestnutError
from chestnut_pci.mmio import get_mmio_region
from chestnut_pci.pci import setup_pci_bars

if TYPE_CHECKING:
    from collections.abc import Iterable

    from chestnut_pci.pci import PciBarInfo
    from chestnut_pci.usb_session import PciTransport


class AmdHwId(IntEnum):
    """AMD IP discovery ``hw_id`` codes."""

    MP1 = 1
    GC = 11
    MMHUB = 34
    OSSSYS = 40
    HDP = 41
    SDMA0 = 42
    NBIF = 108
    MP0 = 255


GC_HW_ID = AmdHwId.GC
SDMA0_HW_ID = AmdHwId.SDMA0
NBIF_HW_ID = AmdHwId.NBIF

BINARY_SIGNATURE = 0x28211407
DISCOVERY_TABLE_SIGNATURE = 0x53445049
IP_DISCOVERY_TABLE_ID = 0
IP_DISCOVERY_VERSION_3 = 3
IP_DISCOVERY_VERSION = 4
SUPPORTED_IP_DISCOVERY_VERSIONS = frozenset({IP_DISCOVERY_VERSION_3, IP_DISCOVERY_VERSION})

RCC_CONFIG_MEMSIZE_OFFSET = 0xDE3 * 4
DISCOVERY_WINDOW_SIZE = 64 << 10
DISCOVERY_READ_SIZE = 10 << 10

_BINARY_HEADER_SIZE = 60
_TABLE_INFO_SIZE = 8
_IP_DISCOVERY_HEADER_SIZE = 80
_MAX_DIES = 16
_DIE_HEADER_SIZE = 4
_IP_V4_FIXED_STRIDE = 8
_UNIMPLEMENTED_REGISTER = 0xFFFFFFFF


class AmdDiscoveryError(ChestnutError):
    pass


@dataclass(frozen=True, slots=True)
class IpVersion:
    major: int
    minor: int
    revision: int

    @property
    def gfx_target(self) -> str:
        return f"gfx{self.major}{self.minor}{self.revision}"


@dataclass(frozen=True, slots=True)
class IpInstance:
    die: int
    hw_id: int
    instance: int
    version: IpVersion
    bases: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class AmdDiscovery:
    vram_size: int
    discovery_offset: int
    version: int
    base64: bool
    instances: tuple[IpInstance, ...]
    arch: str

    def require(self, hw_id: int, instance: int = 0) -> IpInstance:
        for ip in self.instances:
            if ip.hw_id == hw_id and ip.instance == instance:
                return ip
        msg = f"Required AMD IP hardware ID {hw_id}, instance {instance} was not discovered"
        raise AmdDiscoveryError(msg)


def _check_range(offset: int, size: int, limit: int, description: str) -> None:
    if offset < 0 or size < 0 or offset > limit or size > limit - offset:
        msg = (
            f"AMD discovery {description} range offset=0x{offset:X}, size={size} "
            f"exceeds limit=0x{limit:X}"
        )
        raise AmdDiscoveryError(msg)


@dataclass(frozen=True, slots=True)
class _DiscoveryLayout:
    offset: int
    end: int
    version: int
    base64: bool
    num_dies: int


def _read_layout(data: bytes) -> _DiscoveryLayout:
    _check_range(0, _BINARY_HEADER_SIZE, len(data), "binary header")
    binary_signature, _, _, _, binary_size = struct.unpack_from("<IHHHH", data)
    if binary_signature != BINARY_SIGNATURE:
        msg = f"AMD binary signature 0x{binary_signature:08X} != 0x{BINARY_SIGNATURE:08X}"
        raise AmdDiscoveryError(msg)
    if not _BINARY_HEADER_SIZE <= binary_size <= len(data):
        msg = f"AMD binary size {binary_size} is outside the {len(data)}-byte discovery read"
        raise AmdDiscoveryError(msg)

    table_entry = 12 + IP_DISCOVERY_TABLE_ID * _TABLE_INFO_SIZE
    _check_range(table_entry, _TABLE_INFO_SIZE, _BINARY_HEADER_SIZE, "IP table info")
    table_offset, _, table_size, _ = struct.unpack_from("<HHHH", data, table_entry)
    if table_offset < _BINARY_HEADER_SIZE:
        msg = f"AMD IP discovery table offset 0x{table_offset:X} overlaps the binary header"
        raise AmdDiscoveryError(msg)
    _check_range(table_offset, table_size, binary_size, "IP table")
    _check_range(table_offset, _IP_DISCOVERY_HEADER_SIZE, table_offset + table_size, "IP header")

    signature, version, header_size, _, num_dies = struct.unpack_from("<IHHIH", data, table_offset)
    if signature != DISCOVERY_TABLE_SIGNATURE:
        msg = (
            f"AMD IP discovery signature 0x{signature:08X} does not match "
            f"0x{DISCOVERY_TABLE_SIGNATURE:08X}"
        )
        raise AmdDiscoveryError(msg)
    if version not in SUPPORTED_IP_DISCOVERY_VERSIONS:
        msg = f"Unsupported AMD IP discovery version {version}; expected 3 or 4"
        raise AmdDiscoveryError(msg)
    if not _IP_DISCOVERY_HEADER_SIZE <= header_size <= table_size:
        msg = f"AMD IP discovery header size {header_size} is invalid for table size {table_size}"
        raise AmdDiscoveryError(msg)
    if num_dies > _MAX_DIES:
        msg = f"AMD IP discovery has {num_dies} dies; the header only holds {_MAX_DIES}"
        raise AmdDiscoveryError(msg)
    return _DiscoveryLayout(
        offset=table_offset,
        end=table_offset + header_size,
        version=version,
        base64=version == IP_DISCOVERY_VERSION and bool(data[table_offset + 78] & 1),
        num_dies=num_dies,
    )


def _parse_die(data: bytes, layout: _DiscoveryLayout, die_index: int) -> tuple[IpInstance, ...]:
    die_info_offset = layout.offset + 14 + die_index * 4
    _check_range(die_info_offset, 4, layout.end, "die info")
    die_info_id, die_offset = struct.unpack_from("<HH", data, die_info_offset)
    if die_offset < layout.offset + _IP_DISCOVERY_HEADER_SIZE:
        msg = f"AMD die {die_index} offset 0x{die_offset:X} overlaps the IP header"
        raise AmdDiscoveryError(msg)
    _check_range(die_offset, _DIE_HEADER_SIZE, layout.end, "die header")
    die_id, num_ips = struct.unpack_from("<HH", data, die_offset)
    if die_id != die_info_id:
        msg = f"AMD die ID {die_id} does not match die info ID {die_info_id}"
        raise AmdDiscoveryError(msg)

    base_width = 8 if layout.base64 else 4
    base_format = "<Q" if layout.base64 else "<I"
    instances: list[IpInstance] = []
    ip_offset = die_offset + _DIE_HEADER_SIZE
    for ip_index in range(num_ips):
        _check_range(ip_offset, _IP_V4_FIXED_STRIDE, layout.end, f"IP {ip_index} header")
        hw_id = struct.unpack_from("<H", data, ip_offset)[0]
        instance = data[ip_offset + 2]
        base_count = data[ip_offset + 3]
        version = IpVersion(data[ip_offset + 4], data[ip_offset + 5], data[ip_offset + 6])
        record_size = _IP_V4_FIXED_STRIDE + base_width * base_count
        _check_range(ip_offset, record_size, layout.end, f"IP {ip_index} record")

        bases: list[int] = []
        for base_index in range(base_count):
            base_offset = ip_offset + _IP_V4_FIXED_STRIDE + base_index * base_width
            _check_range(base_offset, base_width, layout.end, f"IP {ip_index} base {base_index}")
            bases.append(struct.unpack_from(base_format, data, base_offset)[0])
        instances.append(IpInstance(die_id, hw_id, instance, version, tuple(bases)))
        ip_offset += record_size
    return tuple(instances)


def parse_amd_discovery(
    data: bytes,
    *,
    vram_size: int,
    discovery_offset: int,
) -> AmdDiscovery:
    if vram_size < DISCOVERY_WINDOW_SIZE or discovery_offset != vram_size - DISCOVERY_WINDOW_SIZE:
        msg = "AMD discovery offset must address the final 64 KiB of a nonempty VRAM region"
        raise AmdDiscoveryError(msg)
    layout = _read_layout(data)
    instances = tuple(
        ip for die_index in range(layout.num_dies) for ip in _parse_die(data, layout, die_index)
    )
    discovery = AmdDiscovery(
        vram_size=vram_size,
        discovery_offset=discovery_offset,
        version=layout.version,
        base64=layout.base64,
        instances=instances,
        arch="",
    )
    gc = discovery.require(GC_HW_ID)
    return AmdDiscovery(
        vram_size=discovery.vram_size,
        discovery_offset=discovery.discovery_offset,
        version=discovery.version,
        base64=discovery.base64,
        instances=discovery.instances,
        arch=gc.version.gfx_target,
    )


def discover_amd(
    session: "PciTransport",
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
) -> AmdDiscovery:
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    bar0 = get_mmio_region(session, prepared_bars, 0)
    bar5 = get_mmio_region(session, prepared_bars, 5)

    memory_size = bar5.read_u32(RCC_CONFIG_MEMSIZE_OFFSET)
    if memory_size in (0, _UNIMPLEMENTED_REGISTER):
        msg = f"AMD RCC_CONFIG_MEMSIZE returned invalid value 0x{memory_size:08X}"
        raise AmdDiscoveryError(msg)
    vram_size = memory_size << 20
    if vram_size < DISCOVERY_WINDOW_SIZE or vram_size > bar0.bar.size:
        msg = (
            f"AMD VRAM size 0x{vram_size:X} does not fit BAR0 size 0x{bar0.bar.size:X}; "
            "direct discovery requires the final 64 KiB to be BAR0-accessible"
        )
        raise AmdDiscoveryError(msg)

    discovery_offset = vram_size - DISCOVERY_WINDOW_SIZE
    data = bar0.read(discovery_offset, DISCOVERY_READ_SIZE)
    if len(data) != DISCOVERY_READ_SIZE:
        msg = f"AMD discovery read returned {len(data)} bytes; expected {DISCOVERY_READ_SIZE}"
        raise AmdDiscoveryError(msg)
    return parse_amd_discovery(
        data,
        vram_size=vram_size,
        discovery_offset=discovery_offset,
    )
