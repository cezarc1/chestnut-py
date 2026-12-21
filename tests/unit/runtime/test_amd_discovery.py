import struct
from dataclasses import FrozenInstanceError
from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

import chestnut_runtime.amd_discovery as amd_discovery_module
from chestnut_runtime import (
    GC_HW_ID,
    MMHUB_HW_ID,
    MP0_HW_ID,
    MP1_HW_ID,
    NBIF_HW_ID,
    SDMA0_HW_ID,
    AmdDiscoveryError,
    AmdHwId,
    IpInstance,
    IpVersion,
    PciBarInfo,
    discover_amd,
    parse_amd_discovery,
)
from chestnut_runtime.amd_boot import HDP_HW_ID, OSSSYS_HW_ID
from chestnut_runtime.amd_discovery import (
    BINARY_SIGNATURE,
    DISCOVERY_READ_SIZE,
    DISCOVERY_TABLE_SIGNATURE,
    DISCOVERY_WINDOW_SIZE,
    IP_DISCOVERY_VERSION,
    IP_DISCOVERY_VERSION_3,
    RCC_CONFIG_MEMSIZE_OFFSET,
)
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from chestnut_runtime.usb_session import PciTransport

_Record = tuple[int, int, tuple[int, int, int], tuple[int, ...]]
_Die = tuple[int, tuple[_Record, ...]]
_TABLE_OFFSET = 60
_TABLE_INFO_OFFSET = 12
_VRAM_SIZE = 16 << 20
_DISCOVERY_OFFSET = _VRAM_SIZE - DISCOVERY_WINDOW_SIZE
_BAR0_BASE = 0x20_0000_0000
_BAR5_BASE = 0x1000_0000
_GC: _Record = (GC_HW_ID, 0, (12, 0, 0), (0x1234_5000, 0x1234_6000))
_NBIF: _Record = (NBIF_HW_ID, 0, (6, 3, 1), (0x2345_6000,))
_SDMA0: _Record = (SDMA0_HW_ID, 0, (7, 0, 0), (0x3456_7000,))
_REQUIRED_RECORDS = (_GC, _NBIF, _SDMA0)


def _encode_record(record: _Record, *, base64: bool) -> bytes:
    hw_id, instance, version, bases = record
    encoded = bytearray(8)
    struct.pack_into("<HBBBBB", encoded, 0, hw_id, instance, len(bases), *version)
    base_format = "<Q" if base64 else "<I"
    for base in bases:
        encoded.extend(struct.pack(base_format, base))
    return bytes(encoded)


def _discovery_blob(
    dies: tuple[_Die, ...], *, base64: bool = True, version: int = IP_DISCOVERY_VERSION
) -> bytes:
    table = bytearray(80)
    struct.pack_into(
        "<IHHIH",
        table,
        0,
        DISCOVERY_TABLE_SIGNATURE,
        version,
        0,
        0,
        len(dies),
    )
    table[78] = int(base64)
    for die_index, (die_id, records) in enumerate(dies):
        die_offset = _TABLE_OFFSET + len(table)
        struct.pack_into("<HH", table, 14 + die_index * 4, die_id, die_offset)
        table.extend(struct.pack("<HH", die_id, len(records)))
        for record in records:
            table.extend(_encode_record(record, base64=base64))

    struct.pack_into("<H", table, 6, len(table))
    blob = bytearray(DISCOVERY_READ_SIZE)
    struct.pack_into("<IHHHH", blob, 0, BINARY_SIGNATURE, 1, 0, 0, len(blob))
    struct.pack_into("<HHHH", blob, _TABLE_INFO_OFFSET, _TABLE_OFFSET, 0, len(table), 0)
    blob[_TABLE_OFFSET : _TABLE_OFFSET + len(table)] = table
    return bytes(blob)


def _valid_blob(*, base64: bool = True) -> bytes:
    return _discovery_blob(((0, (_GC, _NBIF)), (1, (_SDMA0,))), base64=base64)


def _parse(blob: bytes):  # noqa: ANN202 - inferred public return keeps test helpers concise
    return parse_amd_discovery(blob, vram_size=_VRAM_SIZE, discovery_offset=_DISCOVERY_OFFSET)


def _bars(bar0_size: int = _VRAM_SIZE) -> tuple[PciBarInfo, ...]:
    return (
        PciBarInfo(0, _BAR0_BASE, bar0_size, prefetch=True, is_64bit=True),
        PciBarInfo(5, _BAR5_BASE, 0x4000, prefetch=False, is_64bit=False),
    )


class _FakeSession(StubPciTransport):
    def __init__(self, memory_size: int, blob: bytes) -> None:
        self.memory_size = memory_size
        self.blob = blob
        self.reads: list[tuple[int, int]] = []

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        self.reads.append((address, size))
        if address == _BAR5_BASE + RCC_CONFIG_MEMSIZE_OFFSET:
            return struct.pack("<I", self.memory_size)
        if address == _BAR0_BASE + _DISCOVERY_OFFSET:
            return self.blob[:size]
        msg = f"Unexpected read at 0x{address:X}"
        raise AssertionError(msg)


def _session(fake: _FakeSession) -> "PciTransport":
    return fake


def test_parses_multiple_dies_records_and_64_bit_bases() -> None:
    discovery = _parse(_valid_blob())

    assert discovery.vram_size == _VRAM_SIZE
    assert discovery.discovery_offset == _DISCOVERY_OFFSET
    assert discovery.version == IP_DISCOVERY_VERSION
    assert discovery.base64 is True
    assert discovery.arch == "gfx1200"
    assert len(discovery.instances) == len(_REQUIRED_RECORDS)
    assert discovery.require(GC_HW_ID) == IpInstance(
        die=0,
        hw_id=GC_HW_ID,
        instance=0,
        version=IpVersion(12, 0, 0),
        bases=(0x1234_5000, 0x1234_6000),
    )
    assert discovery.require(NBIF_HW_ID).version == IpVersion(6, 3, 1)
    assert discovery.require(SDMA0_HW_ID).die == 1


def test_parses_v3_records_with_32_bit_bases() -> None:
    discovery = _parse(
        _discovery_blob(((0, _REQUIRED_RECORDS),), base64=False, version=IP_DISCOVERY_VERSION_3)
    )

    assert discovery.version == IP_DISCOVERY_VERSION_3
    assert discovery.base64 is False
    assert discovery.arch == "gfx1200"
    assert discovery.require(GC_HW_ID).bases == _GC[3]


def test_parses_32_bit_bases_and_high_64_bit_bases() -> None:
    discovery32 = _parse(_valid_blob(base64=False))
    assert discovery32.base64 is False
    assert discovery32.require(GC_HW_ID).bases == _GC[3]

    high_base = 0x1234_5678_9ABC_D000
    record: _Record = (GC_HW_ID, 0, (12, 0, 0), (high_base,))
    discovery64 = _parse(_discovery_blob(((0, (record,)),)))
    assert discovery64.require(GC_HW_ID).bases == (high_base,)


@pytest.mark.parametrize(
    ("offset", "value", "match"),
    [(0, 0, "binary signature"), (_TABLE_OFFSET, 0, "IP discovery signature")],
)
def test_rejects_bad_signatures(offset: int, value: int, match: str) -> None:
    blob = bytearray(_valid_blob())
    struct.pack_into("<I", blob, offset, value)
    with pytest.raises(AmdDiscoveryError, match=match):
        _parse(bytes(blob))


def test_rejects_unsupported_discovery_version() -> None:
    blob = bytearray(_valid_blob())
    struct.pack_into("<H", blob, _TABLE_OFFSET + 4, 5)
    with pytest.raises(AmdDiscoveryError, match="version 5"):
        _parse(bytes(blob))


def test_rejects_short_binary_and_invalid_binary_size() -> None:
    with pytest.raises(AmdDiscoveryError, match="binary header"):
        _parse(_valid_blob()[:59])
    blob = bytearray(_valid_blob())
    struct.pack_into("<H", blob, 10, DISCOVERY_READ_SIZE + 1)
    with pytest.raises(AmdDiscoveryError, match="binary size"):
        _parse(bytes(blob))


def test_rejects_out_of_bounds_table_and_header_sizes() -> None:
    blob = bytearray(_valid_blob())
    struct.pack_into("<H", blob, _TABLE_INFO_OFFSET, len(blob) - 4)
    with pytest.raises(AmdDiscoveryError, match="IP table"):
        _parse(bytes(blob))

    blob = bytearray(_valid_blob())
    struct.pack_into("<H", blob, _TABLE_OFFSET + 6, 79)
    with pytest.raises(AmdDiscoveryError, match="header size"):
        _parse(bytes(blob))


def test_rejects_excess_dies_and_out_of_bounds_die_header() -> None:
    blob = bytearray(_valid_blob())
    struct.pack_into("<H", blob, _TABLE_OFFSET + 12, 17)
    with pytest.raises(AmdDiscoveryError, match="17 dies"):
        _parse(bytes(blob))

    blob = bytearray(_valid_blob())
    struct.pack_into("<H", blob, _TABLE_OFFSET + 16, len(blob) - 2)
    with pytest.raises(AmdDiscoveryError, match="die header"):
        _parse(bytes(blob))


@pytest.mark.parametrize(
    ("record_bytes", "match"),
    [(7, "IP 0 header"), (12, "IP 0 record")],
)
def test_rejects_truncated_packed_ip_header_and_bases(record_bytes: int, match: str) -> None:
    blob = bytearray(_discovery_blob(((0, (_GC,)),)))
    die_offset = struct.unpack_from("<H", blob, _TABLE_OFFSET + 16)[0]
    used_table_size = die_offset + 4 - _TABLE_OFFSET + record_bytes
    struct.pack_into("<H", blob, _TABLE_INFO_OFFSET + 4, used_table_size)
    struct.pack_into("<H", blob, _TABLE_OFFSET + 6, used_table_size)

    with pytest.raises(AmdDiscoveryError, match=match):
        _parse(bytes(blob))


def test_missing_gc_and_required_instances_are_explicit_errors() -> None:
    with pytest.raises(AmdDiscoveryError, match=f"hardware ID {GC_HW_ID}"):
        _parse(_discovery_blob(((0, (_NBIF, _SDMA0)),)))

    discovery = _parse(_discovery_blob(((0, (_GC,)),)))
    for hw_id in (NBIF_HW_ID, SDMA0_HW_ID):
        with pytest.raises(AmdDiscoveryError, match=f"hardware ID {hw_id}"):
            discovery.require(hw_id)


def test_discovery_values_are_frozen_and_slotted() -> None:
    discovery = _parse(_valid_blob())
    instance = discovery.require(GC_HW_ID)
    values = (discovery, instance, instance.version)
    assert all(not hasattr(value, "__dict__") for value in values)
    for value, field in zip(values, ("arch", "bases", "major"), strict=True):
        with pytest.raises(FrozenInstanceError):
            setattr(value, field, None)


@pytest.mark.parametrize("memory_size", [0, 0xFFFFFFFF])
def test_rejects_zero_and_unimplemented_memory_size(memory_size: int) -> None:
    fake = _FakeSession(memory_size, _valid_blob())
    with pytest.raises(AmdDiscoveryError, match="RCC_CONFIG_MEMSIZE"):
        discover_amd(_session(fake), bars=_bars())
    assert fake.reads == [(_BAR5_BASE + RCC_CONFIG_MEMSIZE_OFFSET, 4)]


def test_rejects_small_bar0_instead_of_using_indirect_writes() -> None:
    fake = _FakeSession(_VRAM_SIZE >> 20, _valid_blob())
    with pytest.raises(AmdDiscoveryError, match="does not fit BAR0"):
        discover_amd(_session(fake), bars=_bars(bar0_size=_VRAM_SIZE - DISCOVERY_WINDOW_SIZE))
    assert fake.reads == [(_BAR5_BASE + RCC_CONFIG_MEMSIZE_OFFSET, 4)]


def test_prepared_bars_read_only_the_size_register_and_direct_discovery_window() -> None:
    fake = _FakeSession(_VRAM_SIZE >> 20, _valid_blob())
    discovery = discover_amd(_session(fake), bars=_bars())

    assert discovery.arch == "gfx1200"
    assert fake.reads == [
        (_BAR5_BASE + RCC_CONFIG_MEMSIZE_OFFSET, 4),
        (_BAR0_BASE + _DISCOVERY_OFFSET, DISCOVERY_READ_SIZE),
    ]


def test_default_discovery_performs_pci_bar_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeSession(_VRAM_SIZE >> 20, _valid_blob())
    session = _session(fake)
    setup_calls: list[PciTransport] = []

    def fake_setup(target: "PciTransport") -> tuple[PciBarInfo, ...]:
        setup_calls.append(target)
        return _bars()

    monkeypatch.setattr(amd_discovery_module, "setup_pci_bars", fake_setup)
    assert discover_amd(session).arch == "gfx1200"
    assert setup_calls == [session]


def test_amd_hw_id_enum_and_aliases() -> None:
    assert (
        AmdHwId.MP1,
        AmdHwId.GC,
        AmdHwId.MMHUB,
        AmdHwId.OSSSYS,
        AmdHwId.HDP,
        AmdHwId.SDMA0,
        AmdHwId.NBIF,
        AmdHwId.MP0,
    ) == (1, 11, 34, 40, 41, 42, 108, 255)
    assert GC_HW_ID is AmdHwId.GC
    assert SDMA0_HW_ID is AmdHwId.SDMA0
    assert NBIF_HW_ID is AmdHwId.NBIF
    assert MP1_HW_ID is AmdHwId.MP1
    assert MMHUB_HW_ID is AmdHwId.MMHUB
    assert MP0_HW_ID is AmdHwId.MP0
    assert OSSSYS_HW_ID is AmdHwId.OSSSYS
    assert HDP_HW_ID is AmdHwId.HDP
