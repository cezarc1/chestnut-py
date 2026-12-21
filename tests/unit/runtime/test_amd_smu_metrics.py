import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from typing_extensions import override

from chestnut_runtime import (
    MP0_HW_ID,
    MP1_HW_ID,
    AmdDiscovery,
    IpInstance,
    IpVersion,
    PciBarInfo,
    amd_smu,
)
from chestnut_runtime.amd_boot import _SMU_TABLE_PADDR
from chestnut_runtime.amd_smu import (
    AMD_SMU_BOOT_TABLE_PHYSICAL_ADDRESS,
    AMD_SMU_METRICS_TABLE_SIZE,
    VERIFIED_AMD_SMU_DRIVER_INTERFACE_VERSIONS,
    AmdSmuError,
    AmdSmuMetrics,
    AmdSmuMetricsReader,
    AmdSmuTimeoutError,
    AmdSmuUnsupportedInterfaceError,
    decode_amd_smu_metrics,
    read_amd_smu_driver_interface_version,
)
from tests.unit.runtime import StubPciTransport

if TYPE_CHECKING:
    from chestnut_runtime.usb_session import PciTransport, ReadableBuffer

_GOLDEN = Path(__file__).parent / "golden"
_VERIFIED_VERSION = 0x33
_DUMMY_SERIAL = bytes(range(0xA0, 0xA8))
_SERIAL_SLICE = slice(252, 260)

_BAR0_BASE = 0x8_0000_0000
_BAR0_SIZE = 16 << 20
_BAR5_BASE = 0x1_0000_0000
_BAR5_SIZE = 0x400_0000
_MP0_BASE0 = 0x0006_0000
_MP1_BASE1 = 0x0007_0000
_DWORD_SIZE = 4
_MESSAGE_OFFSET = (_MP1_BASE1 + 130) * _DWORD_SIZE
_PARAMETER_OFFSET = (_MP1_BASE1 + 146) * _DWORD_SIZE
_RESPONSE_OFFSET = (_MP1_BASE1 + 154) * _DWORD_SIZE
_MSG_GET_DRIVER_IF_VERSION = 0x03
_MSG_SET_DRAM_HIGH = 0x0E
_MSG_SET_DRAM_LOW = 0x0F
_MSG_TRANSFER_TABLE = 0x12
_TABLE_SMU_METRICS = 5
_MC_BASE = 0x80_0000_0000
_ELSEWHERE_PAGE = 0x40_0000
_BOOT_PAGE = 0x2_4000


def _fixture(name: str) -> bytes:
    return bytes.fromhex((_GOLDEN / f"smu_metrics_if33_{name}.hex").read_text())


def _discovery() -> AmdDiscovery:
    def ip(hw_id: int, bases: tuple[int, ...]) -> IpInstance:
        return IpInstance(die=0, hw_id=hw_id, instance=0, version=IpVersion(14, 0, 2), bases=bases)

    return AmdDiscovery(
        vram_size=_BAR0_SIZE,
        discovery_offset=_BAR0_SIZE - (64 << 10),
        version=4,
        base64=True,
        instances=(
            ip(MP0_HW_ID, (_MP0_BASE0,)),
            ip(MP1_HW_ID, (0x0001_0000, _MP1_BASE1)),
        ),
        arch="gfx1200",
    )


def _bars() -> tuple[PciBarInfo, ...]:
    return (
        PciBarInfo(0, _BAR0_BASE, _BAR0_SIZE, prefetch=True, is_64bit=True),
        PciBarInfo(5, _BAR5_BASE, _BAR5_SIZE, prefetch=False, is_64bit=False),
    )


class _FakeSmu(StubPciTransport):
    """An SMU that copies its metrics table to wherever the driver last pointed it."""

    def __init__(
        self,
        table: bytes,
        *,
        interface_version: int = _VERIFIED_VERSION,
        silent_messages: frozenset[int] = frozenset(),
    ) -> None:
        self.table = table
        self.interface_version = interface_version
        self.silent_messages = silent_messages
        self.registers: dict[int, int] = {}
        self.vram = bytearray(_BAR0_SIZE)
        self.messages: list[tuple[int, int]] = []
        self.vram_reads: list[tuple[int, int]] = []
        self.table_pointer = _MC_BASE + _BOOT_PAGE
        self._pointer_high = 0

    @override
    def pcie_mem_read(self, address: int, size: int) -> bytes:
        if _BAR0_BASE <= address < _BAR0_BASE + _BAR0_SIZE:
            offset = address - _BAR0_BASE
            self.vram_reads.append((offset, size))
            return bytes(self.vram[offset : offset + size])
        assert size == _DWORD_SIZE
        return self.registers.get(address - _BAR5_BASE, 0).to_bytes(_DWORD_SIZE, "little")

    @override
    def pcie_mem_write(self, address: int, data: "ReadableBuffer") -> None:
        raw = self._to_bytes(data)
        assert _BAR5_BASE <= address < _BAR5_BASE + _BAR5_SIZE, "telemetry must not write VRAM"
        assert len(raw) == _DWORD_SIZE
        value = int.from_bytes(raw, "little")
        relative = address - _BAR5_BASE
        self.registers[relative] = value
        if relative != _MESSAGE_OFFSET:
            return
        parameter = self.registers[_PARAMETER_OFFSET]
        self.messages.append((value, parameter))
        if value in self.silent_messages:
            return
        if value == _MSG_GET_DRIVER_IF_VERSION:
            self.registers[_PARAMETER_OFFSET] = self.interface_version
        elif value == _MSG_SET_DRAM_HIGH:
            self._pointer_high = parameter
        elif value == _MSG_SET_DRAM_LOW:
            self.table_pointer = (self._pointer_high << 32) | parameter
        elif value == _MSG_TRANSFER_TABLE:
            assert parameter == _TABLE_SMU_METRICS
            offset = self.table_pointer - _MC_BASE
            self.vram[offset : offset + len(self.table)] = self.table
        self.registers[_RESPONSE_OFFSET] = 1


def _session(fake: _FakeSmu) -> "PciTransport":
    return fake


def _pointer_messages(physical_address: int) -> list[tuple[int, int]]:
    target = _MC_BASE + physical_address
    return [(_MSG_SET_DRAM_HIGH, target >> 32), (_MSG_SET_DRAM_LOW, target & 0xFFFF_FFFF)]


def test_fixtures_are_real_captures_with_the_serial_number_replaced() -> None:
    for name in ("idle", "idle_pinned", "load"):
        raw = _fixture(name)
        assert len(raw) == AMD_SMU_METRICS_TABLE_SIZE
        assert raw[_SERIAL_SLICE] == _DUMMY_SERIAL


def test_idle_capture_decodes_to_the_recorded_idle_readings() -> None:
    metrics = decode_amd_smu_metrics(_fixture("idle"), driver_interface_version=_VERIFIED_VERSION)

    assert isinstance(metrics, AmdSmuMetrics)
    assert metrics.driver_interface_version == _VERIFIED_VERSION
    assert metrics.socket_power_w == 7
    assert metrics.power_limit_w == 132
    assert metrics.gfx_clock_mhz == 30
    assert metrics.gfx_clock_pre_deep_sleep_mhz == 802
    assert metrics.gfx_clock_target_mhz == 799
    assert metrics.fabric_clock_mhz == 21
    assert metrics.memory_clock_mhz == 2
    assert metrics.temperature_edge_c == 40
    assert metrics.temperature_hotspot_c == 42
    assert metrics.temperature_hotspot_gfx_c == 41
    assert metrics.temperature_hotspot_soc_c == 42
    assert metrics.temperature_memory_c == 60
    assert metrics.gfx_activity_percent == 2
    assert metrics.memory_activity_percent == 0
    assert metrics.fan_pwm_percent == 0
    assert metrics.fan_rpm == 0
    assert metrics.pcie_link_speed == 3
    assert metrics.pcie_link_width == 2
    assert metrics.raw == _fixture("idle")


def test_load_capture_decodes_to_the_recorded_load_readings() -> None:
    metrics = decode_amd_smu_metrics(_fixture("load"), driver_interface_version=_VERIFIED_VERSION)

    assert metrics.socket_power_w == 131
    assert metrics.power_limit_w == 132
    assert metrics.gfx_clock_mhz == 2421
    assert metrics.gfx_clock_pre_deep_sleep_mhz == 2502
    assert metrics.gfx_clock_target_mhz == 2612
    assert metrics.fabric_clock_mhz == 2133
    assert metrics.memory_clock_mhz == 1739
    assert metrics.temperature_edge_c == 45
    assert metrics.temperature_hotspot_c == 63
    assert metrics.temperature_hotspot_gfx_c == 63
    assert metrics.temperature_hotspot_soc_c == 51
    assert metrics.temperature_memory_c == 63
    assert metrics.gfx_activity_percent == 93
    assert metrics.memory_activity_percent == 38
    assert metrics.fan_pwm_percent == 14
    assert metrics.fan_rpm == 237
    assert metrics.pcie_link_speed == 3
    assert metrics.pcie_link_width == 2


def test_every_decoded_field_reads_its_own_offset() -> None:
    # Real captures cannot pin the layout alone: this card reports the same number for
    # socket power (offset 136) and total board power (138). A table with a distinct value
    # at every decoded offset can.
    raw = bytearray(_fixture("load"))
    two_byte_fields = {
        44: 1001,
        46: 1002,
        48: 1003,
        52: 1004,
        56: 1005,
        68: 1006,
        124: 1007,
        126: 1008,
        136: 1009,
        138: 2000,
        140: 1010,
        142: 1011,
        144: 1012,
        146: 1013,
        148: 1014,
        170: 1015,
    }
    for offset, value in two_byte_fields.items():
        raw[offset : offset + 2] = value.to_bytes(2, "little")
    raw[166], raw[167], raw[168], raw[169] = 4, 8, 77, 0xEE

    metrics = decode_amd_smu_metrics(bytes(raw), driver_interface_version=_VERIFIED_VERSION)

    assert (
        metrics.gfx_clock_target_mhz,
        metrics.gfx_clock_pre_deep_sleep_mhz,
        metrics.gfx_clock_mhz,
        metrics.fabric_clock_mhz,
        metrics.memory_clock_mhz,
        metrics.power_limit_w,
        metrics.gfx_activity_percent,
        metrics.memory_activity_percent,
        metrics.socket_power_w,
        metrics.temperature_edge_c,
        metrics.temperature_hotspot_c,
        metrics.temperature_hotspot_gfx_c,
        metrics.temperature_hotspot_soc_c,
        metrics.temperature_memory_c,
        metrics.fan_rpm,
    ) == tuple(range(1001, 1016))
    assert (metrics.pcie_link_speed, metrics.pcie_link_width, metrics.fan_pwm_percent) == (4, 8, 77)


def test_pinned_idle_capture_shows_raised_clocks_without_load() -> None:
    idle = decode_amd_smu_metrics(_fixture("idle"), driver_interface_version=_VERIFIED_VERSION)
    pinned = decode_amd_smu_metrics(
        _fixture("idle_pinned"),
        driver_interface_version=_VERIFIED_VERSION,
    )

    assert pinned.socket_power_w == 17
    assert pinned.memory_clock_mhz == 1454
    assert pinned.memory_clock_mhz > idle.memory_clock_mhz
    assert pinned.gfx_activity_percent == 2


def test_unverified_interface_version_refuses_to_decode() -> None:
    assert frozenset({_VERIFIED_VERSION}) == VERIFIED_AMD_SMU_DRIVER_INTERFACE_VERSIONS
    for version in (0x2E, 0x32, 0x34, 0):
        with pytest.raises(AmdSmuUnsupportedInterfaceError, match=f"0x{version:02X}"):
            decode_amd_smu_metrics(_fixture("load"), driver_interface_version=version)


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        bytes(AMD_SMU_METRICS_TABLE_SIZE - 1),
        bytes(AMD_SMU_METRICS_TABLE_SIZE + 1),
        bytes(AMD_SMU_METRICS_TABLE_SIZE),
        b"\xff" * AMD_SMU_METRICS_TABLE_SIZE,
    ],
    ids=["empty", "short", "long", "all-zero", "all-ones"],
)
def test_wrong_sized_or_unwritten_tables_are_rejected(raw: bytes) -> None:
    with pytest.raises(AmdSmuError):
        decode_amd_smu_metrics(raw, driver_interface_version=_VERIFIED_VERSION)


def test_metrics_hide_the_raw_table_from_repr_and_json() -> None:
    metrics = decode_amd_smu_metrics(_fixture("load"), driver_interface_version=_VERIFIED_VERSION)

    payload = json.loads(json.dumps(metrics.to_dict()))

    # The raw table carries the card's serial number, so it must not leak into logs.
    assert "raw" not in payload
    assert "a0a1a2a3" not in json.dumps(payload)
    assert "raw" not in repr(metrics)
    assert payload["socket_power_w"] == 131
    assert payload["driver_interface_version"] == _VERIFIED_VERSION
    assert not hasattr(metrics, "__dict__")
    with pytest.raises(FrozenInstanceError):
        setattr(metrics, "fan_rpm", 0)  # noqa: B010


def test_boot_and_metrics_modules_agree_on_the_boot_table_page() -> None:
    assert AMD_SMU_BOOT_TABLE_PHYSICAL_ADDRESS == _SMU_TABLE_PADDR == _BOOT_PAGE


def _reader(fake: _FakeSmu, *, timeout: float = 1.0) -> AmdSmuMetricsReader:
    return AmdSmuMetricsReader(_session(fake), _discovery(), _bars(), timeout=timeout)


@pytest.fixture(autouse=True)
def _known_mc_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(amd_smu, "read_mc_base", lambda *_a, **_k: _MC_BASE)


def test_first_read_points_the_smu_at_its_boot_page_and_reads_the_table_there() -> None:
    fake = _FakeSmu(_fixture("load"))

    metrics = _reader(fake).read()

    assert metrics == decode_amd_smu_metrics(
        _fixture("load"),
        driver_interface_version=_VERIFIED_VERSION,
    )
    assert fake.messages == [
        (_MSG_GET_DRIVER_IF_VERSION, 0),
        *_pointer_messages(_BOOT_PAGE),
        (_MSG_TRANSFER_TABLE, _TABLE_SMU_METRICS),
    ]
    assert fake.vram_reads == [(_BOOT_PAGE, AMD_SMU_METRICS_TABLE_SIZE)]


def test_later_reads_cost_one_message_and_return_fresh_readings() -> None:
    fake = _FakeSmu(_fixture("idle"))
    reader = _reader(fake)
    assert reader.read().socket_power_w == 7
    sent = len(fake.messages)
    fake.table = _fixture("load")

    loaded = reader.read()

    assert fake.messages[sent:] == [(_MSG_TRANSFER_TABLE, _TABLE_SMU_METRICS)]
    assert loaded.socket_power_w > 100


def test_an_smu_left_pointing_elsewhere_is_brought_back_before_it_writes() -> None:
    # A process killed by an older build, or another driver, may have left the pointer on
    # memory this process now uses for something else.
    fake = _FakeSmu(_fixture("load"))
    fake.table_pointer = _MC_BASE + _ELSEWHERE_PAGE

    _reader(fake).read()

    assert fake.table_pointer == _MC_BASE + _BOOT_PAGE
    assert not any(fake.vram[_ELSEWHERE_PAGE : _ELSEWHERE_PAGE + AMD_SMU_METRICS_TABLE_SIZE])


def test_unverified_smu_is_refused_before_anything_is_changed() -> None:
    fake = _FakeSmu(_fixture("load"), interface_version=0x2E)
    reader = _reader(fake)

    for _ in range(2):
        with pytest.raises(AmdSmuUnsupportedInterfaceError, match="0x2E"):
            reader.read()

    # Asked once, remembered, and nothing else was sent or read.
    assert fake.messages == [(_MSG_GET_DRIVER_IF_VERSION, 0)]
    assert fake.vram_reads == []
    assert reader.driver_interface_version() == 0x2E
    assert read_amd_smu_driver_interface_version(_session(fake), _discovery(), bars=_bars()) == 0x2E


def test_a_transfer_the_smu_never_finishes_is_a_timeout_and_no_table_is_read() -> None:
    fake = _FakeSmu(_fixture("load"), silent_messages=frozenset({_MSG_TRANSFER_TABLE}))
    reader = _reader(fake, timeout=0.001)

    with pytest.raises(AmdSmuTimeoutError, match="0x12"):
        reader.read()

    assert fake.vram_reads == []
    # The pointer was set before the transfer hung, so the next read does not set it again.
    fake.silent_messages = frozenset()
    sent = len(fake.messages)
    reader.read()
    assert fake.messages[sent:] == [(_MSG_TRANSFER_TABLE, _TABLE_SMU_METRICS)]


def test_a_pointer_message_that_failed_is_sent_again_on_the_next_read() -> None:
    fake = _FakeSmu(_fixture("load"), silent_messages=frozenset({_MSG_SET_DRAM_LOW}))
    fake.table_pointer = _MC_BASE + _ELSEWHERE_PAGE
    reader = _reader(fake, timeout=0.001)

    with pytest.raises(AmdSmuTimeoutError):
        reader.read()

    # Nothing was transferred while the pointer was still wrong.
    assert (_MSG_TRANSFER_TABLE, _TABLE_SMU_METRICS) not in fake.messages
    fake.silent_messages = frozenset()
    sent = len(fake.messages)
    reader.read()
    assert fake.messages[sent:] == [
        *_pointer_messages(_BOOT_PAGE),
        (_MSG_TRANSFER_TABLE, _TABLE_SMU_METRICS),
    ]
    assert fake.table_pointer == _MC_BASE + _BOOT_PAGE
