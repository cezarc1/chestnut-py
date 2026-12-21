import math
import struct
from dataclasses import dataclass, field
from enum import StrEnum
from time import monotonic
from typing import TYPE_CHECKING

from chestnut_pci.errors import ChestnutError
from chestnut_pci.mmio import MmioRegion, get_mmio_region
from chestnut_pci.pci import setup_pci_bars
from chestnut_runtime.amd_discovery import AmdDiscovery, IpInstance, IpVersion
from chestnut_runtime.amd_gmc import read_mc_base
from chestnut_runtime.amd_state import MP0_HW_ID, MP1_HW_ID

if TYPE_CHECKING:
    from collections.abc import Iterable

    from chestnut_pci.pci import PciBarInfo
    from chestnut_pci.usb_session import PciTransport

_MP0_14_0_2 = IpVersion(14, 0, 2)
_MP1_BASE_SEGMENT = 1
_MP1_MESSAGE_OFFSET = 130
_MP1_PARAMETER_OFFSET = 146
_MP1_RESPONSE_OFFSET = 154
_MESSAGE_GET_DPM_FREQUENCY = 0x1F
_MESSAGE_SET_SOFT_MIN_FREQUENCY = 0x19
_MESSAGE_SET_SOFT_MAX_FREQUENCY = 0x1A
_DPM_COUNT_INDEX = 0xFF
_AUTO_SOFT_MIN_FREQUENCY = 0
_AUTO_SOFT_MAX_FREQUENCY = 0xFFFF
_FREQUENCY_MASK = 0x7FFFFFFF
_FREQUENCY_PARAMETER_MASK = 0xFFFF
_RESPONSE_SUCCESS = 1
_DEFAULT_TIMEOUT_SECONDS = 1.0
_MESSAGE_GET_DRIVER_IF_VERSION = 0x03
_MESSAGE_SET_DRIVER_DRAM_ADDR_HIGH = 0x0E
_MESSAGE_SET_DRIVER_DRAM_ADDR_LOW = 0x0F
_MESSAGE_TRANSFER_TABLE_SMU_TO_DRAM = 0x12
_TABLE_SMU_METRICS = 5
_U32_MASK = 0xFFFF_FFFF
_VRAM_BAR_INDEX = 0

# Where boot leaves the SMU's table pointer, as an offset into VRAM.
AMD_SMU_BOOT_TABLE_PHYSICAL_ADDRESS = 0x24000
AMD_SMU_METRICS_TABLE_SIZE = 260
# The metrics layout is specific to the SMU's driver interface. Only versions whose fields
# were checked on real hardware (idle against load, or against a second source) are decoded.
VERIFIED_AMD_SMU_DRIVER_INTERFACE_VERSIONS: frozenset[int] = frozenset({0x33})

# Offsets into SmuMetrics_t for driver interface 0x33. Fields that did not move between
# the idle and load captures and have no second source are left undecoded in ``raw``.
_AVERAGE_CLOCKS = struct.Struct("<7H")
_AVERAGE_CLOCKS_OFFSET = 44
_POWER_LIMIT = struct.Struct("<H")
_POWER_LIMIT_OFFSET = 68
_ACTIVITY = struct.Struct("<2H")
_ACTIVITY_OFFSET = 124
_SOCKET_POWER = struct.Struct("<H")
_SOCKET_POWER_OFFSET = 136
_TEMPERATURES = struct.Struct("<5H")
_TEMPERATURES_OFFSET = 140
_PCIE_AND_FAN = struct.Struct("<3BxH")
_PCIE_AND_FAN_OFFSET = 166


class AmdSmuError(ChestnutError):
    pass


class AmdSmuTimeoutError(AmdSmuError, TimeoutError):
    pass


class AmdSmuUnsupportedInterfaceError(AmdSmuError):
    def __init__(self, driver_interface_version: int) -> None:
        verified = ", ".join(
            f"0x{version:02X}" for version in sorted(VERIFIED_AMD_SMU_DRIVER_INTERFACE_VERSIONS)
        )
        super().__init__(
            f"AMD SMU driver interface 0x{driver_interface_version:02X} has no verified "
            f"metrics layout (verified: {verified}); refusing to decode its metrics table"
        )
        self.driver_interface_version = driver_interface_version


class AmdSmuClock(StrEnum):
    UCLK = "uclk"
    FCLK = "fclk"
    SOCCLK = "socclk"
    GFXCLK = "gfxclk"


@dataclass(frozen=True, slots=True)
class AmdSmuClockFrequency:
    clock: AmdSmuClock
    megahertz: int


@dataclass(frozen=True, slots=True)
class AmdSmuMetrics:
    """SMU-side averages decoded from one metrics table transfer."""

    driver_interface_version: int
    socket_power_w: int
    # The card's sustained power limit; matches what GetPptLimit reports.
    power_limit_w: int
    # Effective graphics clock after deep sleep, so it falls to tens of MHz when idle.
    gfx_clock_mhz: int
    gfx_clock_pre_deep_sleep_mhz: int
    gfx_clock_target_mhz: int
    fabric_clock_mhz: int
    memory_clock_mhz: int
    temperature_edge_c: int
    temperature_hotspot_c: int
    temperature_hotspot_gfx_c: int
    temperature_hotspot_soc_c: int
    temperature_memory_c: int
    gfx_activity_percent: int
    memory_activity_percent: int
    fan_pwm_percent: int
    fan_rpm: int
    # The SMU's own view of the card's upstream link: PCIe generation and lane count.
    pcie_link_speed: int
    pcie_link_width: int
    # The whole table, for fields not decoded above. It carries the card's serial number,
    # so it is kept out of ``repr`` and ``to_dict``.
    raw: bytes = field(repr=False)

    def to_dict(self) -> dict[str, object]:
        return {
            "driver_interface_version": self.driver_interface_version,
            "socket_power_w": self.socket_power_w,
            "power_limit_w": self.power_limit_w,
            "gfx_clock_mhz": self.gfx_clock_mhz,
            "gfx_clock_pre_deep_sleep_mhz": self.gfx_clock_pre_deep_sleep_mhz,
            "gfx_clock_target_mhz": self.gfx_clock_target_mhz,
            "fabric_clock_mhz": self.fabric_clock_mhz,
            "memory_clock_mhz": self.memory_clock_mhz,
            "temperature_edge_c": self.temperature_edge_c,
            "temperature_hotspot_c": self.temperature_hotspot_c,
            "temperature_hotspot_gfx_c": self.temperature_hotspot_gfx_c,
            "temperature_hotspot_soc_c": self.temperature_hotspot_soc_c,
            "temperature_memory_c": self.temperature_memory_c,
            "gfx_activity_percent": self.gfx_activity_percent,
            "memory_activity_percent": self.memory_activity_percent,
            "fan_pwm_percent": self.fan_pwm_percent,
            "fan_rpm": self.fan_rpm,
            "pcie_link_speed": self.pcie_link_speed,
            "pcie_link_width": self.pcie_link_width,
        }


_CLOCK_IDS = {
    AmdSmuClock.UCLK: 2,
    AmdSmuClock.FCLK: 3,
    AmdSmuClock.SOCCLK: 1,
    AmdSmuClock.GFXCLK: 0,
}


def _register_offset(mp1: IpInstance, offset: int, name: str) -> int:
    try:
        base = mp1.bases[_MP1_BASE_SEGMENT]
    except IndexError:
        msg = f"AMD {name} requires discovered MP1 base segment {_MP1_BASE_SEGMENT}"
        raise AmdSmuError(msg) from None
    return (base + offset) * 4


def _send_message(
    mmio: MmioRegion,
    mp1: IpInstance,
    message: int,
    parameter: int,
    timeout: float,
) -> int:
    response_offset = _register_offset(mp1, _MP1_RESPONSE_OFFSET, "MP1_SMN_C2PMSG_90")
    parameter_offset = _register_offset(mp1, _MP1_PARAMETER_OFFSET, "MP1_SMN_C2PMSG_82")
    message_offset = _register_offset(mp1, _MP1_MESSAGE_OFFSET, "MP1_SMN_C2PMSG_66")
    mmio.write_u32(response_offset, 0)
    mmio.write_u32(parameter_offset, parameter)
    mmio.write_u32(message_offset, message)
    deadline = monotonic() + timeout
    while True:
        response = mmio.read_u32(response_offset)
        if response == _RESPONSE_SUCCESS:
            return mmio.read_u32(parameter_offset)
        if monotonic() >= deadline:
            msg = f"AMD SMU message 0x{message:02X} did not complete within {timeout:.3f} seconds"
            raise AmdSmuTimeoutError(msg)


def _highest_frequency(
    mmio: MmioRegion,
    mp1: IpInstance,
    clock: AmdSmuClock,
    timeout: float,
) -> int:
    clock_id = _CLOCK_IDS[clock]
    count = (
        _send_message(
            mmio,
            mp1,
            _MESSAGE_GET_DPM_FREQUENCY,
            (clock_id << 16) | _DPM_COUNT_INDEX,
            timeout,
        )
        & _FREQUENCY_MASK
    )
    if not 0 < count <= _DPM_COUNT_INDEX:
        msg = f"AMD SMU {clock.value} reported invalid DPM frequency count {count}"
        raise AmdSmuError(msg)
    frequency = (
        _send_message(
            mmio,
            mp1,
            _MESSAGE_GET_DPM_FREQUENCY,
            (clock_id << 16) | (count - 1),
            timeout,
        )
        & _FREQUENCY_MASK
    )
    if not 0 < frequency <= _FREQUENCY_PARAMETER_MASK:
        msg = f"AMD SMU {clock.value} reported invalid highest DPM frequency {frequency} MHz"
        raise AmdSmuError(msg)
    return frequency


def _mailbox(
    session: "PciTransport",
    discovery: AmdDiscovery,
    bars: "Iterable[PciBarInfo] | None",
    timeout: float,
) -> tuple[MmioRegion, IpInstance]:
    if not math.isfinite(timeout) or timeout <= 0:
        msg = f"AMD SMU timeout must be finite and positive, got {timeout!r}"
        raise AmdSmuError(msg)
    if discovery.arch != "gfx1200":
        msg = f"AMD SMU clock control requires gfx1200, got {discovery.arch or 'unknown'}"
        raise AmdSmuError(msg)
    mp0 = discovery.require(MP0_HW_ID)
    if mp0.version != _MP0_14_0_2:
        msg = (
            f"AMD MP0 version {mp0.version.major}.{mp0.version.minor}.{mp0.version.revision} "
            "does not match required 14.0.2"
        )
        raise AmdSmuError(msg)
    mp1 = discovery.require(MP1_HW_ID)
    prepared_bars = setup_pci_bars(session) if bars is None else tuple(bars)
    return get_mmio_region(session, prepared_bars, 5), mp1


def set_amd_high_performance(
    session: "PciTransport",
    discovery: AmdDiscovery,
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
) -> tuple[AmdSmuClockFrequency, ...]:
    # RX 9060 SMU GetMinDpmFreq/GetMaxDpmFreq return fixed DPM table bounds regardless of
    # active soft limits, and pins outlive the USB session until restored or power-cycled.
    mmio, mp1 = _mailbox(session, discovery, bars, timeout)
    selected = []
    for clock, clock_id in _CLOCK_IDS.items():
        frequency = _highest_frequency(mmio, mp1, clock, timeout)
        parameter = (clock_id << 16) | frequency
        _send_message(mmio, mp1, _MESSAGE_SET_SOFT_MIN_FREQUENCY, parameter, timeout)
        _send_message(mmio, mp1, _MESSAGE_SET_SOFT_MAX_FREQUENCY, parameter, timeout)
        selected.append(AmdSmuClockFrequency(clock, frequency))
    return tuple(selected)


def restore_amd_default_clocks(
    session: "PciTransport",
    discovery: AmdDiscovery,
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
) -> None:
    mmio, mp1 = _mailbox(session, discovery, bars, timeout)
    failures: list[tuple[str, Exception]] = []
    for clock, clock_id in _CLOCK_IDS.items():
        for name, message, frequency in (
            ("soft min", _MESSAGE_SET_SOFT_MIN_FREQUENCY, _AUTO_SOFT_MIN_FREQUENCY),
            ("soft max", _MESSAGE_SET_SOFT_MAX_FREQUENCY, _AUTO_SOFT_MAX_FREQUENCY),
        ):
            try:
                _send_message(mmio, mp1, message, (clock_id << 16) | frequency, timeout)
            except Exception as error:  # noqa: BLE001
                failures.append((f"{clock.value} {name}", error))
    if failures:
        detail = "; ".join(f"{limit}: {error}" for limit, error in failures)
        msg = f"AMD SMU could not restore the default DPM range ({detail})"
        raise AmdSmuError(msg) from failures[0][1]


def _require_verified_interface(driver_interface_version: int) -> None:
    if driver_interface_version not in VERIFIED_AMD_SMU_DRIVER_INTERFACE_VERSIONS:
        raise AmdSmuUnsupportedInterfaceError(driver_interface_version)


def decode_amd_smu_metrics(raw: bytes, *, driver_interface_version: int) -> AmdSmuMetrics:
    """Decode one metrics table, refusing layouts that were never checked on hardware."""
    _require_verified_interface(driver_interface_version)
    if len(raw) != AMD_SMU_METRICS_TABLE_SIZE:
        msg = f"AMD SMU metrics table must be {AMD_SMU_METRICS_TABLE_SIZE} bytes, got {len(raw)}"
        raise AmdSmuError(msg)
    if not any(raw) or all(byte == 0xFF for byte in raw):  # noqa: PLR2004
        msg = "AMD SMU metrics table is blank; the SMU did not write the page it was given"
        raise AmdSmuError(msg)
    (
        gfx_clock_target,
        gfx_clock_pre_deep_sleep,
        gfx_clock,
        _fabric_clock_pre_deep_sleep,
        fabric_clock,
        _memory_clock_pre_deep_sleep,
        memory_clock,
    ) = _AVERAGE_CLOCKS.unpack_from(raw, _AVERAGE_CLOCKS_OFFSET)
    (power_limit,) = _POWER_LIMIT.unpack_from(raw, _POWER_LIMIT_OFFSET)
    gfx_activity, memory_activity = _ACTIVITY.unpack_from(raw, _ACTIVITY_OFFSET)
    (socket_power,) = _SOCKET_POWER.unpack_from(raw, _SOCKET_POWER_OFFSET)
    edge, hotspot, hotspot_gfx, hotspot_soc, memory = _TEMPERATURES.unpack_from(
        raw,
        _TEMPERATURES_OFFSET,
    )
    pcie_link_speed, pcie_link_width, fan_pwm, fan_rpm = _PCIE_AND_FAN.unpack_from(
        raw,
        _PCIE_AND_FAN_OFFSET,
    )
    return AmdSmuMetrics(
        driver_interface_version=driver_interface_version,
        socket_power_w=socket_power,
        power_limit_w=power_limit,
        gfx_clock_mhz=gfx_clock,
        gfx_clock_pre_deep_sleep_mhz=gfx_clock_pre_deep_sleep,
        gfx_clock_target_mhz=gfx_clock_target,
        fabric_clock_mhz=fabric_clock,
        memory_clock_mhz=memory_clock,
        temperature_edge_c=edge,
        temperature_hotspot_c=hotspot,
        temperature_hotspot_gfx_c=hotspot_gfx,
        temperature_hotspot_soc_c=hotspot_soc,
        temperature_memory_c=memory,
        gfx_activity_percent=gfx_activity,
        memory_activity_percent=memory_activity,
        fan_pwm_percent=fan_pwm,
        fan_rpm=fan_rpm,
        pcie_link_speed=pcie_link_speed,
        pcie_link_width=pcie_link_width,
        raw=bytes(raw),
    )


def read_amd_smu_driver_interface_version(
    session: "PciTransport",
    discovery: AmdDiscovery,
    *,
    bars: "Iterable[PciBarInfo] | None" = None,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
) -> int:
    mmio, mp1 = _mailbox(session, discovery, bars, timeout)
    return _send_message(mmio, mp1, _MESSAGE_GET_DRIVER_IF_VERSION, 0, timeout)


def _point_table(
    mmio: MmioRegion,
    mp1: IpInstance,
    table_address: int,
    timeout: float,
) -> None:
    _send_message(mmio, mp1, _MESSAGE_SET_DRIVER_DRAM_ADDR_HIGH, table_address >> 32, timeout)
    _send_message(mmio, mp1, _MESSAGE_SET_DRIVER_DRAM_ADDR_LOW, table_address & _U32_MASK, timeout)


@dataclass(slots=True)
class AmdSmuMetricsReader:
    session: "PciTransport"
    discovery: AmdDiscovery
    bars: "tuple[PciBarInfo, ...]"
    timeout: float = _DEFAULT_TIMEOUT_SECONDS
    _interface_version: int | None = field(default=None, init=False)
    _table_pointed: bool = field(default=False, init=False)

    def driver_interface_version(self) -> int:
        if self._interface_version is None:
            self._interface_version = read_amd_smu_driver_interface_version(
                self.session,
                self.discovery,
                bars=self.bars,
                timeout=self.timeout,
            )
        return self._interface_version

    def read(self) -> AmdSmuMetrics:
        version = self.driver_interface_version()
        _require_verified_interface(version)
        mmio, mp1 = _mailbox(self.session, self.discovery, self.bars, self.timeout)
        if not self._table_pointed:
            mc_base = read_mc_base(self.session, self.discovery, bars=self.bars)
            _point_table(mmio, mp1, mc_base + AMD_SMU_BOOT_TABLE_PHYSICAL_ADDRESS, self.timeout)
            self._table_pointed = True
        _send_message(
            mmio,
            mp1,
            _MESSAGE_TRANSFER_TABLE_SMU_TO_DRAM,
            _TABLE_SMU_METRICS,
            self.timeout,
        )
        vram = get_mmio_region(self.session, self.bars, _VRAM_BAR_INDEX)
        raw = vram.read(AMD_SMU_BOOT_TABLE_PHYSICAL_ADDRESS, AMD_SMU_METRICS_TABLE_SIZE)
        return decode_amd_smu_metrics(raw, driver_interface_version=version)
