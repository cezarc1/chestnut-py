from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, NamedTuple, assert_never

from chestnut_pci.telemetry import SlotState
from chestnut_pci.usb import UsbLinkSpeed
from chestnut_pci.usb_session import CARD_SEATED_ADVICE

if TYPE_CHECKING:
    from chestnut_pci.pci import PciLinkHealth
    from chestnut_pci.telemetry import ChestnutDockTelemetry, PciHopTelemetry
    from chestnut_pci.usb import UsbDeviceInfo
    from chestnut_runtime.amd_smu import AmdSmuMetrics
    from chestnut_runtime.nv_telemetry_page import NvSharedReadings

# A card drawing at least this fraction of its sustained power limit is reported as
# power-limited. The SMU holds average power just under the limit, so 1.0 would never fire.
POWER_LIMIT_FRACTION = 0.95
_GIB = 1 << 30

# Share of the line rate that carries data: 8b/10b below PCIe Gen3 and for 5 Gbps USB,
# 128b/130b from PCIe Gen3 up, 128b/132b for 10 Gbps USB.
_PCIE_8B10B_MAX_SPEED = 2
_ENCODING_8B10B = 8 / 10
_ENCODING_128B130B = 128 / 130
_ENCODING_128B132B = 128 / 132


class _UsbPayloadGbps(NamedTuple):
    slowest: float
    fastest: float


def _usb_payload_gbps(speed: UsbLinkSpeed) -> _UsbPayloadGbps | None:
    match speed:
        case UsbLinkSpeed.UNKNOWN:
            return None
        case UsbLinkSpeed.LOW_1_5M:
            return _UsbPayloadGbps(0.0015, 0.0015)
        case UsbLinkSpeed.FULL_12M:
            return _UsbPayloadGbps(0.012, 0.012)
        case UsbLinkSpeed.HIGH_480M:
            return _UsbPayloadGbps(0.48, 0.48)
        case UsbLinkSpeed.SUPER_5G:
            return _UsbPayloadGbps(5.0 * _ENCODING_8B10B, 5.0 * _ENCODING_8B10B)
        case UsbLinkSpeed.SUPER_PLUS_10G_20G:
            return _UsbPayloadGbps(10.0 * _ENCODING_128B132B, 20.0 * _ENCODING_128B132B)
        case UsbLinkSpeed.SUPER_PLUS_X2_20G:
            return _UsbPayloadGbps(20.0 * _ENCODING_128B132B, 20.0 * _ENCODING_128B132B)
        case unreachable:
            assert_never(unreachable)


class FindingSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class TelemetryFindingCode(StrEnum):
    USB_NOT_SUPERSPEED = "usb_not_superspeed"
    BRIDGE_LINK_DOWN = "bridge_link_down"
    SLOT_LINK_DOWN = "slot_link_down"
    SLOT_EMPTY = "slot_empty"
    SLOT_NOT_ENUMERATED = "slot_not_enumerated"
    SLOT_LINK_DOWNGRADED = "slot_link_downgraded"
    PCI_LINK_ERRORS = "pci_link_errors"
    GPU_METRICS_UNAVAILABLE = "gpu_metrics_unavailable"
    POWER_LIMITED = "power_limited"
    GPU_FIRMWARE_STARTING = "gpu_firmware_starting"
    GPU_FIRMWARE_FAILED = "gpu_firmware_failed"


@dataclass(frozen=True, slots=True)
class TelemetryFinding:
    code: TelemetryFindingCode
    severity: FindingSeverity
    summary: str
    remedy: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code.value,
            "severity": self.severity.value,
            "summary": self.summary,
            "remedy": self.remedy,
        }


class GpuVendor(StrEnum):
    AMD = "amd"
    NVIDIA = "nvidia"


@dataclass(frozen=True, slots=True)
class GpuTelemetry:
    """The readings shared by every vendor, plus the vendor's own.

    A reading the card does not give, or did not give for this sample, is None and is shown
    as not available; it is never filled in with zero or an older value.
    """

    power_w: float | None
    power_limit_w: float | None
    temperature_c: float | None
    hotspot_temperature_c: float | None
    memory_temperature_c: float | None
    utilization_percent: int | None
    memory_utilization_percent: int | None
    clock_mhz: int | None
    memory_clock_mhz: int | None
    fan_percent: int | None
    fan_rpm: int | None
    vendor: GpuVendor
    amd: "AmdSmuMetrics | None" = None
    nvidia: "NvSharedReadings | None" = None

    @property
    def performance_state(self) -> int | None:
        """The card's performance state (0 is the fastest), where the vendor reports one."""
        return None if self.nvidia is None else self.nvidia.pstate

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "vendor": self.vendor.value,
            "power_w": self.power_w,
            "power_limit_w": self.power_limit_w,
            "temperature_c": self.temperature_c,
            "hotspot_temperature_c": self.hotspot_temperature_c,
            "memory_temperature_c": self.memory_temperature_c,
            "utilization_percent": self.utilization_percent,
            "memory_utilization_percent": self.memory_utilization_percent,
            "clock_mhz": self.clock_mhz,
            "memory_clock_mhz": self.memory_clock_mhz,
            "fan_percent": self.fan_percent,
            "fan_rpm": self.fan_rpm,
            "amd": None if self.amd is None else self.amd.to_dict(),
        }
        # Only an NVIDIA card has this key, so an AMD card's payload is as it always was.
        if self.nvidia is not None:
            payload["nvidia"] = asdict(self.nvidia)
        return payload


def reading_text(value: float | None, unit: str = "") -> str:
    """Return a reading rounded to a whole number with its unit, or N/A when there is none."""
    return "N/A" if value is None else f"{value:.0f}{unit}"


def _headline_temperature(gpu: GpuTelemetry) -> str:
    if gpu.hotspot_temperature_c is not None:
        return f"{gpu.hotspot_temperature_c:.0f} C hotspot"
    return reading_text(gpu.temperature_c, " C")


@dataclass(frozen=True, slots=True)
class DeviceTelemetry:
    dock: "ChestnutDockTelemetry"
    # None when the card's metrics could not be decoded; the reason says why.
    gpu: GpuTelemetry | None
    vram_total_bytes: int
    # Memory backing live allocations, and memory kept mapped for reuse after a free.
    vram_allocated_bytes: int
    vram_cached_bytes: int
    gpu_unavailable_reason: str | None = None
    # True when a card was there and was asked for its metrics, but the read itself failed.
    gpu_read_failed: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "dock": self.dock.to_dict(),
            "gpu": None if self.gpu is None else self.gpu.to_dict(),
            "gpu_unavailable_reason": self.gpu_unavailable_reason,
            "gpu_read_failed": self.gpu_read_failed,
            "vram_total_bytes": self.vram_total_bytes,
            "vram_allocated_bytes": self.vram_allocated_bytes,
            "vram_cached_bytes": self.vram_cached_bytes,
        }

    def summary(self) -> str:
        """Return one line for a log: USB link, slot link, the card's headline readings."""
        parts: list[str] = []
        if self.dock.usb is not None:
            parts.append(f"USB {self.dock.usb.usb_speed.label}")
        parts.append(_slot_summary(self.dock))
        gpu = self.gpu
        parts.append(
            "GPU metrics unavailable"
            if gpu is None
            else (
                f"GPU {reading_text(gpu.power_w, ' W')} of "
                f"{reading_text(gpu.power_limit_w, ' W')}, "
                f"{_headline_temperature(gpu)}, {reading_text(gpu.utilization_percent, '%')} busy, "
                f"{reading_text(gpu.clock_mhz, ' MHz')}"
            )
        )
        # A dock inspected without a card has no memory to describe.
        if self.vram_total_bytes:
            parts.append(
                f"VRAM {self.vram_allocated_bytes / _GIB:.1f} of "
                f"{self.vram_total_bytes / _GIB:.1f} GiB allocated"
            )
        return " | ".join(parts)


def amd_smu_to_gpu_telemetry(metrics: "AmdSmuMetrics") -> GpuTelemetry:
    return GpuTelemetry(
        power_w=float(metrics.socket_power_w),
        power_limit_w=float(metrics.power_limit_w),
        # The edge sensor is the card's headline temperature, as in the amdgpu hwmon order.
        temperature_c=float(metrics.temperature_edge_c),
        hotspot_temperature_c=float(metrics.temperature_hotspot_c),
        memory_temperature_c=float(metrics.temperature_memory_c),
        utilization_percent=metrics.gfx_activity_percent,
        memory_utilization_percent=metrics.memory_activity_percent,
        clock_mhz=metrics.gfx_clock_mhz,
        memory_clock_mhz=metrics.memory_clock_mhz,
        fan_percent=metrics.fan_pwm_percent,
        fan_rpm=metrics.fan_rpm,
        vendor=GpuVendor.AMD,
        amd=metrics,
    )


def _trained_link(link: "PciLinkHealth") -> str:
    return f"Gen{link.current_speed} x{link.current_width}"


def _capable_link(link: "PciLinkHealth") -> str:
    return f"Gen{link.max_speed} x{link.max_width}"


_SLOT_STATE_SUMMARIES = {
    SlotState.LINK_DOWN: "slot link down",
    SlotState.NO_ENDPOINT: "slot empty",
    SlotState.UNKNOWN: "slot not enumerated",
}


def _slot_summary(dock: "ChestnutDockTelemetry") -> str:
    stated = _SLOT_STATE_SUMMARIES.get(dock.fabric.slot_state)
    if stated is not None:
        return stated
    link = dock.fabric.slot_link
    if link is None:
        return "slot link unreadable"
    if link.speed_degraded or link.width_degraded:
        return f"slot {_trained_link(link)} of {_capable_link(link)}"
    return f"slot {_trained_link(link)}"


def _pci_payload_gbps(link: "PciLinkHealth") -> float | None:
    line_rate = link.current_gtps
    if line_rate is None:
        return None
    encoding = (
        _ENCODING_8B10B if link.current_speed <= _PCIE_8B10B_MAX_SPEED else _ENCODING_128B130B
    )
    return line_rate * link.current_width * encoding


def assess_usb_link(usb: "UsbDeviceInfo | None") -> TelemetryFinding | None:
    """Judge the USB link alone. Its speed is known without opening the device."""
    if usb is None or usb.usb_speed is UsbLinkSpeed.UNKNOWN or usb.usb_speed.is_superspeed:
        return None
    return TelemetryFinding(
        code=TelemetryFindingCode.USB_NOT_SUPERSPEED,
        severity=FindingSeverity.WARNING,
        summary=f"USB link negotiated {usb.usb_speed.label} instead of SuperSpeed",
        remedy=(
            "Use the dock's primary USB-C port with a cable rated for 10 Gbps or better, "
            "plugged straight into the computer."
        ),
    )


def _slot_downgrade_finding(
    link: "PciLinkHealth",
    usb: "UsbDeviceInfo | None",
) -> TelemetryFinding | None:
    if not (link.speed_degraded or link.width_degraded):
        return None
    slot_gbps = _pci_payload_gbps(link)
    usb_gbps = None if usb is None else _usb_payload_gbps(usb.usb_speed)
    trained = _trained_link(link)
    capable = _capable_link(link)
    if slot_gbps is not None and usb_gbps is not None:
        usb_slowest, usb_fastest = usb_gbps
        if slot_gbps >= usb_fastest:
            return TelemetryFinding(
                code=TelemetryFindingCode.SLOT_LINK_DOWNGRADED,
                severity=FindingSeverity.INFO,
                summary=(
                    f"Slot link trained at {trained} of a possible {capable}; at {slot_gbps:.1f} "
                    f"Gbps it is still faster than the {usb_fastest:.1f} Gbps USB link"
                ),
            )
        if slot_gbps >= usb_slowest:
            return TelemetryFinding(
                code=TelemetryFindingCode.SLOT_LINK_DOWNGRADED,
                severity=FindingSeverity.INFO,
                summary=(
                    f"Slot link trained at {trained} of a possible {capable}; at {slot_gbps:.1f} "
                    f"Gbps it is faster than the USB link if that runs at {usb_slowest:.1f} Gbps "
                    f"and slower if it runs at {usb_fastest:.1f} Gbps, and this host does not "
                    "report which"
                ),
            )
    return TelemetryFinding(
        code=TelemetryFindingCode.SLOT_LINK_DOWNGRADED,
        severity=FindingSeverity.WARNING,
        summary=f"Slot link trained at {trained} of a possible {capable}",
        remedy="Reseat the card in the dock and check its power connectors.",
    )


def _slot_findings(dock: "ChestnutDockTelemetry") -> list[TelemetryFinding]:
    fabric = dock.fabric
    if fabric.slot_state is SlotState.LINK_DOWN:
        return [
            TelemetryFinding(
                code=TelemetryFindingCode.SLOT_LINK_DOWN,
                severity=FindingSeverity.ERROR,
                summary="The dock's slot link is down; no card is answering",
                remedy=CARD_SEATED_ADVICE,
            )
        ]
    if fabric.slot_state is SlotState.NO_ENDPOINT:
        return [
            TelemetryFinding(
                code=TelemetryFindingCode.SLOT_EMPTY,
                severity=FindingSeverity.ERROR,
                summary="The dock's slot link is up, but no device function answers behind it",
                remedy="Reseat the card; if it persists, power-cycle the dock.",
            )
        ]
    if fabric.slot_state is SlotState.UNKNOWN:
        return [
            TelemetryFinding(
                code=TelemetryFindingCode.SLOT_NOT_ENUMERATED,
                severity=FindingSeverity.INFO,
                summary=(
                    "The dock has not been enumerated since it powered up, so the slot "
                    "could not be inspected"
                ),
            )
        ]
    if fabric.slot_link is None:
        return []
    finding = _slot_downgrade_finding(fabric.slot_link, dock.usb)
    return [] if finding is None else [finding]


def _describe_hop_errors(hop: "PciHopTelemetry") -> str | None:
    if hop.aer is None or not hop.aer.has_active_errors:
        return None
    names = (*hop.aer.uncorrectable_error_names, *hop.aer.correctable_error_names)
    return f"{hop.bdf} ({', '.join(names)})"


def _link_error_finding(dock: "ChestnutDockTelemetry") -> TelemetryFinding | None:
    described = [
        text for hop in dock.fabric.hops if (text := _describe_hop_errors(hop)) is not None
    ]
    if not described:
        return None
    uncorrectable = any(
        hop.aer is not None and hop.aer.uncorrectable_active for hop in dock.fabric.hops
    )
    return TelemetryFinding(
        code=TelemetryFindingCode.PCI_LINK_ERRORS,
        severity=FindingSeverity.ERROR if uncorrectable else FindingSeverity.WARNING,
        summary="PCIe link errors logged since the last clear: " + "; ".join(described),
        remedy=(
            "Reseat the card and the USB cable. The flags stay set until cleared, so clear "
            "them and re-run to see whether errors are still arriving."
        ),
    )


def assess_dock_telemetry(dock: "ChestnutDockTelemetry") -> tuple[TelemetryFinding, ...]:
    """Turn a dock snapshot into findings, in path order from the computer to the card."""
    findings: list[TelemetryFinding] = []
    usb_finding = assess_usb_link(dock.usb)
    if usb_finding is not None:
        findings.append(usb_finding)
    if dock.bridge is not None and not dock.bridge.link_up:
        findings.append(
            TelemetryFinding(
                code=TelemetryFindingCode.BRIDGE_LINK_DOWN,
                severity=FindingSeverity.ERROR,
                summary=(
                    "The bridge reports its PCIe link is not up "
                    f"(link state 0x{dock.bridge.ltssm_state:02X})"
                ),
                remedy=CARD_SEATED_ADVICE,
            )
        )
    findings.extend(_slot_findings(dock))
    link_errors = _link_error_finding(dock)
    if link_errors is not None:
        findings.append(link_errors)
    return tuple(findings)


def _gpu_findings(telemetry: DeviceTelemetry) -> list[TelemetryFinding]:
    gpu = telemetry.gpu
    if gpu is None:
        reason = telemetry.gpu_unavailable_reason or "no reason was recorded"
        if telemetry.gpu_read_failed:
            # Declining a card that cannot be decoded is a fact about the card. A card that
            # stops answering part-way through a read is a fault.
            return [
                TelemetryFinding(
                    code=TelemetryFindingCode.GPU_METRICS_UNAVAILABLE,
                    severity=FindingSeverity.WARNING,
                    summary=f"GPU metrics could not be read: {reason}",
                    remedy=(
                        "Read again. If it keeps failing, close the program using the GPU "
                        "and run `chestnut-doctor --recover`."
                    ),
                )
            ]
        return [
            TelemetryFinding(
                code=TelemetryFindingCode.GPU_METRICS_UNAVAILABLE,
                severity=FindingSeverity.INFO,
                summary=f"GPU metrics were not decoded: {reason}",
            )
        ]
    power, limit = gpu.power_w, gpu.power_limit_w
    if (
        power is not None
        and limit is not None
        and limit > 0
        and power >= POWER_LIMIT_FRACTION * limit
    ):
        return [
            TelemetryFinding(
                code=TelemetryFindingCode.POWER_LIMITED,
                severity=FindingSeverity.INFO,
                summary=(
                    f"GPU is drawing {power:.0f} W of its {limit:.0f} W "
                    "power limit, so the limit is what caps its speed"
                ),
            )
        ]
    return []


def assess_telemetry(telemetry: DeviceTelemetry) -> tuple[TelemetryFinding, ...]:
    """Turn a device snapshot into findings: the dock's first, then the card's."""
    return (*assess_dock_telemetry(telemetry.dock), *_gpu_findings(telemetry))


__all__ = [
    "POWER_LIMIT_FRACTION",
    "DeviceTelemetry",
    "FindingSeverity",
    "GpuTelemetry",
    "GpuVendor",
    "TelemetryFinding",
    "TelemetryFindingCode",
    "amd_smu_to_gpu_telemetry",
    "assess_dock_telemetry",
    "assess_telemetry",
    "assess_usb_link",
    "reading_text",
]
