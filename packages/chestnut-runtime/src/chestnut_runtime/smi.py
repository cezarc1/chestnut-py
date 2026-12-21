"""``chestnut-smi``: the dock and its card in the layout and flags of ``nvidia-smi``.

The frame, the column positions, the query field names and the error messages copy
nvidia-smi 580, so a person or a script that reads one reads the other. A reading this
device does not have prints ``N/A``; nothing is made up to fill a column. What nvidia-smi
has no place for (the USB link, the slot link, link errors, findings, and who took the
reading) goes in a third box under the process list.

An RTX 4090 in the dock is read through its own firmware, which takes about 7 s to start.
On a terminal the table comes at once with the dock and the card, a status line follows on
standard error while the firmware starts, then the readings; a file or a pipe gets only the
result. The firmware keeps running between readings of a ``--loop`` and
the card is reset on the way out, whatever the way out is.
"""

import argparse
import contextlib
import os
import sys
import textwrap
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, Protocol, Self

from chestnut_pci.errors import ChestnutError
from chestnut_runtime._version import __version__
from chestnut_runtime.gpu_telemetry import FindingSeverity, GpuTelemetry
from chestnut_runtime.nv_boot_report import NvBootProgress
from chestnut_runtime.nv_boot_shared import DEFAULT_DEADLINE_S
from chestnut_runtime.nv_card import NvCloseInterruptedError, NvDockUnresponsiveError
from chestnut_runtime.nv_telemetry import FIRST_WRITE_WAIT_S, NvStartStep, NvTelemetryError
from chestnut_runtime.smi_snapshot import (
    SmiSnapshot,
    SnapshotSource,
    nvidia_firmware_failed,
    nvidia_firmware_starting,
    nvidia_snapshot,
    snapshot_from_telemetry,
)
from chestnut_runtime.supported_card import is_telemetry_card, unsupported_card_in

if TYPE_CHECKING:
    from chestnut_pci.telemetry import ChestnutDockTelemetry
    from chestnut_pci.usb import UsbDeviceInfo

_NA = "N/A"
_MIB = 1 << 20
_COLUMNS = (41, 24, 22)
_INNER = sum(_COLUMNS) + len(_COLUMNS) - 1
_EDGE = f"+{'-' * _INNER}+"
_RULE = "+" + "+".join("-" * width for width in _COLUMNS) + "+"
_HEAVY = "|" + "+".join("=" * width for width in _COLUMNS) + "|"
_HEAVY_WIDE = f"|{'=' * _INNER}|"
_HEAD = (
    "| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |",
    "| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |",
    "|                                         |                        |               MIG M. |",
)
_PROCESS_HEAD = (
    "|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |"
)
_PROCESS_HEAD_2 = (
    "|        ID   ID                                                               Usage      |"
)
_NAME_WIDTH = 28
_COMPUTE_MODE = "E. Process"
_SEVERITY_LABELS = {
    FindingSeverity.INFO: "Note",
    FindingSeverity.WARNING: "Warning",
    FindingSeverity.ERROR: "Error",
}
_DEFAULT_TIMEOUT_SECONDS = 2.0
_DEFAULT_LOOP_SECONDS = 5.0
_EXIT_USAGE = 2
_EXIT_NO_DEVICE = 6
_EXIT_UNREADABLE = 9
_EXIT_UNKNOWN_OPTION = 255
_CLEAR_LINE = "\r\x1b[K"


class SmiError(Exception):
    """A failure to print as it is, with the exit code that goes with it."""

    def __init__(self, message: str, *, code: int) -> None:
        super().__init__(message)
        self.code = code


class NvidiaCardFound(Exception):  # noqa: N818 - a hand-over to the NVIDIA path, not a failure
    """The card in the dock is the RTX 4090: it is read through its firmware instead."""

    def __init__(self, device: "UsbDeviceInfo") -> None:
        super().__init__("the card in the dock is the NVIDIA card read for telemetry")
        self.device = device


class NvidiaCard(Protocol):
    """The RTX 4090 held for telemetry (``nv_telemetry_card.NvTelemetryCard``)."""

    @property
    def dock(self) -> "ChestnutDockTelemetry": ...

    def __enter__(self) -> Self: ...

    def __exit__(self, *exc: object) -> None: ...

    @property
    def needs_power_cycle(self) -> bool: ...

    def start(self, progress: Callable[["NvBootProgress | NvStartStep"], None]) -> None: ...

    def sample(self) -> GpuTelemetry: ...


def _open_nvidia_card(device: "UsbDeviceInfo") -> NvidiaCard:
    from chestnut_runtime.nv_telemetry_card import NvTelemetryCard  # noqa: PLC0415 - opens USB

    return NvTelemetryCard(device)


def _whole(value: float | None, unit: str = "") -> str:
    return _NA if value is None else f"{round(value)}{unit}"


def _mib(snapshot: SmiSnapshot, value: int) -> int | None:
    return value // _MIB if snapshot.has_readings and snapshot.memory_total_bytes else None


def _pstate(state: int | None) -> str | None:
    return None if state is None else f"P{state}"


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else f"{text[: width - 3]}..."


def _row(*cells: str) -> str:
    return "|" + "|".join(cells) + "|"


def _wide(text: str, indent: int = 2) -> str:
    return f"|{' ' * indent}{text:<{_INNER - indent - 1}} |"


def _card_rows(snapshot: SmiSnapshot) -> list[str]:
    name = _clip(snapshot.name or _NA, _NAME_WIDTH)
    used = _whole(_mib(snapshot, snapshot.memory_used_bytes), "MiB")
    total = _whole(_mib(snapshot, snapshot.memory_total_bytes), "MiB")
    return [
        _row(
            f"{0:>4}  {name:<{_NAME_WIDTH}} {_NA:>5} ",
            f"{snapshot.bus_id or _NA:>19} {_NA:>3} ",
            f"{_NA:>21} ",
        ),
        _row(
            f"{_whole(snapshot.fan_percent, '%'):>4}{_whole(snapshot.temperature_c, 'C'):>6}"
            f"    {_pstate(snapshot.performance_state) or _NA:<3}"
            f"{_whole(snapshot.power_w, 'W'):>15} / "
            f"{_whole(snapshot.power_limit_w, 'W'):>5} ",
            f"{used:>11} / {total:>9} ",
            f"{_whole(snapshot.utilization_percent, '%'):>8}{_COMPUTE_MODE:>13} ",
        ),
        _row(" " * _COLUMNS[0], " " * _COLUMNS[1], f"{_NA:>21} "),
    ]


def _process_row(snapshot: SmiSnapshot) -> str:
    if not snapshot.shared:
        return _wide("No running processes found")
    # Each value ends, or the name starts, under its heading in ``_PROCESS_HEAD``.
    name = _clip(" ".join(snapshot.source.cmdline.split()), 34)
    memory = _whole(_mib(snapshot, snapshot.memory_used_bytes), "MiB")
    return f"|{0:>5}   {_NA}  {_NA}{snapshot.source.pid:>16}{'C':>7}   {name:<36}{memory:>10} |"


def _could_not_read(snapshot: SmiSnapshot) -> str:
    return f"Process {snapshot.source.pid} could not read the device: {snapshot.error}"


def _source_line(snapshot: SmiSnapshot, now: float) -> str:
    pid = snapshot.source.pid
    if snapshot.error is not None:
        return _could_not_read(snapshot)
    if not snapshot.has_readings:
        return f"Process {pid} holds the device and did not answer; there is no reading to show"
    if not snapshot.shared:
        return "Source: read directly; no other process holds the device"
    age = f"Source: process {pid}, {snapshot.age(now):.1f} s ago"
    return f"{age}; it did not answer this request" if snapshot.unanswered else age


def _dock_lines(snapshot: SmiSnapshot, now: float) -> list[str]:
    lines: list[str] = []
    if snapshot.has_readings:
        errors = {None: _NA, True: "reported", False: "none"}[snapshot.link_errors]
        slot = snapshot.slot or _NA
        lines.append(
            f"USB {snapshot.usb_speed or _NA}    {slot[:1].upper()}{slot[1:]}    "
            f"Link errors: {errors}"
        )
    for finding in snapshot.findings:
        lines.append(f"{_SEVERITY_LABELS[finding.severity]}: {finding.summary}")
        if finding.remedy and finding.severity is not FindingSeverity.INFO:
            lines.append(f"Fix: {finding.remedy}")
    lines.append(_source_line(snapshot, now))
    return [
        _wide(piece)
        for line in lines
        for piece in textwrap.wrap(line, _INNER - 3, subsequent_indent="  ")
    ]


def render_table(snapshot: SmiSnapshot, *, now: float) -> str:
    """Return the default report: nvidia-smi's two boxes and a third for the dock."""
    title = f"CHESTNUT-SMI {__version__}"
    driver = f"Driver Version: {__version__}"
    dock = _clip(f"Dock: {snapshot.dock_firmware or _NA}", 22)
    lines = [
        time.strftime("%a %b %e %H:%M:%S %Y", time.localtime(now)),
        _EDGE,
        f"| {title:<34}{driver:<31}{dock:<22} |",
        _RULE,
        *_HEAD,
        _HEAVY,
        *_card_rows(snapshot),
        _RULE,
        "",
        _EDGE,
        _wide("Processes:", indent=1),
        _PROCESS_HEAD,
        _PROCESS_HEAD_2,
        _HEAVY_WIDE,
        _process_row(snapshot),
        _EDGE,
        "",
        _EDGE,
        _wide("Dock:", indent=1),
        *_dock_lines(snapshot, now),
        _EDGE,
    ]
    return "\n".join(lines) + "\n"


def render_list(snapshot: SmiSnapshot) -> str:
    return f"GPU 0: {snapshot.name or _NA} (UUID: {_NA})\n"


@dataclass(frozen=True, slots=True)
class _Field:
    """One ``--query`` field: its name, the names it also answers to, and its value."""

    name: str
    unit: str
    describe: str
    value: Callable[[SmiSnapshot, float], str | None]
    aliases: tuple[str, ...] = ()


def _number(value: float | None, pattern: str = "{:d}") -> str | None:
    return None if value is None else pattern.format(value)


def _rounded(value: float | None) -> str | None:
    return None if value is None else str(round(value))


def _timestamp(snapshot: SmiSnapshot, _now: float) -> str:
    taken = snapshot.taken_at
    stamp = time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(taken))
    return f"{stamp}.{int(taken * 1000) % 1000:03d}"


def _age(snapshot: SmiSnapshot, now: float) -> str | None:
    return f"{snapshot.age(now):.1f}" if snapshot.has_readings else None


_OURS = (
    _Field("timestamp", "", "When the reading was taken.", _timestamp),
    _Field("driver_version", "", "The version of chestnut-runtime.", lambda _s, _n: __version__),
    _Field("count", "", "The number of cards: one dock holds one.", lambda _s, _n: "1"),
    _Field("name", "", "The card's name, or its PCI ids.", lambda s, _n: s.name, ("gpu_name",)),
    _Field(
        "pci.bus_id",
        "",
        "The card's address behind the dock, as domain:bus:device.function.",
        lambda s, _n: s.bus_id,
        ("gpu_bus_id",),
    ),
    _Field(
        "pcie.link.gen.current",
        "",
        "The PCIe generation the slot link trained at.",
        lambda s, _n: _number(s.link_gen_current),
    ),
    _Field(
        "pcie.link.gen.max",
        "",
        "The highest PCIe generation both ends of the slot link can do.",
        lambda s, _n: _number(s.link_gen_max),
    ),
    _Field(
        "pcie.link.width.current",
        "",
        "The number of lanes the slot link trained at.",
        lambda s, _n: _number(s.link_width_current),
    ),
    _Field(
        "pcie.link.width.max",
        "",
        "The most lanes both ends of the slot link can do.",
        lambda s, _n: _number(s.link_width_max),
    ),
    _Field("index", "", "Always 0.", lambda _s, _n: "0"),
    _Field(
        "fan.speed", "%", "Fan speed, percent of maximum.", lambda s, _n: _number(s.fan_percent)
    ),
    _Field("temperature.gpu", "", "Edge temperature, C.", lambda s, _n: _rounded(s.temperature_c)),
    _Field(
        "temperature.memory",
        "",
        "Memory temperature, C.",
        lambda s, _n: _rounded(s.memory_temperature_c),
    ),
    _Field("power.draw", "W", "Power the card draws.", lambda s, _n: _number(s.power_w, "{:.2f}")),
    _Field(
        "power.limit",
        "W",
        "The card's power limit.",
        lambda s, _n: _number(s.power_limit_w, "{:.2f}"),
        ("gpu.power.requested_limit",),
    ),
    _Field(
        "memory.total",
        "MiB",
        "The card's memory.",
        lambda s, _n: _number(_mib(s, s.memory_total_bytes)),
    ),
    _Field(
        "memory.used",
        "MiB",
        "Memory the owning process has mapped, in use or kept for reuse.",
        lambda s, _n: _number(_mib(s, s.memory_used_bytes)),
    ),
    _Field(
        "memory.free",
        "MiB",
        "Total less used.",
        lambda s, _n: _number(_mib(s, s.memory_total_bytes - s.memory_used_bytes)),
    ),
    _Field(
        "compute_mode",
        "",
        "Always Exclusive_Process: one process at a time owns the device.",
        lambda _s, _n: "Exclusive_Process",
    ),
    _Field(
        "utilization.gpu",
        "%",
        "How busy the card's compute was.",
        lambda s, _n: _number(s.utilization_percent),
    ),
    _Field(
        "utilization.memory",
        "%",
        "How busy the card's memory was.",
        lambda s, _n: _number(s.memory_utilization_percent),
    ),
    _Field(
        "clocks.current.graphics",
        "MHz",
        "The compute clock.",
        lambda s, _n: _number(s.clock_mhz),
        ("clocks.gr",),
    ),
    _Field(
        "clocks.current.memory",
        "MHz",
        "The memory clock.",
        lambda s, _n: _number(s.memory_clock_mhz),
        ("clocks.mem",),
    ),
    _Field(
        "pstate",
        "",
        "The performance state, P0 (fastest) to P15. Only an NVIDIA card reports one.",
        lambda s, _n: _pstate(s.performance_state),
    ),
    _Field(
        "temperature.gpu.hotspot",
        "",
        "Hotspot temperature, C. Not an nvidia-smi field.",
        lambda s, _n: _rounded(s.hotspot_temperature_c),
    ),
    _Field(
        "fan.rpm", "", "Fan speed, RPM. Not an nvidia-smi field.", lambda s, _n: _number(s.fan_rpm)
    ),
    _Field(
        "usb.speed",
        "",
        "The USB link between host and dock. Not an nvidia-smi field.",
        lambda s, _n: s.usb_speed,
    ),
    _Field(
        "dock.firmware",
        "",
        "The dock's firmware version. Not an nvidia-smi field.",
        lambda s, _n: s.dock_firmware,
    ),
    _Field(
        "slot.state",
        "",
        "What the dock's slot holds. Not an nvidia-smi field.",
        lambda s, _n: s.slot_state,
    ),
    _Field(
        "snapshot.pid",
        "",
        "The process that read the device. Not an nvidia-smi field.",
        lambda s, _n: str(s.source.pid),
    ),
    _Field("snapshot.age", "s", "How old the reading is. Not an nvidia-smi field.", _age),
)

# Every field nvidia-smi 580 accepts, an alias after a bar. The ones not defined above are
# accepted and print N/A, as nvidia-smi does for a field a card lacks.
_NVIDIA_FIELDS = """
timestamp driver_version count name|gpu_name serial|gpu_serial uuid|gpu_uuid
pci.bus_id|gpu_bus_id pci.domain pci.bus pci.device pci.device_id pci.sub_device_id
vgpu_device_capability.homogeneous_placements pcie.link.gen.current pcie.link.gen.gpucurrent
pcie.link.gen.max pcie.link.gen.gpumax pcie.link.gen.hostmax pcie.link.width.current
pcie.link.width.max index display_mode display_attached display_active persistence_mode
addressing_mode accounting.mode accounting.buffer_size driver_model.current
driver_model.pending vbios_version inforom.img|inforom.image inforom.oem inforom.ecc
inforom.pwr|inforom.power inforom.checksum_validation gpu_recovery_action
gom.current|gpu_operation_mode.current gom.pending|gpu_operation_mode.pending fan.speed
pstate clocks_event_reasons.supported|clocks_throttle_reasons.supported
clocks_event_reasons.active|clocks_throttle_reasons.active
clocks_event_reasons.gpu_idle|clocks_throttle_reasons.gpu_idle
clocks_event_reasons.applications_clocks_setting|clocks_throttle_reasons.applications_clocks_setting
clocks_event_reasons.sw_power_cap|clocks_throttle_reasons.sw_power_cap
clocks_event_reasons.hw_slowdown|clocks_throttle_reasons.hw_slowdown
clocks_event_reasons.hw_thermal_slowdown|clocks_throttle_reasons.hw_thermal_slowdown
clocks_event_reasons.hw_power_brake_slowdown|clocks_throttle_reasons.hw_power_brake_slowdown
clocks_event_reasons.sw_thermal_slowdown|clocks_throttle_reasons.sw_thermal_slowdown
clocks_event_reasons.sync_boost|clocks_throttle_reasons.sync_boost
clocks_event_reasons_counters.sw_power_cap clocks_event_reasons_counters.sync_boost
clocks_event_reasons_counters.sw_thermal_slowdown
clocks_event_reasons_counters.hw_thermal_slowdown
clocks_event_reasons_counters.hw_power_brake_slowdown memory.total memory.reserved
memory.used memory.free compute_mode compute_cap utilization.gpu utilization.memory
utilization.encoder utilization.decoder utilization.jpeg utilization.ofa ecc.mode.current
ecc.mode.pending ecc.errors.corrected.volatile.device_memory
ecc.errors.corrected.volatile.dram ecc.errors.corrected.volatile.register_file
ecc.errors.corrected.volatile.l1_cache ecc.errors.corrected.volatile.l2_cache
ecc.errors.corrected.volatile.texture_memory ecc.errors.corrected.volatile.cbu
ecc.errors.corrected.volatile.sram ecc.errors.corrected.volatile.total
ecc.errors.corrected.aggregate.device_memory ecc.errors.corrected.aggregate.dram
ecc.errors.corrected.aggregate.register_file ecc.errors.corrected.aggregate.l1_cache
ecc.errors.corrected.aggregate.l2_cache ecc.errors.corrected.aggregate.texture_memory
ecc.errors.corrected.aggregate.cbu ecc.errors.corrected.aggregate.sram
ecc.errors.corrected.aggregate.total ecc.errors.uncorrected.volatile.device_memory
ecc.errors.uncorrected.volatile.dram ecc.errors.uncorrected.volatile.register_file
ecc.errors.uncorrected.volatile.l1_cache ecc.errors.uncorrected.volatile.l2_cache
ecc.errors.uncorrected.volatile.texture_memory ecc.errors.uncorrected.volatile.cbu
ecc.errors.uncorrected.volatile.sram ecc.errors.uncorrected.volatile.total
ecc.errors.uncorrected.aggregate.device_memory ecc.errors.uncorrected.aggregate.dram
ecc.errors.uncorrected.aggregate.register_file ecc.errors.uncorrected.aggregate.l1_cache
ecc.errors.uncorrected.aggregate.l2_cache ecc.errors.uncorrected.aggregate.texture_memory
ecc.errors.uncorrected.aggregate.cbu ecc.errors.uncorrected.aggregate.sram
ecc.errors.uncorrected.aggregate.total ecc.errors.uncorrected.volatile.sram.parity
ecc.errors.uncorrected.volatile.sram.secded ecc.errors.uncorrected.aggregate.sram.parity
ecc.errors.uncorrected.aggregate.sram.secded ecc.errors.uncorrected.aggregate.sram.l2
ecc.errors.uncorrected.aggregate.sram.sm ecc.errors.uncorrected.aggregate.sram.mcu
ecc.errors.uncorrected.aggregate.sram.pcie ecc.errors.uncorrected.aggregate.sram.other
retired_pages.single_bit_ecc.count|retired_pages.sbe
retired_pages.double_bit.count|retired_pages.dbe retired_pages.pending
remapped_rows.correctable|remapped_rows.sbe remapped_rows.correctable_inactive
remapped_rows.uncorrectable|remapped_rows.dbe remapped_rows.uncorrectable_inactive
remapped_rows.pending remapped_rows.failure remapped_rows.histogram.max
remapped_rows.histogram.high remapped_rows.histogram.partial remapped_rows.histogram.low
remapped_rows.histogram.none temperature.gpu temperature.gpu.tlimit temperature.memory
power.management power.draw power.draw.average|gpu.power.draw.average
power.draw.instant|gpu.power.draw.instant power.limit|gpu.power.requested_limit
enforced.power.limit|gpu.power.current_limit power.default_limit|gpu.power.default_limit
power.min_limit|gpu.power.min_limit power.max_limit|gpu.power.max_limit
module.power.draw.average module.power.draw.instant
module.power.limit|module.power.requested_limit
module.enforced.power.limit|module.power.current_limit module.power.default_limit
module.power.min_limit module.power.max_limit
power_smoothing.delayed_power_smoothing_supported power_smoothing.primary_power_floor
power_smoothing.secondary_power_floor power_smoothing.min_primary_floor_activation_offset
power_smoothing.min_primary_floor_activation_point power_smoothing.window_multiplier
power_smoothing.curr_profile.secondary_power_floor
power_smoothing.curr_profile.primary_floor_act_window_multiplier
power_smoothing.curr_profile.primary_floor_tar_window_multiplier
power_smoothing.curr_profile.primary_floor_act_offset
power_smoothing.admin_override.secondary_power_floor
power_smoothing.admin_override.primary_floor_act_window_multiplier
power_smoothing.admin_override.primary_floor_tar_window_multiplier
power_smoothing.admin_override.primary_floor_act_offset clocks.current.graphics|clocks.gr
clocks.current.sm|clocks.sm clocks.current.memory|clocks.mem
clocks.current.video|clocks.video clocks.applications.graphics|clocks.applications.gr
clocks.applications.memory|clocks.applications.mem
clocks.default_applications.graphics|clocks.default_applications.gr
clocks.default_applications.memory|clocks.default_applications.mem
clocks.max.graphics|clocks.max.gr clocks.max.sm|clocks.max.sm
clocks.max.memory|clocks.max.mem mig.mode.current mig.mode.pending gsp.mode.current
gsp.mode.default c2c.mode protected_memory.total protected_memory.used protected_memory.free
fabric.state fabric.status fabric.health.summary fabric.health.bandwidth
fabric.health.route_recovery_in_progress fabric.health.route_unhealthy
fabric.health.access_timeout_recovery fabric.health.incorrect_configuration
fabric.health.partition_assigned platform.chassis_serial_number platform.slot_number
platform.tray_index platform.host_id platform.peer_type platform.module_id
platform.gpu_fabric_guid hostname
"""


def _not_available(_snapshot: SmiSnapshot, _now: float) -> None:
    return None


def _index(fields: Sequence[_Field]) -> dict[str, _Field]:
    return {name: field for field in fields for name in (field.name, *field.aliases)}


# Ours, then every other nvidia-smi field: valid to ask for, and always N/A.
_GPU_FIELDS = (
    *_OURS,
    *(
        _Field(names[0], "", "", _not_available, tuple(names[1:]))
        for names in (entry.split("|") for entry in _NVIDIA_FIELDS.split())
        if names[0] not in {field.name for field in _OURS}
    ),
)
_GPU_INDEX = _index(_GPU_FIELDS)

_APP_FIELDS = (
    _Field("timestamp", "", "When the reading was taken.", _timestamp),
    _Field("gpu_name", "", "The card's name, or its PCI ids.", lambda s, _n: s.name),
    _Field("gpu_bus_id", "", "The card's address behind the dock.", lambda s, _n: s.bus_id),
    _Field("gpu_serial", "", "", _not_available),
    _Field("gpu_uuid", "", "", _not_available),
    _Field("pid", "", "The process that owns the device.", lambda s, _n: str(s.source.pid)),
    _Field(
        "process_name",
        "",
        "That process's command line, on one line and without commas.",
        lambda s, _n: " ".join(s.source.cmdline.replace(",", " ").split()),
        ("name",),
    ),
    _Field(
        "used_gpu_memory",
        "MiB",
        "Memory that process has mapped, in use or kept for reuse.",
        lambda s, _n: _number(_mib(s, s.memory_used_bytes)),
        ("used_memory",),
    ),
)
_APP_INDEX = _index(_APP_FIELDS)


@dataclass(frozen=True, slots=True)
class _Query:
    fields: tuple[_Field, ...]
    header: bool
    units: bool

    def head(self) -> str:
        names = (f"{f.name} [{f.unit}]" if f.unit else f.name for f in self.fields)
        return ", ".join(names) + "\n"

    def row(self, snapshot: SmiSnapshot, now: float) -> str:
        cells: list[str] = []
        for field in self.fields:
            value = field.value(snapshot, now)
            if value is None:
                cells.append(_NA)
            else:
                cells.append(f"{value} {field.unit}" if self.units and field.unit else value)
        return ", ".join(cells) + "\n"


def _parse_query(names: str, form: str, index: dict[str, _Field]) -> _Query:
    fields: list[_Field] = []
    for name in (part.strip() for part in names.split(",")):
        if name not in index:
            _usage(f'Field "{name}" is not a valid field to query.\n')
        fields.append(index[name])
    modifiers = [part.strip() for part in form.split(",")]
    if modifiers[0] != "csv" or not set(modifiers[1:]) <= {"noheader", "nounits"}:
        _usage("Format modifier is not recognized.")
    return _Query(tuple(fields), "noheader" not in modifiers, "nounits" not in modifiers)


def _field_help(title: str, fields: Sequence[_Field]) -> str:
    lines = [title, ""]
    for field in fields:
        if not field.describe:
            continue
        names = " or ".join(f'"{name}"' for name in (field.name, *field.aliases))
        lines.extend([names, field.describe, ""])
    lines.append(
        f"Every other field nvidia-smi accepts is accepted here and prints {_NA}, because "
        "this device has no such reading. The card's serial number and UUID are never printed."
    )
    return "\n".join(lines) + "\n"


def read_snapshot(timeout: float) -> SmiSnapshot | None:
    """Read the first dock: directly when it is free, else through the process that owns it.

    Returns None when no dock is attached. Raises ``SmiError`` when one is there and
    nothing could be read from it.
    """
    from chestnut_pci import usb  # noqa: PLC0415 - loads libusb
    from chestnut_runtime import _cli  # noqa: PLC0415 - a large module

    try:
        devices = usb.discover_usb_devices()
    except (ChestnutError, OSError) as error:
        message = f"Could not look for a dock: {error}\n"
        raise SmiError(message, code=_EXIT_UNREADABLE) from error
    if not devices:
        return None
    try:
        reading = _cli.take_reading(devices, owner_timeout=timeout)
    except _cli.UnreadableError as failure:
        # The compute path refused the card untouched. The RTX 4090 is read another way.
        refused = None if failure.__cause__ is None else unsupported_card_in(failure.__cause__)
        if refused is not None and is_telemetry_card(refused.identity):
            raise NvidiaCardFound(devices[0]) from None
        fix = failure.result.remediation
        message = f"{failure.result.summary}\n" + ("" if fix is None else f"{fix}\n")
        raise SmiError(message, code=_EXIT_UNREADABLE) from failure
    if isinstance(reading, SmiSnapshot):
        return reading
    me = SnapshotSource(pid=os.getpid(), started_at=time.time(), cmdline=" ".join(sys.argv))
    return snapshot_from_telemetry(reading, source=me, taken_at=time.time())


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chestnut-smi",
        description=(
            "Show the Chestnut dock and its card the way nvidia-smi shows a GPU, whether the "
            "device is free or a job is using it."
        ),
    )
    parser.add_argument("-L", "--list-gpus", action="store_true", help="list the card and exit")
    parser.add_argument("-i", "--id", help="the card to show; there is only 0")
    parser.add_argument("-f", "--filename", help="write the output to this file")
    parser.add_argument(
        "-l",
        "--loop",
        type=float,
        nargs="?",
        const=_DEFAULT_LOOP_SECONDS,
        metavar="SEC",
        help="repeat every SEC seconds (5 when SEC is left out)",
    )
    parser.add_argument(
        "-lms", "--loop-ms", type=float, metavar="MS", help="repeat every MS milliseconds"
    )
    parser.add_argument("--query-gpu", metavar="FIELDS", help="fields to print, comma separated")
    parser.add_argument(
        "--query-compute-apps", metavar="FIELDS", help="fields of the process that owns the device"
    )
    parser.add_argument(
        "--format",
        metavar="csv[,noheader][,nounits]",
        help="how to print a query (default csv)",
    )
    parser.add_argument("--help-query-gpu", action="store_true", help="describe --query-gpu fields")
    parser.add_argument(
        "--help-query-compute-apps",
        action="store_true",
        help="describe --query-compute-apps fields",
    )
    parser.add_argument("--version", action="store_true", help="print the version and exit")
    parser.add_argument(
        "--timeout",
        type=float,
        default=_DEFAULT_TIMEOUT_SECONDS,
        metavar="SEC",
        help="how long to wait for a job that holds the device to answer (default 2)",
    )
    for flags in (("-q", "--query"), ("-x", "--xml-format")):
        parser.add_argument(*flags, action="append_const", const=flags[1], dest="unsupported")
    return parser


def _usage(message: str) -> NoReturn:
    line = f"{message}\n"
    raise SmiError(line, code=_EXIT_USAGE)


def _no_device() -> NoReturn:
    message = "No devices were found\n"
    raise SmiError(message, code=_EXIT_NO_DEVICE)


def _unknown_option(option: str) -> NoReturn:
    message = f"ERROR: Option {option} is not recognized. Please run 'chestnut-smi -h'.\n\n"
    raise SmiError(message, code=_EXIT_UNKNOWN_OPTION)


def _period(args: argparse.Namespace) -> float | None:
    """Return the seconds between readings, or None to read once."""
    if args.loop is None and args.loop_ms is None:
        return None
    period = float(args.loop if args.loop is not None else args.loop_ms / 1000.0)
    if period <= 0:
        _usage(
            "Provided [-l(ms) | --loop(-ms)=] value is incorrect. "
            "Loop frequency must be greater than 0.\n"
        )
    return period


def _not_fresh(snapshot: SmiSnapshot, timeout: float) -> str | None:
    """Say why this is not a reading the owner just took, or None when it is one."""
    if snapshot.error is not None:
        return f"{_could_not_read(snapshot)}\n"
    if snapshot.unanswered:
        pid = snapshot.source.pid
        return f"Process {pid} holds the device and did not answer within {timeout:g} s.\n"
    return None


_Printer = Callable[[SmiSnapshot, float, bool], str]


def _printer(args: argparse.Namespace) -> _Printer:
    """Check the request and return what turns a reading into output."""
    query = args.query_gpu or args.query_compute_apps
    if args.unsupported:
        _usage(f"{args.unsupported[0]} is not supported by chestnut-smi.")
    if args.format and not query:
        _unknown_option(f"--format={args.format}")
    if args.id not in (None, "0"):
        _no_device()
    if query:
        index = _GPU_INDEX if args.query_gpu else _APP_INDEX
        parsed = _parse_query(query, args.format or "csv", index)
        apps = not args.query_gpu

        def rows(snapshot: SmiSnapshot, now: float, first: bool) -> str:  # noqa: FBT001
            if apps:
                # Which process holds the device is known whether or not it answered.
                row = parsed.row(snapshot, now) if snapshot.shared else ""
            else:
                # An old or missing reading must not pass for a current one in a script.
                stale = _not_fresh(snapshot, args.timeout) is not None
                row = "" if stale else parsed.row(snapshot, now)
            return (parsed.head() if first and parsed.header else "") + row

        return rows
    if args.list_gpus:
        return lambda snapshot, _now, _first: render_list(snapshot)
    return lambda snapshot, now, _first: render_table(snapshot, now=now)


@dataclass(frozen=True, slots=True)
class _Output:
    """Where a report goes: the printer, the output, standard error, the clock and the wait."""

    render: _Printer
    write: Callable[[str], object]
    err: Callable[[str], object]
    sleep: Callable[[float], None]
    now: Callable[[], float]


class _FirmwareStatus:
    """The one status line while the NVIDIA card's firmware starts, on standard error.

    On a terminal it is rewritten in place and ends with how the start went. Anywhere else it
    is one plain line, so a log or a script gets no control characters. A bound is shown only
    where one holds: a boot attempt gives up after its deadline, the wait for power after 3 s.
    Loading the firmware (a download on first use) and setting up the page show their time.
    """

    def __init__(
        self, name: str, *, err: Callable[[str], object], live: bool, now: Callable[[], float]
    ) -> None:
        self.name, self.err, self.live, self.now = name, err, live, now
        self.began = self.attempt_began = now()
        self.attempt = 0

    def _since(self, began: float) -> str:
        return f"{self.now() - began:.0f} s"

    def _show(self, text: str) -> None:
        self.err(f"{_CLEAR_LINE}{self.name}: {text}")

    def begin(self) -> None:
        self.began = self.now()
        if self.live:
            self._show(f"starting firmware ({self._since(self.began)})")
        else:
            self.err(
                f"{self.name}: starting firmware (about 7 s; a boot attempt gives up after "
                f"{DEFAULT_DEADLINE_S:.0f} s, and a failed one is tried once more)\n"
            )

    def progress(self, progress: "NvBootProgress | NvStartStep") -> None:
        if not self.live:
            return
        if isinstance(progress, NvBootProgress):
            if progress.attempt != self.attempt:
                self.attempt, self.attempt_began = progress.attempt, self.now()
            shown = (
                f"{progress.text}, {self._since(self.attempt_began)} of up to "
                f"{DEFAULT_DEADLINE_S:.0f} s"
            )
        elif progress is NvStartStep.WAITING_FOR_POWER:
            shown = f"{progress}, up to {FIRST_WRITE_WAIT_S:.0f} s"
        else:
            shown = f"{progress}, {self._since(self.began)}"
        self._show(f"starting firmware ({shown})")

    def end(self, *, started: bool) -> None:
        if self.live:
            outcome = "firmware running" if started else "firmware did not start"
            self._show(f"{outcome} after {self._since(self.began)}\n")


def _report_nvidia(
    args: argparse.Namespace, card: NvidiaCard, output: _Output, *, live: bool, terminal: bool
) -> int:
    """Hold the RTX 4090 for the whole report; leaving resets it, whatever the way out."""
    try:
        opened = card.__enter__()
    except (ChestnutError, OSError) as error:
        message = f"{error}\n"
        raise SmiError(message, code=_EXIT_UNREADABLE) from error
    try:
        return _nvidia_readings(args, opened, output, live=live, terminal=terminal)
    finally:
        try:
            card.__exit__(None, None, None)
        except (ChestnutError, OSError) as error:
            happened = "was interrupted" if isinstance(error, NvCloseInterruptedError) else "failed"
            message = f"Putting the card back {happened}: {error}\n"
            raise SmiError(message, code=_EXIT_UNREADABLE) from error


def _nvidia_readings(
    args: argparse.Namespace, card: NvidiaCard, output: _Output, *, live: bool, terminal: bool
) -> int:
    period = _period(args)
    write, now = output.write, output.now
    source = SnapshotSource(pid=os.getpid(), started_at=time.time(), cmdline=" ".join(sys.argv))
    dock = card.dock
    starting = nvidia_snapshot(
        dock, None, source=source, taken_at=now(), why=nvidia_firmware_starting()
    )
    table = not (args.query_gpu or args.query_compute_apps or args.list_gpus)
    first = True
    if not (table or args.query_gpu):
        # The list and the process query need the card, not its readings.
        write(output.render(starting, now(), first))
        return 0
    if table and terminal and args.filename is None:
        # Someone is watching: the card at once, the readings when the firmware runs. A file
        # or a pipe gets only the result.
        write(output.render(starting, now(), first))

    def failed(summary: str, *, power_cycle: bool = False) -> int:
        power_cycle = power_cycle or card.needs_power_cycle
        why = nvidia_firmware_failed(summary, power_cycle=power_cycle)
        if table:
            snapshot = nvidia_snapshot(dock, None, source=source, taken_at=now(), why=why)
            write(output.render(snapshot, now(), first))
        else:
            output.err(f"{summary}\n")  # a script gets no row of N/A, and the reason
        return _EXIT_UNREADABLE

    status = _FirmwareStatus(starting.name or "NVIDIA card", err=output.err, live=live, now=now)
    status.begin()
    try:
        card.start(status.progress)
    except ChestnutError as error:
        status.end(started=False)
        return failed(
            f"The card's firmware did not start: {error}",
            power_cycle=isinstance(error, NvDockUnresponsiveError),
        )
    except BaseException:
        status.end(started=False)  # Ctrl-C: the line still ends before the card is reset
        raise
    status.end(started=True)
    due = now()
    while True:
        try:
            gpu = card.sample()
        except NvTelemetryError as error:
            return failed(f"The card's telemetry stopped: {error}")
        snapshot = nvidia_snapshot(dock, gpu, source=source, taken_at=now())
        write(output.render(snapshot, now(), first))
        if period is None:
            return 0
        first = False
        current = now()
        due = max(due + period, current)
        output.sleep(due - current)


def _report(  # noqa: PLR0913
    args: argparse.Namespace,
    render: _Printer,
    *,
    read: Callable[[float], SmiSnapshot | None],
    write: Callable[[str], object],
    err: Callable[[str], object],
    sleep: Callable[[float], None],
    now: Callable[[], float],
    nvidia: Callable[["UsbDeviceInfo"], NvidiaCard],
    live: bool,
    terminal: bool,
) -> int:
    """Read and print once, or every ``--loop`` seconds until interrupted."""
    period = _period(args)
    first = True
    due = now()
    while True:
        try:
            snapshot = read(args.timeout)
        except NvidiaCardFound as found:
            output = _Output(render=render, write=write, err=err, sleep=sleep, now=now)
            return _report_nvidia(args, nvidia(found.device), output, live=live, terminal=terminal)
        if snapshot is None:
            _no_device()
        write(render(snapshot, now(), first))
        trouble = _not_fresh(snapshot, args.timeout)
        if trouble is not None:
            err(trouble)
        if period is None:
            return 0 if trouble is None else _EXIT_UNREADABLE
        first = False
        # Readings start one period apart, as nvidia-smi's do, however long each takes.
        current = now()
        due = max(due + period, current)
        sleep(due - current)


def run(  # noqa: PLR0913
    argv: Sequence[str],
    *,
    read: Callable[[float], SmiSnapshot | None],
    out: Callable[[str], object],
    err: Callable[[str], object],
    sleep: Callable[[float], None],
    now: Callable[[], float],
    nvidia: Callable[["UsbDeviceInfo"], NvidiaCard] = _open_nvidia_card,
    live: bool = False,
    terminal: bool = False,
) -> int:
    """Run ``chestnut-smi`` with these arguments; return its exit code.

    ``nvidia`` holds an RTX 4090 when ``read`` finds one. ``live`` says standard error is a
    terminal, where the firmware's status line is rewritten in place; ``terminal`` says
    standard output is one, where the table is shown at once while the firmware starts.
    """
    args, unknown = _parser().parse_known_args(argv)
    if args.version:
        out(f"CHESTNUT-SMI version  : {__version__}\n")
        return 0
    if args.help_query_gpu:
        out(_field_help("Fields for --query-gpu:", _OURS))
        return 0
    if args.help_query_compute_apps:
        out(_field_help("Fields for --query-compute-apps:", _APP_FIELDS))
        return 0
    try:
        if unknown:
            _unknown_option(unknown[0])
        render = _printer(args)
        with contextlib.ExitStack() as files:
            write = out
            if args.filename is not None:
                # Line buffered, so a looping report can be followed while it is written.
                write = files.enter_context(Path(args.filename).open("w", buffering=1)).write
            return _report(
                args,
                render,
                read=read,
                write=write,
                err=err,
                sleep=sleep,
                now=now,
                nvidia=nvidia,
                live=live,
                terminal=terminal,
            )
    except SmiError as error:
        # nvidia-smi prints its own complaints on standard output, where a script that
        # captures its output sees them. What only chestnut-smi can say goes to standard error.
        (err if error.code == _EXIT_UNREADABLE else out)(str(error))
        return error.code
    except KeyboardInterrupt:
        return 0


def _print(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> int:
    return run(
        sys.argv[1:] if argv is None else argv,
        read=read_snapshot,
        out=_print,
        err=sys.stderr.write,
        sleep=time.sleep,
        now=time.time,
        live=sys.stderr.isatty(),
        terminal=sys.stdout.isatty(),
    )


__all__ = [
    "NvidiaCard",
    "NvidiaCardFound",
    "SmiError",
    "main",
    "read_snapshot",
    "render_list",
    "render_table",
    "run",
]
