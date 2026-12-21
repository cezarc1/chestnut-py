"""One telemetry reading as ``chestnut-smi`` prints it, and how a viewer gets one from a job.

Only the process that opened the device can read it. A viewer that finds the device held
touches a request file beside the lock file; the owner answers by writing a snapshot there.
"""

import contextlib
import json
import math
import os
import stat
import tempfile
import time
import typing
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Self

from chestnut_runtime.device_lock import DeviceLockMetadata, read_lock_owner
from chestnut_runtime.gpu_telemetry import (
    DeviceTelemetry,
    FindingSeverity,
    GpuTelemetry,
    TelemetryFinding,
    TelemetryFindingCode,
    _slot_summary,
    assess_dock_telemetry,
    assess_telemetry,
)
from chestnut_runtime.nv_card_names import nv_card_name
from chestnut_runtime.supported_card import NVIDIA_VENDOR_ID

if TYPE_CHECKING:
    from chestnut_pci import PciIdentity
    from chestnut_pci.telemetry import ChestnutDockTelemetry

_FORMAT_VERSION = 1
_FILE_MODE = 0o600
# Ten times the largest answer this writes; more than that is not an answer.
_MAX_ANSWER_BYTES = 1 << 20
# Never through a link: the lock directory may be one that other users can write to.
_NO_FOLLOW = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_POLL_SECONDS = 0.02
# (vendor, device, revision) of cards whose retail name was checked on the device.
_CARD_NAMES = {(0x1002, 0x7590, 0xC7): "AMD Radeon RX 9060"}
_MIB_SHIFT = 20


@dataclass(frozen=True, slots=True)
class SnapshotSource:
    """The process that read the device, as its lock file describes it."""

    pid: int
    started_at: float
    cmdline: str

    @classmethod
    def from_lock(cls, metadata: DeviceLockMetadata) -> Self:
        return cls(pid=metadata.pid, started_at=metadata.started_at, cmdline=metadata.cmdline)


@dataclass(frozen=True, slots=True)
class SmiSnapshot:
    """What one read of the device found. A reading the card did not give is None."""

    taken_at: float
    source: SnapshotSource
    # The request this answers, as that request file's modification time. None when the
    # process printing the snapshot read the device itself.
    request_ns: int | None = None
    # Why the owner could not read the device when asked.
    error: str | None = None
    # Set by the viewer: the owner did not answer in time, and this is what there was.
    unanswered: bool = False
    name: str | None = None
    bus_id: str | None = None
    fan_percent: int | None = None
    fan_rpm: int | None = None
    temperature_c: float | None = None
    hotspot_temperature_c: float | None = None
    memory_temperature_c: float | None = None
    power_w: float | None = None
    power_limit_w: float | None = None
    utilization_percent: int | None = None
    memory_utilization_percent: int | None = None
    clock_mhz: int | None = None
    memory_clock_mhz: int | None = None
    # 0 is the fastest; only an NVIDIA card reports one.
    performance_state: int | None = None
    memory_total_bytes: int = 0
    memory_used_bytes: int = 0
    link_gen_current: int | None = None
    link_gen_max: int | None = None
    link_width_current: int | None = None
    link_width_max: int | None = None
    usb_speed: str | None = None
    dock_firmware: str | None = None
    slot_state: str | None = None
    slot: str | None = None
    link_errors: bool | None = None
    findings: tuple[TelemetryFinding, ...] = ()
    summary: str = ""
    # ``DeviceTelemetry.to_dict()`` as the reader produced it, for ``--json`` output.
    readings: Mapping[str, object] | None = None

    @property
    def shared(self) -> bool:
        """True when another process read the device and handed this over."""
        return self.request_ns is not None

    @property
    def has_readings(self) -> bool:
        return self.readings is not None

    def age(self, now: float) -> float:
        """Seconds since this was read; never negative, whatever the two clocks say."""
        return max(0.0, now - self.taken_at)

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {name: getattr(self, name) for name in _PLAIN}
        payload["version"] = _FORMAT_VERSION
        payload["source"] = asdict(self.source)
        payload["findings"] = [finding.to_dict() for finding in self.findings]
        payload["readings"] = None if self.readings is None else dict(self.readings)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> Self:
        """Rebuild a snapshot another process wrote. Raises ValueError on anything off."""
        if payload.get("version") != _FORMAT_VERSION:
            raise ValueError(_bad("version", payload.get("version")))
        source = payload.get("source")
        findings = payload.get("findings")
        readings = payload.get("readings")
        if (
            not isinstance(source, dict)
            or not isinstance(findings, list)
            or not (readings is None or isinstance(readings, dict))
        ):
            raise ValueError(_bad("source, findings or readings", (source, findings, readings)))
        plain = {name: _checked(name, payload.get(name), kind) for name, kind in _PLAIN.items()}
        return cls(
            source=SnapshotSource(
                pid=_checked("source.pid", source.get("pid"), int),
                started_at=_checked("source.started_at", source.get("started_at"), float),
                cmdline=_checked("source.cmdline", source.get("cmdline"), str),
            ),
            findings=tuple(_finding(entry) for entry in findings),
            readings=readings,
            **plain,
        )


def _bad(name: str, value: object) -> str:
    return f"snapshot field {name} is not valid: {value!r}"


# The fields written as themselves, with the type each is checked against on the way back
# in. The others are written by hand above, or belong to the viewer alone (``unanswered``).
_PLAIN = {
    item.name: item.type
    for item in fields(SmiSnapshot)
    if item.name not in {"source", "findings", "readings", "unanswered"}
}


def _checked(name: str, value: object, kind: object):  # noqa: ANN202 - the kind is the type
    kinds = typing.cast("tuple[type, ...]", typing.get_args(kind) or (kind,))
    if value is None and type(None) in kinds:
        return None
    wanted = kinds[0]
    # bool is an int to isinstance, and JSON has one number type for int and float.
    is_bool = isinstance(value, bool)
    if wanted is float and isinstance(value, (int, float)) and not is_bool:
        if math.isfinite(value):
            return float(value)
    elif isinstance(value, wanted) and is_bool is (wanted is bool):
        return value
    raise ValueError(_bad(name, value))


def _finding(entry: object) -> TelemetryFinding:
    if not isinstance(entry, dict):
        raise ValueError(_bad("findings", entry))  # noqa: TRY004 - one error type for callers
    try:
        return TelemetryFinding(
            code=TelemetryFindingCode(entry.get("code")),
            severity=FindingSeverity(entry.get("severity")),
            summary=_checked("findings.summary", entry.get("summary"), str),
            remedy=_checked("findings.remedy", entry.get("remedy", ""), str),
        )
    except ValueError as error:
        raise ValueError(_bad("findings", entry)) from error


def _card_name(identity: "PciIdentity") -> str:
    """Name a card for the table: its retail name when known, else its PCI ids.

    An NVIDIA card is named by its device ID whatever its revision (``nv_card_names``).
    """
    if identity.vendor_id == NVIDIA_VENDOR_ID:
        return nv_card_name(identity.device_id)
    known = _CARD_NAMES.get((identity.vendor_id, identity.device_id, identity.revision_id))
    return known or f"PCI device {identity.vendor_id:04x}:{identity.device_id:04x}"


def snapshot_from_telemetry(
    telemetry: DeviceTelemetry,
    *,
    source: SnapshotSource,
    taken_at: float,
    request_ns: int | None = None,
) -> SmiSnapshot:
    dock = telemetry.dock
    fabric = dock.fabric
    card = fabric.hops[-1] if fabric.hops and not fabric.hops[-1].is_bridge else None
    link = fabric.slot_link
    gpu = telemetry.gpu
    firmware = None if dock.usb is None else dock.usb.firmware_version
    if firmware is None and dock.bridge is not None:
        firmware = dock.bridge.firmware_version
    return SmiSnapshot(
        taken_at=taken_at,
        source=source,
        request_ns=request_ns,
        name=None if card is None else _card_name(card.identity),
        bus_id=(
            None
            if card is None
            else f"{card.bdf.domain:08X}:{card.bdf.bus:02X}:{card.bdf.device:02X}"
            f".{card.bdf.function:X}"
        ),
        fan_percent=None if gpu is None else gpu.fan_percent,
        fan_rpm=None if gpu is None else gpu.fan_rpm,
        temperature_c=None if gpu is None else gpu.temperature_c,
        hotspot_temperature_c=None if gpu is None else gpu.hotspot_temperature_c,
        memory_temperature_c=None if gpu is None else gpu.memory_temperature_c,
        power_w=None if gpu is None else gpu.power_w,
        power_limit_w=None if gpu is None else gpu.power_limit_w,
        utilization_percent=None if gpu is None else gpu.utilization_percent,
        memory_utilization_percent=None if gpu is None else gpu.memory_utilization_percent,
        clock_mhz=None if gpu is None else gpu.clock_mhz,
        memory_clock_mhz=None if gpu is None else gpu.memory_clock_mhz,
        performance_state=None if gpu is None else gpu.performance_state,
        memory_total_bytes=telemetry.vram_total_bytes,
        memory_used_bytes=telemetry.vram_allocated_bytes + telemetry.vram_cached_bytes,
        link_gen_current=None if link is None else int(link.current_speed),
        link_gen_max=None if link is None else int(link.max_speed),
        link_width_current=None if link is None else link.current_width,
        link_width_max=None if link is None else link.max_width,
        usb_speed=None if dock.usb is None else dock.usb.usb_speed.label,
        dock_firmware=firmware,
        slot_state=fabric.slot_state.value,
        slot=_slot_summary(dock),
        link_errors=fabric.has_aer_errors,
        findings=assess_telemetry(telemetry),
        summary=telemetry.summary(),
        # Through JSON once, so the snapshot holds what a reader of the file would get.
        readings=json.loads(json.dumps(telemetry.to_dict())),
    )


def nvidia_firmware_starting() -> TelemetryFinding:
    """Say that the NVIDIA card's firmware is starting, which is why there are no readings."""
    return TelemetryFinding(
        code=TelemetryFindingCode.GPU_FIRMWARE_STARTING,
        severity=FindingSeverity.INFO,
        summary="The card's firmware is starting; its readings follow once it runs",
    )


def nvidia_firmware_failed(summary: str, *, power_cycle: bool = False) -> TelemetryFinding:
    """Say why the NVIDIA card gives no readings: its firmware did not start, or stopped."""
    remedy = (
        "Power-cycle the dock (switch its power off and on), then run chestnut-smi again."
        if power_cycle
        else "Run chestnut-smi again: the card was reset. If it fails again, power-cycle the dock."
    )
    return TelemetryFinding(
        code=TelemetryFindingCode.GPU_FIRMWARE_FAILED,
        severity=FindingSeverity.ERROR,
        summary=summary,
        remedy=remedy,
    )


def nvidia_snapshot(
    dock: "ChestnutDockTelemetry",
    gpu: GpuTelemetry | None,
    *,
    source: SnapshotSource,
    taken_at: float,
    why: TelemetryFinding | None = None,
) -> SmiSnapshot:
    """Return the RTX 4090 as ``chestnut-smi`` shows it: the dock, the card, its readings.

    Without readings, ``why`` says why (the firmware is starting, or did not start) after the
    dock's own findings. Memory is shown only when the firmware wrote both its total and free.
    """
    page = None if gpu is None else gpu.nvidia
    total_bytes = used_bytes = 0
    if page is not None and page.memory_total_mib is not None and page.memory_free_mib is not None:
        total_bytes = page.memory_total_mib << _MIB_SHIFT
        used_bytes = (page.memory_total_mib - page.memory_free_mib) << _MIB_SHIFT
    telemetry = DeviceTelemetry(
        dock=dock,
        gpu=gpu,
        vram_total_bytes=total_bytes,
        vram_allocated_bytes=used_bytes,
        vram_cached_bytes=0,
        gpu_unavailable_reason=(
            None if gpu is not None else (why.summary if why is not None else "no reading")
        ),
    )
    snapshot = snapshot_from_telemetry(telemetry, source=source, taken_at=taken_at)
    if why is None:
        return snapshot
    return replace(snapshot, findings=(*assess_dock_telemetry(dock), why))


def telemetry_request_path(lock_path: Path) -> Path:
    return lock_path.with_name(f"{lock_path.stem}.telemetry-request")


def telemetry_answer_path(lock_path: Path) -> Path:
    return lock_path.with_name(f"{lock_path.stem}.telemetry.json")


def touch_request(lock_path: Path) -> int:
    """Ask the owner for a reading; return the request's modification time."""
    fd = os.open(
        telemetry_request_path(lock_path), os.O_CREAT | os.O_WRONLY | _NO_FOLLOW, _FILE_MODE
    )
    try:
        os.utime(fd)
        return os.fstat(fd).st_mtime_ns
    finally:
        os.close(fd)


def pending_request(lock_path: Path) -> int | None:
    try:
        return telemetry_request_path(lock_path).lstat().st_mtime_ns
    except FileNotFoundError:
        return None


def write_answer(lock_path: Path, snapshot: SmiSnapshot) -> None:
    """Replace the answer file in one step, so a viewer never reads half of one."""
    answer = telemetry_answer_path(lock_path)
    fd, temporary = tempfile.mkstemp(dir=answer.parent, prefix=f".{answer.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(snapshot.to_dict()))
        Path(temporary).replace(answer)
    except BaseException:
        with contextlib.suppress(OSError):
            Path(temporary).unlink()
        raise


def read_answer(lock_path: Path) -> SmiSnapshot | None:
    """Return the answer file's snapshot, or None when it is missing or not a snapshot.

    Whatever is at that path is read as data and never trusted to be well formed: not
    waited on if it is a pipe, not followed if it is a link, not read past a megabyte.
    """
    try:
        fd = os.open(telemetry_answer_path(lock_path), os.O_RDONLY | os.O_NONBLOCK | _NO_FOLLOW)
        with os.fdopen(fd, "rb") as file:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return None
            content = file.read(_MAX_ANSWER_BYTES + 1)
    except OSError:
        return None
    if len(content) > _MAX_ANSWER_BYTES:
        return None
    try:
        payload: object = json.loads(content)
        return SmiSnapshot.from_dict(payload) if isinstance(payload, dict) else None
    except (ValueError, OverflowError, RecursionError):
        return None


def remove_telemetry_files(lock_path: Path) -> None:
    for path in (telemetry_request_path(lock_path), telemetry_answer_path(lock_path)):
        with contextlib.suppress(FileNotFoundError):
            path.unlink()


def ask_owner(
    lock_path: Path,
    *,
    timeout: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> SmiSnapshot | None:
    """Ask the process holding ``lock_path`` for a reading and wait up to ``timeout`` for it.

    Returns None when nobody holds the device, or its owner left while this waited: the
    caller can then read the device itself. Otherwise returns the owner's answer; or, with
    ``unanswered`` set, its last answer, or a snapshot without readings if it never gave one.
    An answer counts only when it names the process and start time in the lock file, so a
    file a crashed job left behind is never shown as the current owner's.
    """
    owner = read_lock_owner(lock_path)
    if owner is None:
        return None
    source = SnapshotSource.from_lock(owner)
    request_ns = touch_request(lock_path)
    deadline = clock() + timeout
    last: SmiSnapshot | None = None
    while True:
        answer = read_answer(lock_path)
        if answer is not None and answer.request_ns is not None and answer.source == source:
            if answer.request_ns >= request_ns:
                return answer
            last = answer
        if clock() >= deadline:
            break
        sleep(_POLL_SECONDS)
        if read_lock_owner(lock_path) != owner:
            return None
    if last is not None:
        return replace(last, unanswered=True)
    return SmiSnapshot(taken_at=time.time(), source=source, request_ns=request_ns, unanswered=True)


__all__ = [
    "SmiSnapshot",
    "SnapshotSource",
    "ask_owner",
    "nvidia_firmware_failed",
    "nvidia_firmware_starting",
    "nvidia_snapshot",
    "pending_request",
    "read_answer",
    "remove_telemetry_files",
    "snapshot_from_telemetry",
    "telemetry_answer_path",
    "telemetry_request_path",
    "touch_request",
    "write_answer",
]
