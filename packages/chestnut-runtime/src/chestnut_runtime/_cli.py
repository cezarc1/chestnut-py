import argparse
import contextlib
import hashlib
import json
import math
import os
import struct
import sys
import time
from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import entry_points
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from chestnut_pci.debug_uart import (
    DEBUG_UART_BAUD_RATE,
    DebugUartError,
    discover_debug_uarts,
    read_debug_uart_snapshot,
)
from chestnut_pci.errors import ChestnutError
from chestnut_pci.telemetry import SlotState, read_chestnut_dock_telemetry
from chestnut_pci.usb import LibUsbError, UsbLinkSpeed, discover_usb_devices
from chestnut_pci.usb_session import CARD_SEATED_ADVICE, PcieLinkError, open_usb_session
from chestnut_runtime._version import __version__
from chestnut_runtime.amd_compiler import CompileError, HsacoError, compile_hip, load_hsaco
from chestnut_runtime.amd_custom import AmdCustomLaunchSpec
from chestnut_runtime.amd_discovery import AmdHwId
from chestnut_runtime.amd_firmware import (
    GFX1200_BOOT_FIRMWARE_CATALOG,
    GFX1200_FIRMWARE_CATALOG,
    FirmwareError,
    default_firmware_cache_dir,
    load_cached_firmware_bytes,
)
from chestnut_runtime.amd_recovery import (
    CHESTNUT_SCRATCH5_MAGIC,
    DeviceRecoveryError,
    recover_device,
)
from chestnut_runtime.device_lock import (
    DeviceBusyError,
    DeviceLock,
    DeviceLockStatus,
    LockState,
    inspect_device_lock,
)
from chestnut_runtime.gpu_telemetry import (
    DeviceTelemetry,
    FindingSeverity,
    TelemetryFinding,
    TelemetryFindingCode,
    assess_dock_telemetry,
    assess_telemetry,
    assess_usb_link,
    reading_text,
)
from chestnut_runtime.memory_context import MemoryContext
from chestnut_runtime.smi_snapshot import SmiSnapshot, ask_owner
from chestnut_runtime.supported_card import (
    UNSUPPORTED_CARD_ADVICE,
    is_supported_vendor,
    unsupported_card_in,
    unsupported_card_text,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import TextIO

    from chestnut_pci.pci import PciLinkHealth
    from chestnut_pci.telemetry import ChestnutDockTelemetry
    from chestnut_pci.usb import UsbDeviceInfo
    from chestnut_runtime.amd_compiler import AmdKernelImage
    from chestnut_runtime.amd_firmware import BootFirmwareCatalogEntry, FirmwareCatalogEntry


class CheckStatus(StrEnum):
    OK = "ok"
    WARN = "warn"
    FAIL = "fail"


class SmokeStatus(StrEnum):
    OK = "ok"
    FAIL = "fail"


_MIN_PYTHON = (3, 11)
_MAX_PYTHON_EXCLUSIVE = (3, 14)
_DEFAULT_SMOKE_TIMEOUT_SECONDS = "60.0"

_PROBE_ARCH = "gfx1200"
_PROBE_LOCAL_THREADS = 32
_PROBE_BUFFER_BYTES = 4096
_PROBE_BUFFER_WORDS = _PROBE_BUFFER_BYTES // 4
_PROBE_SEED_BASE = 0xA5A5_0000
_PROBE_KERNEL_SOURCE = (
    'extern "C" __attribute__((global, amdgpu_flat_work_group_size(32, 32))) void probe('
    "unsigned int* __restrict__ buf) { "
    "unsigned int tid = __builtin_amdgcn_workitem_id_x(); "
    "buf[tid] = buf[tid] ^ (0x43485354u + tid); }"
)

_KNOWN_IP_NAMES: dict[int, str] = {
    hw_id: hw_id.name
    for hw_id in (
        AmdHwId.GC,
        AmdHwId.MMHUB,
        AmdHwId.MP0,
        AmdHwId.MP1,
        AmdHwId.SDMA0,
        AmdHwId.NBIF,
    )
}

_LIBUSB_REMEDIATION = "Install libusb with `brew install libusb`."
_USB_UNPLUGGED_REMEDIATION = (
    "Connect the Chestnut eGPU dock (0x3801:0x0001) and verify dock and GPU ATX power."
)
_COMGR_REMEDIATION = (
    "Install AMD COMGR with gfx1200 device bitcode (e.g. Homebrew or ROCm) and set "
    "`ROCM_PATH=/path/to/rocm` if installed in a nonstandard prefix."
)
_FIRMWARE_CORRUPT_REMEDIATION = (
    "Run `chestnut-doctor --fetch-firmware` or remove the corrupted file in "
    "~/.cache/chestnut/firmware."
)
_UART_REMEDIATION = (
    "Connect the Chestnut FT230X debug UART USB cable and verify `/dev/cu.usbserial-*` exists."
)
_DEVICE_OPEN_ERRORS = (ChestnutError, RuntimeError, OSError, ValueError)
_BUSY_DEVICE_REMEDIATION = "Wait for or stop the owning process before opening the Chestnut eGPU."
_SILENT_OWNER_REMEDIATION = (
    "The owning process answers between its GPU calls: retry, and if it never answers it may "
    "be stuck in one long wait or run a chestnut-runtime from before telemetry was shared."
)
_OWNER_CANNOT_READ_REMEDIATION = (
    "The owning process is in a step that telemetry must not interrupt; retry in a moment."
)
_DEFAULT_OWNER_TIMEOUT_SECONDS = 2.0
_NO_CARD_REMEDIATION = (
    f"{CARD_SEATED_ADVICE} If the card is there, retry with `chestnut-doctor --recover`."
)
_CLOSE_FAILED_REMEDIATION = (
    "The readings were taken, but the device did not shut down cleanly; run "
    "`chestnut-doctor --recover` before using it again."
)
_READ_FAILED_REMEDIATION = (
    "Run it again. If the reading keeps failing, run `chestnut-doctor --recover` before "
    "using the device."
)
_GIB = 1 << 30
_RUNTIME_SMOKE_BASE_SUMMARY = (
    "4 KiB VRAM round trip and Wave32 HIP probe kernel matched expected output"
)
_RUNTIME_QUICKSTART_SNIPPET = (
    "Quickstart:\n"
    "  from chestnut_runtime import MemoryContext\n"
    "  with MemoryContext.open() as ctx:\n"
    "      va = ctx.allocate(4096)\n"
    "      ctx.free(va)\n"
)


@dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    status: CheckStatus
    summary: str
    remediation: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "name": self.name,
            "status": str(self.status),
            "summary": self.summary,
            "remediation": self.remediation,
        }


@dataclass(frozen=True, slots=True)
class TelemetryResult:
    """What the dock and the card reported, and what that means for the user."""

    status: CheckStatus
    summary: str
    readings: DeviceTelemetry | None = None
    findings: tuple[TelemetryFinding, ...] = ()
    # `--smoke --telemetry` clears the latched link-error flags before the workload, so
    # `findings` then covers the run alone and these are the flags that were set before it.
    link_errors_cleared: bool = False
    link_errors_before_clear: tuple[TelemetryFinding, ...] = ()
    remediation: str | None = None
    # Set when another process holds the device and was asked for its reading; ``readings``
    # is then None, because only that process has the device to read.
    shared: SmiSnapshot | None = None

    def to_dict(self) -> dict[str, object]:
        shared = self.shared
        readings = None if self.readings is None else self.readings.to_dict()
        return {
            "ok": self.status is not CheckStatus.FAIL,
            "status": str(self.status),
            "summary": self.summary,
            "readings": readings if shared is None or shared.readings is None else shared.readings,
            "source": None
            if shared is None
            else {
                "pid": shared.source.pid,
                "cmdline": shared.source.cmdline,
                "taken_at": shared.taken_at,
                "answered": not shared.unanswered,
            },
            "findings": [finding.to_dict() for finding in self.findings],
            "link_errors_cleared": self.link_errors_cleared,
            "link_errors_before_clear": [
                finding.to_dict() for finding in self.link_errors_before_clear
            ],
            "remediation": self.remediation,
        }


@dataclass(frozen=True, slots=True)
class SmokeResult:
    status: SmokeStatus
    summary: str
    arch: str | None = None
    vram_bytes: int | None = None
    ip_versions: tuple[tuple[str, str], ...] = ()
    clock_megahertz: tuple[tuple[str, int], ...] = ()
    remediation: str | None = None
    # Read after the workload. None when the run failed before the reading was taken.
    telemetry: TelemetryResult | None = None
    # Kept here as well because a failed run has no telemetry to carry them, and once
    # cleared the card no longer holds them.
    link_errors_cleared: bool = False
    link_errors_before_clear: tuple[TelemetryFinding, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.status is SmokeStatus.OK,
            "status": str(self.status),
            "summary": self.summary,
            "arch": self.arch,
            "vram_bytes": self.vram_bytes,
            "ip_versions": dict(self.ip_versions),
            "clock_megahertz": dict(self.clock_megahertz),
            "remediation": self.remediation,
            "telemetry_summary": None if self.telemetry is None else self.telemetry.summary,
        }


@dataclass(frozen=True, slots=True)
class RecoveryCheckResult:
    status: SmokeStatus
    summary: str
    recovered: bool = False
    boot_state_before: str | None = None
    boot_state_after: str | None = None
    actions: tuple[str, ...] = ()
    cleared_root_indices: tuple[int, ...] = ()
    saved_scratch_reg5: int | None = None
    remediation: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.status is SmokeStatus.OK,
            "status": str(self.status),
            "summary": self.summary,
            "recovered": self.recovered,
            "boot_state_before": self.boot_state_before,
            "boot_state_after": self.boot_state_after,
            "actions": list(self.actions),
            "cleared_root_indices": list(self.cleared_root_indices),
            "saved_scratch_reg5": self.saved_scratch_reg5,
            "remediation": self.remediation,
        }


@dataclass(frozen=True, slots=True)
class UartCheckResult:
    status: SmokeStatus
    summary: str
    port: str | None = None
    snapshot: str = ""
    remediation: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.status is SmokeStatus.OK,
            "status": str(self.status),
            "summary": self.summary,
            "port": self.port,
            "snapshot": self.snapshot,
            "remediation": self.remediation,
        }


@dataclass(frozen=True, slots=True)
class DoctorReport:
    ok: bool
    checks: tuple[CheckResult, ...]
    smoke: SmokeResult | None = None
    recovery: RecoveryCheckResult | None = None
    uart: UartCheckResult | None = None
    telemetry: TelemetryResult | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "checks": [check.to_dict() for check in self.checks],
            "smoke": None if self.smoke is None else self.smoke.to_dict(),
            "recovery": None if self.recovery is None else self.recovery.to_dict(),
            "uart": None if self.uart is None else self.uart.to_dict(),
            "telemetry": None if self.telemetry is None else self.telemetry.to_dict(),
        }


class SmokeRunner(Protocol):
    """Runs the on-device smoke workload.

    With ``link_check`` it first records and clears the latched link-error flags, so the
    telemetry it returns shows only errors logged during the workload.
    """

    def __call__(self, *, link_check: bool = False) -> SmokeResult: ...


@dataclass(frozen=True, slots=True)
class DoctorHooks:
    title: str
    quickstart: str | None
    leading_checks: "Callable[[], tuple[CheckResult, ...]]"
    discover_usb_devices: "Callable[[], tuple[UsbDeviceInfo, ...]]"
    compile_hip: "Callable[..., bytes]"
    load_hsaco: "Callable[[bytes], AmdKernelImage]"
    default_firmware_cache_dir: "Callable[[], Path]"
    firmware_entries: "Callable[[], tuple[FirmwareCatalogEntry | BootFirmwareCatalogEntry, ...]]"
    load_cached_firmware_bytes: "Callable[..., bytes]"
    smoke_runner: SmokeRunner


def check_python_runtime() -> CheckResult:
    py_major, py_minor, py_micro = sys.version_info[:3]
    py_ver = f"{py_major}.{py_minor}.{py_micro}"
    if not (_MIN_PYTHON <= (py_major, py_minor) < _MAX_PYTHON_EXCLUSIVE):
        return CheckResult(
            name="python_runtime",
            status=CheckStatus.FAIL,
            summary=(
                f"Python {py_ver}, chestnut-runtime {__version__} (requires Python >=3.11,<3.14)"
            ),
            remediation="Use Python 3.11-3.13 (`uv sync --locked`).",
        )
    return CheckResult(
        name="python_runtime",
        status=CheckStatus.OK,
        summary=f"Python {py_ver}, chestnut-runtime {__version__} (standalone zero-PyTorch mode)",
    )


def _format_usb_device(device: "UsbDeviceInfo") -> str:
    product = device.product.strip() or "Chestnut USB Adapter"
    serial = device.serial_number.strip()
    suffix = f", serial {serial}" if serial else ""
    # The negotiated speed comes with the descriptor, so it is shown without opening anything.
    speed = "" if device.usb_speed is UsbLinkSpeed.UNKNOWN else f", {device.usb_speed.label}"
    return (
        f"{product} at {device.location} "
        f"(0x{device.vendor_id:04x}:0x{device.product_id:04x}{suffix}){speed}"
    )


def _probe_usb_devices(
    discover_fn: "Callable[[], tuple[UsbDeviceInfo, ...]]",
) -> "tuple[tuple[UsbDeviceInfo, ...], Exception | None]":
    try:
        return tuple(discover_fn()), None
    except (LibUsbError, ChestnutError, OSError) as exc:
        return (), exc


def check_usb_adapter(
    *,
    require_device: bool = False,
    devices: "tuple[UsbDeviceInfo, ...] | None" = None,
    discovery_error: Exception | None = None,
    discover_fn: "Callable[[], tuple[UsbDeviceInfo, ...]] | None" = None,
) -> CheckResult:
    if devices is None and discovery_error is None:
        resolved_discover = discover_usb_devices if discover_fn is None else discover_fn
        devices, discovery_error = _probe_usb_devices(resolved_discover)

    if discovery_error is not None:
        if isinstance(discovery_error, LibUsbError):
            return CheckResult(
                name="usb_adapter",
                status=CheckStatus.FAIL,
                summary=str(discovery_error),
                remediation=(
                    "Verify Chestnut dock USB connection, ATX power, "
                    "and libusb (`brew install libusb`)."
                ),
            )
        return CheckResult(
            name="usb_adapter",
            status=CheckStatus.FAIL,
            summary=str(discovery_error),
            remediation=_LIBUSB_REMEDIATION,
        )

    resolved_devices = () if devices is None else devices
    if not resolved_devices:
        if require_device:
            return CheckResult(
                name="usb_adapter",
                status=CheckStatus.FAIL,
                summary="No Chestnut USB adapter detected (required to open the GPU)",
                remediation=_USB_UNPLUGGED_REMEDIATION,
            )
        return CheckResult(
            name="usb_adapter",
            status=CheckStatus.WARN,
            summary="No Chestnut USB adapter detected",
            remediation=_USB_UNPLUGGED_REMEDIATION,
        )

    summary = "; ".join(_format_usb_device(device) for device in resolved_devices)
    slow_links = [
        finding for device in resolved_devices if (finding := assess_usb_link(device)) is not None
    ]
    if slow_links:
        return CheckResult(
            name="usb_adapter",
            status=CheckStatus.WARN,
            summary=summary,
            remediation=slow_links[0].remedy,
        )
    return CheckResult(name="usb_adapter", status=CheckStatus.OK, summary=summary)


def _compile_probe_kernel(
    *,
    compile_fn: "Callable[..., bytes] | None" = None,
    load_fn: "Callable[[bytes], AmdKernelImage] | None" = None,
) -> "AmdKernelImage":
    resolved_compile = compile_hip if compile_fn is None else compile_fn
    resolved_load = load_hsaco if load_fn is None else load_fn
    hsaco = resolved_compile(_PROBE_KERNEL_SOURCE, arch=_PROBE_ARCH)
    return resolved_load(hsaco)


def check_amd_comgr(
    *,
    compile_fn: "Callable[..., bytes] | None" = None,
    load_fn: "Callable[[bytes], AmdKernelImage] | None" = None,
) -> CheckResult:
    try:
        image = _compile_probe_kernel(compile_fn=compile_fn, load_fn=load_fn)
    except (CompileError, HsacoError) as exc:
        headline = str(exc).splitlines()[0] if str(exc) else "AMD COMGR probe compilation failed"
        return CheckResult(
            name="amd_comgr",
            status=CheckStatus.FAIL,
            summary=headline,
            remediation=_COMGR_REMEDIATION,
        )

    if not image.wave32:
        return CheckResult(
            name="amd_comgr",
            status=CheckStatus.FAIL,
            summary="Compiled gfx1200 probe kernel did not select Wave32 mode",
            remediation=_COMGR_REMEDIATION,
        )
    return CheckResult(
        name="amd_comgr",
        status=CheckStatus.OK,
        summary=f"Compiled gfx1200 Wave32 probe kernel ({len(image.image)} bytes)",
    )


def _all_firmware_entries() -> "tuple[FirmwareCatalogEntry | BootFirmwareCatalogEntry, ...]":
    return (*GFX1200_FIRMWARE_CATALOG.entries, *GFX1200_BOOT_FIRMWARE_CATALOG.values())


def _fetch_all_firmware(
    entries: "tuple[FirmwareCatalogEntry | BootFirmwareCatalogEntry, ...]",
    directory: Path,
    fetch_fn: "Callable[..., bytes]",
) -> CheckResult | None:
    try:
        for entry in entries:
            fetch_fn(entry, cache_dir=directory)
    except (FirmwareError, OSError) as exc:
        return CheckResult(
            name="firmware_cache",
            status=CheckStatus.FAIL,
            summary=str(exc),
            remediation=(
                "Verify network access to gitlab.com and write permissions for "
                f"{directory}, then rerun `chestnut-doctor --fetch-firmware`."
            ),
        )
    return None


def _scan_firmware_directory(
    entries: "tuple[FirmwareCatalogEntry | BootFirmwareCatalogEntry, ...]",
    directory: Path,
) -> tuple[int, tuple[str, ...], tuple[str, ...]]:
    verified = 0
    corrupted: list[str] = []
    unreadable: list[str] = []
    for entry in entries:
        path = directory / entry.filename
        if not path.exists():
            continue
        if not path.is_file():
            corrupted.append(entry.filename)
            continue
        try:
            blob = path.read_bytes()
        except OSError:
            unreadable.append(entry.filename)
            continue
        if hashlib.sha256(blob).hexdigest() != entry.expected_sha256:
            corrupted.append(entry.filename)
        else:
            verified += 1
    return verified, tuple(corrupted), tuple(unreadable)


def check_firmware_cache(
    *,
    fetch: bool = False,
    cache_dir: Path | None = None,
    default_dir_fn: "Callable[[], Path] | None" = None,
    entries_fn: (
        "Callable[[], tuple[FirmwareCatalogEntry | BootFirmwareCatalogEntry, ...]] | None"
    ) = None,
    fetch_fn: "Callable[..., bytes] | None" = None,
) -> CheckResult:
    resolved_dir_fn = default_firmware_cache_dir if default_dir_fn is None else default_dir_fn
    resolved_entries_fn = _all_firmware_entries if entries_fn is None else entries_fn
    resolved_fetch_fn = load_cached_firmware_bytes if fetch_fn is None else fetch_fn
    directory = resolved_dir_fn() if cache_dir is None else Path(cache_dir)
    entries = resolved_entries_fn()
    total = len(entries)

    if fetch:
        fetch_failure = _fetch_all_firmware(entries, directory, resolved_fetch_fn)
        if fetch_failure is not None:
            return fetch_failure

    verified, corrupted, unreadable = _scan_firmware_directory(entries, directory)
    if unreadable:
        return CheckResult(
            name="firmware_cache",
            status=CheckStatus.FAIL,
            summary=f"Unreadable cached firmware in {directory}: {', '.join(unreadable)}",
            remediation=_FIRMWARE_CORRUPT_REMEDIATION,
        )
    if corrupted:
        return CheckResult(
            name="firmware_cache",
            status=CheckStatus.FAIL,
            summary=f"SHA-256 mismatch for cached firmware in {directory}: {', '.join(corrupted)}",
            remediation=_FIRMWARE_CORRUPT_REMEDIATION,
        )
    if verified == total:
        return CheckResult(
            name="firmware_cache",
            status=CheckStatus.OK,
            summary=f"{verified}/{total} verified gfx1200 firmware images cached in {directory}",
        )
    return CheckResult(
        name="firmware_cache",
        status=CheckStatus.WARN,
        summary=(
            f"{verified}/{total} cached in {directory}; cold boot after dock power cycle "
            "will download missing images or run `chestnut-doctor --fetch-firmware`."
        ),
        remediation="Run `chestnut-doctor --fetch-firmware` to populate the local firmware cache.",
    )


def _format_in_use_lock(status: DeviceLockStatus) -> str:
    if status.owner is not None:
        cmdline = status.owner.cmdline or "<unknown>"
        owner_detail = f"pid {status.owner.pid} ({cmdline})"
    else:
        owner_detail = "another process"
    return f"Device {status.device_id} at {status.location} is in use by {owner_detail}"


def _format_dirty_lock(status: DeviceLockStatus) -> str:
    if status.owner is not None:
        return (
            f"Device {status.device_id} at {status.location} has dirty crash state "
            f"from pid {status.owner.pid}"
        )
    return f"Device {status.device_id} at {status.location} has dirty lock metadata"


def check_device_lock(
    devices: "tuple[UsbDeviceInfo, ...]" = (),
    *,
    smoke: bool = False,
    lock_dir: str | Path | None = None,
) -> CheckResult:
    if not devices:
        return CheckResult(
            name="device_lock",
            status=CheckStatus.OK,
            summary="No Chestnut USB adapter detected (no device lock inspected)",
        )
    resolved_lock_dir = None if lock_dir is None else Path(lock_dir)
    try:
        statuses = tuple(
            inspect_device_lock(device, lock_dir=resolved_lock_dir) for device in devices
        )
    except OSError as exc:
        return CheckResult(
            name="device_lock",
            status=CheckStatus.FAIL,
            summary=f"Unable to inspect Chestnut device lock: {exc}",
            remediation=(
                "Verify permissions on `~/.cache/chestnut/devices` (or `CHESTNUT_LOCK_DIR`)."
            ),
        )

    in_use = [st for st in statuses if st.state is LockState.IN_USE]
    if in_use:
        return CheckResult(
            name="device_lock",
            status=CheckStatus.FAIL if smoke else CheckStatus.WARN,
            summary="; ".join(_format_in_use_lock(st) for st in in_use),
            remediation="Wait for or stop the owning process before opening the Chestnut eGPU.",
        )

    dirty = [st for st in statuses if st.state is LockState.DIRTY]
    if dirty:
        return CheckResult(
            name="device_lock",
            status=CheckStatus.WARN,
            summary="; ".join(_format_dirty_lock(st) for st in dirty),
            remediation=(
                "Run `chestnut-doctor --recover` (or open `MemoryContext.open()`, "
                "which auto-recovers by default)."
            ),
        )

    free_summary = ", ".join(f"{st.device_id} ({st.location})" for st in statuses)
    return CheckResult(
        name="device_lock",
        status=CheckStatus.OK,
        summary=f"Free for {free_summary}",
    )


def _extract_context_telemetry(
    ctx: object,
) -> tuple[str | None, int | None, tuple[tuple[str, str], ...], tuple[tuple[str, int], ...]]:
    discovery = getattr(ctx, "discovery", None)
    if discovery is None:
        discovery = getattr(ctx, "_discovery", None)

    arch: str | None = None
    vram_bytes: int | None = None
    ip_versions: list[tuple[str, str]] = []
    if discovery is not None:
        raw_arch = getattr(discovery, "arch", None)
        if isinstance(raw_arch, str) and raw_arch:
            arch = raw_arch
        raw_vram = getattr(discovery, "vram_size", None)
        if isinstance(raw_vram, int) and not isinstance(raw_vram, bool):
            vram_bytes = raw_vram
        for inst in getattr(discovery, "instances", ()):
            if getattr(inst, "instance", None) != 0:
                continue
            hw_id = getattr(inst, "hw_id", None)
            ver = getattr(inst, "version", None)
            if isinstance(hw_id, int) and hw_id in _KNOWN_IP_NAMES and ver is not None:
                ver_str = f"{ver.major}.{ver.minor}.{ver.revision}"
                ip_versions.append((_KNOWN_IP_NAMES[hw_id], ver_str))

    clocks: list[tuple[str, int]] = []
    for item in getattr(ctx, "clock_frequencies", ()):
        clock_obj = getattr(item, "clock", None)
        clock_name = str(getattr(clock_obj, "value", clock_obj))
        mhz = getattr(item, "megahertz", None)
        if clock_name and isinstance(mhz, int) and not isinstance(mhz, bool):
            clocks.append((clock_name, mhz))

    return arch, vram_bytes, tuple(ip_versions), tuple(clocks)


_SEVERITY_STATUS = {
    FindingSeverity.ERROR: CheckStatus.FAIL,
    FindingSeverity.WARNING: CheckStatus.WARN,
    FindingSeverity.INFO: CheckStatus.OK,
}
_SEVERITY_LABELS = {
    FindingSeverity.ERROR: "error",
    FindingSeverity.WARNING: "warning",
    FindingSeverity.INFO: "note",
}


def _findings_status(findings: tuple[TelemetryFinding, ...]) -> CheckStatus:
    statuses = {_SEVERITY_STATUS[finding.severity] for finding in findings}
    if CheckStatus.FAIL in statuses:
        return CheckStatus.FAIL
    return CheckStatus.WARN if CheckStatus.WARN in statuses else CheckStatus.OK


def _link_error_findings(
    findings: tuple[TelemetryFinding, ...],
) -> tuple[TelemetryFinding, ...]:
    return tuple(
        finding for finding in findings if finding.code is TelemetryFindingCode.PCI_LINK_ERRORS
    )


def _with_attention(summary: str, findings: tuple[TelemetryFinding, ...]) -> str:
    attention = [
        finding.code.value for finding in findings if finding.severity is not FindingSeverity.INFO
    ]
    return f"{summary} | attention: {', '.join(attention)}" if attention else summary


def _telemetry_result(
    readings: DeviceTelemetry,
    *,
    before_clear: tuple[TelemetryFinding, ...] | None = None,
) -> TelemetryResult:
    findings = assess_telemetry(readings)
    return TelemetryResult(
        status=_findings_status(findings),
        summary=_with_attention(readings.summary(), findings),
        readings=readings,
        findings=findings,
        link_errors_cleared=before_clear is not None,
        link_errors_before_clear=before_clear or (),
    )


def _begin_link_check(ctx: MemoryContext) -> tuple[TelemetryFinding, ...]:
    """Clear the latched link-error flags and return the findings they amounted to.

    The flags stay set until cleared, so a run can only be blamed for an error if they
    were clear when it started. The clear hands back the reading it acted on, which may be
    the only record of an earlier fault, so it is kept whether or not the run succeeds.
    """
    return _link_error_findings(assess_dock_telemetry(ctx.clear_aer_errors()))


def _read_dock_without_card(device: "UsbDeviceInfo") -> "ChestnutDockTelemetry":
    """Inspect the dock when no card can be opened. Reads only: nothing is configured."""
    lock = DeviceLock.acquire(device, transient=True)
    try:
        session = open_usb_session(device)
        try:
            return read_chestnut_dock_telemetry(session, usb_device=device)
        finally:
            session.close()
    finally:
        # Nothing was written, so the crash marker is left the way it was found.
        lock.release(clean=not lock.was_dirty)


# The plain doctor's slot check leaves these to others: the USB link has its own check, and
# latched link-error flags only mean something next to a clear, which `--telemetry` reports.
_NOT_SLOT_FINDINGS = frozenset(
    {TelemetryFindingCode.USB_NOT_SUPERSPEED, TelemetryFindingCode.PCI_LINK_ERRORS}
)


def check_pcie_slot(devices: "tuple[UsbDeviceInfo, ...]") -> CheckResult:
    """Say what the first adapter's slot holds, from the dock alone, without the card.

    Reads only, under a transient lock that is handed back as it was found. A device another
    process holds is not looked at, because looking means opening it.
    """
    device = devices[0]
    try:
        lock = inspect_device_lock(device)
        if lock.state is LockState.IN_USE:
            return CheckResult(
                name="pcie_slot",
                status=CheckStatus.OK,
                summary=f"Not inspected: {_format_in_use_lock(lock)}",
            )
        dock = _read_dock_without_card(device)
    except DeviceBusyError as exc:
        return CheckResult(name="pcie_slot", status=CheckStatus.OK, summary=f"Not inspected: {exc}")
    except _DEVICE_OPEN_ERRORS as exc:
        return CheckResult(
            name="pcie_slot",
            status=CheckStatus.FAIL,
            summary=f"The dock could not be opened to look at its slot: {exc}",
            remediation=_USB_UNPLUGGED_REMEDIATION,
        )
    findings = tuple(
        finding for finding in assess_dock_telemetry(dock) if finding.code not in _NOT_SLOT_FINDINGS
    )
    summary = " | ".join((_slot_text(dock), *(finding.summary for finding in findings)))
    # The dock is read without opening the card, so the card is only seen when the bridges
    # are still numbered from an earlier open.
    card = dock.fabric.hops[-1] if dock.fabric.slot_state is SlotState.ENDPOINT_PRESENT else None
    if card is not None and not card.is_bridge and not is_supported_vendor(card.identity):
        return CheckResult(
            name="pcie_slot",
            status=CheckStatus.FAIL,
            summary=f"{unsupported_card_text(card.bdf, card.identity)} | {summary}",
            remediation=UNSUPPORTED_CARD_ADVICE,
        )
    remedies = [
        finding.remedy
        for finding in findings
        if finding.severity is not FindingSeverity.INFO and finding.remedy
    ]
    return CheckResult(
        name="pcie_slot",
        status=_findings_status(findings),
        summary=summary,
        remediation=remedies[0] if remedies else None,
    )


def _open_failure_remediation(error: Exception) -> str | None:
    """Return the fix that ``error`` alone settles, or None when it settles none."""
    if unsupported_card_in(error) is not None:
        return UNSUPPORTED_CARD_ADVICE
    return _NO_CARD_REMEDIATION if isinstance(error, PcieLinkError) else None


def _dock_only_telemetry(
    devices: "tuple[UsbDeviceInfo, ...]",
    open_error: Exception,
) -> TelemetryResult:
    # A refused card is no failure to open one: the error already says what is in the dock.
    refused = unsupported_card_in(open_error)
    could_not_open = str(refused) if refused else f"GPU could not be opened: {open_error}"
    remediation = _open_failure_remediation(open_error) or _NO_CARD_REMEDIATION
    if not devices:
        return TelemetryResult(
            status=CheckStatus.FAIL,
            summary=could_not_open,
            remediation=remediation,
        )
    try:
        dock = _read_dock_without_card(devices[0])
    except _DEVICE_OPEN_ERRORS as dock_error:
        return TelemetryResult(
            status=CheckStatus.FAIL,
            summary=f"{could_not_open}; the dock could not be inspected either: {dock_error}",
            remediation=remediation,
        )
    readings = DeviceTelemetry(
        dock=dock,
        gpu=None,
        vram_total_bytes=0,
        vram_allocated_bytes=0,
        vram_cached_bytes=0,
        # The summary already names a refused card; the reason need not say it twice.
        gpu_unavailable_reason=(
            "the card in the dock is not supported"
            if refused
            else f"the GPU could not be opened: {open_error}"
        ),
    )
    return TelemetryResult(
        status=CheckStatus.FAIL,
        summary=f"{could_not_open} | dock: {readings.summary()}",
        readings=readings,
        findings=assess_telemetry(readings),
        remediation=remediation,
    )


def _shared_telemetry_result(shared: SmiSnapshot) -> TelemetryResult:
    """Report a reading the process that owns the device took for us."""
    who = f"process {shared.source.pid} ({shared.source.cmdline or '<unknown>'})"
    if shared.error is not None:
        return TelemetryResult(
            status=CheckStatus.FAIL,
            summary=f"{who} holds the device and could not read its telemetry: {shared.error}",
            remediation=_OWNER_CANNOT_READ_REMEDIATION,
            shared=shared,
        )
    if not shared.has_readings:
        return TelemetryResult(
            status=CheckStatus.FAIL,
            summary=f"{who} holds the device and did not answer a request for its telemetry",
            remediation=_SILENT_OWNER_REMEDIATION,
            shared=shared,
        )
    status = _findings_status(shared.findings)
    summary = _with_attention(shared.summary, shared.findings)
    summary = f"{summary} | read by {who}, {shared.age(time.time()):.1f} s ago"
    if shared.unanswered:
        summary = f"{summary}; it did not answer this request"
        status = CheckStatus.WARN if status is CheckStatus.OK else status
    return TelemetryResult(status=status, summary=summary, findings=shared.findings, shared=shared)


class UnreadableError(Exception):
    """No clean reading could be taken; ``result`` is how the doctor reports why."""

    def __init__(self, result: TelemetryResult) -> None:
        super().__init__(result.summary)
        self.result = result


def _read_free_device(devices: "tuple[UsbDeviceInfo, ...]", timeout: float) -> DeviceTelemetry:
    """Open the device, read one snapshot and close it; ``DeviceBusyError`` passes through."""
    readings: DeviceTelemetry | None = None
    opened = False
    try:
        # Clocks are left unpinned so that an idle card reads as idle. Marked transient so
        # that a job starting during this read waits for it instead of finding the device busy.
        with MemoryContext.open(timeout=timeout, high_performance=False, transient=True) as ctx:
            opened = True
            readings = ctx.read_telemetry()
    except DeviceBusyError:
        raise
    except _DEVICE_OPEN_ERRORS as exc:
        if not opened:
            failure = _dock_only_telemetry(devices, exc)
        elif readings is None:
            failure = TelemetryResult(
                status=CheckStatus.FAIL,
                summary=f"The device opened, but reading its telemetry failed: {exc}",
                remediation=_READ_FAILED_REMEDIATION,
            )
        else:
            taken = _telemetry_result(readings)
            failure = TelemetryResult(
                status=CheckStatus.FAIL,
                summary=f"{taken.summary} | closing the device failed: {exc}",
                readings=readings,
                findings=taken.findings,
                remediation=_CLOSE_FAILED_REMEDIATION,
            )
        raise UnreadableError(failure) from exc
    return readings


def take_reading(
    devices: "tuple[UsbDeviceInfo, ...]" = (),
    *,
    owner_timeout: float = _DEFAULT_OWNER_TIMEOUT_SECONDS,
) -> DeviceTelemetry | SmiSnapshot:
    """Take one reading: the device's own when it is free, else its owner's answer.

    A free device is opened, read and closed. A device another process holds can only be
    read by that process, so it is asked and given ``owner_timeout`` seconds to answer.
    Raises ``UnreadableError`` when the device was not opened, read and closed cleanly, or
    its owner could not be asked. What the readings mean is for the caller to say.
    ``devices`` are the adapters already found; the first is inspected on its own when no
    card can be opened.
    """
    try:
        timeout = _resolve_smoke_timeout()
    except ValueError as exc:
        fix = "Set `CHESTNUT_TIMEOUT` to a positive number of seconds (default `60.0`)."
        failure = TelemetryResult(status=CheckStatus.FAIL, summary=str(exc), remediation=fix)
        raise UnreadableError(failure) from exc
    # Twice, because the owner can leave while it is being asked, which frees the device.
    for _attempt in range(2):
        try:
            return _read_free_device(devices, timeout)
        except DeviceBusyError as exc:
            busy = exc
            try:
                shared = ask_owner(exc.lock_path, timeout=owner_timeout)
            except OSError as error:
                # For example a lock directory this user may read but not write to.
                failure = TelemetryResult(
                    status=CheckStatus.FAIL,
                    summary=f"{exc}; could not ask it for a reading: {error}",
                    remediation=_BUSY_DEVICE_REMEDIATION,
                )
                raise UnreadableError(failure) from error
            if shared is not None:
                return shared
    failure = TelemetryResult(
        status=CheckStatus.FAIL, summary=str(busy), remediation=_BUSY_DEVICE_REMEDIATION
    )
    raise UnreadableError(failure)


def run_telemetry_check(
    devices: "tuple[UsbDeviceInfo, ...]" = (),
    *,
    owner_timeout: float = _DEFAULT_OWNER_TIMEOUT_SECONDS,
) -> TelemetryResult:
    """Take one reading, as ``take_reading`` does, and say what it means for the user."""
    try:
        reading = take_reading(devices, owner_timeout=owner_timeout)
    except UnreadableError as failure:
        return failure.result
    if isinstance(reading, SmiSnapshot):
        return _shared_telemetry_result(reading)
    return _telemetry_result(reading)


def _format_smoke_summary(
    arch: str | None,
    ip_versions: tuple[tuple[str, str], ...],
    clocks: tuple[tuple[str, int], ...],
    *,
    base: str = _RUNTIME_SMOKE_BASE_SUMMARY,
) -> str:
    details: list[str] = []
    if arch is not None:
        details.append(arch)
    if ip_versions:
        ips_str = ", ".join(f"{name} {ver}" for name, ver in ip_versions)
        details.append(f"IPs: {ips_str}")
    if clocks:
        clocks_str = ", ".join(f"{name}={mhz}MHz" for name, mhz in clocks)
        details.append(clocks_str)
    if not details:
        return base
    return f"{base} ({'; '.join(details)})"


def _resolve_smoke_timeout() -> float:
    raw = os.environ.get("CHESTNUT_TIMEOUT", _DEFAULT_SMOKE_TIMEOUT_SECONDS)
    timeout = float(raw)
    if not math.isfinite(timeout) or timeout <= 0:
        msg = f"CHESTNUT_TIMEOUT must be finite and positive, got {raw!r}"
        raise ValueError(msg)
    return timeout


def _exercise_runtime_smoke_context(ctx: MemoryContext, probe_image: "AmdKernelImage") -> None:
    if not probe_image.wave32:
        msg = "Compiled gfx1200 probe kernel did not select Wave32 mode"
        raise RuntimeError(msg)
    words_in = tuple(_PROBE_SEED_BASE + idx for idx in range(_PROBE_BUFFER_WORDS))
    payload_in = struct.pack(f"<{_PROBE_BUFFER_WORDS}I", *words_in)
    expected_words = tuple(
        (words_in[idx] ^ (CHESTNUT_SCRATCH5_MAGIC + idx))
        if idx < _PROBE_LOCAL_THREADS
        else words_in[idx]
        for idx in range(_PROBE_BUFFER_WORDS)
    )
    expected_bytes = struct.pack(f"<{_PROBE_BUFFER_WORDS}I", *expected_words)

    va = ctx.allocate(_PROBE_BUFFER_BYTES)
    try:
        ctx.write_va(va, payload_in)
        if ctx.read_va(va, _PROBE_BUFFER_BYTES) != payload_in:
            msg = "4 KiB BAR0/VRAM write-read round trip mismatched before kernel dispatch"
            raise RuntimeError(msg)
        spec = AmdCustomLaunchSpec(
            kernel=probe_image,
            kernargs=struct.pack("<Q", va),
            global_threads=_PROBE_LOCAL_THREADS,
            local_threads=_PROBE_LOCAL_THREADS,
            read_spans=((va, _PROBE_BUFFER_BYTES),),
            write_spans=((va, _PROBE_BUFFER_BYTES),),
            kernel_name="chestnut_doctor_probe",
        )
        ctx.run_amd_custom_kernel(spec)
        ctx.synchronize()
        if ctx.read_va(va, _PROBE_BUFFER_BYTES) != expected_bytes:
            msg = "Wave32 HIP probe kernel output diverged from expected 4 KiB buffer"
            raise RuntimeError(msg)
    finally:
        ctx.free(va)


def smoke_failure_remediation(error: Exception, otherwise: str) -> str:
    """Return the fix for a failed smoke run: the card's or empty slot's, else ``otherwise``."""
    return _open_failure_remediation(error) or otherwise


def run_runtime_smoke_test(
    *,
    compile_fn: "Callable[..., bytes] | None" = None,
    load_fn: "Callable[[bytes], AmdKernelImage] | None" = None,
    link_check: bool = False,
) -> SmokeResult:
    try:
        timeout = _resolve_smoke_timeout()
    except ValueError as exc:
        return SmokeResult(
            status=SmokeStatus.FAIL,
            summary=str(exc),
            remediation="Set `CHESTNUT_TIMEOUT` to a positive number of seconds (default `60.0`).",
        )

    high_performance = os.environ.get("CHESTNUT_HIGH_PERFORMANCE", "1") != "0"
    before_clear: tuple[TelemetryFinding, ...] | None = None
    try:
        probe_image = _compile_probe_kernel(compile_fn=compile_fn, load_fn=load_fn)
        with MemoryContext.open(timeout=timeout, high_performance=high_performance) as ctx:
            if link_check:
                before_clear = _begin_link_check(ctx)
            _exercise_runtime_smoke_context(ctx, probe_image)
            arch, vram_bytes, ip_versions, clocks = _extract_context_telemetry(ctx)
            telemetry = _telemetry_result(ctx.read_telemetry(), before_clear=before_clear)
    except _DEVICE_OPEN_ERRORS as exc:
        return SmokeResult(
            status=SmokeStatus.FAIL,
            summary=str(exc),
            remediation=smoke_failure_remediation(
                exc,
                "Ensure no other process owns the Chestnut eGPU, verify USB/COMGR/firmware "
                "setup, and retry with `chestnut-doctor --recover` if needed.",
            ),
            link_errors_cleared=before_clear is not None,
            link_errors_before_clear=before_clear or (),
        )

    return SmokeResult(
        status=SmokeStatus.OK,
        summary=_format_smoke_summary(arch, ip_versions, clocks),
        arch=arch,
        vram_bytes=vram_bytes,
        ip_versions=ip_versions,
        clock_megahertz=clocks,
        telemetry=telemetry,
        link_errors_cleared=before_clear is not None,
        link_errors_before_clear=before_clear or (),
    )


def _run_recovery_check(*, reset_bridge: bool) -> RecoveryCheckResult:
    try:
        report = recover_device(reset_bridge=reset_bridge)
    except DeviceBusyError as exc:
        return RecoveryCheckResult(
            status=SmokeStatus.FAIL,
            summary=str(exc),
            remediation="Stop the owning process before running `chestnut-doctor --recover`.",
        )
    except (DeviceRecoveryError, ChestnutError, TimeoutError, OSError) as exc:
        remediation = (
            "Power-cycle the Chestnut eGPU dock and verify USB/FT230X cable connections."
            if reset_bridge
            else (
                "Retry with `chestnut-doctor --reset-bridge` (or power-cycle the Chestnut dock "
                "if the PCIe link remains down)."
            )
        )
        return RecoveryCheckResult(
            status=SmokeStatus.FAIL,
            summary=str(exc),
            remediation=remediation,
        )

    actions = tuple(str(action) for action in report.actions)
    before_str = report.boot_state_before.value
    after_str = report.boot_state_after.value
    if actions:
        summary = f"Recovered device ({before_str} -> {after_str}; actions: {', '.join(actions)})"
    else:
        summary = f"Device clean ({before_str} -> {after_str}; no recovery actions needed)"
    return RecoveryCheckResult(
        status=SmokeStatus.OK,
        summary=summary,
        recovered=report.recovered,
        boot_state_before=before_str,
        boot_state_after=after_str,
        actions=actions,
        cleared_root_indices=report.cleared_root_indices,
        saved_scratch_reg5=report.saved_scratch_reg5,
    )


def _run_uart_check() -> UartCheckResult:
    port_str: str | None = None
    with contextlib.suppress(OSError):
        ports = discover_debug_uarts()
        if len(ports) == 1:
            port_str = str(ports[0])
    try:
        snapshot = read_debug_uart_snapshot()
    except (DebugUartError, ChestnutError, OSError) as exc:
        return UartCheckResult(
            status=SmokeStatus.FAIL,
            summary=str(exc),
            port=port_str,
            remediation=_UART_REMEDIATION,
        )

    port_label = port_str or "/dev/cu.usbserial-*"
    line_count = len(snapshot.splitlines())
    byte_count = len(snapshot.encode("utf-8"))
    summary = (
        f"Read {byte_count} byte(s) ({line_count} line(s)) from {port_label} "
        f"at {DEBUG_UART_BAUD_RATE} baud"
    )
    return UartCheckResult(
        status=SmokeStatus.OK,
        summary=summary,
        port=port_str,
        snapshot=snapshot,
    )


def runtime_doctor_hooks() -> DoctorHooks:
    return DoctorHooks(
        title="Chestnut Runtime Doctor",
        quickstart=_RUNTIME_QUICKSTART_SNIPPET,
        leading_checks=lambda: (check_python_runtime(),),
        discover_usb_devices=discover_usb_devices,
        compile_hip=compile_hip,
        load_hsaco=load_hsaco,
        default_firmware_cache_dir=default_firmware_cache_dir,
        firmware_entries=_all_firmware_entries,
        load_cached_firmware_bytes=load_cached_firmware_bytes,
        smoke_runner=lambda *, link_check=False: run_runtime_smoke_test(
            compile_fn=compile_hip,
            load_fn=load_hsaco,
            link_check=link_check,
        ),
    )


def _resolve_doctor_hooks(
    hooks: DoctorHooks | None,
    *,
    allow_plugins: bool,
) -> DoctorHooks:
    if hooks is not None:
        return hooks
    if allow_plugins:
        eps = tuple(entry_points(group="chestnut.doctor", name="pytorch"))
        if eps:
            factory: object = eps[0].load()
            if callable(factory):
                loaded: object = factory()
                if isinstance(loaded, DoctorHooks):
                    return loaded
    return runtime_doctor_hooks()


def _resolve_telemetry_result(
    smoke_result: SmokeResult | None,
    *,
    device_ready: bool,
    devices: "tuple[UsbDeviceInfo, ...]",
) -> TelemetryResult | None:
    if smoke_result is None:
        # Reading sensors needs the device and nothing else, so only those checks gate it.
        return run_telemetry_check(devices) if device_ready else None
    if smoke_result.telemetry is not None:
        return smoke_result.telemetry
    return TelemetryResult(
        status=CheckStatus.FAIL,
        summary="Not read: the smoke run failed first",
        link_errors_cleared=smoke_result.link_errors_cleared,
        link_errors_before_clear=smoke_result.link_errors_before_clear,
    )


def run_doctor(  # noqa: PLR0913
    *,
    smoke: bool = False,
    fetch_firmware: bool = False,
    uart: bool = False,
    recover: bool = False,
    reset_bridge: bool = False,
    telemetry: bool = False,
    hooks: DoctorHooks | None = None,
    allow_plugins: bool = True,
) -> DoctorReport:
    active_hooks = _resolve_doctor_hooks(hooks, allow_plugins=allow_plugins)
    effective_recover = recover or reset_bridge

    prefetched_fw: CheckResult | None = None
    if fetch_firmware and effective_recover:
        prefetched_fw = check_firmware_cache(
            fetch=True,
            default_dir_fn=active_hooks.default_firmware_cache_dir,
            entries_fn=active_hooks.firmware_entries,
            fetch_fn=active_hooks.load_cached_firmware_bytes,
        )

    recovery_result = _run_recovery_check(reset_bridge=reset_bridge) if effective_recover else None
    uart_result = _run_uart_check() if uart else None

    usb_devices, usb_error = _probe_usb_devices(active_hooks.discover_usb_devices)
    leading = active_hooks.leading_checks()
    # Both the smoke run and a telemetry read open the device exclusively.
    opens_device = smoke or telemetry
    usb_check = check_usb_adapter(
        require_device=opens_device,
        devices=usb_devices,
        discovery_error=usb_error,
    )
    comgr_check = check_amd_comgr(
        compile_fn=active_hooks.compile_hip,
        load_fn=active_hooks.load_hsaco,
    )
    fw_check = (
        prefetched_fw
        if prefetched_fw is not None
        else check_firmware_cache(
            fetch=fetch_firmware,
            default_dir_fn=active_hooks.default_firmware_cache_dir,
            entries_fn=active_hooks.firmware_entries,
            fetch_fn=active_hooks.load_cached_firmware_bytes,
        )
    )
    # A reading can be had from whoever holds the device; a smoke run needs the device itself.
    lock_check = check_device_lock(usb_devices, smoke=smoke)
    # A smoke run or a reading reports the slot itself, from the opened device.
    slot_checks = () if opens_device or not usb_devices else (check_pcie_slot(usb_devices),)
    checks = (*leading, usb_check, comgr_check, fw_check, lock_check, *slot_checks)

    preflight_ok = all(check.status is not CheckStatus.FAIL for check in checks)
    recovery_ok = recovery_result is None or recovery_result.status is SmokeStatus.OK
    uart_ok = uart_result is None or uart_result.status is SmokeStatus.OK

    smoke_result: SmokeResult | None = None
    if smoke and preflight_ok and recovery_ok:
        # Asked for only when wanted, so a runner written before link checks still runs.
        runner = active_hooks.smoke_runner
        smoke_result = runner(link_check=True) if telemetry else runner()
    smoke_ok = smoke_result is None or smoke_result.status is SmokeStatus.OK

    telemetry_result: TelemetryResult | None = None
    if telemetry:
        device_ready = recovery_ok and all(
            check.status is not CheckStatus.FAIL for check in (usb_check, lock_check)
        )
        telemetry_result = _resolve_telemetry_result(
            smoke_result,
            device_ready=device_ready,
            devices=usb_devices,
        )
    telemetry_ok = telemetry_result is None or telemetry_result.status is not CheckStatus.FAIL

    overall_ok = preflight_ok and recovery_ok and uart_ok and smoke_ok and telemetry_ok
    return DoctorReport(
        ok=overall_ok,
        checks=checks,
        smoke=smoke_result,
        recovery=recovery_result,
        uart=uart_result,
        telemetry=telemetry_result,
    )


def _status_tag(status: str) -> str:
    return f"[{status.upper()}]".ljust(6) + " "


def _format_status_lines(
    *,
    status: str,
    name: str,
    summary: str,
    remediation: str | None = None,
    extra_lines: "Sequence[str]" = (),
) -> list[str]:
    out = [f"{_status_tag(status)}{name}: {summary}"]
    out.extend(f"       | {extra}" for extra in extra_lines)
    if remediation is not None:
        out.append(f"       Fix: {remediation}")
    return out


def _link_text(link: "PciLinkHealth | None") -> str:
    if link is None:
        return "unreadable"
    trained = f"Gen{link.current_speed} x{link.current_width}"
    if not (link.speed_degraded or link.width_degraded):
        return trained
    return f"{trained} of Gen{link.max_speed} x{link.max_width}"


_SLOT_STATE_TEXT = {
    SlotState.LINK_DOWN: "link down",
    SlotState.NO_ENDPOINT: "link up, but no card answers behind it",
    SlotState.UNKNOWN: "not enumerated since the dock powered up",
}


def _slot_text(dock: "ChestnutDockTelemetry") -> str:
    stated = _SLOT_STATE_TEXT.get(dock.fabric.slot_state)
    if stated is not None:
        return stated
    return (
        f"card present, link {_link_text(dock.fabric.slot_link)}; "
        f"card link {_link_text(dock.fabric.endpoint_link)}"
    )


def _dock_detail_lines(dock: "ChestnutDockTelemetry") -> list[str]:
    lines: list[str] = []
    if dock.usb is not None:
        firmware = dock.usb.firmware_version or "unknown"
        lines.append(f"USB: {dock.usb.usb_speed.label} (dock firmware {firmware})")
    if dock.bridge is None:
        lines.append(f"Bridge: not read ({dock.bridge_unavailable_reason})")
    else:
        state = "up" if dock.bridge.link_up else "not up"
        lines.append(f"Bridge: PCIe link {state} (state 0x{dock.bridge.ltssm_state:02X})")
    lines.append(f"Slot: {_slot_text(dock)}")
    return lines


def _readings_detail_lines(readings: DeviceTelemetry) -> list[str]:
    lines = _dock_detail_lines(readings.dock)
    gpu = readings.gpu
    if gpu is None:
        lines.append(f"GPU: not read ({readings.gpu_unavailable_reason})")
    else:
        lines.append(
            f"GPU: {reading_text(gpu.power_w, ' W')} of "
            f"{reading_text(gpu.power_limit_w, ' W')} limit; "
            f"edge {reading_text(gpu.temperature_c, ' C')}, "
            f"hotspot {reading_text(gpu.hotspot_temperature_c, ' C')}, "
            f"memory {reading_text(gpu.memory_temperature_c, ' C')}; "
            f"{reading_text(gpu.utilization_percent, '%')} busy, "
            f"memory {reading_text(gpu.memory_utilization_percent, '%')} busy; "
            f"{reading_text(gpu.clock_mhz, ' MHz')}, "
            f"memory {reading_text(gpu.memory_clock_mhz, ' MHz')}; "
            f"fan {reading_text(gpu.fan_percent, '%')} ({reading_text(gpu.fan_rpm, ' rpm')})"
        )
    if readings.vram_total_bytes:
        lines.append(
            f"VRAM: {readings.vram_allocated_bytes / _GIB:.2f} GiB allocated, "
            f"{readings.vram_cached_bytes / _GIB:.2f} GiB cached, "
            f"{readings.vram_total_bytes / _GIB:.2f} GiB total"
        )
    return lines


_LINK_ERRORS_PREFIX = "PCIe link errors logged since the last clear: "


def _link_error_lines(result: TelemetryResult) -> list[str]:
    lines: list[str] = []
    label = "Link errors"
    if result.link_errors_cleared:
        before = "; ".join(
            finding.summary.removeprefix(_LINK_ERRORS_PREFIX)
            for finding in result.link_errors_before_clear
        )
        lines.append(f"Link errors before this run (now cleared): {before or 'none logged'}")
        label = "Link errors during this run"
    if result.readings is None or _link_error_findings(result.findings):
        # No reading to speak for, or the finding below already names the errors.
        return lines
    reporting = any(hop.aer is not None for hop in result.readings.dock.fabric.hops)
    lines.append(
        f"{label}: none logged"
        if reporting
        else f"{label}: not reported (no function on the path exposes error status)"
    )
    return lines


def _telemetry_detail_lines(result: TelemetryResult) -> list[str]:
    lines = [] if result.readings is None else _readings_detail_lines(result.readings)
    lines.extend(_link_error_lines(result))
    for finding in result.findings:
        lines.append(f"{_SEVERITY_LABELS[finding.severity]}: {finding.summary}")
        if finding.remedy:
            lines.append(f"  fix: {finding.remedy}")
    return lines


def _format_human_report(
    report: DoctorReport,
    *,
    title: str = "Chestnut Runtime Doctor",
    quickstart: str | None = _RUNTIME_QUICKSTART_SNIPPET,
) -> str:
    lines = [
        title,
        "=" * len(title),
    ]
    if report.recovery is not None:
        lines.extend(
            _format_status_lines(
                status=report.recovery.status,
                name="recovery",
                summary=report.recovery.summary,
                remediation=report.recovery.remediation,
            )
        )

    if report.uart is not None:
        lines.extend(
            _format_status_lines(
                status=report.uart.status,
                name="uart",
                summary=report.uart.summary,
                remediation=report.uart.remediation,
                extra_lines=report.uart.snapshot.splitlines(),
            )
        )

    for check in report.checks:
        lines.extend(
            _format_status_lines(
                status=check.status,
                name=check.name,
                summary=check.summary,
                remediation=check.remediation,
            )
        )

    if report.smoke is not None:
        # One line of telemetry, unless the full section follows and would repeat it.
        smoke_telemetry = None if report.telemetry is not None else report.smoke.telemetry
        lines.extend(
            _format_status_lines(
                status=report.smoke.status,
                name="smoke",
                summary=report.smoke.summary,
                remediation=report.smoke.remediation,
                extra_lines=(
                    () if smoke_telemetry is None else (f"telemetry: {smoke_telemetry.summary}",)
                ),
            )
        )

    if report.telemetry is not None:
        lines.extend(
            _format_status_lines(
                status=report.telemetry.status,
                name="telemetry",
                summary=report.telemetry.summary,
                remediation=report.telemetry.remediation,
                extra_lines=_telemetry_detail_lines(report.telemetry),
            )
        )

    output = "\n".join(lines) + "\n"
    if report.ok and quickstart is not None:
        output += f"\n{quickstart}"
    return output


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chestnut-doctor",
        description=(
            "Run passive Chestnut host/USB preflight checks, pre-populate the gfx1200 "
            "firmware cache, recover crashed GPU/bridge state, read the FT230X debug UART, "
            "report dock and GPU telemetry, or execute an active on-device smoke test."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Open the GPU exclusively and run an on-device smoke check.",
    )
    parser.add_argument(
        "--telemetry",
        action="store_true",
        help=(
            "Open the GPU exclusively and report the USB link, the PCIe slot link, link "
            "errors, and GPU power, temperature, clocks and fan. With --smoke, the latched "
            "link-error flags are reported and cleared first, so errors logged during the "
            "run stand out."
        ),
    )
    parser.add_argument(
        "--fetch-firmware",
        action="store_true",
        help="Download and SHA-256 verify all 8 gfx1200 firmware images into the local cache.",
    )
    parser.add_argument(
        "--uart",
        action="store_true",
        help="Capture a non-blocking 921,600-baud debug UART snapshot from the Chestnut FT230X.",
    )
    parser.add_argument(
        "--recover",
        action="store_true",
        help="Acquire exclusive device ownership and run guarded Level-1 GPU crash recovery.",
    )
    parser.add_argument(
        "--reset-bridge",
        action="store_true",
        help=(
            "Pulse FT230X CBUS2 to reset the ASM2464PD bridge and recover or cold-boot the GPU "
            "(implies --recover)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit a machine-readable JSON diagnostic report to stdout.",
    )
    return parser


def main(
    argv: "Sequence[str] | None" = None,
    *,
    stdout: "TextIO | None" = None,
    stderr: "TextIO | None" = None,
    hooks: DoctorHooks | None = None,
    allow_plugins: bool = True,
) -> int:
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    parser = _build_parser()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            args = parser.parse_args(list(argv) if argv is not None else None)
        except SystemExit as exc:
            if exc.code in (None, 0):
                return 0
            return exc.code if isinstance(exc.code, int) else 2

    active_hooks = _resolve_doctor_hooks(hooks, allow_plugins=allow_plugins)
    report = run_doctor(
        smoke=bool(args.smoke),
        fetch_firmware=bool(args.fetch_firmware),
        uart=bool(args.uart),
        recover=bool(args.recover),
        reset_bridge=bool(args.reset_bridge),
        telemetry=bool(args.telemetry),
        hooks=active_hooks,
    )
    if args.json_output:
        out.write(json.dumps(report.to_dict(), indent=2) + "\n")
    else:
        out.write(
            _format_human_report(
                report,
                title=active_hooks.title,
                quickstart=active_hooks.quickstart,
            )
        )
    return 0 if report.ok else 1


__all__ = [
    "CheckResult",
    "CheckStatus",
    "DoctorHooks",
    "DoctorReport",
    "RecoveryCheckResult",
    "SmokeResult",
    "SmokeRunner",
    "SmokeStatus",
    "TelemetryResult",
    "UartCheckResult",
    "check_amd_comgr",
    "check_device_lock",
    "check_firmware_cache",
    "check_python_runtime",
    "check_usb_adapter",
    "main",
    "run_doctor",
    "run_runtime_smoke_test",
    "run_telemetry_check",
    "runtime_doctor_hooks",
]
