import hashlib
import io
import json
import os
import re
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Self, cast

import pytest
from typing_extensions import override

import chestnut_runtime._cli as cli
import chestnut_runtime.memory_context as memory_context_module
from chestnut_pci.debug_uart import DebugUartError
from chestnut_pci.pci import PciBdf, PciRollbackError, PciTopologyError
from chestnut_pci.telemetry import ChestnutDockTelemetry, SlotState
from chestnut_pci.usb import LibUsbError, UsbDeviceInfo, UsbLinkSpeed
from chestnut_pci.usb_session import CARD_SEATED_ADVICE, PcieLinkError, PciIdentity
from chestnut_runtime import smi
from chestnut_runtime.amd_compiler import AmdKernelImage
from chestnut_runtime.amd_discovery import GC_HW_ID, AmdDiscovery, IpInstance, IpVersion
from chestnut_runtime.amd_firmware import (
    GFX1200_BOOT_FIRMWARE_CATALOG,
    GFX1200_FIRMWARE_CATALOG,
    BootFirmwareCatalogEntry,
    BootFirmwareKind,
    FirmwareCatalog,
    FirmwareCatalogEntry,
)
from chestnut_runtime.amd_recovery import (
    CHESTNUT_SCRATCH5_MAGIC,
    DeviceRecoveryError,
    RecoveryAction,
    RecoveryReport,
)
from chestnut_runtime.amd_smu import AmdSmuClock, AmdSmuClockFrequency
from chestnut_runtime.amd_state import MP0_HW_ID, BootState
from chestnut_runtime.device_lock import (
    DeviceBusyError,
    DeviceLock,
    DeviceLockMetadata,
    DeviceLockStatus,
    LockState,
    read_lock_owner,
)
from chestnut_runtime.gpu_telemetry import amd_smu_to_gpu_telemetry, assess_usb_link
from chestnut_runtime.smi_snapshot import SmiSnapshot, SnapshotSource, snapshot_from_telemetry
from chestnut_runtime.supported_card import UNSUPPORTED_CARD_ADVICE, UnsupportedCardError
from tests.unit.pci.fabric_sim import (
    ASM_DEVICE,
    ASM_VENDOR,
    PORT_DOWNSTREAM,
    PORT_UPSTREAM,
    SimAsm24Fabric,
    SimDockSession,
    add_hop,
    healthy_dock_session,
    nvidia_rtx4090_dock_session,
)
from tests.unit.runtime.telemetry_samples import (
    BAD_TLP,
    COMPLETION_TIMEOUT,
    RIG_SLOT,
    sample_aer,
    sample_device,
    sample_dock,
    sample_metrics,
    sample_usb,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import TracebackType

    from chestnut_runtime.amd_custom import AmdCustomLaunchSpec
    from chestnut_runtime.gpu_telemetry import DeviceTelemetry

_PROBE_IMAGE_BYTES = 128
_BAD_ARG_EXIT_CODE = 2
_FAKE_VRAM_BYTES = 16 * (1 << 30)
_FAKE_GFXCLK_MHZ = 3200
_FAKE_UCLK_MHZ = 1258


def _fake_probe_image(*, wave32: bool = True) -> AmdKernelImage:
    return AmdKernelImage(
        image=b"\x00" * _PROBE_IMAGE_BYTES,
        descriptor_offset=0,
        entry_point=64,
        rsrc1=0,
        rsrc2=0,
        rsrc3=0,
        wave32=wave32,
        private_segment_size=0,
        group_segment_size=0,
        kernarg_segment_size=8,
        enable_dispatch_ptr=0,
        enable_private_segment_sgpr=0,
        max_flat_workgroup_size=32,
    )


def _fake_usb_device(*, serial_number: str = "") -> UsbDeviceInfo:
    return UsbDeviceInfo(
        vendor_id=0xADD1,
        product_id=0x0001,
        bus_number=1,
        device_address=2,
        product="Chestnut Dock",
        serial_number=serial_number,
        port_path=(1, 2) if serial_number else (),
    )


@pytest.fixture(autouse=True)
def _no_real_dock(monkeypatch: pytest.MonkeyPatch) -> None:
    # The plain doctor looks at the dock's slot. A fake adapter's bus and address could name
    # a real USB device, so no test here may reach libusb.
    monkeypatch.setattr(cli, "open_usb_session", lambda _device: healthy_dock_session())


def _install_runtime_passive_mocks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    usb_devices: tuple[UsbDeviceInfo, ...] | None = None,
    populate_firmware: bool = True,
) -> tuple[dict[str, bytes], list[int]]:
    monkeypatch.setenv("CHESTNUT_LOCK_DIR", str(tmp_path / "locks"))
    payloads: dict[str, bytes] = {}

    runtime_entries: list[FirmwareCatalogEntry] = []
    for entry in GFX1200_FIRMWARE_CATALOG.entries:
        blob = f"runtime-fw-{entry.filename}".encode()
        payloads[entry.filename] = blob
        runtime_entries.append(
            FirmwareCatalogEntry(
                kind=entry.kind,
                filename=entry.filename,
                source_url=entry.source_url,
                expected_sha256=hashlib.sha256(blob).hexdigest(),
            )
        )

    boot_entries: dict[BootFirmwareKind, BootFirmwareCatalogEntry] = {}
    for boot_kind, boot_entry in GFX1200_BOOT_FIRMWARE_CATALOG.items():
        blob = f"runtime-fw-{boot_entry.filename}".encode()
        payloads[boot_entry.filename] = blob
        boot_entries[boot_kind] = BootFirmwareCatalogEntry(
            kind=boot_entry.kind,
            filename=boot_entry.filename,
            source_url=boot_entry.source_url,
            expected_sha256=hashlib.sha256(blob).hexdigest(),
        )

    monkeypatch.setattr(cli, "GFX1200_FIRMWARE_CATALOG", FirmwareCatalog(tuple(runtime_entries)))
    monkeypatch.setattr(cli, "GFX1200_BOOT_FIRMWARE_CATALOG", boot_entries)
    monkeypatch.setattr(cli, "default_firmware_cache_dir", lambda: tmp_path)

    resolved_devices = (_fake_usb_device(),) if usb_devices is None else usb_devices
    usb_calls: list[int] = []

    def counting_discover() -> tuple[UsbDeviceInfo, ...]:
        usb_calls.append(1)
        return resolved_devices

    monkeypatch.setattr(cli, "discover_usb_devices", counting_discover)
    monkeypatch.setattr(
        cli, "compile_hip", lambda source, arch="gfx1200": f"{arch}:{source}".encode()
    )
    monkeypatch.setattr(cli, "load_hsaco", lambda _blob: _fake_probe_image(wave32=True))

    if populate_firmware:
        tmp_path.mkdir(parents=True, exist_ok=True)
        for filename, blob in payloads.items():
            (tmp_path / filename).write_bytes(blob)
    return payloads, usb_calls


def test_standalone_cli_subprocess_runs_without_importing_torch_or_chestnut_py(
    tmp_path: Path,
) -> None:
    env = os.environ.copy()
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["CHESTNUT_LOCK_DIR"] = str(tmp_path / "locks")

    help_proc = subprocess.run(
        [sys.executable, "-m", "chestnut_runtime", "--help"],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    for flag in ("--smoke", "--fetch-firmware", "--uart", "--recover", "--reset-bridge", "--json"):
        assert flag in help_proc.stdout

    probe_script = """
import io
import json
import sys
import chestnut_runtime._cli as cli
from chestnut_runtime.amd_compiler import AmdKernelImage

cli.discover_usb_devices = lambda: ()
cli.compile_hip = lambda source, arch="gfx1200": b"hsaco"
cli.load_hsaco = lambda _b: AmdKernelImage(
    image=b"x" * 64,
    descriptor_offset=0,
    entry_point=0,
    rsrc1=0,
    rsrc2=0,
    rsrc3=0,
    wave32=True,
    private_segment_size=0,
    group_segment_size=0,
    kernarg_segment_size=8,
    enable_dispatch_ptr=0,
    enable_private_segment_sgpr=0,
)
buf = io.StringIO()
rc = cli.main(["--json"], stdout=buf, allow_plugins=False)
assert rc == 0
assert "torch" not in sys.modules
assert "chestnut_py" not in sys.modules
print(buf.getvalue())
"""
    isolated = subprocess.run(  # noqa: S603 - fixed local python -c probe
        [sys.executable, "-c", probe_script],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert isolated.returncode == 0, f"stdout:\n{isolated.stdout}\nstderr:\n{isolated.stderr}"
    parsed = json.loads(isolated.stdout)
    assert parsed["ok"] is True


def test_cli_flag_contract_rejects_removed_uart_flags() -> None:
    help_out = io.StringIO()
    assert cli.main(["--help"], stdout=help_out, allow_plugins=False) == 0
    rendered_help = help_out.getvalue()
    for required in (
        "--smoke",
        "--fetch-firmware",
        "--uart",
        "--recover",
        "--reset-bridge",
        "--json",
    ):
        assert required in rendered_help
    assert "--uart-follow" not in rendered_help
    assert "--uart-seconds" not in rendered_help

    for forbidden_flag in ("--uart-follow", "--uart-seconds", "--uart-seconds=1.0"):
        out = io.StringIO()
        err = io.StringIO()
        assert (
            cli.main([forbidden_flag], stdout=out, stderr=err, allow_plugins=False)
            == _BAD_ARG_EXIT_CODE
        )
        assert out.getvalue() == ""
        assert "chestnut-doctor: error:" in err.getvalue()


def test_standalone_passive_checks_single_usb_discovery_and_serial_formatting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    serial_dev = _fake_usb_device(serial_number="1a2b3c4d")
    _payloads, usb_calls = _install_runtime_passive_mocks(
        monkeypatch,
        tmp_path,
        usb_devices=(serial_dev,),
    )

    human_out = io.StringIO()
    assert cli.main([], stdout=human_out, allow_plugins=False) == 0
    assert len(usb_calls) == 1
    rendered = human_out.getvalue()
    assert "Chestnut Runtime Doctor\n=======================" in rendered
    assert "[OK]   python_runtime:" in rendered
    assert (
        "[OK]   usb_adapter: Chestnut Dock at usb:1-2 (0xadd1:0x0001, serial 1a2b3c4d)" in rendered
    )
    assert "[OK]   device_lock: Free for 1a2b3c4d (usb:1-2)" in rendered
    assert "from chestnut_runtime import MemoryContext" in rendered

    monkeypatch.setattr(cli, "entry_points", lambda **_kwargs: ())
    usb_calls.clear()
    json_out = io.StringIO()
    assert cli.main(["--json"], stdout=json_out, allow_plugins=True) == 0
    assert len(usb_calls) == 1
    doc = json.loads(json_out.getvalue())
    assert doc["ok"] is True
    assert doc["smoke"] is None
    assert doc["recovery"] is None
    assert doc["uart"] is None
    assert [c["name"] for c in doc["checks"]] == [
        "python_runtime",
        "usb_adapter",
        "amd_comgr",
        "firmware_cache",
        "device_lock",
        "pcie_slot",
    ]

    no_serial = _fake_usb_device(serial_number="")
    assert cli._format_usb_device(no_serial) == "Chestnut Dock at usb:1-2 (0xadd1:0x0001)"
    assert (
        cli._format_usb_device(serial_dev)
        == "Chestnut Dock at usb:1-2 (0xadd1:0x0001, serial 1a2b3c4d)"
    )


def test_device_lock_check_states_free_empty_dirty_and_in_use_passive_vs_smoke(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    lock_dir = tmp_path / "locks"
    device = _fake_usb_device(serial_number="locktest01")
    _install_runtime_passive_mocks(monkeypatch, tmp_path, usb_devices=())

    empty_doc = cli.run_doctor(allow_plugins=False).to_dict()
    checks_empty = empty_doc["checks"]
    assert isinstance(checks_empty, list)
    assert checks_empty[-1]["status"] == "ok"

    _install_runtime_passive_mocks(monkeypatch, tmp_path, usb_devices=(device,))
    prior = DeviceLock.acquire(device, lock_dir=lock_dir)
    prior.release(clean=False)

    dirty_out = io.StringIO()
    assert cli.main([], stdout=dirty_out, allow_plugins=False) == 0
    assert "[WARN] device_lock:" in dirty_out.getvalue()
    assert "chestnut-doctor --recover" in dirty_out.getvalue()

    owner_meta = DeviceLockMetadata(
        pid=4242,
        cmdline="python train_nanogpt.py",
        started_at=1000.0,
        location=device.location,
        dirty=True,
    )
    in_use_status = DeviceLockStatus(
        state=LockState.IN_USE,
        device_id=device.stable_id,
        location=device.location,
        lock_path=lock_dir / f"{device.stable_id}.lock",
        owner=owner_meta,
    )
    monkeypatch.setattr(cli, "inspect_device_lock", lambda *_a, **_k: in_use_status)

    passive_in_use = io.StringIO()
    assert cli.main(["--json"], stdout=passive_in_use, allow_plugins=False) == 0
    passive_doc = json.loads(passive_in_use.getvalue())
    passive_lock = next(c for c in passive_doc["checks"] if c["name"] == "device_lock")
    assert passive_lock["status"] == "warn"
    assert "pid 4242 (python train_nanogpt.py)" in passive_lock["summary"]

    smoke_called = False

    def unexpected_smoke(*, link_check: bool = False) -> cli.SmokeResult:
        del link_check
        nonlocal smoke_called
        smoke_called = True
        return cli.SmokeResult(status=cli.SmokeStatus.OK, summary="unexpected")

    hooks = replace(cli.runtime_doctor_hooks(), smoke_runner=unexpected_smoke)
    smoke_in_use = io.StringIO()
    assert cli.main(["--smoke", "--json"], stdout=smoke_in_use, hooks=hooks) == 1
    assert smoke_called is False
    smoke_doc = json.loads(smoke_in_use.getvalue())
    assert smoke_doc["ok"] is False
    assert smoke_doc["checks"][-1]["status"] == "fail"
    assert smoke_doc["smoke"] is None


def test_execution_order_prefetch_firmware_before_recover_reset_bridge_and_uart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    payloads, _usb_calls = _install_runtime_passive_mocks(
        monkeypatch,
        tmp_path,
        populate_firmware=False,
    )
    timeline: list[str] = []

    def recording_fetch(
        entry: FirmwareCatalogEntry | BootFirmwareCatalogEntry,
        *,
        cache_dir: str | Path | None = None,
        timeout: float = 30.0,
    ) -> bytes:
        del timeout
        target = tmp_path if cache_dir is None else Path(cache_dir)
        target.mkdir(parents=True, exist_ok=True)
        blob = payloads[entry.filename]
        (target / entry.filename).write_bytes(blob)
        timeline.append(f"fetch:{entry.filename}")
        return blob

    def recording_recover(*, reset_bridge: bool = False) -> RecoveryReport:
        timeline.append(f"recover:reset_bridge={reset_bridge}")
        return RecoveryReport(
            recovered=True,
            boot_state_before=BootState.AM_DIRTY,
            boot_state_after=BootState.AM_PARTIAL_BOOT_CANDIDATE,
            actions=(
                (RecoveryAction.BRIDGE_RESET, RecoveryAction.COLD_BOOT)
                if reset_bridge
                else (RecoveryAction.CLEARED_ROOT_ENTRIES, RecoveryAction.FLUSHED_TLBS)
            ),
            cleared_root_indices=() if reset_bridge else (162,),
            saved_scratch_reg5=0,
        )

    def recording_uart() -> str:
        timeline.append("uart")
        return "[ASM24] link Gen4 x4 ready\n[PSP] SOS alive\n"

    orig_discover = cli.discover_usb_devices

    def recording_discover() -> tuple[UsbDeviceInfo, ...]:
        timeline.append("discover_usb")
        return orig_discover()

    monkeypatch.setattr(cli, "load_cached_firmware_bytes", recording_fetch)
    monkeypatch.setattr(cli, "recover_device", recording_recover)
    monkeypatch.setattr(cli, "discover_debug_uarts", lambda: (Path("/dev/cu.usbserial-CHEST01"),))
    monkeypatch.setattr(cli, "read_debug_uart_snapshot", recording_uart)
    monkeypatch.setattr(cli, "discover_usb_devices", recording_discover)

    json_out = io.StringIO()
    assert (
        cli.main(
            ["--fetch-firmware", "--recover", "--uart", "--json"],
            stdout=json_out,
            allow_plugins=False,
        )
        == 0
    )
    assert len([item for item in timeline if item.startswith("fetch:")]) == 8
    assert timeline[8:] == ["recover:reset_bridge=False", "uart", "discover_usb"]

    doc = json.loads(json_out.getvalue())
    assert doc["ok"] is True
    assert doc["recovery"]["ok"] is True
    assert doc["recovery"]["actions"] == ["cleared_root_entries", "flushed_tlbs"]
    assert doc["recovery"]["cleared_root_indices"] == [162]
    assert doc["uart"]["ok"] is True
    assert doc["uart"]["port"] == "/dev/cu.usbserial-CHEST01"
    assert "Gen4 x4" in doc["uart"]["snapshot"]

    human_reset = io.StringIO()
    assert cli.main(["--reset-bridge", "--uart"], stdout=human_reset, allow_plugins=False) == 0
    rendered = human_reset.getvalue()
    assert "bridge_reset, cold_boot" in rendered
    assert "| [ASM24] link Gen4 x4 ready" in rendered


def test_uart_and_recovery_failures_report_remediation_and_skip_smoke(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_runtime_passive_mocks(monkeypatch, tmp_path)

    def fail_uart() -> str:
        msg = "No Chestnut debug UART (/dev/cu.usbserial-*) discovered"
        raise DebugUartError(msg)

    monkeypatch.setattr(cli, "discover_debug_uarts", lambda: ())
    monkeypatch.setattr(cli, "read_debug_uart_snapshot", fail_uart)
    uart_out = io.StringIO()
    assert cli.main(["--uart", "--json"], stdout=uart_out, allow_plugins=False) == 1
    uart_doc = json.loads(uart_out.getvalue())
    assert uart_doc["ok"] is False
    assert uart_doc["uart"]["ok"] is False
    assert "FT230X" in uart_doc["uart"]["remediation"]

    smoke_ran = False

    def fail_recover(*, reset_bridge: bool = False) -> RecoveryReport:
        del reset_bridge
        msg = "Compute HQD did not deactivate"
        raise DeviceRecoveryError(msg)

    def fail_busy(*, reset_bridge: bool = False) -> RecoveryReport:
        del reset_bridge
        dev_id = "usb-1-2"
        raise DeviceBusyError(dev_id, "usb:1-2", tmp_path / "usb-1-2.lock")

    def spy_open(**_kwargs: object) -> object:
        nonlocal smoke_ran
        smoke_ran = True
        msg = "should not open smoke after failed recovery"
        raise AssertionError(msg)

    monkeypatch.setattr(cli.MemoryContext, "open", spy_open)
    monkeypatch.setattr(cli, "recover_device", fail_recover)
    rec_out = io.StringIO()
    assert cli.main(["--recover", "--smoke", "--json"], stdout=rec_out, allow_plugins=False) == 1
    assert smoke_ran is False
    rec_doc = json.loads(rec_out.getvalue())
    assert rec_doc["ok"] is False
    assert rec_doc["recovery"]["ok"] is False
    assert "--reset-bridge" in rec_doc["recovery"]["remediation"]
    assert rec_doc["smoke"] is None

    monkeypatch.setattr(cli, "recover_device", fail_busy)
    busy_out = io.StringIO()
    assert cli.main(["--recover", "--json"], stdout=busy_out, allow_plugins=False) == 1
    busy_doc = json.loads(busy_out.getvalue())
    assert busy_doc["recovery"]["ok"] is False
    assert "Stop the owning process" in busy_doc["recovery"]["remediation"]


@dataclass
class _FakeRuntimeSmokeContext:
    discovery: AmdDiscovery
    clock_frequencies: tuple[AmdSmuClockFrequency, ...]
    corrupt_kernel_output: bool = False
    buffers: dict[int, bytearray] = field(default_factory=dict)
    freed: list[int] = field(default_factory=list)
    synchronized: bool = False
    closed: bool = False
    # Telemetry snapshots handed out in order; the last one repeats.
    snapshots: "list[DeviceTelemetry]" = field(default_factory=list)
    calls: list[str] = field(default_factory=list)
    close_error: Exception | None = None
    read_error: Exception | None = None

    def __enter__(self) -> Self:
        return self

    def _next_snapshot(self) -> "DeviceTelemetry":
        if not self.snapshots:
            return sample_device()
        return self.snapshots.pop(0) if len(self.snapshots) > 1 else self.snapshots[0]

    def read_telemetry(self) -> "DeviceTelemetry":
        self.calls.append("read_telemetry")
        if self.read_error is not None:
            raise self.read_error
        return self._next_snapshot()

    def clear_aer_errors(self) -> ChestnutDockTelemetry:
        # Like the real one: it reads the dock, clears what it read, and hands that back.
        self.calls.append("clear_aer_errors")
        return self._next_snapshot().dock

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: "TracebackType | None",
    ) -> None:
        del exc_type, exc, tb
        self.closed = True
        if self.close_error is not None:
            raise self.close_error

    def allocate(self, nbytes: int) -> int:
        va = 0x7000_0000_0000
        self.buffers[va] = bytearray(nbytes)
        return va

    def write_va(self, va: int, data: bytes) -> None:
        self.buffers[va][: len(data)] = data

    def read_va(self, va: int, nbytes: int) -> bytes:
        return bytes(self.buffers[va][:nbytes])

    def run_amd_custom_kernel(self, spec: "AmdCustomLaunchSpec") -> None:
        self.calls.append("workload")
        (target_va,) = struct.unpack("<Q", spec.kernargs)
        if self.corrupt_kernel_output:
            return
        buf = self.buffers[target_va]
        for tid in range(32):
            word = struct.unpack_from("<I", buf, tid * 4)[0]
            struct.pack_into("<I", buf, tid * 4, word ^ (CHESTNUT_SCRATCH5_MAGIC + tid))

    def synchronize(self) -> None:
        self.synchronized = True

    def free(self, va: int) -> None:
        self.buffers.pop(va)
        self.freed.append(va)


def test_standalone_runtime_smoke_verifies_4kib_round_trip_and_wave32_probe_kernel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_runtime_passive_mocks(monkeypatch, tmp_path)
    discovery = AmdDiscovery(
        vram_size=_FAKE_VRAM_BYTES,
        discovery_offset=0,
        version=4,
        base64=False,
        instances=(
            IpInstance(0, GC_HW_ID, 0, IpVersion(12, 0, 0), (0,)),
            IpInstance(0, MP0_HW_ID, 0, IpVersion(14, 0, 2), (0,)),
        ),
        arch="gfx1200",
    )
    clocks = (
        AmdSmuClockFrequency(AmdSmuClock.GFXCLK, _FAKE_GFXCLK_MHZ),
        AmdSmuClockFrequency(AmdSmuClock.UCLK, _FAKE_UCLK_MHZ),
    )

    good_ctx = _FakeRuntimeSmokeContext(discovery=discovery, clock_frequencies=clocks)
    monkeypatch.setattr(cli.MemoryContext, "open", lambda **_kw: good_ctx)

    ok_out = io.StringIO()
    assert cli.main(["--smoke", "--json"], stdout=ok_out, allow_plugins=False) == 0
    assert good_ctx.synchronized is True
    assert good_ctx.freed == [0x7000_0000_0000]
    assert good_ctx.closed is True

    ok_doc = json.loads(ok_out.getvalue())
    assert ok_doc["ok"] is True
    assert ok_doc["smoke"]["ok"] is True
    assert ok_doc["smoke"]["arch"] == "gfx1200"
    assert ok_doc["smoke"]["vram_bytes"] == _FAKE_VRAM_BYTES
    assert ok_doc["smoke"]["ip_versions"] == {"GC": "12.0.0", "MP0": "14.0.2"}
    assert ok_doc["smoke"]["clock_megahertz"] == {
        "gfxclk": _FAKE_GFXCLK_MHZ,
        "uclk": _FAKE_UCLK_MHZ,
    }

    bad_ctx = _FakeRuntimeSmokeContext(
        discovery=discovery,
        clock_frequencies=clocks,
        corrupt_kernel_output=True,
    )
    monkeypatch.setattr(cli.MemoryContext, "open", lambda **_kw: bad_ctx)
    bad_out = io.StringIO()
    assert cli.main(["--smoke", "--json"], stdout=bad_out, allow_plugins=False) == 1
    assert bad_ctx.freed == [0x7000_0000_0000]
    assert bad_ctx.closed is True
    bad_doc = json.loads(bad_out.getvalue())
    assert bad_doc["ok"] is False
    assert bad_doc["smoke"]["ok"] is False
    assert "diverged" in bad_doc["smoke"]["summary"]


def _telemetry_context(*snapshots: "DeviceTelemetry") -> _FakeRuntimeSmokeContext:
    return _FakeRuntimeSmokeContext(
        discovery=AmdDiscovery(
            vram_size=_FAKE_VRAM_BYTES,
            discovery_offset=0,
            version=4,
            base64=False,
            instances=(IpInstance(0, GC_HW_ID, 0, IpVersion(12, 0, 0), (0,)),),
            arch="gfx1200",
        ),
        clock_frequencies=(AmdSmuClockFrequency(AmdSmuClock.GFXCLK, _FAKE_GFXCLK_MHZ),),
        snapshots=list(snapshots),
    )


def _record_opens(
    monkeypatch: pytest.MonkeyPatch,
    ctx: _FakeRuntimeSmokeContext,
) -> list[dict[str, object]]:
    opens: list[dict[str, object]] = []

    def fake_open(**kwargs: object) -> _FakeRuntimeSmokeContext:
        opens.append(kwargs)
        return ctx

    monkeypatch.setattr(cli.MemoryContext, "open", fake_open)
    return opens


def _load_on_the_rig() -> "DeviceTelemetry":
    return sample_device(
        sample_dock(slot_link=RIG_SLOT),
        gpu=amd_smu_to_gpu_telemetry(sample_metrics("load")),
    )


def _codes(findings: list[dict[str, str]]) -> list[str]:
    return [finding["code"] for finding in findings]


def test_telemetry_flag_reads_once_without_pinning_clocks_and_reports_findings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_runtime_passive_mocks(monkeypatch, tmp_path)
    snapshot = _load_on_the_rig()
    ctx = _telemetry_context(snapshot)
    opens = _record_opens(monkeypatch, ctx)

    json_out = io.StringIO()
    assert cli.main(["--telemetry", "--json"], stdout=json_out, allow_plugins=False) == 0

    # Pinned clocks would make an idle card read as busy, so this open leaves them alone.
    assert opens == [{"timeout": 60.0, "high_performance": False, "transient": True}]
    assert ctx.calls == ["read_telemetry"]
    assert ctx.closed is True
    doc = json.loads(json_out.getvalue())
    assert doc["ok"] is True
    assert doc["smoke"] is None
    telemetry = doc["telemetry"]
    assert telemetry["ok"] is True
    assert telemetry["status"] == "ok"
    assert telemetry["summary"] == snapshot.summary()
    assert telemetry["readings"] == snapshot.to_dict()
    assert telemetry["readings"]["gpu"]["power_w"] == pytest.approx(131.0)
    assert _codes(telemetry["findings"]) == ["slot_link_downgraded", "power_limited"]
    assert telemetry["link_errors_cleared"] is False
    assert telemetry["link_errors_before_clear"] == []
    # The raw SMU table holds the card's serial number; it must never reach a report.
    assert "a0a1a2a3a4a5a6a7" not in json_out.getvalue()
    assert '"raw"' not in json_out.getvalue()

    human_out = io.StringIO()
    assert cli.main(["--telemetry"], stdout=human_out, allow_plugins=False) == 0
    human = human_out.getvalue()
    assert f"[OK]   telemetry: {snapshot.summary()}" in human
    assert "       | USB: SuperSpeedPlus 10/20 Gbps (dock firmware 8516b768-CLEAN)" in human
    assert "       | Bridge: PCIe link up (state 0x78)" in human
    assert "       | Slot: card present, link Gen3 x2 of Gen3 x4; card link Gen5 x16" in human
    assert (
        "       | GPU: 131 W of 132 W limit; edge 45 C, hotspot 63 C, memory 63 C; "
        "93% busy, memory 38% busy; 2421 MHz, memory 1739 MHz; fan 14% (237 rpm)"
    ) in human
    assert "       | VRAM: 1.00 GiB allocated, 0.50 GiB cached, 16.00 GiB total" in human
    assert "       | Link errors: none logged" in human
    assert "       | note: Slot link trained at Gen3 x2 of a possible Gen3 x4" in human
    assert "       | note: GPU is drawing 131 W of its 132 W power limit" in human


def test_telemetry_findings_set_the_status_and_the_exit_code(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_runtime_passive_mocks(monkeypatch, tmp_path)

    slow_cable = sample_device(sample_dock(usb_speed=UsbLinkSpeed.HIGH_480M))
    _record_opens(monkeypatch, _telemetry_context(slow_cable))
    warn_out = io.StringIO()
    assert cli.main(["--telemetry"], stdout=warn_out, allow_plugins=False) == 0
    warned = warn_out.getvalue()
    assert f"[WARN] telemetry: {slow_cable.summary()} | attention: usb_not_superspeed" in warned
    assert "       | warning: USB link negotiated High Speed 480 Mbps (USB 2.0)" in warned
    assert "       |   fix: Use the dock's primary USB-C port" in warned

    lost_packets = sample_device(
        sample_dock(slot_aer=sample_aer(correctable=BAD_TLP, uncorrectable=COMPLETION_TIMEOUT))
    )
    _record_opens(monkeypatch, _telemetry_context(lost_packets))
    fail_out = io.StringIO()
    assert cli.main(["--telemetry", "--json"], stdout=fail_out, allow_plugins=False) == 1
    failed = json.loads(fail_out.getvalue())
    assert failed["ok"] is False
    assert failed["telemetry"]["ok"] is False
    assert failed["telemetry"]["status"] == "fail"
    assert _codes(failed["telemetry"]["findings"]) == ["pci_link_errors"]
    assert failed["telemetry"]["summary"].endswith(" | attention: pci_link_errors")

    human_fail = io.StringIO()
    assert cli.main(["--telemetry"], stdout=human_fail, allow_plugins=False) == 1
    assert "       | error: PCIe link errors logged since the last clear" in human_fail.getvalue()
    assert "Link errors: none logged" not in human_fail.getvalue()


_OWNER = DeviceLockMetadata(
    pid=4242,
    cmdline="python train_nanogpt.py",
    started_at=1000.0,
    location="usb:1-2",
    dirty=True,
)


def _busy_device(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    answer: "Callable[[], SmiSnapshot | None]",
) -> tuple[list[dict[str, object]], list[tuple[Path, float]]]:
    """Set up a device another process holds; ``answer`` is what it says when asked."""
    device = _fake_usb_device(serial_number="busy01")
    _install_runtime_passive_mocks(monkeypatch, tmp_path, usb_devices=(device,))
    lock_path = tmp_path / "locks" / f"{device.stable_id}.lock"
    busy = DeviceLockStatus(
        state=LockState.IN_USE,
        device_id=device.stable_id,
        location=device.location,
        lock_path=lock_path,
        owner=_OWNER,
    )
    monkeypatch.setattr(cli, "inspect_device_lock", lambda *_a, **_k: busy)
    opens: list[dict[str, object]] = []
    asked: list[tuple[Path, float]] = []

    def refuse(**kwargs: object) -> object:
        opens.append(kwargs)
        raise DeviceBusyError(device.stable_id, device.location, lock_path, _OWNER)

    def ask(path: Path, *, timeout: float) -> SmiSnapshot | None:
        asked.append((path, timeout))
        return answer()

    monkeypatch.setattr(cli.MemoryContext, "open", refuse)
    monkeypatch.setattr(cli, "ask_owner", ask)
    return opens, asked


def _owners_snapshot(**changes: object) -> SmiSnapshot:
    taken = snapshot_from_telemetry(
        _load_on_the_rig(),
        source=SnapshotSource.from_lock(_OWNER),
        taken_at=time.time() - 0.3,
        request_ns=7,
    )
    return replace(taken, **changes)


def test_telemetry_of_a_busy_device_is_read_through_the_process_that_owns_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    shared = _owners_snapshot()
    opens, asked = _busy_device(monkeypatch, tmp_path, lambda: shared)

    out = io.StringIO()
    assert cli.main(["--telemetry", "--json"], stdout=out, allow_plugins=False) == 0

    doc = json.loads(out.getvalue())
    # Opened as a reader that only takes one reading, so a job starting now waits for it.
    assert opens == [{"timeout": 60.0, "high_performance": False, "transient": True}]
    assert asked == [(tmp_path / "locks" / "busy01.lock", 2.0)]
    lock = next(check for check in doc["checks"] if check["name"] == "device_lock")
    assert lock["status"] == "warn"
    assert "pid 4242 (python train_nanogpt.py)" in lock["summary"]
    telemetry = doc["telemetry"]
    assert telemetry["status"] == "ok"
    assert telemetry["summary"].startswith(_load_on_the_rig().summary())
    assert "read by process 4242 (python train_nanogpt.py), 0." in telemetry["summary"]
    assert telemetry["readings"] == shared.readings
    assert _codes(telemetry["findings"]) == [finding.code.value for finding in shared.findings]
    assert "slot_link_downgraded" in _codes(telemetry["findings"])
    assert telemetry["source"] == {
        "pid": 4242,
        "cmdline": "python train_nanogpt.py",
        "taken_at": shared.taken_at,
        "answered": True,
    }

    human = io.StringIO()
    cli.main(["--telemetry"], stdout=human, allow_plugins=False)
    assert "read by process 4242 (python train_nanogpt.py)" in human.getvalue()


def test_telemetry_says_when_the_owner_only_had_an_older_reading(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    stale = _owners_snapshot(unanswered=True, taken_at=time.time() - 30.0, findings=())
    _busy_device(monkeypatch, tmp_path, lambda: stale)

    out = io.StringIO()
    assert cli.main(["--telemetry", "--json"], stdout=out, allow_plugins=False) == 0

    telemetry = json.loads(out.getvalue())["telemetry"]
    assert telemetry["status"] == "warn"
    assert "it did not answer this request" in telemetry["summary"]
    assert re.search(r", 3\d\.\d s ago", telemetry["summary"])
    assert telemetry["source"]["answered"] is False


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        (
            {"readings": None, "unanswered": True},
            "process 4242 (python train_nanogpt.py) holds the device and did not answer",
        ),
        (
            {"readings": None, "error": "StreamCaptureError: capturing a graph"},
            "could not read its telemetry: StreamCaptureError: capturing a graph",
        ),
    ],
)
def test_telemetry_fails_plainly_when_the_owner_gives_no_reading(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    changes: dict[str, object],
    said: str,
) -> None:
    _busy_device(monkeypatch, tmp_path, lambda: _owners_snapshot(**changes))

    out = io.StringIO()
    assert cli.main(["--telemetry", "--json"], stdout=out, allow_plugins=False) == 1

    telemetry = json.loads(out.getvalue())["telemetry"]
    assert telemetry["status"] == "fail"
    assert said in telemetry["summary"]
    assert ("did not answer" in telemetry["summary"]) is ("error" not in changes)
    assert telemetry["readings"] is None
    assert telemetry["remediation"]


def test_telemetry_reads_the_device_itself_when_the_owner_leaves_while_asked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    opens, asked = _busy_device(monkeypatch, tmp_path, lambda: None)
    snapshot = _load_on_the_rig()
    refuse = cli.MemoryContext.open
    ctx = _telemetry_context(snapshot)

    def open_once_free(**kwargs: object) -> object:
        if not opens:
            return cast("Callable[..., object]", refuse)(**kwargs)
        opens.append(kwargs)
        return ctx

    monkeypatch.setattr(cli.MemoryContext, "open", open_once_free)

    result = cli.run_telemetry_check()

    assert (len(opens), len(asked)) == (2, 1)
    assert result.readings == snapshot
    assert result.shared is None


def test_telemetry_gives_up_when_the_device_keeps_changing_hands(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    opens, asked = _busy_device(monkeypatch, tmp_path, lambda: None)

    result = cli.run_telemetry_check(owner_timeout=0.5)

    assert (len(opens), len(asked)) == (2, 2)
    assert asked[0][1] == 0.5
    assert result.status is cli.CheckStatus.FAIL
    assert "pid 4242" in result.summary
    assert result.shared is None


def test_smoke_still_refuses_a_busy_device(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    opens, asked = _busy_device(monkeypatch, tmp_path, _owners_snapshot)

    out = io.StringIO()
    assert cli.main(["--smoke", "--telemetry", "--json"], stdout=out, allow_plugins=False) == 1

    doc = json.loads(out.getvalue())
    assert (opens, asked) == ([], [])
    assert doc["telemetry"] is None
    assert doc["checks"][-1]["status"] == "fail"
    assert "pid 4242 (python train_nanogpt.py)" in doc["checks"][-1]["summary"]


def test_telemetry_alone_does_not_need_the_kernel_compiler(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_runtime_passive_mocks(monkeypatch, tmp_path)

    def no_compiler(*_args: object, **_kwargs: object) -> bytes:
        msg = "libamd_comgr not found"
        raise cli.CompileError(msg)

    monkeypatch.setattr(cli, "compile_hip", no_compiler)
    ctx = _telemetry_context()
    _record_opens(monkeypatch, ctx)

    out = io.StringIO()
    assert cli.main(["--telemetry", "--json"], stdout=out, allow_plugins=False) == 1

    doc = json.loads(out.getvalue())
    assert [check["status"] for check in doc["checks"] if check["name"] == "amd_comgr"] == ["fail"]
    # Reading sensors compiles nothing, so the missing compiler does not hide them.
    assert ctx.calls == ["read_telemetry"]
    assert doc["telemetry"]["status"] == "ok"

    # The smoke run does need it; with the smoke skipped, the reading is taken on its own.
    ctx.calls.clear()
    both = io.StringIO()
    assert cli.main(["--smoke", "--telemetry", "--json"], stdout=both, allow_plugins=False) == 1
    both_doc = json.loads(both.getvalue())
    assert both_doc["smoke"] is None
    assert ctx.calls == ["read_telemetry"]
    assert both_doc["telemetry"]["link_errors_cleared"] is False


@dataclass
class _DockOnlySession(SimAsm24Fabric):
    closed: bool = False

    @override
    def close(self) -> None:
        self.closed = True


def _dock_with_an_empty_slot() -> _DockOnlySession:
    session = _DockOnlySession(xdata={0xB450: bytes((0x10, 0, 0, 0)), 0xA800: bytes(4)})
    session.xdata[0xB410] = bytes((0x1B, 0x21, 0x24, 0x64)) + bytes(12)
    add_hop(
        session,
        0,
        vendor_id=ASM_VENDOR,
        device_id=ASM_DEVICE,
        secondary_bus=1,
        cap=(1, 1),
        sta=(1, 1),
        port_type=PORT_UPSTREAM,
    )
    add_hop(
        session,
        1,
        vendor_id=ASM_VENDOR,
        device_id=ASM_DEVICE,
        secondary_bus=2,
        cap=(3, 4),
        sta=(1, 0),
        port_type=PORT_DOWNSTREAM,
        slot=True,
        dll_active=False,
    )
    return session


def _rig_usb_device() -> UsbDeviceInfo:
    return UsbDeviceInfo(
        vendor_id=0x3801,
        product_id=0x0001,
        bus_number=1,
        device_address=2,
        product="custom 8516b768-CLEAN",
        serial_number="nocard01",
        port_path=(1, 2),
        usb_speed=UsbLinkSpeed.SUPER_PLUS_10G_20G,
    )


def test_telemetry_falls_back_to_the_dock_alone_when_no_card_can_be_opened(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    device = _rig_usb_device()
    _install_runtime_passive_mocks(monkeypatch, tmp_path, usb_devices=(device,))

    def no_card(**_kwargs: object) -> _FakeRuntimeSmokeContext:
        msg = "No matching PCI endpoint discovered (base_class=3, vendor_id=None, device_id=None)"
        raise PciTopologyError(msg)

    monkeypatch.setattr(cli.MemoryContext, "open", no_card)
    session = _dock_with_an_empty_slot()
    opened: list[UsbDeviceInfo] = []

    def open_session(selected: UsbDeviceInfo) -> _DockOnlySession:
        opened.append(selected)
        return session

    monkeypatch.setattr(cli, "open_usb_session", open_session)

    out = io.StringIO()
    assert cli.main(["--telemetry", "--json"], stdout=out, allow_plugins=False) == 1

    telemetry = json.loads(out.getvalue())["telemetry"]
    assert opened == [device]
    assert session.closed is True
    # Looking at a dock that may hold no card must not configure anything on it.
    assert session.writes == []
    assert telemetry["status"] == "fail"
    assert telemetry["summary"].startswith(
        "GPU could not be opened: No matching PCI endpoint discovered"
    )
    assert telemetry["summary"].endswith(
        " | dock: USB SuperSpeedPlus 10/20 Gbps | slot link down | GPU metrics unavailable"
    )
    readings = telemetry["readings"]
    assert readings["gpu"] is None
    assert "No matching PCI endpoint discovered" in readings["gpu_unavailable_reason"]
    assert readings["vram_total_bytes"] == 0
    assert readings["dock"]["fabric"]["slot_state"] == SlotState.LINK_DOWN.value
    assert readings["dock"]["bridge"]["link_up"] is False
    assert _codes(telemetry["findings"]) == [
        "bridge_link_down",
        "slot_link_down",
        "gpu_metrics_unavailable",
    ]
    assert "seated" in telemetry["remediation"]
    # The lock is handed back, and nothing was changed that would call for a recovery.
    status = cli.inspect_device_lock(device, lock_dir=tmp_path / "locks")
    assert status.state is LockState.FREE

    human_out = io.StringIO()
    assert cli.main(["--telemetry"], stdout=human_out, allow_plugins=False) == 1
    human = human_out.getvalue()
    assert "[FAIL] telemetry: GPU could not be opened" in human
    assert "       | Slot: link down" in human
    assert "       | GPU: not read (the GPU could not be opened" in human
    assert "VRAM:" not in human


def test_an_empty_slot_tells_the_user_to_seat_a_card_once_per_place(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    device = _rig_usb_device()
    _install_runtime_passive_mocks(monkeypatch, tmp_path, usb_devices=(device,))

    def link_down(**_kwargs: object) -> _FakeRuntimeSmokeContext:
        raise PcieLinkError(0x00)

    monkeypatch.setattr(cli.MemoryContext, "open", link_down)
    monkeypatch.setattr(cli, "open_usb_session", lambda _selected: _dock_with_an_empty_slot())

    smoke_out = io.StringIO()
    assert cli.main(["--smoke", "--json"], stdout=smoke_out, allow_plugins=False) == 1
    smoke = json.loads(smoke_out.getvalue())["smoke"]
    assert smoke["summary"] == "PCIe link not up (LTSSM=0x00)"
    assert smoke["remediation"] == cli._NO_CARD_REMEDIATION
    assert smoke["remediation"].startswith(CARD_SEATED_ADVICE)

    # The telemetry view already gives the advice as its fix, so the error it quotes must
    # not carry it as well.
    human_out = io.StringIO()
    assert cli.main(["--telemetry"], stdout=human_out, allow_plugins=False) == 1
    human = human_out.getvalue()
    telemetry_line = next(line for line in human.splitlines() if "] telemetry:" in line)
    assert "GPU could not be opened: PCIe link not up (LTSSM=0x00) |" in telemetry_line
    assert CARD_SEATED_ADVICE not in telemetry_line
    assert f"       Fix: {cli._NO_CARD_REMEDIATION}" in human


def test_plain_doctor_fails_on_an_empty_slot_and_leaves_the_lock_as_it_found_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    device = _rig_usb_device()
    _install_runtime_passive_mocks(monkeypatch, tmp_path, usb_devices=(device,))
    sessions: list[_DockOnlySession] = []

    def open_session(_selected: UsbDeviceInfo) -> _DockOnlySession:
        sessions.append(_dock_with_an_empty_slot())
        return sessions[-1]

    monkeypatch.setattr(cli, "open_usb_session", open_session)

    out = io.StringIO()
    assert cli.main([], stdout=out, allow_plugins=False) == 1
    human = out.getvalue()
    assert "[FAIL] pcie_slot: link down | " in human
    assert "The dock's slot link is down; no card is answering" in human
    assert f"       Fix: {CARD_SEATED_ADVICE}\n" in human
    assert "Quickstart" not in human
    # Looking needs the dock alone: nothing written, the session closed, the lock clean.
    assert [session.writes for session in sessions] == [[]]
    assert sessions[0].closed is True
    lock_dir = tmp_path / "locks"
    assert cli.inspect_device_lock(device, lock_dir=lock_dir).state is LockState.FREE

    json_out = io.StringIO()
    assert cli.main(["--json"], stdout=json_out, allow_plugins=False) == 1
    slot = json.loads(json_out.getvalue())["checks"][-1]
    assert (slot["name"], slot["status"], slot["remediation"]) == (
        "pcie_slot",
        "fail",
        CARD_SEATED_ADVICE,
    )

    # A crash marker left by an earlier job is neither cleared nor added to by looking.
    crashed = DeviceLock.acquire(device, lock_dir=lock_dir)
    crashed.update_saved_scratch_reg5(0x0340_0000)
    crashed.release(clean=False)
    assert cli.main([], stdout=io.StringIO(), allow_plugins=False) == 1
    dirty = cli.inspect_device_lock(device, lock_dir=lock_dir)
    assert dirty.state is LockState.DIRTY
    assert dirty.owner is not None
    assert dirty.owner.saved_scratch_reg5 == 0x0340_0000


def test_plain_doctor_reports_a_seated_card_and_still_prints_the_quickstart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_runtime_passive_mocks(monkeypatch, tmp_path, usb_devices=(_rig_usb_device(),))

    out = io.StringIO()
    assert cli.main([], stdout=out, allow_plugins=False) == 0
    human = out.getvalue()
    assert "[OK]   pcie_slot: card present, link Gen3 x4; card link Gen3 x4 of Gen4 x16\n" in human
    assert "Quickstart:" in human


_RTX_4090_TEXT = (
    "The card in the dock is an NVIDIA card (vendor 0x10DE, device 0x2684) at 0000:02:00.0. "
    "This context is the AMD card's; PyTorch opens this "
    "card through `chestnut_runtime.open_card_context`, CUDA kernels run on it through "
    "`chestnut_runtime.nv_context.NvContext`, and `chestnut-smi` reads its telemetry."
)


def _with_an_rtx_4090(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    device_id: int = 0x2684,
) -> list[SimDockSession]:
    """Put the RTX 4090 the rig saw in the dock, for the real open path and the dock reads.

    ``device_id`` puts another NVIDIA card in its place.
    """
    device = _rig_usb_device()
    _install_runtime_passive_mocks(monkeypatch, tmp_path, usb_devices=(device,))
    sessions: list[SimDockSession] = []

    def open_session(_selected: UsbDeviceInfo) -> SimDockSession:
        sessions.append(nvidia_rtx4090_dock_session(device_id))
        return sessions[-1]

    monkeypatch.setattr(cli, "open_usb_session", open_session)
    monkeypatch.setattr(memory_context_module, "open_usb_session", open_session)
    monkeypatch.setattr(memory_context_module, "discover_usb_devices", lambda: (device,))
    monkeypatch.setattr("chestnut_pci.usb.discover_usb_devices", lambda: (device,))
    return sessions


def _nothing_reached_the_card(sessions: list[SimDockSession]) -> bool:
    return all(bus != 2 for session in sessions for bus, *_ in session.writes)


def test_telemetry_names_an_unsupported_card_and_still_reads_the_dock(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sessions = _with_an_rtx_4090(monkeypatch, tmp_path)

    out = io.StringIO()
    assert cli.main(["--telemetry", "--json"], stdout=out, allow_plugins=False) == 1
    telemetry = json.loads(out.getvalue())["telemetry"]
    assert telemetry["status"] == "fail"
    assert telemetry["summary"] == (
        f"{_RTX_4090_TEXT} The card was left as it was found. | dock: USB SuperSpeedPlus "
        "10/20 Gbps | slot Gen3 x2 of Gen3 x4 | GPU metrics unavailable"
    )
    assert telemetry["remediation"] == UNSUPPORTED_CARD_ADVICE
    endpoint = telemetry["readings"]["dock"]["fabric"]["hops"][-1]
    assert (endpoint["vendor_id"], endpoint["device_id"]) == (0x10DE, 0x2684)
    assert _nothing_reached_the_card(sessions)
    assert all(session.closed for session in sessions)

    human_out = io.StringIO()
    assert cli.main(["--telemetry"], stdout=human_out, allow_plugins=False) == 1
    human = human_out.getvalue()
    assert f"[FAIL] telemetry: {_RTX_4090_TEXT}" in human
    assert "       | Slot: card present, link Gen3 x2 of Gen3 x4; card link Gen3 x2 of" in human
    assert "       | GPU: not read (the card in the dock is not supported)\n" in human
    assert human.count(_RTX_4090_TEXT) == 1
    assert f"       Fix: {UNSUPPORTED_CARD_ADVICE}\n" in human
    assert CARD_SEATED_ADVICE not in human
    assert "--recover" not in human
    assert _nothing_reached_the_card(sessions)
    lock_dir = tmp_path / "locks"
    assert cli.inspect_device_lock(_rig_usb_device(), lock_dir=lock_dir).state is LockState.FREE


def test_smi_hands_an_rtx_4090_to_its_telemetry_path_without_touching_the_card(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sessions = _with_an_rtx_4090(monkeypatch, tmp_path)
    handed: list[UsbDeviceInfo] = []

    def hold(device: UsbDeviceInfo) -> smi.NvidiaCard:
        handed.append(device)
        raise _HandedOverError

    with pytest.raises(_HandedOverError):
        smi.run(
            [],
            read=smi.read_snapshot,
            out=lambda _text: None,
            err=lambda _text: None,
            sleep=lambda _seconds: None,
            now=lambda: 1_800_000_000.0,
            nvidia=hold,
        )

    assert handed == [_rig_usb_device()]
    assert _nothing_reached_the_card(sessions)
    assert all(session.closed for session in sessions)
    lock_dir = tmp_path / "locks"
    assert cli.inspect_device_lock(_rig_usb_device(), lock_dir=lock_dir).state is LockState.FREE


class _HandedOverError(Exception):
    pass


def test_smi_names_another_nvidia_card_and_every_card_that_is_supported(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sessions = _with_an_rtx_4090(monkeypatch, tmp_path, device_id=0x1E07)
    out: list[str] = []
    err: list[str] = []

    code = smi.run(
        [],
        read=smi.read_snapshot,
        out=out.append,
        err=err.append,
        sleep=lambda _seconds: None,
        now=lambda: 1_800_000_000.0,
    )

    assert code == 9
    assert out == []
    assert "".join(err) == (
        "The card in the dock is an NVIDIA card (vendor 0x10DE, device 0x1E07) at 0000:02:00.0, "
        "which Chestnut does not support: it needs an AMD card (RDNA3 or later) or an NVIDIA card "
        "(Ampere, the RTX 30 series, or later). The "
        "card was left as it was found. "
        "| dock: USB SuperSpeedPlus 10/20 Gbps | slot Gen3 x2 of Gen3 x4 | GPU metrics "
        f"unavailable\n{UNSUPPORTED_CARD_ADVICE}\n"
    )
    assert _nothing_reached_the_card(sessions)


def test_smoke_says_the_card_is_not_supported_and_which_one_is(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sessions = _with_an_rtx_4090(monkeypatch, tmp_path)

    out = io.StringIO()
    assert cli.main(["--smoke", "--json"], stdout=out, allow_plugins=False) == 1
    smoke = json.loads(out.getvalue())["smoke"]
    assert smoke["summary"] == f"{_RTX_4090_TEXT} The card was left as it was found."
    assert smoke["remediation"] == UNSUPPORTED_CARD_ADVICE
    assert _nothing_reached_the_card(sessions)

    # The same advice when the bridges could not be put back either.
    refusal = UnsupportedCardError(PciBdf(2, 0, 0), PciIdentity(0x10DE, 0x2684))
    rollback = PciRollbackError(refusal, (PcieLinkError(0x00),))
    assert cli.smoke_failure_remediation(rollback, "other") == UNSUPPORTED_CARD_ADVICE
    assert cli.smoke_failure_remediation(RuntimeError("x"), "other") == "other"


def test_plain_doctor_fails_the_slot_for_an_unsupported_card(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sessions = _with_an_rtx_4090(monkeypatch, tmp_path)

    out = io.StringIO()
    assert cli.main([], stdout=out, allow_plugins=False) == 1
    human = out.getvalue()
    assert (
        f"[FAIL] pcie_slot: {_RTX_4090_TEXT} | card present, link Gen3 x2 of Gen3 x4; "
        "card link Gen3 x2 of Gen4 x16"
    ) in human
    assert f"       Fix: {UNSUPPORTED_CARD_ADVICE}\n" in human
    assert "Quickstart" not in human
    assert [session.writes for session in sessions] == [[]]

    json_out = io.StringIO()
    assert cli.main(["--json"], stdout=json_out, allow_plugins=False) == 1
    slot = json.loads(json_out.getvalue())["checks"][-1]
    assert (slot["name"], slot["status"], slot["remediation"]) == (
        "pcie_slot",
        "fail",
        UNSUPPORTED_CARD_ADVICE,
    )


def test_plain_doctor_cannot_name_a_card_behind_unnumbered_bridges(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sessions = _with_an_rtx_4090(monkeypatch, tmp_path)

    def cold_dock(_selected: UsbDeviceInfo) -> SimDockSession:
        sessions.append(nvidia_rtx4090_dock_session())
        # Bus numbers as a dock leaves them at power-up: nothing past bus 0 is reachable.
        sessions[-1].functions[0][0x18:0x1B] = bytes(3)
        return sessions[-1]

    monkeypatch.setattr(cli, "open_usb_session", cold_dock)

    out = io.StringIO()
    assert cli.main([], stdout=out, allow_plugins=False) == 0
    assert "[OK]   pcie_slot: not enumerated since the dock powered up | " in out.getvalue()
    assert [session.writes for session in sessions] == [[]]


def test_plain_doctor_does_not_look_at_the_slot_of_a_device_a_job_holds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _busy_device(monkeypatch, tmp_path, _owners_snapshot)

    def must_not_open(_selected: UsbDeviceInfo) -> _DockOnlySession:
        msg = "the plain doctor opened a device another process holds"
        raise AssertionError(msg)

    monkeypatch.setattr(cli, "open_usb_session", must_not_open)

    out = io.StringIO()
    assert cli.main(["--json"], stdout=out, allow_plugins=False) == 0
    slot = json.loads(out.getvalue())["checks"][-1]
    assert slot["name"] == "pcie_slot"
    assert slot["status"] == "ok"
    assert slot["summary"].startswith("Not inspected: ")
    assert "in use by pid 4242 (python train_nanogpt.py)" in slot["summary"]


def test_plain_doctor_says_so_when_it_cannot_open_the_dock_to_look(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    device = _rig_usb_device()
    _install_runtime_passive_mocks(monkeypatch, tmp_path, usb_devices=(device,))

    def no_session(_selected: UsbDeviceInfo) -> _DockOnlySession:
        operation = "libusb_open"
        raise LibUsbError(operation, -4)

    monkeypatch.setattr(cli, "open_usb_session", no_session)

    out = io.StringIO()
    assert cli.main(["--json"], stdout=out, allow_plugins=False) == 1
    slot = json.loads(out.getvalue())["checks"][-1]
    assert slot["name"] == "pcie_slot"
    assert slot["status"] == "fail"
    assert slot["summary"].startswith("The dock could not be opened to look at its slot: ")
    assert cli.inspect_device_lock(device, lock_dir=tmp_path / "locks").state is LockState.FREE


def test_telemetry_says_so_when_neither_the_card_nor_the_dock_can_be_read(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    device = _rig_usb_device()
    _install_runtime_passive_mocks(monkeypatch, tmp_path, usb_devices=(device,))

    def no_card(**_kwargs: object) -> _FakeRuntimeSmokeContext:
        msg = "PCIe link is down"
        raise cli.ChestnutError(msg)

    def no_session(_selected: UsbDeviceInfo) -> _DockOnlySession:
        operation = "libusb_open"
        raise LibUsbError(operation, -4)

    monkeypatch.setattr(cli.MemoryContext, "open", no_card)
    monkeypatch.setattr(cli, "open_usb_session", no_session)

    out = io.StringIO()
    assert cli.main(["--telemetry", "--json"], stdout=out, allow_plugins=False) == 1

    telemetry = json.loads(out.getvalue())["telemetry"]
    assert telemetry["status"] == "fail"
    assert telemetry["readings"] is None
    assert telemetry["findings"] == []
    assert "GPU could not be opened: PCIe link is down" in telemetry["summary"]
    assert "the dock could not be inspected either: " in telemetry["summary"]
    assert "libusb_open" in telemetry["summary"]
    assert cli.inspect_device_lock(device, lock_dir=tmp_path / "locks").state is LockState.FREE


def test_telemetry_keeps_its_readings_when_closing_the_device_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_runtime_passive_mocks(monkeypatch, tmp_path)
    snapshot = sample_device()
    ctx = _telemetry_context(snapshot)
    ctx.close_error = cli.ChestnutError("ring teardown timed out")
    _record_opens(monkeypatch, ctx)

    def unexpected_session(_selected: UsbDeviceInfo) -> _DockOnlySession:
        msg = "the dock-only fallback must not run once the card was read"
        raise AssertionError(msg)

    monkeypatch.setattr(cli, "open_usb_session", unexpected_session)

    out = io.StringIO()
    assert cli.main(["--telemetry", "--json"], stdout=out, allow_plugins=False) == 1

    telemetry = json.loads(out.getvalue())["telemetry"]
    assert telemetry["status"] == "fail"
    assert telemetry["readings"] == snapshot.to_dict()
    assert telemetry["summary"] == (
        f"{snapshot.summary()} | closing the device failed: ring teardown timed out"
    )
    assert "chestnut-doctor --recover" in telemetry["remediation"]


def test_smoke_adds_one_telemetry_line_and_leaves_the_link_error_flags_alone(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_runtime_passive_mocks(monkeypatch, tmp_path)
    snapshot = _load_on_the_rig()
    ctx = _telemetry_context(snapshot)
    opens = _record_opens(monkeypatch, ctx)

    out = io.StringIO()
    assert cli.main(["--smoke", "--json"], stdout=out, allow_plugins=False) == 0

    doc = json.loads(out.getvalue())
    # Sticky flags are evidence of an earlier fault; a plain smoke run must not erase them.
    assert ctx.calls == ["workload", "read_telemetry"]
    assert opens == [{"timeout": 60.0, "high_performance": True}]
    assert doc["smoke"]["telemetry_summary"] == snapshot.summary()
    assert doc["telemetry"] is None

    human_out = io.StringIO()
    assert cli.main(["--smoke"], stdout=human_out, allow_plugins=False) == 0
    human = human_out.getvalue()
    assert f"       | telemetry: {snapshot.summary()}" in human
    assert "] telemetry:" not in human


def test_smoke_with_telemetry_reports_old_link_errors_then_clears_and_watches_the_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_runtime_passive_mocks(monkeypatch, tmp_path)
    # The earlier snapshot carries a second finding, which is not a link error to hand on.
    before = sample_device(
        sample_dock(slot_link=RIG_SLOT, slot_aer=sample_aer(correctable=BAD_TLP))
    )
    after = _load_on_the_rig()
    ctx = _telemetry_context(before, after)
    _record_opens(monkeypatch, ctx)

    out = io.StringIO()
    assert cli.main(["--smoke", "--telemetry", "--json"], stdout=out, allow_plugins=False) == 0

    # Clear what is already latched (which reports it), run, then read what the run logged.
    assert ctx.calls == ["clear_aer_errors", "workload", "read_telemetry"]
    doc = json.loads(out.getvalue())
    telemetry = doc["telemetry"]
    assert doc["smoke"]["ok"] is True
    assert telemetry["status"] == "ok"
    assert telemetry["readings"] == after.to_dict()
    assert telemetry["link_errors_cleared"] is True
    assert _codes(telemetry["link_errors_before_clear"]) == ["pci_link_errors"]
    assert "Bad TLP" in telemetry["link_errors_before_clear"][0]["summary"]
    assert _codes(telemetry["findings"]) == ["slot_link_downgraded", "power_limited"]

    ctx = _telemetry_context(before, after)
    _record_opens(monkeypatch, ctx)
    human_out = io.StringIO()
    assert cli.main(["--smoke", "--telemetry"], stdout=human_out, allow_plugins=False) == 0
    human = human_out.getvalue()
    assert f"[OK]   telemetry: {after.summary()}" in human
    assert "       | Link errors before this run (now cleared): 0000:01:00.0 (Bad TLP)" in human
    assert "       | Link errors during this run: none logged" in human
    # With its own section below, the smoke line does not repeat the summary.
    assert "       | telemetry:" not in human


def test_smoke_with_telemetry_warns_about_link_errors_logged_during_the_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_runtime_passive_mocks(monkeypatch, tmp_path)
    clean = sample_device()
    noisy = sample_device(sample_dock(slot_aer=sample_aer(correctable=BAD_TLP)))
    _record_opens(monkeypatch, _telemetry_context(clean, noisy))

    human_out = io.StringIO()
    assert cli.main(["--smoke", "--telemetry"], stdout=human_out, allow_plugins=False) == 0

    human = human_out.getvalue()
    assert "[WARN] telemetry:" in human
    assert "       | Link errors before this run (now cleared): none logged" in human
    assert (
        "       | warning: PCIe link errors logged since the last clear: 0000:01:00.0 (Bad TLP)"
        in human
    )
    assert "Link errors during this run: none logged" not in human


def test_failed_smoke_with_telemetry_says_the_reading_was_not_taken(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_runtime_passive_mocks(monkeypatch, tmp_path)
    ctx = _telemetry_context()
    ctx.corrupt_kernel_output = True
    _record_opens(monkeypatch, ctx)

    out = io.StringIO()
    assert cli.main(["--smoke", "--telemetry", "--json"], stdout=out, allow_plugins=False) == 1

    doc = json.loads(out.getvalue())
    assert doc["smoke"]["ok"] is False
    assert doc["smoke"]["telemetry_summary"] is None
    assert doc["telemetry"]["status"] == "fail"
    assert doc["telemetry"]["readings"] is None
    assert doc["telemetry"]["summary"] == "Not read: the smoke run failed first"
    # The flags were cleared before the workload ran, and the report has to say so.
    assert doc["telemetry"]["link_errors_cleared"] is True


def test_failed_smoke_with_telemetry_still_reports_the_link_errors_it_cleared(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_runtime_passive_mocks(monkeypatch, tmp_path)
    latched = sample_device(
        sample_dock(slot_aer=sample_aer(correctable=BAD_TLP, uncorrectable=COMPLETION_TIMEOUT))
    )

    def failing_run() -> _FakeRuntimeSmokeContext:
        ctx = _telemetry_context(latched)
        ctx.corrupt_kernel_output = True
        _record_opens(monkeypatch, ctx)
        return ctx

    failing_run()
    out = io.StringIO()
    assert cli.main(["--smoke", "--telemetry", "--json"], stdout=out, allow_plugins=False) == 1
    telemetry = json.loads(out.getvalue())["telemetry"]

    # The clear erased those flags from the card. This report is their only record.
    assert telemetry["readings"] is None
    assert telemetry["link_errors_cleared"] is True
    assert _codes(telemetry["link_errors_before_clear"]) == ["pci_link_errors"]
    assert "Completion Timeout" in telemetry["link_errors_before_clear"][0]["summary"]

    failing_run()
    human_out = io.StringIO()
    assert cli.main(["--smoke", "--telemetry"], stdout=human_out, allow_plugins=False) == 1
    assert (
        "       | Link errors before this run (now cleared): "
        "0000:01:00.0 (Completion Timeout, Bad TLP)"
    ) in human_out.getvalue()


def test_a_reading_that_fails_after_the_device_opened_is_not_blamed_on_opening(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_runtime_passive_mocks(monkeypatch, tmp_path)
    ctx = _telemetry_context()
    ctx.read_error = PciTopologyError("config read at 0000:01:00.0 was not completed")
    _record_opens(monkeypatch, ctx)

    def no_second_open(_device: UsbDeviceInfo) -> ChestnutDockTelemetry:
        msg = "the dock-only fallback is for a card that could not be opened"
        raise AssertionError(msg)

    monkeypatch.setattr(cli, "_read_dock_without_card", no_second_open)

    out = io.StringIO()
    assert cli.main(["--telemetry", "--json"], stdout=out, allow_plugins=False) == 1

    telemetry = json.loads(out.getvalue())["telemetry"]
    assert ctx.closed is True
    assert telemetry["status"] == "fail"
    assert telemetry["summary"].startswith("The device opened, but reading its telemetry failed")
    assert "0000:01:00.0" in telemetry["summary"]
    assert "could not be opened" not in telemetry["summary"]
    assert "--recover" in telemetry["remediation"]


def test_plain_smoke_does_not_fail_on_link_errors_it_never_cleared(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_runtime_passive_mocks(monkeypatch, tmp_path)
    latched = sample_device(sample_dock(slot_aer=sample_aer(uncorrectable=COMPLETION_TIMEOUT)))
    _record_opens(monkeypatch, _telemetry_context(latched))

    out = io.StringIO()
    # The flags stay set until someone clears them, so without a clear before the workload
    # they cannot be pinned on this run. They are shown, and the run is not failed for them.
    assert cli.main(["--smoke", "--json"], stdout=out, allow_plugins=False) == 0

    smoke = json.loads(out.getvalue())["smoke"]
    assert smoke["ok"] is True
    assert smoke["telemetry_summary"].endswith(" | attention: pci_link_errors")


def test_a_smoke_runner_written_before_link_checks_still_runs_plain_smoke(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_runtime_passive_mocks(monkeypatch, tmp_path)

    def older_runner() -> cli.SmokeResult:
        return cli.SmokeResult(status=cli.SmokeStatus.OK, summary="older plugin ran")

    hooks = replace(
        cli.runtime_doctor_hooks(),
        smoke_runner=cast("cli.SmokeRunner", older_runner),
    )

    report = cli.run_doctor(smoke=True, hooks=hooks)

    assert report.ok
    assert report.smoke is not None
    assert report.smoke.summary == "older plugin ran"


def test_usb_adapter_reports_the_negotiated_speed_without_opening_the_device() -> None:
    result = cli.check_usb_adapter(devices=(sample_usb(),))

    assert result.status is cli.CheckStatus.OK
    assert result.summary.endswith(", SuperSpeedPlus 10/20 Gbps")
    assert result.remediation is None


def test_usb_adapter_warns_about_a_usb2_link_and_gives_the_cable_remedy() -> None:
    slow = sample_usb(UsbLinkSpeed.HIGH_480M)

    result = cli.check_usb_adapter(devices=(slow,))

    # A charge-only cable is the commonest setup mistake, and the speed is known from the
    # descriptor alone, so the doctor says so even when it opens nothing.
    assert result.status is cli.CheckStatus.WARN
    assert "High Speed 480 Mbps" in result.summary
    finding = assess_usb_link(slow)
    assert finding is not None
    assert result.remediation == finding.remedy
    assert "10 Gbps" in result.remediation


def test_usb_adapter_says_nothing_about_a_speed_it_was_not_told() -> None:
    unknown = sample_usb(UsbLinkSpeed.UNKNOWN)

    result = cli.check_usb_adapter(devices=(unknown,))

    assert result.status is cli.CheckStatus.OK
    assert "unknown" not in result.summary
    assert assess_usb_link(unknown) is None
    assert assess_usb_link(None) is None


def test_a_usb2_link_warns_twice_but_does_not_stop_the_doctor_reading_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    slow = sample_usb(UsbLinkSpeed.HIGH_480M)
    _install_runtime_passive_mocks(monkeypatch, tmp_path, usb_devices=(slow,))
    ctx = _telemetry_context(sample_device(sample_dock(usb=slow)))
    opens = _record_opens(monkeypatch, ctx)

    out = io.StringIO()
    assert cli.main(["--telemetry", "--json"], stdout=out, allow_plugins=False) == 0

    doc = json.loads(out.getvalue())
    assert len(opens) == 1
    usb_check = next(check for check in doc["checks"] if check["name"] == "usb_adapter")
    assert usb_check["status"] == "warn"
    assert doc["telemetry"]["status"] == "warn"
    assert "usb_not_superspeed" in _codes(doc["telemetry"]["findings"])


def test_a_missing_adapter_names_the_flag_that_needed_it() -> None:
    for_smoke = cli.check_usb_adapter(devices=(), require_device=True)

    assert for_smoke.status is cli.CheckStatus.FAIL
    assert "required to open the GPU" in for_smoke.summary
    assert "--smoke" not in for_smoke.summary


def test_telemetry_says_so_when_the_owner_cannot_even_be_asked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def cannot_ask() -> SmiSnapshot | None:
        raise PermissionError(13, "Permission denied", str(tmp_path / "busy01.telemetry-request"))

    _busy_device(monkeypatch, tmp_path, cannot_ask)

    out = io.StringIO()
    assert cli.main(["--telemetry", "--json"], stdout=out, allow_plugins=False) == 1

    telemetry = json.loads(out.getvalue())["telemetry"]
    assert telemetry["status"] == "fail"
    assert "is busy (held by pid 4242" in telemetry["summary"]
    assert "could not ask it for a reading" in telemetry["summary"]
    assert "Permission denied" in telemetry["summary"]
    assert telemetry["readings"] is None


def test_the_dock_only_reading_also_holds_the_device_as_a_passer_by(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # A job that starts while a tool looks at a dock whose card will not open must wait
    # for it, like for any other one-reading tool, instead of finding the device busy.
    device = _fake_usb_device(serial_number="nocard01")
    monkeypatch.setenv("CHESTNUT_LOCK_DIR", str(tmp_path))
    held: list[bool] = []

    def no_session(_device: UsbDeviceInfo) -> object:
        owner = read_lock_owner(tmp_path / f"{device.stable_id}.lock")
        assert owner is not None
        held.append(owner.transient)
        operation = "libusb_open"
        raise LibUsbError(operation, -4)

    monkeypatch.setattr(cli, "open_usb_session", no_session)

    with pytest.raises(LibUsbError):
        cli._read_dock_without_card(device)

    assert held == [True]
