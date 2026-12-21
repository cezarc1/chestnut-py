import hashlib
import io
import json
import runpy
import sys
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Self

import pytest
import torch

import chestnut_py
import chestnut_py._cli as cli
import chestnut_runtime._cli as runtime_cli
from chestnut_pci.pci import PciBdf
from chestnut_pci.usb_session import PcieLinkError, PciIdentity
from chestnut_runtime.amd_compiler import AmdKernelImage, CompileError
from chestnut_runtime.amd_discovery import (
    GC_HW_ID,
    AmdDiscovery,
    IpInstance,
    IpVersion,
)
from chestnut_runtime.amd_firmware import (
    GFX1200_BOOT_FIRMWARE_CATALOG,
    GFX1200_FIRMWARE_CATALOG,
    BootFirmwareCatalogEntry,
    BootFirmwareKind,
    FirmwareCatalog,
    FirmwareCatalogEntry,
    FirmwareFetchError,
)
from chestnut_runtime.amd_smu import AmdSmuClock, AmdSmuClockFrequency
from chestnut_runtime.amd_state import MP0_HW_ID
from chestnut_runtime.errors import ChestnutError
from chestnut_runtime.supported_card import UNSUPPORTED_CARD_ADVICE, UnsupportedCardError
from chestnut_runtime.usb import LibUsbError, UsbDeviceInfo
from tests.unit.pci.fabric_sim import healthy_dock_session
from tests.unit.runtime.telemetry_samples import (
    BAD_TLP,
    sample_aer,
    sample_device,
    sample_dock,
)

if TYPE_CHECKING:
    from pathlib import Path
    from types import TracebackType

    from chestnut_pci.telemetry import ChestnutDockTelemetry
    from chestnut_runtime.gpu_telemetry import DeviceTelemetry

_TOTAL_FIRMWARE_ENTRIES = 8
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
    )


def _fake_usb_device() -> UsbDeviceInfo:
    return UsbDeviceInfo(
        vendor_id=0xADD1,
        product_id=0x0001,
        bus_number=1,
        device_address=2,
        product="Chestnut Dock",
    )


@pytest.fixture(autouse=True)
def _no_real_dock(monkeypatch: pytest.MonkeyPatch) -> None:
    # The plain doctor looks at the dock's slot. A fake adapter's bus and address could name
    # a real USB device, so no test here may reach libusb.
    monkeypatch.setattr(runtime_cli, "open_usb_session", lambda _device: healthy_dock_session())


def _install_test_firmware_catalogs(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, bytes]:
    payloads: dict[str, bytes] = {}

    runtime_entries: list[FirmwareCatalogEntry] = []
    for entry in GFX1200_FIRMWARE_CATALOG.entries:
        blob = f"test-firmware-{entry.filename}".encode()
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
        blob = f"test-firmware-{boot_entry.filename}".encode()
        payloads[boot_entry.filename] = blob
        boot_entries[boot_kind] = BootFirmwareCatalogEntry(
            kind=boot_entry.kind,
            filename=boot_entry.filename,
            source_url=boot_entry.source_url,
            expected_sha256=hashlib.sha256(blob).hexdigest(),
        )

    monkeypatch.setattr(cli, "GFX1200_FIRMWARE_CATALOG", FirmwareCatalog(tuple(runtime_entries)))
    monkeypatch.setattr(cli, "GFX1200_BOOT_FIRMWARE_CATALOG", boot_entries)
    return payloads


def _install_healthy_passive_mocks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
    *,
    usb_devices: tuple[UsbDeviceInfo, ...] | None = None,
    populate_firmware: bool = True,
) -> dict[str, bytes]:
    for env_var in ("TORCH_DEVICE_BACKEND_AUTOLOAD", "CHESTNUT_AUTOLOAD", "CXX"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setenv("CHESTNUT_LOCK_DIR", str(tmp_path / "locks"))

    def fake_which(cmd: str, path: str | None = None) -> str | None:
        del path
        mapping = {"c++": "/usr/bin/c++", "ninja": "/opt/venv/bin/ninja"}
        return mapping.get(cmd)

    monkeypatch.setattr(cli.shutil, "which", fake_which)
    resolved_devices = (_fake_usb_device(),) if usb_devices is None else usb_devices
    monkeypatch.setattr(cli, "discover_usb_devices", lambda: resolved_devices)
    monkeypatch.setattr(
        cli, "compile_hip", lambda source, arch="gfx1200": f"{arch}:{source}".encode()
    )
    monkeypatch.setattr(cli, "load_hsaco", lambda _blob: _fake_probe_image(wave32=True))
    monkeypatch.setattr(cli, "default_firmware_cache_dir", lambda: tmp_path)

    payloads = _install_test_firmware_catalogs(monkeypatch)
    if populate_firmware:
        tmp_path.mkdir(parents=True, exist_ok=True)
        for filename, blob in payloads.items():
            (tmp_path / filename).write_bytes(blob)
    return payloads


@dataclass
class _FakeSmokeContext:
    discovery: AmdDiscovery
    clock_frequencies: tuple[AmdSmuClockFrequency, ...]
    synchronized: bool = False
    closed: bool = False
    snapshots: "list[DeviceTelemetry]" = field(default_factory=list)
    calls: list[str] = field(default_factory=list)

    def __enter__(self) -> Self:
        return self

    def _next_snapshot(self) -> "DeviceTelemetry":
        if not self.snapshots:
            return sample_device()
        return self.snapshots.pop(0) if len(self.snapshots) > 1 else self.snapshots[0]

    def read_telemetry(self) -> "DeviceTelemetry":
        self.calls.append("read_telemetry")
        return self._next_snapshot()

    def clear_aer_errors(self) -> "ChestnutDockTelemetry":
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

    def synchronize(self) -> None:
        self.calls.append("synchronize")
        self.synchronized = True


def _make_fake_smoke_context() -> _FakeSmokeContext:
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
    return _FakeSmokeContext(discovery=discovery, clock_frequencies=clocks)


def test_all_passive_checks_pass_human_and_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    _install_healthy_passive_mocks(monkeypatch, tmp_path)

    human_out = io.StringIO()
    human_err = io.StringIO()
    code = cli.main([], stdout=human_out, stderr=human_err)
    assert code == 0
    assert human_err.getvalue() == ""

    rendered = human_out.getvalue()
    assert "Chestnut PyTorch Doctor\n=======================" in rendered
    assert "[OK]   python_pytorch:" in rendered
    assert "(torch.chestnut registered)" in rendered
    assert "[OK]   cpp_toolchain: c++ (/usr/bin/c++), ninja (/opt/venv/bin/ninja)" in rendered
    assert "[OK]   usb_adapter: Chestnut Dock at usb:1-2 (0xadd1:0x0001)" in rendered
    assert (
        f"[OK]   amd_comgr: Compiled gfx1200 Wave32 probe kernel ({_PROBE_IMAGE_BYTES} bytes)"
        in rendered
    )
    assert (
        f"[OK]   firmware_cache: 8/8 verified gfx1200 firmware images cached in {tmp_path}"
        in rendered
    )
    assert "[OK]   device_lock:" in rendered
    assert "Quickstart:\n  import torch\n" in rendered

    json_out = io.StringIO()
    json_code = cli.main(["--json"], stdout=json_out)
    assert json_code == 0
    document = json.loads(json_out.getvalue())
    assert document["ok"] is True
    assert document["smoke"] is None
    assert document["recovery"] is None
    assert document["uart"] is None
    checks = document["checks"]
    assert [entry["name"] for entry in checks] == [
        "python_pytorch",
        "cpp_toolchain",
        "usb_adapter",
        "amd_comgr",
        "firmware_cache",
        "device_lock",
        "pcie_slot",
    ]
    assert all(entry["status"] == "ok" for entry in checks)
    assert all(entry["remediation"] is None for entry in checks)


def test_python_module_entrypoint_invokes_cli_main(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    _install_healthy_passive_mocks(monkeypatch, tmp_path)
    captured = io.StringIO()
    monkeypatch.setattr(sys, "argv", ["chestnut-doctor", "--json"])
    monkeypatch.setattr(sys, "stdout", captured)

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("chestnut_py", run_name="__main__")
    assert exc_info.value.code == 0

    parsed = json.loads(captured.getvalue())
    assert parsed["ok"] is True


def test_python_pytorch_autoload_disabled_warns_and_version_mismatch_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    _install_healthy_passive_mocks(monkeypatch, tmp_path)
    monkeypatch.setenv("CHESTNUT_AUTOLOAD", "0")

    warn_out = io.StringIO()
    assert cli.main([], stdout=warn_out) == 0
    assert "[WARN] python_pytorch:" in warn_out.getvalue()
    assert "CHESTNUT_AUTOLOAD=0" in warn_out.getvalue()

    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    torch_warn_out = io.StringIO()
    assert cli.main([], stdout=torch_warn_out) == 0
    assert "TORCH_DEVICE_BACKEND_AUTOLOAD=0" in torch_warn_out.getvalue()
    monkeypatch.delenv("TORCH_DEVICE_BACKEND_AUTOLOAD")
    monkeypatch.delenv("CHESTNUT_AUTOLOAD")

    monkeypatch.setattr(torch, "__version__", "2.16.0")
    fail_out = io.StringIO()
    assert cli.main(["--json"], stdout=fail_out) == 1
    doc = json.loads(fail_out.getvalue())
    assert doc["ok"] is False
    assert doc["checks"][0]["name"] == "python_pytorch"
    assert doc["checks"][0]["status"] == "fail"


def test_missing_cpp_compiler_fails_with_xcode_remediation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    _install_healthy_passive_mocks(monkeypatch, tmp_path)

    def only_ninja(cmd: str, path: str | None = None) -> str | None:
        del path
        return "/opt/venv/bin/ninja" if cmd == "ninja" else None

    monkeypatch.setattr(cli.shutil, "which", only_ninja)

    out = io.StringIO()
    code = cli.main([], stdout=out)
    assert code == 1
    rendered = out.getvalue()
    assert "[FAIL] cpp_toolchain:" in rendered
    assert "xcode-select --install" in rendered
    assert "Quickstart:" not in rendered


def test_usb_adapter_missing_libusb_vs_unplugged_vs_connected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    _install_healthy_passive_mocks(monkeypatch, tmp_path)

    def raise_missing_libusb() -> tuple[UsbDeviceInfo, ...]:
        msg = "Unable to load libusb-1.0; install the libusb library to discover Chestnut adapters"
        raise ChestnutError(msg)

    monkeypatch.setattr(cli, "discover_usb_devices", raise_missing_libusb)
    libusb_out = io.StringIO()
    assert cli.main(["--json"], stdout=libusb_out) == 1
    libusb_doc = json.loads(libusb_out.getvalue())
    usb_check = libusb_doc["checks"][2]
    assert usb_check["status"] == "fail"
    assert "brew install libusb" in usb_check["remediation"]

    def raise_access_error() -> tuple[UsbDeviceInfo, ...]:
        operation = "libusb_open"
        raise LibUsbError(operation, -3)

    monkeypatch.setattr(cli, "discover_usb_devices", raise_access_error)
    access_out = io.StringIO()
    assert cli.main(["--json"], stdout=access_out) == 1
    assert json.loads(access_out.getvalue())["checks"][2]["status"] == "fail"

    monkeypatch.setattr(cli, "discover_usb_devices", lambda: ())
    unplugged_out = io.StringIO()
    assert cli.main([], stdout=unplugged_out) == 0
    assert "[WARN] usb_adapter: No Chestnut USB adapter detected" in unplugged_out.getvalue()


def test_amd_comgr_compile_error_fails_with_rocm_path_remediation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    _install_healthy_passive_mocks(monkeypatch, tmp_path)

    def raise_compile_error(source: str, arch: str = "gfx1200") -> bytes:
        del source, arch
        operation = "library loading"
        detail = "libamd_comgr could not be loaded"
        log = "detailed compiler diagnostics"
        raise CompileError(operation, detail=detail, log=log)

    monkeypatch.setattr(cli, "compile_hip", raise_compile_error)
    out = io.StringIO()
    assert cli.main([], stdout=out) == 1
    rendered = out.getvalue()
    assert "[FAIL] amd_comgr:" in rendered
    assert "ROCM_PATH=/path/to/rocm" in rendered


def test_firmware_cache_empty_corrupted_valid_and_fetch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    payloads = _install_healthy_passive_mocks(monkeypatch, tmp_path, populate_firmware=False)

    empty_out = io.StringIO()
    assert cli.main(["--json"], stdout=empty_out) == 0
    empty_doc = json.loads(empty_out.getvalue())
    fw_empty = empty_doc["checks"][4]
    assert fw_empty["status"] == "warn"
    assert f"0/{_TOTAL_FIRMWARE_ENTRIES} cached in {tmp_path}" in fw_empty["summary"]

    tmp_path.mkdir(parents=True, exist_ok=True)
    first_filename = GFX1200_FIRMWARE_CATALOG.entries[0].filename
    (tmp_path / first_filename).write_bytes(b"corrupted-bytes")
    corrupt_out = io.StringIO()
    assert cli.main([], stdout=corrupt_out) == 1
    corrupt_text = corrupt_out.getvalue()
    assert "[FAIL] firmware_cache:" in corrupt_text
    assert first_filename in corrupt_text
    assert "chestnut-doctor --fetch-firmware" in corrupt_text
    assert "~/.cache/chestnut/firmware" in corrupt_text

    fetched_names: list[str] = []

    def fake_fetch(
        entry: FirmwareCatalogEntry | BootFirmwareCatalogEntry,
        *,
        cache_dir: "str | Path | None" = None,
        timeout: float = 30.0,
    ) -> bytes:
        del timeout
        target_dir = tmp_path if cache_dir is None else cache_dir
        blob = payloads[entry.filename]
        (tmp_path if isinstance(target_dir, str) else target_dir).mkdir(parents=True, exist_ok=True)
        (tmp_path / entry.filename).write_bytes(blob)
        fetched_names.append(entry.filename)
        return blob

    monkeypatch.setattr(cli, "load_cached_firmware_bytes", fake_fetch)
    fetch_out = io.StringIO()
    assert cli.main(["--fetch-firmware", "--json"], stdout=fetch_out) == 0
    assert len(fetched_names) == _TOTAL_FIRMWARE_ENTRIES
    fetch_doc = json.loads(fetch_out.getvalue())
    assert fetch_doc["ok"] is True
    assert fetch_doc["checks"][4]["status"] == "ok"
    assert f"8/{_TOTAL_FIRMWARE_ENTRIES} verified" in fetch_doc["checks"][4]["summary"]

    def fail_fetch(
        entry: FirmwareCatalogEntry | BootFirmwareCatalogEntry,
        *,
        cache_dir: "str | Path | None" = None,
        timeout: float = 30.0,
    ) -> bytes:
        del cache_dir, timeout
        msg = f"Failed to fetch {entry.filename}"
        raise FirmwareFetchError(msg)

    monkeypatch.setattr(cli, "load_cached_firmware_bytes", fail_fetch)
    net_fail_out = io.StringIO()
    assert cli.main(["--fetch-firmware", "--json"], stdout=net_fail_out) == 1
    net_fail_doc = json.loads(net_fail_out.getvalue())
    assert net_fail_doc["ok"] is False
    assert net_fail_doc["checks"][4]["status"] == "fail"


def test_smoke_succeeds_with_cpu_backed_workload_and_reports_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    _install_healthy_passive_mocks(monkeypatch, tmp_path)
    monkeypatch.setenv("CHESTNUT_TIMEOUT", "45.0")

    fake_ctx = _make_fake_smoke_context()
    opened_timeouts: list[float] = []
    registered_contexts: list[object] = []

    def fake_open(*, timeout: float = 1.0, high_performance: bool = True) -> _FakeSmokeContext:
        del high_performance
        opened_timeouts.append(timeout)
        return fake_ctx

    monkeypatch.setattr(cli.MemoryContext, "open", fake_open)
    monkeypatch.setattr(chestnut_py, "register_device", registered_contexts.append)
    monkeypatch.setattr(cli, "_DEFAULT_SMOKE_DEVICE", "cpu")

    human_out = io.StringIO()
    assert cli.main(["--smoke"], stdout=human_out) == 0
    assert opened_timeouts == [45.0]
    assert registered_contexts == [fake_ctx]
    assert fake_ctx.synchronized is True
    assert fake_ctx.closed is True

    human_text = human_out.getvalue()
    assert "[OK]   smoke: FP32 autograd (64x64) and BF16 WMMA (256x256) matched CPU" in human_text
    assert "gfx1200" in human_text
    assert "GC 12.0.0" in human_text
    assert f"gfxclk={_FAKE_GFXCLK_MHZ}MHz" in human_text

    json_out = io.StringIO()
    assert cli.main(["--smoke", "--json"], stdout=json_out) == 0
    doc = json.loads(json_out.getvalue())
    assert doc["ok"] is True
    smoke = doc["smoke"]
    assert smoke is not None
    assert smoke["ok"] is True
    assert smoke["status"] == "ok"
    assert smoke["arch"] == "gfx1200"
    assert smoke["vram_bytes"] == _FAKE_VRAM_BYTES
    assert smoke["ip_versions"] == {"GC": "12.0.0", "MP0": "14.0.2"}
    assert smoke["clock_megahertz"] == {
        "gfxclk": _FAKE_GFXCLK_MHZ,
        "uclk": _FAKE_UCLK_MHZ,
    }


def test_smoke_reports_one_telemetry_line_and_brackets_the_workload_when_asked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    _install_healthy_passive_mocks(monkeypatch, tmp_path)
    before = sample_device(sample_dock(slot_aer=sample_aer(correctable=BAD_TLP)))
    after = sample_device()
    fake_ctx = _make_fake_smoke_context()
    fake_ctx.snapshots = [after]

    def register(ctx: object) -> None:
        assert ctx is fake_ctx
        fake_ctx.calls.append("register_device")

    monkeypatch.setattr(cli.MemoryContext, "open", lambda **_kwargs: fake_ctx)
    monkeypatch.setattr(chestnut_py, "register_device", register)
    monkeypatch.setattr(cli, "_DEFAULT_SMOKE_DEVICE", "cpu")

    plain_out = io.StringIO()
    assert cli.main(["--smoke", "--json"], stdout=plain_out) == 0
    plain = json.loads(plain_out.getvalue())
    # A plain smoke run reads once at the end and leaves the latched flags alone.
    assert fake_ctx.calls == ["register_device", "synchronize", "read_telemetry"]
    assert plain["smoke"]["telemetry_summary"] == after.summary()
    assert plain["telemetry"] is None

    fake_ctx.calls.clear()
    fake_ctx.snapshots = [before, after]
    checked_out = io.StringIO()
    assert cli.main(["--smoke", "--telemetry", "--json"], stdout=checked_out) == 0
    checked = json.loads(checked_out.getvalue())
    # The flags are recorded and cleared before PyTorch touches the device at all.
    assert fake_ctx.calls == [
        "clear_aer_errors",
        "register_device",
        "synchronize",
        "read_telemetry",
    ]
    assert checked["telemetry"]["link_errors_cleared"] is True
    assert [f["code"] for f in checked["telemetry"]["link_errors_before_clear"]] == [
        "pci_link_errors"
    ]
    assert checked["telemetry"]["readings"] == after.to_dict()
    assert checked["telemetry"]["status"] == "ok"


def test_telemetry_flag_reaches_the_runtime_doctor_through_the_pytorch_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    _install_healthy_passive_mocks(monkeypatch, tmp_path)
    fake_ctx = _make_fake_smoke_context()
    opens: list[dict[str, object]] = []

    def fake_open(**kwargs: object) -> _FakeSmokeContext:
        opens.append(kwargs)
        return fake_ctx

    monkeypatch.setattr(cli.MemoryContext, "open", fake_open)

    report = cli.run_doctor(telemetry=True)

    assert report.ok is True
    assert report.smoke is None
    assert report.telemetry is not None
    assert report.telemetry.readings == sample_device()
    assert fake_ctx.calls == ["read_telemetry"]
    assert opens == [{"timeout": 60.0, "high_performance": False, "transient": True}]

    human_out = io.StringIO()
    assert cli.main(["--telemetry"], stdout=human_out) == 0
    assert "[OK]   telemetry: USB SuperSpeedPlus 10/20 Gbps" in human_out.getvalue()


def test_smoke_fails_when_unplugged_or_when_device_execution_raises(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    _install_healthy_passive_mocks(monkeypatch, tmp_path, usb_devices=())
    open_called = False

    def unexpected_open(
        *, timeout: float = 1.0, high_performance: bool = True
    ) -> _FakeSmokeContext:
        nonlocal open_called
        del timeout, high_performance
        open_called = True
        return _make_fake_smoke_context()

    monkeypatch.setattr(cli.MemoryContext, "open", unexpected_open)
    unplugged_out = io.StringIO()
    assert cli.main(["--smoke", "--json"], stdout=unplugged_out) == 1
    assert open_called is False
    unplugged_doc = json.loads(unplugged_out.getvalue())
    assert unplugged_doc["ok"] is False
    assert unplugged_doc["checks"][2]["status"] == "fail"
    assert unplugged_doc["smoke"] is None

    _install_healthy_passive_mocks(monkeypatch, tmp_path)
    live_tensors: set[int] = set()

    @dataclass
    class _StrictExitContext:
        discovery: AmdDiscovery
        clock_frequencies: tuple[AmdSmuClockFrequency, ...]
        synchronized: bool = False
        closed: bool = False

        def __enter__(self) -> Self:
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: "TracebackType | None",
        ) -> None:
            del exc_type, exc, tb
            self.closed = True
            if live_tensors:
                msg = f"live allocations leaked into close: {len(live_tensors)}"
                raise RuntimeError(msg)

        def synchronize(self) -> None:
            self.synchronized = True

    strict_ctx = _StrictExitContext(
        discovery=_make_fake_smoke_context().discovery,
        clock_frequencies=_make_fake_smoke_context().clock_frequencies,
    )

    def return_strict_ctx(
        *, timeout: float = 1.0, high_performance: bool = True
    ) -> _StrictExitContext:
        del timeout, high_performance
        return strict_ctx

    monkeypatch.setattr(cli.MemoryContext, "open", return_strict_ctx)
    monkeypatch.setattr(chestnut_py, "register_device", lambda _ctx: None)
    monkeypatch.setattr(cli, "_DEFAULT_SMOKE_DEVICE", "cpu")

    real_allclose = torch.allclose
    orig_full = torch.full

    def diverging_allclose(*args: object, **kwargs: object) -> bool:
        del args, kwargs
        return False

    def tracking_full(*args: object, **kwargs: object) -> torch.Tensor:
        t = orig_full(*args, **kwargs)  # ty: ignore[no-matching-overload]
        assert isinstance(t, torch.Tensor)
        token = id(t)
        live_tensors.add(token)
        weakref.finalize(t, live_tensors.discard, token)
        return t

    monkeypatch.setattr(torch, "full", tracking_full)
    monkeypatch.setattr(torch, "allclose", diverging_allclose)
    fail_out = io.StringIO()
    assert cli.main(["--smoke"], stdout=fail_out) == 1
    monkeypatch.setattr(torch, "allclose", real_allclose)
    monkeypatch.setattr(torch, "full", orig_full)
    assert strict_ctx.closed is True
    assert not live_tensors
    assert "FP32 forward loss on device diverged from CPU reference" in fail_out.getvalue()
    assert "live allocations leaked" not in fail_out.getvalue()
    assert "Fix:" in fail_out.getvalue()


def test_smoke_with_no_card_in_the_slot_says_to_seat_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    _install_healthy_passive_mocks(monkeypatch, tmp_path)

    def link_down(**_kwargs: object) -> _FakeSmokeContext:
        raise PcieLinkError(0x00)

    monkeypatch.setattr(cli.MemoryContext, "open", link_down)
    out = io.StringIO()
    assert cli.main(["--smoke", "--json"], stdout=out) == 1
    smoke = json.loads(out.getvalue())["smoke"]
    assert smoke["summary"] == "PCIe link not up (LTSSM=0x00)"
    assert smoke["remediation"] == runtime_cli._NO_CARD_REMEDIATION


def test_smoke_with_an_unsupported_card_names_the_supported_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    _install_healthy_passive_mocks(monkeypatch, tmp_path)
    refusal = UnsupportedCardError(PciBdf(2, 0, 0), PciIdentity(0x10DE, 0x2684))

    def refused(**_kwargs: object) -> _FakeSmokeContext:
        raise refusal

    monkeypatch.setattr(cli.MemoryContext, "open", refused)
    out = io.StringIO()
    assert cli.main(["--smoke", "--json"], stdout=out) == 1
    smoke = json.loads(out.getvalue())["smoke"]
    assert smoke["summary"] == str(refusal)
    assert smoke["summary"].startswith(
        "The card in the dock is an NVIDIA card (vendor 0x10DE, device 0x2684)"
    )
    assert smoke["remediation"] == UNSUPPORTED_CARD_ADVICE


def test_invalid_cli_argument_writes_to_stderr_and_returns_exit_code_2() -> None:
    help_out = io.StringIO()
    help_err = io.StringIO()
    assert cli.main(["--help"], stdout=help_out, stderr=help_err) == 0
    assert "--smoke" in help_out.getvalue()
    assert "--fetch-firmware" in help_out.getvalue()
    assert help_err.getvalue() == ""

    out = io.StringIO()
    err = io.StringIO()
    code = cli.main(["--unknown-flag"], stdout=out, stderr=err)
    assert code == _BAD_ARG_EXIT_CODE
    assert out.getvalue() == ""
    assert "chestnut-doctor: error:" in err.getvalue()


def test_runtime_cli_entry_point_discovers_pytorch_plugin_and_honors_monkeypatches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    _install_healthy_passive_mocks(monkeypatch, tmp_path)

    human_out = io.StringIO()
    assert runtime_cli.main([], stdout=human_out) == 0
    assert "Chestnut PyTorch Doctor\n=======================" in human_out.getvalue()

    json_out = io.StringIO()
    assert runtime_cli.main(["--json"], stdout=json_out) == 0
    doc = json.loads(json_out.getvalue())
    assert doc["ok"] is True
    assert [entry["name"] for entry in doc["checks"]] == [
        "python_pytorch",
        "cpp_toolchain",
        "usb_adapter",
        "amd_comgr",
        "firmware_cache",
        "device_lock",
        "pcie_slot",
    ]
