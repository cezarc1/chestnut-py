import gc
import os
import re
import shlex
import shutil
import sys
import traceback
from importlib.metadata import entry_points
from pathlib import Path
from typing import TYPE_CHECKING

import torch

import chestnut_py
from chestnut_pci.errors import ChestnutError
from chestnut_pci.usb import discover_usb_devices
from chestnut_runtime._cli import (
    CheckResult,
    CheckStatus,
    DoctorHooks,
    DoctorReport,
    RecoveryCheckResult,
    SmokeResult,
    SmokeRunner,
    SmokeStatus,
    TelemetryResult,
    UartCheckResult,
    _begin_link_check,
    _extract_context_telemetry,
    _resolve_smoke_timeout,
    _telemetry_result,
    check_device_lock,
    run_telemetry_check,
    smoke_failure_remediation,
)
from chestnut_runtime._cli import (
    _format_smoke_summary as _runtime_format_smoke_summary,
)
from chestnut_runtime._cli import (
    check_amd_comgr as _runtime_check_amd_comgr,
)
from chestnut_runtime._cli import (
    check_firmware_cache as _runtime_check_firmware_cache,
)
from chestnut_runtime._cli import (
    check_usb_adapter as _runtime_check_usb_adapter,
)
from chestnut_runtime._cli import (
    main as _runtime_main,
)
from chestnut_runtime._cli import (
    run_doctor as _runtime_run_doctor,
)
from chestnut_runtime.amd_compiler import compile_hip, load_hsaco
from chestnut_runtime.amd_firmware import (
    GFX1200_BOOT_FIRMWARE_CATALOG,
    GFX1200_FIRMWARE_CATALOG,
    default_firmware_cache_dir,
    load_cached_firmware_bytes,
)
from chestnut_runtime.memory_context import MemoryContext

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import TextIO

    from chestnut_pci.usb import UsbDeviceInfo
    from chestnut_runtime.amd_firmware import BootFirmwareCatalogEntry, FirmwareCatalogEntry
    from chestnut_runtime.gpu_telemetry import TelemetryFinding

_MIN_PYTHON = (3, 11)
_MAX_PYTHON_EXCLUSIVE = (3, 14)
_SUPPORTED_TORCH_MAJOR_MINOR = (2, 15)
_TORCH_VERSION_RE = re.compile(r"^(\d+)\.(\d+)")
_SMOKE_SEED = 20261203

_DEFAULT_SMOKE_DEVICE = "chestnut"
_SMOKE_FP32_DIM = 64
_SMOKE_FP32_TOL = 1e-4
_SMOKE_BF16_DIM = 256
_SMOKE_BF16_RTOL = 1.6e-2
_SMOKE_BF16_ATOL = 1e-2

_CPP_REMEDIATION = (
    "Install Xcode Command Line Tools with `xcode-select --install` (or set CXX), "
    "and ensure `ninja` is installed (`uv sync --locked`)."
)
_QUICKSTART_SNIPPET = (
    "Quickstart:\n"
    "  import torch\n"
    "  device = torch.accelerator.current_accelerator()\n"
    "  x = torch.randn(4, 4, device=device)\n"
    "  print((x @ x.T).cpu())\n"
)


def _native_build_path() -> str:
    scripts_directory = str(Path(sys.executable).parent)
    user_path = os.environ.get("PATH")
    if user_path is not None and user_path != "":
        return os.pathsep.join((scripts_directory, user_path))
    return scripts_directory


def _disabled_autoload_vars() -> tuple[str, ...]:
    disabled: list[str] = []
    torch_autoload = os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD")
    if torch_autoload is not None and torch_autoload != "1":
        disabled.append(f"TORCH_DEVICE_BACKEND_AUTOLOAD={torch_autoload}")
    chestnut_autoload = os.environ.get("CHESTNUT_AUTOLOAD")
    if chestnut_autoload == "0":
        disabled.append("CHESTNUT_AUTOLOAD=0")
    return tuple(disabled)


def _has_torch_backends_entry_point() -> bool:
    return bool(entry_points(group="torch.backends", name="chestnut"))


def _parse_torch_major_minor(version_str: str) -> tuple[int, int] | None:
    match = _TORCH_VERSION_RE.match(version_str)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def check_python_pytorch() -> CheckResult:
    py_major, py_minor, py_micro = sys.version_info[:3]
    py_ver = f"{py_major}.{py_minor}.{py_micro}"
    py_ok = _MIN_PYTHON <= (py_major, py_minor) < _MAX_PYTHON_EXCLUSIVE

    torch_ver = str(torch.__version__)
    torch_ok = _parse_torch_major_minor(torch_ver) == _SUPPORTED_TORCH_MAJOR_MINOR

    if not py_ok or not torch_ok:
        return CheckResult(
            name="python_pytorch",
            status=CheckStatus.FAIL,
            summary=(
                f"Python {py_ver}, PyTorch {torch_ver} "
                "(requires Python >=3.11,<3.14 and PyTorch 2.15.x)"
            ),
            remediation="Use Python 3.11-3.13 and install PyTorch 2.15.x (`uv sync --locked`).",
        )

    disabled_vars = _disabled_autoload_vars()
    registered = getattr(torch, "chestnut", None) is not None
    if disabled_vars:
        joined = ", ".join(disabled_vars)
        return CheckResult(
            name="python_pytorch",
            status=CheckStatus.WARN,
            summary=f"Python {py_ver}, PyTorch {torch_ver} (autoload disabled via {joined})",
            remediation=(
                "Unset `TORCH_DEVICE_BACKEND_AUTOLOAD` and `CHESTNUT_AUTOLOAD` (or set to `1`) "
                "so `import torch` registers `torch.chestnut` automatically."
            ),
        )
    if not registered or not _has_torch_backends_entry_point():
        return CheckResult(
            name="python_pytorch",
            status=CheckStatus.FAIL,
            summary=(
                f"Python {py_ver}, PyTorch {torch_ver} "
                "(torch.chestnut or torch.backends entry point not registered)"
            ),
            remediation=("Reinstall `chestnut-py` in the active environment (`uv sync --locked`)."),
        )
    return CheckResult(
        name="python_pytorch",
        status=CheckStatus.OK,
        summary=f"Python {py_ver}, PyTorch {torch_ver} (torch.chestnut registered)",
    )


def check_cpp_toolchain() -> CheckResult:
    raw_cxx = os.environ.get("CXX", "c++")
    try:
        compiler_parts = shlex.split(raw_cxx)
    except ValueError as exc:
        return CheckResult(
            name="cpp_toolchain",
            status=CheckStatus.FAIL,
            summary=f"Invalid CXX={raw_cxx!r}: {exc}",
            remediation=_CPP_REMEDIATION,
        )
    compiler = compiler_parts[0] if compiler_parts else "c++"
    build_path = _native_build_path()
    compiler_path = shutil.which(compiler, path=build_path)
    ninja_path = shutil.which("ninja", path=build_path)

    missing: list[str] = []
    if compiler_path is None:
        missing.append(f"C++ compiler {compiler!r}")
    if ninja_path is None:
        missing.append("'ninja'")
    if missing:
        return CheckResult(
            name="cpp_toolchain",
            status=CheckStatus.FAIL,
            summary=f"Missing {', '.join(missing)} on extension build PATH",
            remediation=_CPP_REMEDIATION,
        )
    return CheckResult(
        name="cpp_toolchain",
        status=CheckStatus.OK,
        summary=f"{compiler} ({compiler_path}), ninja ({ninja_path})",
    )


def check_usb_adapter(
    *,
    require_device: bool = False,
    devices: "tuple[UsbDeviceInfo, ...] | None" = None,
    discovery_error: Exception | None = None,
) -> CheckResult:
    return _runtime_check_usb_adapter(
        require_device=require_device,
        devices=devices,
        discovery_error=discovery_error,
        discover_fn=discover_usb_devices,
    )


def check_amd_comgr() -> CheckResult:
    return _runtime_check_amd_comgr(compile_fn=compile_hip, load_fn=load_hsaco)


def _all_firmware_entries() -> "tuple[FirmwareCatalogEntry | BootFirmwareCatalogEntry, ...]":
    return (*GFX1200_FIRMWARE_CATALOG.entries, *GFX1200_BOOT_FIRMWARE_CATALOG.values())


def check_firmware_cache(*, fetch: bool = False, cache_dir: Path | None = None) -> CheckResult:
    return _runtime_check_firmware_cache(
        fetch=fetch,
        cache_dir=cache_dir,
        default_dir_fn=default_firmware_cache_dir,
        entries_fn=_all_firmware_entries,
        fetch_fn=load_cached_firmware_bytes,
    )


def _smoke_fp32_autograd(resolved_device: str, gen: torch.Generator) -> None:
    x_init = torch.randn(_SMOKE_FP32_DIM, _SMOKE_FP32_DIM, generator=gen, dtype=torch.float32)
    x_dev = x_init.detach().clone().to(device=resolved_device).requires_grad_()
    x_cpu = x_init.detach().clone().requires_grad_()
    scale_cpu = torch.full(
        (_SMOKE_FP32_DIM, _SMOKE_FP32_DIM),
        1.0 / (_SMOKE_FP32_DIM * _SMOKE_FP32_DIM),
        dtype=torch.float32,
    )
    scale_dev = scale_cpu.to(device=resolved_device)

    loss_dev = ((x_dev @ x_dev.T) * scale_dev).sum()
    loss_dev.backward()
    loss_from_device = loss_dev.detach().cpu()
    if x_dev.grad is None:
        msg = "FP32 autograd smoke check produced no gradient on device"
        raise RuntimeError(msg)
    grad_from_device = x_dev.grad.detach().cpu()
    x_dev.grad = None

    loss_ref = ((x_cpu @ x_cpu.T) * scale_cpu).sum()
    loss_ref.backward()
    if x_cpu.grad is None:
        msg = "CPU reference backward produced no gradient"
        raise RuntimeError(msg)

    if not torch.allclose(
        loss_from_device, loss_ref.detach(), rtol=_SMOKE_FP32_TOL, atol=_SMOKE_FP32_TOL
    ):
        msg = "FP32 forward loss on device diverged from CPU reference"
        raise RuntimeError(msg)
    if not torch.allclose(grad_from_device, x_cpu.grad, rtol=_SMOKE_FP32_TOL, atol=_SMOKE_FP32_TOL):
        msg = "FP32 autograd gradient on device diverged from CPU reference"
        raise RuntimeError(msg)


def _smoke_bf16_wmma(resolved_device: str, gen: torch.Generator) -> None:
    a_cpu = torch.randn(_SMOKE_BF16_DIM, _SMOKE_BF16_DIM, generator=gen, dtype=torch.float32).to(
        torch.bfloat16
    )
    b_cpu = torch.randn(_SMOKE_BF16_DIM, _SMOKE_BF16_DIM, generator=gen, dtype=torch.float32).to(
        torch.bfloat16
    )
    a_dev = a_cpu.to(device=resolved_device)
    b_dev = b_cpu.to(device=resolved_device)
    out_cpu = (a_dev @ b_dev).cpu()
    ref_bf16 = a_cpu @ b_cpu
    if not torch.allclose(out_cpu, ref_bf16, rtol=_SMOKE_BF16_RTOL, atol=_SMOKE_BF16_ATOL):
        msg = "BF16 WMMA matmul on device diverged from CPU BF16 reference"
        raise RuntimeError(msg)


def _run_device_smoke_ops(target_device: str | None = None) -> None:
    resolved_device = _DEFAULT_SMOKE_DEVICE if target_device is None else target_device
    gen = torch.Generator(device="cpu").manual_seed(_SMOKE_SEED)
    try:
        _smoke_fp32_autograd(resolved_device, gen)
        _smoke_bf16_wmma(resolved_device, gen)
    except BaseException as exc:
        if exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)
        raise
    finally:
        gc.collect()


def _format_smoke_summary(
    arch: str | None,
    ip_versions: tuple[tuple[str, str], ...],
    clocks: tuple[tuple[str, int], ...],
) -> str:
    base = (
        f"FP32 autograd ({_SMOKE_FP32_DIM}x{_SMOKE_FP32_DIM}) and "
        f"BF16 WMMA ({_SMOKE_BF16_DIM}x{_SMOKE_BF16_DIM}) matched CPU"
    )
    return _runtime_format_smoke_summary(arch, ip_versions, clocks, base=base)


def run_smoke_test(
    *,
    workload_runner: "Callable[[], None] | None" = None,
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
    runner = _run_device_smoke_ops if workload_runner is None else workload_runner
    before_clear: tuple[TelemetryFinding, ...] | None = None
    try:
        with chestnut_py._init_lock:  # noqa: SLF001 - serialize _state transitions
            chestnut_py._close_auto_context_locked()  # noqa: SLF001 - release idle lazy ctx
        with MemoryContext.open(timeout=timeout, high_performance=high_performance) as ctx:
            if link_check:
                # Before PyTorch touches the device, so every transfer of the run is watched.
                before_clear = _begin_link_check(ctx)
            chestnut_py.register_device(ctx)
            try:
                runner()
                ctx.synchronize()
                arch, vram_bytes, ip_versions, clocks = _extract_context_telemetry(ctx)
                telemetry = _telemetry_result(ctx.read_telemetry(), before_clear=before_clear)
            finally:
                with chestnut_py._init_lock:  # noqa: SLF001 - serialize _state teardown
                    chestnut_py._clear_native_context_locked()  # noqa: SLF001
                    chestnut_py._state.context = None  # noqa: SLF001
                    chestnut_py._state.initialized = False  # noqa: SLF001
                gc.collect()
    except (ChestnutError, RuntimeError, OSError, ValueError) as exc:
        return SmokeResult(
            status=SmokeStatus.FAIL,
            summary=str(exc),
            remediation=smoke_failure_remediation(
                exc,
                "Ensure no other process owns the Chestnut eGPU, verify USB/COMGR/firmware "
                "setup, and retry with `chestnut-doctor --recover` (see docs/troubleshooting.md).",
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


def pytorch_doctor_hooks() -> DoctorHooks:
    return DoctorHooks(
        title="Chestnut PyTorch Doctor",
        quickstart=_QUICKSTART_SNIPPET,
        leading_checks=lambda: (check_python_pytorch(), check_cpp_toolchain()),
        discover_usb_devices=discover_usb_devices,
        compile_hip=compile_hip,
        load_hsaco=load_hsaco,
        default_firmware_cache_dir=default_firmware_cache_dir,
        firmware_entries=_all_firmware_entries,
        load_cached_firmware_bytes=load_cached_firmware_bytes,
        smoke_runner=run_smoke_test,
    )


def run_doctor(  # noqa: PLR0913
    *,
    smoke: bool = False,
    fetch_firmware: bool = False,
    uart: bool = False,
    recover: bool = False,
    reset_bridge: bool = False,
    telemetry: bool = False,
) -> DoctorReport:
    return _runtime_run_doctor(
        smoke=smoke,
        fetch_firmware=fetch_firmware,
        uart=uart,
        recover=recover,
        reset_bridge=reset_bridge,
        telemetry=telemetry,
        hooks=pytorch_doctor_hooks(),
    )


def main(
    argv: "Sequence[str] | None" = None,
    *,
    stdout: "TextIO | None" = None,
    stderr: "TextIO | None" = None,
) -> int:
    return _runtime_main(
        argv,
        stdout=stdout,
        stderr=stderr,
        hooks=pytorch_doctor_hooks(),
    )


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
    "check_cpp_toolchain",
    "check_device_lock",
    "check_firmware_cache",
    "check_python_pytorch",
    "check_usb_adapter",
    "main",
    "pytorch_doctor_hooks",
    "run_doctor",
    "run_smoke_test",
    "run_telemetry_check",
]
