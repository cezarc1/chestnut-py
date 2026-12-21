import gc
import json
import os
import signal
import subprocess
import sys
import threading
import traceback

import pytest
import torch

import chestnut_py
from chestnut_pci.debug_uart import (
    DebugUartError,
    discover_debug_uarts,
    read_debug_uart_snapshot,
)
from chestnut_pci.usb import UsbDeviceInfo, discover_usb_devices
from chestnut_runtime import (
    BootState,
    DeviceBusyError,
    DeviceRecoveryError,
    LockState,
    MemoryContext,
    MemoryContextError,
    RecoveryAction,
    inspect_device_lock,
    recover_device,
)
from chestnut_runtime._cli import SmokeStatus, run_doctor

_HOLD_CONTEXT_CHILD = """
import sys
import torch
from chestnut_py import register_device
from chestnut_runtime import MemoryContext

with MemoryContext.open(timeout=30.0) as ctx:
    register_device(ctx)
    first = (torch.ones((32, 32), dtype=torch.float32, device="chestnut") * 3.0).sum().cpu()
    assert float(first.item()) == 3072.0
    print("LOCKED_READY", flush=True)
    sys.stdin.read()
    second = (torch.ones((32, 32), dtype=torch.float32, device="chestnut") * 5.0).sum().cpu()
    assert float(second.item()) == 5120.0
    del first, second
"""

_DIRTY_CRASH_CHILD = """
import time
import torch
from chestnut_py import register_device
from chestnut_runtime import MemoryContext

ctx = MemoryContext.open(timeout=30.0)
register_device(ctx)
gen = torch.Generator(device="cpu").manual_seed(20261216)
buf_f32 = torch.randn(256, 256, generator=gen, dtype=torch.float32).to("chestnut")
lhs_bf16 = buf_f32.to(torch.bfloat16)
out_bf16 = lhs_bf16 @ lhs_bf16.T
_ = float(out_bf16[0, 0].cpu().item())
print("DIRTY_READY", flush=True)
time.sleep(30.0)
"""


def _release_in_process_context() -> None:
    gc.collect()
    with chestnut_py._init_lock:
        chestnut_py._close_auto_context_locked()
        chestnut_py._clear_native_context_locked()
        chestnut_py._state.context = None
        chestnut_py._state.initialized = False
    gc.collect()


def _primary_usb_device() -> UsbDeviceInfo:
    devices = discover_usb_devices()
    assert devices, "expected at least one connected Chestnut eGPU adapter"
    return devices[0]


def _run_doctor_json(*flags: str) -> dict[str, object]:
    completed = subprocess.run(  # noqa: S603 - fixed local CLI flags
        [sys.executable, "-m", "chestnut_runtime", *flags, "--json"],
        check=False,
        capture_output=True,
        text=True,
        timeout=90.0,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    raw: object = json.loads(completed.stdout)
    assert isinstance(raw, dict)
    return {str(k): v for k, v in raw.items()}


def _assert_passive_doctor_and_uart_while_locked(expected_pid: int) -> None:
    passive_payload = _run_doctor_json()
    assert passive_payload["ok"] is True, passive_payload
    checks = passive_payload["checks"]
    assert isinstance(checks, list)
    lock_checks = [c for c in checks if isinstance(c, dict) and c["name"] == "device_lock"]
    assert len(lock_checks) == 1
    assert lock_checks[0]["status"] == "warn"
    assert str(expected_pid) in str(lock_checks[0]["summary"])

    uarts = discover_debug_uarts()
    if len(uarts) == 1:
        snap = read_debug_uart_snapshot(uarts[0], duration_s=0.05)
        assert isinstance(snap, str)
        uart_payload = _run_doctor_json("--uart")
        uart_info = uart_payload["uart"]
        assert isinstance(uart_info, dict)
        assert uart_info["ok"] is True, uart_payload


def _spawn_and_sigkill_dirty_child() -> int:
    child = subprocess.Popen(  # noqa: S603 - fixed interpreter and test-owned script
        [sys.executable, "-u", "-c", _DIRTY_CRASH_CHILD],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    watchdog = threading.Timer(45.0, child.kill)
    watchdog.start()
    try:
        stdout = child.stdout
        assert stdout is not None
        banner = stdout.readline()
        assert "DIRTY_READY" in banner, f"dirty child failed before ready banner: {banner!r}"
        os.kill(child.pid, signal.SIGKILL)
        exit_code = child.wait(timeout=10.0)
        assert exit_code == -signal.SIGKILL
        return child.pid
    finally:
        watchdog.cancel()
        if child.stdout is not None:
            child.stdout.close()
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10.0)


def test_usb_identity_pci_link_health_and_clean_lock_lifecycle() -> None:
    _release_in_process_context()
    device = _primary_usb_device()
    assert device.stable_id != ""
    assert device.serial_number.strip() != "" or device.port_path != ()

    with MemoryContext.open(timeout=30.0) as ctx:
        link = ctx.pci_link_health
        assert link is not None
        assert link.current_speed >= 1
        assert link.max_speed >= link.current_speed
        assert link.current_width >= 1
        assert link.max_width >= link.current_width
        assert link.current_gtps is not None

        in_use = inspect_device_lock(device)
        assert in_use.state is LockState.IN_USE
        assert in_use.owner is not None
        assert in_use.owner.pid == os.getpid()

    after = inspect_device_lock(device)
    assert after.state is LockState.FREE


def test_flock_contention_passive_doctor_and_out_of_band_uart() -> None:
    _release_in_process_context()
    device = _primary_usb_device()
    child = subprocess.Popen(  # noqa: S603 - fixed interpreter and test-owned script
        [sys.executable, "-u", "-c", _HOLD_CONTEXT_CHILD],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    watchdog = threading.Timer(45.0, child.kill)
    watchdog.start()
    try:
        stdout = child.stdout
        stdin = child.stdin
        assert stdout is not None
        assert stdin is not None
        ready = stdout.readline()
        assert "LOCKED_READY" in ready, (
            f"child failed: {ready!r} / {child.stderr.read() if child.stderr else ''}"
        )

        status = inspect_device_lock(device)
        assert status.state is LockState.IN_USE
        assert status.owner is not None
        assert status.owner.pid == child.pid

        with pytest.raises(DeviceBusyError) as exc_info:
            MemoryContext.open(timeout=10.0)
        assert str(child.pid) in str(exc_info.value)

        _assert_passive_doctor_and_uart_while_locked(child.pid)

        stdin.close()
        child.stdin = None
        exit_code = child.wait(timeout=20.0)
        stderr_out = child.stderr.read() if child.stderr is not None else ""
        assert exit_code == 0, f"owning child failed after contention probes: {stderr_out}"
    finally:
        watchdog.cancel()
        if child.stdin is not None:
            child.stdin.close()
        if child.stdout is not None:
            child.stdout.close()
        if child.stderr is not None:
            child.stderr.close()
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10.0)

    assert inspect_device_lock(device).state is LockState.FREE


def _verify_recovered_context_ops() -> None:
    gen = torch.Generator(device="cpu").manual_seed(20261217)
    try:
        sdma_cpu = torch.randn(256, 256, generator=gen, dtype=torch.float32)
        sdma_roundtrip = sdma_cpu.to("chestnut").cpu()
        assert torch.equal(sdma_roundtrip, sdma_cpu)

        a_cpu = torch.randn(256, 256, generator=gen, dtype=torch.float32).to(torch.bfloat16)
        b_cpu = torch.randn(256, 256, generator=gen, dtype=torch.float32).to(torch.bfloat16)
        out_cpu = (a_cpu.to("chestnut") @ b_cpu.to("chestnut")).cpu()
        assert torch.allclose(out_cpu, a_cpu @ b_cpu, rtol=1.6e-2, atol=1e-2)

        x_cpu = torch.randn(64, 64, generator=gen, dtype=torch.float32, requires_grad=True)
        x_dev = x_cpu.detach().to("chestnut").requires_grad_(True)
        ((x_cpu @ x_cpu.T) * (1.0 / 4096.0)).sum().backward()
        ((x_dev @ x_dev.T) * (1.0 / 4096.0)).sum().backward()
        assert x_dev.grad is not None
        assert x_cpu.grad is not None
        assert torch.allclose(x_dev.grad.cpu(), x_cpu.grad, rtol=1e-4, atol=1e-4)
    except BaseException as err:
        if err.__traceback__ is not None:
            traceback.clear_frames(err.__traceback__)
        raise
    finally:
        gc.collect()


def test_sigkill_mid_sdma_and_compute_auto_recovers_on_next_open() -> None:
    _release_in_process_context()
    device = _primary_usb_device()
    killed_pid = _spawn_and_sigkill_dirty_child()

    dirty_status = inspect_device_lock(device)
    assert dirty_status.state is LockState.DIRTY
    assert dirty_status.owner is not None
    assert dirty_status.owner.pid == killed_pid

    with pytest.raises(MemoryContextError, match="requires recovery"):
        MemoryContext.open(timeout=30.0, auto_recover=False)

    with MemoryContext.open(timeout=30.0) as ctx:
        assert ctx.recovered_on_open is True
        chestnut_py.register_device(ctx)
        try:
            _verify_recovered_context_ops()
        finally:
            _release_in_process_context()

    assert inspect_device_lock(device).state is LockState.FREE

    with MemoryContext.open(timeout=30.0) as clean_ctx:
        assert clean_ctx.recovered_on_open is False


def test_explicit_doctor_recover_and_ft230x_bridge_reset() -> None:
    _release_in_process_context()
    device = _primary_usb_device()
    _spawn_and_sigkill_dirty_child()
    assert inspect_device_lock(device).state is LockState.DIRTY

    recover_payload = _run_doctor_json("--recover")
    assert recover_payload["ok"] is True, recover_payload
    rec_info = recover_payload["recovery"]
    assert isinstance(rec_info, dict)
    assert rec_info["ok"] is True, recover_payload
    assert rec_info["recovered"] is True, recover_payload
    assert rec_info["boot_state_after"] == BootState.AM_PARTIAL_BOOT_CANDIDATE.value
    rec_actions = rec_info["actions"]
    assert isinstance(rec_actions, list)
    assert len(rec_actions) >= 1
    assert inspect_device_lock(device).state is LockState.FREE

    bridge_report = None
    try:
        bridge_report = recover_device(reset_bridge=True, timeout=30.0)
    except DeviceRecoveryError as err:
        if not (
            isinstance(err.__cause__, DebugUartError)
            and "No provisioned Chestnut FT230X" in str(err.__cause__)
        ):
            raise

    if bridge_report is not None:
        assert bridge_report.recovered is True
        assert RecoveryAction.BRIDGE_RESET in bridge_report.actions
        assert bridge_report.boot_state_after is BootState.AM_PARTIAL_BOOT_CANDIDATE

    standalone_report = run_doctor(smoke=True, allow_plugins=False)
    assert standalone_report.ok is True, standalone_report
    assert standalone_report.smoke is not None
    assert standalone_report.smoke.status is SmokeStatus.OK

    smoke_payload = _run_doctor_json("--smoke")
    assert smoke_payload["ok"] is True, smoke_payload
    smoke_info = smoke_payload["smoke"]
    assert isinstance(smoke_info, dict)
    assert smoke_info["ok"] is True, smoke_payload
