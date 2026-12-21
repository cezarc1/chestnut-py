import contextlib
import dataclasses
import errno
import fcntl
import json
import os
import stat
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from chestnut_pci.errors import ChestnutError
from chestnut_pci.usb import UsbDeviceInfo
from chestnut_runtime.device_lock import (
    DeviceBusyError,
    DeviceLock,
    DeviceLockMetadata,
    DeviceLockStatus,
    LockState,
    default_device_lock_dir,
    inspect_device_lock,
    read_lock_owner,
)
from chestnut_runtime.errors import MemoryContextError


def _usb_device(*, bus: int = 1, address: int = 5) -> UsbDeviceInfo:
    return UsbDeviceInfo(
        vendor_id=0xADD1,
        product_id=0x0001,
        bus_number=bus,
        device_address=address,
        product="Chestnut ASM2464PD",
    )


@dataclass(frozen=True, slots=True)
class _StableIdUsbDevice:
    vendor_id: int
    product_id: int
    bus_number: int
    device_address: int
    product: str
    stable_id: str | None

    @property
    def location(self) -> str:
        return f"usb:{self.bus_number}-{self.device_address}"


def test_value_objects_are_frozen_slotted_and_device_busy_error_is_actionable(
    tmp_path: Path,
) -> None:
    assert LockState.FREE.value == "free"
    assert LockState.IN_USE.value == "in_use"
    assert LockState.DIRTY.value == "dirty"

    meta = DeviceLockMetadata(
        pid=4242,
        cmdline="python train.py --epochs 3",
        started_at=1_700_000_000.5,
        location="usb:1-5",
        dirty=True,
    )
    assert meta.saved_scratch_reg5 == 0
    assert not hasattr(meta, "__dict__")
    pid_attr = "pid"
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(meta, pid_attr, 1)

    lock_path = tmp_path / "usb-1-5.lock"
    status = DeviceLockStatus(
        state=LockState.IN_USE,
        device_id="usb-1-5",
        location="usb:1-5",
        lock_path=lock_path,
        owner=meta,
    )
    assert not hasattr(status, "__dict__")
    state_attr = "state"
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(status, state_attr, LockState.FREE)

    busy_with_owner = DeviceBusyError(
        device_id="usb-1-5",
        location="usb:1-5",
        lock_path=lock_path,
        owner=meta,
    )
    assert isinstance(busy_with_owner, MemoryContextError)
    assert isinstance(busy_with_owner, ChestnutError)
    assert busy_with_owner.device_id == "usb-1-5"
    assert busy_with_owner.location == "usb:1-5"
    assert busy_with_owner.lock_path == lock_path
    assert busy_with_owner.owner == meta
    assert "4242" in str(busy_with_owner)
    assert "python train.py --epochs 3" in str(busy_with_owner)
    assert str(lock_path) in str(busy_with_owner)

    busy_without_owner = DeviceBusyError(
        device_id="usb-1-5",
        location="usb:1-5",
        lock_path=lock_path,
        owner=None,
    )
    assert busy_without_owner.owner is None
    assert "another process" in str(busy_without_owner)


def test_default_device_lock_dir_honors_env_override_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    expected_default = Path.home() / ".cache" / "chestnut" / "devices"
    monkeypatch.delenv("CHESTNUT_LOCK_DIR", raising=False)
    assert default_device_lock_dir() == expected_default

    monkeypatch.setenv("CHESTNUT_LOCK_DIR", "   ")
    assert default_device_lock_dir() == expected_default

    custom = tmp_path / "custom-locks"
    monkeypatch.setenv("CHESTNUT_LOCK_DIR", str(custom))
    assert default_device_lock_dir() == custom

    monkeypatch.setenv("CHESTNUT_LOCK_DIR", "~/chestnut-test-locks")
    assert default_device_lock_dir() == Path("~/chestnut-test-locks").expanduser()


def test_device_id_prefers_stable_id_and_falls_back_to_usb_bus_address(
    tmp_path: Path,
) -> None:
    fallback_dev = _usb_device(bus=2, address=9)
    with DeviceLock.acquire(fallback_dev, lock_dir=tmp_path) as lock:
        assert lock.device_id == "usb-2-9"
        assert lock.lock_path == tmp_path / "usb-2-9.lock"

    stable_dev: Any = _StableIdUsbDevice(
        vendor_id=0xADD1,
        product_id=0x0001,
        bus_number=2,
        device_address=9,
        product="Chestnut",
        stable_id="asm24-serial-001",
    )
    with DeviceLock.acquire(stable_dev, lock_dir=tmp_path) as lock:
        assert lock.device_id == "asm24-serial-001"
        assert lock.lock_path == tmp_path / "asm24-serial-001.lock"

    for empty_stable in (None, ""):
        empty_dev: Any = _StableIdUsbDevice(
            vendor_id=0xADD1,
            product_id=0x0001,
            bus_number=3,
            device_address=11,
            product="Chestnut",
            stable_id=empty_stable,
        )
        status = inspect_device_lock(empty_dev, lock_dir=tmp_path)
        assert status.device_id == "usb-3-11"
        assert status.lock_path == tmp_path / "usb-3-11.lock"


def test_inspect_device_lock_is_strictly_passive_when_missing(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist" / "nested"
    dev = _usb_device(bus=1, address=4)

    status = inspect_device_lock(dev, lock_dir=missing_dir)

    assert status == DeviceLockStatus(
        state=LockState.FREE,
        device_id="usb-1-4",
        location="usb:1-4",
        lock_path=missing_dir / "usb-1-4.lock",
        owner=None,
    )
    assert not missing_dir.exists()


def test_clean_acquire_update_scratch5_and_release_preserves_inode(tmp_path: Path) -> None:
    lock_dir = tmp_path / "locks"
    dev = _usb_device(bus=1, address=7)

    lock = DeviceLock.acquire(dev, lock_dir=lock_dir)
    initial_inode = lock.lock_path.stat().st_ino
    assert stat.S_IMODE(lock.lock_path.stat().st_mode) == 0o600
    assert lock.was_dirty is False
    assert lock.previous_metadata is None
    assert lock.released is False
    assert lock.metadata.pid == os.getpid()
    assert lock.metadata.dirty is True
    assert lock.metadata.saved_scratch_reg5 == 0

    lock.update_saved_scratch_reg5(0x0340_0000)
    assert lock.metadata.saved_scratch_reg5 == 0x0340_0000
    on_disk_while_held = json.loads(lock.lock_path.read_text(encoding="utf-8"))
    assert on_disk_while_held["saved_scratch_reg5"] == 0x0340_0000
    assert on_disk_while_held["dirty"] is True
    assert lock.lock_path.stat().st_ino == initial_inode

    bad_bool: Any = True
    with pytest.raises(TypeError, match="int"):
        lock.update_saved_scratch_reg5(bad_bool)
    with pytest.raises(ValueError, match="32-bit"):
        lock.update_saved_scratch_reg5(-1)
    with pytest.raises(ValueError, match="32-bit"):
        lock.update_saved_scratch_reg5(0x1_0000_0000)

    lock.release(clean=True)
    lock.release(clean=True)
    assert lock.released is True
    assert lock.lock_path.exists()
    assert lock.lock_path.stat().st_ino == initial_inode

    with pytest.raises(MemoryContextError, match="released"):
        lock.update_saved_scratch_reg5(1)

    status = inspect_device_lock(dev, lock_dir=lock_dir)
    assert status.state is LockState.FREE
    assert status.owner is not None
    assert status.owner.dirty is False
    assert status.owner.saved_scratch_reg5 == 0


def _crash_while_holding_lock(dev: UsbDeviceInfo, lock_dir: Path) -> None:
    with DeviceLock.acquire(dev, lock_dir=lock_dir) as lock:
        lock.update_saved_scratch_reg5(0xCAFE_BABE)
        msg = "simulated crash"
        raise RuntimeError(msg)


def test_dirty_exit_persists_crash_evidence_and_next_acquire_preserves_scratch5(
    tmp_path: Path,
) -> None:
    dev = _usb_device(bus=1, address=8)

    with pytest.raises(RuntimeError, match="simulated crash"):
        _crash_while_holding_lock(dev, tmp_path)

    dirty_status = inspect_device_lock(dev, lock_dir=tmp_path)
    assert dirty_status.state is LockState.DIRTY
    assert dirty_status.owner is not None
    assert dirty_status.owner.dirty is True
    assert dirty_status.owner.saved_scratch_reg5 == 0xCAFE_BABE

    with DeviceLock.acquire(dev, lock_dir=tmp_path) as recovery_lock:
        assert recovery_lock.was_dirty is True
        assert recovery_lock.previous_metadata is not None
        assert recovery_lock.previous_metadata.saved_scratch_reg5 == 0xCAFE_BABE
        assert recovery_lock.metadata.saved_scratch_reg5 == 0xCAFE_BABE

    clean_status = inspect_device_lock(dev, lock_dir=tmp_path)
    assert clean_status.state is LockState.FREE
    assert clean_status.owner is not None
    assert clean_status.owner.dirty is False
    assert clean_status.owner.saved_scratch_reg5 == 0


def test_a_failed_metadata_write_closes_the_file_and_frees_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lock is taken, then writing who holds it fails: nothing is left held or open.

    Replaced: ``os.write``, to fail with ENOSPC for the lock file only (matched by inode); the
    real ``flock``, open and close run.
    """
    dev = _usb_device(bus=1, address=9)
    DeviceLock.acquire(dev, lock_dir=tmp_path).release(clean=True)  # the file now exists
    lock_path = next(tmp_path.glob("*.lock"))
    inode = lock_path.stat().st_ino
    write = os.write
    failed_fds: list[int] = []

    def disk_full(fd: int, data: bytes) -> int:
        if os.fstat(fd).st_ino != inode:
            return write(fd, data)
        failed_fds.append(fd)
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(os, "write", disk_full)
    with pytest.raises(OSError, match="No space left") as caught:
        DeviceLock.acquire(dev, lock_dir=tmp_path)
    monkeypatch.undo()

    assert caught.value.errno == errno.ENOSPC
    assert len(failed_fds) == 1
    still_open = False  # closed: EBADF, or its number since given to another file
    with contextlib.suppress(OSError):
        still_open = os.fstat(failed_fds[0]).st_ino == inode
    assert not still_open
    again = DeviceLock.acquire(dev, lock_dir=tmp_path)  # the lock was released
    assert again.was_dirty is False
    again.release(clean=True)


def test_empty_and_corrupt_lockfile_payloads(tmp_path: Path) -> None:
    dev = _usb_device(bus=4, address=2)
    lock_path = tmp_path / "usb-4-2.lock"

    lock_path.write_bytes(b"")
    empty_status = inspect_device_lock(dev, lock_dir=tmp_path)
    assert empty_status.state is LockState.FREE
    assert empty_status.owner is None

    with DeviceLock.acquire(dev, lock_dir=tmp_path) as from_empty:
        assert from_empty.was_dirty is False
        assert from_empty.previous_metadata is None

    for bad_payload in (b"{truncated-json", b'{"pid": true, "dirty": true}'):
        lock_path.write_bytes(bad_payload)
        corrupt_status = inspect_device_lock(dev, lock_dir=tmp_path)
        assert corrupt_status.state is LockState.DIRTY
        assert corrupt_status.owner is None

        with DeviceLock.acquire(dev, lock_dir=tmp_path) as healed:
            assert healed.was_dirty is True
            assert healed.previous_metadata is None
            assert healed.metadata.saved_scratch_reg5 == 0

        after_heal = inspect_device_lock(dev, lock_dir=tmp_path)
        assert after_heal.state is LockState.FREE
        assert after_heal.owner is not None
        assert after_heal.owner.dirty is False


def test_multiprocess_flock_contention_and_sigkill_crash_recovery(tmp_path: Path) -> None:
    dev = _usb_device(bus=9, address=3)
    child_code = """
import sys
from chestnut_pci.usb import UsbDeviceInfo
from chestnut_runtime.device_lock import DeviceLock

dev = UsbDeviceInfo(0xADD1, 0x0001, 9, 3, "Chestnut ASM2464PD")
lock = DeviceLock.acquire(dev, lock_dir=sys.argv[1])
lock.update_saved_scratch_reg5(0x12345678)
sys.stdout.write("READY\\n")
sys.stdout.flush()
sys.stdin.read()
"""
    with subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", child_code, str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            assert proc.stdout is not None
            ready_line = proc.stdout.readline().strip()
            assert ready_line == "READY"

            in_use_status = inspect_device_lock(dev, lock_dir=tmp_path)
            assert in_use_status.state is LockState.IN_USE
            assert in_use_status.owner is not None
            assert in_use_status.owner.pid == proc.pid
            assert in_use_status.owner.saved_scratch_reg5 == 0x1234_5678

            with pytest.raises(DeviceBusyError) as exc_info:
                DeviceLock.acquire(dev, lock_dir=tmp_path)
            assert exc_info.value.owner is not None
            assert exc_info.value.owner.pid == proc.pid
            assert str(proc.pid) in str(exc_info.value)

            proc.kill()
            proc.wait(timeout=5.0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)

    crashed_status = inspect_device_lock(dev, lock_dir=tmp_path)
    assert crashed_status.state is LockState.DIRTY
    assert crashed_status.owner is not None
    assert crashed_status.owner.pid == proc.pid
    assert crashed_status.owner.dirty is True
    assert crashed_status.owner.saved_scratch_reg5 == 0x1234_5678

    with DeviceLock.acquire(dev, lock_dir=tmp_path) as recovered_lock:
        assert recovered_lock.was_dirty is True
        assert recovered_lock.previous_metadata is not None
        assert recovered_lock.previous_metadata.pid == proc.pid
        assert recovered_lock.previous_metadata.saved_scratch_reg5 == 0x1234_5678
        assert recovered_lock.metadata.saved_scratch_reg5 == 0x1234_5678

    final_status = inspect_device_lock(dev, lock_dir=tmp_path)
    assert final_status.state is LockState.FREE
    assert final_status.owner is not None
    assert final_status.owner.dirty is False
    assert final_status.owner.saved_scratch_reg5 == 0


def _release_later(lock: DeviceLock, seconds: float) -> threading.Thread:
    thread = threading.Thread(target=lambda: (time.sleep(seconds), lock.release(clean=True)))
    thread.start()
    return thread


def test_a_transient_holder_is_recorded_as_one(tmp_path: Path) -> None:
    with DeviceLock.acquire(_usb_device(), lock_dir=tmp_path, transient=True) as lock:
        assert lock.metadata.transient
        assert inspect_device_lock(_usb_device(), lock_dir=tmp_path).owner == lock.metadata
        assert read_lock_owner(lock.lock_path) == lock.metadata
    with DeviceLock.acquire(_usb_device(), lock_dir=tmp_path) as lock:
        assert not lock.metadata.transient
    assert read_lock_owner(lock.lock_path) is None


def test_a_job_waits_out_a_holder_that_only_takes_a_reading(tmp_path: Path) -> None:
    viewer = DeviceLock.acquire(_usb_device(), lock_dir=tmp_path, transient=True)
    releasing = _release_later(viewer, 0.15)

    started = time.monotonic()
    with DeviceLock.acquire(_usb_device(), lock_dir=tmp_path) as job:
        waited = time.monotonic() - started
        assert job.metadata.pid == os.getpid()
        assert not job.was_dirty
    releasing.join()

    assert 0.1 < waited < 1.0


def test_the_wait_for_a_transient_holder_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("chestnut_runtime.device_lock._TRANSIENT_WAIT_SECONDS", 0.1)
    with DeviceLock.acquire(_usb_device(), lock_dir=tmp_path, transient=True) as viewer:
        held = viewer.metadata
        started = time.monotonic()
        with pytest.raises(DeviceBusyError) as caught:
            DeviceLock.acquire(_usb_device(), lock_dir=tmp_path)
        waited = time.monotonic() - started

    assert caught.value.owner == held
    assert 0.1 <= waited < 1.0


def test_a_job_that_holds_the_device_still_refuses_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("chestnut_runtime.device_lock.time.sleep", sleeps.append)
    job = DeviceLock.acquire(_usb_device(), lock_dir=tmp_path)
    held = job.metadata
    with job, pytest.raises(DeviceBusyError) as caught:
        DeviceLock.acquire(_usb_device(), lock_dir=tmp_path, transient=True)

    assert caught.value.owner == held
    assert sleeps == []


def test_someone_only_looking_at_a_free_lock_does_not_make_a_job_fail(tmp_path: Path) -> None:
    # Inspecting takes a shared lock for an instant; the file then says nobody holds it.
    DeviceLock.acquire(_usb_device(), lock_dir=tmp_path).release(clean=True)
    lock_path = tmp_path / "usb-1-5.lock"
    looking = os.open(lock_path, os.O_RDONLY)
    fcntl.flock(looking, fcntl.LOCK_SH)

    def stop_looking() -> None:
        time.sleep(0.1)
        os.close(looking)

    thread = threading.Thread(target=stop_looking)
    thread.start()
    with DeviceLock.acquire(_usb_device(), lock_dir=tmp_path) as job:
        assert not job.was_dirty
    thread.join()


def test_a_lock_file_written_before_holders_were_marked_reads_as_not_transient(
    tmp_path: Path,
) -> None:
    lock_path = tmp_path / "usb-1-5.lock"
    lock_path.write_text(
        json.dumps(
            {"cmdline": "old", "dirty": False, "location": "usb:1-5", "pid": 7, "started_at": 1.0}
        )
    )
    owner = inspect_device_lock(_usb_device(), lock_dir=tmp_path).owner
    assert owner is not None
    assert not owner.transient

    lock_path.write_text(
        json.dumps(
            {
                "cmdline": "old",
                "dirty": False,
                "location": "usb:1-5",
                "pid": 7,
                "started_at": 1.0,
                "transient": "yes",
            }
        )
    )
    assert inspect_device_lock(_usb_device(), lock_dir=tmp_path).state is LockState.DIRTY
